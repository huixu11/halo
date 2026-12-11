"""Run the SparkPilot SFT smoke test on Modal with inputs already on a Volume.

Stage the SparkPilot SFT recipe as /inputs/sft.yaml, its Lightning chat template
as /inputs/lightning.jinja, and examples/sft/nemotron_h/sparkpilot-smoke.jsonl
as /inputs/sft.jsonl on the sparkpilot-sft Volume. The JSONL is for smoke tests only.
Run with `modal run --profile PROFILE scripts/training/sparkpilot_sft_modal.py`.
"""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import modal
import yaml

VOLUME_ROOT = Path("/mnt/sparkpilot")
SMOKE_STEPS = 5
GPU_COUNT = 8

app = modal.App("sparkpilot-sft-smoke")
volume = modal.Volume.from_name("sparkpilot-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(VOLUME_ROOT / "hf"),
            "HF_DATASETS_CACHE": str(VOLUME_ROOT / "hf/datasets"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def build_smoke_config(inputs: Path, output: Path) -> dict[str, Any]:
    """Read the staged recipe and reject prompt-only input before loading weights."""
    recipe = inputs / "sft.yaml"
    template = inputs / "lightning.jinja"
    dataset = inputs / "sft.jsonl"
    for path in (recipe, template, dataset):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Stage a nonempty {path.name} at {path} on the sparkpilot-sft Volume")

    with dataset.open() as rows:
        for number, line in enumerate(rows, 1):
            row = json.loads(line)
            messages = row.get("messages") if isinstance(row, dict) else None
            if (
                not isinstance(messages, list)
                or not messages
                or not isinstance(messages[-1], dict)
                or messages[-1].get("role") != "assistant"
                or not isinstance(row.get("tools"), list)
            ):
                raise ValueError(f"{dataset}:{number}: expected messages ending in an assistant turn and a tools list")

    config = yaml.safe_load(recipe.read_text())
    if not isinstance(config, dict) or config.get("expert_parallel_size") != GPU_COUNT:
        raise ValueError(f"{recipe}: stage the SparkPilot recipe with expert_parallel_size: {GPU_COUNT}")
    config.pop("test_size", None)
    config.update(
        dataset=[str(dataset)],
        chat_template=str(template),
        output_dir=str(output),
        max_steps=SMOKE_STEPS,
        gradient_accumulation_steps=1,
        warmup_steps=0,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=SMOKE_STEPS,
        report_to="none",
        push_to_hub=False,
    )
    return config


@app.function(image=image, gpu=f"H200:{GPU_COUNT}", volumes={str(VOLUME_ROOT): volume}, timeout=3600)
def train_sft() -> str:
    output = VOLUME_ROOT / "checkpoints" / f"smoke-{uuid4().hex}"
    config = build_smoke_config(VOLUME_ROOT / "inputs", output)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sft.yaml"
        path.write_text(yaml.safe_dump(config))
        subprocess.run(
            ["torchrun", f"--nproc_per_node={GPU_COUNT}", "scripts/training/sft.py", str(path)],
            cwd="/workspace",
            check=True,
        )

    checkpoint = output / f"checkpoint-{SMOKE_STEPS}"
    if not (checkpoint / "trainer_state.json").is_file() or not any(checkpoint.glob("model*.safetensors")):
        raise RuntimeError(f"Training exited without a complete model checkpoint at {checkpoint}")
    volume.commit()
    return str(checkpoint.relative_to(VOLUME_ROOT))


@app.local_entrypoint()
def main() -> None:
    print(f"Checkpoint on sparkpilot-sft: /{train_sft.remote()}")
