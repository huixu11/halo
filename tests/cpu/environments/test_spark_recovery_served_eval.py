"""The Spark recovery eval on Modal, apart from Modal: the vLLM server's argument list, serving a Hub model or a
checkpoint directory under the name the eval asks for, the eval command each seed runs on flags the command declares,
on a given table or the published one, and with no key on it, the seeds a run takes, where each seed's results land,
and Modal imported by the modal_* runners alone."""

from pathlib import PurePosixPath

import pytest

from scripts.environments.spark_recovery.repository import REPO_ROOT
from scripts.environments.spark_recovery.served_eval import (
    build_eval_command,
    build_serve_command,
    parse_seeds,
    seed_output_paths,
)
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY, declared_flags, imported_modules

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TUNNEL = "https://tunnel.example/v1"


def test_the_server_serves_the_model_under_the_name_the_eval_asks_for_with_no_weight_sync_flag_and_no_key():
    assert build_serve_command(MODEL, MODEL, 8000) == [
        "vllm",
        "serve",
        MODEL,
        "--served-model-name",
        MODEL,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--gpu-memory-utilization",
        "0.90",
        "--port",
        "8000",
    ]
    other = build_serve_command("org/model", "org/model", 8123)
    assert other[2:5] == ["org/model", "--served-model-name", "org/model"] and other[-2:] == ["--port", "8123"]
    checkpoint = build_serve_command("/checkpoints/sft-smoke/merged", "sft-smoke", 8000)
    assert checkpoint[2:5] == ["/checkpoints/sft-smoke/merged", "--served-model-name", "sft-smoke"]
    assert checkpoint[5:] == build_serve_command(MODEL, MODEL, 8000)[5:]


def test_each_seed_runs_the_eval_command_on_flags_it_declares_and_with_no_key():
    table, split, records = PurePosixPath("/eval/table"), PurePosixPath("/eval/split.json"), PurePosixPath("/r.jsonl")
    command = build_eval_command(MODEL, 2, table, split, TUNNEL, records)
    assert command == [
        "python",
        "scripts/environments/spark_recovery/evaluate.py",
        "--model",
        MODEL,
        "--seed",
        "2",
        "--table",
        "/eval/table",
        "--split",
        "/eval/split.json",
        "--base_url",
        TUNNEL,
        "--output_path",
        "/r.jsonl",
    ]
    assert (REPO_ROOT / command[1]).is_file()
    published = build_eval_command(MODEL, 2, None, split, TUNNEL, records)
    assert published == [*command[:6], *command[8:]], "with no table the command reads the published one"
    assert build_eval_command(MODEL, 2, table, split, TUNNEL, records, items=40) == [*command, "--items", "40"]
    assert build_eval_command(MODEL, 2, table, split, TUNNEL, records, draw=0) == [*command, "--draw", "0"]
    every_flag = build_eval_command(MODEL, 2, table, split, TUNNEL, records, items=40, draw=3)
    assert every_flag == [*command, "--items", "40", "--draw", "3"]
    declared = declared_flags(SPARK_RECOVERY / "evaluate.py")
    declared |= declared_flags(REPO_ROOT / "scripts" / "cli_arguments.py")
    assert "--api_key" in declared and "--api_key" not in every_flag, "the key goes by $VLLM_API_KEY alone"
    assert {argument for argument in every_flag if argument.startswith("--")} <= declared


def test_seeds_are_distinct_non_negative_integers_in_the_order_given():
    assert parse_seeds("0,1,2") == (0, 1, 2)
    assert parse_seeds("7") == (7,)
    assert parse_seeds("2,0") == (2, 0)
    for text in ("", "0,,1", "one", "1.5", "0;1"):
        with pytest.raises(ValueError, match="comma-separated integers"):
            parse_seeds(text)
    for text in ("-1", "0,1,0"):
        with pytest.raises(ValueError, match="distinct non-negative integers"):
            parse_seeds(text)


def test_each_seeds_report_and_records_land_under_its_own_names(tmp_path):
    assert seed_output_paths(tmp_path, 3) == (tmp_path / "report-seed3.json", tmp_path / "records-seed3.jsonl")
    assert len({path for seed in (0, 1, 2) for path in seed_output_paths(tmp_path, seed)}) == 6


def test_only_the_modal_runners_import_modal():
    for path in sorted(SPARK_RECOVERY.glob("*.py")):
        imports_modal = any(module.split(".")[0] == "modal" for module in imported_modules(path))
        assert imports_modal == path.name.startswith("modal_"), path.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
