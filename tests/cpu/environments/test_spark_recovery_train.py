"""The Spark recovery training command: a bad stage list, an output directory inside the repository or over an earlier
run, and an unreadable table or split are refused before anything is written; else it writes the training data, then
trains and merges SFT alone, or with ``--stages sft,grpo`` GRPO after it on the merged SFT checkpoint, each stage from
the data directory, and keeps a summary of the rows, each stage's times and the steps its trainer logged. Given no
table, it reads the published one as it reads a given one."""

import json
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from scripts.environments.spark_recovery import published_table, train
from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER, ActionSpace
from scripts.environments.spark_recovery.replay_table import ReplayTable, save_replay_table
from scripts.environments.spark_recovery.repository import REPO_ROOT
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.training_data import (
    CANDIDATES,
    DRAW_SEED,
    build_row_summary,
    build_training_rows,
)
from scripts.environments.spark_recovery.training_run import MERGE_SCRIPT, STAGE_RECIPES
from tests.cpu.environments.spark_recovery_hub import patch_table_download
from tests.cpu.environments.spark_recovery_tables import PARTITIONS, build_runs, scenario

# Nine configurations and the escalation: room for the command's CANDIDATES distinct answers per row.
SPACE = ActionSpace({MEMORY_PARAMETER: ("512m", "1g", "2g"), PARTITIONS: ("4", "50", "200")})
OUTCOMES = {
    ("512m", "4"): [("failed", 5.0)],
    ("512m", "50"): [("failed", 5.0)],
    ("512m", "200"): [("failed", 5.0)],
    ("1g", "4"): [("success", 10.0)],
    ("1g", "50"): [("success", 9.0)],
    ("1g", "200"): [("failed", 5.0)],
    ("2g", "4"): [("success", 8.0)],
    ("2g", "50"): [("success", 8.5)],
    ("2g", "200"): [("success", 12.0)],
}
TABLE = ReplayTable(
    SPACE, [scenario("a"), scenario("b", job="scan")], [*build_runs("a", OUTCOMES), *build_runs("b", OUTCOMES)]
)
SPLIT = ScenarioSplit(train=("a",), heldout=("b",))
# What a stage's trainer logs: two training steps, then an evaluation.
LOG_HISTORY = [{"step": 1, "loss": 0.9}, {"step": 4, "loss": 0.2, "grad_norm": 0.5}, {"step": 4, "eval_loss": 0.3}]
STAGE_S = 1.5


class _FakeCommands:
    """Stands in for each command the run starts: records it with its working directory and environment, and leaves
    what the real script would: a training stage's checkpoints, two complete and a later one cut short, or a merged
    checkpoint."""

    def __init__(self):
        self.calls: list[tuple[list[str], Path, dict[str, str]]] = []

    def __call__(self, command: list[str], cwd: Path, env: dict[str, str]) -> float:
        self.calls.append((command, cwd, env))
        if command[1].endswith(MERGE_SCRIPT):
            merged = Path(command[command.index("--output_dir") + 1])
            merged.mkdir(parents=True)
            (merged / "config.json").write_text("{}", encoding="utf-8")
            return STAGE_S
        adapter_dir = Path(command[3].removeprefix("--output_dir="))
        for step in (2, 4, 6):
            checkpoint = adapter_dir / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            if step < 6:
                state = {"log_history": [entry for entry in LOG_HISTORY if entry["step"] <= step]}
                (checkpoint / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
        return STAGE_S


def _refuse_commands(command: list[str], cwd: Path, env: dict[str, str]) -> float:
    raise AssertionError(f"a refused run started {command}")


@pytest.fixture
def inputs(tmp_path) -> tuple[Path, Path]:
    """The replay table's directory and the split file."""
    table, split = tmp_path / "table", tmp_path / "split.json"
    save_replay_table(TABLE, table)
    split.write_text(json.dumps({"train": list(SPLIT.train), "heldout": list(SPLIT.heldout)}), encoding="utf-8")
    return table, split


def _scripts(commands: _FakeCommands) -> list[str]:
    return [Path(command[1]).relative_to(REPO_ROOT).as_posix() for command, _, _ in commands.calls]


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_sft_then_grpo_writes_the_data_trains_and_merges_each_and_keeps_a_summary(inputs, tmp_path, monkeypatch):
    table, split = inputs
    output = tmp_path.resolve() / "run"
    commands = _FakeCommands()
    monkeypatch.setattr(train, "_run", commands)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    train.main(["--table", str(table), "--split", str(split), "--output_dir", str(output), "--stages", "sft,grpo"])

    sft_rows, grpo_rows = build_training_rows(TABLE, SPLIT, CANDIDATES, DRAW_SEED)
    assert _rows(output / "data" / "sft.jsonl") == sft_rows
    assert _rows(output / "data" / "grpo.jsonl") == grpo_rows
    assert {len(row["completions"]) for row in grpo_rows} == {CANDIDATES}
    grpo_script = STAGE_RECIPES["grpo"].script
    assert _scripts(commands) == [STAGE_RECIPES["sft"].script, MERGE_SCRIPT, grpo_script, MERGE_SCRIPT]
    for _, cwd, env in commands.calls:
        assert cwd == output / "data", "a recipe reads its dataset by file name"
        assert env["PYTHONPATH"] == str(REPO_ROOT)
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True", "the recipes' launch lines set it"
    sft, sft_merge, grpo, grpo_merge = (command for command, _, _ in commands.calls)
    assert sft[3:] == [f"--output_dir={output / 'sft' / 'adapter'}"]
    assert sft_merge[2:] == [
        "--adapter_dir",
        str(output / "sft" / "adapter" / "checkpoint-4"),
        "--output_dir",
        str(output / "sft" / "merged"),
    ]
    assert grpo[3:] == [
        f"--output_dir={output / 'grpo' / 'adapter'}",
        f"--model_name_or_path={output / 'sft' / 'merged'}",
    ]
    assert grpo_merge[2:] == [
        "--adapter_dir",
        str(output / "grpo" / "adapter" / "checkpoint-4"),
        "--output_dir",
        str(output / "grpo" / "merged"),
    ]

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert (summary["candidates"], summary["draw_seed"]) == (CANDIDATES, DRAW_SEED)
    assert summary["rows"] == build_row_summary(TABLE, sft_rows, grpo_rows)
    assert list(summary["stages"]) == ["sft", "grpo"]
    for stage, entry in summary["stages"].items():
        assert entry == {
            "recipe": STAGE_RECIPES[stage].recipe,
            "adapter": f"{stage}/adapter/checkpoint-4",
            "merged": f"{stage}/merged",
            "train_s": STAGE_S,
            "merge_s": STAGE_S,
            "log": LOG_HISTORY[:2],
        }


def test_a_run_trains_the_sft_stage_alone_by_default_and_stops_after_its_merge(inputs, tmp_path, monkeypatch):
    table, split = inputs
    output = tmp_path.resolve() / "run"
    commands = _FakeCommands()
    monkeypatch.setattr(train, "_run", commands)
    train.main(["--table", str(table), "--split", str(split), "--output_dir", str(output)])
    assert _scripts(commands) == [STAGE_RECIPES["sft"].script, MERGE_SCRIPT]
    assert list(json.loads((output / "summary.json").read_text(encoding="utf-8"))["stages"]) == ["sft"]
    assert not (output / "grpo").exists()


def test_a_bad_request_is_refused_before_anything_is_written(inputs, tmp_path, monkeypatch, capsys):
    table, split = inputs
    monkeypatch.setattr(train, "_run", _refuse_commands)

    def refusal(*arguments: str) -> str:
        with pytest.raises(SystemExit) as refused:
            train.main(list(arguments))
        assert refused.value.code == 2
        return capsys.readouterr().err

    new = str(tmp_path / "new")
    common = ["--table", str(table), "--split", str(split)]
    assert "--stages takes sft or sft,grpo" in refusal(*common, "--output_dir", new, "--stages", "grpo")
    assert "lies inside the repository" in refusal(*common, "--output_dir", str(REPO_ROOT / "spark-run"))
    (tmp_path / "earlier" / "sft").mkdir(parents=True)
    assert "already holds sft: name a new directory" in refusal(*common, "--output_dir", str(tmp_path / "earlier"))
    missing = refusal("--table", str(tmp_path / "missing"), "--split", str(split), "--output_dir", new)
    assert "table.json" in missing

    def unreachable(*args, **kwargs):
        raise LocalEntryNotFoundError("the Hub could not be reached")

    monkeypatch.setattr(published_table, "snapshot_download", unreachable)
    assert "the Hub could not be reached" in refusal("--split", str(split), "--output_dir", new)
    split.write_text(json.dumps({"train": ["a"], "heldout": ["z"]}), encoding="utf-8")
    assert "['z'] are not scenarios of the replay table" in refusal(*common, "--output_dir", new)
    assert not (tmp_path / "new").exists()
    assert sorted(path.name for path in (tmp_path / "earlier").iterdir()) == ["sft"]


def test_with_no_table_a_run_reads_the_published_one_as_it_reads_a_given_one(inputs, tmp_path, monkeypatch):
    """The download serves the snapshot whose table folder the first run names: both write the same data, run the same
    scripts and keep the same summary, their wall times aside, the table's directory included."""
    table, split = inputs
    download = patch_table_download(monkeypatch, table.parent)

    def run(output: Path, *flags: str) -> tuple[list[dict], list[dict], list[str], dict]:
        commands = _FakeCommands()
        monkeypatch.setattr(train, "_run", commands)
        train.main([*flags, "--split", str(split), "--output_dir", str(output)])
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        del summary["data_s"], summary["wall_s"]
        return _rows(output / "data" / "sft.jsonl"), _rows(output / "data" / "grpo.jsonl"), _scripts(commands), summary

    given = run(tmp_path.resolve() / "given", "--table", str(table))
    assert not download.calls
    assert run(tmp_path.resolve() / "published") == given
    assert len(download.calls) == 1
    assert given[3]["table"] == str(table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
