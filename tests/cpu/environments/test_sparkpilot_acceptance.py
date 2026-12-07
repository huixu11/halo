#!/usr/bin/env python
"""The SparkPilot acceptance check: a scripted episode on a real eval row, played through the environment on the
replay backend and recorded as the eval records it, closes the loop and fixes its job; each link taken out of that
record keeps the episode from closing it, and the command's exit code follows."""

import asyncio
import copy
import json

import pytest

from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from scripts.environments.sparkpilot import acceptance
from scripts.environments.sparkpilot.acceptance import build_report, episode_facts, read_episode_records
from scripts.environments.sparkpilot.scripted_episodes import play_rows, select_fault_rows


def _eval_rows():
    with open(EVAL_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _write(path, records):
    """A trajectories file of ``records`` after a meta line."""
    path.write_text("".join(f"{json.dumps(line)}\n" for line in [{"type": "meta"}, *records]), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def scripted_file(tmp_path_factory):
    """The trajectories file of the scripted episode on the first eval row that starts from an injected fault, played
    on the replay backend."""
    env = build_environment("sparkpilot", {"backend": "replay"})
    try:
        results = asyncio.run(play_rows(env, select_fault_rows(_eval_rows(), 1)))
    finally:
        env.close()
    path = tmp_path_factory.mktemp("scripted") / "trajectories.jsonl"
    write_trajectories_jsonl(str(path), {"policy": "scripted"}, results)
    return path


@pytest.fixture
def closed(scripted_file):
    """A copy of the scripted episode's record to take a link out of. Its messages: the task, the get_summary call
    and its result, the rerun call and its result, the answer."""
    (record,) = read_episode_records(scripted_file)
    return copy.deepcopy(record)


def test_a_scripted_episode_on_the_replay_backend_closes_the_loop_and_fixes_its_job(scripted_file):
    (record,) = read_episode_records(scripted_file)
    report = build_report([record])
    (episode,) = report["episodes"]
    assert episode["id"] == select_fault_rows(_eval_rows(), 1)[0]["spark_job_id"]
    assert episode["generation_error"] is None
    assert episode["tool_calls"] == {"count": 2, "names": ["get_summary", "rerun"]}
    assert episode["spark_runs"] == {"count": 1, "outcome_reruns": 1}
    assert episode["observations"] == {"count": 2, "answered": True}
    assert episode["judged"] == {
        "completed": True,
        "reward": record["reward"],
        "final_status": "success",
        "final_correct": True,
    }
    assert episode["closes_loop"] and episode["fixed"]
    assert report["totals"] == {
        "episodes": 1,
        "generation_errors": 0,
        "with_tool_calls": 1,
        "with_spark_runs": 1,
        "with_answered_observations": 1,
        "judged": 1,
        "closed_loop": 1,
        "fixed": 1,
    }


def test_an_answer_without_a_tool_call_does_not_close_the_loop(closed):
    task, *_, answer = closed["messages"]
    closed["messages"] = [task, answer]
    facts = episode_facts(closed)
    assert facts["tool_calls"]["count"] == 0
    assert not facts["closes_loop"] and not facts["fixed"]


def test_tool_calls_without_a_rerun_do_not_close_the_loop(closed):
    task, summary_call, summary, _, _, answer = closed["messages"]
    closed["messages"] = [task, summary_call, summary, answer]
    facts = episode_facts(closed)
    assert facts["tool_calls"] == {"count": 1, "names": ["get_summary"]}
    assert facts["spark_runs"]["count"] == 0
    assert facts["observations"] == {"count": 1, "answered": True}
    assert not facts["closes_loop"]


def test_a_rerun_answered_by_a_tool_error_is_no_spark_run(closed):
    rerun = closed["messages"][4]
    assert rerun["role"] == "tool"
    rerun["content"] = f"{TOOL_ERROR_PREFIX}Rerun budget used up (8 reruns). No more reruns."
    facts = episode_facts(closed)
    assert facts["tool_calls"]["count"] == 2
    assert facts["spark_runs"]["count"] == 0
    assert not facts["closes_loop"]


def test_results_no_assistant_turn_follows_do_not_close_the_loop(closed):
    task, summary_call, summary, rerun_call, rerun, _ = closed["messages"]
    summary_call["tool_calls"] += rerun_call["tool_calls"]
    closed["messages"] = [task, summary_call, summary, rerun]
    facts = episode_facts(closed)
    assert facts["tool_calls"]["count"] == 2 and facts["spark_runs"]["count"] == 1
    assert facts["observations"] == {"count": 2, "answered": False}
    assert not facts["closes_loop"]


def test_a_result_is_matched_to_its_call_by_id(closed):
    for message in closed["messages"]:
        if message["role"] == "tool":
            message["tool_call_id"] = "call-nobody-made"
    facts = episode_facts(closed)
    assert facts["observations"] == {"count": 0, "answered": False}
    assert facts["spark_runs"]["count"] == 0
    assert not facts["closes_loop"]


def test_an_episode_with_no_stored_outcome_is_not_judged(closed):
    del closed["info"][SPARK_OUTCOME_KEY]
    facts = episode_facts(closed)
    assert facts["judged"] is None and facts["spark_runs"] == {"count": 1, "outcome_reruns": None}
    assert not facts["closes_loop"] and not facts["fixed"]


def test_a_generation_error_never_closes_the_loop_and_is_counted_apart(closed):
    lost = copy.deepcopy(closed)
    lost[GENERATION_ERROR_KEY] = "APIConnectionError: Connection error."
    report = build_report([closed, lost])
    assert [episode["closes_loop"] for episode in report["episodes"]] == [True, False]
    assert report["totals"]["generation_errors"] == 1
    assert report["totals"]["with_spark_runs"] == 2
    assert report["totals"]["closed_loop"] == 1


def test_a_last_rerun_that_failed_closes_the_loop_unfixed(closed):
    closed["info"][SPARK_OUTCOME_KEY] |= {"final_status": "failed", "final_correct": False}
    facts = episode_facts(closed)
    assert facts["closes_loop"] and not facts["fixed"]


def test_the_command_exits_0_when_an_episode_closes_the_loop_and_1_when_none_does(
    closed, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(acceptance, "configure_cli_logging", lambda: None)
    report_path = tmp_path / "report.json"
    trajectories = _write(tmp_path / "closed.jsonl", [closed])
    assert acceptance.main(["--trajectories", trajectories, "--output_path", str(report_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(report_path.read_text(encoding="utf-8")) == printed
    assert printed["totals"]["closed_loop"] == 1

    del closed["info"][SPARK_OUTCOME_KEY]
    assert acceptance.main(["--trajectories", _write(tmp_path / "open.jsonl", [closed])]) == 1
    assert json.loads(capsys.readouterr().out)["totals"]["closed_loop"] == 0


def test_a_file_without_the_meta_line_is_refused(closed, tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(f"{json.dumps(closed)}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not open with a meta line"):
        read_episode_records(path)


def test_the_scripted_rows_are_the_first_fault_starts_and_too_many_is_refused():
    rows = _eval_rows()
    starts = [row for row in rows if row["fault"] != "none"]
    assert select_fault_rows(rows, 2) == starts[:2]
    for count in (0, len(starts) + 1):
        with pytest.raises(ValueError, match=f"--num_examples {count}"):
            select_fault_rows(rows, count)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
