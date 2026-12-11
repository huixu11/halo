#!/usr/bin/env python
"""The SparkPilot acceptance check and the scripted policy it runs on: ``scripted_episodes.py`` plays a real eval row
on the replay backend through the eval runner, which records it as it records a served model's episode, and the check
reads it as closing the loop and fixing its job. Each link taken out of that record, and a record shaped as a served
model writes one, decides the loop as the check states; the command's exit code follows. The run comparison reads the
reports the check writes, leaving out of its verdict the rows a generation error or an invalid grade left unscored."""

import asyncio
import copy
import json
import re
import sys
import types
from pathlib import PurePosixPath

import pytest

from halo.entrypoints import generic_env_eval
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    REWARD_COMPONENTS_KEY,
)
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner
from halo.environments.rollouts.eval_runner import (
    GENERATION_ERROR_KEY,
    collect_results,
    read_trajectories_jsonl,
    write_trajectories_jsonl,
)
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY, sparkpilot_score
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.environments.tasks.sparkpilot_service.evaluate import SLOW_FIXED_FACTOR
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.rewards.terms import OBJECTIVE_REWARD_KEY
from scripts.environments.inference import eval_env
from scripts.environments.sparkpilot import acceptance, compare_runs, scripted_episodes
from scripts.environments.sparkpilot.acceptance import build_report, episode_facts
from scripts.environments.sparkpilot.episode_run import build_episodes_command
from scripts.environments.sparkpilot.scripted_episodes import (
    SCRIPTED_TURNS,
    build_examples,
    resolve_rerun_turn,
    scripted_completion,
    select_scripted_rows,
)
from tests.common.fake_chat_client import chat_reply, scripted_chat

REPLAY = {"backend": "replay"}


class _Split(list):
    """Rows as the dataset split eval_env.py loads them."""

    @property
    def column_names(self):
        return list(self[0])


def _eval_rows():
    with open(EVAL_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _write(path, records):
    """A trajectories file of ``records`` after a meta line of a run on the replay backend."""
    lines = [{"type": "meta", "env_kwargs": REPLAY}, *records]
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    return str(path)


def _collect(examples, script):
    """The eval's samples of ``examples`` on the replay backend, each turn the next reply of ``script``."""
    env = build_environment("sparkpilot", REPLAY)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(eval_runner, "chat_completion", scripted_chat(script))
            return asyncio.run(
                collect_results(env, examples, None, rollout=RolloutConfig(), collect_trajectories=True)
            )
    finally:
        env.close()


def _recorded(path, results):
    """The episode lines the eval writes for ``results``."""
    write_trajectories_jsonl(str(path), {}, results)
    return read_trajectories_jsonl(str(path))[1]


@pytest.fixture(scope="module")
def scripted_file(tmp_path_factory):
    """The trajectories file ``scripted_episodes.py`` writes for the first eval row that starts from an injected
    fault, on the replay backend."""
    path = tmp_path_factory.mktemp("scripted") / "trajectories.jsonl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scripted_episodes, "configure_cli_logging", lambda: None)
        scripted_episodes.main(["--env_kwargs", json.dumps(REPLAY), "--save_trajectories", str(path)])
    return path


@pytest.fixture
def closed(scripted_file):
    """A copy of the scripted episode's record to take a link out of. Its messages: the task, the get_summary call
    and its result, the rerun call and its result, the answer."""
    _, (record,) = read_trajectories_jsonl(str(scripted_file))
    return copy.deepcopy(record)


def test_the_scripted_policy_on_the_replay_backend_closes_the_loop_and_fixes_its_job(
    scripted_file, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(acceptance, "configure_cli_logging", lambda: None)
    report_path = tmp_path / "report.json"
    assert acceptance.main(["--trajectories", str(scripted_file), "--output_path", str(report_path)]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    assert report["env_kwargs"] == REPLAY
    _, (record,) = read_trajectories_jsonl(str(scripted_file))
    components = record["info"][REWARD_COMPONENTS_KEY]
    # Graded on the rerun's outcome, and reported with every term of its reward.
    score = sparkpilot_score(record["info"][SPARK_OUTCOME_KEY])
    assert components[OBJECTIVE_REWARD_KEY] == pytest.approx(score)
    assert report["totals"] == {
        "episodes": 1,
        "unrecorded": 0,
        "generation_errors": 0,
        "with_tool_calls": 1,
        "with_spark_runs": 1,
        "with_answered_spark_runs": 1,
        "judged": 1,
        "completed": 1,
        "invalid": 0,
        "closed_loop": 1,
        "fixed": 1,
        "mean_objective": pytest.approx(score),
    }
    row = select_scripted_rows(_eval_rows(), "fault", 1)[0]
    assert report["by_group"] == {row["job"]: report["totals"]}
    (episode,) = report["episodes"]
    assert episode["id"] == row["spark_job_id"]
    assert episode["recorded"] and episode["generation_error"] is None
    assert episode["tool_calls"] == {"count": 2, "names": ["get_summary", "rerun"]}
    assert episode["spark_runs"] == {"count": 1, "answered": True, "outcome_reruns": 1}
    assert episode["observations"] == {"count": 2}
    assert episode["judged"] == {
        "completed": True,
        "invalid": None,
        "reward": pytest.approx(sum(components.values())),
        "objective": pytest.approx(score),
        "final_status": "success",
        "final_correct": True,
    }
    assert episode["closes_loop"] and episode["fixed"]


def test_the_scripted_record_is_the_one_the_eval_writes_for_a_served_model_making_those_turns(scripted_file, tmp_path):
    """The same turns as a served model's replies, through the eval runner and its writer: line, counts, messages
    and grade all match."""
    replies = [
        chat_reply(
            text,
            finish_reason="tool_calls" if calls else "stop",
            completion_tokens=None,
            tool_calls=[
                types.SimpleNamespace(id=call["id"], function=types.SimpleNamespace(**call["function"]))
                for call in calls
            ],
        )
        for text, calls in SCRIPTED_TURNS
    ]
    examples = build_examples(select_scripted_rows(_eval_rows(), "fault", 1))
    (served,) = _recorded(tmp_path / "served.jsonl", _collect(examples, replies))
    _, (scripted,) = read_trajectories_jsonl(str(scripted_file))
    assert set(scripted) == set(served)
    assert set(scripted["info"]) == set(served["info"])
    assert scripted["stats"] == served["stats"]
    assert set(scripted["stats"]) == {"generations", "tool_calls", "completion_tokens", "length_capped", "empty_turns"}
    assert scripted["messages"] == served["messages"]
    assert (scripted["reward"], scripted["success"]) == (served["reward"], served["success"])


def test_the_scripted_examples_are_the_ones_the_served_episodes_command_builds_from_the_same_rows(monkeypatch):
    rows = select_scripted_rows(_eval_rows(), "fault", 2)
    command = build_episodes_command(
        PurePosixPath("rows.jsonl"), "policy", "https://server", PurePosixPath("t.jsonl"), env_kwargs=REPLAY
    )
    monkeypatch.setattr(sys, "argv", command[1:])
    monkeypatch.setattr(generic_env_eval, "load_dataset_split", lambda *args, **kwargs: _Split(rows))
    assert build_examples(rows) == generic_env_eval.build_column_examples(eval_env.parse_args())


@pytest.mark.parametrize(
    "task",
    [
        [{"role": "user", "content": "task"}],
        [{"role": "system", "content": "You fix Spark jobs."}, {"role": "user", "content": "task"}],
    ],
    ids=["task", "system message then task"],
)
def test_the_rerun_policy_answers_the_turn_after_the_requests_assistant_turns_and_no_turn_past_its_script(task):
    done = list(task)
    for turn, (text, calls) in enumerate(SCRIPTED_TURNS):
        completion = asyncio.run(scripted_completion(resolve_rerun_turn, messages=done)).model_dump()
        (choice,) = completion["choices"]
        assert (choice["message"]["content"], choice["message"]["tool_calls"] or []) == (text, calls), turn
        assert choice["finish_reason"] == ("tool_calls" if calls else "stop"), turn
        done += [{"role": "assistant", "content": text}, {"role": "tool", "content": "result"}]
    with pytest.raises(IndexError, match=f"plays {len(SCRIPTED_TURNS)} turns"):
        asyncio.run(scripted_completion(resolve_rerun_turn, messages=done))


def _play_rerun_policy(refused, refusal):
    """The rerun policy's episode, its messages the task first, with each call answered by a result of its own but a
    call of ``refused``, answered by ``refusal``."""
    messages = [{"role": "user", "content": "task"}]
    while True:
        (choice,) = asyncio.run(scripted_completion(resolve_rerun_turn, messages=messages)).model_dump()["choices"]
        text, calls = choice["message"]["content"], choice["message"]["tool_calls"] or []
        messages.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
        if not calls:
            return messages
        for call in calls:
            name = call["function"]["name"]
            result = refusal if name == refused else f"{name} result"
            messages.append({"role": "tool", "content": result, "tool_call_id": call["id"], "name": name})


@pytest.mark.parametrize("refused", ["get_summary", "rerun"])
def test_the_rerun_policy_answers_a_refused_rerun_with_the_refusal_and_plays_its_script_past_any_other(refused):
    refusal = f"{TOOL_ERROR_PREFIX}the Spark service refused this {refused} call"
    messages = _play_rerun_policy(refused, refusal)
    expected = list(SCRIPTED_TURNS)
    if refused == "rerun":
        expected[-1] = (f'No rerun has succeeded: the rerun call returned "{refusal}".', [])
    turns = [
        (message["content"], message.get("tool_calls", [])) for message in messages if message["role"] == "assistant"
    ]
    assert turns == expected


def test_a_scripted_success_is_the_evals_reward_threshold_not_the_fix(scripted_file):
    """SparkPilot reports no solve verdict, so a sample succeeds when its reward, tool-call shaping terms included,
    reaches the eval's default threshold of 1.0, which this fixed episode's falls short of."""
    _, (record,) = read_trajectories_jsonl(str(scripted_file))
    assert record["info"][COMPLETED_KEY] and record["info"][SPARK_OUTCOME_KEY]["final_correct"]
    assert record["reward"] < 1.0
    assert record["success"] is False
    assert episode_facts(record)["fixed"]


def test_the_scripted_meta_line_names_the_policy_and_records_no_sampling_setting(scripted_file):
    meta, records = read_trajectories_jsonl(str(scripted_file))
    assert set(meta) == {
        "type",
        "policy",
        "scripted_policy",
        "env_type",
        "dataset",
        "max_turns",
        "num_samples",
        "system_prompt",
        "tools",
        "env_kwargs",
    }
    assert (meta["policy"], meta["scripted_policy"], meta["env_type"], meta["env_kwargs"]) == (
        "scripted",
        "rerun",
        "sparkpilot",
        REPLAY,
    )
    # One row played, so each of its samples is one episode line.
    assert meta["num_samples"] == len(records) == 1
    assert [tool["function"]["name"] for tool in meta["tools"]].count("rerun") == 1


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
    assert facts["spark_runs"]["count"] == 0 and not facts["spark_runs"]["answered"]
    assert facts["observations"] == {"count": 1}
    assert not facts["closes_loop"]


def test_a_rerun_answered_by_a_tool_error_is_no_spark_run(closed):
    rerun = closed["messages"][4]
    assert rerun["role"] == "tool"
    rerun["content"] = f"{TOOL_ERROR_PREFIX}Rerun budget used up (8 reruns). No more reruns."
    facts = episode_facts(closed)
    assert facts["tool_calls"]["count"] == 2
    assert facts["spark_runs"]["count"] == 0
    assert not facts["closes_loop"]


def test_a_spark_run_whose_result_ends_the_episode_does_not_close_the_loop(closed):
    """The model read get_summary's result before it called rerun, but never the rerun's: the episode ended on it, as
    one does at its turn cap or on a request it lost."""
    task, summary_call, summary, rerun_call, rerun, _ = closed["messages"]
    closed["messages"] = [task, summary_call, summary, rerun_call, rerun]
    facts = episode_facts(closed)
    assert facts["spark_runs"] == {"count": 1, "answered": False, "outcome_reruns": 1}
    assert facts["observations"] == {"count": 2}
    assert not facts["closes_loop"] and not facts["fixed"]


def test_results_no_assistant_turn_follows_do_not_close_the_loop(closed):
    task, summary_call, summary, rerun_call, rerun, _ = closed["messages"]
    summary_call["tool_calls"] += rerun_call["tool_calls"]
    closed["messages"] = [task, summary_call, summary, rerun]
    facts = episode_facts(closed)
    assert facts["tool_calls"]["count"] == 2 and facts["observations"] == {"count": 2}
    assert facts["spark_runs"] == {"count": 1, "answered": False, "outcome_reruns": 1}
    assert not facts["closes_loop"]


def test_a_result_is_matched_to_its_call_by_id(closed):
    for message in closed["messages"]:
        if message["role"] == "tool":
            message["tool_call_id"] = "call-nobody-made"
    facts = episode_facts(closed)
    assert facts["observations"] == {"count": 0}
    assert facts["spark_runs"]["count"] == 0
    assert not facts["closes_loop"]


def test_an_episode_with_no_stored_outcome_is_not_judged(closed):
    del closed["info"][SPARK_OUTCOME_KEY]
    facts = episode_facts(closed)
    assert facts["judged"] is None
    assert facts["spark_runs"] == {"count": 1, "answered": True, "outcome_reruns": None}
    assert not facts["closes_loop"] and not facts["fixed"]


def test_an_unfinished_episode_closes_the_loop_unfixed_whatever_its_last_rerun_produced(closed):
    """An episode its turn cap ended scores 0 whatever its last rerun did, so a correct one fixes nothing."""
    closed["info"][COMPLETED_KEY] = False
    closed["truncated"] = True
    facts = episode_facts(closed)
    assert facts["judged"]["completed"] is False and facts["judged"]["final_correct"] is True
    assert facts["closes_loop"] and not facts["fixed"]
    totals = build_report({}, [closed])["totals"]
    assert (totals["judged"], totals["completed"], totals["closed_loop"], totals["fixed"]) == (1, 0, 1, 0)


def test_an_episode_the_environment_graded_invalid_does_not_close_the_loop_and_is_counted(closed):
    reason = "Spark service error: Unknown Spark job"
    closed["info"] |= {EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: reason}
    closed["reward"] = 0.0
    facts = episode_facts(closed)
    assert facts["judged"]["invalid"] == reason
    assert not facts["closes_loop"] and not facts["fixed"]
    # Graded invalid with no outcome kept, as when outcome() itself hits a Spark service error.
    no_outcome = copy.deepcopy(closed)
    del no_outcome["info"][SPARK_OUTCOME_KEY]
    report = build_report({}, [closed, no_outcome])
    assert report["episodes"][1]["judged"] == {
        "completed": True,
        "invalid": reason,
        "reward": 0.0,
        "objective": closed["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY],
        "final_status": None,
        "final_correct": None,
    }
    assert (report["totals"]["judged"], report["totals"]["invalid"], report["totals"]["closed_loop"]) == (2, 2, 0)
    # Graded invalid, neither episode holds a grade of the policy.
    assert report["totals"]["mean_objective"] is None
    # Marked invalid with no reason recorded: still counted invalid, with a reason of the check's own.
    del closed["info"][EPISODE_INVALID_REASON_KEY]
    facts = episode_facts(closed)
    assert facts["judged"]["invalid"] == "no reason recorded" and not facts["closes_loop"]


def test_an_episode_recorded_without_its_trajectory_never_closes_the_loop_and_is_counted_apart(closed, tmp_path):
    """An episode that raises (here its row names no Spark job) is recorded with no trajectory."""
    (raised,) = _recorded(
        tmp_path / "raised.jsonl", _collect([{"prompt": "Fix the job.", "context": {}, "group": "g", "id": "x"}], [])
    )
    assert "messages" not in raised
    report = build_report({}, [closed, raised])
    assert [episode["recorded"] for episode in report["episodes"]] == [True, False]
    assert [episode["closes_loop"] for episode in report["episodes"]] == [True, False]
    assert report["totals"]["unrecorded"] == 1 and report["totals"]["closed_loop"] == 1


def test_a_generation_error_is_counted_apart_never_judged_and_never_closes_the_loop(closed):
    """The eval scores no sample its driver lost, so the outcome the environment kept judges nothing."""
    lost = copy.deepcopy(closed)
    lost[GENERATION_ERROR_KEY] = "APIConnectionError: Connection error."
    lost["reward"] = lost["success"] = None
    report = build_report({}, [closed, lost])
    assert [episode["closes_loop"] for episode in report["episodes"]] == [True, False]
    assert report["episodes"][1]["judged"] is None and not report["episodes"][1]["fixed"]
    assert report["totals"]["generation_errors"] == 1
    assert report["totals"]["with_spark_runs"] == 2
    assert (report["totals"]["judged"], report["totals"]["completed"], report["totals"]["closed_loop"]) == (1, 1, 1)


def test_a_last_rerun_that_failed_closes_the_loop_unfixed(closed):
    closed["info"][SPARK_OUTCOME_KEY] |= {"final_status": "failed", "final_correct": False}
    facts = episode_facts(closed)
    assert facts["closes_loop"] and not facts["fixed"]


def test_a_slow_start_is_fixed_only_within_the_slow_factor_of_the_best_time(closed):
    """A slow start runs correctly already, so a correct last rerun fixes it only as fast as the grader asks."""
    outcome = closed["info"][SPARK_OUTCOME_KEY]
    outcome |= {"task": "slow", "best_job_wall_s": 10.0, "final_job_wall_s": 10.0 * SLOW_FIXED_FACTOR}
    assert episode_facts(closed)["fixed"]
    outcome["final_job_wall_s"] += 0.1
    facts = episode_facts(closed)
    assert facts["closes_loop"] and facts["judged"]["final_correct"] and not facts["fixed"]


def test_an_unchanged_rerun_of_a_slow_start_closes_the_loop_and_fixes_nothing(tmp_path, monkeypatch):
    slow = next(row for row in _eval_rows() if row["task"] == "slow")
    rows = tmp_path / "rows.jsonl"
    rows.write_text(f"{json.dumps(slow)}\n", encoding="utf-8")
    path = tmp_path / "trajectories.jsonl"
    monkeypatch.setattr(scripted_episodes, "configure_cli_logging", lambda: None)
    scripted_episodes.main(
        [
            "--env_kwargs",
            json.dumps(REPLAY),
            "--dataset",
            str(rows),
            "--start",
            "any",
            "--save_trajectories",
            str(path),
        ]
    )
    _, (record,) = read_trajectories_jsonl(str(path))
    facts = episode_facts(record)
    assert record["id"] == slow["spark_job_id"] and record["info"][SPARK_OUTCOME_KEY]["task"] == "slow"
    assert facts["closes_loop"] and facts["judged"]["completed"] and facts["judged"]["final_correct"]
    assert not facts["fixed"]


def test_an_episode_whose_line_records_no_reward_terms_carries_no_objective_and_leaves_the_mean_unknown(closed):
    graded = copy.deepcopy(closed)
    del closed["info"][REWARD_COMPONENTS_KEY]
    facts = episode_facts(closed)
    assert facts["judged"]["objective"] is None and facts["fixed"]
    assert build_report({}, [graded, closed])["totals"]["mean_objective"] is None
    objective = graded["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]
    assert build_report({}, [graded])["totals"]["mean_objective"] == pytest.approx(objective)


def test_the_mean_objective_is_over_the_judged_episodes_the_environment_did_not_grade_invalid(closed):
    """An unfinished episode counts at the 0 it scored; one graded invalid, or lost by its driver, not at all."""
    objective = closed["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]
    unfinished = copy.deepcopy(closed)
    unfinished["info"][COMPLETED_KEY] = False
    unfinished["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] = 0.0
    invalid = copy.deepcopy(closed)
    invalid["info"] |= {EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: "Spark service error: Unknown job"}
    invalid["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] = 0.25
    lost = copy.deepcopy(closed)
    lost[GENERATION_ERROR_KEY] = "APIConnectionError: Connection error."
    lost["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] = 0.5
    totals = build_report({}, [closed, unfinished, invalid, lost])["totals"]
    assert (totals["judged"], totals["invalid"], totals["generation_errors"]) == (3, 1, 1)
    assert totals["mean_objective"] == pytest.approx(objective / 2)


def test_the_report_totals_each_group_apart_under_its_name_and_the_groups_add_up_to_the_run(closed):
    other = copy.deepcopy(closed)
    other["group"] = f"{closed['group']}-other"
    other["info"][SPARK_OUTCOME_KEY] |= {"final_status": "failed", "final_correct": False}
    other["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] = 0.0
    ungrouped = copy.deepcopy(closed)
    ungrouped["group"] = None
    report = build_report({}, [closed, other, copy.deepcopy(closed), ungrouped])
    by_group = report["by_group"]
    assert list(by_group) == sorted([closed["group"], other["group"], "None"])
    assert by_group[other["group"]] == build_report({}, [other])["totals"]
    assert (by_group[closed["group"]]["episodes"], by_group[closed["group"]]["fixed"]) == (2, 2)
    assert by_group["None"]["episodes"] == 1
    for key, total in report["totals"].items():
        if key != "mean_objective":
            assert sum(group[key] for group in by_group.values()) == total, key
    objective = closed["info"][REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]
    assert by_group[closed["group"]]["mean_objective"] == pytest.approx(objective)
    assert by_group[other["group"]]["mean_objective"] == 0.0


def _call(call_id, name, arguments="{}"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _result(call_id, name, content):
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def test_a_record_shaped_as_a_served_model_writes_one_closes_the_loop_on_its_one_spark_run(closed):
    """Several calls a turn, refused calls, a turn cut inside its call, empty turns and the nudges after them, as a
    served model's episodes hold them: the calls of the cut turn never ran, only the rerun whose result is no tool
    error ran Spark, and the turn after its result answers it."""
    task = closed["messages"][0]
    first = [_call("c1", "get_summary"), _call("c2", "show_plan", '{"key": "x"}'), _call("c3", "rerun", '{"a": 1}')]
    closed["messages"] = [
        task,
        {"role": "assistant", "content": "", "tool_calls": first},
        _result("c1", "get_summary", "Job: agg_skew. Groups 4M rows by k."),
        _result("c2", "show_plan", f"{TOOL_ERROR_PREFIX}show_plan: got an unexpected keyword argument 'key'"),
        _result("c3", "rerun", f"{TOOL_ERROR_PREFIX}rerun: got an unexpected keyword argument 'a'"),
        {"role": "assistant", "content": "<tool_call>\n<function=rerun>", "cut_tool_calls": [_call("c4", "rerun")]},
        {"role": "user", "content": "Your previous turn reached its length limit while writing a tool call."},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Your previous turn ended without a tool call or an answer."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c5", "apply_rewrite", '{"rewrite": "salted"}'), _call("c6", "rerun")],
        },
        _result("c5", "apply_rewrite", "Code set to rewrite salted (was original)."),
        _result("c6", "rerun", "Rerun #1 with code rewrite salted: success, correct result."),
        {"role": "assistant", "content": "The salted rewrite spreads the hot key, so the job finishes."},
    ]
    facts = episode_facts(closed)
    assert facts["tool_calls"] == {
        "count": 5,
        "names": ["get_summary", "show_plan", "rerun", "apply_rewrite", "rerun"],
    }
    assert facts["observations"] == {"count": 5}
    assert facts["spark_runs"] == {"count": 1, "answered": True, "outcome_reruns": 1}
    assert facts["closes_loop"] and facts["fixed"]
    answer = closed["messages"].pop()
    assert not episode_facts(closed)["closes_loop"]
    # A later Spark run whose result ends the episode leaves the loop the answered one closed.
    closed["messages"] += [
        answer,
        {"role": "assistant", "content": "", "tool_calls": [_call("c7", "rerun")]},
        _result("c7", "rerun", "Rerun #2 with code rewrite salted: success, correct result."),
    ]
    facts = episode_facts(closed)
    assert (facts["spark_runs"]["count"], facts["spark_runs"]["answered"], facts["closes_loop"]) == (2, True, True)


def test_only_a_turn_holding_text_or_a_tool_call_answers_a_spark_run(closed):
    """An empty turn after the rerun's result, here the last before the turn cap, answers nothing; a turn of only a
    tool call answers it."""
    empty = copy.deepcopy(closed)
    empty["messages"][-1:] = [
        {"role": "assistant", "content": " \n"},
        {"role": "user", "content": "Your previous turn ended without a tool call or an answer."},
    ]
    facts = episode_facts(empty)
    assert facts["spark_runs"] == {"count": 1, "answered": False, "outcome_reruns": 1}
    assert not facts["closes_loop"]
    calling = copy.deepcopy(closed)
    calling["messages"][-1] = {"role": "assistant", "content": "", "tool_calls": [_call("c9", "get_summary")]}
    assert episode_facts(calling)["spark_runs"]["answered"]
    totals = build_report({}, [closed, empty, calling])["totals"]
    assert (totals["with_spark_runs"], totals["with_answered_spark_runs"], totals["closed_loop"]) == (3, 2, 2)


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
    assert printed["env_kwargs"] == REPLAY

    del closed["info"][SPARK_OUTCOME_KEY]
    assert acceptance.main(["--trajectories", _write(tmp_path / "open.jsonl", [closed])]) == 1
    assert json.loads(capsys.readouterr().out)["totals"]["closed_loop"] == 0


def _played(record, row, outcome):
    """A copy of the fixed episode ``record`` as the episode of row ``row``, its outcome ``outcome``: fixed as it is,
    failed, lost to a generation error or graded invalid."""
    played = copy.deepcopy(record) | {"index": row, "id": f"{record['id']}#{row}"}
    if outcome == "failed":
        played["info"][SPARK_OUTCOME_KEY] |= {"final_status": "failed", "final_correct": False}
    elif outcome == "lost":
        played |= {GENERATION_ERROR_KEY: "APIConnectionError: Connection error.", "reward": None, "success": None}
    elif outcome == "invalid":
        played["info"] |= {EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: "Spark service error"}
    return played


def _write_run_directory(directory, meta, records):
    """A finished scripted run's directory: its run record, ``records`` after ``meta`` as its trajectories, and the
    report the check makes of them."""
    directory.mkdir()
    lines = [meta, *records]
    (directory / "trajectories.jsonl").write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    (directory / "report.json").write_text(json.dumps(build_report(meta, records)), encoding="utf-8")
    record = {"commit": "0" * 40, "policy": "scripted", "finished": True, "acceptance_error": None}
    (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


def test_the_comparison_reads_the_checks_reports_and_leaves_rows_it_did_not_score_out_of_its_verdict(
    scripted_file, tmp_path
):
    """Five rows of the scripted episode, the second run's fixed where the first's failed, failed where it fixed,
    fixed as it did, lost to a generation error, and graded invalid."""
    meta, (closed,) = read_trajectories_jsonl(str(scripted_file))
    outcomes = {
        "base": ["failed", "fixed", "fixed", "fixed", "failed"],
        "sft": ["fixed", "failed", "fixed", "lost", "invalid"],
    }
    runs = []
    for label, played in outcomes.items():
        records = [_played(closed, row, outcome) for row, outcome in enumerate(played)]
        runs.append(compare_runs.read_run(label, _write_run_directory(tmp_path / label, meta, records)))
    compare_runs.reject_incomparable_runs(runs)
    comparison = compare_runs.build_comparison(runs)
    ids = [f"{closed['id']}#{row}" for row in range(5)]
    assert comparison["runs"]["sft"]["versus_reference"] == {
        "better": 1,
        "same": 1,
        "worse": 1,
        "unscored": 2,
        "better_ids": [ids[0]],
        "worse_ids": [ids[1]],
        "unscored_ids": [ids[3], ids[4]],
    }
    totals = comparison["runs"]["sft"]["totals"]
    assert (totals["judged"], totals["invalid"], totals["generation_errors"], totals["fixed"]) == (4, 1, 1, 2)
    table = compare_runs.format_comparison(comparison).split("\n\n")[-1].splitlines()
    rows = {name: cells for name, *cells in (line.rsplit(maxsplit=2) for line in table[1:])}
    assert rows[f"{closed['group']} fixed"] == ["3/5", "2/5"]
    assert rows[f"{closed['group']} scored"] == ["5/5", "3/5"]


def test_a_file_without_the_meta_line_is_refused(closed, tmp_path, monkeypatch):
    monkeypatch.setattr(acceptance, "configure_cli_logging", lambda: None)
    path = tmp_path / "episodes.jsonl"
    path.write_text(f"{json.dumps(closed)}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not open with a meta line"):
        acceptance.main(["--trajectories", str(path)])


def test_the_scripted_rows_are_the_first_the_start_admits_in_file_order_and_0_takes_every_one():
    rows = _eval_rows()
    faults = [row for row in rows if row["fault"] != "none"]
    assert 0 < len(faults) < len(rows)
    assert select_scripted_rows(rows, "fault", 2) == faults[:2]
    assert select_scripted_rows(rows, "fault", 0) == faults
    assert select_scripted_rows(rows, "any", 3) == rows[:3]
    assert select_scripted_rows(rows, "any", 0) == rows


@pytest.mark.parametrize("start", ["fault", "any"])
def test_every_row_the_start_admits_is_played_and_one_more_or_a_negative_count_is_refused(start):
    rows = _eval_rows()
    admitted = [row for row in rows if start == "any" or row["fault"] != "none"]
    assert select_scripted_rows(rows, start, len(admitted)) == admitted
    refusal = (
        f"--num_examples {len(admitted) + 1}: --start {start} admits {len(admitted)} of the {len(rows)} rows; pass "
        f"--num_examples {len(admitted)} or fewer, or 0 to play every one"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        select_scripted_rows(rows, start, len(admitted) + 1)
    with pytest.raises(ValueError, match="--num_examples -1: pass how many rows to play"):
        select_scripted_rows(rows, start, -1)


def test_rows_none_of_which_the_start_admits_are_refused_whatever_the_count():
    configs = [row for row in _eval_rows() if row["fault"] == "none"]
    refusal = f"--start fault admits none of the {len(configs)} rows: pass another --start, or a --dataset"
    for count in (0, 1):
        with pytest.raises(ValueError, match=re.escape(refusal)) as refused:
            select_scripted_rows(configs, "fault", count)
        assert "--num_examples" not in str(refused.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
