#!/usr/bin/env python
import asyncio
import json

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.registry import build_environment, register_environment
from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.tasks.sparkpilot import (
    SPARK_OUTCOME_KEY,
    SparkConfigOption,
    SparkInfraError,
    SparkPilotEnvironment,
    SparkToolError,
    resolve_config_value,
    sparkpilot_score,
)


class FakeSparkClient:
    def __init__(self):
        self.calls = []
        self.closed = False

        self.sessions = []
        self.released = []
        self.outcomes = {}  # session_id -> outcome()

    async def get_summary(self, *, job_id, session_id):
        self.calls.append(("get_summary", job_id))
        self.sessions.append(session_id)
        return "summary"

    async def show_plan(self, *, job_id, session_id):
        self.calls.append(("show_plan", job_id))
        self.sessions.append(session_id)
        return "plan"

    async def inspect_skew(self, *, job_id, session_id):
        self.calls.append(("inspect_skew", job_id))
        self.sessions.append(session_id)
        return "skew"

    async def apply_rewrite(self, *, job_id, session_id, rewrite):
        self.calls.append(("apply_rewrite", job_id, rewrite))
        self.sessions.append(session_id)
        return "rewritten"

    async def set_config(self, *, job_id, session_id, key, value):
        self.calls.append(("set_config", job_id, key, value))
        self.sessions.append(session_id)
        return "configured"

    async def rerun(self, *, job_id, session_id, idempotency_key):
        self.calls.append(("rerun", job_id, idempotency_key))
        self.sessions.append(session_id)
        return "rerun"

    async def escalate(self, *, job_id, session_id, reason):
        self.calls.append(("escalate", job_id, reason))
        self.sessions.append(session_id)
        return "escalated"

    async def release(self, *, session_id):
        self.released.append(session_id)

    async def aclose(self):
        self.closed = True

    def outcome(self, *, job_id, session_id):
        self.calls.append(("outcome", job_id))
        return self.outcomes.get(session_id, {"final_correct": False})


REWRITE_OPTIONS = ("none", "salt_keys")


@pytest.fixture
def spark_config_options():
    return {
        "batch_size": SparkConfigOption(
            value_type="integer",
            description="Positive batch size",
            minimum=1,
            maximum=16,
        )
    }


def _tool_call(name, arguments=None):
    return {
        "id": f"call-{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


def test_sparkpilot_tools_use_episode_job_and_validate_config(spark_config_options):
    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client,
            config_options=spark_config_options,
            rewrite_options=REWRITE_OPTIONS,
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        tool_names = [tool["function"]["name"] for tool in env.get_tools_schema()]
        config_schema = next(tool for tool in env.get_tools_schema() if tool["function"]["name"] == "set_config")
        properties = config_schema["function"]["parameters"]["properties"]

        assert tool_names == [
            "get_summary",
            "show_plan",
            "inspect_skew",
            "set_config",
            "apply_rewrite",
            "rerun",
            "escalate",
        ]
        assert "job_id" not in properties
        assert properties["key"]["enum"] == ["batch_size"]
        rewrite_schema = next(tool for tool in env.get_tools_schema() if tool["function"]["name"] == "apply_rewrite")
        assert rewrite_schema["function"]["parameters"]["properties"]["rewrite"]["enum"] == ["none", "salt_keys"]
        assert "maximum 16" in properties["key"]["description"]

        async def invoke(name, arguments=None):
            await env.step_async(
                episode_ids,
                [""],
                [{"tool_calls": [_tool_call(name, arguments)]}],
            )
            return env.get_trajectories(episode_ids)[0].messages[-1].content

        assert await invoke("get_summary") == "summary"
        assert await invoke("show_plan") == "plan"
        assert await invoke("set_config", {"key": "batch_size", "value": 8}) == "configured"
        assert await invoke("rerun") == "rerun"
        assert [call[:2] for call in client.calls[:3]] == [
            ("get_summary", "job-17"),
            ("show_plan", "job-17"),
            ("set_config", "job-17"),
        ]
        assert client.calls[2][2:] == ("batch_size", 8)
        assert client.calls[3][0:2] == ("rerun", "job-17")
        assert client.calls[3][2]
        assert len(set(client.sessions)) == 1

        await invoke("set_config", {"key": "batch_size", "value": 17})
        assert len(client.calls) == 4
        assert "at most 16" in env.get_trajectories(episode_ids)[0].messages[-1].content

        assert await invoke("inspect_skew") == "skew"
        assert await invoke("apply_rewrite", {"rewrite": "salt_keys"}) == "rewritten"
        assert client.calls[4:] == [("inspect_skew", "job-17"), ("apply_rewrite", "job-17", "salt_keys")]
        await invoke("apply_rewrite", {"rewrite": "repartition_by_key"})
        assert len(client.calls) == 6
        assert "must be one of none, salt_keys" in env.get_trajectories(episode_ids)[0].messages[-1].content

        env.close()
        await asyncio.sleep(0)
        assert client.closed

    asyncio.run(run())


@pytest.mark.parametrize(
    ("value_type", "text", "expected"),
    [
        ("integer", "32", 32),
        ("integer", " 200\n", 200),
        ("integer", "-4", -4),
        ("integer", "8.0", 8.0),  # a float, which the integer check then refuses
        ("number", "2.5", 2.5),
        ("number", "8", 8),
        ("boolean", "true", True),
        ("boolean", "False", False),
        ("boolean", " TRUE ", True),
    ],
)
def test_text_spelling_a_typed_value_resolves_to_that_value(value_type, text, expected):
    resolved = resolve_config_value(value_type, text)
    assert resolved == expected and type(resolved) is type(expected)


@pytest.mark.parametrize(
    ("value_type", "value"),
    [
        ("integer", '"32"'),  # a JSON string, not a number
        ("integer", "integer"),
        ("integer", ""),
        ("integer", "true"),
        ("integer", "[32]"),
        pytest.param("integer", "[" * 100_000, id="nesting-past-the-recursion-limit"),
        ("number", "NaN"),  # Python's json reads it, JSON has no such number
        ("number", "Infinity"),
        ("number", "1e400"),  # past the float range
        ("boolean", "yes"),
        ("boolean", "1"),
        ("string", "32"),
        ("integer", 32),
        ("boolean", True),
    ],
)
def test_other_values_resolve_as_given(value_type, value):
    assert resolve_config_value(value_type, value) is value


def test_sparkpilot_set_config_passes_the_client_the_typed_value_of_text(spark_config_options):
    """An engine's tool parser passes ``value`` as text: the client gets the value the text spells, or nothing."""

    async def run():
        client = FakeSparkClient()
        options = {**spark_config_options, "adaptive": SparkConfigOption(value_type="boolean", description="AQE")}
        env = SparkPilotEnvironment(
            client_factory=lambda: client, config_options=options, rewrite_options=REWRITE_OPTIONS
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])

        async def set_config(key, value):
            arguments = {"key": key, "value": value}
            await env.step_async(episode_ids, [""], [{"tool_calls": [_tool_call("set_config", arguments)]}])
            return env.get_trajectories(episode_ids)[0].messages[-1].content

        assert await set_config("batch_size", "8") == "configured"
        assert await set_config("adaptive", "True") == "configured"
        assert client.calls == [("set_config", "job-17", "batch_size", 8), ("set_config", "job-17", "adaptive", True)]
        assert [type(call[3]) for call in client.calls] == [int, bool]

        assert "batch_size must be integer, got str" in await set_config("batch_size", "eight")
        assert "batch_size must be integer, got float" in await set_config("batch_size", "8.0")
        assert "batch_size must be at most 16" in await set_config("batch_size", "17")
        assert "adaptive must be boolean, got str" in await set_config("adaptive", "yes")
        assert len(client.calls) == 2

        env.close()
        await asyncio.sleep(0)

    asyncio.run(run())


def test_sparkpilot_rollouts_of_one_row_get_their_own_sessions(spark_config_options):
    """A GRPO group resets one row several times: one spark_job_id, one session per episode."""

    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
        )
        episode_ids, _ = await env.reset_async(["Run this job"] * 2, [{"spark_job_id": "job-17"}] * 2)
        await env.step_async(
            episode_ids,
            ["", ""],
            [{"tool_calls": [_tool_call("get_summary")]}] * 2,
        )
        assert [call[1] for call in client.calls] == ["job-17", "job-17"]
        assert len(set(client.sessions)) == 2

        env.cleanup(episode_ids)
        await asyncio.sleep(0)
        assert sorted(client.released) == sorted(client.sessions)

    asyncio.run(run())


def test_sparkpilot_rejects_missing_job_id_and_invalid_client(spark_config_options):
    client = FakeSparkClient()
    env = SparkPilotEnvironment(
        client_factory=lambda: client, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
    )
    with pytest.raises(ValueError, match="spark_job_id"):
        env.reset(["Run this job"], [{}])

    class InvalidClient:
        pass

    with pytest.raises(TypeError, match="missing callable methods"):
        SparkPilotEnvironment(
            client_factory=InvalidClient,
            config_options=spark_config_options,
            rewrite_options=REWRITE_OPTIONS,
        )


def test_sparkpilot_rewrite_options_must_name_the_original_code(spark_config_options):
    with pytest.raises(ValueError, match="must include 'none'"):
        SparkPilotEnvironment(
            client_factory=FakeSparkClient, config_options=spark_config_options, rewrite_options=("salt_keys",)
        )


def test_sparkpilot_registration_builds_per_actor_environment(isolated_registry, spark_config_options):
    client = FakeSparkClient()
    register_environment(
        "sparkpilot",
        lambda config: SparkPilotEnvironment(
            client_factory=lambda: client,
            config_options=spark_config_options,
            rewrite_options=REWRITE_OPTIONS,
            **config,
        ),
        override=True,
    )
    env = build_environment("sparkpilot", {"max_turns": 2})
    assert isinstance(env, SparkPilotEnvironment)
    assert env.client is client


def test_sparkpilot_api_errors_are_reported_as_tool_errors(spark_config_options):
    class FailingClient(FakeSparkClient):
        async def get_summary(self, *, job_id, session_id):
            raise SparkToolError("Spark job is unavailable")

    async def run():
        env = SparkPilotEnvironment(
            client_factory=FailingClient,
            config_options=spark_config_options,
            rewrite_options=REWRITE_OPTIONS,
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        await env.step_async(
            episode_ids,
            [""],
            [{"tool_calls": [_tool_call("get_summary")]}],
        )
        assert "Spark job is unavailable" in env.get_trajectories(episode_ids)[0].messages[-1].content

    asyncio.run(run())


def test_sparkpilot_score_pays_a_correct_last_rerun_by_its_speed():
    assert sparkpilot_score({"final_correct": False, "final_job_wall_s": 3.0, "best_job_wall_s": 3.0}) == 0.0
    assert sparkpilot_score({"final_correct": True, "final_job_wall_s": 3.0, "best_job_wall_s": 3.0}) == 1.0
    assert sparkpilot_score({"final_correct": True, "final_job_wall_s": 6.0, "best_job_wall_s": 3.0}) == 0.75
    assert sparkpilot_score({"final_correct": True, "final_job_wall_s": 2.0, "best_job_wall_s": 3.0}) == 1.0
    assert sparkpilot_score({"final_correct": True, "final_job_wall_s": 6.0, "best_job_wall_s": None}) == 0.5


def test_sparkpilot_score_pays_escalation_only_without_a_fix_within_budget():
    assert sparkpilot_score({"escalated": True, "fixable": False, "final_correct": False}) == 1.0
    assert sparkpilot_score({"escalated": True, "fixable": True, "final_correct": True, "final_job_wall_s": 3.0}) == 0
    assert sparkpilot_score({"escalated": False, "fixable": False, "final_correct": False}) == 0.0


def test_sparkpilot_score_pays_a_slow_start_only_for_the_time_it_gained():
    slow = {"task": "slow", "start_cell_job_wall_s": 9.0, "best_job_wall_s": 3.0, "final_correct": True}
    assert sparkpilot_score(slow | {"final_job_wall_s": 9.0}) == 0.0  # no faster than the start
    assert sparkpilot_score(slow | {"final_job_wall_s": 12.0}) == 0.0  # slower than the start
    assert sparkpilot_score(slow | {"final_job_wall_s": 6.0}) == 0.25  # half the gap closed
    assert sparkpilot_score(slow | {"final_job_wall_s": 3.0}) == 0.5
    assert sparkpilot_score(slow | {"final_job_wall_s": 2.0}) == 0.5
    assert sparkpilot_score(slow | {"final_job_wall_s": 3.0, "final_correct": False}) == 0.0
    assert sparkpilot_score(slow | {"final_job_wall_s": 3.0, "escalated": True, "fixable": False}) == 0.0
    with pytest.raises(ValueError, match="slow start must take longer"):
        sparkpilot_score(slow | {"start_cell_job_wall_s": 3.0, "final_job_wall_s": 3.0})


def test_sparkpilot_escalate_ends_the_episode_completed(spark_config_options):
    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
        )
        (episode_id,), _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-3"}])
        session_id = env.get_trajectories([episode_id])[0].info["spark_session_id"]
        client.outcomes[session_id] = {"escalated": True, "fixable": False, "final_correct": False}

        (step,) = await env.step_async([episode_id], [""], [{"tool_calls": [_tool_call("escalate", {"reason": " "})]}])
        assert not step.done, "an escalation without a reason is refused and the episode goes on"
        assert ("escalate", "job-3", " ") not in client.calls

        (step,) = await env.step_async(
            [episode_id], [""], [{"tool_calls": [_tool_call("escalate", {"reason": "needs more memory"})]}]
        )
        assert step.done and step.trajectory.info[COMPLETED_KEY]
        assert ("escalate", "job-3", "needs more memory") in client.calls
        assert env._grade_episode(step.trajectory).objective == 1.0
        env.close()
        await asyncio.sleep(0)

    asyncio.run(run())


def test_sparkpilot_grades_each_episode_by_its_own_outcome(spark_config_options):
    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
        )
        episode_ids, _ = await env.reset_async(["Run this job"] * 2, [{"spark_job_id": "job-17"}] * 2)
        fixed, unfixed = env.get_trajectories(episode_ids)
        client.outcomes[fixed.info["spark_session_id"]] = {
            "final_correct": True,
            "final_job_wall_s": 4.0,
            "best_job_wall_s": 2.0,
        }
        for trajectory in (fixed, unfixed):
            trajectory.info[COMPLETED_KEY] = True
        assert env._grade_episode(fixed).objective == 0.75
        assert env._grade_episode(unfixed).objective == 0.0
        assert ("outcome", "job-17") in client.calls

        (unfinished,) = env.get_trajectories(
            (await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}]))[0]
        )
        assert env._grade_episode(unfinished).objective == 0.0

    asyncio.run(run())


def test_sparkpilot_infra_error_makes_the_episode_invalid(spark_config_options):
    class MissingJobClient(FakeSparkClient):
        async def get_summary(self, *, job_id, session_id):
            raise SparkInfraError("No recorded run for this job.")

    async def run():
        env = SparkPilotEnvironment(
            client_factory=MissingJobClient, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        await env.step_async(episode_ids, [""], [{"tool_calls": [_tool_call("get_summary")]}])
        trajectory = env.get_trajectories(episode_ids)[0]
        assert "No recorded run" in trajectory.messages[-1].content
        trajectory.info[COMPLETED_KEY] = True
        assert env._grade_episode(trajectory).objective == 0.0
        assert trajectory.info[EPISODE_INVALID_KEY]

    asyncio.run(run())


_FIXED_OUTCOME = {"final_correct": True, "final_job_wall_s": 4.0, "best_job_wall_s": 2.0, "reruns": 1}


def test_sparkpilot_keeps_a_finished_episodes_outcome_through_the_eval_record(spark_config_options):
    """Kept past the grading payload drop at the episode's end and in the record the eval writes."""

    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client, config_options=spark_config_options, rewrite_options=REWRITE_OPTIONS
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        client.outcomes[env.get_trajectories(episode_ids)[0].info["spark_session_id"]] = _FIXED_OUTCOME
        await env.step_async(episode_ids, [""], [{"tool_calls": [_tool_call("rerun")]}])
        (step,) = await env.step_async(episode_ids, ["Fixed: reran it."], [{}])
        assert step.done and step.trajectory.info[COMPLETED_KEY]
        assert step.trajectory.info[SPARK_OUTCOME_KEY] == _FIXED_OUTCOME
        assert serialize_trajectory(step.trajectory)["info"][SPARK_OUTCOME_KEY] == _FIXED_OUTCOME

    asyncio.run(run())


def test_sparkpilot_keeps_the_outcome_of_an_episode_cut_off_unfinished(spark_config_options):
    """An episode past its turn cap is graded 0 and still keeps what its last rerun did."""

    async def run():
        client = FakeSparkClient()
        env = SparkPilotEnvironment(
            client_factory=lambda: client,
            config_options=spark_config_options,
            rewrite_options=REWRITE_OPTIONS,
            max_turns=1,
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        client.outcomes[env.get_trajectories(episode_ids)[0].info["spark_session_id"]] = _FIXED_OUTCOME
        (step,) = await env.step_async(episode_ids, [""], [{"tool_calls": [_tool_call("rerun")]}])
        assert step.done and step.truncated and not step.trajectory.info[COMPLETED_KEY]
        assert step.trajectory.info[SPARK_OUTCOME_KEY] == _FIXED_OUTCOME
        assert env._grade_episode(step.trajectory).objective == 0.0

    asyncio.run(run())


async def _grade(config_options, *, completed, infra_error, outcome):
    """Grades one episode after a get_summary call that hit ``infra_error`` when one is given, its client's outcome()
    returning ``outcome``, or raising it when it is an exception."""

    class Client(FakeSparkClient):
        async def get_summary(self, *, job_id, session_id):
            if infra_error is not None:
                raise SparkInfraError(infra_error)
            return await super().get_summary(job_id=job_id, session_id=session_id)

        def outcome(self, *, job_id, session_id):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    env = SparkPilotEnvironment(client_factory=Client, config_options=config_options, rewrite_options=REWRITE_OPTIONS)
    episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
    await env.step_async(episode_ids, [""], [{"tool_calls": [_tool_call("get_summary")]}])
    (trajectory,) = env.get_trajectories(episode_ids)
    trajectory.info[COMPLETED_KEY] = completed
    return env._grade_episode(trajectory), trajectory.info


@pytest.mark.parametrize(
    ("completed", "infra_error", "outcome", "objective", "invalid_reason"),
    [
        (False, None, _FIXED_OUTCOME, 0.0, None),
        (False, None, SparkToolError("Spark service client is closed"), 0.0, None),
        (False, "No recorded run.", SparkInfraError("Unknown Spark job"), 0.0, None),
        (True, "No recorded run.", _FIXED_OUTCOME, 0.0, "Spark service error: No recorded run."),
        (True, "No recorded run.", SparkInfraError("Unknown Spark job"), 0.0, "Spark service error: No recorded run."),
        (True, None, SparkInfraError("Unknown Spark job"), 0.0, "Spark service error: Unknown Spark job"),
        (True, None, _FIXED_OUTCOME, 0.75, None),
    ],
)
def test_sparkpilot_keeps_the_outcome_without_changing_any_grade(
    spark_config_options, completed, infra_error, outcome, objective, invalid_reason
):
    """An unfinished episode scores 0, a flagged Spark service error grades invalid, an outcome the service cannot
    give grades invalid, any other finished episode scores its outcome; the outcome is kept whenever there is one."""
    grade, info = asyncio.run(
        _grade(spark_config_options, completed=completed, infra_error=infra_error, outcome=outcome)
    )
    assert grade.objective == objective
    assert info.get(EPISODE_INVALID_REASON_KEY) == invalid_reason
    assert bool(info.get(EPISODE_INVALID_KEY)) == (invalid_reason is not None)
    assert info.get(SPARK_OUTCOME_KEY) == (None if isinstance(outcome, Exception) else outcome)


@pytest.mark.parametrize(
    ("completed", "failure"),
    [(True, SparkToolError("Spark service client is closed")), (False, RuntimeError("the client broke"))],
)
def test_sparkpilot_an_outcome_failure_the_grade_does_not_pass_over_raises(spark_config_options, completed, failure):
    """A finished episode turns only a Spark service error into an invalid grade, and an unfinished one passes over
    only an error the client reports; any other failure surfaces."""
    with pytest.raises(type(failure), match=str(failure)):
        asyncio.run(_grade(spark_config_options, completed=completed, infra_error=None, outcome=failure))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
