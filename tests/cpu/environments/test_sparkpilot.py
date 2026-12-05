#!/usr/bin/env python
import asyncio
import json

import pytest

from halo.environments.registry import build_environment, register_environment
from halo.environments.tasks.sparkpilot import (
    SparkConfigOption,
    SparkPilotEnvironment,
    SparkToolError,
)


class FakeSparkClient:
    def __init__(self):
        self.calls = []
        self.closed = False

    async def get_summary(self, *, job_id):
        self.calls.append(("get_summary", job_id))
        return "summary"

    async def show_plan(self, *, job_id):
        self.calls.append(("show_plan", job_id))
        return "plan"

    async def set_config(self, *, job_id, key, value):
        self.calls.append(("set_config", job_id, key, value))
        return "configured"

    async def rerun(self, *, job_id, idempotency_key):
        self.calls.append(("rerun", job_id, idempotency_key))
        return "rerun"

    async def aclose(self):
        self.closed = True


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
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        tool_names = [tool["function"]["name"] for tool in env.get_tools_schema()]
        config_schema = next(tool for tool in env.get_tools_schema() if tool["function"]["name"] == "set_config")
        properties = config_schema["function"]["parameters"]["properties"]

        assert tool_names == ["get_summary", "show_plan", "set_config", "rerun"]
        assert "job_id" not in properties
        assert properties["key"]["enum"] == ["batch_size"]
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

        await invoke("set_config", {"key": "batch_size", "value": 17})
        assert len(client.calls) == 4
        assert "at most 16" in env.get_trajectories(episode_ids)[0].messages[-1].content

        env.close()
        await asyncio.sleep(0)
        assert client.closed

    asyncio.run(run())


def test_sparkpilot_rejects_missing_job_id_and_invalid_client(spark_config_options):
    client = FakeSparkClient()
    env = SparkPilotEnvironment(client_factory=lambda: client, config_options=spark_config_options)
    with pytest.raises(ValueError, match="spark_job_id"):
        env.reset(["Run this job"], [{}])

    class InvalidClient:
        pass

    with pytest.raises(TypeError, match="missing callable methods"):
        SparkPilotEnvironment(
            client_factory=InvalidClient,
            config_options=spark_config_options,
        )


def test_sparkpilot_registration_builds_per_actor_environment(isolated_registry, spark_config_options):
    client = FakeSparkClient()
    register_environment(
        "sparkpilot",
        lambda config: SparkPilotEnvironment(
            client_factory=lambda: client,
            config_options=spark_config_options,
            **config,
        ),
    )
    env = build_environment("sparkpilot", {"max_turns": 2})
    assert isinstance(env, SparkPilotEnvironment)
    assert env.client is client


def test_sparkpilot_api_errors_are_reported_as_tool_errors(spark_config_options):
    class FailingClient(FakeSparkClient):
        async def get_summary(self, *, job_id):
            raise SparkToolError("Spark job is unavailable")

    async def run():
        env = SparkPilotEnvironment(
            client_factory=FailingClient,
            config_options=spark_config_options,
        )
        episode_ids, _ = await env.reset_async(["Run this job"], [{"spark_job_id": "job-17"}])
        await env.step_async(
            episode_ids,
            [""],
            [{"tool_calls": [_tool_call("get_summary")]}],
        )
        assert "Spark job is unavailable" in env.get_trajectories(episode_ids)[0].messages[-1].content

    asyncio.run(run())
