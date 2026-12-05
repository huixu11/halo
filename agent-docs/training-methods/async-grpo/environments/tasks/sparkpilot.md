# SparkPilot Environment

`SparkPilotEnvironment` exposes the SparkPilot tools through Halo's native tool-use protocol. It uses an injected async `SparkToolsClient`; the environment does not define a network endpoint or transport.

The client implements `get_summary`, `show_plan`, `set_config`, `rerun` and `aclose`. Its methods receive the active `job_id` from the episode context. `rerun` also receives an idempotency key for retries within one client request. Client methods return tool-message text and raise `SparkToolError` with a safe message for expected API failures.

The model never supplies `job_id`. Each dataset row must include `spark_job_id`, and the environment refuses a row without it. The client factory creates one client per environment actor, so the client must support concurrent async calls and release its resources in `aclose`.

`set_config` exposes only the keys declared in `config_options`. Each option declares a scalar type and may set a minimum, maximum or enum. Halo checks the value before calling the client; the Spark service must validate it again.

Register the environment from a training wrapper so its client factory is available on every Ray node:

```python
from halo.environments.tasks.sparkpilot import (
    SparkConfigOption,
    SparkPilotEnvironment,
)
from halo.environments.registry import register_environment

build_client = ...  # Import the project-specific async client factory here.

config_options = {
    "batch_size": SparkConfigOption(
        value_type="integer",
        description="Positive batch size",
        minimum=1,
        maximum=16,
    )
}
register_environment(
    "sparkpilot",
    lambda config: SparkPilotEnvironment(
        client_factory=build_client,
        config_options=config_options,
        **config,
    ),
)
```

Set `environment_type: sparkpilot` in the training config, and include `spark_job_id` in the script's `context_fields`. The client factory and its imports must be available on every actor node ([Custom Environments](../custom.md#register-it)).

This adapter is ready for a concrete client implementation. It does not connect to Spark until that client is provided.
