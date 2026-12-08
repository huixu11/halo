# SparkPilot Environment

`SparkPilotEnvironment` exposes the SparkPilot tools through Halo's native tool-use protocol. It uses an injected async `SparkToolsClient`; the environment does not define a network endpoint or transport.

The client implements `get_summary`, `show_plan`, `inspect_skew`, `set_config`, `apply_rewrite`, `rerun`, `escalate`, `release`, `aclose` and the synchronous `outcome`, which the environment reads to grade the episode. `apply_rewrite` takes a `rewrite` name from the job's fixed menu, which `get_summary` lists; the client validates it. The seven tool methods receive the active `job_id` from the episode context and a `session_id` the environment creates for each episode. `rerun` also receives an idempotency key for retries within one client request. Client methods return tool-message text and raise `SparkToolError` with a safe message for expected API failures.

The model never supplies `job_id` or `session_id`. Each dataset row must include `spark_job_id`, and the environment refuses a row without it. Every rollout of a GRPO group shares its row's `job_id`, so the client keeps per-episode state (the current config and rewrite, the reruns) by `session_id`. The environment calls `release(session_id=...)` when it drops the episode. The client factory creates one client per environment actor, so the client must support concurrent async calls and release its resources in `aclose`.

`set_config` exposes only the keys declared in `config_options`. Each option declares a scalar type and may set a minimum, maximum or enum. Halo checks the value before calling the client; the Spark service must validate it again.

`sparkpilot` is a built-in environment type. It runs on the Spark service in `halo/environments/tasks/sparkpilot_service/`: a replay client over real Spark runs recorded on Modal (three jobs, each with a fixed menu of code rewrites and two injected faults), packaged in its `data/` directory, so no Spark is needed during training. Its `API.md` is the client contract and `SCHEMA.md` the record format.

Set `environment_type: sparkpilot` in the training config, use `sparkpilot_service/data/sparkpilot_train.jsonl` as the dataset (`sparkpilot_train.eval.jsonl` for eval), and include `spark_job_id` in the script's `context_fields`. `environment_kwargs` may set the client's `max_reruns` (default 8), `max_spark_seconds`, `replay_seed` and `backend` (`live` runs real Spark on every rerun and needs Java 17 and pyspark on every node); the rest go to the environment.

Each dataset row carries an executor-memory budget in its `spark_job_id` (`<record_id>|budget:<memory>`): `set_config` refuses more memory, and `get_summary` states the budget. A successful `escalate` call ends the episode as completed. The environment grades each completed episode through the client's `outcome()` (`sparkpilot_score`): an escalation scores 1 when no correct code and config within the budget exists and 0 when one does; otherwise the last rerun scores 0 unless it succeeded with the job's correct result, and then 0.5 plus up to 0.5 for its time relative to the best time a correct code and config within the budget reaches. `agg_skew` has no fix at 512m, so its starts with that budget are the ones to escalate. A tool call that raises `SparkInfraError`, a failure of the Spark service rather than the model's, grades the episode invalid, so it leaves the GRPO baseline.

## Models without online RL (Nemotron-H)

Halo refuses online and async GRPO on Nemotron-H ([RL weight sync](../../../../models/nemotron-h.md#rl-weight-sync)), so SparkPilot trains there through [offline GRPO](../../../grpo/offline.md). `sparkpilot_service/offline.py` collects the rows from a served export of the model:

```bash
python -m halo.environments.tasks.sparkpilot_service.offline --base-url http://<server>:8000/v1 \
    --model <served name> --out sparkpilot_offline_grpo.jsonl
```

Offline GRPO trains every completion token, so a whole episode cannot be one completion: the model would learn to write the Spark tool outputs. Each row is one decision point instead:

- `prompt` holds the conversation up to turn t, as the environment showed it to the engine;
- `completions` holds `--group-size` sampled next turns (a tool call or the final answer), one assistant message each;
- `rewards` holds the reward of each candidate's episode, continued after it by the same policy and graded by the environment;
- `tools` holds the tool schemas, read with `tools_field: tools`.

Turn t branches off a trunk made of the first candidate of every earlier turn, for at most `--branch-turns` turns. Each branch replays the trunk into a fresh episode, and the deterministic replay backend reaches the same state. Turns the engine cut are dropped, as are episodes graded invalid; a group needs two candidates left. The collector appends to `--out`, lists each finished dataset row in `<out>.done`, and skips those rows when run again. At the default four branched turns, prompts stay under 4k tokens.

`--sft-out` also writes SFT rows from the episodes scoring at least `--sft-min-reward` (default 0.5, a correct last rerun). Each row holds one trainable assistant turn after the conversation before it, as the engine saw it, with the tool schemas in `tools`. Train it with `train_on_last_assistant_only: true`: tool results render as user turns, and earlier turns render without their reasoning. A row repeated across branches is written once.

### Nemotron 3.5 Lightning Base

The Base release ships no chat template and has not learned tool calls, so it trains in three steps:

1. Serve the instruct release, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, which has the same vocabulary and eos, and collect with `--sft-out`.
2. SFT the Base release on those rows with `examples/sft/nemotron_h/nemotron-3.5-lightning-base-sparkpilot-ep8-full.yaml`. The recipe sets `chat_template: jinja-templates/nemotron/nemotron-3.5-lightning.jinja`, a copy of the instruct release's template.
3. Serve the SFT export with `--chat-template` on the same file, collect again without `--sft-out`, and train those rows with `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-base-sparkpilot-ep8.yaml`.

Step 3 samples from the model it trains, so its groups compare that model's own turns. The rows of step 1 come from another model, so they are not used for GRPO.

## Evaluation

`sparkpilot_service/evaluate.py` runs whole episodes of a served policy on a dataset split (the eval split by default) and grades them as training does:

```bash
python -m halo.environments.tasks.sparkpilot_service.evaluate --base-url http://<server>:8000/v1 \
    --model <served name> --out sparkpilot_eval.jsonl --samples 4
```

Each episode is one line of `--out`: its score and reward, whether the last rerun was correct, its status and job time beside the best time, the final config and rewrite, the memory budget, whether a fix within it exists and whether the policy escalated, and the counts of turns, tool calls (all, and those that ran without an error), reruns and Spark seconds. A rerun of the command keeps the graded episodes and retries the ones a policy error lost. `<out>.summary.json` holds the success rate, mean score, tool-call accuracy (the calls that ran without an error over all calls), escalation recall (escalated over episodes with no fix within budget), false-escalation rate (escalated over episodes with one) and the means of the counts, overall, per job and per starting fault. Job times are averaged over correct episodes only. Its `execution` field states what a rerun was: under the default `replay` backend a run recorded on real Spark, under `live` (`--env-kwargs '{"backend": "live"}'`) a real Spark run.

## Another client

To use another client, register the environment under another name from a training wrapper, so its client factory is available on every Ray node:

```python
from halo.environments.registry import register_environment
from halo.environments.tasks.sparkpilot import SparkConfigOption, SparkPilotEnvironment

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
    "my_sparkpilot",
    lambda config: SparkPilotEnvironment(
        client_factory=build_client,
        config_options=config_options,
        **config,
    ),
)
```

The client factory and its imports must be available on every actor node ([Custom Environments](../custom.md#register-it)).
