# SparkPilot Environment

`SparkPilotEnvironment` exposes the SparkPilot tools through Halo's native tool-use protocol. It uses an injected async `SparkToolsClient`; the environment does not define a network endpoint or transport.

The client implements `get_summary`, `show_plan`, `inspect_skew`, `set_config`, `apply_rewrite`, `rerun`, `release`, `aclose` and the synchronous `outcome`, which the environment reads to grade the episode. `apply_rewrite` takes a `rewrite` name from the job's fixed menu, which `get_summary` lists; the client validates it. The six tool methods receive the active `job_id` from the episode context and a `session_id` the environment creates for each episode. `rerun` also receives an idempotency key for retries within one client request. Client methods return tool-message text and raise `SparkToolError` with a safe message for expected API failures.

The model never supplies `job_id` or `session_id`. Each dataset row must include `spark_job_id`, and the environment refuses a row without it. Every rollout of a GRPO group shares its row's `job_id`, so the client keeps per-episode state (the current config and rewrite, the reruns) by `session_id`. The environment calls `release(session_id=...)` when it drops the episode. The client factory creates one client per environment actor, so the client must support concurrent async calls and release its resources in `aclose`.

`set_config` exposes only the keys declared in `config_options`. Each option declares a scalar type and may set a minimum, maximum or enum. Halo checks the value before calling the client; the Spark service must validate it again.

`sparkpilot` is a built-in environment type. It runs on the Spark service in `halo/environments/tasks/sparkpilot_service/`: a replay client over real Spark runs recorded on Modal (three jobs, each with a fixed menu of code rewrites and two injected faults), packaged in its `data/` directory, so no Spark is needed during training. Its `API.md` is the client contract and `SCHEMA.md` the record format.

Set `environment_type: sparkpilot` in the training config, use `sparkpilot_service/data/sparkpilot_train.jsonl` as the dataset (`sparkpilot_train.eval.jsonl` for eval), and include `spark_job_id` in the script's `context_fields`. `environment_kwargs` may set the client's `max_reruns` (default 8), `max_spark_seconds`, `replay_seed` and `backend` (`live` runs real Spark on every rerun and needs Java 17 and pyspark on every node); the rest go to the environment.

The environment grades each completed episode on its last rerun, through the client's `outcome()`: 0 unless that rerun succeeded with the job's correct result, otherwise 0.5 plus up to 0.5 for its time relative to the best time any correct code and config reaches (`sparkpilot_score`). Each episode whose outcome the client can still give keeps it in its `info` under `spark_outcome` (`SPARK_OUTCOME_KEY`), an unfinished episode included, so a recorded trajectory shows what its last rerun did. A tool call that raises `SparkInfraError`, a failure of the Spark service rather than the model's, grades the episode invalid, so it leaves the GRPO baseline.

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

Each episode is one line of `--out`: its score and reward, whether the last rerun was correct, its status and job time beside the best time, the final config and rewrite, and the counts of turns, tool calls, reruns and Spark seconds. A rerun of the command keeps the graded episodes and retries the ones a policy error lost. `<out>.summary.json` holds the success rate, mean score and the means of the counts, overall, per job and per starting fault. Job times are averaged over correct episodes only. Its `execution` field states what a rerun was: under the default `replay` backend a run recorded on real Spark, under `live` (`--env-kwargs '{"backend": "live"}'`) a real Spark run.

## End-to-end check

The scripts in `scripts/environments/sparkpilot/` check the whole loop on Modal: the model calls a tool, the tool runs a Spark job, the result goes back to the model and the environment judges the episode. Run the launcher from the repository root on a host with the Modal client; it imports no `halo` module, so the host needs no torch.

```bash
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model <hub id> --output_dir <dir>
modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted --output_dir <dir>
```

The launcher ships one commit, `HEAD` unless `--commit` names another, as `git archive` stores it, so an uncommitted change never reaches the run. A commit that lacks a script the run executes is refused before the server starts.

Under `--policy served`, a GPU Sandbox serves `--model` with vLLM behind a Modal tunnel, on an H100 unless `--gpu` names another GPU. `eval_env.py` plays the first `--rows_per_job` eval rows of each job that start from a config failure, the rows whose `fault` is none. A model that ships no chat template, such as the Base release or its SFT export, takes one with `--chat_template`, a path in the commit. The Sandbox gets no Hugging Face token, so a gated model fails to download.

The server stores the Mamba state in float32, the dtype the model's config declares. It runs four sequences at once, as many as `eval_env.py` keeps episodes in flight, which leaves its per-sequence caches small beside the weights on one 80 GB GPU. `--serve_args` adds `vllm serve` flags and `--episodes_args` adds `eval_env.py` flags, each as one string after the launcher's own, so a flag given there overrides the launcher's: `--episodes_args "--max_tokens 2048 --temperature 0.2"`. The launcher stops the server when the episodes end. `--server_minutes`, 45 unless given, caps its life, start-up and episodes together: Modal stops the GPU then, even when the launcher has died.

Under `--policy scripted` no model runs. `scripted_episodes.py` reads the summary, reruns the job unchanged and answers, on the first `--num_examples` rows that start from an injected fault, which a plain rerun fixes.

`--backend live`, the default, runs every rerun on Spark: PySpark 4.1.4 on Java 17, the releases the replay table was recorded on, added to a CPU container of the Halo image. `--backend replay` returns the recorded runs.

`acceptance.py` reads the episodes back. An episode closes the loop when it holds a tool call, a Spark run, an assistant turn after a call's result and the outcome the environment kept. A Spark run is a `rerun` call whose result is no tool error. An episode with a generation error never closes the loop and is counted apart. A closed episode is fixed when its last rerun produced the job's correct result. The report gives the totals and each episode's facts. `acceptance.py` exits 1 when no episode closed the loop, and the launcher exits with its code.

The launcher writes `trajectories.jsonl`, `report.json` and `run.json` to `--output_dir`, which must lie outside the repository and hold none of the three yet. `run.json` records the commit, policy, model and backend, the episodes' image and command, the Java and PySpark releases the container reported and the rows played. Under `--policy served` it adds the server's command, image, GPU and `server_minutes`. It also times the two stages that fill `--server_minutes`: `server_startup_seconds`, from the Sandbox's creation until the server answered, and `episodes_seconds`, the episodes container's whole run, check included.

Both scripts also run in the image without Modal, on the replay backend as the image ships:

```bash
python scripts/environments/sparkpilot/scripted_episodes.py --env_kwargs '{"backend": "replay"}' \
    --save_trajectories <run>/trajectories.jsonl
python scripts/environments/sparkpilot/acceptance.py --trajectories <run>/trajectories.jsonl
```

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
