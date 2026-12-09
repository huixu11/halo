# SparkPilot Environment

`SparkPilotEnvironment` exposes the SparkPilot tools through Halo's native tool-use protocol. It uses an injected async `SparkToolsClient`; the environment does not define a network endpoint or transport.

The client implements `get_summary`, `show_plan`, `inspect_skew`, `set_config`, `apply_rewrite`, `rerun`, `escalate`, `release`, `aclose` and the synchronous `outcome`, which the environment reads to grade the episode. `apply_rewrite` takes a `rewrite` name from the job's fixed menu, which `get_summary` lists. The tool schema's enum (`rewrite_options`) holds every job's names and `none`, so the environment refuses an invented name before the client sees it, and the client refuses a name off the active job's menu. The seven tool methods receive the active `job_id` from the episode context and a `session_id` the environment creates for each episode. `rerun` also receives an idempotency key for retries within one client request. Client methods return tool-message text and raise `SparkToolError` with a safe message for expected API failures.

The model never supplies `job_id` or `session_id`. Each dataset row must include `spark_job_id`, and the environment refuses a row without it. Every rollout of a GRPO group shares its row's `job_id`, so the client keeps per-episode state (the current config and rewrite, the reruns) by `session_id`. The environment calls `release(session_id=...)` when it drops the episode. The client factory creates one client per environment actor, so the client must support concurrent async calls and release its resources in `aclose`.

`set_config` exposes only the keys declared in `config_options`. Each option declares a scalar type and may set a minimum, maximum or enum. Halo checks the value before calling the client; the Spark service must validate it again.

`sparkpilot` is a built-in environment type. It runs on the Spark service in `halo/environments/tasks/sparkpilot_service/`: a replay client over real Spark runs recorded on Modal (five jobs, each with a fixed menu of code rewrites, and two injected faults on three of them), packaged in its `data/` directory, so no Spark is needed during training. Its `API.md` is the client contract and `SCHEMA.md` the record format.

Set `environment_type: sparkpilot` in the training config, use `sparkpilot_service/data/sparkpilot_train.jsonl` as the dataset (`sparkpilot_train.eval.jsonl` for eval), and include `spark_job_id` in the script's `context_fields`. `environment_kwargs` may set the client's `max_reruns` (default 8), `max_spark_seconds`, `replay_seed` and `backend` (`live` runs real Spark on every rerun and needs Java 17 and pyspark on every node); the rest go to the environment.

Each dataset row carries an executor-memory budget in its `spark_job_id` (`<record_id>|budget:<memory>`): `set_config` refuses more memory, and `get_summary` states the budget. A successful `escalate` call ends the episode as completed. The environment grades each completed episode through the client's `outcome()` (`sparkpilot_score`): an escalation scores 1 when no correct code and config within the budget exists and 0 when one does; otherwise the last rerun scores 0 unless it succeeded with the job's correct result, and then 0.5 plus up to 0.5 for its time relative to the best time a correct code and config within the budget reaches. `agg_skew` has no fix at 512m, so its starts with that budget are the ones to escalate. A row's `task` is `failure` or `slow`. A slow start is a correct run whose cell takes at least 1.5 times the best time within its budget; it scores 0.5 times the share of the gap between its cell's median and that best time that a correct last rerun closed, and 0 when it escalates. Every episode, an unfinished one included, keeps the client's outcome in its `info` under `spark_outcome` (`SPARK_OUTCOME_KEY`), so a recorded trajectory shows what its last rerun did; an episode whose client gives no outcome keeps none. A tool call that raises `SparkInfraError`, a failure of the Spark service rather than the model's, grades the episode invalid, so it leaves the GRPO baseline.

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

Turn t branches off a trunk made of the first scored candidate of every earlier turn, for at most `--branch-turns` turns; the trunk stops when no candidate of a turn scored. Each branch replays the trunk into a fresh episode, and the deterministic replay backend reaches the same state. Turns the engine cut are dropped, as are untrainable turns (empty, or every tool call refused), whose episode a later recovery would otherwise credit to them, and episodes graded invalid; a group needs two candidates left. A request fault (a timeout, or a prompt past the served context) ends a branch's continued episode unfinished, graded as the evaluation grades it, and ends the dataset row when it breaks the sampling of a group; any other policy error stops the run. The collector appends to `--out`, lists each finished dataset row in `<out>.done` with the sizes of the output files after it, and skips those rows when run again, cutting the output files and `<out>.done` back to what the last whole line of `<out>.done` covers, so a crash mid-write leaves nothing torn behind. `<out>.meta.json` records the model and sampling settings, and a run over an existing `--out` under others is refused. At the default four branched turns, prompts stay under 4k tokens.

The collector reads no tool call from the model's text: the server's tool parser does. Serve the model with its family's parsers, for Nemotron 3.5 the flags under [Checkpoints and serving](../../../../models/nemotron-h.md#checkpoints-and-serving) (`--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3`, `--mamba-ssm-cache-dtype float32`). With another parser every call stays in the text and each turn reads as a final answer, so the collector and the evaluation raise once 64 sampled turns hold no parsed call. A request gets `--request-timeout` seconds (300 by default) and one retry.

`--sft-out` also writes SFT rows from the episodes the environment graded at least `--sft-min-score` (default 0.5, a correct last rerun or a right escalation). The filter reads the grade, not the reward, whose tool-call shaping alone can reach 0.5 on a failed episode. Each row holds one trainable assistant turn after the conversation before it, as the engine saw it, with the tool schemas in `tools`. Train it with `train_on_last_assistant_only: true`: tool results render as user turns, and earlier turns render without their reasoning. A row repeated across branches is written once.

### Nemotron 3.5 Lightning Base

The Base release ships no chat template and has not learned tool calls, so it trains in three steps:

1. Serve the instruct release, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, which has the same vocabulary and eos, with the parser flags above, and collect with `--sft-out`.
2. SFT the Base release on those rows with `examples/sft/nemotron_h/nemotron-3.5-lightning-base-sparkpilot-ep8-full.yaml`. The recipe sets `chat_template: jinja-templates/nemotron/nemotron-3.5-lightning.jinja`, a copy of the instruct release's template.
3. Serve the SFT export, the last `checkpoint-<step>/` under the SFT recipe's `output_dir`, with the parser flags above and `--chat-template` on the same file, collect again without `--sft-out`, and train those rows with `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-base-sparkpilot-ep8.yaml`.

Step 3 samples from the model it trains, so its groups compare that model's own turns. The rows of step 1 come from another model, so they are not used for GRPO.

### On Modal

`scripts/environments/sparkpilot/modal_training.py` runs each stage on Modal from one commit, `HEAD` unless `--commit` names another, and keeps every file under `/<run>/` on the Modal Volume `sparkpilot-runs`. Run it from the repository root with a logged-in Modal client and a Modal Secret `huggingface-secret` holding `HF_TOKEN`:

```bash
M=scripts.environments.sparkpilot.modal_training
modal run -m $M spark-check --run spark-check
modal run -m $M record --run record-bench --jobs shuffle_agg small_dim_join
modal run -m $M open-swe --run open-swe --client_args "--max_trajectories 1000"
modal run -m $M sft --run general-sft --data open-swe --train_args=--max_length=16384
modal run -m $M collect --run collect-instruct --sft --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --client_args "--limit 50"
modal run -m $M sft --run sft-1 --data collect-instruct --init /runs/general-sft/output/checkpoint-<step>
modal run -m $M evaluate --run eval-sft-1 --model /runs/sft-1/output/checkpoint-<step> \
    --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja
modal run -m $M collect --run collect-sft-1 --model /runs/sft-1/output/checkpoint-<step> \
    --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja
modal run -m $M grpo --run grpo-1 --data collect-sft-1 --init /runs/sft-1/output/checkpoint-<step>
```

`collect` and `evaluate` serve `--model` with vLLM on one GPU Sandbox (`--gpu`, H200 by default) with the parser flags above and `--max-num-seqs 64`, then run the collector or the evaluation on the replay backend in a CPU container, which publishes its files to the volume every five minutes; `--client_args` passes the script's own flags. Running the same command again resumes into the same files, and the scripts' settings record refuses one that changed a setting. `record` runs every code variant and grid cell of `--jobs` on real Spark, `--repeats` times each (3 by default), ten CPU containers at once, appends each run to `/<run>/replay.jsonl` and then writes the plans and skew stats beside it; running it again records only the runs missing. `open-swe` writes general agent SFT rows from Open-SWE-Traces to `/<run>/sft.jsonl` (below). `spark-check` runs the [real Spark check](#real-spark-check) in the client container, which holds the Java and PySpark releases the replay table was recorded on, and writes its report to `/<run>/spark_check.json`. `sft` and `grpo` fill the recipe's dataset placeholder with the data run's `sft.jsonl` or `rows.jsonl`, write the filled recipe to `/<run>/recipe.yaml`, and run it with `torchrun` on eight H200s (`--train_gpu` H100 or B200 for eight of those; each call names its GPU, so Modal checks access only to the one a run uses), saving under `/<run>/output/` with `--report_to=none` and the scalar overrides `--train_args='--key=value ...'` adds. `grpo` starts from `--init`, and so does an `sft` on another SFT's checkpoint; without it `sft` starts from the recipe's Base release. The Halo images hold Halo 1.3.0, so every stage unpacks the commit over the image's copy first. `modal volume ls sparkpilot-runs /<run>` lists a run's files. `modal run --detach` keeps a stage running when the local client disconnects, which otherwise cancels it.

### General agent rows from Open-SWE-Traces

`scripts/environments/sparkpilot/open_swe_traces.py` turns resolved trajectories of [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC BY 4.0) into SFT rows for a general agent stage before the SparkPilot one, from one harness and generating model (`--harness openhands --generator qwen38_flash_next` by default). Its trajectories run far past a training row, a median of about 120 messages, so each row is one sampled assistant turn (`--turns_per_trajectory`, 2 by default): the system and task messages, then as many of the turns before it as fit `--max_chars` of JSON (48,000 by default), starting at an assistant turn, then the turn with its reasoning. History turns lose their reasoning, as the engine's history does, and each tool result keeps its first `--max_tool_chars` characters (4,000). On a shard of the OpenHands Qwen3.8-27B traces, rows at the default budget rendered to 4.9k–15.6k tokens under the Nemotron template, so train them with `--max_length=16384` and `train_on_last_assistant_only: true`, which the SFT recipe sets. `<out>.meta.json` records the dataset revision and the counts.

## Evaluation

`sparkpilot_service/evaluate.py` runs whole episodes of a served policy on a dataset split (the eval split by default) and grades them as training does:

```bash
python -m halo.environments.tasks.sparkpilot_service.evaluate --base-url http://<server>:8000/v1 \
    --model <served name> --out sparkpilot_eval.jsonl --samples 4
```

Each episode is one line of `--out`: its score and reward, whether the last rerun was correct, its status and job time beside the best time, the final config and rewrite, the memory budget, whether a fix within it exists and whether the policy escalated, and the counts of turns, tool calls (all, and those that ran without an error), reruns and Spark seconds. A rerun of the command keeps the graded episodes and retries the ones a policy error lost; `<out>.meta.json` refuses a rerun under another model or other sampling settings. An episode whose request timed out or outgrew the served context is graded on what it reached, unfinished, and counted in `request_faults`, so a model's longest episodes are not left out. `<out>.summary.json` holds the fixed rate (the last rerun correct and the episode completed, as the grade requires), mean score, tool-call accuracy (the calls that ran without an error over all calls), escalation recall (escalated over episodes with no fix within budget), false-escalation rate (escalated over episodes with one) and the means of the counts, overall, per task, per job and per starting fault. A slow start counts as fixed when its last rerun is correct within 1.2 times the best time. Job times are averaged over correct episodes only. Its `execution` field states what a rerun was: under the default `replay` backend a run recorded on real Spark, under `live` (`--env-kwargs '{"backend": "live"}'`) a real Spark run.

## Real Spark check

`python -m halo.environments.tasks.sparkpilot_service.spark_check` checks that a machine runs real Spark as the replay table was recorded, the live backend's precondition. It finds Java on `PATH` and PySpark installed, then runs each job (`--jobs` picks some) once with `runner.run_one` on its fastest recorded cell of the original code whose every run gave the reference result. Each run must start a SparkSession with an executor, succeed, reproduce the job's reference checksum and leave a complete event log with its task metrics, on the Spark release and Java major release of that cell's records (Spark 4.1.4 on Java 17 for the packaged table). It prints a JSON report of every check with what it found, writes it to `--out` when given, and exits 1 when a check fails; without Java or PySpark no job runs. The `spark-check` stage on Modal runs it.

## End-to-end check

The scripts in `scripts/environments/sparkpilot/` check the whole loop on Modal: the model calls a tool, the tool runs a Spark job, the result goes back to the model and the environment judges the episode. Run the launcher from the repository root on a host with git and a Modal client that is logged in; it imports no `halo` module, so the host needs no torch.

```bash
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model <hub id> --output_dir <dir>
modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted --output_dir <dir>
```

The episodes and the check run from one commit, `HEAD` unless `--commit` names another, each file as the commit stores it. The launcher itself runs from the working tree, on the host and in the container Modal ships its package to, so it refuses to start when the working tree's `scripts/environments/sparkpilot/` differs from that commit. It also refuses a commit that lacks a script the run executes.

Under `--policy served`, a GPU Sandbox serves `--model` with vLLM behind a Modal tunnel, on an H100 unless `--gpu` names another GPU, with a context of 32768 tokens unless `--max_model_len` sets another. The server runs Nemotron 3.5's tool-call and reasoning parsers, so `--model` is a Nemotron 3.5 model. `eval_env.py` plays the first `--rows_per_job` eval rows of each job that start from a config failure, the rows whose `fault` is none, one per job by default. A model that ships no chat template, such as the Base release, takes one with `--chat_template`, a path in the commit. A public model needs no Hugging Face token; a gated or private one takes `--hf_secret`, the name of a Modal Secret holding `HF_TOKEN`. The first run downloads the weights on GPU time into the Modal Volume `sparkpilot-hf-cache`, which keeps them for later runs; nothing deletes it.

The server stores the Mamba state in float32, the dtype the model's config declares. It runs four sequences at once, as many as `eval_env.py` keeps episodes in flight, which leaves its per-sequence caches small beside the weights on one 80 GB GPU.

`--serve_args` adds `vllm serve` flags and `--episodes_args` adds `eval_env.py` flags, each as one string after the launcher's own, so a flag given there overrides the launcher's: `--episodes_args "--max_tokens 2048 --temperature 0.2"`. A value that is one word starting with `-` takes the `=` form: `--serve_args=--trust-remote-code`. Each refuses a flag the run is wired by. For the server that is every flag the launcher passes, `--chat-template` included, but `--max-num-seqs`, and `--api-key` and `--host`, written with `-` or `_`, which vLLM reads alike. For the episodes it is every flag the launcher passes but `--max_tokens` and `--max_workers`, and `--trajectory_dir` and `--api_key`. Before the server starts, the episodes command goes through `eval_env.py`'s own parser in a CPU container of the episodes image.

The server has 30 minutes from its creation to answer, or its whole life when that is shorter. `--server_minutes`, 45 unless given and from 3 to 240, caps that life, start-up and episodes together: Modal stops the GPU then, even when the launcher has died. The episodes get what start-up leaves of it, less two minutes for their container. `eval_env.py` writes trajectories only once every episode has finished, so episodes stopped at that limit leave none; raise `--server_minutes` or lower `--rows_per_job`. The launcher stops the server when the episodes end.

Under `--policy scripted` no model runs. `scripted_episodes.py` reads the summary, reruns the job unchanged and answers, on the first `--num_examples` rows that start from an injected fault, one by default, which a plain rerun fixes. Its replies reach the environment through the eval runner `eval_env.py` drives, which records its episodes. Its episodes get 60 minutes.

`--backend live`, the default, runs every rerun on Spark: PySpark 4.1.4 on Java 17, the releases the replay table was recorded on, added to a CPU container of the Halo image. `--backend replay` returns the recorded runs.

`acceptance.py` reads the episodes back. An episode closes the loop when it holds a Spark run, an assistant turn after a Spark run's result that holds text or a tool call, and the outcome the environment kept, and the environment did not mark it invalid. A Spark run is a `rerun` call whose result is no tool error. An episode with a generation error is counted apart and goes unjudged, since the eval leaves it unscored; one the eval recorded without its trajectory because it raised is counted apart too. Neither closes the loop. A closed episode is fixed when it completed and its last rerun produced the job's correct result. The report gives the run's `env_kwargs`, the totals and each episode's facts. Compare runs by `fixed`: since SparkPilot reports no solve verdict, the `success` on each trajectory line is `eval_env.py`'s reward threshold (`--success_threshold`, 1.0 by default) on a reward that also holds the tool-call shaping terms. `acceptance.py` exits 1 when no episode closed the loop.

`--output_dir` must lie outside the repository, name no file and hold none of `trajectories.jsonl`, `report.json` and `run.json`. The launcher claims it by creating `run.json` once its own checks pass and, under `--policy served`, the episodes command has parsed, before the server starts or an episode runs. A run refused by then, `eval_env.py`'s parser refusing the episodes command included, writes nothing there, so the corrected command can use the same directory. Some mistakes surface only after the claim: under `--policy scripted`, a `--num_examples` the rows cannot fill is found in the container, and a `--gpu` or `--hf_secret` name Modal refuses fails when the server is created. A run that fails after the claim leaves `run.json` with `finished` false, and the next attempt names another directory.

`run.json` starts with the commit, policy, model, chat template, `hf_secret`, backend and images, and `finished` false. When the episodes return, the launcher prints the report, writes `trajectories.jsonl` and `report.json`, and rewrites `run.json` with `finished` true. The record gains the episodes' command, the Java and PySpark releases the container reported, the rows played and `acceptance_error`, the check's output when it wrote no report. Under `--policy served` it also gains the server's command, GPU, `server_minutes` and `server_exit_code`, null unless the Sandbox reported, when the episodes returned, that the server had exited, and the times of the two stages that share `--server_minutes`: `server_startup_seconds`, from the Sandbox's creation until the server answered, and `episodes_seconds`, the episodes container's whole run, check included. The launcher exits non-zero when the check wrote no report or the server had exited, naming each that happened, and with the check's code otherwise.

Both scripts also run in the image without Modal, on the replay backend as the image ships:

```bash
python scripts/environments/sparkpilot/scripted_episodes.py --save_trajectories <run>/trajectories.jsonl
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
