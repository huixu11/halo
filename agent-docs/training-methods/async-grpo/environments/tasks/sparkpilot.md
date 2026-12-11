# SparkPilot Environment

`SparkPilotEnvironment` exposes the SparkPilot tools through Halo's native tool-use protocol. It uses an injected async `SparkToolsClient`; the environment does not define a network endpoint or transport.

The client implements `get_summary`, `show_plan`, `inspect_skew`, `set_config`, `apply_rewrite`, `rerun`, `escalate`, `release`, `aclose` and the synchronous `outcome`, which the environment reads to grade the episode. `apply_rewrite` takes a `rewrite` name from the job's fixed menu, which `get_summary` lists. The tool schema's enum (`rewrite_options`) holds every job's names and `none`, so the environment refuses an invented name before the client sees it, and the client refuses a name off the active job's menu. The seven tool methods receive the active `job_id` from the episode context and a `session_id` the environment creates for each episode. `rerun` also receives an idempotency key for retries within one client request. Client methods return tool-message text and raise `SparkToolError` with a safe message for expected API failures.

The model never supplies `job_id` or `session_id`. Each dataset row must include `spark_job_id`, and the environment refuses a row without it. Every rollout of a GRPO group shares its row's `job_id`, so the client keeps per-episode state (the current config and rewrite, the reruns) by `session_id`. The environment calls `release(session_id=...)` when it drops the episode. The client factory creates one client per environment actor, so the client must support concurrent async calls and release its resources in `aclose`.

`set_config` exposes only the keys declared in `config_options`. Each option declares a scalar type and may set a minimum, maximum or enum. Halo checks the value before calling the client; the Spark service must validate it again. The `value` parameter's schema declares no type, since the type depends on the key, so a tool parser that types arguments from the schema, such as vLLM's `qwen3_coder`, passes the value as text. Before the check, `resolve_config_value` reads text by the option's type: an `integer` or `number` option takes the JSON number it spells, a `boolean` option `true` or `false` in any case. The client gets the typed value.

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

The Base release ships no chat template, has not learned tool calls and never trained the LM-head rows of its chat and tool-call tokens ([Lightning](../../../../models/nemotron-h.md#lightning)), so it trains in four steps:

1. Serve the instruct release, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, which has the same vocabulary and eos, with the parser flags above, and collect with `--sft-out`.
2. Copy the instruct release's rows of `<|im_end|>`, `<tool_call>` and `</tool_call>` into a copy of the Base with `scripts/before_training/copy_token_rows.py`, which the `rows` stage below runs.
3. SFT that copy on the rows of step 1 with `examples/sft/nemotron_h/nemotron-3.5-lightning-base-sparkpilot-ep8-full.yaml`, its `model_name_or_path` pointed at the copy. The recipe sets `chat_template: jinja-templates/nemotron/nemotron-3.5-lightning.jinja`, a copy of the instruct release's template.
4. Serve the SFT export, the last `checkpoint-<step>/` under the SFT recipe's `output_dir`, with the parser flags above and `--chat-template` on the same file, collect again without `--sft-out`, and train those rows with `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-base-sparkpilot-ep8.yaml`.

Step 4 samples from the model it trains, so its groups compare that model's own turns. The rows of step 1 come from another model, so they are not used for GRPO.

### On Modal

`scripts/environments/sparkpilot/modal_training.py` runs each stage on Modal from one commit, `HEAD` unless `--commit` names another, and keeps every file under `/<run>/` on the Modal Volume `sparkpilot-runs`. Run it from the repository root with a logged-in Modal client and a Modal Secret `huggingface-secret` holding `HF_TOKEN`:

```bash
M=scripts.environments.sparkpilot.modal_training
modal run -m $M spark-check --run spark-check
modal run -m $M record --run record-bench --jobs shuffle_agg small_dim_join
modal run -m $M open-swe --run open-swe --client_args "--max_trajectories 1000"
modal run -m $M rows --run base-rows
modal run -m $M sft --run general-sft --data open-swe --init /runs/base-rows/model --train_args=--max_length=16384
modal run -m $M collect --run collect-instruct --sft --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --client_args "--limit 50"
modal run -m $M sft --run sft-1 --data collect-instruct --init /runs/general-sft/output/checkpoint-<step>
modal run -m $M evaluate --run eval-sft-1 --model /runs/sft-1/output/checkpoint-<step> \
    --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja
modal run -m $M collect --run collect-sft-1 --model /runs/sft-1/output/checkpoint-<step> \
    --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja
modal run -m $M grpo --run grpo-1 --data collect-sft-1 --init /runs/sft-1/output/checkpoint-<step>
```

`collect` and `evaluate` serve `--model` with vLLM on one GPU Sandbox (`--gpu`, H200 by default) with the parser flags above and `--max-num-seqs 64`, then run the collector or the evaluation on the replay backend in a CPU container, which publishes its files to the volume every five minutes; `--client_args` passes the script's own flags. Running the same command again resumes into the same files, and the scripts' settings record refuses one that changed a setting. `record` runs every code variant and grid cell of `--jobs` on real Spark, `--repeats` times each (3 by default), ten CPU containers at once, appends each run to `/<run>/replay.jsonl` and then writes the plans and skew stats beside it; running it again records only the runs missing. `open-swe` writes general agent SFT rows from Open-SWE-Traces to `/<run>/sft.jsonl` (below). `spark-check` runs the [real Spark check](#real-spark-check) in the client container, which holds the Java and PySpark releases the replay table was recorded on, and writes its report to `/<run>/spark_check.json`. `rows` writes step 2's copy of the SFT recipe's Base to `/<run>/model` in a CPU container. It reads both releases through the Hub cache volume, and of the instruct release's weights fetches only the index and the shards holding its embedding and LM head. `sft` and `grpo` fill the recipe's dataset placeholder with the data run's `sft.jsonl` or `rows.jsonl`, write the filled recipe to `/<run>/recipe.yaml`, and run it with `torchrun` on eight H200s (`--train_gpu` H100 or B200 for eight of those; each call names its GPU, so Modal checks access only to the one a run uses), saving under `/<run>/output/` with `--report_to=none` and the scalar overrides `--train_args='--key=value ...'` adds. `sft` and `grpo` start from `--init` and refuse to run without it. `sft` starts from the `rows` copy or another checkpoint, not from the recipe's Base release, whose chat tokens' rows are untrained; `grpo` starts from an SFT checkpoint. The Halo images hold Halo 1.3.0, so every stage unpacks the commit over the image's copy first. `modal volume ls sparkpilot-runs /<run>` lists a run's files. `modal run --detach` keeps a stage running when the local client disconnects, which otherwise cancels it.

### General agent rows from Open-SWE-Traces

`scripts/environments/sparkpilot/open_swe_traces.py` turns resolved trajectories of [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC BY 4.0) into SFT rows for a general agent stage before the SparkPilot one, from one harness and generating model (`--harness openhands --generator qwen38_flash_next` by default). Its trajectories run far past a training row, a median of about 120 messages, so each row is one sampled assistant turn (`--turns_per_trajectory`, 2 by default): the system and task messages, then as many of the turns before it as fit `--max_chars` of JSON (48,000 by default), starting at an assistant turn, then the turn with its reasoning. History turns lose their reasoning, as the engine's history does, and each tool result keeps its first `--max_tool_chars` characters (4,000). On a shard of the OpenHands Qwen3.8-27B traces, rows at the default budget rendered to 4.9k–15.6k tokens under the Nemotron template, so train them with `--max_length=16384` and `train_on_last_assistant_only: true`, which the SFT recipe sets. `<out>.meta.json` records the dataset revision and the counts.

## Evaluation

`sparkpilot_service/evaluate.py` runs whole episodes of a served policy on a dataset split (the eval split by default) and grades them as training does:

```bash
python -m halo.environments.tasks.sparkpilot_service.evaluate --base-url http://<server>:8000/v1 \
    --model <served name> --out sparkpilot_eval.jsonl --samples 4
```

Each episode is one line of `--out`: its score and reward, whether the last rerun was correct, its status and job time beside the best time, the final config and rewrite, the memory budget, whether a fix within it exists and whether the policy escalated, and the counts of turns, tool calls (all, and those that ran without an error), reruns and Spark seconds. A rerun of the command keeps the graded episodes and retries the ones a policy error lost; `<out>.meta.json` refuses a rerun under another model or other sampling settings. An episode whose request timed out or outgrew the served context is graded on what it reached, unfinished, and counted in `request_faults`, so a model's longest episodes are not left out. `<out>.summary.json` holds the fixed rate (the last rerun correct and the episode completed, as the grade requires), mean score, tool-call accuracy (the calls that ran without an error over all calls), escalation recall (escalated over episodes with no fix within budget), false-escalation rate (escalated over episodes with one) and the means of the counts, overall, per task, per job and per starting fault. A slow start counts as fixed when its last rerun is correct within 1.2 times the best time. Job times are averaged over correct episodes only. Its `execution` field states what a rerun was: under the default `replay` backend a run recorded on real Spark, under `live` (`--env-kwargs '{"backend": "live"}'`) a real Spark run.

`scripts/environments/sparkpilot_eval/evaluate.py` prints the [report card](sparkpilot-report-card.md) of one or more such runs, read from `--out` records (`--episode_records <name>=<file>`) or from `eval_env.py --save_trajectories` files (`--trajectories <name>=<file>`), whose tool calls it replays on the recorded runs to check each score against the one the run paid: how the episodes ended, the speed of the fixed ones beside the best time, executor resources, reruns, tool calls and scores, overall, per job and per start cause. `--reference_policies` adds two policies with no model: `rerun_only`, the floor, and `best_known`, the ceiling.

## Held-out splits

`scripts/environments/sparkpilot_splits/holdout_split.py` builds a split that holds out whole jobs, faults or memory budgets: every training row that matches a `--hold <field>=<value>` rule, on `job`, `fault` or `memory_budget`, moves to the eval rows, which keep their own, and both files go to `--out_dir`:

```bash
python scripts/environments/sparkpilot_splits/holdout_split.py --hold job=broadcast_join --out_dir <new dir>
```

A served run of the [end-to-end check](#end-to-end-check) plays the first `--rows_per_job` rows of each job and task whose `fault` is none. The split writes the eval rows it kept before the ones it moved. On a job hold-out every row of the job is new to a model trained on the split, so any `--rows_per_job` scores held-out rows. A memory-budget hold-out reaches its moved rows only past the kept eval rows of each job and task, and a fault hold-out moves only rows that carry the fault, which a served run never plays. Score a memory-budget hold-out on a file of its held-out rows alone, passed as the launcher's `--dataset`, and a fault hold-out with `sparkpilot_service/evaluate.py --dataset`, which plays every row.

`scripts/environments/sparkpilot_splits/overlap.py` measures how far the eval rows (`--eval`) repeat the training rows (`--train`): the prompt, the first observation (`get_summary` of the start run) as it reads and with its numbers masked, the start config's distance to the nearest training start, and whether training rows lead to the same best fix within the memory budget, overall and per job, fault and budget.

## Frozen held-out eval

`sparkpilot_service/data/sparkpilot_broadcast_join_heldout.eval.jsonl` (SHA-256 `6611e9824c3e826df2b107b156daf8a1cde5778d4a52e8140c5e5c86fe861a77`) holds the eval set that Base, SFT and later checkpoints are compared on. It is the 324 `broadcast_join` rows of the `--hold job=broadcast_join` split that start from a failed config with no injected fault, in the split's order, all of which a served run of the file plays. A model trained without `broadcast_join` has seen none of them. The job's other 69 failed starts carry an injected fault, which a plain rerun fixes, and its slow starts are left out: the set measures repairs of failed configs. `test_sparkpilot_splits.py` checks the file against the packaged rows and this hash.

Every run plays all 324 rows from one commit on the replay backend, 16 episodes at a time. Each model plays them three times, on seeds 0, 1 and 2, with `eval_env.py`'s [default sampling](../../evaluation.md#running-an-evaluation) and thinking off:

```bash
F=halo/environments/tasks/sparkpilot_service/data/sparkpilot_broadcast_join_heldout.eval.jsonl
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served <model> --dataset $F \
    --rows_per_job 324 --backend replay --replay_seed <k> --server_minutes 240 --episodes_args "--max_workers 16" \
    --serve_args "--max-num-seqs 16 --seed <k> --default-chat-template-kwargs '{\"enable_thinking\": false}'" \
    --commit <commit> --output_dir <run>-<k>
```

`<model>` is `--model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja` for Base. A checkpoint takes `--model_volume <volume> --model <checkpoint dir>`. It is compared only when no `broadcast_join` row reached its training: rows built from the split's training file, such as `rule_demonstrations.py --dataset` on it, or with `broadcast_join.sft.jsonl` left out. The SFT smoke rows (`sparkpilot-smoke.jsonl`) hold `broadcast_join` demonstrations, so a checkpoint trained on them is not held out. The rule baseline plays the same rows from the same `--commit` with `--policy scripted --scripted_policy rules --dataset $F --rows_per_job 324 --backend replay --replay_seed <k>`. On one H100, 16 episodes at a time, each of the Base release's three runs played all 324 rows in 53 to 54 minutes after a start-up of about 3.5 minutes, and each of the instruct release's three runs played them in about 5 minutes. A model whose episodes take more than about 4.3 times Base's does not finish in 240 minutes, and then every compared run raises `--max-num-seqs` and `--max_workers` alike.

Each run's score is `mean_objective` in `report.json`, and a model's is the mean of its three runs' scores. The decision is paired by start cell, the job and config a row starts from. The 324 rows are 108 failed configs, three recorded failed Spark runs of each, and a model's results on the three rows of one config move together. For each seed, the `versus <reference> by start cell` row of `compare_runs.py <reference>=<run> <model>=<run>` gives `better`, the cells where the model fixed more rows than the reference, and `worse`, the reverse. The row also gives the p of a two-sided exact sign test of the two counts, and `--output_path` writes all three under `versus_reference_by_start_cell`. A run that left rows unscored is played again once, into a new directory, and the new run stands for it in every comparison. [Model comparison](#model-comparison) gives how the `by start cell` row counts an episode left unscored. A model beats the reference when two things hold. On each of the three seeds, `better` exceeds `worse` and p < 0.05. And the mean of its three `mean_objective` values is the higher. A model trails the reference when the same holds the other way round; otherwise the comparison shows no difference. The objective check is there because `fixed` also counts a correct rerun followed by an escalation, which scores 0 here: every budget of `broadcast_join` has a fix. The report card of [Evaluation](#evaluation), given the same `--replay_seed`, scores each run beyond its objective, and with `--reference_policies --dataset $F` adds the floor and ceiling on these rows.

## Real Spark check

`python -m halo.environments.tasks.sparkpilot_service.spark_check` checks that a machine runs real Spark as the replay table was recorded, the live backend's precondition. It finds Java on `PATH` and PySpark installed, then runs each job (`--jobs` picks some) once with `runner.run_one` on its fastest recorded cell of the original code whose every run gave the reference result. Each run must start a SparkSession with an executor, succeed, reproduce the job's reference checksum and leave a complete event log with its task metrics, on the Spark release and Java major release of that cell's records (Spark 4.1.4 on Java 17 for the packaged table). It prints a JSON report of every check with what it found, writes it to `--out` when given, and exits 1 when a check fails; without Java or PySpark no job runs. The `spark-check` stage on Modal runs it.

## Rule baseline

`scripts/environments/sparkpilot/repair_rules.py` repairs a failed job with no model, by fixed rules that change its config. It reads only what a model reads: the config `get_summary` lists, then the last run's status and its `Error:` and `Executor log:` lines, in `get_summary`'s result and in each rerun's. It derives each turn from the request's messages alone, makes one tool call a turn and never calls `apply_rewrite`, so the job keeps its original code.

| Signal | Line | Change |
| --- | --- | --- |
| `Not enough memory to build and broadcast` | `Error:` | `spark.sql.autoBroadcastJoinThreshold` to `-1`, which turns broadcast joins off |
| `is bigger than spark.driver.maxResultSize` | `Error:` | `spark.driver.maxResultSize` to the largest value `set_config` takes |
| `OutOfMemoryError` | `Executor log:` | `spark.executor.memory` to the largest value `set_config` takes |

The first rule in the table whose signal its line carries and whose value the config lacks makes its change, and a rerun follows. When no rule has a change for a failure, the job is rerun unchanged, once per episode. After that rerun, any failure no rule has a change for takes the last resort, which sets `spark.sql.autoBroadcastJoinThreshold` to `-1`, unless the config holds it already. Under the memory budget `get_summary` states, the largest executor memory `set_config` takes is the budget, so once the memory is at the budget an executor's `OutOfMemoryError` leaves the memory rule no change.

The rules answer at the first rerun that succeeds, naming each change with its cause, or, when they made none, that a rerun with no change succeeding points to a transient fault. When the last rerun fails and no change is left to try, they answer that the job is not fixed, or, under a memory budget, call `escalate` with that reason. An executor out of heap at its budget is escalated even where fewer cores, more shuffle partitions or a rewrite would fix the job: the rules never make those changes. A call that comes back as a tool error, such as a rerun past the environment's rerun budget, ends the episode on the answer that no rerun has succeeded, which quotes the tool error. A tool result the environment cut to its `max_observation_chars` raises, as does a `get_summary` result that lists no value for a key the rules read, and the episode ends as a generation error.

The rules repair and do not tune: they stop at the first rerun that succeeds, though config changes alone give every job a faster run. Judge a change to a rule on the training rows, `sparkpilot_train.jsonl`, never on the eval rows, which stay held out for the comparison with a model.

`scripted_episodes.py --policy rules` plays the rules through the eval runner and records their episodes for `acceptance.py`; the [end-to-end check](#end-to-end-check) runs it on Modal under `--scripted_policy rules`. A slow start already runs correctly, so the rules rerun it unchanged and answer that the fault was transient, which fixes nothing. On every eval row, on the replay backend:

```bash
python scripts/environments/sparkpilot/scripted_episodes.py --policy rules --start any --num_examples 0 \
    --save_trajectories <run>/trajectories.jsonl
```

`--dataset` plays another split, such as `halo/environments/tasks/sparkpilot_service/data/sparkpilot_train.jsonl`.

`scripts/environments/sparkpilot/rule_demonstrations.py` turns the rules' episodes on the training rows that start from a failure into SFT rows, with steps the rules never take where the budget stops them. Where the rules, read with no budget, would raise the executor memory past it, the episode raises the memory to the budget, then, with broadcast joins on, calls `show_plan` and turns them off when the plan shows a broadcast, then sets the most shuffle partitions and one core per executor, then applies each rewrite `get_summary` lists as giving the same result, rerunning after each change, and escalates once none is left. Each trainable assistant turn of an episode graded at least `--min_score` (0.5) becomes a row in `offline.py --sft-out`'s format, one file per job, beside a `summary.json` of the counts:

```bash
python scripts/environments/sparkpilot/rule_demonstrations.py --out_dir <new dir> [--limit <rows per job>]
```

## End-to-end check

The scripts in `scripts/environments/sparkpilot/` check the whole loop on Modal: the model calls a tool, the tool runs a Spark job, the result goes back to the model and the environment judges the episode. Run the launcher from the repository root on a host with git and a Modal client that is logged in; it imports no `halo` module, so the host needs no torch.

```bash
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model <hub id> --output_dir <dir>
modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted --output_dir <dir>
```

The episodes and the check run from one commit, `HEAD` unless `--commit` names another, each file as the commit stores it. The launcher itself runs from the working tree, on the host and in the container Modal ships its package to, so it refuses to start when the working tree's `scripts/environments/sparkpilot/` differs from that commit. It also refuses a commit that lacks a script the run executes.

Under `--policy served`, a GPU Sandbox serves `--model` with vLLM behind a Modal tunnel, on an H100 unless `--gpu` names another GPU, with a context of 32768 tokens unless `--max_model_len` sets another. The server runs Nemotron 3.5's tool-call and reasoning parsers, so `--model` is a Nemotron 3.5 model. `eval_env.py` plays the first `--rows_per_job` eval rows of each job and task (a failed start or a slow one) whose `fault` is none, one per job and task by default: a plain rerun fixes an injected fault. A model that ships no chat template, such as the Base release, takes one with `--chat_template`, a path in the commit. A public model needs no Hugging Face token; a gated or private one takes `--hf_secret`, the name of a Modal Secret holding `HF_TOKEN`. The first run downloads the weights on GPU time into the Modal Volume `sparkpilot-hf-cache`, which keeps them for later runs; nothing deletes it.

`--dataset` plays the rows of a JSONL file on the host, such as the eval rows a held-out split writes, in place of the commit's eval rows, so a split is scored without a commit that moves the packaged rows. The launcher reads the file before it claims `--output_dir`, refusing one that is missing or no UTF-8, a line that is no JSON object, a row without its `spark_job_id`, `job` and `fault`, a `spark_job_id` a line before holds, and a file with no row, and ships the rows the run plays. `--rows_per_job` selects among them as it does among the commit's rows, so a served run, or a scripted one under `--rows_per_job`, needs each row's `task` too; under `--policy scripted` without it, `--start` and `--num_examples` select.

`--model_volume` serves a checkpoint from another Modal Volume, such as one an SFT run saved there. The server mounts that Volume read-only, and `--model` is the path of the checkpoint's directory from the Volume's root, such as `checkpoints/<run>/checkpoint-<step>`, with or without a leading `/`. Git Bash turns an argument that starts with `/` into a Windows path, which the launcher refuses, so leave the `/` out there. The model is served under the Volume's name followed by that path, the name the episodes request and the trajectories record. A gathered checkpoint holds its config, its tokenizer and the chat template its training set, so it needs no `--chat_template`.

The launcher lists the directory before it claims `--output_dir`. It refuses a path with an empty, `.` or `..` segment, a Volume or path that does not exist, and a file. The directory must hold `config.json`, `tokenizer_config.json` and safetensors weights. `sparkpilot-hf-cache` is refused too, since the server mounts it writable for its downloads.

The server stores the Mamba state in float32, the dtype the model's config declares. It runs four sequences at once, as many as `eval_env.py` keeps episodes in flight, which leaves its per-sequence caches small beside the weights on one 80 GB GPU.

`--serve_args` adds `vllm serve` flags and `--episodes_args` adds `eval_env.py` flags, each as one string after the launcher's own, so a flag given there overrides the launcher's: `--episodes_args "--max_tokens 2048 --temperature 0.2"`. A value that is one word starting with `-` takes the `=` form: `--serve_args=--trust-remote-code`. Each refuses a flag the run is wired by. For the server that is every flag the launcher passes, `--chat-template` included, but `--max-num-seqs`, and `--api-key` and `--host`, written with `-` or `_`, which vLLM reads alike. For the episodes it is every flag the launcher passes but `--max_tokens` and `--max_workers`, and `--trajectory_dir` and `--api_key`. Before the server starts, the episodes command goes through `eval_env.py`'s own parser in a CPU container of the episodes image.

The server has 30 minutes from its creation to answer, or its whole life when that is shorter. `--server_minutes`, 45 unless given and from 3 to 240, caps that life, start-up and episodes together: Modal stops the GPU then, even when the launcher has died. The episodes get what start-up leaves of it, less two minutes for their container. `eval_env.py` writes trajectories only once every episode has finished, so episodes stopped at that limit leave none; raise `--server_minutes` or lower `--rows_per_job`. The launcher stops the server when the episodes end.

Under `--policy scripted` no model runs. `scripted_episodes.py` plays the policy `--scripted_policy` names, its own `--policy`: `rerun`, the default, reads the summary, reruns the job unchanged and answers, quoting the error when the rerun comes back as a tool error, and `rules` plays the [rule baseline](#rule-baseline). Its replies reach the environment through the eval runner `eval_env.py` drives, which records its episodes.

The scripted policy plays the first `--num_examples` eval rows that `--start` admits, one by default and every one at 0. `fault`, the default, admits the rows that start from an injected fault, each of which an unchanged rerun fixes on the replay backend, and `any` admits every row. `--rows_per_job` takes the place of both: it plays the rows a served run with the same `--rows_per_job` plays, so a scripted run can stand beside served ones as a baseline.

`--scripted_minutes`, 60 unless given and at most 240, caps the episodes' time. Episodes stopped there leave no trajectories, as under `--policy served`; raise it, or play fewer rows with a positive `--num_examples` or a lower `--rows_per_job`. On `--backend live` one Spark job runs at a time, and the reruns over every eval row hold 300 minutes of recorded Spark time, session start-up included, under the rules and 272 under the rerun policy, past the 240 minutes `--scripted_minutes` allows; the rows that start from a failure hold 148 and 120 of them. `--backend replay` plays every row in seconds.

`--backend live`, the default, runs every rerun on Spark: PySpark 4.1.4 on Java 17, the releases the replay table was recorded on, added to a CPU container of the Halo image. `--backend replay` returns the recorded runs, and `--replay_seed`, which it alone takes, picks among a cell's runs: the client's `replay_seed`, passed in the episodes' `env_kwargs`. Runs that are compared pass the same seed or none, since [`compare_runs.py`](#model-comparison) refuses runs whose `env_kwargs` differ, even a run without one beside a run of seed 0, the client's default.

`acceptance.py` reads the episodes back. An episode closes the loop when it holds a Spark run, an assistant turn after a Spark run's result that holds text or a tool call, and the outcome the environment kept, and the environment did not mark it invalid. A Spark run is a `rerun` call whose result is no tool error. An episode with a generation error is counted apart and goes unjudged, since the eval leaves it unscored; one the eval recorded without its trajectory because it raised is counted apart too. Neither closes the loop. A closed episode is fixed as the grader counts it (`is_fixed` in `sparkpilot_service/evaluate.py`): it completed and its last rerun produced the job's correct result, from a slow start within `SLOW_FIXED_FACTOR` (1.2) times the best time. The report gives the run's `env_kwargs`, each episode's facts, and the totals over the run and over each job's episodes (`by_group`). A judged episode carries `objective`, its reward's objective term, `weight * score ** exponent` of the environment's grade, which is the grade itself at the default weight and exponent of 1. The totals carry `mean_objective`, the mean objective of the judged episodes the environment did not mark invalid, null when there are none or one records none. Compare runs by `fixed`: since SparkPilot reports no solve verdict, the `success` on each trajectory line is `eval_env.py`'s reward threshold (`--success_threshold`, 1.0 by default) on a reward that also holds the tool-call shaping terms. `acceptance.py` exits 1 when no episode closed the loop.

`--output_dir` must lie outside the repository, name no file and hold none of `trajectories.jsonl`, `report.json` and `run.json`. The launcher claims it by creating `run.json` once its own checks pass and, under `--policy served`, the episodes command has parsed, before the server starts or an episode runs. A run refused by then, `eval_env.py`'s parser refusing the episodes command included, writes nothing there, so the corrected command can use the same directory. Some mistakes surface only after the claim: under `--policy scripted`, a `--num_examples` the rows cannot fill is found in the container, and a `--gpu` or `--hf_secret` name Modal refuses fails when the server is created. A run that fails after the claim leaves `run.json` with `finished` false, and the next attempt names another directory.

`run.json` starts with the commit, policy, model, `model_volume`, chat template, `hf_secret`, backend, `replay_seed` (null when not given), `dataset` (the resolved path, row count and SHA-256 of the file `--dataset` named, null for the commit's eval rows; `compare_runs.py` carries it and names it beside the commit) and images, and `finished` false; under `--policy scripted` it starts with the episodes' command and `scripted_minutes` too. When the episodes return, the launcher prints the report, writes `trajectories.jsonl` and `report.json`, and rewrites `run.json` with `finished` true. The record gains the Java and PySpark releases the container reported, the rows played and `acceptance_error`, the check's output when it wrote no report. Under `--policy served` it also gains the episodes' command, the server's command, GPU, `server_minutes` and `server_exit_code`, null unless the Sandbox reported, when the episodes returned, that the server had exited, and the times of the two stages that share `--server_minutes`: `server_startup_seconds`, from the Sandbox's creation until the server answered, and `episodes_seconds`, the episodes container's whole run, check included. The launcher exits non-zero when the check wrote no report or the server had exited, naming each that happened, and with the check's code otherwise.

Both scripts also run in the image without Modal, on the replay backend as the image ships:

```bash
python scripts/environments/sparkpilot/scripted_episodes.py --save_trajectories <run>/trajectories.jsonl
python scripts/environments/sparkpilot/acceptance.py --trajectories <run>/trajectories.jsonl
```

## Model comparison

`compare_runs.py` lays runs of the [end-to-end check](#end-to-end-check) side by side, such as the Base release and its SFT checkpoint. Play every run from one commit, pinned with `--commit`, and with the same `--rows_per_job`, `--backend`, `--replay_seed` and `--episodes_args`, and the served runs with the same `--max_model_len` and `--serve_args`. A scripted run on the same `--rows_per_job`, `--backend` and `--replay_seed` adds a baseline. It plays one sample per row under the environment's turn cap of 10 and takes no `--num_samples` or `--max_turns`, so the comparison refuses it beside served runs whose `--episodes_args` change either. Then compare them from the repository root, the first run named as the reference:

```bash
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served \
    --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 \
    --chat_template jinja-templates/nemotron/nemotron-3.5-lightning.jinja --output_dir <base dir>
modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model_volume <volume> \
    --model checkpoints/<run>/checkpoint-<step> --output_dir <sft dir>
modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted --scripted_policy rules \
    --rows_per_job 1 --output_dir <rules dir>
python -m scripts.environments.sparkpilot.compare_runs base=<base dir> sft=<sft dir> rules=<rules dir> \
    --output_path <file> --dashboard_path <page>
```

It refuses, naming both runs and what differs, runs that:

- ran from another commit, unless `--allow_different_commits`, after which the text says that nothing compares the environment's code the runs ran;
- play another environment: another type, turn cap, number of samples per row, system prompt, tools or `env_kwargs`;
- sample with other settings, between two served runs: the rollout config less the served name, which a scripted run lacks;
- ran another server command, between two served runs, the arguments that name the model aside: its path, served name and chat template;
- play other rows or samples;
- give another prompt in an episode both recorded.

It also refuses a directory that holds no finished run with a report, and a run whose vLLM server exited before its episodes ended. It refuses files that lack what it reads too, such as a meta line missing a field of the environment, an episode with no row id or sample index, or a sample played twice. A row id that opens with no start cell is refused as well. Its `report.json` must be the current `acceptance.py`'s report on its `trajectories.jsonl`. For one an older `acceptance.py` wrote, with no `mean_objective` or `by_group`, run `acceptance.py` again in the Halo image on that file and write its report over `report.json`.

Above the table each run's lines give its policy, model, chat template when served, the file `--dataset` named when it played one, and commit. The table has a column per run. It holds the run's totals, and for each job its fixed and its scored episodes, each out of its episodes, and its mean objective. An episode is scored when the environment judged it and did not mark it invalid, so a generation error or an invalid grade leaves it unscored. The row `versus <reference>` takes the rows both runs scored in every sample and counts those the run fixed in more, as many and fewer samples than the reference. The rows either run left a sample of unscored are counted apart, as `unscored`. The last row, `versus <reference> by start cell`, compares the start cells, the `<job>|<cell_id>` a row's `spark_job_id` opens with, by the fixed samples of all their rows. There a sample left unscored counts as not fixed for the run that left it, and `unscored in` gives how many cells held one, each still counted as better, same or worse. It gives the p of a two-sided exact sign test of the better and worse counts, at three significant digits. That p is twice the chance of at least `max(better, worse)` heads in `better + worse` fair coin flips, at most 1. Three digits put every p of up to 108 cells on the same side of 0.05 as the unrounded p.

`--output_path` writes the same to a new file as JSON, with each run's commit, Volume, chat template, `dataset` record and sampling settings. It adds the ids of the rows the run did better and worse on, and of those left unscored, and under `versus_reference_by_start_cell` the same of the start cells, with the unrounded p as `sign_test_p`. The facts and totals the table and the JSON read are `acceptance.py`'s, which neither recomputes, and the command imports no `halo` module, so it runs on the host. The launcher plays `--rows_per_job` rows of each job and task; [`evaluate.py`](#evaluation) grades a served policy on the whole eval split.

`--dashboard_path` writes it to a new file as an HTML page as well, with each row's episodes from every run side by side. The page shows each run's mean objective, with how many of its episodes were scored when not all were, its change from the reference's, its fixed episodes and how its rows compare with the reference's; the table by job; the runs' settings and totals, and the environment and rollout settings they share; and the rows, with each run's mean objective of each and what left a sample unscored. The rows filter by job, to the rows the runs did not fix equally often, or to those where a scored episode was paid a reward above 0 at an objective of exactly 0. A selected row shows its task and each run's episode of it, one sample at a time: its grade or why it went unscored, its recorded outcome, and its turns with their tool calls and results. The page opens on the row `#row=<row id>` names in its address, else on the first row the runs did not fix equally often, else on the first. It holds no run directory and loads nothing from the network, so a browser opens it straight from disk. `dashboard.py` derives the page's scores, states and filter flags, and the page's script formats and lays them out. The template's content security policy runs that script alone, by its hash, so a change to the script changes the hash the policy names, which `test_sparkpilot_dashboard.py` prints when they differ.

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
