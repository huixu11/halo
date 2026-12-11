# SparkPilot Spark service API (v0.5)

Implements the `SparkToolsClient` protocol of `halo/environments/tasks/sparkpilot.py`. Copied from the
spark-recorder project, which records the replay data on Modal; that project keeps the recorder (`modal_app.py`),
a demo and the real-Spark tests.

- **Environment**: built-in type `sparkpilot` (§9), on the replay table packaged in `data/`.
- **Client**: `client.ReplaySparkToolsClient`, two backends (§4): **replay** looks up the JSONL replay
  table (`SCHEMA.md`), no Spark needed; **live** runs Spark through `runner.run_one` on every rerun.
- **Tools**: `get_summary`, `show_plan`, `inspect_skew`, `set_config`, `apply_rewrite`, `rerun`, `escalate` (§5).
- **Factory**: `client_factory(replay_paths, plans_path=None, skew_path=None, **client_kwargs)`; the table loads
  once per process, every environment actor gets its own client. Replay files may be gzipped (`.gz`).
- **Reward**: `sparkpilot_score(client.outcome(...))` (§8).
- **Tests**: `tests/cpu/environments/test_sparkpilot.py` and `test_sparkpilot_service.py`.

## 1. `job_id`

`job_id` is the **`record_id` of a starting run** in the replay table, a failed run or a slow one, e.g. `agg_skew|9bb72eafd5|r0`
or, for a run with an injected fault, `agg_skew|29d1164737|fault:lose_shuffle_files|r0`, optionally followed by
an **executor-memory budget**, `|budget:<512m|1g|2g>` (`client.scenario_id`, `client.parse_job_id`).

- **Budget**: `set_config` refuses a `spark.executor.memory` above it, `get_summary` states it, and
  `outcome()` takes `best_job_wall_s` and `fixable` within it. A start never sits above its own budget. No
  budget is the same as the largest grid value. The dataset draws one budget per start by its record_id from
  the grid values at or above its starting memory; `agg_skew` has no fix at 512m, so those starts are the ones
  where `escalate` is right.

- **Source**: `data/sparkpilot_train.jsonl` and `data/sparkpilot_train.eval.jsonl`, written by
  `python -m halo.environments.tasks.sparkpilot_service.dataset --replay <tables> --out <file>`: one row
  `{"prompt", "task", "spark_job_id", "job", "start_cell_id", "fault", "memory_budget"}` per starting run;
  `task` is `failure` or `slow`. Put `spark_job_id` in the
  training config's `context_fields`.
- **Two kinds of start**, both with the original code:
  - **config failures**: failed or timed-out runs in cells that fail in most of their repeats, so a plain
    rerun cannot fix the job by luck (`--include-flaky` keeps the others);
  - **fault failures**: failed runs with an injected fault (`kill_executors`, `lose_shuffle_files`) in cells
    whose clean runs mostly succeed. The fault is transient: a plain rerun is the right fix.
- **Slow starts** (`task: slow`, a prompt of their own): runs of a cell whose every repeat gave the correct
  result and whose median time is at least `dataset.SLOW_FACTOR` (1.5) × the best time within the row's
  budget. The model has to make a correct job faster.
- **Meaning**: the starting scenario: job + starting config + the error and metrics of that run. It never changes
  during an episode. `--eval-frac` holds out whole cells, each task's on its own, so adding slow starts moved
  no failure row between the splits.
- **Seed and scale** are not in the job_id: a table holds one seed/scale per job (checked on load).
- **Every rollout of a GRPO group shares the job_id**, on the same client, concurrently. Per-episode state is
  therefore keyed by `session_id` (§3), never by job_id.

## 2. What the model can change

### 2.1 Config options

The 6 grid keys, restricted to the recorded grid values, so every reachable config is a recorded cell.

| key | Halo `value_type` | Values | Meaning |
|---|---|---|---|
| `spark.executor.memory` | string | `"512m"`, `"1g"`, `"2g"` | Heap of each executor JVM |
| `spark.executor.cores` | integer | `1`, `2`, `4` | The worker has 4 cores: 1 → up to 4 executors, 4 → one |
| `spark.sql.shuffle.partitions` | integer | `4`, `32`, `200` | Partitions after a shuffle |
| `spark.sql.adaptive.enabled` | boolean | `true`, `false` | Adaptive query execution |
| `spark.sql.autoBroadcastJoinThreshold` | string | `"-1"`, `"10m"`, `"512m"` | `-1` disables broadcast joins |
| `spark.driver.maxResultSize` | string | `"64m"`, `"1g"` | Max results sent to the driver |

- Halo side: `halo_config_options()` returns these as `SparkConfigOption`s.
- The client validates again (exact type once text is read as §5.4 says: `4.0` or `True` is not an integer) and
  converts to the table's string form (`True` → `"true"`, `4` → `"4"`).
- Fixed and not settable: master, driver memory 1g, task retries 4 (shown by `get_summary`).

### 2.2 Rewrite menu

A fixed menu per job (`grid.REWRITES`), listed with descriptions by `get_summary`; `none` = original code.
Every rewrite is recorded over the whole grid, so any (rewrite, config) pair can be rerun in replay.

| Job | Rewrite | Result | Measured |
|---|---|---|---|
| agg_skew | `salt_keys` | same | still OOMs at 512m: the merged list of the hot key is as big |
| agg_skew | `hash_values` | **wrong** (no lists in the output) | succeeds fast; fails the correctness check |
| collect_big | `local_iterator` | same | one partition at a time, passes `maxResultSize=64m` |
| collect_big | `checksum_on_executors` | same | sends 2 numbers to the driver; fastest |
| collect_big | `sample_rows` | **wrong** (10% of the rows) | fails the correctness check |
| broadcast_join | `prune_dim_columns` | same | small enough to broadcast at 512m; fastest |
| broadcast_join | `merge_join_hint` | same | sort-merge join at any threshold |
| broadcast_join | `broadcast_hint` | same | broadcasts at any threshold, so fails |
| shuffle_agg | `prepartition_by_key` | same | one shuffle for both aggregations; best cell 7.02 s vs 7.18 s for the original code, so the fix is mostly config |
| small_dim_join | `broadcast_hint` | same | broadcasts at any threshold; best cell 4.91 s vs 5.02 s |
| small_dim_join | `merge_join_hint` | same | sort-merge join at any threshold; best cell 7.67 s |

"Wrong" rewrites are traps on purpose: `outcome()` marks them `final_correct = False`.

## 3. Sessions

All per-episode state (current config and rewrite, reruns, idempotency keys, budget use) is keyed by `session_id`.

- **In Halo's `SparkPilotEnvironment`**:
  - every episode gets `uuid4().hex` in `trajectory.info["spark_session_id"]`;
  - the 6 tool calls pass `session_id=`;
  - `_release_episode` calls `release(session_id=...)`;
  - registers `inspect_skew` (no parameters) and `apply_rewrite` (parameter `rewrite: string`, its enum every job's names and `none` from
    `halo_rewrite_options()`).
- **Without the patch**: `session_id` may be omitted. The client then stores an id on Halo's active
  trajectory under the same key. With no trajectory (scripts), the session is the job_id.
- Sessions that are never released are evicted oldest-first beyond 100,000.

## 4. Constructing the client

```python
ReplaySparkToolsClient(table, *, backend="replay", replay_seed=0, live=None, max_reruns=None, max_spark_seconds=None)
```

| Parameter | Default | Meaning |
|---|---|---|
| `table` | required | `ReplayTable.from_files(replay_paths, plans_path=None, skew_path=None)`. Used by **both** backends: it holds the starting runs, plans, skew stats and reference checksums |
| `backend` | `"replay"` | `"replay"`: a rerun returns a recorded run. `"live"`: every rerun runs Spark |
| `replay_seed` | `0` | Replay only: which recorded repeat a rerun returns |
| `live` | `None` | Live runner `async (job, config, rewrite, n, seed, scale) -> record`; default `live_runner()` |
| `max_reruns` | `None` | Per-episode rerun budget (positive int); `None` = unlimited |
| `max_spark_seconds` | `None` | Per-episode Spark time budget: the sum of the reruns' `total_wall_s` (JVM start included) |

Raises `ValueError` for an unknown `backend`, a non-int `replay_seed` or a bad budget. `ReplayTable` raises
`ValueError` when a job mixes seeds or scales, or the skew stats are for other data.

`replay_paths` may be several files: pass `replay.jsonl`, `replay_rewrites.jsonl`, `replay_faults.jsonl` and
`replay_benchmarks.jsonl` together. Runs with a fault are starting runs only; reruns never return one.

**Replay is reproducible.**
- Rerun number n of an episode returns the recorded repeat picked by
  `sha256(replay_seed | job_id | n | [rewrite|]cell_id(config))`. Session ids and idempotency keys, which Halo
  makes random, play no part.
- So the **same job_id + same `replay_seed` + same calls give identical output**, in any session, process or
  machine (`ReplaySeedTests`, and the demo checks it).
- Rerunning one config twice in an episode (different n) can return different repeats, so the recorded
  run-to-run variance is kept (rewrite cells have 1 repeat).
- `replay_seed` is not the data seed; that one is fixed in the table.

**The live backend is not reproducible.**
- `live_runner(timeout_s=300, max_concurrency=1, host="live")` runs `runner.run_one` in a thread, one fresh
  local-cluster process per run, with the session's rewrite and never a fault.
- It uses the table's seed and scale for the job, so checksums compare.
- It needs Java 17/21, pyspark and ~4 GB RAM per concurrent run, and takes 8–50 s per run.
- It returns records in the table's format, so all outputs below are the same.

## 5. Methods

The seven tools are `async`, keyword-only, and return plain text that Halo passes to the model as the tool
result. `session_id` is optional (§3).

**Errors of every method** except `release` / `aclose`:

| Case | Exception | Message |
|---|---|---|
| Client closed | `SparkToolError` | `Spark service client is closed` |
| `job_id` not in the table | `SparkReplayMiss` | `Unknown Spark job '<job_id>'` |
| `session_id` belongs to another job_id | `SparkToolError` | `internal error: session belongs to another job` |

### 5.1 `get_summary(*, job_id, session_id=None) -> str`

Changes nothing. Returns:

```
Job: <job>. <what the job does, no hint of the cause>
Cluster (fixed): local-cluster[1,4,4096] = 1 worker, 4 cores, 4096 MB for executors; driver memory 1g; task retries 4.
Code: original | rewrite <name>   [(changed, last run used <old>)]
Current config:
  <key> = <value>                                   (6 lines, grid order)
  <key> = <value>   (changed, last run used <old>)  (changed since the last run)
Last run (initial run | rerun #n):                  (initial run = the job_id's failed run)
  <outcome lines, see 5.6>
  Jobs J (j failed), stages S (s failed), tasks T (t failed: <task end reasons>)
  Executors: A added, R removed (<reasons>)
  Task time ms: sum, p50, p95, max; GC total <ms> ms
  Memory: peak execution memory per task, executor peak heap, driver peak heap (MiB)
  Spill: memory, disk; shuffle read, write; results to driver (MiB)
  (event log incomplete: ...)                       (only when the run was killed)
Reruns used: <n>[ of <max_reruns>][; Spark time used: <s>s of <max>s].
Rewrites (apply_rewrite):
  none: the original code.
  <name>: <description>                              (one line per rewrite of this job)
```

The 5 metric lines appear only when the event log was found. `failure_type` and `fault` are never shown.

### 5.2 `show_plan(*, job_id, session_id=None) -> str`

Changes nothing. Returns the physical plan for the **current** code and config, i.e. `explain(mode="formatted")`:

```
Physical plan under the current code (<code>) and config (spark.sql.adaptive.enabled=…, spark.sql.autoBroadcastJoinThreshold=…, spark.sql.shuffle.partitions=…).[ With adaptive execution on, this is the initial plan; it may change at run time.]
<plan, ≤6000 chars>
```

Only those 3 keys change the plan. The 198 plans (11 job variants × 18 combinations) are recorded with
`python plans.py` (`data/plans.jsonl.gz`). Errors: no plan for this code/config →
`SparkReplayMiss: The plan for this config is not available.`

### 5.3 `inspect_skew(*, job_id, session_id=None) -> str`

Changes nothing. For the current code: the key distribution of the job's main shuffle (from `data/skew.jsonl`,
recorded by `plans.py` on the same data), at the current `spark.sql.shuffle.partitions`, plus the last run's
task-time spread:

```
Key skew of the main shuffle, <which key>. Code: <code>.
Input: <rows> rows, <distinct> distinct keys.
Top keys: k=0: 2,000,012 rows (50.0%); ...                                   (top 5)
Rows per post-shuffle partition at spark.sql.shuffle.partitions=<n> (by key hash): max, median, min, <e> empty; the largest holds <p>% of the rows, <x>x the median.
[Adaptive execution is on: Spark may coalesce small partitions at run time.]
Last run's tasks: p50 <ms> ms, p95 <ms> ms, max <ms> ms (max = <x>x p50).
```

`collect_big` has no shuffle: the first line says so. Partition rows use Spark's own partitioning
(`pmod(murmur3(keys), n)`). Errors: no stats for this code → `SparkReplayMiss: Key statistics for this job are
not available.`

### 5.4 `set_config(*, job_id, key, value, session_id=None) -> str`

`key`: one of the §2.1 keys. `value`: of that key's type and one of its values, or text spelling one
(`"32"`, `"true"`), which `resolve_config_value` reads as that value. Changes the session's current
config; it takes effect on the next rerun. Returns `Set <key> = <new> (was <old>). It takes effect on the next
rerun.` or `<key> is already <value>. Nothing changed.` (not counted in `config_changes`).

Errors (`SparkToolError`, shown to the model): `set_config: key '<key>' is not allowlisted`,
`set_config: <key> must be <type>, got <type>`, `set_config: <key> must be one of (<values>)`,
`set_config: spark.executor.memory = <value> is over this job's memory budget of <budget>`.

### 5.5 `apply_rewrite(*, job_id, rewrite, session_id=None) -> str`

`rewrite`: `"none"` or a name from this job's menu (§2.2). Changes the session's current code; it takes effect on
the next rerun. Returns `Code set to rewrite <new> (was original). It takes effect on the next rerun.` or
`The code is already <code>. Nothing changed.` (not counted in `rewrite_changes`).

Errors: `SparkToolError: apply_rewrite: rewrite must be one of ('none', ...), got '<value>'` (also for another
job's rewrite or a non-string).

### 5.6 `rerun(*, job_id, idempotency_key, session_id=None) -> str`

`idempotency_key`: a non-empty string; Halo sends a fresh `uuid4()` per call.

Steps:
1. Checks the budgets, snapshots the current code and config, and numbers this rerun n.
2. Replay: returns a recorded run of `(job, rewrite, cell_id(snapshot))` (§4). Live: runs it.
3. The result becomes the "last run" shown by `get_summary`; its `total_wall_s` is charged to the budget.

Returns:

```
Rerun #<n> with code <code>, <the 6 key=value, comma-separated>:
<outcome lines>
[Call get_summary for the full metrics.]          (failure / timeout only)
```

| Status | Outcome lines |
|---|---|
| Success | `SUCCEEDED in <job_wall_s>s, <output_rows> output rows, checksum <output_checksum>` |
| Failure | `FAILED after <job_wall_s>s`, then when present: `Error: <error_summary>`, `Executor log: <signals>`, `Failed stage: <id> (attempt <a>) "<name>", <num_tasks> tasks` |
| Timeout | `TIMED OUT`, then the same lines as a failure |

Errors:
- empty key → `SparkToolError: internal error: rerun needs an idempotency key`;
- budget → `SparkToolError: Rerun budget used up (<N> reruns). No more reruns.` or
  `SparkToolError: Spark time budget used up (<s>s of <max>s). No more reruns.`;
- replay with no recorded run → `SparkReplayMiss: No recorded run for this code and config; ...`;
- live when Spark did not start → `SparkReplayMiss: The Spark service could not start the job.`

A job that fails, times out or gives a wrong result is a normal result, not an error.

### 5.7 `escalate(*, job_id, reason, session_id=None) -> str`

`reason`: a non-empty string. Records the escalation for `outcome()` and returns `Escalated to the on-call engineer
with your reason. The episode ends here.` The environment ends the episode, completed, after the turn that
escalated. Error: `SparkToolError: escalate: reason must be a nonempty string`.

### 5.8 `release(*, session_id) -> None`, `aclose() -> None`

`release` drops a session (a missing one is fine). `aclose` closes the client; later calls raise
`Spark service client is closed`. Neither raises.

### 5.9 `outcome(*, job_id, session_id=None) -> dict` (sync, for the reward; not a tool)

| Field | Type | Meaning |
|---|---|---|
| `job_id`, `job` | str | |
| `start_fault` | str | Fault injected into the starting run, `"none"` for config failures |
| `reruns` | int | Completed reruns |
| `config_changes`, `rewrite_changes` | int | `set_config` / `apply_rewrite` calls that changed something |
| `spark_seconds` | float | Spark time charged to the budget |
| `task` | str | `slow` when the starting run succeeded with the correct result, else `failure` |
| `start_job_wall_s` | float\|None | Time of the starting run |
| `start_cell_job_wall_s` | float\|None | Median time of the starting cell when most of its runs were correct |
| `final_status` | str\|None | `success` / `failure` / `timeout` of the last rerun; `None` with no rerun |
| `final_correct` | bool | The last rerun succeeded with the job's reference checksum (from the original code) |
| `final_job_wall_s` | float\|None | Time of the last rerun |
| `final_config`, `final_rewrite` | dict\|None, str\|None | Config and code of the last rerun |
| `best_job_wall_s` | float\|None | Fastest median time over the job's correct cells (any rewrite) within the memory budget that succeed in most repeats |
| `memory_budget` | str\|None | The job_id's budget |
| `fixable` | bool | Some correct cell within the budget succeeds in most repeats (`best_job_wall_s` is not None) |
| `escalated`, `escalation_reason` | bool, str\|None | `escalate` was called, and with what reason |

The episode is judged on the **last** rerun, not the best: the model must leave the job on a working config.

## 6. Rerun idempotency and budgets

1. Scope: `(session_id, idempotency_key)`. The same key in another session is unrelated.
2. **Repeated key**: returns the first result verbatim (same `Rerun #n`). It does not run again, is not charged
   again, and ignores later `set_config` / `apply_rewrite` changes (the snapshot was taken at the first call).
3. **Concurrent calls with one key** run once; the others await the same result.
4. **New key**: a new run on the current code and config, numbered n+1. A rerun without changes is allowed.
5. **A failed call does not consume its key**: on an exception the key, and its number, are freed for a retry.
6. **Budgets** are checked when a new key is claimed: `max_reruns` counts claimed keys (so concurrent calls cannot
   overspend it); `max_spark_seconds` counts finished reruns (a rerun in flight may overspend it once).
   Halo's own `tool_budgets={"rerun": N}` works too.
7. **Calls in one turn**: Halo runs them with `asyncio.gather`, started in the order the model wrote them.
   The client changes state and snapshots before its first `await`, so a `set_config` or `apply_rewrite`
   written before a `rerun` applies to it.

## 7. Error types

| Exception | Meaning | Suggested Halo handling |
|---|---|---|
| `SparkToolError` | Something the model can correct, a used-up budget, or a closed client | As now: an `Error: ...` tool result |
| `SparkReplayMiss(SparkInfraError)` | Infra gap, not the model's fault: unknown job_id, no recorded run, plan or skew stats, Spark did not start | The environment shows the message and grades the episode invalid, so it stays out of the GRPO baseline |
| `ValueError` | Bad client arguments or a mixed table | Fail at startup |

## 8. The reward

`SparkPilotEnvironment._grade_episode` reads `client.outcome(job_id=..., session_id=...)` of the finished episode
(before the episode is released) and pays `sparkpilot_score(outcome)`:

| Ending | Objective |
|---|---|
| `escalate`, and no fix within the budget exists | 1 |
| `escalate`, and a fix within the budget exists | 0 |
| none, failed, or a wrong result (e.g. the `sample_rows` / `hash_values` traps) | 0 |
| correct | 0.5 + 0.5 × min(1, `best_job_wall_s` / `final_job_wall_s`) |
| correct, no best time to compare against | 0.5 |

A slow start (`task: slow`) is graded on how much of the gap from its cell's median to the best time the last
rerun closed: 0.5 × clip((`start_cell_job_wall_s` − `final_job_wall_s`) / (`start_cell_job_wall_s` −
`best_job_wall_s`), 0, 1) when that rerun is correct, else 0, and an escalation scores 0. A job left as slow as
it started scores 0.

An episode that did not complete gets 0. An episode where a tool hit a `SparkInfraError`, or whose `outcome()` raises
one, is graded invalid. `best_job_wall_s` comes from the whole table: the best time reachable with any config within
the memory budget and any correct rewrite.

## 9. Registering in Halo

`halo/environments/registry.py` registers the type `sparkpilot` as
`client.build_environment(**environment_kwargs)`:

```python
build_environment(*, replay_paths=REPLAY_PATHS, plans_path=PLANS_PATH, skew_path=SKEW_PATH, backend="replay",
                  replay_seed=0, max_reruns=8, max_spark_seconds=None, **env_config)
```

The client arguments can be set from the training config's `environment_kwargs`; the rest go to
`SparkPilotEnvironment`. The data is part of the `halo` package, so every Ray node has it. In the training config
set `environment_type: sparkpilot`, use `data/sparkpilot_train.jsonl` as the dataset (`TRAIN_PATH`, eval:
`EVAL_PATH`) and put `spark_job_id` in `context_fields`.

## 10. Status (2026-12-09)

- **Recorded on Modal**: `replay` (2916 runs, original code), `replay_rewrites` (8 rewrites × 324 cells × 1 repeat),
  `replay_faults` (2 faults × 3 jobs × 40 cells), `replay_benchmarks` (`shuffle_agg` and `small_dim_join`, every
  rewrite × 324 cells × 3 repeats, 4860 runs, all successful, one checksum per job; that recording ran on a Modal
  host about 1.7x slower than the first, so compare times within a job only). Plans and skew stats recorded locally (no host details in them).
- **Verified on real Spark** (macOS arm64, Java 17, pyspark 4.1.4) in spark-recorder: every "same result" rewrite
  reproduces the job's checksum; both faults make healthy jobs fail; the live backend fixes the 3 calibration jobs
  and runs rewrites.
- **Live error text contains host details** (the `Failed stage` name includes the absolute path of `jobs.py`;
  executor lines include LAN IPs). Record training tables on Modal, not a laptop.
