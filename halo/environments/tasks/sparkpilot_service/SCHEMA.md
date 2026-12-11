# Replay table record format (schema_version 0.2)

One JSON object per line (JSONL). One line = one job × code variant × one config cell × one repeat, optionally
with an injected fault. 0.1 records have no `rewrite` / `fault` fields; they are read as `"none"`.

| File | Runs | Lines |
|---|---|---|
| `data/replay.jsonl.gz` | original code, 3 jobs × 324 cells × 3 repeats | 2916 |
| `data/replay_rewrites.jsonl.gz` | the 8 rewrites (`grid.REWRITES`) × 324 cells × 1 repeat | 2592 |
| `data/replay_faults.jsonl.gz` | original code with a fault (`grid.FAULTS`), 40 succeeding cells per job × 2 faults × 1 repeat | 240 |
| `data/replay_benchmarks.jsonl.gz` | `shuffle_agg` (original + 1 rewrite) and `small_dim_join` (original + 2 rewrites) × 324 cells × 3 repeats | 4860 |

## Keys and grouping

| Field | Type | Meaning |
|---|---|---|
| `record_id` | str | `"{job}|{cell_id}|r{run_idx}"`; with a rewrite or fault `"{job}|{cell_id}|rw:{rewrite}|fault:{fault}|r{run_idx}"` (each part only when not `none`); unique (`grid.record_id`) |
| `rewrite` | str | Code variant from `grid.REWRITES`, `"none"` = original code |
| `fault` | str | Injected runtime fault from `grid.FAULTS` (`kill_executors`, `lose_shuffle_files`), `"none"` = none |
| `fault_log` | list\|null | What the injector did, e.g. `[{"t_s": 3.5, "killed_executors": 2}]`; null without a fault |
| `job` | str | `agg_skew` / `collect_big` / `broadcast_join` / `shuffle_agg` / `small_dim_join` |
| `cell_id` | str | 10-char hash of the config (`grid.cell_id`), stable per config. **Group the repeats by (job, rewrite, fault, cell_id)** |
| `cell_index` | int | 0–323, position in the grid (only in Modal / local-grid output) |
| `run_idx` | int | Repeat number 0, 1, 2 |
| `seed` | int | Data-generation seed (0 everywhere, so checksums compare across configs) |
| `schema_version` | str | `"0.2"` (0.1 had no `rewrite`, `fault`, `fault_log`) |

## Inputs (what the model chooses)

| Field | Type | Meaning |
|---|---|---|
| `config` | dict[str,str] | The 6 grid keys, string values: `spark.executor.memory` {512m,1g,2g}, `spark.sql.shuffle.partitions` {4,32,200}, `spark.sql.adaptive.enabled` {false,true}, `spark.sql.autoBroadcastJoinThreshold` {-1,10m,512m}, `spark.driver.maxResultSize` {64m,1g}, `spark.executor.cores` {1,2,4} |
| `fixed_conf` | dict | Config that never changes (master `local-cluster[1,4,4096]`, driver.memory 1g, ...) |
| `job_params` | dict | `{"scale": 1.0}`, data size |

## Outcome (labels)

| Field | Type | Meaning |
|---|---|---|
| `status` | str | `success` / `failure` (the job raised) / `timeout` / `infra_error` (Spark never started: **drop or rerun these rows**) |
| `failure_type` | str\|null | `executor_oom` (OutOfMemoryError in the executor log) / `executor_lost` (executor died without one, e.g. killed, exit code 137) / `fetch_failed` (shuffle output missing) / `driver_max_result_size` / `broadcast_oom_driver` / `driver_oom` / `driver_crash` / `timeout` / `infra_error` / `other`; rule-based, see `runner.classify_failure`. Never shown to the model |
| `error_summary` | str\|null | The error without Java stack frames, ≤1500 chars. **The failure log the model sees** |
| `executor_log_signals` | list[str] | Key lines from executor stderr, e.g. `"java.lang.OutOfMemoryError: Java heap space"`. The driver-side error often only says `RejectedExecutionException` / `FetchFailed`; the real cause is here |
| `job_wall_s` | float\|null | Job time in seconds, excluding JVM/container start. On success, the cost in the reward |
| `startup_s` | float\|null | JVM + SparkSession + first executor registration |
| `total_wall_s` | float | The whole child process |
| `output_rows` | int\|null | Output rows on success |
| `output_checksum` | str\|null | Order-independent checksum of the output on success. **Every successful row of one job + seed + scale must match**; a different one means a wrong result |

Correct checksums at seed 0, scale 1.0: `agg_skew` 702475215, `collect_big` 986906072, `broadcast_join` 384364310, `shuffle_agg` 1463570859, `small_dim_join` 1128725938.
Rewrites described as "Same result" reproduce them; `hash_values` and `sample_rows` give other checksums (a
wrong result).

## `metrics` (from the Spark event log)

| Field | Meaning |
|---|---|
| `event_log_found` / `event_log_complete` | Log found / closed normally (false when killed by the timeout; numbers may be partial) |
| `num_jobs`, `num_failed_jobs`, `num_stages`, `num_failed_stages` | Counts (stage retries included) |
| `failed_stage` | First failed stage: `{stage_id, attempt, name, num_tasks, failure_reason}`; null on success |
| `num_tasks`, `num_failed_tasks`, `task_end_reasons` | Task counts, e.g. `{"Success":38,"ExceptionFailure":5,"ExecutorLostFailure":1}` |
| `executors_added`, `executors_removed`, `executor_removed_reasons` | The worker restarts dead executors; many removals mean repeated OOM (exit code 52 = OOM) |
| `task_run_time_ms` | `{sum, max, p50, p95}` |
| `gc_time_ms_sum` | GC time summed over tasks |
| `peak_execution_memory_max_bytes` | Max execution memory of one task (Spark's accounted part) |
| `executor_peak_jvm_heap_bytes` / `driver_peak_jvm_heap_bytes` | JVM heap peaks (sampled every 500 ms; short jobs may read low or 0) |
| `memory_bytes_spilled`, `disk_bytes_spilled` | Spill |
| `shuffle_read_bytes`, `shuffle_read_records`, `shuffle_write_bytes`, `shuffle_write_records` | Shuffle |
| `result_size_bytes_sum` | Results sent to the driver (what maxResultSize limits) |

## `env` and time

`env`: `{host: "local"|"modal"|"live", spark_version, java_version, python, executors_at_start}`. `started_at`: UTC ISO time.

## Downstream use

- Label of a cell: the majority `status` of its repeats; time: the median `job_wall_s`.
- Runs with a fault are only starting scenarios: the fault is transient, so a rerun looks up the clean cell.
- Failure scenario = a failed run's `error_summary` + `executor_log_signals` + `metrics`; action = a new
  `config`; result = that cell's status / time from the table.
- Drop `status == "infra_error"`.
