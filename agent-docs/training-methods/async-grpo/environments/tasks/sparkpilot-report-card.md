# SparkPilot Report Card

`scripts/environments/sparkpilot_eval/evaluate.py` scores eval runs of the [SparkPilot environment](sparkpilot.md) on more than their reward: how each episode ended, how fast and how cheap a fix was, and how many reruns and tool calls it took. It reads what a run wrote and the packaged replay table. It needs no GPU and no Spark, and runs in the Halo image from the repository root:

```bash
python -m scripts.environments.sparkpilot_eval.evaluate \
    --trajectories base=results/base.jsonl sft=results/sft.jsonl \
    --reference_policies --output_path results/report.json
```

`--trajectories <name>=<file>` reads what `eval_env.py --env_type sparkpilot --save_trajectories` writes. That run needs `--id_field spark_job_id`, since the card finds each episode's job by it:

```bash
python scripts/environments/inference/eval_env.py --env_type sparkpilot \
    --dataset halo/environments/tasks/sparkpilot_service/data/sparkpilot_train.eval.jsonl \
    --context_fields spark_job_id --id_field spark_job_id --group_by job --num_examples 0 \
    --base_url http://localhost:8000/v1 --model <served name> --save_trajectories results/base.jsonl
```

The card replays each episode's tool calls on the recorded runs and takes every number from the Spark service's own `outcome()`. It refuses a file whose replayed score differs from the objective the run recorded, so a wrong `--replay_seed` or another replay table is refused wherever it changes a score. It also refuses an episode that records no objective, which a run whose reward config has no environment term writes. A refused file ends the script with the run's name and the reason.

`--episode_records <name>=<file>` reads the `--out` of [`sparkpilot_service/evaluate.py`](sparkpilot.md#evaluation), beside trajectory files or in place of them. Two things differ from a trajectory file:

- A line without a `successful_tool_calls` count leaves `tool accuracy` and `composite score` at `n/a`; the script writes one on every line it grades.
- Its summary's `fixed_rate` and `false_escalation_rate` are not the card's `fixed` and `false escalation`. Both judge a fix with `is_fixed`, but the summary also counts an escalation after a correct rerun as fixed and divides false escalations by the episodes a fix exists for. The card counts every escalation as an escalation and divides each share by all episodes.

## Endings

Every episode ends in exactly one of six ways:

| Ending | Meaning |
|---|---|
| fixed | The episode gave its final answer and the last rerun succeeded with the correct result; from a slow start, also within `SLOW_FIXED_FACTOR` times the best time |
| escalated | The episode called `escalate` on a job that no code and config within its memory budget fixes: the right call |
| wrong result | The last rerun succeeded with another result (the `hash_values` and `sample_rows` rewrites do this) |
| unfinished | The last rerun was correct, but the episode ended before a final answer: out of turns, or on a request that timed out or outgrew the served context |
| not fixed | The last rerun failed or timed out, there was no rerun, or a slow start's last rerun stayed slower than that |
| false escalation | The episode called `escalate` on a job that a change within its memory budget fixes |

On a failed start only `fixed` and `escalated` score above 0. A completed slow start whose last rerun is correct and that does not escalate earns its share of the time gained, fixed or not.

## Columns

| Column | Definition |
|---|---|
| fixed | Share of episodes that end fixed |
| escalated, false escalation | Share of episodes that end in each escalation |
| wrong result | Share that end with a wrong result |
| speed ratio | Over fixed episodes: the job's best recorded time over the last rerun's time, capped at 1 |
| resource | Over fixed episodes: executor memory in GB times executor cores of the last rerun (0.5 to 8) |
| reruns, tool calls | Mean per episode |
| tool accuracy | Tool calls that ran without an error over all tool calls |
| training score | Mean `sparkpilot_score`, the objective the run recorded (see [the grade](sparkpilot.md)) |
| composite score | 1 for a right escalation; otherwise 0 unless fixed, else 0.45 + 0.30 × speed ratio + 0.15 × efficiency + 0.10 × tool accuracy |

Efficiency is half the grid's smallest executor over the one used, half 1 over the number of reruns. No model run has tuned the composite's weights. A failed start has no runtime before the fix, so the speed ratio stands in for a runtime gain. Generalization is the same card on a [held-out split](sparkpilot.md#held-out-splits).

A fixed episode with no time to compare has no speed ratio: the Spark service keeps no best time for a job none of whose configs succeeds in most runs. The speed ratio leaves such an episode out, the card's `fixed_without_time` counts it and `evaluate.py` prints the count under the table; the composite score is then `n/a`. The packaged table has no such episode.

The fixed rate, speed ratio, training score and composite score each carry a 95% bootstrap interval over episodes. Every row is also given per job and per start cause: `start:config`, the starting config fails; `start:fault`, an injected fault made a working config fail; `start:slow`, the starting config runs correctly but slowly.

## Reference policies

`--reference_policies` adds two policies that need no model, played on `--dataset` (the packaged eval rows by default) by `reference_policies.py`:

- `rerun_only` changes nothing and reruns once: the floor.
- `best_known` switches to the code and config with the job's best recorded time within the start's memory budget, then reruns; where none gives the correct result, it escalates: the ceiling.

On the 765 packaged eval rows, 456 of which start slow and 26 of which no change within their budget fixes:

| policy | group | n | fixed | escalated | speed ratio | resource | tool calls | training score | composite score |
|---|---|---|---|---|---|---|---|---|---|
| rerun_only | all | 765 | 0.033 | 0.000 | 0.512 | 3.32 | 1.00 | 0.038 | 0.026 |
| rerun_only | start:config | 284 | 0.000 | 0.000 | n/a | n/a | 1.00 | 0.000 | 0.000 |
| rerun_only | start:fault | 25 | 1.000 | 0.000 | 0.512 | 3.32 | 1.00 | 0.756 | 0.794 |
| rerun_only | start:slow | 456 | 0.000 | 0.000 | n/a | n/a | 1.00 | 0.022 | 0.000 |
| best_known | all | 765 | 0.965 | 0.034 | 0.982 | 1.73 | 5.22 | 0.692 | 0.952 |
| best_known | start:config | 284 | 0.908 | 0.092 | 0.971 | 1.63 | 4.64 | 0.987 | 0.953 |
| best_known | start:fault | 25 | 1.000 | 0.000 | 0.957 | 1.96 | 4.64 | 0.979 | 0.941 |
| best_known | start:slow | 456 | 0.998 | 0.000 | 0.990 | 1.78 | 5.61 | 0.493 | 0.953 |

A plain rerun fixes every fault row and no config or slow row, so a model has to change something to score. A fix of `best_known` is one draw of the best cell's recorded runs, so its speed ratio sits a little below 1, and one slow start in 456 misses the slow factor. A slow start scores at most 0.5.

## Limits

- The 25 fault rows give wide intervals.
- Memory times cores is a coarse resource measure; the cheapest config that still fixes the job would be a fairer one.
- A training run's reward is the objective plus Halo's per-call tool shaping; the card reports the objective alone.

`tests/cpu/environments/test_sparkpilot_eval.py` plays episodes through the real environment and its packaged table.
