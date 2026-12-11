# SparkPilot report card

Scores an eval run of the `sparkpilot` environment on more than its reward: how many jobs were fixed, how many
ended with a wrong result, how fast and how cheap the fix was, how many reruns and tool calls it took.

The environment, the replay table, its schema and the reward (`sparkpilot_score`) are Kira's
(`halo/environments/tasks/sparkpilot_service/`, `halo/environments/tasks/sparkpilot.py`). Nothing there is changed.
This folder only reads what an eval run wrote and reports on it.

## Run it

1. Play the eval rows with a served model. This is Halo's own eval script:

   ```bash
   python scripts/environments/inference/eval_env.py \
     --env_type sparkpilot \
     --dataset halo/environments/tasks/sparkpilot_service/data/sparkpilot_train.eval.jsonl \
     --context_fields spark_job_id --id_field spark_job_id --group_by job --num_examples 0 \
     --base_url http://localhost:8000/v1 --model <served name> \
     --save_trajectories results/base.jsonl
   ```

   `--id_field spark_job_id` is required: the report card finds each episode's job by it.

2. Print the report card of one or more runs, with the model-free floor and ceiling beside them:

   ```bash
   python scripts/environments/sparkpilot_eval/evaluate.py \
     --trajectories base=results/base.jsonl sft=results/sft.jsonl grpo=results/grpo.jsonl \
     --reference_policies --output_path results/report.json
   ```

Step 2 needs no GPU and no Spark. It replays each episode's tool calls on the recorded runs and takes every number
from the Spark service's own `outcome()`. It refuses a file whose replayed score differs from the objective the run
paid, so a wrong `--replay_seed` or another replay table cannot pass unnoticed. It also refuses an episode that
records no objective, which happens when the run's reward config has no environment term: such a replay has nothing
to be checked against. A refused file ends the script with the run's name and the reason.

### From a run of `sparkpilot_service/evaluate.py`

Kira's evaluation script (PR #6) also plays the eval rows with a served model. Its `--out` file goes straight into
the card, next to trajectory files or instead of them:

```bash
python -m halo.environments.tasks.sparkpilot_service.evaluate \
  --base-url http://localhost:8000/v1 --model <served name> --out results/sft.jsonl
python scripts/environments/sparkpilot_eval/evaluate.py \
  --episode_records sft=results/sft.jsonl --reference_policies
```

Two things differ from a trajectory file:

- Its lines do not say which tool calls ran without an error, so `tool accuracy` and `composite score` print `n/a`.
  Every other column is filled. If a line carries a `successful_tool_calls` count, both are filled too.
- Its summary's `success_rate` is not this card's `fixed`. `success_rate` counts every episode whose last rerun was
  correct. `fixed` also asks for the final answer, since the reward pays nothing without one. So
  `success_rate` = `fixed` + `unfinished`, and `fixed` is the lower of the two whenever a model runs out of turns.

## What is measured

Every episode ends in exactly one of four ways:

| Ending | Meaning |
|---|---|
| fixed | The episode gave its final answer and the last rerun succeeded with the correct result. The only ending the reward pays |
| wrong result | The last rerun succeeded with another result (the `hash_values` and `sample_rows` rewrites do this) |
| unfinished | The last rerun was correct, but the episode ran out of turns before a final answer |
| not fixed | The last rerun failed or timed out, or there was no rerun |

The columns, and the metric of the team plan (section 9.2) each one stands for:

| Column | Definition | Plan 9.2 |
|---|---|---|
| fixed | Share of episodes that end fixed | Task Success Rate |
| wrong result | Share that end with a wrong result | Correctness Rate (its complement) |
| speed ratio | Over fixed episodes: the job's best recorded time over the last rerun's time, capped at 1 | Optimization Regret |
| resource | Over fixed episodes: executor memory in GB times executor cores of the last rerun (0.5 to 8) | Budget Usage |
| reruns, tool calls | Mean per episode | Tool Calls, Budget Usage |
| tool accuracy | Tool calls that ran without an error over all tool calls | Tool Calling Accuracy |
| training score | Mean `sparkpilot_score`: 0 unless fixed, else 0.5 + 0.5 × speed ratio. The objective the run paid | |
| composite score | 0 unless fixed, else 0.45 + 0.30 × speed ratio + 0.15 × efficiency + 0.10 × tool accuracy | Plan 7.4 reward |

A fixed episode with no time to compare has no speed ratio: the Spark service keeps no best time for a job none of
whose configs succeeds in most runs. Such an episode is left out of the speed ratio, the card's `fixed_without_time`
counts it, and `evaluate.py` prints the count under the table. The composite score is then `n/a`, as it is not
reported with a part missing. The packaged table has no such episode: every successful run has a time.

Efficiency is half the grid's smallest executor over the one used, half 1 over the number of reruns. The composite's
weights are the plan's first guess and its efficiency term is a first version: both are for tuning once model runs
exist.

Runtime Improvement (plan 9.2) is not reported: every row starts from a failed run, so there is no runtime before
the fix. The speed ratio stands in for it. Generalization Rate is the same card on held-out rows (see below).

Each rate and score carries a 95% bootstrap interval over episodes. Every row of the card is also given per job and
per start cause (`start:config`: the starting config fails; `start:fault`: an injected fault made a working config
fail).

## Reference policies

Two policies that need no model bound the card (`reference_policies.py`):

- `rerun_only` changes nothing and reruns once.
- `best_known` switches to the code and config with the job's best recorded time, then reruns.

On the 309 eval rows:

| policy | group | n | fixed | speed ratio | resource | tool calls | training score | composite score |
|---|---|---|---|---|---|---|---|---|
| rerun_only | all | 309 | 0.084 | 0.465 | 3.35 | 1.00 | 0.062 | 0.066 |
| rerun_only | start:config | 284 | 0.004 | 0.260 | 4.00 | 1.00 | 0.002 | 0.003 |
| rerun_only | start:fault | 25 | 1.000 | 0.473 | 3.32 | 1.00 | 0.737 | 0.783 |
| best_known | all | 309 | 1.000 | 1.000 | 2.29 | 5.13 | 1.000 | 0.950 |

A plain rerun fixes every fault row and almost no config row, so a model has to change something to score. With the
original code only, the best training score a config change reaches is 1.00 on `agg_skew`, 0.73 on `collect_big`
and 0.88 on `broadcast_join`: above that, the model switched to a rewrite.

## Open points

- **Held-out jobs.** The eval rows hold out starting configs, not jobs: all three jobs are in the training rows too.
  The plan (6.3, 9.4) asks for jobs the model has not seen. That needs a fourth recorded job, or a rewrite or a fault
  kept out of training.
- **25 fault rows.** Their intervals are wide; more fault starts would tighten them.
- **Resource.** Memory times cores is coarse. Comparing with the cheapest config that still fixes the job would be
  fairer.
- **Training reward.** The reward a training run pays is this objective plus Halo's per-call tool shaping; the
  card reports the objective alone.

## Checks

`tests/cpu/environments/test_sparkpilot_eval.py` plays episodes through the real environment and its packaged table:
a fix with refused calls on the way, a trap rewrite, a fix that runs out of turns before its final answer, an
episode with no rerun, a tampered score, an episode with no objective, and both reference policies on all eval rows.
