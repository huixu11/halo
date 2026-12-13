# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @huixu11
- Branch of the public fork that holds the final code: ft-nemotron-sparkpilot

## What changed and why

SparkPilot teaches Nemotron 3.5 Lightning Base to repair Spark jobs that fail or run slowly, through tools that read the job, change its config or code, rerun it or escalate, within an executor-memory budget. The new built-in environment `sparkpilot` (`halo/environments/tasks/sparkpilot.py`) answers those tools from real Spark runs recorded on Modal (`sparkpilot_service/`), so training needs no Spark and every rerun is reproducible. Halo refuses online RL on Nemotron-H, so `sparkpilot_service/offline.py` turns served episodes into offline GRPO rows, one decision point each, rewarded by the episode it leads to. The Base never trained its chat and tool-call tokens, so `scripts/before_training/copy_token_rows.py` copies those rows from the instruct release before SFT on the instruct release's graded episodes and on demonstrations of the repair rules. Offline GRPO on that model's own sampled turns did not beat it (see Limits), so the submitted model is the SFT one.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), the instruct release of the same model: `scripts/before_training/copy_token_rows.py` copies its rows of three chat tokens into a copy of the Base before SFT, most of the SFT rows are turns of its graded SparkPilot episodes, and `jinja-templates/nemotron/nemotron-3.5-lightning.jinja` is a copy of its chat template. The manifest's `builds_on` has the counts.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Offline GRPO did not beat the SFT model, so the submitted model is the SFT one. Both runs started from it, trained on 2,670 decision-point groups it sampled on the training split, and were scored on the frozen broadcast_join eval (324 episodes, seeds 0, 1 and 2, commit 1233923b) against the SFT model scored the same way: 0.708, 0.695 and 0.694. With the shipped recipe (no KL term, learning rate 5e-6) the model stopped calling tools and scored 0.000 on every seed. With kl_beta 0.05, learning rate 1e-6 and each group's rewards averaged over identical actions (scripts/environments/sparkpilot/action_rewards.py), it kept its tool calls but scored 0.490, 0.511 and 0.525, worse on 70, 72 and 65 of 108 start cells (p at most 1e-12). It spent its turns on show_plan and inspect_skew: on seed 1, 63 episodes ran out of turns against 12 for the SFT model. Reports: competition/artifacts/grpo. The kl_beta 0.05 model is public, and the manifest's `notes` has its address.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @huixu11, 2026-12-03
- Rules read and accepted by: @XinyiXiang, 2026-12-05
- Rules read and accepted by: @KiraZhang-Keqi, 2026-12-07
- Rules read and accepted by: @etherimirr, 2026-12-12

**A contributor who is not a participant.** @xiaoxuansu (git author `xiaoxuansu11041104`) is not an accepted participant of the competition. She wrote three commits on this branch, 3012ac70, b67b8f6d and ffafc993: the rule demonstrations, the scripts that build held-out splits and measure eval overlap, and the launcher's `--dataset` option. The team later changed the first two only in part. Part of the SFT data comes from the first, the frozen eval is drawn from a split the second builds, and every scored run used the third. The manifest's `notes` has the rest.
