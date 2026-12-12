# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none, this is a post-training track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @huixu11
- Branch of the public fork that holds the final code: work

## What changed and why

A Spark job fails, and someone has to find the settings that make it pass. This submission trains Qwen3-4B to do that. The model reads the job, its configuration, an executor-memory budget, the error and the runtime metrics. It answers with values for five Spark parameters, or with an escalation when no configuration within the budget can work.

Every outcome was recorded once on real Spark: 22 scenarios, 108 configurations, 2 runs each. The training targets and the eval both read that table, so scoring a model needs no cluster. The code is in `scripts/environments/spark_recovery/`, and the recipe `examples/sft/qwen3/qwen3-4b-spark-recovery-lora.yaml` is plain Halo SFT with LoRA. The [model](https://huggingface.co/huixuhsu/Qwen3-4B-Instruct-2507-spark-recovery) and the [dataset](https://huggingface.co/datasets/huixuhsu/spark-failure-recovery) are public.

## Result

The mean score on 250 held-out items, from 0 to 1, goes from 0.290867 for the base model to 0.772256 for the published checkpoint. Both are means over eval seeds 0, 1 and 2 on draw 0 of the main split, decoded greedily with at most 512 answer tokens and served by vLLM 0.32.0 in bfloat16 on one L4. The training seed is 42, on one H100.

- Main split, two more draws scored once after the checkpoint was chosen: 0.317652 to 0.784372, and 0.358448 to 0.764819. These and the points below scored the checkpoint as the training run's Volume holds it, before its upload.
- Extra split, a job template no training row uses: 0.160572 to 0.611781.
- Range join scenario of the main split, draw 0: 0.762412 to 0.686192, below the base model.
- General ability, correct answers of the base model and of the checkpoint: MMLU 1011 and 1016 of 1447, GSM8K 652 and 635 of 712, BFCL 496 and 495 of 515.
- Four runs of the recipe with the same seed score 0.762174, 0.743682, 0.775343 and 0.781291 on draw 0. The third was chosen among the first three and is the published one; the fourth ran after the choice.
- An offline GRPO stage after SFT scored 0.711332 and 0.716614 on draw 0 and is not submitted.
- A second training target, the configuration of the best expected score, scored 0.746590, 0.740745 and 0.744665 on draw 0 in three runs, each below three of the four runs above. It was not lower on the extra split, and is not submitted.

## How to reproduce

```bash
python scripts/environments/spark_recovery/train.py --split scripts/environments/spark_recovery/splits/main.json --output_dir /tmp/spark-recovery-run
```

One GPU, measured on an H100, 10 minutes. It writes the merged checkpoint to `sft/merged` in the output directory. The eval is `finetune.eval_command` of the manifest, against a vLLM server whose launch line is in the manifest's `notes`.

## What it builds on

Nothing in the method, the data or the eval. The general-ability check reads three public question sets, MMLU, GSM8K and BFCL v3, at the commits `builds_on` names.

## Limits

The model knows five parameters with fixed value lists, and every score replays runs of one Spark version on one machine size. It scores below the base model on the range join scenario. On the job template it never saw, a hand-written runbook (0.691808) and a rule fitted on the training items (0.753532) score higher than the model. On the templates it trained on, the runbook (0.785517) is above the model on draw 0 and below it on the two other draws. Every prompt of the main split shares its job description, configuration and budget with training prompts. A lookup of the training targets scores 0.765632 on draw 0, and higher than the model on the items that can be repaired. The math score of the general-ability check is lower than the base model's. The manifest's `limitations` has the rest.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @huixu11, 2026-12-03

**A contributor who is not a participant.** @xiaoxuansu (git author `xiaoxuansu11041104`) is not an accepted participant of the competition. She wrote two commits on this branch, 40df2dcd and cb05fc5f: the first version of the prompt-overlap check and of its test. Her line in this section, which 40df2dcd added, has been removed. The manifest's `notes` has the rest.
