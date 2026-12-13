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

SparkPilot teaches Nemotron 3.5 Lightning Base to repair failed Spark jobs through tools that read the job, change its config or code, rerun it or escalate, within an executor-memory budget. The environment also holds slow starts, which the SFT rows do not cover. The new built-in environment `sparkpilot` (`halo/environments/tasks/sparkpilot.py`) answers those tools from real Spark runs recorded on Modal (`sparkpilot_service/`), so training needs no Spark and every rerun is reproducible. Halo refuses online RL on Nemotron-H, so `sparkpilot_service/offline.py` turns served episodes into offline GRPO rows, one decision point each, rewarded by the episode it leads to. The Base never trained its chat and tool-call tokens, so `scripts/before_training/copy_token_rows.py` copies those rows from the instruct release before SFT on the instruct release's graded episodes and on demonstrations of the repair rules. Offline GRPO on that model's own sampled turns did not beat it (see Limits), so the submitted model is the SFT one.

## Result

Mean objective on the frozen broadcast_join eval (324 held-out episodes that start from a failed config, score from 0 to 1): **0.015724** for the Base release, **0.696749** for the submitted model. Each is the mean of eval seeds 0, 1 and 2 at commit 1233923b: replay backend, Halo's vLLM image on one H100, thinking off, temperature 0.7, top-p 0.95. Training seed 42, one training run on 8 H200.

- eval seed 0: 0.015277 to 0.703857
- eval seed 1: 0.016385 to 0.701061
- eval seed 2: 0.015509 to 0.685330
- the published files served from the Hub, 3 seeds: 0.015724 to 0.699098
- the Base and the published files through Brev on one H100 PCIe, 3 seeds: 0.014879 to 0.708786
- commit 87ecb99e, before the `set_config` fix, 3 seeds: 0.011983 to 0.594774
- `finetune.eval_command` as written, published files, eval seed 0, one run: 0.015277 to 0.714409

A hand-written rule policy scores 0.723431 on the same rows and the instruct release 0.715835, each above the model on every seed.

## How to reproduce

```bash
bash -c 'set -e; export PYTHONPATH=$PWD; R=${HALO_DATA_ROOT:-/tmp}/sparkpilot-sft; mkdir -p $R; hf download huixuhsu/SparkPilot-Nemotron-Training-Data sft/train.jsonl --repo-type dataset --revision 2528756545a92753e061612614c8d8b50d1f66d5 --local-dir $R/data; python scripts/before_training/copy_token_rows.py --model_id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 --donor_id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --tokens "<|im_end|>" "<tool_call>" "</tool_call>" --output_dir $R/model; sed "s#^- path/to/sparkpilot_sft.jsonl#- $R/data/sft/train.jsonl#" examples/sft/nemotron_h/nemotron-3.5-lightning-base-sparkpilot-ep8-full.yaml > $R/recipe.yaml; torchrun --nproc_per_node=8 scripts/training/sft.py $R/recipe.yaml --output_dir=$R/output --report_to=none --model_name_or_path=$R/model --num_train_epochs=2'
```

8 GPUs on one node, measured on H200. The training command, the last of the four steps, took 20 minutes 36 seconds from its first log line to its last. The command ran as written through its first three steps, and the training step has not run from it, so the manifest's `run.minutes` is empty. `finetune.eval_command` scores a served model, and the manifest's `notes` describes the server.

## What it builds on

- [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), the instruct release of the same model: `scripts/before_training/copy_token_rows.py` copies its rows of three chat tokens into a copy of the Base before SFT, most of the SFT rows are turns of its graded SparkPilot episodes, and `jinja-templates/nemotron/nemotron-3.5-lightning.jinja` is a copy of its chat template. The manifest's `builds_on` has the counts.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

The model scores below a hand-written rule policy and the instruct release on the same rows (Result). The eval is one held-out job's starts from a failed config, and the checkpoint was chosen among five SFT runs with their scores on it known. It is a single training run. Offline GRPO from the model did not beat it: 0.000 on every seed with the shipped recipe, and 0.489840, 0.511138 and 0.525300 with kl_beta 0.05. The manifest's `limitations` has the conditions, the other runs' scores and the slow-start scores, and its `notes` the address of the public kl_beta 0.05 model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @huixu11, 2026-12-03
- Rules read and accepted by: @XinyiXiang, 2026-12-05
- Rules read and accepted by: @KiraZhang-Keqi, 2026-12-07
- Rules read and accepted by: @etherimirr, 2026-12-12

**A contributor who is not a participant.** @xiaoxuansu (git author `xiaoxuansu11041104`) is not an accepted participant of the competition. She wrote three commits on this branch, 3012ac70, b67b8f6d and ffafc993: the rule demonstrations, the scripts that build held-out splits and measure eval overlap, and the launcher's `--dataset` option. The team later changed the first two only in part. Part of the SFT data comes from the first, the frozen eval is drawn from a split the second builds, and every scored run the launcher started used the third. The manifest's `notes` has the rest.
