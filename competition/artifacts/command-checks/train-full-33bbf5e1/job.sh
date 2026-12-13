#!/usr/bin/env bash
# Clean checkout of the public fork's submission branch, then (mode full) the manifest's
# run.command exactly as written, timed. Mode probe stops after the checkout.
set -euo pipefail
MODE=${1:-full}
COMMIT=33bbf5e1220ff7a9e475751f1b7e90ff64a438c5
BRANCH=ft-nemotron-sparkpilot
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }

say "mode $MODE | user $(whoami) | home $HOME | $(. /etc/os-release; echo "$PRETTY_NAME") | cpus $(nproc)"
free -g | sed -n '1,2p'
echo "--- disks"; df -h / /tmp /dev/shm 2>&1 | cat
echo "--- limits: memlock $(ulimit -l) | stack $(ulimit -s) | open files $(ulimit -n)"
ulimit -s 65536 2>/dev/null || true
echo "--- stack after raising it as the standard launch does: $(ulimit -s)"
echo "--- tools: $(git --version 2>&1) | $(python --version 2>&1) | torchrun: $(command -v torchrun || echo MISSING) | hf: $(command -v hf || echo MISSING)"
if [ "$MODE" = full ]; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
  N=$(nvidia-smi -L | grep -c '^GPU ' || true)
  L=$(nvidia-smi nvlink --status 2>/dev/null | grep -c 'GB/s' || true)
  say "GPUs $N | NVLink links reported up $L"
  [ "$N" = 8 ] || { say "FAIL: the container does not see 8 GPUs"; exit 3; }
  [ "$L" -gt 0 ] || say "WARNING: nvidia-smi reports no NVLink link"
fi

D=$(for d in /tmp /data /mnt /scratch /workspace "$HOME" /var/tmp; do
      [ -d "$d" ] && [ -w "$d" ] && echo "$(df --output=avail -B1 "$d" | tail -1) $d"
    done | sort -rn | head -1 | cut -d' ' -f2)
W=$D/sparkpilot
FREE=$(df --output=avail -B1 "$D" | tail -1)
say "scratch $W, $((FREE / 1000000000)) GB free"
if [ "$MODE" = full ] && [ "$FREE" -lt 400000000000 ]; then say "FAIL: under 400 GB free"; exit 5; fi
mkdir -p "$W/hf" "$W/tmp"
export HALO_DATA_ROOT=$W HF_HOME=$W/hf HF_DATASETS_CACHE=$W/hf/datasets TMPDIR=$W/tmp

say "clone start"
git clone --quiet --depth 1 --branch "$BRANCH" https://github.com/huixu11/halo.git "$W/halo"
cd "$W/halo"
HEAD=$(git rev-parse HEAD)
[ "$HEAD" = "$COMMIT" ] || { say "FAIL: checkout is $HEAD, expected $COMMIT"; exit 6; }
[ -z "$(git status --porcelain)" ] || { say "FAIL: checkout is not clean"; exit 7; }
say "clean checkout at $HEAD"
python -c "import torch, yaml; print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| gpus visible', torch.cuda.device_count())"

if [ "$MODE" = probe ]; then
  python -c "import yaml; print('run.command starts:', yaml.safe_load(open('competition/submission.yaml', encoding='utf-8'))['run']['command'][:90])"
  python -c "import deep_ep; print('deep_ep imports')" 2>&1 | tail -1
  say "probe done"
  exit 0
fi

python scripts/profiling/nvlink_health.py 2>&1 | tail -n 15 || say "nvlink_health exited $?"

( while true; do
    sleep 60
    echo "[tick $(date -u +%H:%M:%S)] gpu util%, MiB: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';') | scratch $(du -sh "$W" 2>/dev/null | cut -f1)"
  done ) &
TICK=$!

set +e
python - <<'PY'
import datetime
import json
import subprocess
import sys
import time

import yaml

with open("competition/submission.yaml", encoding="utf-8") as f:
    command = yaml.safe_load(f)["run"]["command"]
print("COMMAND: " + command, flush=True)
started = datetime.datetime.now(datetime.timezone.utc)
t0 = time.time()
done = subprocess.run(command, shell=True)
seconds = time.time() - t0
print(
    "RESULT_JSON "
    + json.dumps(
        {
            "returncode": done.returncode,
            "seconds": round(seconds, 1),
            "minutes": round(seconds / 60, 2),
            "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    ),
    flush=True,
)
sys.exit(done.returncode)
PY
CODE=$?
set -e
kill "$TICK" 2>/dev/null || true
say "command exit code $CODE"
R=$W/sparkpilot-sft
echo "--- sizes"; du -sh "$R/data" "$R/model" "$R/output" 2>&1 | cat
echo "--- output dir"; ls -la "$R/output" 2>&1 | head -30
for f in "$R/output/train_results.json" "$R/output/all_results.json"; do [ -f "$f" ] && { echo "--- $f"; cat "$f"; echo; }; done
echo "--- weight files in output: $(ls "$R/output" 2>/dev/null | grep -c -E 'safetensors$' || true)"
say "job end"
exit "$CODE"
