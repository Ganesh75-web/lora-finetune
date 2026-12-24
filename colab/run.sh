#!/usr/bin/env bash
# Train on a Colab GPU and bring the results back. Run inside WSL/Linux:
#   bash colab/run.sh OUT_DIR [GPU] [MAX_MINUTES]
# Needs the google-colab-cli, already signed in. Set SESSION=name to reuse a running session and
# MODES=full to skip the smoke run.
#
# Jobs run detached on the VM and are polled with short calls, so a dropped or hung connection
# cannot lose a run. The session is always stopped on exit, and a detached watchdog stops it
# after MAX_MINUTES even if this script is killed.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: colab/run.sh OUT_DIR [GPU] [MAX_MINUTES]}
GPU=${2:-L4}
MAX_MINUTES=${3:-120}
COLAB=${COLAB:-$HOME/.local/bin/colab}
S=${SESSION:-lora-$(date +%H%M%S)}
JOB=/content/job
PIP="bitsandbytes peft"
UPLOADS=(data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl colab/train_qlora.py)
ENTRY="python -u train_qlora.py --data ."
export COLUMNS=160 NO_COLOR=1 TERM=dumb
mkdir -p "$OUT"

setsid nohup bash -c "sleep $((MAX_MINUTES * 60)); '$COLAB' stop -s $S" >/dev/null 2>&1 &
WATCHDOG=$!
cleanup() {
  if "$COLAB" stop -s "$S"; then kill -- "-$WATCHDOG" 2>/dev/null || true
  else echo "WARNING: could not stop $S; the watchdog will retry" >&2; fi
  "$COLAB" usage
}
trap cleanup EXIT

"$COLAB" usage
[ -n "${SESSION:-}" ] || "$COLAB" new -s "$S" --gpu "$GPU"
"$COLAB" usage

# Short remote Python call; killed and retried if the connection hangs.
remote() {
  local try
  for try in 1 2 3 4 5; do
    if printf '%s\n' "$1" | timeout "${2:-90}" "$COLAB" exec -s "$S" --timeout "${2:-90}"; then return 0; fi
    echo "remote call failed (try $try)" >&2; sleep 10
  done
  return 1
}

run_job() {  # name, command
  # Guarded by the .started file, so a retry can never launch the job twice.
  remote "
import os, subprocess
if not os.path.exists('$JOB/$1.started'):
    open('$JOB/$1.started', 'w').close()
    subprocess.Popen('($2) > $1.log 2>&1; echo \$? > $1.exit', shell=True, cwd='$JOB', start_new_session=True)
print('started $1')"
  local state=""
  while [[ "$state" != *EXIT=* ]]; do
    sleep 45
    state=$(remote "
import os, re
p = '$JOB/$1'
log = open(p + '.log', errors='replace').read() if os.path.exists(p + '.log') else ''
lines = [x.strip() for x in re.split(r'[\r\n]+', log) if x.strip()]
print('$1 |', lines[-1][:140] if lines else 'no output yet')
if os.path.exists(p + '.exit') and open(p + '.exit').read().strip():
    print('EXIT=' + open(p + '.exit').read().strip())")
    echo "$(date +%T) $state"
  done
  "$COLAB" download -s "$S" "$JOB/$1.log" "$OUT/$1.log"
  [[ "$state" == *EXIT=0* ]] || { echo "$1 failed:" >&2; tail -25 "$OUT/$1.log" >&2; exit 1; }
}

remote "import os; os.makedirs('$JOB', exist_ok=True)"
for f in "${UPLOADS[@]}"; do "$COLAB" upload -s "$S" "$f" "$JOB/$(basename "$f")"; done
run_job setup "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && pip install -q $PIP"
for mode in ${MODES:-smoke full}; do
  flag=""; if [ "$mode" = smoke ]; then flag="--smoke"; fi
  run_job "$mode" "$ENTRY --out $mode $flag"
done

run_job pack "rm -rf full/checkpoints && tar -czf full.tgz -C full . && sha256sum full.tgz"
"$COLAB" download -s "$S" "$JOB/full.tgz" "$OUT/full.tgz"
want=$(grep -oE '[0-9a-f]{64}' "$OUT/pack.log")
[ "$(sha256sum "$OUT/full.tgz" | cut -d' ' -f1)" = "$want" ] || { echo "download corrupted" >&2; exit 1; }
tar -xzf "$OUT/full.tgz" -C "$OUT"
echo "RESULTS IN $OUT"
