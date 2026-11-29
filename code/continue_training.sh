#!/usr/bin/env bash
set -euo pipefail

root=/data/tangchuqi/261015ORFRoPE
first_pid=1956865
prepare_pid=1954920
manifest="$root/datasets/stage1_5000/train_manifest.tsv"
log="$root/logs/train_main.log"
out="$root/training/main"
python=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python

while kill -0 "$first_pid" 2>/dev/null; do sleep 30; done
if ! rg -q '"event": "complete", "step": 50' "$log"; then
  echo "Initial 50-step run did not complete; refusing continuation" >&2
  exit 1
fi
while [[ ! -s "$manifest" ]]; do
  if ! kill -0 "$prepare_pid" 2>/dev/null; then
    echo "Example preparation stopped before writing its manifest" >&2
    exit 1
  fi
  sleep 30
done
"$python" - "$root/datasets/stage1_5000/manifest.json" <<'PY'
import json,sys
meta=json.load(open(sys.argv[1]))
if meta['errors'] or meta['done_genomes'] != meta['selected_genomes']:
    raise SystemExit('Stage 1 examples are incomplete')
PY
if [[ ! -s "$out/latest.pt" ]]; then
  echo "No checkpoint at step 50" >&2
  exit 1
fi
nohup "$python" "$root/code/train_run.py" \
  --manifest "$manifest" --bank "$root/bank" --out "$out" \
  --upgrade-manifest "$root/datasets/full/train_manifest.tsv" \
  --width 768 --heads 12 --layers 12 --length 1024 \
  --microbatch 4 --accum 8 --steps 200000 --warmup 2000 \
  --lr 0.0003 --val-every 200 --val-batches 8 \
  --save-every 200 --log-every 10 >> "$log" 2>&1 &
child=$!
echo "$child" > "$out/continuation.pid"
echo "Launched 200000-step continuation PID=$child"
