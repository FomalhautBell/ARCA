#!/usr/bin/env bash
set -euo pipefail

root=/data/tangchuqi/261015ORFRoPE
stage1="$root/datasets/stage1_5000/train_manifest.tsv"
python=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python
while [[ ! -s "$stage1" ]]; do sleep 30; done
"$python" - "$root/datasets/stage1_5000/manifest.json" <<'PY'
import json,sys
meta=json.load(open(sys.argv[1]))
if meta['errors'] or meta['done_genomes'] != meta['selected_genomes']:
    raise SystemExit('Stage 1 preparation failed; full preparation not launched')
PY
nohup "$python" "$root/code/bulk_prepare_examples.py" \
  --ani "$root/ani/ani_clusters.tsv" --bank "$root/bank" \
  --singletons "$root/singletons" --out "$root/datasets/full" \
  --workers 8 --log-every 1000 > "$root/logs/prepare_full.log" 2>&1 &
child=$!
echo "$child" > "$root/datasets/full_preparation.pid"
echo "Launched full preparation PID=$child"
