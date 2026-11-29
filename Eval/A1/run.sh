#!/usr/bin/env bash
set -euo pipefail
root=/data/tangchuqi/261015ORFRoPE
py=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python
export PYTHONPATH="$root/code${PYTHONPATH:+:$PYTHONPATH}"
for label in main_30pct ordered0; do
  if [[ $label == main_30pct ]]; then
    checkpoint="$root/training/main/latest.pt"
  else
    checkpoint="$root/Eval/A1/ordered0_training/latest.pt"
  fi
  "$py" "$root/Eval/evaluate.py" --checkpoint "$checkpoint" \
    --bank "$root/bank" --dataset "$root/datasets/full/examples" \
    --out "$root/Eval/A1/$label" --scorer retrieval \
    --modes ordered unordered --decoys 100
done
