#!/usr/bin/env bash
set -euo pipefail
root=/data/tangchuqi/261015ORFRoPE
py=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python
export PYTHONPATH="$root/code${PYTHONPATH:+:$PYTHONPATH}"
for label in main_mixed k12; do
  if [[ $label == main_mixed ]]; then
    checkpoint="$root/training/main/latest.pt"
  else
    checkpoint="$root/Eval/A2/k12_training/latest.pt"
  fi
  "$py" "$root/Eval/evaluate.py" --checkpoint "$checkpoint" \
    --bank "$root/bank" --dataset "$root/datasets/full/examples" \
    --out "$root/Eval/A2/$label" --scorer retrieval --modes ordered --decoys 100
done
