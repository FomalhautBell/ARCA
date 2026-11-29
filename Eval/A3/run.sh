#!/usr/bin/env bash
set -euo pipefail
root=/data/tangchuqi/261015ORFRoPE
py=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python
export PYTHONPATH="$root/code${PYTHONPATH:+:$PYTHONPATH}"
"$py" "$root/Eval/evaluate.py" --checkpoint "$root/training/main/latest.pt" \
  --bank "$root/bank" --dataset "$root/datasets/full/examples" \
  --out "$root/Eval/A3/main_200k" --scorer dependence --modes ordered --decoys 100
