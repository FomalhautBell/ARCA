#!/usr/bin/env bash
set -euo pipefail
root=/data/tangchuqi/261015ORFRoPE
py=/data/tangchuqi/miniconda3/envs/ESMENV/bin/python
export PYTHONPATH="$root/code${PYTHONPATH:+:$PYTHONPATH}"
out="$root/Eval/A1/ordered0_training"
mkdir -p "$out"
common=(--bank "$root/bank" --out "$out" --width 768 --heads 12 --layers 12
        --length 1024 --microbatch 4 --accum 8 --warmup 2000 --lr 0.0003
        --ordered-dropout 0 --mask-policy mixed)
"$py" "$root/Eval/ablation_train.py" --manifest "$root/datasets/stage0_snapshot.tsv" \
  --steps 50 --val-every 25 --save-every 25 --log-every 5 "${common[@]}"
"$py" "$root/Eval/ablation_train.py" --manifest "$root/datasets/stage1_5000/train_manifest.tsv" \
  --upgrade-manifest "$root/datasets/full/train_manifest.tsv" --steps 200000 \
  --val-every 200 --save-every 200 --log-every 10 "${common[@]}"
