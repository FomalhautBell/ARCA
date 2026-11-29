"""Regenerate figures/loss_curve.png from training/main/loss.jsonl.gz.

Usage:  python figures/plot_loss_curve.py      (run from the repository root)
"""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOSS = ROOT / "training" / "main" / "loss.jsonl.gz"
OUT = ROOT / "figures" / "loss_curve.png"
SWITCH = 5600
BIN = 200

rows = [json.loads(line) for line in gzip.open(LOSS, "rt")]
step = np.array([r["step"] for r in rows])
train = np.array([r["train_loss"] for r in rows])
val = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
vs = np.array([s for s, _ in val])
vv = np.array([v for _, v in val])

# Median over BIN-step bins: the per-step values are single-batch estimates, too noisy to read.
idx = (step - 1) // BIN
med = np.array([np.median(train[idx == k]) for k in range(idx.max() + 1)])
bstep = np.arange(len(med)) * BIN + BIN / 2

fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), dpi=170)

ax = axes[0]
ax.axvspan(0, SWITCH, color="#f6c667", alpha=0.45, zorder=0, label="stage-1 data (5,000 genomes)")
ax.plot(step, train, lw=0.22, color="#8fb8dc", alpha=0.38, zorder=1)
ax.plot(bstep, med, lw=1.9, color="#1f4e79", zorder=3, label="train loss (200-step median)")
ax.plot(vs, vv, "-", lw=0.9, color="#c0392b", alpha=0.85, zorder=4, label="validation loss (8 batches)")
ax.axvline(SWITCH, ls="--", lw=1.1, color="#444444", zorder=2)
ax.annotate("switch to full data at step 5,600\n248,466 examples / 2,131 val clusters",
            xy=(SWITCH, 9.15), xytext=(21000, 10.6), fontsize=8.2, color="#333333",
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#666666"))
ax.annotate("val 6.225", xy=(199800, 6.225), xytext=(166000, 7.35), fontsize=8.4, color="#c0392b",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#c0392b"))
ax.annotate("train 2.739", xy=(199800, 2.80), xytext=(164000, 4.35), fontsize=8.4, color="#1f4e79",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#1f4e79"))
ax.set(xlabel="step", ylabel="cross-entropy loss", xlim=(0, 205000), ylim=(2, 12))
ax.set_title("200,000-step run: train vs validation", fontsize=10)
ax.grid(alpha=0.22, lw=0.5)
ax.legend(fontsize=8, loc="upper right", frameon=False)

ax = axes[1]
m = vs >= SWITCH
ax.plot(vs[m], vv[m], "o", ms=1.9, color="#c0392b", alpha=0.42, label="validation")
k = 25
roll = np.convolve(vv[m], np.ones(k) / k, mode="valid")
ax.plot(vs[m][k // 2:len(roll) + k // 2], roll, lw=2.1, color="#7b241c", label="rolling mean (5k steps)")
ax.set(xlim=(SWITCH, 205000), ylim=(5.95, 7.6), xlabel="step", ylabel="validation loss")
ax.set_title("full validation set only (2,131 ANI clusters), 7.37 -> 6.23", fontsize=9.8)
ax.grid(alpha=0.22, lw=0.5)
ax.legend(fontsize=8, frameon=False)

fig.tight_layout(pad=1.4)
fig.savefig(OUT, bbox_inches="tight")
print(f"wrote {OUT}")
