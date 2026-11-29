"""Export checkpoint-level ORF context losses as a vector PDF."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def json_lines(path: Path):
    with path.open() as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # The trainer may be appending the last line during a snapshot.
                continue


def read_points(root: Path):
    checkpoint_steps = {int(item['step']) for item in json_lines(root / 'logs/train_main.log')
                        if item.get('event') == 'checkpoint'}
    archive_steps = {int(item['step']) for item in json_lines(
        root / 'training/main/archives/archive_events.jsonl')
        if item.get('event') == 'archived'}
    trailing = deque(maxlen=200)
    points = {}
    for item in json_lines(root / 'training/main/loss.jsonl'):
        step = int(item['step'])
        trailing.append(float(item['train_loss']))
        if step in checkpoint_steps:
            points[step] = {
                'step': step,
                'train': float(item['train_loss']),
                'train_200': sum(trailing) / len(trailing),
                'val': float(item['val_loss']) if 'val_loss' in item else None,
                'data': 'full' if '/full/' in item.get('manifest', '') else 'stage1',
            }
    return [points[step] for step in sorted(points)], archive_steps


def panel(ax, points, archives, start, end, title):
    group = [p for p in points if start <= p['step'] <= end]
    if not group:
        return
    xx = [p['step'] for p in group]
    ax.plot(xx, [p['train'] for p in group], color='#9aa9bd', lw=0.9,
            alpha=0.65, label='Train loss at checkpoint')
    ax.plot(xx, [p['train_200'] for p in group], color='#2563eb', lw=1.8,
            label='Train loss, previous 200 steps')
    vv = [p for p in group if p['val'] is not None]
    ax.plot([p['step'] for p in vv], [p['val'] for p in vv], color='#d97706',
            lw=1.8, marker='o', markersize=2.2, label='Validation loss')
    saved = [p for p in group if p['step'] in archives and p['val'] is not None]
    if saved:
        ax.scatter([p['step'] for p in saved], [p['val'] for p in saved],
                   s=46, marker='D', color='#059669', edgecolor='white',
                   linewidth=0.6, zorder=5, label='Archived checkpoint')
    for step, color, text in [(2000, '#94a3b8', 'Warmup end'),
                              (5600, '#dc2626', 'Full dataset')]:
        if start <= step <= end:
            ax.axvline(step, color=color, ls='--', lw=0.9, alpha=0.8)
            ax.annotate(text, (step, 0.98), xycoords=('data', 'axes fraction'),
                        rotation=90, va='top', ha='right', fontsize=7, color=color)
    ax.set_xlim(start, end)
    ax.set_ylabel('Loss')
    ax.set_title(title, loc='left', fontsize=10, weight='bold')
    ax.grid(True, color='#e5eaf0', lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    points, archives = read_points(args.root)
    if not points:
        raise SystemExit('No completed checkpoint with recorded loss')
    end = points[-1]['step']
    fig, axs = plt.subplots(2, 1, figsize=(11.7, 8.3))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.82, hspace=0.25)
    panel(axs[0], points, archives, 0, end, 'All completed checkpoints')
    panel(axs[1], points, archives, max(0, end - 15000), end,
          'Recent 15,000 steps')
    axs[1].set_xlabel('Optimizer step')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.91),
               ncol=4, frameon=False, fontsize=8)
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    last_val = next((p for p in reversed(points) if p['val'] is not None), None)
    fig.suptitle('ORF context model: loss at each saved checkpoint',
                 x=0.08, y=0.98, ha='left', fontsize=15, weight='bold')
    fig.text(0.08, 0.94,
             f'Snapshot {now}  |  {len(points)} checkpoints through step {end:,}'
             + (f'  |  latest validation {last_val["val"]:.3f} at step {last_val["step"]:,}'
                if last_val else ''), fontsize=8, color='#475569')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format='pdf', dpi=180,
                metadata={'Title': 'ORF context model checkpoint loss',
                          'Subject': 'Training and validation loss at completed checkpoints'})
    print(json.dumps({'pdf': str(args.out), 'checkpoints': len(points),
                      'through_step': end, 'latest_val': last_val,
                      'archived_steps': sorted(archives)}))


if __name__ == '__main__':
    main()
