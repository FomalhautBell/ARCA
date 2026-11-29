"""ANI-balanced family retrieval pretraining. Never invoked by smoke.py."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, ORFContextModel
from training import retrieval_loss, reverse_batch, sample_mask


def read_manifest(path: Path):
    groups = defaultdict(list)
    split_by_group = {}
    with path.open() as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            for key in ('path', 'ani_cluster', 'split'):
                if not row.get(key):
                    raise ValueError(f'manifest needs {key}')
            group, split = row['ani_cluster'], row['split']
            if group in split_by_group and split_by_group[group] != split:
                raise ValueError(f'ANI cluster leaks across splits: {group}')
            split_by_group[group] = split
            if split == 'train':
                groups[group].append(Path(row['path']))
    if not groups:
        raise ValueError('no training ANI clusters')
    return groups


def one_window(path: Path, length: int, rng: random.Random) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    n = len(z['family'])
    if n == 0:
        raise ValueError(f'empty contig {path}')
    start = rng.randrange(max(1, n - length + 1)) if n > length else 0
    end = min(n, start + length)
    return {key: np.asarray(z[key][start:end]) for key in
            ('vectors', 'kinds', 'strand', 'numeric', 'gaps', 'family')}


def sample_batch(groups, count: int, length: int, rng: random.Random, device: str,
                 keys=None):
    keys = keys if keys is not None else tuple(groups)
    windows = [one_window(rng.choice(groups[rng.choice(keys)]), length, rng)
               for _ in range(count)]
    max_len = max(len(w['family']) for w in windows)
    shapes = {'vectors': (count, max_len, 128), 'kinds': (count, max_len),
              'strand': (count, max_len), 'numeric': (count, max_len, 4),
              'gaps': (count, max_len), 'family': (count, max_len)}
    output = {}
    for key, shape in shapes.items():
        dtype = np.float32 if key in ('vectors', 'numeric', 'gaps') else np.int64
        array = np.zeros(shape, dtype=dtype)
        if key == 'family':
            array.fill(-1)
        for i, w in enumerate(windows):
            array[i, :len(w['family'])] = w[key]
        output[key] = torch.from_numpy(array).to(device)
    output['valid'] = torch.zeros((count, max_len), dtype=torch.bool, device=device)
    for i, w in enumerate(windows):
        output['valid'][i, :len(w['family'])] = True
    return output


def run(args):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    groups = read_manifest(args.manifest)
    bank_np = np.load(args.bank / 'vectors.npy', mmap_mode='r')
    sizes_np = np.load(args.bank / 'sizes.npy', mmap_mode='r')
    bank = torch.from_numpy(np.asarray(bank_np).copy()).to(args.device)
    size = torch.from_numpy(np.asarray(sizes_np, dtype=np.float32).copy()).to(args.device)
    log_q = (size / size.sum()).clamp_min(1e-12).log()
    hard = torch.from_numpy(np.load(args.hard_neighbors).astype(np.int64)).to(args.device)
    if hard.shape[0] != bank.shape[0] or hard.shape[1] < 256:
        raise ValueError('hard neighbor table needs >=256 candidates per family')
    cfg = ModelConfig(width=args.width, heads=args.heads, layers=args.layers,
                      ff_width=args.width * 4, max_tokens=args.length)
    model = ORFContextModel(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.98), weight_decay=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    start = 0
    ckpt = args.out / 'latest.pt'
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=args.device, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = int(saved['step'])
    scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
    for step in range(start + 1, args.steps + 1):
        batch = sample_batch(groups, args.microbatch, args.length, rng, args.device)
        if rng.random() < 0.5:
            batch = reverse_batch(batch)
        mask = sample_mask(batch['family'], batch['valid'], rng)
        ordered = rng.random() >= 0.3
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                            enabled=args.device == 'cuda'):
            loss, info = retrieval_loss(model, batch, bank, log_q, mask, rng,
                                        hard_neighbors=hard, ordered=ordered)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % args.log_every == 0:
            print(json.dumps({'step': step, 'loss': float(loss.detach()),
                              'ordered': ordered, **info}), flush=True)
            torch.save({'step': step, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(), 'config': vars(cfg)}, ckpt)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--hard-neighbors', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--layers', type=int, default=12)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--microbatch', type=int, default=4)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=261015)
    p.add_argument('--log-every', type=int, default=100)
    run(p.parse_args())
