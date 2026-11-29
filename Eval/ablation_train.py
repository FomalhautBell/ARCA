"""Resumable ORF context training with step loss, validation, and process records."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fit import sample_batch
from model import ModelConfig, ORFContextModel
from training import retrieval_loss, reverse_batch, sample_mask


def ablation_mask(family, valid, rng, policy):
    if policy == 'mixed':
        return sample_mask(family, valid, rng)
    result = torch.zeros_like(valid)
    for b in range(valid.shape[0]):
        positions = valid[b].nonzero(as_tuple=True)[0].tolist()
        if positions:
            chosen = rng.sample(positions, min(len(positions), rng.choice((1, 2))))
            result[b, chosen] = True
    return result


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def groups_from_manifest(path: Path):
    groups = {'train': defaultdict(list), 'val': defaultdict(list)}
    seen = {}
    count = 0
    with path.open(newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            split, cluster, item = row['split'], row['ani_cluster'], Path(row['path'])
            if split not in groups:
                raise ValueError(f'unknown split {split}')
            if cluster in seen and seen[cluster] != split:
                raise ValueError(f'ANI cluster leaks across splits: {cluster}')
            seen[cluster] = split
            if not item.is_file():
                raise FileNotFoundError(item)
            groups[split][cluster].append(item)
            count += 1
    if not groups['train'] or not groups['val']:
        raise ValueError('need nonempty train and validation ANI clusters')
    return groups, count


def completed_manifest(path: Path) -> bool:
    if not path.is_file():
        return False
    meta_path = path.with_name('manifest.json')
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text())
    return (meta.get('errors') == 0 and
            meta.get('done_genomes') == meta.get('selected_genomes'))


def learning_rate(step: int, total: int, peak: float, warmup: int, floor: float) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    fraction = min(1.0, (step-warmup) / max(1, total-warmup))
    return floor + (peak-floor) * (1+math.cos(math.pi*fraction))/2


def save_checkpoint(path: Path, state: dict):
    tmp = path.with_suffix(path.suffix + '.tmp')
    local = None
    try:
        with tempfile.NamedTemporaryFile(prefix='orfrope_ckpt_', suffix='.pt',
                                         dir='/tmp', delete=False) as fh:
            local = Path(fh.name)
        torch.save(state, local)
        shutil.copyfile(local, tmp)
        os.replace(tmp, path)
    finally:
        if local is not None:
            local.unlink(missing_ok=True)


def batch_loss(model, groups, keys, count, length, rng, device, bank, log_q,
               hard_neighbors=None, ordered_dropout=0.3, mask_policy='mixed'):
    batch = sample_batch(groups, count, length, rng, device, keys=keys)
    if rng.random() < 0.5:
        batch = reverse_batch(batch)
    mask = ablation_mask(batch['family'], batch['valid'], rng, mask_policy)
    ordered = rng.random() >= ordered_dropout
    with torch.autocast(device_type=device, dtype=torch.bfloat16,
                        enabled=device == 'cuda'):
        loss, info = retrieval_loss(model, batch, bank, log_q, mask, rng,
                                    hard_neighbors=hard_neighbors, ordered=ordered)
    return loss, info, ordered


@torch.no_grad()
def validate(model, groups, keys, args, bank, log_q, hard_neighbors):
    model.eval()
    rng = random.Random(args.seed + 912833)
    losses = []
    targets = 0
    for _ in range(args.val_batches):
        loss, info, _ = batch_loss(model, groups, keys, args.microbatch,
                                   args.length, rng, args.device, bank, log_q,
                                   hard_neighbors, args.ordered_dropout, args.mask_policy)
        losses.append(float(loss))
        targets += info['family_targets']
    model.train()
    return {'val_loss': float(np.mean(losses)), 'val_family_targets': targets}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    groups, examples = groups_from_manifest(args.manifest)
    active_manifest = args.manifest
    keys = {split: tuple(mapping) for split, mapping in groups.items()}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    family_vectors = np.load(args.bank / 'vectors.npy', mmap_mode='r')
    bank = torch.from_numpy(np.asarray(family_vectors).copy()).to(args.device)
    sizes = torch.from_numpy(np.asarray(np.load(args.bank / 'sizes.npy'), dtype=np.float32).copy()).to(args.device)
    log_q = (sizes / sizes.sum()).clamp_min(1e-12).log()
    hard_neighbors = None
    if args.hard_neighbors:
        hard_neighbors = torch.from_numpy(np.load(args.hard_neighbors).astype(np.int64)).to(args.device)
        if hard_neighbors.shape[0] != bank.shape[0] or hard_neighbors.shape[1] < 256:
            raise ValueError('hard neighbor table needs 256 rows per family')
    cfg = ModelConfig(width=args.width, heads=args.heads, layers=args.layers,
                      ff_width=args.width*4, max_tokens=args.length)
    model = ORFContextModel(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.98), weight_decay=0.05)
    checkpoint = args.out / 'latest.pt'
    start = 0
    best_val = float('inf')
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['config'] != vars(cfg):
            raise ValueError('checkpoint model config differs')
        if saved.get('ablation') != {'ordered_dropout': args.ordered_dropout,
                                     'mask_policy': args.mask_policy}:
            raise ValueError('checkpoint ablation settings differ')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = int(saved['step'])
        best_val = float(saved.get('best_val', float('inf')))
        rng.setstate(saved['python_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if args.device == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    event = {'event': 'run_start', 'pid': os.getpid(), 'host': socket.gethostname(),
             'argv': sys.argv, 'start_step': start, 'steps': args.steps,
             'examples': examples, 'train_clusters': len(keys['train']),
             'val_clusters': len(keys['val']), 'hard_neighbors': bool(hard_neighbors is not None),
             'ordered_dropout': args.ordered_dropout, 'mask_policy': args.mask_policy,
             'started_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    with (args.out / 'runs.jsonl').open('a') as f:
        f.write(json.dumps(event)+'\n')
    atomic_json(args.out / 'process.json', event)
    print(json.dumps(event), flush=True)
    model.train()
    started = time.monotonic()
    with (args.out / 'loss.jsonl').open('a', buffering=1) as loss_file:
        for step in range(start+1, args.steps+1):
            lr = learning_rate(step, args.steps, args.lr, args.warmup, args.min_lr)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            summed = 0.0
            masked = targets = 0
            for _ in range(args.accum):
                loss, info, _ = batch_loss(model, groups['train'], keys['train'],
                                            args.microbatch, args.length, rng,
                                            args.device, bank, log_q, hard_neighbors,
                                            args.ordered_dropout, args.mask_policy)
                (loss / args.accum).backward()
                summed += float(loss.detach())
                masked += info['masked']
                targets += info['family_targets']
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if not math.isfinite(summed) or not math.isfinite(grad_norm):
                raise FloatingPointError(f'nonfinite loss or gradient at step {step}')
            optimizer.step()
            item = {'step': step, 'train_loss': summed/args.accum, 'lr': lr,
                    'masked': masked, 'family_targets': targets,
                    'grad_norm': grad_norm,
                    'manifest': str(active_manifest),
                    'elapsed_seconds': round(time.monotonic()-started, 1),
                    'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            if step % args.val_every == 0 or step == args.steps:
                item.update(validate(model, groups['val'], keys['val'], args,
                                     bank, log_q, hard_neighbors))
                best_val = min(best_val, item['val_loss'])
            loss_file.write(json.dumps(item)+'\n')
            if step % args.log_every == 0 or 'val_loss' in item or step == start+1:
                print(json.dumps({'event': 'step', **item}), flush=True)
                atomic_json(args.out / 'progress.json', {
                    'completed_steps': step, 'total_steps': args.steps,
                    'fraction': step/args.steps, 'latest': item,
                    'best_val_loss': best_val})
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(checkpoint, {'step': step, 'model': model.state_dict(),
                                            'optimizer': optimizer.state_dict(),
                                            'config': vars(cfg), 'best_val': best_val,
                                            'ablation': {'ordered_dropout': args.ordered_dropout,
                                                         'mask_policy': args.mask_policy},
                                            'python_rng': rng.getstate(),
                                            'torch_rng': torch.get_rng_state(),
                                            'cuda_rng': torch.cuda.get_rng_state() if args.device == 'cuda' else None})
                if step >= 50000 and (step - 50000) % 20000 == 0:
                    archive_dir = args.out / 'archives'
                    archive_dir.mkdir(exist_ok=True)
                    archive = archive_dir / f'step_{step}.pt'
                    if not archive.exists():
                        tmp_archive = archive.with_suffix('.pt.tmp')
                        shutil.copyfile(checkpoint, tmp_archive)
                        os.replace(tmp_archive, archive)
                print(json.dumps({'event': 'checkpoint', 'step': step,
                                  'path': str(checkpoint)}), flush=True)
                if (args.upgrade_manifest and active_manifest != args.upgrade_manifest
                        and completed_manifest(args.upgrade_manifest)):
                    upgraded_groups, upgraded_examples = groups_from_manifest(args.upgrade_manifest)
                    groups = upgraded_groups
                    keys = {split: tuple(mapping) for split, mapping in groups.items()}
                    examples = upgraded_examples
                    active_manifest = args.upgrade_manifest
                    switched = {'event': 'dataset_switch', 'step': step,
                                'manifest': str(active_manifest), 'examples': examples,
                                'train_clusters': len(keys['train']),
                                'val_clusters': len(keys['val']),
                                'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                    with (args.out / 'runs.jsonl').open('a') as f:
                        f.write(json.dumps(switched)+'\n')
                    print(json.dumps(switched), flush=True)
    complete = {'event': 'complete', 'step': args.steps,
                'pid': os.getpid(),
                'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    with (args.out / 'runs.jsonl').open('a') as f:
        f.write(json.dumps(complete)+'\n')
    atomic_json(args.out / 'process.json', {**event, 'status': 'complete',
                                          'finished_at_utc': complete['finished_at_utc']})
    print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--upgrade-manifest', type=Path,
                   help='switch to this completed manifest after a checkpoint')
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--hard-neighbors', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--layers', type=int, default=12)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--microbatch', type=int, default=4)
    p.add_argument('--accum', type=int, default=8)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--seed', type=int, default=261015)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--val-every', type=int, default=100)
    p.add_argument('--val-batches', type=int, default=8)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--ordered-dropout', type=float, default=0.3)
    p.add_argument('--mask-policy', choices=['mixed', 'k12'], default='mixed')
    run(p.parse_args())
