"""Resumable ESM-C -> frozen PCA-128 inference for a scanned singleton manifest."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

ROOT = Path('/data/tangchuqi/2604MICRO')
os.environ.setdefault('HF_HOME', str(ROOT / 'ESM-C' / '.hf_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
import zarr
from numcodecs import Blosc
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def iterator(path: Path, first: int):
    with path.open(newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            i = int(row['index'])
            if i >= first:
                yield i, row['sequence']


def batch_iterator(model, rows, max_tokens: int):
    batch = []
    max_len = 0
    for i, sequence in rows:
        token = model.encode(ESMProtein(sequence=sequence)).sequence
        length = int(token.numel())
        proposed = max(max_len, length) * (len(batch) + 1)
        if batch and proposed > max_tokens:
            yield batch
            batch, max_len = [], 0
        batch.append((i, token))
        max_len = max(max_len, length)
    if batch:
        yield batch


def embed(model, batch, device: str, mean: np.ndarray, components: np.ndarray,
          bank_mean: np.ndarray, bank_std: np.ndarray) -> np.ndarray:
    lens = [int(token.numel()) for _, token in batch]
    x = torch.full((len(batch), max(lens)), 1, dtype=torch.long, device=device)
    for j, (_, token) in enumerate(batch):
        x[j, :lens[j]] = token.to(device)
    with torch.inference_mode():
        hidden = model.forward(sequence_tokens=x).embeddings.float()
        pooled = [hidden[j, 1:n-1].mean(0).cpu().numpy() if n > 2 else
                  hidden[j, :n].mean(0).cpu().numpy() for j, n in enumerate(lens)]
    raw = np.asarray(pooled, dtype=np.float32)
    projected = (raw - mean) @ components.T
    scaled = (projected - bank_mean) / bank_std
    if scaled.shape != (len(batch), 128) or not np.isfinite(scaled).all():
        raise ValueError(f'invalid projected singleton batch {scaled.shape}')
    return scaled.astype(np.float32)


def embed_with_retry(model, batch, device, mean, components, bank_mean, bank_std):
    try:
        return embed(model, batch, device, mean, components, bank_mean, bank_std)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) == 1:
            raise
        middle = len(batch) // 2
        print(json.dumps({'event': 'oom_split', 'batch': len(batch),
                          'parts': [middle, len(batch)-middle]}), flush=True)
        a = embed_with_retry(model, batch[:middle], device, mean, components, bank_mean, bank_std)
        b = embed_with_retry(model, batch[middle:], device, mean, components, bank_mean, bank_std)
        return np.concatenate((a, b), axis=0)


def run(scan_dir: Path, bank: Path, out: Path, device: str = 'cuda',
        batch_tokens: int = 8192, limit: int = 0, log_every: int = 500) -> dict:
    manifest = scan_dir / 'singleton_manifest.tsv'
    expected = int(json.loads((scan_dir / 'manifest.json').read_text())['kept'])
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    n = min(expected, limit) if limit else expected
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if progress and (progress['total'] != n or progress['manifest_bytes'] != manifest.stat().st_size):
        raise ValueError('manifest or requested limit changed since previous run')
    first = int(progress.get('completed', 0))
    if first >= n:
        print(json.dumps({'event': 'already_complete', 'completed': n, 'total': n}), flush=True)
        return progress
    store = out / 'vectors.zarr'
    compressor = Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE)
    vectors = zarr.open(str(store), mode='a' if store.exists() else 'w',
                        shape=(n, 128), chunks=(512, 128), dtype='f4',
                        compressor=compressor, zarr_format=2)
    if vectors.shape != (n, 128):
        raise ValueError(f'wrong Zarr shape {vectors.shape}')
    pca = np.load(ROOT / 'ESMPCA' / 'family_medoid_pca128_v1' / 'medoid_esmc_pca128.npz')
    scaler = np.load(bank / 'scaler.npz')
    mean = pca['mean'].astype(np.float32)
    components = pca['components'].astype(np.float32)
    bank_mean = scaler['mean'].astype(np.float32)
    bank_std = scaler['std'].astype(np.float32)
    print(json.dumps({'event': 'loading_model', 'device': device, 'completed': first,
                      'total': n, 'batch_tokens': batch_tokens}), flush=True)
    model = ESMC.from_pretrained('esmc_600m', device=torch.device(device))
    model.eval()
    started = time.monotonic()
    last_report = first
    rows = ((i, sequence) for i, sequence in iterator(manifest, first) if i < n)
    for batch in batch_iterator(model, rows, batch_tokens):
        indices = [i for i, _ in batch]
        if indices != list(range(first, first + len(batch))):
            raise ValueError(f'noncontiguous manifest indices at {first}')
        projected = embed_with_retry(model, batch, device, mean, components, bank_mean, bank_std)
        vectors[first:first+len(batch), :] = projected
        first += len(batch)
        elapsed = max(1e-6, time.monotonic() - started)
        rate = (first - int(progress.get('completed', 0))) / elapsed
        eta = (n - first) / rate if rate > 0 else None
        current = {'completed': first, 'total': n, 'fraction': first/n if n else 1.0,
                   'rate_orfs_per_sec': rate, 'eta_seconds': eta,
                   'manifest_bytes': manifest.stat().st_size,
                   'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        atomic_json(progress_path, current)
        if first - last_report >= log_every or first == n:
            print(json.dumps({'event': 'progress', **current}), flush=True)
            last_report = first
    if first != n:
        raise RuntimeError(f'ended at {first}/{n}; manifest is incomplete')
    print(json.dumps({'event': 'complete', **current}), flush=True)
    return current


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scan-dir', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--batch-tokens', type=int, default=8192)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--log-every', type=int, default=500)
    a = p.parse_args()
    run(a.scan_dir, a.bank, a.out, a.device, a.batch_tokens, a.limit, a.log_every)
