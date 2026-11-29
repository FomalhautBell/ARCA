"""Build a reproducible, target-index aligned PCA-128 family bank."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import zarr


DEFAULT_ROOT = Path('/data/tangchuqi/2604MICRO')


def load_tier(root: Path, tier: str, limit: int = 0):
    directory = root / 'Cluster_embedding' / ('ophrog_medoid_vectors' if tier == 'ophrog' else 'bephrog_medoid_vectors')
    pca = root / 'ESMPCA' / 'family_medoid_pca128_v1' / ('ophrog_medoid_pca128.zarr' if tier == 'ophrog' else 'bephrog_medoid_pca128.zarr')
    with (directory / 'target_clusters.tsv').open(newline='') as fh:
        rows = [r for r in csv.DictReader(fh, delimiter='\t') if r['tier'] == tier]
    if limit:
        rows = rows[:limit]
    array = zarr.open(str(pca), mode='r')
    indices = np.asarray([int(r['target_index']) for r in rows], dtype=np.int64)
    if indices.size and indices.max() >= array.shape[0]:
        raise ValueError(f'{tier}: target_index outside {pca}')
    vectors = np.asarray(array.oindex[indices, :], dtype=np.float32)
    if vectors.shape != (len(rows), 128) or not np.isfinite(vectors).all():
        raise ValueError(f'{tier}: invalid PCA vectors {vectors.shape}')
    return rows, vectors


def run(root: Path, out: Path, limit_per_tier: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows, arrays = [], []
    for tier in ('phrog', 'ephrog', 'bphrog', 'ophrog'):
        r, a = load_tier(root, tier, limit_per_tier)
        rows.extend(r)
        arrays.append(a)
    raw = np.concatenate(arrays, axis=0)
    labels = [r['label'] for r in rows]
    if len(labels) != len(set(labels)):
        raise ValueError('duplicate family label')
    # Standardization is fitted on the training family bank, then frozen.
    mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = raw.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    vectors = (raw - mean) / std
    sizes = np.asarray([max(1, int(r['size'])) for r in rows], dtype=np.int64)
    tiers = np.asarray([{'phrog': 1, 'ephrog': 1, 'bphrog': 1, 'ophrog': 2}[r['tier']] for r in rows], dtype=np.uint8)
    np.save(out / 'vectors.npy', vectors)
    np.save(out / 'sizes.npy', sizes)
    np.save(out / 'kinds.npy', tiers)
    np.savez(out / 'scaler.npz', mean=mean, std=std)
    with (out / 'labels.tsv').open('w') as fh:
        fh.write('index\tlabel\ttier\tsize\n')
        for i, r in enumerate(rows):
            fh.write(f"{i}\t{r['label']}\t{r['tier']}\t{r['size']}\n")
    counts = {tier: sum(r['tier'] == tier for r in rows) for tier in ('phrog', 'ephrog', 'bphrog', 'ophrog')}
    (out / 'manifest.json').write_text(json.dumps({'source': str(root), 'counts': counts,
                                                    'total': len(rows), 'dim': 128}, indent=2))
    print(json.dumps({'counts': counts, 'total': len(rows), 'out': str(out)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit-per-tier', type=int, default=0)
    args = p.parse_args()
    run(args.root, args.out, args.limit_per_tier)
