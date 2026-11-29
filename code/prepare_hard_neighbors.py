"""Precompute PCA-space near-family negatives (excluding the family itself)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def run(bank_path: Path, out: Path, neighbors: int = 256, threads: int = 4):
    x = np.asarray(np.load(bank_path, mmap_mode='r'), dtype=np.float32)
    x = np.ascontiguousarray(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12))
    n, dim = x.shape
    if n <= neighbors:
        raise ValueError('bank must contain more rows than requested neighbors')
    if n <= 10000:
        result = np.empty((n, neighbors), dtype=np.int32)
        for start in range(0, n, 256):
            scores = x[start:start+256] @ x.T
            for j in range(min(256, n-start)):
                scores[j, start+j] = -np.inf
            candidates = np.argpartition(-scores, neighbors-1, axis=1)[:, :neighbors]
            order = np.take_along_axis(scores, candidates, axis=1).argsort(axis=1)[:, ::-1]
            result[start:start+len(candidates)] = np.take_along_axis(candidates, order, axis=1)
    else:
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError('large bank requires faiss-cpu in a project-local environment') from exc
        faiss.omp_set_num_threads(threads)
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 128
        index.hnsw.efSearch = max(512, neighbors * 2)
        index.add(x)
        result = np.empty((n, neighbors), dtype=np.int32)
        for start in range(0, n, 1024):
            _, ids = index.search(x[start:start+1024], min(n, neighbors+64))
            for j, row in enumerate(ids):
                clean = [int(i) for i in row if i >= 0 and i != start+j]
                if len(clean) < neighbors:
                    raise RuntimeError(f'not enough distinct neighbors at {start+j}')
                result[start+j] = clean[:neighbors]
            print(json.dumps({'done': min(n, start+1024), 'total': n}), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, result)
    print(json.dumps({'shape': list(result.shape), 'out': str(out)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--neighbors', type=int, default=256)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    run(a.bank, a.out, a.neighbors, a.threads)
