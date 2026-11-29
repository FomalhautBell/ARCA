"""Convert annotated genomes to ordered ORF tensors without modifying source TSVs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def load_labels(bank: Path) -> dict[str, int]:
    with (bank / 'labels.tsv').open() as fh:
        return {r['label']: int(r['index']) for r in csv.DictReader(fh, delimiter='\t')}


@lru_cache(maxsize=2)
def load_bank_arrays(bank: Path):
    return (np.load(bank / 'vectors.npy', mmap_mode='r'),
            np.load(bank / 'sizes.npy', mmap_mode='r'),
            np.load(bank / 'kinds.npy', mmap_mode='r'))


@lru_cache(maxsize=2)
def singleton_store(path: Path):
    import zarr
    progress = json.loads((path / 'progress.json').read_text())
    if progress['completed'] != progress['total']:
        raise ValueError('singleton embedding is incomplete')
    return sqlite3.connect(path / 'index.sqlite'), zarr.open(str(path / 'vectors.zarr'), mode='r')


def load_singletons(path: Path | None, genome: str) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    if path.is_dir():
        db, vectors = singleton_store(path)
        entries = db.execute('SELECT gene, idx FROM proteins WHERE genome = ? '
                             'ORDER BY idx', (genome,)).fetchall()
        if not entries:
            return {}
        lo, hi = entries[0][1], entries[-1][1] + 1
        block = vectors[lo:hi]
        return {gene: block[idx - lo] for gene, idx in entries}
    z = np.load(path, allow_pickle=False)
    return dict(zip(z['genes'].astype(str), z['vectors'].astype(np.float32)))


def convert(genes_tsv: Path, bank: Path, out: Path, singleton_npz: Path | None = None,
            require_singletons: bool = True) -> dict:
    label_to_index = load_labels(bank)
    family_vectors, sizes, family_kinds = load_bank_arrays(bank)
    genome = genes_tsv.stem.removesuffix('_genes')
    singles = load_singletons(singleton_npz, genome)
    contigs: dict[str, list[dict]] = {}
    with genes_tsv.open(newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            gene = row['gene']
            contig = gene.rsplit('_', 1)[0]
            contigs.setdefault(contig, []).append(row)
    out.mkdir(parents=True, exist_ok=True)
    stats = {'genome': genome, 'contigs': len(contigs),
             'orfs': 0, 'known': 0, 'orphan': 0, 'singleton': 0, 'missing_singleton': 0}
    for contig, rows in contigs.items():
        rows.sort(key=lambda r: (min(int(r['start']), int(r['end'])), r['gene']))
        n = len(rows)
        vectors = np.zeros((n, 128), dtype=np.float32)
        kinds = np.zeros(n, dtype=np.int8)
        strand = np.zeros(n, dtype=np.int8)
        numeric = np.zeros((n, 4), dtype=np.float32)
        gaps = np.zeros(n, dtype=np.float32)
        family = np.full(n, -1, dtype=np.int32)
        genes = []
        previous_start = None
        for i, row in enumerate(rows):
            gene = row['gene']
            genes.append(gene)
            start = min(int(row['start']), int(row['end']))
            end = max(int(row['start']), int(row['end']))
            label = row.get('phrog', '').strip()
            idx = label_to_index.get(label)
            if idx is not None:
                vectors[i] = family_vectors[idx]
                kinds[i] = family_kinds[idx]
                family[i] = idx
                numeric[i, 0] = math.log1p(int(sizes[idx]))
                stats['known' if kinds[i] == 1 else 'orphan'] += 1
            elif gene in singles:
                vectors[i] = singles[gene]
                kinds[i] = 3
                numeric[i, 0] = math.log1p(1)
                stats['singleton'] += 1
            else:
                stats['missing_singleton'] += 1
                if require_singletons:
                    raise ValueError(f'missing singleton vector: {gene}; precompute before training')
                kinds[i] = 3
            strand[i] = 1 if row['strand'] in ('+', '1', '+1') else 2
            numeric[i, 2] = math.log1p(max(1, end - start + 1))
            numeric[i, 3] = float(i == 0 or i == n - 1)
            gaps[i] = 0 if previous_start is None else start - previous_start
            previous_start = start
        # numeric[:, 1] is family dispersion. No estimate is silently invented.
        safe = contig.replace('/', '_')
        np.savez_compressed(out / f'{safe}.npz', vectors=vectors, kinds=kinds,
                            strand=strand, numeric=numeric, gaps=gaps, family=family,
                            genes=np.asarray(genes))
        stats['orfs'] += n
    (out / 'manifest.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--genes-tsv', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--singletons', type=Path)
    p.add_argument('--allow-missing-singletons', action='store_true')
    a = p.parse_args()
    print(json.dumps(convert(a.genes_tsv, a.bank, a.out, a.singletons,
                             require_singletons=not a.allow_missing_singletons)))
