"""Prepare ANI-balanced training examples from all phage gene tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

from prepare_examples import convert


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def rank(label: str) -> int:
    return int.from_bytes(hashlib.blake2b(label.encode(), digest_size=8,
                                          person=b'orfrope1').digest(), 'big')


def jobs_from_ani(path: Path, max_clusters: int, one_per_cluster: bool):
    groups = defaultdict(list)
    with path.open(newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            groups[row['ani_cluster']].append(row['genome'])
    clusters = sorted(groups, key=rank)
    if max_clusters:
        clusters = clusters[:max_clusters]
    jobs = []
    for cluster in clusters:
        genomes = groups[cluster][:1] if one_per_cluster else groups[cluster]
        split = 'val' if rank(cluster) % 20 == 0 else 'train'
        jobs.extend((genome, cluster, split) for genome in genomes)
    return jobs, len(clusters)


def worker(args):
    genome, cluster, split, source, bank, singleton, out = args
    genes = source / genome / f'{genome}_genes.tsv'
    target = out / 'examples' / genome
    try:
        if not (target / 'manifest.json').exists():
            stats = convert(genes, bank, target, singleton, require_singletons=True)
        else:
            stats = json.loads((target / 'manifest.json').read_text())
        paths = sorted(str(p.resolve()) for p in target.glob('*.npz'))
        if len(paths) != stats['contigs']:
            raise ValueError(f'{genome}: {len(paths)} example files, expected {stats["contigs"]}')
        return {'genome': genome, 'cluster': cluster, 'split': split,
                'paths': paths, 'stats': stats}
    except Exception as exc:
        return {'genome': genome, 'cluster': cluster, 'split': split,
                'error': f'{type(exc).__name__}: {exc}', 'trace': traceback.format_exc(limit=3)}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, clusters = jobs_from_ani(args.ani, args.max_clusters, args.one_per_cluster)
    if not jobs:
        raise ValueError('no ANI genomes selected')
    progress_path = args.out / 'progress.json'
    manifest_tmp = args.out / 'train_manifest.tsv.tmp'
    errors_tmp = args.out / 'errors.tsv.tmp'
    started = time.monotonic()
    counts = {'selected_genomes': len(jobs), 'selected_clusters': clusters,
              'done_genomes': 0, 'contigs': 0, 'orfs': 0, 'known': 0,
              'orphan': 0, 'singleton': 0, 'errors': 0}
    work = [(g, c, s, args.source, args.bank, args.singletons, args.out)
            for g, c, s in jobs]
    with manifest_tmp.open('w') as manifest, errors_tmp.open('w') as errors:
        manifest.write('path\tani_cluster\tsplit\n')
        errors.write('genome\tani_cluster\terror\n')
        with mp.Pool(args.workers) as pool:
            for result in pool.imap_unordered(worker, work, chunksize=4):
                counts['done_genomes'] += 1
                if 'error' in result:
                    counts['errors'] += 1
                    errors.write(f"{result['genome']}\t{result['cluster']}\t{result['error']}\n")
                    errors.flush()
                    if counts['errors'] <= 5:
                        print(json.dumps({'event': 'error', **result}), flush=True)
                else:
                    for path in result['paths']:
                        manifest.write(f"{path}\t{result['cluster']}\t{result['split']}\n")
                    for key in ('contigs', 'orfs', 'known', 'orphan', 'singleton'):
                        counts[key] += result['stats'][key]
                if counts['done_genomes'] % args.log_every == 0 or counts['done_genomes'] == len(jobs):
                    manifest.flush()
                    elapsed = max(time.monotonic()-started, 1e-6)
                    report = {**counts, 'fraction': counts['done_genomes']/len(jobs),
                              'rate_genomes_per_sec': counts['done_genomes']/elapsed,
                              'eta_seconds': (len(jobs)-counts['done_genomes'])*elapsed/counts['done_genomes'],
                              'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                    atomic_json(progress_path, report)
                    print(json.dumps({'event': 'progress', **report}), flush=True)
    os.replace(manifest_tmp, args.out / 'train_manifest.tsv')
    os.replace(errors_tmp, args.out / 'errors.tsv')
    atomic_json(args.out / 'manifest.json', counts)
    if counts['errors']:
        raise RuntimeError(f"{counts['errors']} genomes failed; inspect errors.tsv")
    return counts


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ani', type=Path, required=True)
    p.add_argument('--source', type=Path, default=Path('/data/tangchuqi/All_Phages'))
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--singletons', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--max-clusters', type=int, default=0)
    p.add_argument('--one-per-cluster', action='store_true')
    p.add_argument('--log-every', type=int, default=100)
    run(p.parse_args())
