"""Full phage ANI graph and connected components, with resumable edge output."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def cluster(paths: list[Path], edges: Path, out: Path, min_ani: float,
            min_af: float) -> dict:
    parent = list(range(len(paths)))
    by_path = {str(p): i for i, p in enumerate(paths)}
    if len(by_path) != len(paths):
        raise ValueError('duplicate FASTA paths')

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    all_edges = passing_edges = 0
    with edges.open(newline='') as fh:
        reader = csv.DictReader(fh, delimiter='\t')
        expected = {'Ref_file', 'Query_file', 'ANI', 'Align_fraction_ref',
                    'Align_fraction_query'}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError(f'unexpected skani columns: {reader.fieldnames}')
        for row in reader:
            all_edges += 1
            if (float(row['ANI']) < min_ani or
                    min(float(row['Align_fraction_ref']),
                        float(row['Align_fraction_query'])) < min_af):
                continue
            a = find(by_path[row['Ref_file']])
            b = find(by_path[row['Query_file']])
            if a != b:
                parent[max(a, b)] = min(a, b)
            passing_edges += 1
            if all_edges % 1000000 == 0:
                print(json.dumps({'event': 'cluster_progress', 'edges': all_edges,
                                  'passing_edges': passing_edges}), flush=True)

    temp = out / 'ani_clusters.tsv.tmp'
    sizes = Counter()
    with temp.open('w') as fh:
        fh.write('genome\tani_cluster\n')
        for i, p in enumerate(paths):
            root = find(i)
            sizes[root] += 1
            fh.write(f'{p.stem}\t{paths[root].stem}\n')
    temp.replace(out / 'ani_clusters.tsv')
    summary = {'genomes': len(paths), 'clusters': len(sizes),
               'single_genome_clusters': sum(size == 1 for size in sizes.values()),
               'largest_cluster': max(sizes.values(), default=0),
               'all_edges': all_edges, 'passing_edges': passing_edges,
               'min_ani': min_ani, 'min_af': min_af,
               'skani_options': {'marker_c': 200, 'screen': 90,
                                 'both_min_af': min_af},
               'edges': str(edges),
               'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    atomic_json(out / 'manifest.json', summary)
    print(json.dumps({'event': 'complete', **summary}), flush=True)
    return summary


def run(genomes: Path, skani: Path, out: Path, threads: int,
        min_ani: float = 95, min_af: float = 50) -> dict:
    paths = [Path(s.strip()).resolve() for s in genomes.read_text().splitlines()
             if s.strip()]
    if len(paths) < 2:
        raise ValueError('need at least 2 genomes')
    if len({str(p) for p in paths}) != len(paths):
        raise ValueError('duplicate FASTA paths')
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing FASTAs; first: {missing[0]}')
    out.mkdir(parents=True, exist_ok=True)
    path_list = out / 'genomes.txt'
    if not path_list.exists():
        path_list.write_text(''.join(f'{p}\n' for p in paths))
    elif path_list.read_text() != ''.join(f'{p}\n' for p in paths):
        raise ValueError('genome list differs from existing ANI run')
    edges = out / 'skani_edges.tsv'
    if not edges.exists():
        tmp = out / 'skani_edges.tsv.tmp'
        print(json.dumps({'event': 'skani_start', 'genomes': len(paths),
                          'threads': threads}), flush=True)
        subprocess.run([str(skani), 'triangle', '-l', str(path_list), '-E',
                        '--both-min-af', str(min_af), '-m', '200', '-s', '90',
                        '-t', str(threads), '-o', str(tmp)], check=True)
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError('skani produced no edge table')
        os.replace(tmp, edges)
    else:
        print(json.dumps({'event': 'reuse_succeeded_edges',
                          'edge_bytes': edges.stat().st_size}), flush=True)
    return cluster(paths, edges, out, min_ani, min_af)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--genomes', type=Path, required=True)
    p.add_argument('--skani', type=Path,
                   default=Path('/data/tangchuqi/261015ORFRoPE/bin/skani'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--min-ani', type=float, default=95)
    p.add_argument('--min-af', type=float, default=50)
    a = p.parse_args()
    run(a.genomes, a.skani, a.out, a.threads, a.min_ani, a.min_af)
