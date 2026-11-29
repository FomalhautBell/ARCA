"""Run skani on a bounded FASTA list and form ANI/AF connected components."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


def components(paths: list[Path], edges: Path, min_ani: float = 95,
               min_af: float = 50) -> list[tuple[str, str]]:
    parent = list(range(len(paths)))
    by_path = {str(p.resolve()): i for i, p in enumerate(paths)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    with edges.open() as fh:
        reader = csv.DictReader(fh, delimiter='\t')
        required = {'Ref_file', 'Query_file', 'ANI', 'Align_fraction_ref', 'Align_fraction_query'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'unexpected skani edge columns: {reader.fieldnames}')
        for row in reader:
            if (float(row['ANI']) < min_ani or
                min(float(row['Align_fraction_ref']), float(row['Align_fraction_query'])) < min_af):
                continue
            a, b = by_path[str(Path(row['Ref_file']).resolve())], by_path[str(Path(row['Query_file']).resolve())]
            union(a, b)
    return [(p.stem, paths[find(i)].stem) for i, p in enumerate(paths)]


def run(genomes: Path, skani: Path, out: Path, threads: int, min_ani: float,
        min_af: float, max_genomes: int) -> dict:
    paths = [Path(line.strip()).resolve() for line in genomes.read_text().splitlines() if line.strip()]
    if len(paths) < 2 or len(paths) > max_genomes:
        raise ValueError(f'ANI batch needs 2..{max_genomes} FASTAs; split larger sets by taxonomy')
    if len(set(paths)) != len(paths) or any(not p.is_file() for p in paths):
        raise ValueError('FASTA list has duplicates or missing files')
    out.mkdir(parents=True, exist_ok=True)
    source_list = out / 'genomes.txt'
    source_list.write_text(''.join(f'{p}\n' for p in paths))
    edge_path = out / 'skani_edges.tsv'
    subprocess.run([str(skani), 'triangle', '-l', str(source_list), '-E',
                    '-t', str(threads), '-o', str(edge_path)], check=True)
    groups = components(paths, edge_path, min_ani, min_af)
    with (out / 'ani_clusters.tsv').open('w') as fh:
        fh.write('genome\tani_cluster\n')
        for genome, cluster in groups:
            fh.write(f'{genome}\t{cluster}\n')
    summary = {'genomes': len(groups), 'clusters': len(set(c for _, c in groups)),
               'min_ani': min_ani, 'min_af': min_af, 'edges': str(edge_path)}
    (out / 'manifest.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--genomes', type=Path, required=True, help='one assembly FASTA path per line')
    p.add_argument('--skani', type=Path, default=Path('/data/tangchuqi/261015ORFRoPE/bin/skani'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--min-ani', type=float, default=95)
    p.add_argument('--min-af', type=float, default=50)
    p.add_argument('--max-genomes', type=int, default=5000)
    a = p.parse_args()
    run(a.genomes, a.skani, a.out, a.threads, a.min_ani, a.min_af, a.max_genomes)
