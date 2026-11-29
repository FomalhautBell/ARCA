"""Resumable, read-only scan of All_Phages for unassigned protein ORFs.

Each shard is committed atomically. The global manifest is rebuilt from the
committed shards, so a killed scan can be restarted without duplicate rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path


BLANK = {'', 'NA', 'NAN', 'NONE', 'NULL'}
AA_RE = re.compile('[^ACDEFGHIKLMNPQRSTVWYBXZJUO]')


def read_needed_faa(path: Path, needed: set[str]) -> dict[str, str]:
    found = {}
    name, parts = None, []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('>'):
                if name in needed:
                    found[name] = AA_RE.sub('X', ''.join(parts).upper().replace('*', ''))
                name, parts = line[1:].split()[0], []
            elif line:
                parts.append(line)
        if name in needed:
            found[name] = AA_RE.sub('X', ''.join(parts).upper().replace('*', ''))
    return found


def scan_shard(dirs: list[Path], out: Path, shard: int, min_aa: int) -> dict:
    result = {'shard': shard, 'directories': len(dirs), 'genomes': 0,
              'blank_orfs': 0, 'kept': 0, 'short': 0, 'missing_protein': 0,
              'missing_genes': 0, 'missing_fasta': 0}
    records = []
    genomes = []
    for directory in dirs:
        genome = directory.name
        genes = directory / f'{genome}_genes.tsv'
        faa = directory / f'{genome}_proteins.faa'
        fasta = directory / f'{genome}.fasta'
        if fasta.is_file():
            genomes.append(str(fasta))
            result['genomes'] += 1
        else:
            result['missing_fasta'] += 1
        if not genes.is_file() or not faa.is_file():
            result['missing_genes'] += 1
            continue
        with genes.open(newline='') as fh:
            missing = [r['gene'] for r in csv.DictReader(fh, delimiter='\t')
                       if r.get('phrog', '').strip().upper() in BLANK]
        result['blank_orfs'] += len(missing)
        if not missing:
            continue
        sequences = read_needed_faa(faa, set(missing))
        for gene in missing:
            seq = sequences.get(gene)
            if not seq:
                result['missing_protein'] += 1
            elif len(seq) < min_aa:
                result['short'] += 1
            else:
                records.append((genome, gene, len(seq), seq[:4096]))
                result['kept'] += 1
    stem = f'{shard:06d}'
    rec_tmp = out / f'{stem}.singletons.tsv.tmp'
    rec_final = out / f'{stem}.singletons.tsv'
    with rec_tmp.open('w') as fh:
        for genome, gene, length, seq in records:
            fh.write(f'{genome}\t{gene}\t{length}\t{seq}\n')
    rec_tmp.replace(rec_final)
    gen_tmp = out / f'{stem}.genomes.txt.tmp'
    gen_final = out / f'{stem}.genomes.txt'
    gen_tmp.write_text(''.join(f'{path}\n' for path in genomes))
    gen_tmp.replace(gen_final)
    meta_tmp = out / f'{stem}.json.tmp'
    meta_final = out / f'{stem}.json'
    meta_tmp.write_text(json.dumps(result, sort_keys=True))
    meta_tmp.replace(meta_final)
    return result


def run(root: Path, out: Path, shard_size: int = 500, min_aa: int = 5) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = out / 'shards'
    shard_dir.mkdir(exist_ok=True)
    dirs = sorted((Path(e.path) for e in os.scandir(root) if e.is_dir()), key=lambda p: p.name)
    totals = {'directories': len(dirs), 'genomes': 0, 'blank_orfs': 0,
              'kept': 0, 'short': 0, 'missing_protein': 0,
              'missing_genes': 0, 'missing_fasta': 0}
    shards = (len(dirs) + shard_size - 1) // shard_size
    for shard in range(shards):
        stem = f'{shard:06d}'
        meta = shard_dir / f'{stem}.json'
        if (meta.exists() and (shard_dir / f'{stem}.singletons.tsv').exists() and
                (shard_dir / f'{stem}.genomes.txt').exists()):
            result = json.loads(meta.read_text())
        else:
            result = scan_shard(dirs[shard*shard_size:(shard+1)*shard_size],
                                shard_dir, shard, min_aa)
        for key in totals:
            if key != 'directories':
                totals[key] += result[key]
        print(json.dumps({'done_shards': shard+1, 'shards': shards,
                          'genomes': totals['genomes'], 'singletons': totals['kept']}), flush=True)
    manifest_tmp = out / 'singleton_manifest.tsv.tmp'
    with manifest_tmp.open('w') as dest:
        dest.write('index\tgenome\tgene\taa_len\tsequence\n')
        index = 0
        for shard in range(shards):
            with (shard_dir / f'{shard:06d}.singletons.tsv').open() as src:
                for line in src:
                    dest.write(f'{index}\t{line}')
                    index += 1
    manifest_tmp.replace(out / 'singleton_manifest.tsv')
    genomes_tmp = out / 'phage_genomes.txt.tmp'
    with genomes_tmp.open('w') as dest:
        for shard in range(shards):
            with (shard_dir / f'{shard:06d}.genomes.txt').open() as src:
                for line in src:
                    dest.write(line)
    genomes_tmp.replace(out / 'phage_genomes.txt')
    totals['min_aa'] = min_aa
    totals['shards'] = shards
    (out / 'manifest.json').write_text(json.dumps(totals, indent=2))
    return totals


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/data/tangchuqi/All_Phages'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--shard-size', type=int, default=500)
    p.add_argument('--min-aa', type=int, default=5)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.out, a.shard_size, a.min_aa)), flush=True)
