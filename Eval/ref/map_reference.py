"""Audit NCBI CDS gene names against the actual training gene tables."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACCESSIONS = {'T4': 'NC_000866.4', 'T7': 'NC_001604.1', 'lambda': 'NC_001416.1'}


def genbank_cds(path: Path):
    accession = None
    block = []
    for line in path.read_text().splitlines():
        if line.startswith('VERSION '):
            accession = line.split()[1]
        if line.startswith('     CDS '):
            if block:
                yield accession, parse_cds(block)
            block = [line]
        elif block and (re.match(r'^     \S', line) or line.startswith('ORIGIN') or line == '//'):
            yield accession, parse_cds(block)
            block = []
        elif block:
            block.append(line)
    if block:
        yield accession, parse_cds(block)


def parse_cds(block):
    loc = block[0][21:].strip()
    for line in block[1:]:
        if line[21:].lstrip().startswith('/'):
            break
        loc += line[21:].strip()
    nums = [int(x) for x in re.findall(r'\d+', loc)]
    info = '\n'.join(block)
    field = lambda key: (re.search(rf'/{key}="([^"]+)"', info) or [None, None])[1]
    return {'start': min(nums), 'end': max(nums),
            'strand': -1 if 'complement' in loc else 1,
            'symbol': field('gene'), 'product': field('product'), 'location': loc}


def match():
    cds = {}
    for acc, feature in genbank_cds(HERE / 'reference.gb'):
        if acc:
            cds.setdefault(acc, []).append(feature)
    result = {}
    for organism, acc in ACCESSIONS.items():
        with (HERE / f'{acc}_genes.tsv').open() as fh:
            rows = list(csv.DictReader(fh, delimiter='\t'))
        mapped = []
        for f in cds.get(acc, []):
            hits = []
            for r in rows:
                a, b = int(r['start']), int(r['end'])
                overlap = max(0, min(b, f['end']) - max(a, f['start']) + 1)
                if int(r['strand']) == f['strand'] and overlap / (b - a + 1) >= .8:
                    hits.append((overlap / (b - a + 1), r))
            hits.sort(key=lambda x: -x[0])
            if len(hits) == 1 or (len(hits) > 1 and hits[0][0] > hits[1][0] + .1):
                h = hits[0][1]
                mapped.append({**f, 'gene': h['gene'], 'table_start': int(h['start']),
                               'table_end': int(h['end']), 'table_description': h['annotation_description'],
                               'overlap_fraction': hits[0][0]})
        result[organism] = mapped
    (HERE / 'mapped_cds.json').write_text(json.dumps(result, indent=2))
    for organism, features in result.items():
        print(organism, len(features))
        print(' '.join(f"{f['symbol']}:{f['gene']}" for f in features if f['symbol']))


if __name__ == '__main__':
    match()
