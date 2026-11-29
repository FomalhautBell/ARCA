"""Resolve AUROC.md modules to training ORFs; skip incomplete modules."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'ref'
ACCESSIONS = {'T4': 'NC_000866.4', 'T7': 'NC_001604.1', 'lambda': 'NC_001416.1'}
T7_COORDINATES = {'gp2.5': (9158, 9856), 'gp4': (11565, 13265),
                  'gp5': (14353, 16467), 'gp8': (20240, 21850),
                  'gp9': (21950, 22873), 'gp10': (22967, 24004),
                  'gp18': (36553, 36822), 'gp19': (37370, 39130)}


def rows_for(accession):
    with (REF / f'{accession}_genes.tsv').open() as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def resolve():
    mapped = json.loads((REF / 'mapped_cds.json').read_text())
    specs = json.loads((HERE / 'module_spec.json').read_text())
    tables = {p: rows_for(acc) for p, acc in ACCESSIONS.items()}
    by_position = {p: {(int(r['start']), int(r['end'])): r for r in rows}
                   for p, rows in tables.items()}
    by_gene = {p: {r['gene']: r for r in rows} for p, rows in tables.items()}
    output = []
    for spec in specs:
        phage = spec['phage']
        members, missing = [], []
        if phage == 'lambda' and spec['name'] == 'tail_length':
            missing.append('G/GT frameshift product is not an independently verified training ORF')
        for symbol in spec['members']:
            if phage == 'T7':
                coord = T7_COORDINATES[symbol]
                row = by_position[phage].get(coord)
                evidence = 'NCBI CDS coordinate + _genes.tsv coordinate'
            else:
                bare = symbol.removeprefix('gp') if phage == 'T4' else symbol
                hits = {f['gene']: f for f in mapped[phage] if f['symbol'] == bare}
                # Multiple CDS isoforms mapping to the same training ORF are one gene.
                row = by_gene[phage].get(next(iter(hits))) if len(hits) == 1 else None
                evidence = 'NCBI CDS symbol/coordinate + _genes.tsv overlap'
            if row is None:
                reason = {
                    ('lambda', 'nu3'): 'nu3 (5132..5737 lies within the C ORF)',
                    ('lambda', 'Rz1'): 'Rz1 (46186..46368 lies within the Rz ORF)',
                }.get((phage, symbol), symbol)
                missing.append(reason)
                continue
            members.append({'symbol': symbol, 'gene': row['gene'],
                            'start': int(row['start']), 'end': int(row['end']),
                            'strand': int(row['strand']),
                            'description': row['annotation_description'],
                            'family_label': row['phrog'], 'evidence': evidence})
        genes = [m['gene'] for m in members]
        if len(set(genes)) != len(genes):
            missing.append('multiple members collapse to one training ORF')
        output.append({**spec, 'accession': ACCESSIONS[phage], 'resolved': members,
                       'missing': missing, 'status': 'eligible' if not missing else 'skip'})
    (HERE / 'module_audit.json').write_text(json.dumps(output, indent=2))
    for row in output:
        print(row['phage'], row['name'], row['status'],
              ','.join(row['missing']) if row['missing'] else
              ','.join(x['gene'] for x in row['resolved']))


if __name__ == '__main__':
    resolve()
