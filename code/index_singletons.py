"""Build a compact random-access index for the singleton Zarr vectors."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from pathlib import Path


def run(manifest: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    expected = int(json.loads((manifest.parent / 'manifest.json').read_text())['kept'])
    target = out / 'index.sqlite'
    if target.exists():
        with sqlite3.connect(target) as db:
            n = db.execute('SELECT COUNT(*) FROM proteins').fetchone()[0]
        if n != expected:
            raise ValueError(f'existing singleton index has {n} rows, expected {expected}')
        return {'indexed': n, 'database': str(target), 'reused': True}
    tmp = out / 'index.sqlite.tmp'
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(tmp) as db, manifest.open(newline='') as fh:
        db.execute('CREATE TABLE proteins (genome TEXT NOT NULL, gene TEXT NOT NULL, '
                   'idx INTEGER NOT NULL, PRIMARY KEY (genome, gene)) WITHOUT ROWID')
        rows = csv.DictReader(fh, delimiter='\t')
        batch = []
        n = 0
        for row in rows:
            i = int(row['index'])
            if i != n:
                raise ValueError(f'noncontiguous singleton index {i} at {n}')
            batch.append((row['genome'], row['gene'], i))
            n += 1
            if len(batch) >= 10000:
                db.executemany('INSERT INTO proteins VALUES (?, ?, ?)', batch)
                batch.clear()
        if batch:
            db.executemany('INSERT INTO proteins VALUES (?, ?, ?)', batch)
        if n != expected:
            raise ValueError(f'manifest has {n} rows, expected {expected}')
    os.replace(tmp, target)
    result = {'indexed': n, 'database': str(target), 'reused': False}
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.manifest, a.out)
