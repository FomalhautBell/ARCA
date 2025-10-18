#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import os
import re
import shutil
import json
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any
from tqdm import tqdm

__version__ = '0.6.0'

FA_PAT  = re.compile(r'^>\s*([^\s#]+)')
TSV_ID  = re.compile(r'^(\S+)')
ACC_PAT = re.compile(r'^(GCA|GCF)_\d+\.\d+')
IMGVR_ID_PAT = re.compile(r'(IMGVR_UViG_\d+_\d+)', re.I)
STATION_NODE_PAT = re.compile(
    r'^(Station\d+_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)_NODE_(\d+)'
    r'(?:_length_(\d+))?'
    r'(?:_cov_([0-9.]+))?$',
    re.I
)
ACC_PAT_EXTRA = re.compile(r'^[A-Z]{2}(?:_|\s)?\d+\.\d+')
PHAGE_PAT = re.compile(r'^([A-Za-z0-9]+(?:[_-]phage[_-][A-Za-z0-9]+))', re.I)
fasta_types = ['faa', 'genome']
tsv_types   = ['genes']

def normalize_gid(gid: str, acc: str) -> str:
    stripped = re.sub(rf'^(?:{re.escape(acc)}[_|])+', '', gid)
    stripped = stripped.lstrip('_|').replace('|', '_')
    if not stripped or stripped == acc:
        return acc
    else:
        return f"{acc}_{stripped}"

def sanitize_id(gid: str) -> str:
    m = IMGVR_ID_PAT.search(gid)
    if m:
        return m.group(1)
    if '|' in gid:
        gid = gid.split('|', 1)[0]
    return gid


def guess_acc(filename: str) -> str:
    stem = Path(filename).stem.replace(' ', '_')
    m = ACC_PAT.match(stem)
    if m:
        return m.group(0)
    m = ACC_PAT_EXTRA.match(stem)
    if m:
        return m.group(0).replace(' ', '_')
    m = PHAGE_PAT.match(stem)
    if m:
        return m.group(1)
    m = STATION_NODE_PAT.match(stem)
    if m:
        return f"{m.group(1)}_NODE_{m.group(2)}"
    m = IMGVR_ID_PAT.search(stem)
    if m:
        return m.group(1)
    if '_' in stem:
        return stem.split('_')[0]
    return stem

def add_prefix(line: str, acc: str, is_fasta: bool = False) -> str:
    if is_fasta:
        m = FA_PAT.match(line)
        if not m:
            return line
        gid = m.group(1)
        new_id = normalize_gid(gid, acc)
        return f">{new_id}{line[m.end():]}"
    else:
        m = TSV_ID.match(line)
        if not m:
            return line
        gid = m.group(1)
        new_id = normalize_gid(gid, acc)
        return f"{new_id}{line[m.end():]}"

def rewrite_file(fp: Path, acc: str, ftype: str) -> None:
    tmp = fp.with_suffix('.tmp')
    fasta_types = {'faa', 'genome'}
    header_first = ftype == 'genes'
    with fp.open('r', encoding='utf-8') as r, tmp.open('w', encoding='utf-8') as w:
        if header_first:
            header = r.readline()
            w.write(header)
        for line in r:
            if ftype in fasta_types:
                w.write(add_prefix(line, acc, is_fasta=True))
            else:
                w.write(add_prefix(line, acc))
    tmp.replace(fp)

def move_and_process(group: Dict[str, Path], acc: str, root: Path) -> None:
    subdir = root / acc
    subdir.mkdir(parents=True, exist_ok=True)
    genome_src = group.get('genome')
    genome_ext = ''
    genome_prefix = acc
    if genome_src:
        suffixes = genome_src.suffixes
        if len(suffixes) > 1 and suffixes[-1] == '.gz':
            genome_ext = ''.join(suffixes[-2:])
        else:
            genome_ext = suffixes[-1] if suffixes else ''
        genome_prefix = acc
    mapping: Dict[str, Any] = {
        'genes':  (group.get('genes'),  subdir / f"{acc}_genes.tsv"),
        'faa':    (group.get('faa'),    subdir / f"{acc}_proteins.faa"),
        'genome': (genome_src, subdir / f"{genome_prefix}{genome_ext}" if genome_src else None),
    }
    for ftype, (src, dst) in mapping.items():
        if src and dst:
            shutil.move(str(src), dst)
            rewrite_file(dst, acc, ftype)

def collect(root: Path) -> Dict[str, Dict[str, Path]]:
    groups: Dict[str, Dict[str, Path]] = {}
    for fp in root.rglob('*'):
        if not fp.is_file():
            continue
        name = fp.name
        low  = name.lower()
        if name.endswith('_genes.tsv'):
            groups.setdefault(guess_acc(name), {})['genes'] = fp
        elif name.endswith('_proteins.faa'):
            groups.setdefault(guess_acc(name), {})['faa'] = fp
        elif low.endswith(('.fna', '.fna.gz', '.fasta', '.fasta.gz')):
            groups.setdefault(guess_acc(name), {})['genome'] = fp
        else:
            try:
                fp.unlink()
            except Exception:
                pass
    
    invalid_accs = [acc for acc, grp in groups.items() if 'genes' not in grp]
    for acc in invalid_accs:
        grp = groups.pop(acc)
        for fp in grp.values():
            try:
                fp.unlink()
            except Exception:
                pass
        subdir = root / acc
        if subdir.exists():
            try:
                shutil.rmtree(subdir)
            except Exception:
                pass

    return groups

def main() -> None:
    parser = argparse.ArgumentParser(description='ARCA 预处理：并行整理目录并重写 ID')
    parser.add_argument('--input_dir', required=True, help='原始注释根目录')
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 8, help='并行线程数')
    args = parser.parse_args()

    root = Path(args.input_dir).expanduser().resolve()
    groups = collect(root)
    total = len(groups)
    if total == 0:
        print('未找到有效文件，退出。')
        return

    print(f"检测到 {total} 个 accession，开始处理 (threads={args.threads})...", flush=True)
    success = 0
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = [pool.submit(move_and_process, grp, acc, root) for acc, grp in groups.items()]
        for fut in tqdm(as_completed(futures), total=total, desc='预处理进度'):
            try:
                fut.result()
                success += 1
            except Exception as e:
                print(f"[WARN] {e}", flush=True)

    print('预处理完成！')

    for entry in root.iterdir():
        if entry.is_dir() and entry.name not in groups:
            shutil.rmtree(entry)

    marker_fp = root / f"ARCA_preprocessed.json"
    record = {
        'ARCA_PREPROCESS_OK': True,
        'accession_count': total,
        'success': f"{success}/{total}",
        'timestamp': datetime.now().isoformat(),
        'version': __version__
    }
    with marker_fp.open('w', encoding='utf-8') as mf:
        json.dump(record, mf, ensure_ascii=False, indent=2)
    print(f"预处理标记文件已写入: {marker_fp}")

if __name__ == '__main__':
    main()
