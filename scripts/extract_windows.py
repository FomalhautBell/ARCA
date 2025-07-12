#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import re
import argparse
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

LYSIS_PAT = re.compile(
    r"(?:holin|endolysin|lysin|lysozyme|lyz|autolysin|amidase|muramidase|"
    r"muraminidase|peptidase|amidotransferase|bacteriocin|"
    r"murein hydrolase|endoglucosaminidase|spanin|transglycosylase|"
    r"lytic transglycosylase|CHAP|NlpC|M23|M15|M37|GH23|GH73|GH108|"
    r"SLT|Lyt[A-Z]?|Cwl[A-Z]?|Atl[A-Z]?)",
    flags=re.I
)

def infer_contig(gene_id: str, acc: str) -> str:
    prefix = acc + '_'
    core = gene_id[len(prefix):] if gene_id.startswith(prefix) else gene_id
    return core.rsplit('_', 1)[0]

def process_accession(acc_dir: Path, mode: str) -> int:
    acc = acc_dir.name
    genes_files = list(acc_dir.glob('*_genes.tsv'))
    if not genes_files:
        return 0

    df = pd.read_csv(genes_files[0], sep='\t', dtype=str)
    if 'gene' not in df.columns:
        gene_col = next((c for c in df.columns if c.endswith('_gene')), None)
        if gene_col:
            df.rename(columns={gene_col: 'gene'}, inplace=True)

    needed = ['gene', 'start', 'annotation_description', 'annotation_accessions', 'marker']
    for col in needed:
        if col not in df.columns:
            return 0

    df['start'] = df['start'].astype(int)
    df['contig'] = df['gene'].apply(lambda gid: infer_contig(gid, acc))
    df.sort_values(['contig', 'start'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    df['annotation_description'] = df['annotation_description'].fillna('')
    df['is_anchor'] = df['annotation_description'].str.contains(LYSIS_PAT, regex=True, na=False)

    win = 5 if mode == 'mini' else 15
    dedup_dist = win * 2
    records = []

    for contig, grp in df.groupby('contig', sort=False):
        idxs = grp.index[grp['is_anchor']].tolist()
        deduped = []
        last = -dedup_dist
        for idx in idxs:
            if idx - last > dedup_dist:
                deduped.append(idx)
                last = idx
        for core in deduped:
            left, right = core - win, core + win
            window_df = df.loc[max(0, left):min(right, len(df)-1)]
            window_df = window_df[window_df['contig'] == contig]
            if len(window_df) >= 1:
                records.append({
                    'window_id': f"{acc}_{contig}_{core}",
                    'core_idx': core,
                    'contig': contig,
                    'orf_ids': ','.join(window_df['gene']),
                    'annotation_accessions': ','.join(window_df['annotation_accessions'].fillna('').tolist()),
                    'marker': ','.join(window_df['marker'].fillna('').tolist())
                })


    if records:
        out_fp = acc_dir / f"{acc}_windows.tsv"
        pd.DataFrame(records).to_csv(out_fp, sep='\t', index=False)

    return len(records)

def main() -> None:
    parser = argparse.ArgumentParser(description='FGN 提取基因功能邻域')
    parser.add_argument('--input_root', required=True, help='annotate 根目录')
    parser.add_argument('--mode', choices=['mini', 'plus'], default='mini', help='窗口模式')
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 4, help='并行线程数')
    args = parser.parse_args()

    root = Path(args.input_root)
    acc_dirs = [d for d in root.iterdir() if d.is_dir()]
    if not acc_dirs:
        return

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(process_accession, d, args.mode): d.name for d in acc_dirs}
        for _ in tqdm(as_completed(futures), total=len(futures), desc='提取窗口', unit='样本', ncols=80):
            pass

if __name__ == '__main__':
    main()
