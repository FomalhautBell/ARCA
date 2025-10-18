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
    r"(?:YvrJ|linocin|CFP29|phage.*primase|DUF2163|Transposase|p15|PC4|Terminase.*RNAseH|RNA.*polymerase.*inhibitor|SoxR|endonuclease.*VII|phosphoesterase|SbcD|Mre11|DUF3310|phage.*terminase|PBSX|tail.*tape.*measure|major.*capsid|P2.*family|holin.*T7|phage.*endonuclease.*I|phage.*capsid|CwlA|amidase|toxin.*antitoxin.*inhibitor|Gp4\.5|HNH.*endonuclease|DNA.*directed.*RNA.*polymerase|DNA.*primase|DNA.*polymerase.*I|DNA.*packaging|DNA.*methyltransferase|Dam|DNA.*ligase|D-alanyl-D-alanine.*carboxypeptidase|gene.*5\.5|Rz.*lysis|holin.*HP1|ABC.*bacteriocin|exonuclease|resolvase)",
    flags=re.I
)
fasta_types = {'faa'}
tsv_types   = {'genes'}
 
def infer_contig(gene_id: str, acc: str) -> str:
    prefix = acc + '_'
    core = gene_id[len(prefix):] if gene_id.startswith(prefix) else gene_id
    if '_' not in core:
        return acc
    return core.rsplit('_', 1)[0]

def process_accession(acc_dir: Path, mode: str) -> int:
    acc = acc_dir.name
    genes_files = list(acc_dir.glob('*_genes.tsv'))
    if not genes_files:
        return []

    df = pd.read_csv(genes_files[0], sep='\t', dtype=str)
    if 'gene' not in df.columns:
        gene_col = next((c for c in df.columns if c.endswith('_gene')), None)
        if gene_col:
            df.rename(columns={gene_col: 'gene'}, inplace=True)

    needed = ['gene', 'start', 'end', 'annotation_description', 'annotation_accessions', 'marker']
    for col in needed:
        if col not in df.columns:
            return []

    df['start'] = df['start'].astype(int)
    df['end'] = df['end'].astype(int)
    df['contig'] = df['gene'].apply(lambda gid: infer_contig(gid, acc))
    df.sort_values(['contig', 'start'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df['annotation_description'] = df['annotation_description'].fillna('')
    df['is_anchor'] = df['annotation_description'].str.contains(LYSIS_PAT, regex=True, na=False)

    win = 2 if mode == 'mini' else 15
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
                win_start = int(window_df['start'].min())
                win_end = int(window_df['end'].max())
                records.append({
                    'window_id':       f"{acc}_{contig}_{core}",
                    'contig':          contig,
                    'anchor_gene':     df.loc[core, 'gene'],
                    'anchor_desc':     df.loc[core, 'annotation_description'],
                    'anchor_pos':      int(df.loc[core, 'start']),
                    'orf_count':       len(window_df),
                    'window_length':   win_end - win_start,
                    'window_start':    win_start,
                    'window_end':      win_end,
                    'orf_ids':         ','.join(window_df['gene']),
                    'annotation_accessions': ','.join(window_df['annotation_accessions'].fillna('').tolist()),
                    'marker':          ','.join(window_df['marker'].fillna('').tolist()),
                })
                
    if records:
        df = pd.DataFrame(records)
        calc_fp = acc_dir / f"{acc}_calc_windows.tsv"
        df.to_csv(calc_fp, sep='\t', index=False)
        final_cols = [
            'window_id',
            'contig',
            'anchor_gene',
            'anchor_desc',
            'anchor_pos',
            'orf_count',
            'window_length',
            'window_start',
            'window_end',
        ]
        df_final = df[final_cols]
        return records
    return []

def main() -> None:
    parser = argparse.ArgumentParser(description='ARCA 提取基因功能邻域（ARchitectural Clustering of Adjacent genes Algorithm）')
    parser.add_argument('--input_root', required=True, help='annotate 根目录')
    parser.add_argument('--mode', choices=['mini', 'plus'], default='mini', help='窗口模式')
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 32, help='并行线程数')
    parser.add_argument('--output_dir', required=True, help='最终输出结果目录')
    args = parser.parse_args()

    args = parser.parse_args()
    root = Path(args.input_root)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    acc_dirs = [d for d in root.iterdir() if d.is_dir()]
    if not acc_dirs:
        return

    all_records = []
    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(process_accession, d, args.mode): d.name for d in acc_dirs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc='提取窗口', unit='样本', ncols=80):
            acc = futures[fut]
            recs = fut.result()
            assert isinstance(recs, (list, tuple)), f"{acc} 文件类型异常: {type(recs)}"
            if recs:
                for idx, rec in enumerate(recs, start=1):
                    rec['window_id'] = f"{acc}_{idx}"
            all_records.extend(recs)

    if not all_records:
        print("未提取到任何窗口")
        return

    df = pd.DataFrame(all_records)

    calc_fp = outdir / 'calc_windows.tsv'
    df.to_csv(calc_fp, sep='\t', index=False)

    cols = [
        'window_id','contig','anchor_gene','anchor_desc',
        'anchor_pos','orf_count','window_length','window_start','window_end'
    ]
    df[cols].to_csv(outdir / 'windows.tsv', sep='\t', index=False)
    print(f"已输出 windows.tsv 和 calc_windows.tsv 到 {outdir}")

if __name__ == '__main__':
    main()
