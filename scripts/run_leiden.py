#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List
import pandas as pd
import igraph as ig
import leidenalg
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description='Leiden-CPM 聚类')
    p.add_argument('--edge_file', required=True,
                   help='输入边表 TSV 文件，三列: src  dst  weight')
    p.add_argument('-g', '--gamma', type=float, default=1.3,
                   help='CPM 分辨率参数 γ (默认 1.3)')
    p.add_argument('-t', '--threshold', type=float, default=0.15,
                   help='保留权重排名前百分位 (默认 0.15)')
    p.add_argument('-c', '--chunksize', type=int, default=100000,
                   help='读取边表时的块大小 (行数, 默认 100000)')
    p.add_argument('-o', '--out_prefix', required=True,
                   help='输出文件前缀，生成 {prefix}_clusters.tsv 和 {prefix}_stats.txt')
    p.add_argument('--threads', type=int, default=os.cpu_count(),
                   help='并行加载块时的线程数 (默认 CPU 核数)')
    return p.parse_args()

def load_edges(edge_file: Path, weight_threshold: float, chunksize: int):
    with open(edge_file) as fh:
        total_lines = sum(1 for _ in fh) - 1
    reader = pd.read_csv(
        edge_file,
        sep='\t',
        header=0,
        usecols=['src', 'dst', 'weight'],
        dtype={'src': str, 'dst': str, 'weight': float},
        chunksize=chunksize,
    )
    srcs: List[str] = []
    dsts: List[str] = []
    wgts: List[float] = []
    pbar = tqdm(total=total_lines, desc='读取并过滤边', unit='行', ncols=80)
    for df in reader:
        if weight_threshold > 0.0:
            df = df[df['weight'] >= weight_threshold]
        srcs.extend(df['src'].tolist())
        dsts.extend(df['dst'].tolist())
        wgts.extend(df['weight'].tolist())
        pbar.update(len(df))
    pbar.close()
    return srcs, dsts, wgts


def main():
    args = parse_args()
    edge_path = Path(args.edge_file)
    if not edge_path.exists():
        raise FileNotFoundError(f"找不到边表文件: {edge_path}")
    weight_thresh = 0.0
    if args.threshold > 0.0:
        weight_df = pd.read_csv(edge_path, sep='\t', usecols=['weight'])
        weight_thresh = weight_df['weight'].quantile(1 - args.threshold)
        del weight_df
    srcs, dsts, wgts = load_edges(edge_path, weight_thresh, args.chunksize)
    verts = sorted(set(srcs + dsts))
    g = ig.Graph()
    g.add_vertices(verts)
    edge_tuples = list(zip(srcs, dsts))
    g.add_edges(edge_tuples)
    g.es['weight'] = wgts
    print(f"开始 Leiden-CPM 聚类，γ={args.gamma} ...")
    partition = leidenalg.find_partition(
        g,
        leidenalg.CPMVertexPartition,
        weights='weight',
        resolution_parameter=args.gamma,
        seed=42
    )
    print(f"聚类完成: 模块数={len(partition)}")
    out_dir = Path(args.out_prefix).parent
    windows_path = out_dir / 'windows.tsv'
    win_df = pd.read_csv(windows_path, sep='\t', dtype=str)
    win_ids = win_df['window_id'].tolist()
    labels: Dict[str, int] = {}
    for cid, comm in enumerate(partition):
        for v in comm:
            labels[g.vs[v]['name']] = cid
    cluster_ids = [ labels.get(wid, 'NA') for wid in win_ids ]
    out_clusters = out_dir / 'windows_to_clusters.tsv'
    pd.DataFrame({
        'window_id': win_ids,
        'cluster_id': cluster_ids
    }).to_csv(out_clusters, sep='\t', index=False)
    out_stats = Path(f"{args.out_prefix}_stats.txt")
    sizes = sorted((len(c) for c in partition), reverse=True)
    with out_stats.open('w') as fh:
        fh.write("Nodes\tEdges\tModules\n")
        fh.write(f"{g.vcount()}\t{g.ecount()}\t{len(partition)}\n")
        fh.write("Top20 module sizes:\n")
        fh.write(",".join(map(str, sizes[:20])) + "\n")

if __name__ == '__main__':
    main()