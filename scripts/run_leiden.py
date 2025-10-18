#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
from pathlib import Path
from typing import Dict, List

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description='Leiden-CPM 聚类')
    p.add_argument('--edge_file', required=True,
                   help='calc_weights.py 生成的边权 TSV 路径')
    p.add_argument('-g', '--gamma', type=float, default=1.3,
                   help='CPM 分辨率参数 γ (默认 1.3)')
    p.add_argument('-t', '--threshold', type=float, default=0.05,
                   help='保留边权排名前百分位 (默认 0.05)')
    p.add_argument('-o', '--out_prefix', required=True,
                   help='输出文件前缀，生成 {prefix}_clusters.tsv 和 {prefix}_stats.txt')
    return p.parse_args()

def compute_threshold(weights: pd.Series, top_fraction: float) -> float:
    total = weights.shape[0]
    if top_fraction <= 0.0 or total == 0:
        return 0.0
    keep = max(1, int(math.ceil(total * top_fraction)))
    positive = weights[weights > 0.0]
    if positive.empty:
        return 0.0
    top_values = positive.nlargest(keep)
    return float(top_values.iloc[-1]) if not top_values.empty else 0.0


def main():
    args = parse_args()
    edge_file = Path(args.edge_file)
    if not edge_file.exists():
        raise FileNotFoundError(f"找不到边权 TSV: {edge_file}")

    edges_df = pd.read_csv(edge_file, sep='\t')
    required_cols = {'src', 'dst', 'weight'}
    if not required_cols.issubset(edges_df.columns):
        missing = required_cols.difference(edges_df.columns)
        raise ValueError(f"缺少边表必要列: {missing}")

    weight_threshold = compute_threshold(edges_df['weight'], args.threshold)
    print(f"保留边权阈值: {weight_threshold:.6f}")
    if weight_threshold > 0.0:
        filtered_df = edges_df[edges_df['weight'] >= weight_threshold]
    else:
        filtered_df = edges_df.copy()

    filtered_df = filtered_df.astype({'src': np.int32, 'dst': np.int32, 'weight': np.float32})

    index_path = edge_file.parent / 'window_index.tsv'
    if not index_path.exists():
        raise FileNotFoundError(f"找不到窗口索引文件: {index_path}")
    index_df = pd.read_csv(index_path, sep='\t', dtype={'index': int, 'window_id': str})
    index_df = index_df.sort_values('index')
    window_ids: List[str] = index_df['window_id'].tolist()

    g = ig.Graph()
    g.add_vertices(len(window_ids))
    g.vs['name'] = window_ids
    kept_edges = int(filtered_df.shape[0])

    if kept_edges:
        with tqdm(total=kept_edges, desc='加载边表', unit='条', ncols=80) as pbar:
            for start in range(0, kept_edges, 100000):
                stop = min(kept_edges, start + 100000)
                chunk = filtered_df.iloc[start:stop]
                edge_tuples = list(zip(chunk['src'].tolist(), chunk['dst'].tolist()))
                start_idx = g.ecount()
                g.add_edges(edge_tuples)
                g.es[start_idx:]['weight'] = chunk['weight'].tolist()
                pbar.update(stop - start)

    print(f"最终用于聚类的边数: {kept_edges}")
    print(f"开始 Leiden-CPM 聚类，γ={args.gamma} ...")
    partition = leidenalg.find_partition(
        g,
        leidenalg.CPMVertexPartition,
        weights='weight',
        resolution_parameter=args.gamma,
        seed=73
    )
    print(f"聚类完成: 模块数={len(partition)}")
    out_dir = Path(args.out_prefix).parent
    windows_path = out_dir / 'windows.tsv'
    win_df = pd.read_csv(windows_path, sep='\t', dtype=str)
    win_ids = win_df['window_id'].tolist()
    membership = partition.membership
    labels: Dict[str, int] = {window_ids[idx]: membership[idx] for idx in range(len(window_ids))}
    cluster_sizes = pd.Series(membership).value_counts()
    valid_clusters = set(cluster_sizes[cluster_sizes > 1].index.tolist())

    filtered_rows = [
        {'window_id': wid, 'cluster_id': labels[wid]}
        for wid in win_ids
        if wid in labels and labels[wid] in valid_clusters
    ]

    out_clusters = out_dir / 'windows_to_clusters.tsv'
    if filtered_rows:
        pd.DataFrame(filtered_rows).to_csv(out_clusters, sep='\t', index=False)
    else:
        pd.DataFrame(columns=['window_id', 'cluster_id']).to_csv(out_clusters, sep='\t', index=False)
    out_stats = Path(f"{args.out_prefix}_stats.txt")
    sizes = sorted((len(c) for c in partition), reverse=True)
    with out_stats.open('w') as fh:
        fh.write("Nodes\tEdges\tModules\n")
        fh.write(f"{g.vcount()}\t{g.ecount()}\t{len(partition)}\n")
        fh.write("Top20 module sizes:\n")
        fh.write(",".join(map(str, sizes[:20])) + "\n")


if __name__ == '__main__':
    main()
