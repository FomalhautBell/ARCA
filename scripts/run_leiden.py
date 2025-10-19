#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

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


def compute_threshold(weights: np.ndarray, top_fraction: float) -> float:
    weights = np.asarray(weights, dtype=np.float32)
    total = weights.size
    if top_fraction <= 0.0 or total == 0:
        return 0.0
    positive = weights[weights > 0.0]
    if positive.size == 0:
        return 0.0
    keep = max(1, int(math.ceil(total * top_fraction)))
    keep = min(keep, positive.size)
    idx = positive.size - keep
    partitioned = np.partition(positive, idx)
    return float(partitioned[idx])


def load_edges(edge_file: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    file_size = edge_file.stat().st_size
    with edge_file.open('rb') as fh:
        header = fh.readline()

    if header.startswith(b'#binary'):
        header_str = header.decode('utf-8').strip()
        meta: Dict[str, str] = {}
        for part in header_str.split('\t'):
            if '=' in part:
                key, value = part.split('=', 1)
                meta[key] = value
        count = int(meta.get('count', '-1'))
        if count < 0:
            payload_bytes = file_size - len(header)
            if payload_bytes % 12 != 0:
                raise ValueError('二进制边表尺寸与记录长度不匹配 (12 字节/边)')
            count = payload_bytes // 12
        dtype = np.dtype([('src', '<u4'), ('dst', '<u4'), ('weight', '<f4')])
        data = np.memmap(edge_file, mode='r', offset=len(header), dtype=dtype, shape=(count,))
        return (
            np.asarray(data['src'], dtype=np.uint32),
            np.asarray(data['dst'], dtype=np.uint32),
            np.asarray(data['weight'], dtype=np.float32),
            'binary',
        )

    edges_df = pd.read_csv(edge_file, sep='\t')
    required_cols = {'src', 'dst', 'weight'}
    if not required_cols.issubset(edges_df.columns):
        missing = required_cols.difference(edges_df.columns)
        raise ValueError(f"缺少边表必要列: {missing}")
    return (
        edges_df['src'].to_numpy(dtype=np.uint32, copy=False),
        edges_df['dst'].to_numpy(dtype=np.uint32, copy=False),
        edges_df['weight'].to_numpy(dtype=np.float32, copy=False),
        'text',
    )


def main():
    args = parse_args()
    edge_file = Path(args.edge_file)
    if not edge_file.exists():
        raise FileNotFoundError(f"找不到边权 TSV: {edge_file}")

    src_arr, dst_arr, weight_arr, edge_format = load_edges(edge_file)
    print(f"边表格式: {edge_format}")

    weight_threshold = compute_threshold(weight_arr, args.threshold)
    print(f"保留边权阈值: {weight_threshold:.6f}")
    if weight_threshold > 0.0:
        mask = weight_arr >= weight_threshold
    else:
        mask = np.ones_like(weight_arr, dtype=bool)

    filtered_src = np.ascontiguousarray(src_arr[mask], dtype=np.int32)
    filtered_dst = np.ascontiguousarray(dst_arr[mask], dtype=np.int32)
    filtered_weight = np.ascontiguousarray(weight_arr[mask], dtype=np.float32)

    index_path = edge_file.parent / 'window_index.tsv'
    if not index_path.exists():
        raise FileNotFoundError(f"找不到窗口索引文件: {index_path}")
    index_df = pd.read_csv(index_path, sep='\t', dtype={'index': int, 'window_id': str})
    index_df = index_df.sort_values('index')
    window_ids: List[str] = index_df['window_id'].tolist()

    g = ig.Graph()
    g.add_vertices(len(window_ids))
    g.vs['name'] = window_ids
    kept_edges = int(filtered_weight.shape[0])

    if kept_edges:
        with tqdm(total=kept_edges, desc='加载边表', unit='条', ncols=80) as pbar:
            chunk_size = 100000
            for start in range(0, kept_edges, chunk_size):
                stop = min(kept_edges, start + chunk_size)
                chunk_src = filtered_src[start:stop]
                chunk_dst = filtered_dst[start:stop]
                edge_tuples = list(zip(chunk_src.tolist(), chunk_dst.tolist()))
                start_idx = g.ecount()
                g.add_edges(edge_tuples)
                weights_chunk = filtered_weight[start:stop].astype(float).tolist()
                g.es[start_idx:start_idx + len(edge_tuples)]['weight'] = weights_chunk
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
    if windows_path.exists():
        win_df = pd.read_csv(windows_path, sep='\t', dtype=str)
        win_ids = win_df['window_id'].tolist()
    else:
        print(f"未找到 {windows_path}，改用 window_index.tsv 中的窗口顺序")
        win_ids = window_ids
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
