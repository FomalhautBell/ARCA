#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import heapq
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import zarr
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description='Leiden-CPM 聚类')
    p.add_argument('--edge_file', required=True,
                   help='输入边表 TSV 文件，三列: src  dst  weight')
    p.add_argument('--edge_store', required=True,
                   help='calc_weights.py 生成的稀疏边权 Zarr 路径')
    p.add_argument('-g', '--gamma', type=float, default=1.3,
                   help='CPM 分辨率参数 γ (默认 1.3)')
    p.add_argument('-t', '--threshold', type=float, default=0.05,
                   help='保留边权排名前百分位 (默认 0.05)')
    p.add_argument('-c', '--chunksize', type=int, default=200000,
                   help='读取 Zarr 边权时的块大小 (默认 200000)')
    p.add_argument('-o', '--out_prefix', required=True,
                   help='输出文件前缀，生成 {prefix}_clusters.tsv 和 {prefix}_stats.txt')
    return p.parse_args()

def compute_threshold(weight_ds: zarr.Array, top_fraction: float, chunk: int) -> float:
    total = weight_ds.shape[0]
    if top_fraction <= 0.0 or total == 0:
        return 0.0
    keep = max(1, int(math.ceil(total * top_fraction)))
    heap: List[float] = []
    for start in range(0, total, chunk):
        stop = min(total, start + chunk)
        chunk_weights = weight_ds[start:stop]
        for val in chunk_weights:
            value = float(val)
            if value <= 0:
                continue
            if len(heap) < keep:
                heapq.heappush(heap, value)
            elif value > heap[0]:
                heapq.heapreplace(heap, value)
    return heap[0] if heap else 0.0


def iter_edges(group: zarr.Group, weight_threshold: float, chunk: int) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    src_ds = group['src']
    dst_ds = group['dst']
    weight_ds = group['weight']
    total = src_ds.shape[0]
    with tqdm(total=total, desc='读取并过滤边', unit='条', ncols=80) as pbar:
        for start in range(0, total, chunk):
            stop = min(total, start + chunk)
            src = src_ds[start:stop]
            dst = dst_ds[start:stop]
            weight = weight_ds[start:stop]
            pbar.update(stop - start)
            if weight_threshold > 0.0:
                mask = weight >= weight_threshold
                if not np.any(mask):
                    continue
                src = src[mask]
                dst = dst[mask]
                weight = weight[mask]
            if len(weight) == 0:
                continue
            yield src.astype(np.int32), dst.astype(np.int32), weight.astype(np.float32)


def main():
    args = parse_args()
    edge_store = Path(args.edge_store)
    if not edge_store.exists():
        raise FileNotFoundError(f"找不到边权 Zarr 路径: {edge_store}")
    group = zarr.open_group(edge_store, mode='r')
    window_ids = group['window_ids'][:].tolist()
    weight_threshold = compute_threshold(group['weight'], args.threshold, args.chunksize)
    print(f"保留边权阈值: {weight_threshold:.6f}")
    g = ig.Graph()
    g.add_vertices(len(window_ids))
    g.vs['name'] = window_ids
    kept_edges = 0
    for src_chunk, dst_chunk, weight_chunk in iter_edges(group, weight_threshold, args.chunksize):
        edge_tuples = list(zip(src_chunk.tolist(), dst_chunk.tolist()))
        if not edge_tuples:
            continue
        start_idx = g.ecount()
        g.add_edges(edge_tuples)
        g.es[start_idx:]['weight'] = weight_chunk.tolist()
        kept_edges += len(edge_tuples)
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
    cluster_ids = [labels.get(wid, 'NA') for wid in win_ids]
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