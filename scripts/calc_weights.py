#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import heapq
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations, islice
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc
import pandas as pd
from tqdm import tqdm

release_dir = Path(__file__).resolve().parent.parent / 'calc_weights_rs' / 'target' / 'release'
if release_dir.exists():
    sys.path.insert(0, str(release_dir))

try:
    from calc_weights_rs import score_pair as rust_score_pair
except Exception:
    rust_score_pair = None

UNM = 'UNMAPPED'

def tags_overlap(tags_i: Set[str], tags_j: Set[str], alpha: float) -> float:
    common = tags_i & tags_j
    if any(tag != UNM for tag in common):
        return 1.0
    if UNM in tags_i and UNM in tags_j:
        return alpha
    return 0.0

def lambda_d(dist: int, mode: str, nu: float) -> float:
    if mode == 'mini':
        return 1.0 if dist <= 5 else 0.0
    if dist <= 6:
        return 1.0
    if dist <= 15:
        return math.exp(-(dist - 6) / nu)
    return 0.0

def s_strict(win_i, win_j, gamma: float, beta: float, mode: str, alpha: float, nu: float) -> float:
    genes_i, tags_i, pos_i = win_i
    genes_j, tags_j, pos_j = win_j
    overlap = [
        (gi, gj)
        for gi in genes_i for gj in genes_j
        if tags_overlap(tags_i[gi], tags_j[gj], alpha) > 0
    ]
    if not overlap:
        return 0.0
    num = sum(
        tags_overlap(tags_i[gi], tags_j[gj], alpha) *
        lambda_d(abs(pos_i[gi] - pos_j[gj]), mode, nu)
        for gi, gj in overlap
    )
    omega = num / len(overlap)
    cov = len(overlap) / math.sqrt(len(genes_i) * len(genes_j))
    sum_pos = sum(abs(pos_i[gi] - pos_j[gj]) for gi, gj in overlap)
    pi = math.exp(- sum_pos / (beta * len(overlap)))
    return (omega ** gamma) * (cov ** ((1 - gamma) / 2)) * (pi ** ((1 - gamma) / 2))

def load_all_windows(tsv_path: Path) -> Tuple[List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]], List[str]]:
    if not tsv_path.exists():
        raise FileNotFoundError(f"找不到 {tsv_path}")
    df = pd.read_csv(tsv_path, sep='\t', dtype=str)
    windows, window_ids = [], []
    for _, row in df.iterrows():
        window_ids.append(row['window_id'])
        genes     = row['orf_ids'].split(',')
        acc_list  = row['annotation_accessions'].split(',')
        mark_list = row['marker'].split(',')
        tag_map: Dict[str, Set[str]] = {}
        for g, acc_tag, mark_tag in zip(genes, acc_list, mark_list):
            tags = {t for t in (acc_tag, mark_tag) if t}
            if not tags:
                tags = {UNM}
            tag_map[g] = tags
        pos_map = {g: i for i, g in enumerate(genes)}
        windows.append((genes, tag_map, pos_map))
    return windows, window_ids

def build_inverted_pairs(wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]]) -> Set[Tuple[int, int]]:
    """Generate candidate window pairs using an inverted index excluding UNMAPPED."""
    tag_to_windows: Dict[str, Set[int]] = {}
    for idx, (_, tag_map, _) in enumerate(wins):
        tags = set()
        for tag_set in tag_map.values():
            tags.update(t for t in tag_set if t != UNM)
        for tag in tags:
            tag_to_windows.setdefault(tag, set()).add(idx)

    pairs: Set[Tuple[int, int]] = set()
    for win_ids in tag_to_windows.values():
        ids = sorted(win_ids)
        pairs.update(combinations(ids, 2))
    return pairs

def batched(iterable, batch_size: int):
    it = iter(iterable)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch

def worker(chunk: List[Tuple[int,int]], wins, gamma, beta, mode, alpha, nu):
    local_edges = []
    local_weights = []
    for i, j in chunk:
        if rust_score_pair:
            genes_i, tags_i, pos_i = wins[i]
            genes_j, tags_j, pos_j = wins[j]
            tags_i_list = [list(tags_i[g]) for g in genes_i]
            pos_i_list = [pos_i[g] for g in genes_i]
            tags_j_list = [list(tags_j[g]) for g in genes_j]
            pos_j_list = [pos_j[g] for g in genes_j]
            try:
                score = rust_score_pair(tags_i_list, pos_i_list, tags_j_list, pos_j_list, gamma, beta, mode, alpha, nu,)
            except Exception:
                score = s_strict(wins[i], wins[j], gamma, beta, mode, alpha, nu)
        else:
            score = s_strict(wins[i], wins[j], gamma, beta, mode, alpha, nu)
        if score > 0:
            local_edges.append((i, j))
            local_weights.append(score)
    return local_edges, local_weights

def _create_store(out_path: Path, chunk_size: int, window_ids: Sequence[str]) -> Tuple[zarr.Group, zarr.Array, zarr.Array, zarr.Array]:
    compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.BITSHUFFLE)
    group = zarr.open_group(out_path, mode='w')
    group.attrs['format'] = 'FGN-edge-store'
    group.attrs['directed'] = False
    group.attrs['dtype'] = 'float32'
    group.attrs['chunksize'] = chunk_size
    src_ds = group.create_dataset(
        'src',
        shape=(0,),
        chunks=(chunk_size,),
        dtype='i4',
        compressor=compressor,
    )
    dst_ds = group.create_dataset(
        'dst',
        shape=(0,),
        chunks=(chunk_size,),
        dtype='i4',
        compressor=compressor,
    )
    weight_ds = group.create_dataset(
        'weight',
        shape=(0,),
        chunks=(chunk_size,),
        dtype='f4',
        compressor=compressor,
    )
    max_len = max((len(wid) for wid in window_ids), default=1)
    group.create_dataset(
        'window_ids',
        data=np.asarray(window_ids, dtype=f'U{max_len}'),
        compressor=compressor,
    )
    return group, src_ds, dst_ds, weight_ds


def _append(ds: zarr.Array, values: np.ndarray) -> None:
    if not len(values):
        return
    old_size = ds.shape[0]
    ds.resize(old_size + len(values))
    ds[old_size:old_size + len(values)] = values


def main():
    parser = argparse.ArgumentParser(description='FGN 边权计算')
    parser.add_argument('--input_root', required=True, help='annotate 根目录')
    parser.add_argument('--mode', choices=['mini','plus'], default='mini')
    parser.add_argument('--windows_file', required=True, help='calc_windows.tsv 路径')
    parser.add_argument('--gamma', type=float, default=0.7)
    parser.add_argument('--beta', type=float, default=6)
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    parser.add_argument('--alpha', type=float, default=0.07)
    parser.add_argument('--nu', type=float, default=3)
    parser.add_argument('--chunksize', type=int, default=15000, help='并行任务块大小')
    parser.add_argument('--output', required=True, help='输出 edges.tsv')
    args = parser.parse_args()

    wins, window_ids = load_all_windows(Path(args.windows_file))
    n = len(wins)
    print(f"窗口总数: {n}")

    pair_set = build_inverted_pairs(wins)
    pairs_iter = sorted(pair_set)
    total_pairs = len(pairs_iter)
    total_chunks = math.ceil(total_pairs / args.chunksize)

    def batched(it, size):
        it = iter(it)
        while True:
            block = list(islice(it, size))
            if not block:
                break
            yield block

    chunks = batched(pairs_iter, args.chunksize)
    worker_fn = partial(worker, wins=wins, gamma=args.gamma, beta=args.beta, mode=args.mode, alpha=args.alpha, nu=args.nu,)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    store, src_ds, dst_ds, weight_ds = _create_store(out, args.chunksize, window_ids)

    unique_vertices: Set[int] = set()
    total_edges = 0
    top_heap: List[float] = []
    bottom_heap: List[float] = []

    with ProcessPoolExecutor(max_workers=args.threads) as pool:
        for edges_chunk, weights_chunk in tqdm(
            pool.map(worker_fn, chunks),
            total=total_chunks,
            desc='计算边权',
            unit='块',
        ):
            if not edges_chunk:
                continue
            src_idx = np.fromiter((i for i, _ in edges_chunk), dtype=np.int32)
            dst_idx = np.fromiter((j for _, j in edges_chunk), dtype=np.int32)
            weight_arr = np.asarray(weights_chunk, dtype=np.float32)
            _append(src_ds, src_idx)
            _append(dst_ds, dst_idx)
            _append(weight_ds, weight_arr)
            unique_vertices.update(src_idx.tolist())
            unique_vertices.update(dst_idx.tolist())
            total_edges += len(weights_chunk)
            for w in weight_arr:
                if w <= 0:
                    continue
                if len(top_heap) < 5:
                    heapq.heappush(top_heap, float(w))
                else:
                    if w > top_heap[0]:
                        heapq.heapreplace(top_heap, float(w))
                if len(bottom_heap) < 5:
                    heapq.heappush(bottom_heap, -float(w))
                else:
                    if -float(w) > bottom_heap[0]:
                        heapq.heapreplace(bottom_heap, -float(w))

    index_path = out.parent / 'window_index.tsv'
    with index_path.open('w') as idx_fh:
        idx_fh.write('index\twindow_id\n')
        for idx, wid in enumerate(window_ids):
            idx_fh.write(f"{idx}\t{wid}\n")

    metadata = {
        'nodes': len(window_ids),
        'edges': int(total_edges),
        'unique_vertices': len(unique_vertices),
    }
    store.attrs['metadata'] = metadata
    print(f"边权稀疏矩阵已写出: {out}")
    print(f"唯一节点数: {metadata['unique_vertices']}")
    print(f"总边数: {metadata['edges']}")
    if top_heap:
        top5 = sorted(top_heap, reverse=True)
        bottom5 = sorted((-x for x in bottom_heap))
        print("最大边权 Top 5:", [round(x, 6) for x in top5])
        print("最小非零边权 Bottom 5:", [round(x, 6) for x in bottom5])
    else:
        print("无有效边权可展示")

if __name__ == '__main__':
    main()