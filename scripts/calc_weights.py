#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import heapq
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc
from tqdm import tqdm

release_dir = Path(__file__).resolve().parent.parent / 'calc_weights_rs' / 'target' / 'release'
if release_dir.exists():
    sys.path.insert(0, str(release_dir))

try:
    from calc_weights_rs import (
        init_windows as rust_init_windows,
        score_pair as rust_score_pair,
        score_pairs_for_indices as rust_score_pairs,
    )
except Exception:
    rust_score_pair = None
    rust_init_windows = None
    rust_score_pairs = None

UNM = 'UNMAPPED'

GLOBAL_WINS: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]] | None = None
USE_RUST = False


def _worker_initializer(
    wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]],
    use_rust_flag: bool,
) -> None:
    global GLOBAL_WINS, USE_RUST
    GLOBAL_WINS = wins
    USE_RUST = use_rust_flag


def _prepare_rust_payload(
    wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]]
) -> Tuple[List[List[List[str]]], List[List[int]]]:
    tags_payload: List[List[List[str]]] = []
    pos_payload: List[List[int]] = []
    for genes, tag_map, pos_map in wins:
        tags_payload.append([list(tag_map[g]) for g in genes])
        pos_payload.append([pos_map[g] for g in genes])
    return tags_payload, pos_payload


class BloomDeduper:
    def __init__(self, expected_items: int, error_rate: float = 1e-3) -> None:
        if expected_items <= 0:
            expected_items = 1
        if error_rate <= 0 or error_rate >= 1:
            error_rate = 1e-3
        m = int(-expected_items * math.log(error_rate) / (math.log(2) ** 2))
        m = max(m, 8)
        self.size = m
        self.bits = bytearray((self.size + 7) // 8)
        k = int(round((self.size / expected_items) * math.log(2)))
        self.hash_count = max(k, 1)
        # Use different odd constants as salts to decorrelate hashes
        self._salts = [0x9E3779B97F4A7C15 * (i + 1) for i in range(self.hash_count)]

    def _hashes(self, item: Tuple[int, int]) -> List[int]:
        base = hash(item) & 0xFFFFFFFFFFFFFFFF
        return [((base ^ salt) % self.size) for salt in self._salts]

    def _add(self, item: Tuple[int, int]) -> bool:
        seen = True
        for h in self._hashes(item):
            byte_idx, bit_idx = divmod(h, 8)
            mask = 1 << bit_idx
            if not self.bits[byte_idx] & mask:
                seen = False
                self.bits[byte_idx] |= mask
            else:
                # bit already set, still ensure mask applied
                self.bits[byte_idx] |= mask
        return not seen

    def filter_new(self, src_arr: np.ndarray, dst_arr: np.ndarray) -> np.ndarray:
        keep = np.zeros(src_arr.size, dtype=bool)
        if src_arr.size == 0:
            return keep
        for idx, (s, d) in enumerate(zip(src_arr.tolist(), dst_arr.tolist())):
            if self._add((int(s), int(d))):
                keep[idx] = True
        return keep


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

def build_tag_index(wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]]) -> Dict[str, Set[int]]:
    tag_to_windows: Dict[str, Set[int]] = defaultdict(set)
    for idx, (_, tag_map, _) in enumerate(wins):
        tags = set()
        for tag_set in tag_map.values():
            tags.update(t for t in tag_set if t != UNM)
        for tag in tags:
            tag_to_windows[tag].add(idx)
    return tag_to_windows

def worker(indices: List[int], gamma, beta, mode, alpha, nu):
    if USE_RUST and rust_score_pairs:
        edges = rust_score_pairs(indices, gamma, beta, mode, alpha, nu)
        return [(int(i), int(j), float(w)) for i, j, w in edges if w > 0]

    if GLOBAL_WINS is None:
        raise RuntimeError('全局 wins 尚未初始化')

    wins = GLOBAL_WINS
    assert wins is not None
    local_results: List[Tuple[int, int, float]] = []
    for idx, i in enumerate(indices):
        for j in indices[idx + 1:]:
            if rust_score_pair:
                genes_i, tags_i, pos_i = wins[i]
                genes_j, tags_j, pos_j = wins[j]
                tags_i_list = [list(tags_i[g]) for g in genes_i]
                pos_i_list = [pos_i[g] for g in genes_i]
                tags_j_list = [list(tags_j[g]) for g in genes_j]
                pos_j_list = [pos_j[g] for g in genes_j]
                try:
                    score = rust_score_pair(
                        tags_i_list,
                        pos_i_list,
                        tags_j_list,
                        pos_j_list,
                        gamma,
                        beta,
                        mode,
                        alpha,
                        nu,
                    )
                except Exception:
                    score = s_strict(wins[i], wins[j], gamma, beta, mode, alpha, nu)
            else:
                score = s_strict(wins[i], wins[j], gamma, beta, mode, alpha, nu)
            if score > 0:
                local_results.append((i, j, float(score)))
    return local_results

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

    tag_index = build_tag_index(wins)
    use_rust = bool(rust_score_pairs) and bool(rust_init_windows)
    if use_rust:
        tags_payload, pos_payload = _prepare_rust_payload(wins)
        try:
            rust_init_windows(tags_payload, pos_payload)
        except Exception as exc:
            print(f"Rust 初始化窗口失败，回退到 Python 实现: {exc}")
            use_rust = False

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    store, src_ds, dst_ds, weight_ds = _create_store(out, args.chunksize, window_ids)

    unique_vertices: Set[int] = set()
    total_edges = 0
    top_heap: List[float] = []
    bottom_heap: List[float] = []
    tag_progress = tqdm(tag_index.items(), desc='遍历标签', unit='标签', ncols=80)
    task_progress = tqdm(desc='已完成任务', unit='任务', ncols=80)

    deduper = BloomDeduper(expected_items=max(n * 50, 1))

    def process_result(result: List[Tuple[int, int, float]]) -> None:
        nonlocal total_edges
        if not result:
            return
        src_idx = np.fromiter((edge[0] for edge in result), dtype=np.int32)
        dst_idx = np.fromiter((edge[1] for edge in result), dtype=np.int32)
        weight_arr = np.fromiter((edge[2] for edge in result), dtype=np.float32)
        keep_mask = deduper.filter_new(src_idx, dst_idx)
        if keep_mask.any():
            src_idx = src_idx[keep_mask]
            dst_idx = dst_idx[keep_mask]
            weight_arr = weight_arr[keep_mask]
        else:
            return
        _append(src_ds, src_idx)
        _append(dst_ds, dst_idx)
        _append(weight_ds, weight_arr)
        unique_vertices.update(src_idx.tolist())
        unique_vertices.update(dst_idx.tolist())
        total_edges += int(len(weight_arr))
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
        task_progress.update(1)

    try:
        global GLOBAL_WINS, USE_RUST
        GLOBAL_WINS = wins
        USE_RUST = use_rust
        with ThreadPoolExecutor(
            max_workers=args.threads,
            initializer=_worker_initializer,
            initargs=(wins, use_rust),
        ) as pool:
            futures = set()

            def submit_indices(indices: List[int]) -> None:
                future = pool.submit(
                    worker,
                    indices,
                    args.gamma,
                    args.beta,
                    args.mode,
                    args.alpha,
                    args.nu,
                )
                futures.add(future)

            for tag, win_ids in tag_progress:
                ids = sorted(win_ids)
                if len(ids) < 2:
                    continue
                submit_indices(ids)
                if len(futures) >= max(args.threads * 4, 1):
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for fut in done:
                        process_result(fut.result())

            if futures:
                done, _ = wait(futures)
                for fut in done:
                    process_result(fut.result())
    finally:
        tag_progress.close()
        task_progress.close()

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