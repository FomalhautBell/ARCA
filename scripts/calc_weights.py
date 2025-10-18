#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import heapq
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

release_dir = Path(__file__).resolve().parent.parent / 'calc_weights_rs' / 'target' / 'release'
if release_dir.exists():
    sys.path.insert(0, str(release_dir))


def _load_rust_extension() -> Tuple[Optional[ModuleType], Dict[str, str]]:
    load_info: Dict[str, str] = {}
    try:
        module = importlib.import_module('calc_weights_rs')
        load_info['strategy'] = 'standard'
        return module, load_info
    except Exception as exc:
        load_info['standard_error'] = str(exc)

    if not release_dir.exists():
        load_info['fallback'] = 'release_dir_missing'
        return None, load_info

    candidates = sorted(
        (
            path
            for path in release_dir.glob('*calc_weights_rs*')
            if path.suffix.lower() in {'.so', '.pyd', '.dll', '.dylib'}
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for candidate in candidates:
        try:
            spec = importlib.util.spec_from_file_location(
                'calc_weights_rs',
                candidate,
                loader=importlib.machinery.ExtensionFileLoader('calc_weights_rs', str(candidate)),
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules['calc_weights_rs'] = module
                spec.loader.exec_module(module)
                load_info['strategy'] = 'fallback'
                load_info['path'] = str(candidate)
                return module, load_info
        except Exception as exc:
            load_info['fallback_error'] = str(exc)
    return None, load_info


rust_module, rust_load_info = _load_rust_extension()

if rust_module:
    rust_init_windows = getattr(rust_module, 'init_windows', None)
    rust_score_pair = getattr(rust_module, 'score_pair', None)
    rust_score_pairs_batch = getattr(rust_module, 'score_pairs_batch', None)
    rust_generate_candidates = getattr(rust_module, 'generate_candidate_upper_bounds', None)
    rust_lazy_topk_for_node = getattr(rust_module, 'lazy_topk_for_node', None)
    rust_write_edges_binary = getattr(rust_module, 'write_edges_binary', None)
else:
    rust_init_windows = None
    rust_score_pair = None
    rust_score_pairs_batch = None
    rust_generate_candidates = None
    rust_lazy_topk_for_node = None
    rust_write_edges_binary = None

rust_module_path = getattr(rust_module, '__file__', None) if rust_module else None
rust_status = {
    'module': rust_module_path or '未加载',
    'score_pair': bool(rust_score_pair),
    'init_windows': bool(rust_init_windows),
    'score_pairs_batch': bool(rust_score_pairs_batch),
    'generate_candidates': bool(rust_generate_candidates),
    'lazy_topk_for_node': bool(rust_lazy_topk_for_node),
    'write_edges_binary': bool(rust_write_edges_binary),
    **rust_load_info,
}
print(f"[calc_weights] Rust 扩展导入结果: {json.dumps(rust_status, ensure_ascii=False)}")

UNM = 'UNMAPPED'

GLOBAL_WINS: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]] | None = None
GLOBAL_TAG_COUNTS: List[Dict[str, int]] | None = None
GLOBAL_TAG_INDEX: Dict[str, Set[int]] | None = None
GLOBAL_TAG_IDF: Dict[str, float] | None = None
GLOBAL_TAG_LISTS: List[List[List[str]]] | None = None
GLOBAL_POS_LISTS: List[List[int]] | None = None
GLOBAL_WINDOW_LENGTHS: List[int] | None = None
USE_RUST = False


@dataclass(frozen=True)
class LazyEvalParams:
    gamma: float
    beta: float
    mode: str
    alpha: float
    nu: float
    batch_size: int
    k_min: int
    k_max: int
    coverage_tau: float
    knee_eta: float


def _worker_initializer(
    wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]],
    tag_counts: List[Dict[str, int]],
    tag_index: Dict[str, Set[int]],
    tag_idf: Dict[str, float],
    tag_lists: List[List[List[str]]],
    pos_lists: List[List[int]],
    window_lengths: List[int],
    use_rust_flag: bool,
) -> None:
    global GLOBAL_WINS, GLOBAL_TAG_COUNTS, GLOBAL_TAG_INDEX, GLOBAL_TAG_IDF
    global GLOBAL_TAG_LISTS, GLOBAL_POS_LISTS, GLOBAL_WINDOW_LENGTHS, USE_RUST
    GLOBAL_WINS = wins
    GLOBAL_TAG_COUNTS = tag_counts
    GLOBAL_TAG_INDEX = tag_index
    GLOBAL_TAG_IDF = tag_idf
    GLOBAL_TAG_LISTS = tag_lists
    GLOBAL_POS_LISTS = pos_lists
    GLOBAL_WINDOW_LENGTHS = window_lengths
    USE_RUST = use_rust_flag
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

def prepare_window_helpers(
    wins: List[Tuple[List[str], Dict[str, Set[str]], Dict[str, int]]]
) -> Tuple[List[Dict[str, int]], List[List[List[str]]], List[List[int]], List[int]]:
    tag_counts: List[Dict[str, int]] = []
    tag_lists: List[List[List[str]]] = []
    pos_lists: List[List[int]] = []
    lengths: List[int] = []
    for genes, tag_map, pos_map in wins:
        counter: Counter[str] = Counter()
        tags_payload: List[List[str]] = []
        pos_payload: List[int] = []
        for g in genes:
            tag_set = tag_map[g]
            tags_payload.append(list(tag_set))
            pos_payload.append(pos_map[g])
            for tag in tag_set:
                counter[tag] += 1
        tag_counts.append(dict(counter))
        tag_lists.append(tags_payload)
        pos_lists.append(pos_payload)
        lengths.append(len(genes))
    return tag_counts, tag_lists, pos_lists, lengths


def build_tag_index(tag_counts: Sequence[Dict[str, int]]) -> Dict[str, Set[int]]:
    tag_to_windows: Dict[str, Set[int]] = defaultdict(set)
    for idx, counts in enumerate(tag_counts):
        for tag in counts:
            if tag == UNM:
                continue
            tag_to_windows[tag].add(idx)
    return tag_to_windows


def compute_tag_idf(tag_index: Dict[str, Set[int]]) -> Dict[str, float]:
    idf: Dict[str, float] = {}
    for tag, indices in tag_index.items():
        freq = max(len(indices), 1)
        idf[tag] = 1.0 / (1.0 + math.log1p(freq))
    return idf


def _candidate_tags(counts: Dict[str, int]) -> Iterable[str]:
    if GLOBAL_TAG_IDF is None:
        return counts.keys()
    return sorted(
        counts.keys(),
        key=lambda tag: (-GLOBAL_TAG_IDF.get(tag, 0.0), tag),
    )


def chunked_indices(indices: Sequence[int], size: int) -> Iterable[List[int]]:
    if size <= 0:
        size = 1
    total = len(indices)
    for start in range(0, total, size):
        yield list(indices[start : start + size])


def _write_edges_binary_python(
    path: Path,
    src: np.ndarray,
    dst: np.ndarray,
    weight: np.ndarray,
    chunk_size: int = 5_000_000,
) -> None:
    header = (
        f"#binary\tlittle_endian\tuint32\tuint32\tfloat32\tcount={src.shape[0]}\n"
    ).encode('utf-8')
    dtype = np.dtype([('src', '<u4'), ('dst', '<u4'), ('weight', '<f4')])
    with path.open('wb') as fh:
        fh.write(header)
        total = src.shape[0]
        for start in range(0, total, chunk_size):
            stop = min(total, start + chunk_size)
            block = np.empty(stop - start, dtype=dtype)
            block['src'] = src[start:stop].astype('<u4', copy=False)
            block['dst'] = dst[start:stop].astype('<u4', copy=False)
            block['weight'] = weight[start:stop].astype('<f4', copy=False)
            fh.write(block.tobytes())


def compute_upper_bounds(
    i: int,
    overlap_pairs: Dict[int, int],
    params: LazyEvalParams,
    limit: int | None = None,
) -> List[Tuple[int, float]]:
    if not overlap_pairs:
        return []
    if GLOBAL_WINDOW_LENGTHS is None:
        return []
    len_i = GLOBAL_WINDOW_LENGTHS[i]
    if len_i <= 0:
        return []
    sqrt_len_i = math.sqrt(len_i)
    exponent = (1.0 - params.gamma) / 2.0
    results: List[Tuple[int, float]] = []
    for j, overlap in overlap_pairs.items():
        if overlap <= 0:
            continue
        len_j = GLOBAL_WINDOW_LENGTHS[j]
        if len_j <= 0:
            continue
        if exponent <= 0:
            ub = 1.0
        else:
            cov_upper = overlap / (sqrt_len_i * math.sqrt(len_j))
            if cov_upper <= 0:
                continue
            ub = float(cov_upper ** exponent)
        if ub > 0:
            results.append((j, ub))
    if not results:
        return []
    if limit is not None and limit > 0 and len(results) > limit:
        results = heapq.nlargest(limit, results, key=lambda item: item[1])
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def generate_candidates(i: int, params: LazyEvalParams) -> List[Tuple[int, float]]:
    if (
        GLOBAL_TAG_INDEX is None
        or GLOBAL_TAG_COUNTS is None
        or GLOBAL_WINDOW_LENGTHS is None
    ):
        return []

    overlap_pairs: Dict[int, int] = {}
    counts_i = GLOBAL_TAG_COUNTS[i]
    candidate_limit = max(params.k_max * 10, params.batch_size * 5, 1024)
    tag_flush_interval = 32
    tag_sequence = list(_candidate_tags(counts_i))

    if rust_generate_candidates:
        try:
            return rust_generate_candidates(
                i,
                tag_sequence,
                params.gamma,
                candidate_limit,
                tag_flush_interval,
            )
        except Exception:
            pass

    processed_tags = 0

    def prune_candidates() -> None:
        nonlocal overlap_pairs
        if not overlap_pairs:
            return
        sorted_candidates = compute_upper_bounds(i, overlap_pairs, params, candidate_limit)
        if len(sorted_candidates) <= candidate_limit:
            return
        keep_indices = {idx for idx, _ in sorted_candidates[:candidate_limit]}
        overlap_pairs = {idx: overlap_pairs[idx] for idx in keep_indices}

    for tag in tag_sequence:
        posting = GLOBAL_TAG_INDEX.get(tag)
        if not posting:
            continue
        count_i = counts_i.get(tag, 0)
        if count_i <= 0:
            continue
        for j in posting:
            if j == i:
                continue
            counts_j = GLOBAL_TAG_COUNTS[j]
            overlap_pairs[j] = overlap_pairs.get(j, 0) + count_i * counts_j.get(tag, 0)
        processed_tags += 1
        if (
            processed_tags % tag_flush_interval == 0
            or len(overlap_pairs) > candidate_limit * 2
        ):
            prune_candidates()

    prune_candidates()
    return compute_upper_bounds(i, overlap_pairs, params)


def insert_topk(topk: List[Tuple[float, int]], entry: Tuple[int, float], k_max: int) -> None:
    score = entry[1]
    neighbor = entry[0]
    inserted = False
    for idx, (existing_score, existing_neighbor) in enumerate(topk):
        if neighbor == existing_neighbor:
            if score > existing_score:
                topk[idx] = (score, neighbor)
            inserted = True
            break
        if score > existing_score and not inserted:
            topk.insert(idx, (score, neighbor))
            inserted = True
            break
    if not inserted:
        topk.append((score, neighbor))
    topk.sort(key=lambda item: item[0], reverse=True)
    if len(topk) > k_max:
        del topk[k_max:]


def compute_score(i: int, j: int, params: LazyEvalParams) -> float:
    if GLOBAL_WINS is None:
        raise RuntimeError('全局 wins 尚未初始化')
    if rust_score_pair and GLOBAL_TAG_LISTS and GLOBAL_POS_LISTS:
        tags_i = GLOBAL_TAG_LISTS[i]
        pos_i = GLOBAL_POS_LISTS[i]
        tags_j = GLOBAL_TAG_LISTS[j]
        pos_j = GLOBAL_POS_LISTS[j]
        try:
            return float(
                rust_score_pair(
                    tags_i,
                    pos_i,
                    tags_j,
                    pos_j,
                    params.gamma,
                    params.beta,
                    params.mode,
                    params.alpha,
                    params.nu,
                )
            )
        except Exception:
            pass
    wins = GLOBAL_WINS
    assert wins is not None
    return float(s_strict(wins[i], wins[j], params.gamma, params.beta, params.mode, params.alpha, params.nu))


def should_stop(
    topk: List[Tuple[float, int]],
    evaluated_sum: float,
    remaining_ub_sum: float,
    params: LazyEvalParams,
) -> bool:
    if not topk:
        return False
    scores = [score for score, _ in topk]
    topk_sum = sum(scores)
    if topk_sum >= params.coverage_tau * (evaluated_sum + remaining_ub_sum):
        return True
    if len(scores) >= 2 and params.knee_eta > 0:
        for prev, curr in zip(scores, scores[1:]):
            if prev <= 0:
                continue
            if curr / prev < 1.0 - params.knee_eta:
                return True
    if len(topk) >= params.k_max:
        return True
    return False


def _lazy_topk_for_node_python(i: int, params: LazyEvalParams) -> List[Tuple[int, float]]:
    candidates = generate_candidates(i, params)
    if not candidates:
        return []

    remaining_ub_sum = sum(ub for _, ub in candidates)
    evaluated_sum = 0.0
    processed = 0
    topk: List[Tuple[float, int]] = []
    stop_triggered = False

    while processed < len(candidates):
        batch = candidates[processed : processed + params.batch_size]
        processed += len(batch)
        batch_ub_sum = sum(ub for _, ub in batch)
        for j, _ in batch:
            score = compute_score(i, j, params)
            evaluated_sum += score
            if score > 0:
                insert_topk(topk, (j, score), params.k_max)
        remaining_ub_sum -= batch_ub_sum
        if not stop_triggered and should_stop(topk, evaluated_sum, remaining_ub_sum, params):
            stop_triggered = True
        if stop_triggered and len(topk) >= params.k_min:
            break

    while len(topk) < params.k_min and processed < len(candidates):
        batch = candidates[processed : processed + params.batch_size]
        processed += len(batch)
        batch_ub_sum = sum(ub for _, ub in batch)
        for j, _ in batch:
            score = compute_score(i, j, params)
            evaluated_sum += score
            if score > 0:
                insert_topk(topk, (j, score), params.k_max)
        remaining_ub_sum -= batch_ub_sum

    return [(neighbor, score) for score, neighbor in topk]


def lazy_topk_for_node(i: int, params: LazyEvalParams) -> List[Tuple[int, float]]:
    global USE_RUST
    if USE_RUST and rust_lazy_topk_for_node:
        try:
            result = rust_lazy_topk_for_node(
                i,
                params.gamma,
                params.beta,
                params.mode,
                params.alpha,
                params.nu,
                params.batch_size,
                params.k_min,
                params.k_max,
                params.coverage_tau,
                params.knee_eta,
            )
            return [(int(neighbor), float(score)) for neighbor, score in result]
        except Exception as exc:
            print(f"Rust 懒评估失败，回退到 Python 实现: {exc}")
            USE_RUST = False
    return _lazy_topk_for_node_python(i, params)


def node_worker(indices: List[int], params: LazyEvalParams) -> List[Tuple[int, List[Tuple[int, float]]]]:
    results: List[Tuple[int, List[Tuple[int, float]]]] = []
    for i in indices:
        neighbors = lazy_topk_for_node(i, params)
        results.append((i, neighbors))
    return results

def main():
    parser = argparse.ArgumentParser(description='ARCA 边权计算（ARchitectural Clustering of Adjacent genes Algorithm）')
    parser.add_argument('--input_root', required=True, help='annotate 根目录')
    parser.add_argument('--mode', choices=['mini','plus'], default='mini')
    parser.add_argument('--windows_file', required=True, help='calc_windows.tsv 路径')
    parser.add_argument('--gamma', type=float, default=0.7)
    parser.add_argument('--beta', type=float, default=6)
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    parser.add_argument('--alpha', type=float, default=0.07)
    parser.add_argument('--nu', type=float, default=3)
    parser.add_argument('--chunksize', type=int, default=200, help='懒评估任务分片大小')
    parser.add_argument('--batch_size', type=int, default=32, help='懒评估批大小 B')
    parser.add_argument('--k_min', type=int, default=5, help='TopK 最小返回数 K_min')
    parser.add_argument('--k_max', type=int, default=8192, help='TopK 最大返回数 K_max')
    parser.add_argument('--tau', type=float, default=0.85, help='覆盖率早停阈值 τ')
    parser.add_argument('--eta', type=float, default=0.2, help='拐点阈值 η')
    parser.add_argument('--output', required=True, help='输出 edges.tsv 路径')
    args = parser.parse_args()

    wins, window_ids = load_all_windows(Path(args.windows_file))
    n = len(wins)
    print(f"窗口总数: {n}")

    tag_counts, tag_lists, pos_lists, window_lengths = prepare_window_helpers(wins)
    tag_index = build_tag_index(tag_counts)
    tag_idf = compute_tag_idf(tag_index)

    use_rust = bool(rust_lazy_topk_for_node) and bool(rust_init_windows)
    global USE_RUST
    USE_RUST = use_rust
    if use_rust:
        try:
            rust_init_windows(tag_lists, pos_lists)
        except Exception as exc:
            print(f"Rust 初始化窗口失败，回退到 Python 实现: {exc}")
            use_rust = False
            USE_RUST = False

    params = LazyEvalParams(
        gamma=args.gamma,
        beta=args.beta,
        mode=args.mode,
        alpha=args.alpha,
        nu=args.nu,
        batch_size=max(args.batch_size, 1),
        k_min=max(args.k_min, 0),
        k_max=max(args.k_max, 1),
        coverage_tau=max(args.tau, 0.0),
        knee_eta=max(args.eta, 0.0),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    topk_results: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    indices = list(range(n))

    if n > 0:
        if args.threads <= 1:
            _worker_initializer(
                wins,
                tag_counts,
                tag_index,
                tag_idf,
                tag_lists,
                pos_lists,
                window_lengths,
                use_rust,
            )
            progress = tqdm(indices, desc='窗口懒评估', unit='窗口', ncols=80)
            for i in progress:
                topk_results[i] = lazy_topk_for_node(i, params)
            progress.close()
        else:
            progress = tqdm(total=n, desc='窗口懒评估', unit='窗口', ncols=80)
            with ThreadPoolExecutor(
                max_workers=args.threads,
                initializer=_worker_initializer,
                initargs=(
                    wins,
                    tag_counts,
                    tag_index,
                    tag_idf,
                    tag_lists,
                    pos_lists,
                    window_lengths,
                    use_rust,
                ),
            ) as pool:
                futures = [
                    pool.submit(node_worker, chunk, params)
                    for chunk in chunked_indices(indices, args.chunksize)
                ]
                for fut in as_completed(futures):
                    result = fut.result()
                    for idx, neighbors in result:
                        topk_results[idx] = neighbors
                    progress.update(len(result))
            progress.close()

    edge_weights: Dict[Tuple[int, int], float] = {}
    unique_vertices: Set[int] = set()
    for i, neighbors in enumerate(topk_results):
        for j, score in neighbors:
            if score <= 0:
                continue
            key = (i, j) if i < j else (j, i)
            existing = edge_weights.get(key)
            if existing is None or score > existing:
                edge_weights[key] = score
            unique_vertices.add(i)
            unique_vertices.add(j)

    total_edges = len(edge_weights)

    if edge_weights:
        all_src = np.fromiter((src for src, _ in edge_weights.keys()), dtype=np.uint32)
        all_dst = np.fromiter((dst for _, dst in edge_weights.keys()), dtype=np.uint32)
        all_weight = np.fromiter(edge_weights.values(), dtype=np.float32)
    else:
        all_src = np.empty(0, dtype=np.uint32)
        all_dst = np.empty(0, dtype=np.uint32)
        all_weight = np.empty(0, dtype=np.float32)

    all_src = np.ascontiguousarray(all_src, dtype=np.uint32)
    all_dst = np.ascontiguousarray(all_dst, dtype=np.uint32)
    all_weight = np.ascontiguousarray(all_weight, dtype=np.float32)

    index_path = out.parent / 'window_index.tsv'
    with index_path.open('w') as idx_fh:
        idx_fh.write('index\twindow_id\n')
        for idx, wid in enumerate(window_ids):
            idx_fh.write(f"{idx}\t{wid}\n")

    def _write_edges(path: Path, src_arr: np.ndarray, dst_arr: np.ndarray, weight_arr: np.ndarray) -> str:
        if rust_write_edges_binary:
            try:
                rust_write_edges_binary(str(path), src_arr, dst_arr, weight_arr)
                return 'rust'
            except Exception as exc:
                print(f"Rust 写入边表失败，回退到 Python 实现: {exc}")
        _write_edges_binary_python(path, src_arr, dst_arr, weight_arr)
        return 'python'

    writer_backend = _write_edges(out, all_src, all_dst, all_weight)

    if all_weight.size:
        top_vals = [round(float(x), 6) for x in heapq.nlargest(5, all_weight)]
        bottom_vals = [round(float(x), 6) for x in heapq.nsmallest(5, all_weight)]
    else:
        top_vals = []
        bottom_vals = []
    metadata = {
        'nodes': len(window_ids),
        'edges': int(total_edges),
        'unique_vertices': len(unique_vertices),
        'format': 'binary_le_uint32_uint32_float32',
        'writer': writer_backend,
        'weight_top5': top_vals,
        'weight_bottom5': bottom_vals,
    }
    metadata_path = out.with_name(f"{out.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"边权表已写出 (binary/{writer_backend}): {out}")
    print(f"唯一节点数: {metadata['unique_vertices']}")
    print(f"总边数: {metadata['edges']}")
    if top_vals:
        print("最大边权 Top 5:", top_vals)
        print("最小非零边权 Bottom 5:", bottom_vals)
    else:
        print("无有效边权可展示")

if __name__ == '__main__':
    main()
