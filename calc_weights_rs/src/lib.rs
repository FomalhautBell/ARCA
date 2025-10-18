#![allow(unsafe_op_in_unsafe_fn)]

use numpy::PyReadonlyArray1;
use once_cell::sync::Lazy;
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, RwLock};

const UNM: &str = "UNMAPPED";

struct Window {
    tags: Vec<HashSet<String>>,
    pos: Vec<i64>,
    counts: HashMap<String, u32>,
    sqrt_len: f64,
}

static WINDOWS: Lazy<RwLock<Option<Arc<Vec<Window>>>>> = Lazy::new(|| RwLock::new(None));
static TAG_POSTINGS: Lazy<RwLock<Option<Arc<HashMap<String, Vec<(usize, u32)>>>>>> =
    Lazy::new(|| RwLock::new(None));
static TAG_IDF: Lazy<RwLock<Option<Arc<HashMap<String, f64>>>>> = Lazy::new(|| RwLock::new(None));

fn tags_overlap(tags_i: &HashSet<String>, tags_j: &HashSet<String>, alpha: f64) -> f64 {
    let common: HashSet<_> = tags_i.intersection(tags_j).collect();
    if common.iter().any(|&t| t != UNM) {
        return 1.0;
    }
    if tags_i.contains(UNM) && tags_j.contains(UNM) {
        return alpha;
    }
    0.0
}

fn lambda_d(dist: i64, mode: &str, nu: f64) -> f64 {
    if mode == "mini" {
        if dist <= 5 {
            return 1.0;
        } else {
            return 0.0;
        }
    }
    if dist <= 6 {
        return 1.0;
    }
    if dist <= 15 {
        return (-((dist - 6) as f64) / nu).exp();
    }
    0.0
}

fn s_strict(
    tags_i: &[HashSet<String>],
    pos_i: &[i64],
    tags_j: &[HashSet<String>],
    pos_j: &[i64],
    gamma: f64,
    beta: f64,
    mode: &str,
    alpha: f64,
    nu: f64,
) -> f64 {
    let (num, sum_pos, overlap_len) = tags_i
        .par_iter()
        .enumerate()
        .map(|(gi, tag_i)| {
            tags_j
                .iter()
                .enumerate()
                .fold((0.0, 0.0, 0usize), |mut acc, (gj, tag_j)| {
                    let ol = tags_overlap(tag_i, tag_j, alpha);
                    if ol > 0.0 {
                        let d = (pos_i[gi] - pos_j[gj]).abs();
                        let lam = lambda_d(d, mode, nu);
                        acc.0 += ol * lam;
                        acc.1 += d as f64;
                        acc.2 += 1;
                    }
                    acc
                })
        })
        .reduce(
            || (0.0, 0.0, 0usize),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
        );

    if overlap_len == 0 {
        return 0.0;
    }

    let omega = num / (overlap_len as f64);
    let cov = overlap_len as f64 / ((tags_i.len() as f64 * tags_j.len() as f64).sqrt());
    let pi = (-sum_pos / (beta * (overlap_len as f64))).exp();
    (omega.powf(gamma)) * (cov.powf((1.0 - gamma) / 2.0)) * (pi.powf((1.0 - gamma) / 2.0))
}

fn compute_tag_idf(postings: &HashMap<String, Vec<(usize, u32)>>) -> HashMap<String, f64> {
    postings
        .iter()
        .map(|(tag, posting)| {
            let freq = posting.len().max(1);
            let idf = 1.0 / (1.0 + (freq as f64).ln_1p());
            (tag.clone(), idf)
        })
        .collect()
}

fn ordered_tags<'a>(
    counts: &'a HashMap<String, u32>,
    tag_idf: &'a HashMap<String, f64>,
) -> Vec<String> {
    let mut tags: Vec<&String> = counts.keys().collect();
    tags.sort_by(|a, b| {
        let idf_a = tag_idf.get(*a).copied().unwrap_or(0.0);
        let idf_b = tag_idf.get(*b).copied().unwrap_or(0.0);
        match idf_b.partial_cmp(&idf_a).unwrap_or(Ordering::Equal) {
            Ordering::Equal => a.cmp(b),
            other => other,
        }
    });
    tags.into_iter().cloned().collect()
}

#[pyfunction]
fn init_windows(tags: Vec<Vec<Vec<String>>>, pos: Vec<Vec<i64>>) -> PyResult<()> {
    if tags.len() != pos.len() {
        return Err(PyValueError::new_err("tags 与 pos 长度不一致"));
    }

    let mut windows: Vec<Window> = Vec::with_capacity(tags.len());
    let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
    for (tag_lists, pos_list) in tags.into_iter().zip(pos.into_iter()) {
        if tag_lists.len() != pos_list.len() {
            return Err(PyValueError::new_err("窗口内标签与位置数量不一致"));
        }
        let tag_sets: Vec<HashSet<String>> = tag_lists
            .into_iter()
            .map(|v| v.into_iter().collect())
            .collect();
        let mut counts: HashMap<String, u32> = HashMap::new();
        for tag_set in &tag_sets {
            for tag in tag_set {
                *counts.entry(tag.clone()).or_insert(0) += 1;
            }
        }
        let idx = windows.len();
        for (tag, count) in counts.iter() {
            if tag == UNM {
                continue;
            }
            postings.entry(tag.clone()).or_default().push((idx, *count));
        }
        let sqrt_len = (tag_sets.len() as f64).sqrt();
        windows.push(Window {
            tags: tag_sets,
            pos: pos_list,
            counts,
            sqrt_len,
        });
    }

    let mut store = WINDOWS
        .write()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口写锁"))?;
    *store = Some(Arc::new(windows));

    let mut posting_store = TAG_POSTINGS
        .write()
        .map_err(|_| PyRuntimeError::new_err("无法获取标签 posting 写锁"))?;
    *posting_store = Some(Arc::new(postings));

    let tag_idf = posting_store
        .as_ref()
        .cloned()
        .map(|arc_map| compute_tag_idf(arc_map.as_ref()))
        .unwrap_or_default();
    let mut idf_store = TAG_IDF
        .write()
        .map_err(|_| PyRuntimeError::new_err("无法获取标签 IDF 写锁"))?;
    *idf_store = Some(Arc::new(tag_idf));
    Ok(())
}

fn compute_upper_bounds_internal(
    overlap_pairs: &HashMap<usize, u64>,
    windows: &[Window],
    sqrt_len_i: f64,
    exponent: f64,
    limit: Option<usize>,
) -> Vec<(usize, f64)> {
    if overlap_pairs.is_empty() || sqrt_len_i <= 0.0 {
        return Vec::new();
    }

    let mut results: Vec<(usize, f64)> = overlap_pairs
        .iter()
        .filter_map(|(&j, &overlap)| {
            if overlap == 0 {
                return None;
            }
            let sqrt_len_j = windows.get(j).map(|w| w.sqrt_len).unwrap_or(0.0);
            if sqrt_len_j <= 0.0 {
                return None;
            }
            let ub = if exponent <= 0.0 {
                1.0
            } else {
                let cov_upper = overlap as f64 / (sqrt_len_i * sqrt_len_j);
                if !(cov_upper > 0.0) {
                    return None;
                }
                cov_upper.powf(exponent)
            };
            if ub > 0.0 { Some((j, ub)) } else { None }
        })
        .collect();

    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(limit) = limit {
        if results.len() > limit {
            results.truncate(limit);
        }
    }
    results
}

fn prune_candidates(
    overlap_pairs: &mut HashMap<usize, u64>,
    windows: &[Window],
    sqrt_len_i: f64,
    exponent: f64,
    candidate_limit: usize,
) {
    if candidate_limit == 0 || overlap_pairs.is_empty() {
        return;
    }
    let selected = compute_upper_bounds_internal(
        overlap_pairs,
        windows,
        sqrt_len_i,
        exponent,
        Some(candidate_limit),
    );
    if selected.len() == overlap_pairs.len() {
        return;
    }
    let keep: HashSet<usize> = selected.into_iter().map(|(idx, _)| idx).collect();
    overlap_pairs.retain(|idx, _| keep.contains(idx));
}

fn generate_candidate_upper_bounds_core(
    index: usize,
    tags: &[String],
    gamma: f64,
    candidate_limit: usize,
    tag_flush_interval: usize,
    windows_ref: &[Window],
    postings_ref: &HashMap<String, Vec<(usize, u32)>>,
) -> Vec<(usize, f64)> {
    let window_i = &windows_ref[index];
    if window_i.sqrt_len <= 0.0 {
        return Vec::new();
    }

    let counts_i = &window_i.counts;
    let mut overlap_pairs: HashMap<usize, u64> = HashMap::new();
    let mut processed_tags: usize = 0;
    let exponent = (1.0 - gamma) / 2.0;

    for tag in tags.iter() {
        let count_i = match counts_i.get(tag) {
            Some(&c) if c > 0 => c as u64,
            _ => {
                processed_tags += 1;
                continue;
            }
        };
        if let Some(postings) = postings_ref.get(tag) {
            for &(j, count_j) in postings {
                if j == index {
                    continue;
                }
                *overlap_pairs.entry(j).or_insert(0) += count_i * (count_j as u64);
            }
        }
        processed_tags += 1;
        if !overlap_pairs.is_empty()
            && (processed_tags % tag_flush_interval == 0
                || overlap_pairs.len() > candidate_limit.saturating_mul(2))
        {
            prune_candidates(
                &mut overlap_pairs,
                windows_ref,
                window_i.sqrt_len,
                exponent,
                candidate_limit,
            );
        }
    }

    prune_candidates(
        &mut overlap_pairs,
        windows_ref,
        window_i.sqrt_len,
        exponent,
        candidate_limit,
    );

    compute_upper_bounds_internal(
        &overlap_pairs,
        windows_ref,
        window_i.sqrt_len,
        exponent,
        None,
    )
}

#[pyfunction]
fn generate_candidate_upper_bounds(
    py: Python<'_>,
    index: usize,
    tags: Vec<String>,
    gamma: f64,
    candidate_limit: usize,
    tag_flush_interval: usize,
) -> PyResult<Vec<(usize, f64)>> {
    let windows_arc = WINDOWS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("窗口数据尚未初始化"))?;
    let postings_arc = TAG_POSTINGS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取标签 posting 读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("标签 posting 尚未初始化"))?;

    if index >= windows_arc.len() {
        return Err(PyValueError::new_err(format!("窗口索引 {index} 越界")));
    }

    let candidate_limit = candidate_limit.max(1);
    let flush_interval = tag_flush_interval.max(1);
    let windows_clone = Arc::clone(&windows_arc);
    let postings_clone = Arc::clone(&postings_arc);

    let result: PyResult<Vec<(usize, f64)>> = py.detach(move || {
        let windows_ref: &[Window] = windows_clone.as_ref();
        let postings_ref: &HashMap<String, Vec<(usize, u32)>> = postings_clone.as_ref();
        Ok(generate_candidate_upper_bounds_core(
            index,
            &tags,
            gamma,
            candidate_limit,
            flush_interval,
            windows_ref,
            postings_ref,
        ))
    });

    result
}

#[pyfunction]
fn score_pair(
    py: Python<'_>,
    tags_i: Vec<Vec<String>>,
    pos_i: Vec<i64>,
    tags_j: Vec<Vec<String>>,
    pos_j: Vec<i64>,
    gamma: f64,
    beta: f64,
    mode: String,
    alpha: f64,
    nu: f64,
) -> PyResult<f64> {
    if tags_i.len() != pos_i.len() || tags_j.len() != pos_j.len() {
        return Err(PyValueError::new_err("标签与位置数量不一致"));
    }

    let tags_i: Vec<HashSet<String>> = tags_i
        .into_iter()
        .map(|v| v.into_iter().collect())
        .collect();
    let tags_j: Vec<HashSet<String>> = tags_j
        .into_iter()
        .map(|v| v.into_iter().collect())
        .collect();

    let mode_owned = mode;
    let mode_ref = mode_owned.as_str();
    let result = py.detach(|| {
        s_strict(
            &tags_i, &pos_i, &tags_j, &pos_j, gamma, beta, mode_ref, alpha, nu,
        )
    });
    Ok(result)
}

#[pyfunction]
fn score_pairs_batch(
    py: Python<'_>,
    index: usize,
    neighbors: Vec<usize>,
    gamma: f64,
    beta: f64,
    mode: String,
    alpha: f64,
    nu: f64,
) -> PyResult<Vec<f64>> {
    let windows_arc = WINDOWS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("窗口数据尚未初始化"))?;

    if index >= windows_arc.len() {
        return Err(PyValueError::new_err(format!("窗口索引 {index} 越界")));
    }

    let max_idx = windows_arc.len();
    for &j in &neighbors {
        if j >= max_idx {
            return Err(PyValueError::new_err(format!("窗口索引 {j} 越界")));
        }
    }

    let windows_clone = Arc::clone(&windows_arc);
    let mode_owned = mode;
    let scores = py.detach(move || {
        let windows_ref: &[Window] = windows_clone.as_ref();
        let win_i = &windows_ref[index];
        let mode_ref = mode_owned.as_str();
        neighbors
            .into_par_iter()
            .map(|j| {
                let win_j = &windows_ref[j];
                s_strict(
                    &win_i.tags,
                    &win_i.pos,
                    &win_j.tags,
                    &win_j.pos,
                    gamma,
                    beta,
                    mode_ref,
                    alpha,
                    nu,
                )
            })
            .collect()
    });

    Ok(scores)
}

fn insert_topk(topk: &mut Vec<(usize, f64)>, neighbor: usize, score: f64, k_max: usize) {
    if score <= 0.0 {
        return;
    }

    if let Some(existing) = topk.iter_mut().find(|(idx, _)| *idx == neighbor) {
        if score > existing.1 {
            existing.1 = score;
        }
    } else {
        topk.push((neighbor, score));
    }

    topk.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    if topk.len() > k_max {
        topk.truncate(k_max);
    }
}

fn should_stop(
    topk: &[(usize, f64)],
    evaluated_sum: f64,
    remaining_ub_sum: f64,
    coverage_tau: f64,
    knee_eta: f64,
    k_max: usize,
) -> bool {
    if topk.is_empty() {
        return false;
    }

    let mut scores: Vec<f64> = topk.iter().map(|(_, score)| *score).collect();
    scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
    let topk_sum: f64 = scores.iter().sum();
    if topk_sum >= coverage_tau * (evaluated_sum + remaining_ub_sum) {
        return true;
    }

    if scores.len() >= 2 && knee_eta > 0.0 {
        for window in scores.windows(2) {
            let prev = window[0];
            let curr = window[1];
            if prev <= 0.0 {
                continue;
            }
            if curr / prev < 1.0 - knee_eta {
                return true;
            }
        }
    }

    if topk.len() >= k_max {
        return true;
    }

    false
}

#[pyfunction]
fn lazy_topk_for_node(
    py: Python<'_>,
    index: usize,
    gamma: f64,
    beta: f64,
    mode: String,
    alpha: f64,
    nu: f64,
    batch_size: usize,
    k_min: usize,
    k_max: usize,
    coverage_tau: f64,
    knee_eta: f64,
) -> PyResult<Vec<(usize, f64)>> {
    let windows_arc = WINDOWS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("窗口数据尚未初始化"))?;
    let postings_arc = TAG_POSTINGS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取标签 posting 读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("标签 posting 尚未初始化"))?;
    let tag_idf_arc = TAG_IDF
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取标签 IDF 读锁"))?
        .clone()
        .unwrap_or_else(|| Arc::new(HashMap::new()));

    if index >= windows_arc.len() {
        return Err(PyValueError::new_err(format!("窗口索引 {index} 越界")));
    }

    let candidate_limit = usize::max(k_max * 10, usize::max(batch_size * 5, 1024)).max(1);
    let flush_interval = 32usize.max(1);
    let batch_size = batch_size.max(1);

    let windows_clone = Arc::clone(&windows_arc);
    let postings_clone = Arc::clone(&postings_arc);
    let idf_clone = Arc::clone(&tag_idf_arc);
    let mode_owned = mode;

    let result = py.detach(move || {
        let windows_ref: &[Window] = windows_clone.as_ref();
        let postings_ref: &HashMap<String, Vec<(usize, u32)>> = postings_clone.as_ref();
        let tag_idf_ref: &HashMap<String, f64> = idf_clone.as_ref();
        let window_i = &windows_ref[index];
        if window_i.sqrt_len <= 0.0 {
            return Ok(Vec::new());
        }

        let tag_sequence = ordered_tags(&window_i.counts, tag_idf_ref);
        if tag_sequence.is_empty() {
            return Ok(Vec::new());
        }

        let candidates = generate_candidate_upper_bounds_core(
            index,
            &tag_sequence,
            gamma,
            candidate_limit,
            flush_interval,
            windows_ref,
            postings_ref,
        );
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let mut remaining_ub_sum: f64 = candidates.iter().map(|(_, ub)| ub).sum();
        let mut evaluated_sum = 0.0;
        let mut processed = 0usize;
        let mut topk: Vec<(usize, f64)> = Vec::new();
        let mut stop_triggered = false;
        let mode_ref = mode_owned.as_str();

        while processed < candidates.len() {
            let end = (processed + batch_size).min(candidates.len());
            let batch = &candidates[processed..end];
            processed = end;
            let batch_ub_sum: f64 = batch.iter().map(|(_, ub)| ub).sum();

            let js: Vec<usize> = batch.iter().map(|(idx, _)| *idx).collect();
            let scores: Vec<f64> = js
                .par_iter()
                .map(|&j| {
                    let win_j = &windows_ref[j];
                    s_strict(
                        &window_i.tags,
                        &window_i.pos,
                        &win_j.tags,
                        &win_j.pos,
                        gamma,
                        beta,
                        mode_ref,
                        alpha,
                        nu,
                    )
                })
                .collect();

            for ((j, _), score) in batch.iter().zip(scores.into_iter()) {
                evaluated_sum += score;
                insert_topk(&mut topk, *j, score, k_max);
            }

            remaining_ub_sum -= batch_ub_sum;
            if !stop_triggered
                && should_stop(
                    &topk,
                    evaluated_sum,
                    remaining_ub_sum,
                    coverage_tau,
                    knee_eta,
                    k_max,
                )
            {
                stop_triggered = true;
            }
            if stop_triggered && topk.len() >= k_min {
                break;
            }
        }

        while topk.len() < k_min && processed < candidates.len() {
            let end = (processed + batch_size).min(candidates.len());
            let batch = &candidates[processed..end];
            processed = end;
            let batch_ub_sum: f64 = batch.iter().map(|(_, ub)| ub).sum();

            let js: Vec<usize> = batch.iter().map(|(idx, _)| *idx).collect();
            let scores: Vec<f64> = js
                .par_iter()
                .map(|&j| {
                    let win_j = &windows_ref[j];
                    s_strict(
                        &window_i.tags,
                        &window_i.pos,
                        &win_j.tags,
                        &win_j.pos,
                        gamma,
                        beta,
                        mode_ref,
                        alpha,
                        nu,
                    )
                })
                .collect();

            for ((j, _), score) in batch.iter().zip(scores.into_iter()) {
                evaluated_sum += score;
                insert_topk(&mut topk, *j, score, k_max);
            }

            remaining_ub_sum -= batch_ub_sum;
        }

        topk.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        Ok(topk)
    });

    result
}

#[pyfunction]
fn score_pairs_for_indices(
    py: Python<'_>,
    indices: Vec<usize>,
    gamma: f64,
    beta: f64,
    mode: String,
    alpha: f64,
    nu: f64,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let windows_arc = WINDOWS
        .read()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口读锁"))?
        .clone()
        .ok_or_else(|| PyRuntimeError::new_err("窗口数据尚未初始化"))?;
    let max_idx = windows_arc.len();
    for &idx in &indices {
        if idx >= max_idx {
            return Err(PyValueError::new_err(format!("窗口索引 {idx} 越界")));
        }
    }

    let mode_owned = mode;
    let mode_ref = mode_owned.as_str();
    let windows_clone = Arc::clone(&windows_arc);
    let result = py.detach(move || {
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for (offset, &i) in indices.iter().enumerate() {
            let win_i = &windows_clone[i];
            for &j in indices.iter().skip(offset + 1) {
                let win_j = &windows_clone[j];
                let score = s_strict(
                    &win_i.tags,
                    &win_i.pos,
                    &win_j.tags,
                    &win_j.pos,
                    gamma,
                    beta,
                    mode_ref,
                    alpha,
                    nu,
                );
                if score > 0.0 {
                    edges.push((i, j, score));
                }
            }
        }
        edges
    });
    Ok(result)
}

#[pyfunction]
fn write_edges_binary(
    path: &str,
    src: PyReadonlyArray1<'_, u32>,
    dst: PyReadonlyArray1<'_, u32>,
    weight: PyReadonlyArray1<'_, f32>,
) -> PyResult<()> {
    let src_slice = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("src 数组必须是连续的一维数组"))?;
    let dst_slice = dst
        .as_slice()
        .map_err(|_| PyValueError::new_err("dst 数组必须是连续的一维数组"))?;
    let weight_slice = weight
        .as_slice()
        .map_err(|_| PyValueError::new_err("weight 数组必须是连续的一维数组"))?;

    if src_slice.len() != dst_slice.len() || src_slice.len() != weight_slice.len() {
        return Err(PyValueError::new_err("src、dst、weight 的长度必须一致"));
    }

    let path_obj = Path::new(path);
    if let Some(parent) = path_obj.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            return Err(PyIOError::new_err(format!("创建边文件目录失败: {err}")));
        }
    }

    let file = File::create(path_obj)
        .map_err(|err| PyIOError::new_err(format!("创建边文件失败: {err}")))?;
    let mut writer = BufWriter::new(file);

    let header = format!(
        "#binary\tlittle_endian\tuint32\tuint32\tfloat32\tcount={}\n",
        src_slice.len()
    );
    writer
        .write_all(header.as_bytes())
        .map_err(|err| PyIOError::new_err(format!("写入边表头失败: {err}")))?;

    for ((&src_val, &dst_val), &weight_val) in src_slice
        .iter()
        .zip(dst_slice.iter())
        .zip(weight_slice.iter())
    {
        writer
            .write_all(&src_val.to_le_bytes())
            .map_err(|err| PyIOError::new_err(format!("写入 src 失败: {err}")))?;
        writer
            .write_all(&dst_val.to_le_bytes())
            .map_err(|err| PyIOError::new_err(format!("写入 dst 失败: {err}")))?;
        writer
            .write_all(&weight_val.to_le_bytes())
            .map_err(|err| PyIOError::new_err(format!("写入 weight 失败: {err}")))?;
    }

    writer
        .flush()
        .map_err(|err| PyIOError::new_err(format!("刷新边文件失败: {err}")))?;

    Ok(())
}

#[pymodule]
fn calc_weights_rs(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init_windows, m)?)?;
    m.add_function(wrap_pyfunction!(score_pair, m)?)?;
    m.add_function(wrap_pyfunction!(score_pairs_batch, m)?)?;
    m.add_function(wrap_pyfunction!(score_pairs_for_indices, m)?)?;
    m.add_function(wrap_pyfunction!(generate_candidate_upper_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(lazy_topk_for_node, m)?)?;
    m.add_function(wrap_pyfunction!(write_edges_binary, m)?)?;
    Ok(())
}
