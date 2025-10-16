#![allow(unsafe_op_in_unsafe_fn)]

use once_cell::sync::Lazy;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::{Arc, RwLock};

const UNM: &str = "UNMAPPED";

struct Window {
    tags: Vec<HashSet<String>>,
    pos: Vec<i64>,
}

static WINDOWS: Lazy<RwLock<Option<Arc<Vec<Window>>>>> = Lazy::new(|| RwLock::new(None));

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

#[pyfunction]
fn init_windows(tags: Vec<Vec<Vec<String>>>, pos: Vec<Vec<i64>>) -> PyResult<()> {
    if tags.len() != pos.len() {
        return Err(PyValueError::new_err("tags 与 pos 长度不一致"));
    }

    let mut windows: Vec<Window> = Vec::with_capacity(tags.len());
    for (tag_lists, pos_list) in tags.into_iter().zip(pos.into_iter()) {
        if tag_lists.len() != pos_list.len() {
            return Err(PyValueError::new_err("窗口内标签与位置数量不一致"));
        }
        let tag_sets: Vec<HashSet<String>> = tag_lists
            .into_iter()
            .map(|v| v.into_iter().collect())
            .collect();
        windows.push(Window {
            tags: tag_sets,
            pos: pos_list,
        });
    }

    let mut store = WINDOWS
        .write()
        .map_err(|_| PyRuntimeError::new_err("无法获取窗口写锁"))?;
    *store = Some(Arc::new(windows));
    Ok(())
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
    let result = py.allow_threads(|| {
        s_strict(
            &tags_i, &pos_i, &tags_j, &pos_j, gamma, beta, mode_ref, alpha, nu,
        )
    });
    Ok(result)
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
    let result = py.allow_threads(move || {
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

#[pymodule]
fn calc_weights_rs(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init_windows, m)?)?;
    m.add_function(wrap_pyfunction!(score_pair, m)?)?;
    m.add_function(wrap_pyfunction!(score_pairs_for_indices, m)?)?;
    Ok(())
}
