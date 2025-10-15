#![allow(unsafe_op_in_unsafe_fn)]

use std::collections::HashSet;
use std::f64;
use rayon::prelude::*;
use pyo3::prelude::*;

const UNM: &str = "UNMAPPED";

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
        if dist <= 5 { return 1.0; } else { return 0.0; }
    }
    if dist <= 6 { return 1.0; }
    if dist <= 15 { return (-((dist - 6) as f64) / nu).exp(); }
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
        .reduce(|| (0.0, 0.0, 0usize), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    if overlap_len == 0 {
        return 0.0;
    }

    let omega = num / (overlap_len as f64);
    let cov = overlap_len as f64 / ((tags_i.len() as f64 * tags_j.len() as f64).sqrt());
    let pi = (-sum_pos / (beta * (overlap_len as f64))).exp();
    (omega.powf(gamma)) * (cov.powf((1.0 - gamma) / 2.0)) * (pi.powf((1.0 - gamma) / 2.0))
}

#[pyfunction]
fn score_pair(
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
    let tags_i: Vec<HashSet<String>> = tags_i
        .into_iter()
        .map(|v| v.into_iter().collect())
        .collect();
    let tags_j: Vec<HashSet<String>> = tags_j
        .into_iter()
        .map(|v| v.into_iter().collect())
        .collect();
    Ok(s_strict(&tags_i, &pos_i, &tags_j, &pos_j, gamma, beta, &mode, alpha, nu))
}

#[pymodule]
fn calc_weights_rs(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(score_pair, m)?)?;
    Ok(())
}
