use std::collections::HashSet;
use std::f64;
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
    let mut overlap: Vec<(usize, usize)> = Vec::new();
    for (gi, tag_i) in tags_i.iter().enumerate() {
        for (gj, tag_j) in tags_j.iter().enumerate() {
            if tags_overlap(tag_i, tag_j, alpha) > 0.0 {
                overlap.push((gi, gj));
            }
        }
    }
    if overlap.is_empty() {
        return 0.0;
    }
    let mut num = 0.0;
    let mut sum_pos = 0.0;
    for (gi, gj) in &overlap {
        let ol = tags_overlap(&tags_i[*gi], &tags_j[*gj], alpha);
        let d = (pos_i[*gi] - pos_j[*gj]).abs();
        let lam = lambda_d(d, mode, nu);
        num += ol * lam;
        sum_pos += d as f64;
    }
    let omega = num / (overlap.len() as f64);
    let cov = overlap.len() as f64 / ((tags_i.len() as f64 * tags_j.len() as f64).sqrt());
    let pi = (-sum_pos / (beta * (overlap.len() as f64))).exp();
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
fn calc_weights_rs(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(score_pair, m)?)?;
    Ok(())
}
