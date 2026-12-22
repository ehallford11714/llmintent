//! Numerical helpers for native interpretability experiments.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
pub(super) fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}
pub(super) fn diff(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}
pub(super) fn norm(x: &[f32]) -> f64 {
    dot(x, x).sqrt()
}
pub(super) fn unit(x: &[f32]) -> Vec<f32> {
    let n = norm(x).max(1e-12);
    x.iter().map(|&v| (f64::from(v) / n) as f32).collect()
}
pub(super) fn rank(v: &[f64]) -> Vec<usize> {
    let mut ids: Vec<_> = (0..v.len()).collect();
    ids.sort_by(|&i, &j| v[j].abs().total_cmp(&v[i].abs()));
    ids
}
fn distribution(logits: &[f32]) -> Vec<f64> {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<_> = logits.iter().map(|x| f64::from(x - peak).exp()).collect();
    let sum: f64 = p.iter().sum();
    for x in &mut p {
        *x /= sum;
    }
    p
}
pub(super) fn shift(before: &[f32], after: &[f32]) -> Result<Value> {
    ensure!(
        before.len() == after.len() && !before.is_empty(),
        "incompatible logits"
    );
    let (p, q) = (distribution(before), distribution(after));
    let mid: Vec<_> = p.iter().zip(&q).map(|(a, b)| (a + b) * 0.5).collect();
    let delta: Vec<_> = p.iter().zip(&q).map(|(a, b)| b - a).collect();
    let movers: Vec<_> = rank(&delta)
        .into_iter()
        .take(8)
        .map(|i| json!({"id":i,"probability_delta":delta[i]}))
        .collect();
    Ok(
        json!({"kl":crate::kl_divergence(&p,&q)?,"js":0.5*(crate::kl_divergence(&p,&mid)?+crate::kl_divergence(&q,&mid)?),
        "total_variation":0.5*delta.iter().map(|x|x.abs()).sum::<f64>(),"entropy_change":crate::entropy(&q)?-crate::entropy(&p)?,
        "top_changes":movers}),
    )
}

// Matrix-free power iteration on the centered sample covariance, with
// deflation. The covariance matrix for a wide decoder is never materialized.
pub(super) fn axes(rows: &[Vec<f32>], count: usize) -> Vec<Vec<f32>> {
    let mut mean = vec![0.; rows[0].len()];
    for row in rows {
        for (a, x) in mean.iter_mut().zip(row) {
            *a += x / rows.len() as f32;
        }
    }
    let mut centered: Vec<_> = rows.iter().map(|x| diff(x, &mean)).collect();
    let mut result = vec![];
    for _ in 0..count {
        let Some(seed) = centered.iter().max_by(|a, b| norm(a).total_cmp(&norm(b))) else {
            break;
        };
        if norm(seed) < 1e-6 {
            break;
        }
        let mut v = unit(seed);
        for _ in 0..18 {
            let mut next = vec![0.; v.len()];
            for r in &centered {
                let a = dot(r, &v) as f32;
                for (x, y) in next.iter_mut().zip(r) {
                    *x += a * y;
                }
            }
            v = unit(&next);
        }
        for r in &mut centered {
            let a = dot(r, &v) as f32;
            for (x, y) in r.iter_mut().zip(&v) {
                *x -= a * y;
            }
        }
        result.push(v);
    }
    result
}

pub(super) fn dictionary(rows: &[Vec<f32>], args: &Value) -> Result<Value> {
    let supplied = !args["dictionary"].is_null();
    let mut basis: Vec<Vec<f32>> = if supplied {
        serde_json::from_value(args["dictionary"].clone())?
    } else {
        let mut basis = axes(rows, 4);
        basis.push(unit(&rows[0]));
        basis
    };
    ensure!(
        !basis.is_empty()
            && basis
                .iter()
                .all(|x| x.len() == rows[0].len() && norm(x) > 1e-12 && norm(x).is_finite()),
        "expected nonzero dictionary rows of hidden width"
    );
    for r in &mut basis {
        *r = unit(r);
    }
    let mut usage = vec![0.; basis.len()];
    let mut loss = 0.;
    let mut energy = 0.;
    let mut codes = vec![];
    for row in rows {
        let mut residual = row.clone();
        let mut sparse = vec![];
        for _ in 0..basis.len().min(3) {
            let coeff: Vec<_> = basis.iter().map(|b| dot(&residual, b)).collect();
            let i = rank(&coeff)[0];
            if coeff[i].abs() < 1e-8 {
                break;
            }
            usage[i] += coeff[i].abs();
            for (x, y) in residual.iter_mut().zip(&basis[i]) {
                *x -= coeff[i] as f32 * y;
            }
            sparse.push((i, coeff[i]));
        }
        codes.push(sparse);
        loss += dot(&residual, &residual);
        energy += dot(row, row);
    }
    let dominance = usage.iter().copied().fold(0., f64::max) / usage.iter().sum::<f64>().max(1e-12);
    Ok(
        json!({"basis":if supplied{"supplied"}else{"principal axes plus anchor"},"atoms":basis.len(),"sparse_codes":codes,
        "relative_squared_error":loss/energy.max(1e-12),"dominance":dominance,"usage":usage}),
    )
}

pub(super) fn crosscoder(a: &[Vec<f32>], b: &[Vec<f32>]) -> Result<Value> {
    ensure!(
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len()),
        "unaligned model captures"
    );
    let mean: Vec<Vec<f32>> = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u + v) * 0.5).collect())
        .collect();
    let residual: Vec<_> = a.iter().zip(b).map(|(x, y)| diff(x, y)).collect();
    let exclusive = axes(&residual, 2);
    let energy = |rows: &[Vec<f32>]| {
        rows.iter()
            .map(|x| exclusive.iter().map(|v| dot(x, v).powi(2)).sum::<f64>())
            .sum::<f64>()
            / rows.len() as f64
    };
    let (ea, eb) = (energy(a), energy(b));
    Ok(
        json!({"shared_axes":axes(&mean,2),"exclusive_axes":exclusive,"exclusive_a_energy":ea,"exclusive_a_on_b_energy":eb,
        "higher_energy_in_a":ea>eb,"observations":a.len()}),
    )
}

pub(super) fn clusters(sets: &[Vec<usize>]) -> Value {
    let mut labels = vec![usize::MAX; sets.len()];
    let mut families = vec![];
    for (i, a) in sets.iter().enumerate() {
        if labels[i] != usize::MAX {
            continue;
        }
        let mut group = vec![i];
        labels[i] = families.len();
        for (j, b) in sets.iter().enumerate().skip(i + 1) {
            let intersection = b.iter().filter(|x| a.contains(x)).count();
            let union = a.len() + b.len() - intersection;
            if labels[j] == usize::MAX && 2 * intersection >= union {
                labels[j] = families.len();
                group.push(j);
            }
        }
        families.push(group);
    }
    json!({"circuits":sets,"families":families,"labels":labels,"n_families":families.len()})
}

pub(crate) fn groundtruth() -> Value {
    fn circuit(a: f64, b: f64, animal: bool, decoy: f64, remove: usize) -> [f64; 3] {
        let mut h = [a, b, if animal { 1. } else { -1. }, decoy, 0., 0., 0., 0.];
        if remove < 4 {
            h[remove] = 0.;
        }
        h[4] = h[0] + h[1];
        h[5] = h[2];
        if (4..6).contains(&remove) {
            h[remove] = 0.;
        }
        h[6] = h[0] - h[1] + 0.25 * h[5];
        [-h[6], h[6], h[4]]
    }
    let mut correct = [0; 9];
    let mut effects = [0.; 8];
    for i in 0..32 {
        let (a, b) = ((i % 8) as f64, ((i * 3) % 8) as f64);
        let original = circuit(a, b, true, a + b, 8);
        for (j, score) in correct.iter_mut().enumerate() {
            let y = circuit(a, b, true, a + b, j);
            if y[2] == a + b {
                *score += 1;
            }
            if j < 8 {
                effects[j] += y
                    .iter()
                    .zip(original)
                    .map(|(x, y)| (x - y).abs())
                    .sum::<f64>()
                    / 32.;
            }
        }
    }
    let delta = circuit(1., 2., true, 0., 8)[1] - circuit(1., 2., false, 0., 8)[1];
    let blocked = circuit(1., 2., true, 0., 5)[1] - circuit(1., 2., false, 0., 5)[1];
    let arithmetic: Vec<_> = correct[..8]
        .iter()
        .enumerate()
        .filter(|(_, v)| **v < correct[8])
        .map(|(i, _)| i)
        .collect();
    json!({"source":"planted sparse arithmetic and workspace circuit","arithmetic":{"base_accuracy":correct[8] as f64/32.,"circuit_ablation_accuracy":correct[4] as f64/32.,"recovered_coords":arithmetic},
        "semantic":{"decision_contrast":delta},"workspace":{"blocked_contrast":blocked,"recovered":blocked==0. && delta!=0.},
        "decoy":{"mean_output_change":effects[3]},"absent":{"null_result":effects[7]==0.},"ablation_effects":effects,
        "passed":arithmetic==[0,1,4] && effects[3]==0. && blocked==0. && delta!=0.})
}
