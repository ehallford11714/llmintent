//! Native LLMIntent decoder, intervention API, research tools and MCP server.
//! Metrics use natural logs. No Python interpreter is loaded by these kernels.
#![deny(unsafe_op_in_unsafe_fn)]

mod analysis;
mod compute;
mod fixture;
mod model;
mod weights;
pub use compute::{devices, Compute};
pub use model::{Edit, Model, Request, Site};
mod ffi;
mod language;
pub mod mcp;
mod research;
mod tools;
pub use tools::{call_tool, compile_regions, tool_catalog};

/// Numerical errors are reported before modifying a caller's activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    Shape = 1,
    NonFinite = 2,
    Probability = 3,
    Index = 4,
    Pointer = 5,
    Bridge = 6,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

fn finite(x: f64) -> Result<f64, Error> {
    x.is_finite().then_some(x).ok_or(Error::NonFinite)
}

fn row(x: &[f64]) -> Result<(), Error> {
    if x.is_empty() {
        return Err(Error::Shape);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

fn pair(x: &[f64], y: &[f64]) -> Result<(), Error> {
    if x.len() != y.len() {
        return Err(Error::Shape);
    }
    row(x)?;
    row(y)
}

fn probabilities(x: &[f64]) -> Result<(), Error> {
    row(x)?;
    if x.iter().any(|v| *v < 0.0) || (x.iter().sum::<f64>() - 1.0).abs() > 1e-6 {
        return Err(Error::Probability);
    }
    Ok(())
}

/// Semantic-Structural Orthogonality, following llmintent.metrics.
pub fn sso_score(semantic: f64, structural: f64) -> Result<f64, Error> {
    let (a, b) = (finite(semantic)?.abs(), finite(structural)?.abs());
    if a + b < 1e-12 {
        return Ok(0.0);
    }
    let scale = a.max(b);
    Ok((a / scale - b / scale) / (a / scale + b / scale))
}

/// Clamp at 1e-10 to match the Python probability metrics.
pub fn entropy(p: &[f64]) -> Result<f64, Error> {
    probabilities(p)?;
    Ok(-p
        .iter()
        .map(|v| {
            let x = v.max(1e-10);
            x * x.ln()
        })
        .sum::<f64>())
}

pub fn kl_divergence(p: &[f64], q: &[f64]) -> Result<f64, Error> {
    if p.len() != q.len() {
        return Err(Error::Shape);
    }
    probabilities(p)?;
    probabilities(q)?;
    Ok(p.iter()
        .zip(q)
        .map(|(v, w)| {
            let x = v.max(1e-10);
            x * (x.ln() - w.max(1e-10).ln())
        })
        .sum())
}

fn scale(row: &[f64]) -> f64 {
    row.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub fn cosine_intensity(x: &[f64], y: &[f64]) -> Result<f64, Error> {
    pair(x, y)?;
    let (a, b) = (scale(x), scale(y));
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let (mut xy, mut xx, mut yy) = (0., 0., 0.);
    for (&v, &w) in x.iter().zip(y) {
        let (u, t) = (v / a, w / b);
        xy += u * t;
        xx += u * u;
        yy += t * t;
    }
    Ok((xy.abs() / xx.sqrt().max(1e-8 / a) / yy.sqrt().max(1e-8 / b)).min(1.0))
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LogitSummary {
    pub top_index: usize,
    pub probability: f64,
    pub entropy: f64,
}

/// Stable softmax; ties go to the first vocabulary index.
pub fn summarize_logits(logits: &[f64]) -> Result<LogitSummary, Error> {
    row(logits)?;
    let mut top_index = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[top_index] {
            top_index = i;
        }
    }
    let peak = logits[top_index];
    let z: f64 = logits.iter().map(|&x| (x - peak).exp()).sum();
    let entropy = -logits
        .iter()
        .map(|&x| {
            let p = ((x - peak).exp() / z).max(1e-10);
            p * p.ln()
        })
        .sum::<f64>();
    Ok(LogitSummary {
        top_index,
        probability: 1.0 / z,
        entropy,
    })
}

/// Apply a row-major [vocabulary, hidden] output projection without a bias.
pub fn readout(state: &[f64], weights: &[f64]) -> Result<Vec<f64>, Error> {
    row(state)?;
    if weights.is_empty() || !weights.len().is_multiple_of(state.len()) {
        return Err(Error::Shape);
    }
    weights
        .chunks_exact(state.len())
        .map(|w| finite(dot(w, state)))
        .collect()
}

pub fn steer(state: &[f64], direction: &[f64], coefficient: f64) -> Result<Vec<f64>, Error> {
    pair(state, direction)?;
    finite(coefficient)?;
    state
        .iter()
        .zip(direction)
        .map(|(v, d)| finite(v + coefficient * d))
        .collect()
}

/// Remove the component along one direction. The zero direction is a no-op.
pub fn project_out(state: &[f64], direction: &[f64]) -> Result<Vec<f64>, Error> {
    pair(state, direction)?;
    let d = scale(direction);
    if d == 0.0 {
        return Ok(state.to_vec());
    }
    let unit: Vec<_> = direction.iter().map(|v| v / d).collect();
    steer(state, &unit, -dot(state, &unit) / dot(&unit, &unit))
}

/// Replace just the selected features with donor values, or zero for ablation.
/// Empty indices mean no edits. Duplicate indices are idempotent.
pub fn patch(state: &[f64], donor: Option<&[f64]>, indices: &[usize]) -> Result<Vec<f64>, Error> {
    row(state)?;
    if let Some(v) = donor {
        pair(state, v)?;
    }
    let mut out = state.to_vec();
    for &i in indices {
        if i >= out.len() {
            return Err(Error::Index);
        }
        out[i] = donor.map_or(0.0, |v| v[i]);
    }
    Ok(out)
}
