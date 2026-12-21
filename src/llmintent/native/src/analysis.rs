//! Compare prompt pairs at selected sites without retaining whole activation tensors.
use crate::{Edit, Model, Request, Site};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

fn values(r: &Value, i: usize) -> Result<Vec<f32>> {
    Ok(serde_json::from_value(r["captures"][i]["values"].clone())?)
}
fn score(r: &Value) -> Result<f64> {
    r["target"]["logit"].as_f64().context("target required")
}

impl Model {
    /// Independent donor patches or directional steering, ranked by absolute logit effect.
    pub fn scan(
        &self,
        clean: &Request,
        corrupt: &Request,
        sites: &[Site],
        target: u32,
        coefficient: f32,
    ) -> Result<Value> {
        ensure!(
            !sites.is_empty() && clean.edits.is_empty() && corrupt.edits.is_empty(),
            "provide sites and two unedited prompts"
        );
        let prepare = |r: &Request| Request {
            text: r.text.clone(),
            token_ids: r.token_ids.clone(),
            target: Some(target),
            capture: sites.to_vec(),
            ..Request::default()
        };
        let donor = self.run(&prepare(clean))?;
        let mut req = prepare(corrupt);
        let baseline = self.run(&req)?;
        let before = score(&baseline)?;
        let gap = score(&donor)? - before;
        req.capture.clear();
        let mut effects = vec![];
        for (i, site) in sites.iter().enumerate() {
            let a = values(&donor, i)?;
            let b = values(&baseline, i)?;
            ensure!(a.len() == b.len(), "incompatible site widths");
            let direction: Vec<_> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
            let norm = direction
                .iter()
                .map(|x| (*x as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            req.edits = vec![Edit {
                at: site.clone(),
                op: "steer".into(),
                indices: None,
                coefficient,
                values: direction,
            }];
            let after = score(&self.run(&req)?)?;
            let delta = after - before;
            effects.push(json!({"at":site,"direction_norm":norm,"logit":after,
                "delta":delta,"recovery":(gap.abs()>1e-8).then(||delta/gap)}));
        }
        effects.sort_by(|a, b| {
            b["delta"]
                .as_f64()
                .unwrap()
                .abs()
                .total_cmp(&a["delta"].as_f64().unwrap().abs())
        });
        Ok(
            json!({"effects":effects,"coefficient":coefficient,"target":target,"baseline":before,"clean":score(&donor)?,"compute":self.dev.info()}),
        )
    }
    pub fn graph(&self) -> Value {
        let info = self.info();
        let mut edges = vec![];
        for i in 0..info["layers"].as_u64().unwrap() {
            let connect = |a: &str, b: &str| json!([format!("{i}.{a}"), format!("{i}.{b}")]);
            for (src, dst) in [
                ("resid_pre", "q"),
                ("resid_pre", "k"),
                ("resid_pre", "v"),
                ("q", "pattern"),
                ("k", "pattern"),
                ("pattern", "z"),
                ("v", "z"),
                ("z", "attn_out"),
                ("resid_pre", "resid_mid"),
                ("attn_out", "resid_mid"),
                ("resid_mid", "mlp"),
                ("mlp", "mlp_out"),
                ("mlp_out", "resid_post"),
                ("resid_mid", "resid_post"),
            ] {
                edges.push(connect(src, dst));
            }
            if i > 0 {
                edges.push(json!([
                    format!("{}.resid_post", i - 1),
                    format!("{i}.resid_pre")
                ]));
            }
        }
        json!({"model":info,"edges":edges,"scope":"decoder block dataflow, aggregated across positions and heads"})
    }
}
