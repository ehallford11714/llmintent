use super::*;
#[path = "gpu.rs"]
mod gpu;
pub(super) use gpu::Resident;
use serde::{Deserialize, Serialize};

/// Zero-based prompt position, with negative offsets from the end of the prompt.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub layer: usize,
    pub site: String,
    #[serde(default = "last")]
    pub position: isize,
    #[serde(default)]
    pub head: Option<usize>,
}
fn last() -> isize {
    -1
}
impl Site {
    pub fn last(layer: usize, name: &str) -> Self {
        Self {
            layer,
            site: name.to_owned(),
            position: -1,
            head: None,
        }
    }
    fn position(&self, len: usize) -> Result<usize> {
        let i = if self.position < 0 {
            len.checked_add_signed(self.position)
        } else {
            Some(self.position as usize)
        };
        i.filter(|&n| n < len).context("position outside prompt")
    }
    fn select<'a>(&self, x: &'a mut [f32], width: Option<usize>) -> Result<&'a mut [f32]> {
        let Some(h) = self.head else { return Ok(x) };
        let d = width.context("head not valid at this site")?;
        ensure!(h < x.len() / d, "head out of range");
        Ok(&mut x[h * d..(h + 1) * d])
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    pub at: Site,
    pub op: String,
    #[serde(default)]
    pub values: Vec<f32>,
    #[serde(default)]
    pub indices: Option<Vec<usize>>,
    #[serde(default = "one")]
    pub coefficient: f32,
}
fn one() -> f32 {
    1.
}
impl Edit {
    fn selection(&self, n: usize) -> Result<Vec<usize>> {
        let ids = self.indices.clone().unwrap_or_else(|| (0..n).collect());
        ensure!(
            !ids.is_empty() && ids.iter().all(|&i| i < n),
            "invalid selection"
        );
        let mut seen = vec![false; n];
        for &i in &ids {
            ensure!(!seen[i], "duplicate index");
            seen[i] = true;
        }
        let c = self.coefficient;
        ensure!(c.is_finite(), "invalid coefficient");
        let v = &self.values;
        let op = self.op.as_str();
        if matches!(op, "patch" | "steer" | "project") {
            ensure!(
                v.len() == n && v.iter().all(|a| a.is_finite()),
                "expected a full vector for this site or head"
            );
        } else {
            ensure!(v.is_empty(), "unexpected values");
        }
        ensure!(
            matches!(op, "ablate" | "patch" | "scale" | "steer" | "project"),
            "unknown edit {op}"
        );
        if op == "project" {
            let denom = ids.iter().map(|&i| v[i].powi(2)).sum::<f32>();
            ensure!(
                denom > 0. && denom.is_finite(),
                "invalid projection direction"
            );
        }
        Ok(ids)
    }
    fn apply(&self, x: &mut [f32]) -> Result<()> {
        let ids = self.selection(x.len())?;
        let c = self.coefficient;
        let v = &self.values;
        let op = self.op.as_str();
        let projection = if op == "project" {
            let denom = ids.iter().map(|&i| v[i].powi(2)).sum::<f32>();
            ensure!(
                denom > 0. && denom.is_finite(),
                "invalid projection direction"
            );
            ids.iter().map(|&i| x[i] * v[i]).sum::<f32>() / denom
        } else {
            0.
        };
        for i in ids {
            x[i] = match op {
                "ablate" => 0.,
                "scale" => x[i] * c,
                "patch" => v[i],
                "steer" => x[i] + c * v[i],
                "project" => x[i] - c * projection * v[i],
                _ => bail!("unknown edit {op}"),
            };
            ensure!(x[i].is_finite(), "nonfinite edit");
        }
        Ok(())
    }
}

#[derive(Default, Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub text: Option<String>,
    pub token_ids: Option<Vec<u32>>,
    pub max_new_tokens: usize,
    pub capture: Vec<Site>,
    pub edits: Vec<Edit>,
    pub lens: bool,
    pub logits: bool,
    pub hidden: bool,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub target: Option<u32>,
}
impl Request {
    pub fn prompt(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            ..Self::default()
        }
    }
}
struct Trace<'a> {
    req: &'a Request,
    len: usize,
    pos: usize,
    layer: usize,
    captures: Vec<Value>,
    edits: usize,
    lens: Vec<Value>,
}
impl Trace<'_> {
    fn visit(&mut self, name: &str, x: &mut [f32], head_width: Option<usize>) -> Result<()> {
        if self.pos >= self.len {
            return Ok(());
        }
        let matches = |s: &Site| {
            s.layer == self.layer && s.site == name && s.position(self.len).ok() == Some(self.pos)
        };
        for e in &self.req.edits {
            if matches(&e.at) {
                e.apply(e.at.select(x, head_width)?)?;
                self.edits += 1;
            }
        }
        for (i, s) in self.req.capture.iter().enumerate() {
            if matches(s) {
                self.captures[i] =
                    json!({"at":s,"position":self.pos,"values":s.select(x,head_width)?});
            }
        }
        Ok(())
    }
}

impl Model {
    fn step(&self, id: u32, cache: &mut [Cache], trace: &mut Trace) -> Result<Vec<f32>> {
        let start = id as usize * self.width;
        let mut x = self.embedding[start..start + self.width].to_vec();
        let pos = trace.pos;
        if !self.pos.is_empty() {
            add(&mut x, &self.pos[pos * self.width..(pos + 1) * self.width]);
        }
        let d = self.dim;
        let kd = self.kv * d;
        let dev = &self.dev;
        for (i, (block, past)) in self.layers.iter().zip(cache).enumerate() {
            trace.layer = i;
            trace.visit("resid_pre", &mut x, None)?;
            let a = block.input.apply(&x);
            let (mut q, mut k, mut v) = match &block.attn {
                Attention::Fused(w) => {
                    let mut q = w.apply(dev, &a)?;
                    let v = q.split_off(self.width * 2);
                    let k = q.split_off(self.width);
                    (q, k, v)
                }
                Attention::Separate { q, k, v, norms } => {
                    let mut q = q.apply(dev, &a)?;
                    let mut k = k.apply(dev, &a)?;
                    self.rotate(&mut q, pos, norms.as_ref().map(|p| &p.0));
                    self.rotate(&mut k, pos, norms.as_ref().map(|p| &p.1));
                    (q, k, v.apply(dev, &a)?)
                }
            };
            trace.visit("q", &mut q, Some(d))?;
            trace.visit("k", &mut k, Some(d))?;
            trace.visit("v", &mut v, Some(d))?;
            past.k.extend(k);
            past.v.extend(v);
            let mut pattern = vec![0.; self.heads * (pos + 1)];
            let group = self.heads / self.kv;
            for (h, scores) in pattern.chunks_exact_mut(pos + 1).enumerate() {
                let offset = (h / group) * d;
                let query = &q[h * d..(h + 1) * d];
                for (s, key) in scores.iter_mut().zip(past.k.chunks_exact(kd)) {
                    *s = query
                        .iter()
                        .zip(&key[offset..offset + d])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / (d as f32).sqrt();
                }
                softmax(scores)?;
            }
            trace.visit("pattern", &mut pattern, Some(pos + 1))?;
            let mut z = vec![0.; q.len()];
            for (h, head) in z.chunks_exact_mut(d).enumerate() {
                let offset = (h / group) * d;
                for (&score, val) in pattern[h * (pos + 1)..].iter().zip(past.v.chunks_exact(kd)) {
                    for (a, b) in head.iter_mut().zip(&val[offset..offset + d]) {
                        *a += score * b
                    }
                }
            }
            trace.visit("z", &mut z, Some(d))?;
            let mut attn = block.output.apply(dev, &z)?;
            trace.visit("attn_out", &mut attn, None)?;
            add(&mut x, &attn);
            trace.visit("resid_mid", &mut x, None)?;
            let a = block.mid.apply(&x);
            let mut mlp = block.up.apply(dev, &a)?;
            if let Some(g) = &block.gate {
                for (u, g) in mlp.iter_mut().zip(g.apply(dev, &a)?) {
                    *u *= g / (1. + (-g).exp());
                }
            } else {
                for u in &mut mlp {
                    *u *= 0.5 * (1. + (0.7978846 * (*u + 0.044715 * u.powi(3))).tanh());
                }
            }
            trace.visit("mlp", &mut mlp, None)?;
            let mut out = block.down.apply(dev, &mlp)?;
            trace.visit("mlp_out", &mut out, None)?;
            add(&mut x, &out);
            trace.visit("resid_post", &mut x, None)?;
            if trace.req.lens && pos + 1 == trace.len {
                let scores = self.output.apply(dev, &self.norm.apply(&x))?;
                trace.lens.push(self.summary(&scores, trace.req)?);
            }
        }
        Ok(self.norm.apply(&x))
    }

    fn summary(&self, scores: &[f32], req: &Request) -> Result<Value> {
        let mut p = scores.to_vec();
        softmax(&mut p)?;
        let entropy = -p
            .iter()
            .filter(|&&a| a > 0.)
            .map(|&a| a as f64 * (a as f64).ln())
            .sum::<f64>();
        let k = req.top_k.unwrap_or(5).min(self.vocab);
        ensure!(k > 0, "top_k must be positive");
        let mut ids: Vec<_> = (0..self.vocab).collect();
        let by_logit = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
        ids.select_nth_unstable_by(k - 1, by_logit);
        ids.truncate(k);
        ids.sort_unstable_by(by_logit);
        let entry = |i: usize| json!({"id":i,"text":self.decode(&[i as u32]).ok(),"logit":scores[i],"probability":p[i]});
        Ok(
            json!({"entropy":entropy,"top":ids.into_iter().map(entry).collect::<Vec<_>>(),
        "target":req.target.map(|id|entry(id as usize))}),
        )
    }

    /// Scores refer to the last prompt token, even when generation is requested.
    pub fn run(&self, req: &Request) -> Result<Value> {
        let ids = match (&req.text, &req.token_ids) {
            (Some(t), None) => self.encode(t)?,
            (None, Some(v)) => v.clone(),
            _ => bail!("provide exactly one of text or token_ids"),
        };
        ensure!(
            !ids.is_empty()
                && ids.len() <= self.context
                && req.max_new_tokens.saturating_sub(1) <= self.context - ids.len(),
            "empty input or context exceeded"
        );
        ensure!(
            ids.iter()
                .chain(req.target.iter())
                .all(|&i| (i as usize) < self.vocab),
            "token out of vocabulary"
        );
        for s in req.capture.iter().chain(req.edits.iter().map(|e| &e.at)) {
            s.position(ids.len())?;
            ensure!(s.layer < self.layers.len(), "layer out of range");
        }
        if let Some(resident) = &self.resident {
            return self.run_device(req, &ids, resident);
        }
        let mut trace = Trace {
            req,
            len: ids.len(),
            pos: 0,
            layer: 0,
            captures: vec![Value::Null; req.capture.len()],
            edits: 0,
            lens: vec![],
        };
        let mut cache: Vec<Cache> = (0..self.layers.len()).map(|_| Cache::default()).collect();
        let mut x = vec![];
        for (i, &id) in ids.iter().enumerate() {
            trace.pos = i;
            x = self.step(id, &mut cache, &mut trace)?;
        }
        ensure!(
            trace.edits == req.edits.len() && !trace.captures.iter().any(Value::is_null),
            "unknown intervention or capture site"
        );
        let logits = self.output.apply(&self.dev, &x)?;
        let mut result = self.summary(&logits, req)?;
        let mut generated = vec![];
        let penalty = req.repetition_penalty.unwrap_or(1.);
        ensure!(
            penalty.is_finite() && penalty > 0.,
            "expected positive repetition penalty"
        );
        let mut seen = vec![false; self.vocab];
        for &token in &ids {
            seen[token as usize] = true;
        }
        let choose = |scores: &[f32], seen: &[bool]| {
            let adjusted = |i: usize| {
                if !seen[i] {
                    scores[i]
                } else if scores[i] < 0. {
                    scores[i] * penalty
                } else {
                    scores[i] / penalty
                }
            };
            (0..scores.len())
                .reduce(|a, b| if adjusted(b) > adjusted(a) { b } else { a })
                .unwrap() as u32
        };
        let mut next = choose(&logits, &seen);
        for i in 0..req.max_new_tokens {
            generated.push(next);
            seen[next as usize] = true;
            if self.eos.contains(&next) || i + 1 == req.max_new_tokens {
                break;
            }
            trace.pos += 1;
            let state = self.step(next, &mut cache, &mut trace)?;
            let scores = self.output.apply(&self.dev, &state)?;
            next = choose(&scores, &seen);
        }
        result["token_ids"] = json!(ids);
        result["generated_text"] = json!(self.decode(&generated).ok());
        result["generated_ids"] = json!(generated);
        result["model"] = self.info();
        result["captures"] = Value::Array(trace.captures);
        result["edits_applied"] = json!(trace.edits);
        if req.lens {
            result["lens"] = Value::Array(trace.lens);
        }
        if req.hidden {
            result["hidden"] = json!(x);
        }
        if req.logits {
            result["logits"] = json!(logits);
        }
        Ok(result)
    }

    /// Patch one or more corresponding sites, including a recipient-to-self control.
    pub fn experiment(
        &self,
        clean: &Request,
        corrupt: &Request,
        sites: &[Site],
        target: u32,
    ) -> Result<Value> {
        ensure!(
            !sites.is_empty() && clean.edits.is_empty() && corrupt.edits.is_empty(),
            "provide unedited inputs and at least one site"
        );
        let prepare = |r: &Request| Request {
            capture: sites.to_vec(),
            target: Some(target),
            max_new_tokens: 0,
            ..r.clone()
        };
        let donor = self.run(&prepare(clean))?;
        let mut req = prepare(corrupt);
        let baseline = self.run(&req)?;
        let patch = |src: &Value| -> Result<Vec<Edit>> {
            sites
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    Ok(Edit {
                        at: s.clone(),
                        op: "patch".into(),
                        indices: None,
                        coefficient: 1.,
                        values: serde_json::from_value(src["captures"][i]["values"].clone())?,
                    })
                })
                .collect()
        };
        req.edits = patch(&baseline)?;
        let control = self.run(&req)?;
        req.edits = patch(&donor)?;
        let patched = self.run(&req)?;
        let score = |v: &Value| v["target"]["logit"].as_f64().unwrap();
        let delta = score(&patched) - score(&baseline);
        let gap = score(&donor) - score(&baseline);
        Ok(
            json!({"clean":donor,"corrupt":baseline,"patched":patched,"identity":control,
        "delta":delta,"identity_delta":score(&control)-score(&baseline),
        "recovery":(gap.abs()>1e-8).then(||delta/gap)}),
        )
    }
    pub fn execute(&self, value: Value) -> Result<Value> {
        match value["op"].as_str() {
            Some("info") => Ok(self.info()),
            Some("graph") => Ok(self.graph()),
            Some("scan") => self.scan(
                &serde_json::from_value(value["clean"].clone())?,
                &serde_json::from_value(value["corrupt"].clone())?,
                &serde_json::from_value::<Vec<Site>>(value["sites"].clone())?,
                serde_json::from_value(value["target"].clone())?,
                serde_json::from_value::<Option<f32>>(value["coefficient"].clone())?.unwrap_or(1.),
            ),
            Some("encode") => Ok(json!(
                self.encode(value["text"].as_str().context("missing text")?)?
            )),
            Some("decode") => Ok(json!(self.decode(&serde_json::from_value::<Vec<u32>>(
                value["token_ids"].clone()
            )?)?)),
            Some("experiment") => self.experiment(
                &serde_json::from_value(value["clean"].clone())?,
                &serde_json::from_value(value["corrupt"].clone())?,
                &serde_json::from_value::<Vec<Site>>(value["sites"].clone())?,
                serde_json::from_value(value["target"].clone())?,
            ),
            Some(op) => bail!("unknown model operation {op}"),
            None => self.run(&serde_json::from_value(value)?),
        }
    }
}
