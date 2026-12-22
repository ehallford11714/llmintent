//! Resident OpenCL decoder. The queue is in order. Only requested captures,
//! compact reports, generated IDs and explicitly requested rows leave it.
use super::*;
use crate::compute::Gpu;
use opencl3::{kernel::ExecuteKernel, memory::Buffer, types::CL_BLOCKING};
type Buf = Buffer<f32>;

pub(crate) struct Resident {
    // Tied embeddings borrow the resident output projection.
    table: Option<Buf>,
    positions: Option<Buf>,
}
impl Norm {
    fn upload(&mut self, g: &Gpu) -> Result<()> {
        let mut packed = self.scale.clone();
        packed.extend(&self.bias);
        self.resident = Some(g.upload(&packed)?);
        Ok(())
    }
}

struct Dispatch<'a> {
    g: &'a Gpu,
    dev: &'a Compute,
}
macro_rules! launch {
    ($ctx:expr,$name:literal,$groups:expr,$($arg:expr),+ $(,)?) => {{
        let count=($groups).checked_mul(64usize).context("work size overflow")?;
        let kernel=&$ctx.g.kernels[$name];
        // Arguments follow the kernel signature in decoder.cl. All buffers
        // belong to this context and the queue retains them through execution.
        unsafe { ExecuteKernel::new(kernel)$(.set_arg($arg))+
            .set_global_work_size(count).set_local_work_size(64)
            .enqueue_nd_range(&$ctx.g.queue)?; }
        $ctx.dev.launches.set($ctx.dev.launches.get()+1);
    }}
}
fn groups(n: usize) -> usize {
    n.div_ceil(64)
}
fn read(g: &Gpu, src: &Buf, start: usize, n: usize) -> Result<Vec<f32>> {
    let mut y = vec![0.; n];
    // CL_BLOCKING keeps the host slice alive until the queue is done.
    unsafe {
        g.queue
            .enqueue_read_buffer(src, CL_BLOCKING, start * 4, &mut y, &[])?;
    }
    Ok(y)
}
impl Dispatch<'_> {
    fn dense(&self, w: &Linear, x: &Buf, y: &Buf) -> Result<()> {
        let cols = u32::try_from(w.cols)?;
        let weights = w.buffer()?;
        let bias = u32::from(w.has_bias());
        launch!(self, "dense", w.rows, weights, x, y, &cols, &bias);
        Ok(())
    }
    fn norm(&self, n: &Norm, x: &Buf, y: &Buf, heads: usize) -> Result<()> {
        let weights = n.resident.as_ref().context("missing GPU normalization")?;
        let width = u32::try_from(n.scale.len())?;
        let centered = u32::from(!n.bias.is_empty());
        launch!(
            self,
            "normalize",
            heads,
            x,
            y,
            weights,
            &width,
            &n.eps,
            &centered
        );
        Ok(())
    }
    fn visit(
        &self,
        tr: &mut Trace,
        name: &str,
        buf: &Buf,
        n: usize,
        head: Option<usize>,
    ) -> Result<()> {
        if tr.pos >= tr.len || (tr.req.edits.is_empty() && tr.req.capture.is_empty()) {
            return Ok(());
        }
        let matches = |s: &Site| {
            s.layer == tr.layer && s.site == name && s.position(tr.len).ok() == Some(tr.pos)
        };
        let span = |s: &Site| -> Result<(usize, usize)> {
            if let Some(h) = s.head {
                let width = head.context("head not valid at this site")?;
                ensure!(h < n / width, "head out of range");
                Ok((h * width, width))
            } else {
                Ok((0, n))
            }
        };
        for edit in &tr.req.edits {
            if !matches(&edit.at) {
                continue;
            }
            let (start, len) = span(&edit.at)?;
            let mut mask = vec![0.; len];
            for i in edit.selection(len)? {
                mask[i] = 1.;
            }
            let code = match edit.op.as_str() {
                "ablate" => 0u32,
                "scale" => 1,
                "patch" => 2,
                "steer" => 3,
                "project" => 4,
                _ => bail!("invalid edit"),
            };
            let values = self.g.upload(if edit.values.is_empty() {
                &mask
            } else {
                &edit.values
            })?;
            let mask = self.g.upload(&mask)?;
            launch!(
                self,
                "intervene",
                1usize,
                buf,
                &values,
                &mask,
                &(start as u32),
                &(len as u32),
                &code,
                &edit.coefficient
            );
            tr.edits += 1;
        }
        for (i, s) in tr.req.capture.iter().enumerate() {
            if !matches(s) {
                continue;
            }
            let (start, len) = span(s)?;
            let data = read(self.g, buf, start, len)?;
            ensure!(data.iter().all(|v| v.is_finite()), "nonfinite activation");
            tr.captures[i] = json!({"at":s,"position":tr.pos,"values":data});
        }
        Ok(())
    }
}

struct Work {
    x: Buf,
    norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    fused: Buf,
    pattern: Buf,
    z: Buf,
    update: Buf,
    up: Buf,
    gate: Buf,
    logits: Buf,
    scratch: Buf,
    report: Buf,
    cache: Vec<(Buf, Buf)>,
}
impl Work {
    fn new(m: &Model, g: &Gpu, t: usize, k: usize) -> Result<Self> {
        let n = m.width;
        let qd = m.heads * m.dim;
        let kd = m.kv * m.dim;
        let inner = m.layers[0].up.rows;
        let capacity = t.checked_mul(kd).context("KV size overflow")?;
        let mut cache = Vec::with_capacity(m.layers.len());
        for _ in &m.layers {
            cache.push((g.alloc(capacity)?, g.alloc(capacity)?));
        }
        Ok(Self {
            x: g.alloc(n)?,
            norm: g.alloc(n)?,
            q: g.alloc(qd)?,
            k: g.alloc(kd)?,
            v: g.alloc(kd)?,
            fused: g.alloc(n.checked_mul(3).context("width overflow")?)?,
            pattern: g.alloc(t.checked_mul(m.heads).context("pattern too large")?)?,
            z: g.alloc(qd)?,
            update: g.alloc(n)?,
            up: g.alloc(inner)?,
            gate: g.alloc(inner)?,
            logits: g.alloc(m.vocab)?,
            scratch: g.alloc(m.vocab)?,
            report: g.alloc(4 + 3 * k)?,
            cache,
        })
    }
    fn summary(&self, m: &Model, d: &Dispatch, req: &Request) -> Result<Value> {
        let k = req.top_k.unwrap_or(5).min(m.vocab);
        let target = req.target.unwrap_or(u32::MAX);
        launch!(
            d,
            "report",
            1usize,
            &self.logits,
            &self.scratch,
            &self.report,
            &(m.vocab as u32),
            &(k as u32),
            &target
        );
        let data = read(
            d.g,
            &self.report,
            0,
            1 + 3 * (k + usize::from(req.target.is_some())),
        )?;
        ensure!(data[0].is_finite(), "nonfinite GPU scores");
        let mut entries = vec![];
        for chunk in data[1..].as_chunks::<3>().0 {
            let id = chunk[0].to_bits();
            ensure!(
                (id as usize) < m.vocab && chunk[1].is_finite() && chunk[2].is_finite(),
                "invalid GPU report"
            );
            entries.push(json!({"id":id,"text":m.decode(&[id]).ok(),"logit":chunk[1],"probability":chunk[2]}));
        }
        let target = if req.target.is_some() {
            entries.pop()
        } else {
            None
        };
        Ok(json!({"entropy":data[0],"top":entries,"target":target}))
    }
    fn step(&self, m: &Model, d: &Dispatch, r: &Resident, tr: &mut Trace, id: u32) -> Result<()> {
        let width = m.width;
        let n = width as u32;
        let dim = m.dim;
        let qd = dim * m.heads;
        let kd = dim * m.kv;
        let group = (m.heads / m.kv) as u32;
        let t = (tr.pos + 1) as u32;
        let pos = tr.pos as u32;
        let table = match &r.table {
            Some(b) => b,
            None => m.output.buffer()?,
        };
        let positions = r.positions.as_ref().unwrap_or(table);
        launch!(
            d,
            "embedding",
            groups(width),
            table,
            positions,
            &self.x,
            &id,
            &pos,
            &n,
            &u32::from(r.positions.is_some())
        );
        for (i, b) in m.layers.iter().enumerate() {
            tr.layer = i;
            d.visit(tr, "resid_pre", &self.x, width, None)?;
            d.norm(&b.input, &self.x, &self.norm, 1)?;
            match &b.attn {
                Attention::Fused(w) => {
                    d.dense(w, &self.norm, &self.fused)?;
                    launch!(
                        d,
                        "unpack",
                        groups(width),
                        &self.fused,
                        &self.q,
                        &self.k,
                        &self.v,
                        &n
                    );
                }
                Attention::Separate { q, k, v, norms } => {
                    d.dense(q, &self.norm, &self.q)?;
                    d.dense(k, &self.norm, &self.k)?;
                    d.dense(v, &self.norm, &self.v)?;
                    if let Some((qn, kn)) = norms {
                        d.norm(qn, &self.q, &self.q, m.heads)?;
                        d.norm(kn, &self.k, &self.k, m.kv)?;
                    }
                    for (row, len) in [(&self.q, qd), (&self.k, kd)] {
                        launch!(
                            d,
                            "rotary",
                            groups(len / 2),
                            row,
                            &(len as u32),
                            &(dim as u32),
                            &m.theta,
                            &pos
                        );
                    }
                }
            }
            d.visit(tr, "q", &self.q, qd, Some(dim))?;
            d.visit(tr, "k", &self.k, kd, Some(dim))?;
            d.visit(tr, "v", &self.v, kd, Some(dim))?;
            let (keys, values) = &self.cache[i];
            launch!(
                d,
                "remember",
                groups(kd),
                &self.k,
                &self.v,
                keys,
                values,
                &(kd as u32),
                &pos
            );
            launch!(
                d,
                "attention",
                m.heads,
                &self.q,
                keys,
                &self.pattern,
                &(dim as u32),
                &(kd as u32),
                &group,
                &t
            );
            d.visit(
                tr,
                "pattern",
                &self.pattern,
                m.heads * t as usize,
                Some(t as usize),
            )?;
            launch!(
                d,
                "mix_values",
                groups(qd),
                &self.pattern,
                values,
                &self.z,
                &(dim as u32),
                &(kd as u32),
                &group,
                &t,
                &(qd as u32)
            );
            d.visit(tr, "z", &self.z, qd, Some(dim))?;
            d.dense(&b.output, &self.z, &self.update)?;
            d.visit(tr, "attn_out", &self.update, width, None)?;
            launch!(d, "residual", groups(width), &self.x, &self.update, &n);
            d.visit(tr, "resid_mid", &self.x, width, None)?;
            d.norm(&b.mid, &self.x, &self.norm, 1)?;
            d.dense(&b.up, &self.norm, &self.up)?;
            if let Some(gate) = &b.gate {
                d.dense(gate, &self.norm, &self.gate)?;
            }
            let inner = b.up.rows;
            launch!(
                d,
                "activate",
                groups(inner),
                &self.up,
                &self.gate,
                &(inner as u32),
                &u32::from(b.gate.is_some())
            );
            d.visit(tr, "mlp", &self.up, inner, None)?;
            d.dense(&b.down, &self.up, &self.update)?;
            d.visit(tr, "mlp_out", &self.update, width, None)?;
            launch!(d, "residual", groups(width), &self.x, &self.update, &n);
            d.visit(tr, "resid_post", &self.x, width, None)?;
            if tr.req.lens && tr.pos + 1 == tr.len {
                d.norm(&m.norm, &self.x, &self.norm, 1)?;
                d.dense(&m.output, &self.norm, &self.logits)?;
                tr.lens.push(self.summary(m, d, tr.req)?);
            }
        }
        if tr.pos + 1 >= tr.len && !(tr.pos + 1 == tr.len && tr.req.lens) {
            d.norm(&m.norm, &self.x, &self.norm, 1)?;
            d.dense(&m.output, &self.norm, &self.logits)?;
        }
        Ok(())
    }
}

impl Model {
    pub(crate) fn prepare_device(&mut self, tied: bool) -> Result<()> {
        let Some(g) = &self.dev.gpu else {
            return Ok(());
        };
        self.norm.upload(g)?;
        for b in &mut self.layers {
            b.input.upload(g)?;
            b.mid.upload(g)?;
            if let Attention::Separate {
                norms: Some((q, k)),
                ..
            } = &mut b.attn
            {
                q.upload(g)?;
                k.upload(g)?;
            }
        }
        self.resident = Some(Resident {
            table: if tied {
                None
            } else {
                Some(g.upload(&self.embedding)?)
            },
            positions: if self.pos.is_empty() {
                None
            } else {
                Some(g.upload(&self.pos)?)
            },
        });
        self.embedding = Vec::new();
        self.pos = Vec::new();
        Ok(())
    }

    pub(super) fn run_device(&self, req: &Request, ids: &[u32], r: &Resident) -> Result<Value> {
        let g = self.dev.gpu.as_ref().context("GPU missing")?;
        let d = Dispatch { g, dev: &self.dev };
        let penalty = req.repetition_penalty.unwrap_or(1.);
        ensure!(
            penalty.is_finite() && penalty > 0.,
            "expected positive repetition penalty"
        );
        let k = req.top_k.unwrap_or(5).min(self.vocab);
        ensure!(k > 0, "top_k must be positive");
        let work = Work::new(self, g, ids.len() + req.max_new_tokens.saturating_sub(1), k)?;
        let mut tr = Trace {
            req,
            len: ids.len(),
            pos: 0,
            layer: 0,
            captures: vec![Value::Null; req.capture.len()],
            edits: 0,
            lens: vec![],
        };
        for (i, &id) in ids.iter().enumerate() {
            tr.pos = i;
            work.step(self, &d, r, &mut tr, id)?;
        }
        ensure!(
            tr.edits == req.edits.len() && !tr.captures.iter().any(Value::is_null),
            "unknown intervention or capture site"
        );
        let mut result = work.summary(self, &d, req)?;
        if req.logits {
            result["logits"] = json!(read(g, &work.logits, 0, self.vocab)?);
        }
        if req.hidden {
            result["hidden"] = json!(read(g, &work.norm, 0, self.width)?);
        }
        let mut generated = vec![];
        if req.max_new_tokens > 0 {
            let mut seen = vec![0.; self.vocab];
            for &id in ids {
                seen[id as usize] = 1.;
            }
            let mut mask = g.alloc(self.vocab)?;
            // One initial upload. predict updates the seen-token mask in place.
            unsafe {
                g.queue
                    .enqueue_write_buffer(&mut mask, CL_BLOCKING, 0, &seen, &[])?;
            }
            for i in 0..req.max_new_tokens {
                launch!(
                    d,
                    "predict",
                    1usize,
                    &work.logits,
                    &mask,
                    &work.report,
                    &(self.vocab as u32),
                    &penalty
                );
                let next = read(g, &work.report, 0, 1)?[0].to_bits();
                ensure!((next as usize) < self.vocab, "invalid GPU prediction");
                generated.push(next);
                if i + 1 == req.max_new_tokens || self.eos.contains(&next) {
                    break;
                }
                tr.pos += 1;
                work.step(self, &d, r, &mut tr, next)?;
            }
        }
        result["token_ids"] = json!(ids);
        result["generated_text"] = json!(self.decode(&generated).ok());
        result["generated_ids"] = json!(generated);
        result["model"] = self.info();
        result["captures"] = Value::Array(tr.captures);
        result["edits_applied"] = json!(tr.edits);
        if req.lens {
            result["lens"] = Value::Array(tr.lens);
        }
        Ok(result)
    }
}
