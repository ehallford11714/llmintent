//! Local GPT-2, Qwen2, Qwen3 and Llama decoder models.
use crate::{
    compute::{Compute, Linear},
    weights::Weights,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{fs, path::Path};
use tokenizers::Tokenizer;

struct Norm {
    resident: Option<opencl3::memory::Buffer<f32>>,
    scale: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}
impl Norm {
    fn load(w: &mut Weights, name: &str, n: usize, eps: f32, gpt: bool) -> Result<Self> {
        Ok(Self {
            resident: None,
            scale: w.take(&format!("{name}.weight"), &[n])?,
            bias: w.bias(name, n, gpt)?,
            eps,
        })
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mean = if self.bias.is_empty() {
            0.
        } else {
            x.iter().sum::<f32>() / x.len() as f32
        };
        let variance = x.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / x.len() as f32;
        let inv = (variance + self.eps).sqrt().recip();
        x.iter()
            .enumerate()
            .map(|(i, a)| {
                (a - mean) * inv * self.scale[i] + self.bias.get(i).copied().unwrap_or_default()
            })
            .collect()
    }
}
// There is only one attention record per block. Keep the three projections together.
#[allow(clippy::large_enum_variant)]
enum Attention {
    Fused(Linear),
    Separate {
        q: Linear,
        k: Linear,
        v: Linear,
        norms: Option<(Norm, Norm)>,
    },
}
struct Block {
    input: Norm,
    attn: Attention,
    output: Linear,
    mid: Norm,
    up: Linear,
    gate: Option<Linear>,
    down: Linear,
}
#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Weights persist across calls. Every request starts with an independent KV cache.
pub struct Model {
    pub(crate) dev: Compute,
    resident: Option<inference::Resident>,
    kind: String,
    tokenizer: Option<Tokenizer>,
    embedding: Vec<f32>,
    pos: Vec<f32>,
    layers: Vec<Block>,
    norm: Norm,
    output: Linear,
    heads: usize,
    kv: usize,
    dim: usize,
    width: usize,
    theta: f32,
    context: usize,
    vocab: usize,
    eos: Vec<u32>,
}

impl Model {
    pub(crate) fn readout_row(&self, token: u32) -> Result<Vec<f32>> {
        self.output.row(&self.dev, token as usize)
    }
    pub(crate) fn attention_contribution(
        &self,
        layer: usize,
        head: usize,
        z: &[f32],
    ) -> Result<Vec<f32>> {
        let dim = self.dim;
        ensure!(
            layer < self.layers.len() && head < self.heads && z.len() == dim,
            "invalid head contribution"
        );
        let mut row = vec![0.; self.heads * dim];
        row[head * dim..(head + 1) * dim].copy_from_slice(z);
        let w = &self.layers[layer].output;
        let result = w.apply(&self.dev, &row)?;
        let baseline = w.apply(&self.dev, &vec![0.; row.len()])?;
        Ok(result.iter().zip(baseline).map(|(x, y)| x - y).collect())
    }
    pub fn load(dir: impl AsRef<Path>, device: &str) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg: Value = serde_json::from_slice(
            &fs::read(dir.join("config.json")).context("cannot read config.json")?,
        )?;
        Self::build(Some(dir), device, cfg, None)
    }
    /// Small deterministic offline demonstration, with no external checkpoint.
    pub fn demo(device: &str) -> Result<Self> {
        let (cfg, data) = crate::fixture::checkpoint();
        Self::build(None, device, cfg, Some(data))
    }
    fn build(dir: Option<&Path>, device: &str, cfg: Value, data: Option<Vec<u8>>) -> Result<Self> {
        let kind = cfg["model_type"].as_str().context("missing model_type")?;
        let gpt = kind == "gpt2";
        ensure!(
            matches!(kind, "gpt2" | "llama" | "qwen2" | "qwen3"),
            "unsupported model_type {kind}"
        );
        ensure!(
            cfg["quantization_config"].is_null()
                && cfg["use_sliding_window"] != true
                && cfg["add_cross_attention"] != true
                && cfg["scale_attn_weights"] != false
                && cfg["scale_attn_by_inverse_layer_idx"] != true,
            "unsupported attention or quantization settings"
        );
        ensure!(
            cfg["layer_types"]
                .as_array()
                .is_none_or(|a| a.iter().all(|v| v == "full_attention")),
            "only full attention supported"
        );
        let rope = &cfg["rope_parameters"];
        ensure!(
            cfg["rope_scaling"].is_null()
                && (rope.is_null() || rope["rope_type"] == "default")
                && cfg["partial_rotary_factor"].as_f64().unwrap_or(1.) == 1.,
            "scaled or partial RoPE unsupported"
        );
        ensure!(
            if gpt {
                cfg["activation_function"].as_str().unwrap_or("gelu_new") == "gelu_new"
            } else {
                cfg["hidden_act"].as_str().unwrap_or("silu") == "silu"
            },
            "unsupported MLP activation"
        );
        let size = |name: &str, alt: &str| -> Result<usize> {
            let v = cfg[name]
                .as_u64()
                .or_else(|| cfg[alt].as_u64())
                .with_context(|| format!("missing {name}"))?;
            ensure!((1..=i32::MAX as u64).contains(&v), "invalid {name}");
            Ok(v as usize)
        };
        let width = size("hidden_size", "n_embd")?;
        let vocab = size("vocab_size", "vocab_size")?;
        let count = size("num_hidden_layers", "n_layer")?;
        let heads = size("num_attention_heads", "n_head")?;
        let context = size("max_position_embeddings", "n_positions")?;
        let dim = if cfg["head_dim"].is_null() {
            ensure!(width.is_multiple_of(heads), "invalid head size");
            width / heads
        } else {
            size("head_dim", "head_dim")?
        };
        let kv = if cfg["num_key_value_heads"].is_null() {
            heads
        } else {
            size("num_key_value_heads", "num_key_value_heads")?
        };
        let inner = if gpt && cfg["n_inner"].is_null() {
            width.checked_mul(4).context("MLP overflow")?
        } else {
            size("intermediate_size", "n_inner")?
        };
        let qd = heads.checked_mul(dim).context("attention width overflow")?;
        ensure!(
            heads.is_multiple_of(kv)
                && if gpt {
                    qd == width && heads == kv
                } else {
                    dim.is_multiple_of(2)
                },
            "invalid grouped attention"
        );
        let kd = kv * dim;
        let theta = cfg["rope_theta"]
            .as_f64()
            .or_else(|| rope["rope_theta"].as_f64())
            .unwrap_or(10000.) as f32;
        let eps = cfg[if gpt {
            "layer_norm_epsilon"
        } else {
            "rms_norm_eps"
        }]
        .as_f64()
        .unwrap_or(if gpt { 1e-5 } else { 1e-6 }) as f32;
        ensure!(
            eps > 0. && theta > 0. && eps.is_finite() && theta.is_finite(),
            "invalid epsilon or rope theta"
        );
        let eos = match &cfg["eos_token_id"] {
            Value::Null => vec![],
            Value::Array(_) => serde_json::from_value(cfg["eos_token_id"].clone())?,
            n => vec![serde_json::from_value(n.clone())?],
        };
        let tokenizer = if let Some(tok) = dir
            .map(|root| root.join("tokenizer.json"))
            .filter(|p| p.is_file())
        {
            let mut t = Tokenizer::from_file(tok).map_err(|e| anyhow!("tokenizer: {e}"))?;
            t.with_padding(None)
                .with_truncation(None)
                .map_err(|e| anyhow!("{e}"))?;
            Some(t)
        } else {
            None
        };
        let dev = Compute::new(device)?;
        let mut w = match data {
            Some(bytes) => Weights::memory(&bytes)?,
            None => Weights::load(dir.context("model directory missing")?)?,
        };
        let embedding = w.take(
            if gpt {
                "wte.weight"
            } else {
                "model.embed_tokens.weight"
            },
            &[vocab, width],
        )?;
        let pos = if gpt {
            w.take("wpe.weight", &[context, width])?
        } else {
            vec![]
        };
        let norm = Norm::load(
            &mut w,
            if gpt { "ln_f" } else { "model.norm" },
            width,
            eps,
            gpt,
        )?;
        let output = if cfg["tie_word_embeddings"].as_bool().unwrap_or(gpt) {
            Linear::new(&dev, embedding.clone(), width, vec![])?
        } else {
            w.linear(&dev, "lm_head", width, vocab, false)?
        };
        let mut layers = Vec::new();
        for i in 0..count {
            let base = if gpt {
                format!("h.{i}")
            } else {
                format!("model.layers.{i}")
            };
            let key = |a: &str, b: &str| format!("{base}.{}", if gpt { a } else { b });
            let input = Norm::load(&mut w, &key("ln_1", "input_layernorm"), width, eps, gpt)?;
            let mid = Norm::load(
                &mut w,
                &key("ln_2", "post_attention_layernorm"),
                width,
                eps,
                gpt,
            )?;
            let attn = if gpt {
                Attention::Fused(w.linear(
                    &dev,
                    &format!("{base}.attn.c_attn"),
                    width,
                    width * 3,
                    true,
                )?)
            } else {
                let key = |a: &str| format!("{base}.self_attn.{a}");
                let norms = if kind == "qwen3" {
                    Some((
                        Norm::load(&mut w, &key("q_norm"), dim, eps, false)?,
                        Norm::load(&mut w, &key("k_norm"), dim, eps, false)?,
                    ))
                } else {
                    None
                };
                Attention::Separate {
                    q: w.linear(&dev, &key("q_proj"), width, qd, false)?,
                    k: w.linear(&dev, &key("k_proj"), width, kd, false)?,
                    v: w.linear(&dev, &key("v_proj"), width, kd, false)?,
                    norms,
                }
            };
            let output = w.linear(
                &dev,
                &key("attn.c_proj", "self_attn.o_proj"),
                qd,
                width,
                gpt,
            )?;
            let up = w.linear(&dev, &key("mlp.c_fc", "mlp.up_proj"), width, inner, gpt)?;
            let gate = if gpt {
                None
            } else {
                Some(w.linear(&dev, &format!("{base}.mlp.gate_proj"), width, inner, false)?)
            };
            let down = w.linear(&dev, &key("mlp.c_proj", "mlp.down_proj"), inner, width, gpt)?;
            layers.push(Block {
                input,
                attn,
                output,
                mid,
                up,
                gate,
                down,
            });
        }
        let mut model = Self {
            resident: None,
            dev,
            kind: kind.to_owned(),
            tokenizer,
            embedding,
            pos,
            layers,
            norm,
            output,
            heads,
            kv,
            dim,
            width,
            theta,
            context,
            vocab,
            eos,
        };
        model.prepare_device(cfg["tie_word_embeddings"].as_bool().unwrap_or(gpt))?;
        Ok(model)
    }
    pub fn info(&self) -> Value {
        json!({"model_type":self.kind,"layers":self.layers.len(),"heads":self.heads,"kv_heads":self.kv,"head_dim":self.dim,
        "hidden_size":self.width,"context":self.context,"vocab_size":self.vocab,"tokenizer":self.tokenizer.is_some(),"compute":self.dev.info(),"decoder":if self.resident.is_some(){"opencl-resident"}else{"cpu"}})
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .context("text requires tokenizer.json, or supply token_ids")?;
        Ok(tok
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .as_ref()
            .context("missing tokenizer.json")?
            .decode(ids, true)
            .map_err(|e| anyhow!("{e}"))
    }
    fn rotate(&self, x: &mut [f32], pos: usize, norm: Option<&Norm>) {
        for head in x.chunks_exact_mut(self.dim) {
            if let Some(n) = norm {
                head.copy_from_slice(&n.apply(head));
            }
            let (a, b) = head.split_at_mut(self.dim / 2);
            for (i, (u, v)) in a.iter_mut().zip(b).enumerate() {
                let (s, c) =
                    (pos as f32 / self.theta.powf((2 * i) as f32 / self.dim as f32)).sin_cos();
                (*u, *v) = (*u * c - *v * s, *v * c + *u * s);
            }
        }
    }
}
fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b
    }
}
fn softmax(x: &mut [f32]) -> Result<()> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for a in x.iter_mut() {
        *a = (*a - max).exp();
        sum += *a;
    }
    ensure!(sum.is_finite() && sum > 0., "nonfinite softmax");
    for a in x {
        *a /= sum;
    }
    Ok(())
}
#[path = "inference.rs"]
mod inference;
pub use inference::{Edit, Request, Site};
