//! Local, data-only checkpoint reader. No downloads or model-provided code.
use crate::compute::{Compute, Linear};
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::Path,
};

pub(crate) struct Weights(HashMap<String, (Vec<usize>, Vec<f32>)>);
impl Weights {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut files = BTreeSet::new();
        if dir.join("model.safetensors").is_file() {
            files.insert("model.safetensors".to_owned());
        } else {
            let index: Value = serde_json::from_slice(
                &fs::read(dir.join("model.safetensors.index.json"))
                    .context("expected model.safetensors or its shard index")?,
            )?;
            for name in index["weight_map"]
                .as_object()
                .context("invalid weight map")?
                .values()
            {
                let f = name.as_str().context("invalid shard")?;
                ensure!(
                    f.ends_with(".safetensors") && !f.contains(['/', '\\', ':']),
                    "invalid shard name"
                );
                files.insert(f.to_owned());
            }
        }
        let mut tensors = HashMap::new();
        for name in files {
            let data = fs::read(dir.join(&name)).with_context(|| name.clone())?;
            Self::decode(&mut tensors, &data)?;
        }
        Ok(Self(tensors))
    }
    pub fn memory(data: &[u8]) -> Result<Self> {
        let mut tensors = HashMap::new();
        Self::decode(&mut tensors, data)?;
        Ok(Self(tensors))
    }
    fn decode(tensors: &mut HashMap<String, (Vec<usize>, Vec<f32>)>, data: &[u8]) -> Result<()> {
        for (key, t) in SafeTensors::deserialize(data)?.tensors() {
            if key.ends_with(".attn.bias")
                || key.ends_with(".masked_bias")
                || key.ends_with(".inv_freq")
            {
                continue;
            }
            let bytes = t.data();
            let values: Vec<f32> = match t.dtype() {
                Dtype::F32 => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v))
                    .collect(),
                Dtype::F16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| f16::from_le_bytes(*v).to_f32())
                    .collect(),
                Dtype::BF16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| bf16::from_le_bytes(*v).to_f32())
                    .collect(),
                _ => bail!("unsupported dtype for {key}"),
            };
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite tensor {key}"
            );
            let key = key.strip_prefix("transformer.").unwrap_or(&key).to_owned();
            ensure!(
                tensors.insert(key, (t.shape().to_vec(), values)).is_none(),
                "duplicate tensor"
            );
        }
        Ok(())
    }
    pub fn take(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let (shape, w) = self
            .0
            .remove(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(shape == dims, "{name} expected {dims:?}, got {shape:?}");
        Ok(w)
    }
    pub fn bias(&mut self, name: &str, n: usize, required: bool) -> Result<Vec<f32>> {
        let key = format!("{name}.bias");
        if !required && !self.0.contains_key(&key) {
            return Ok(vec![]);
        }
        self.take(&key, &[n])
    }
    pub fn linear(
        &mut self,
        dev: &Compute,
        name: &str,
        ni: usize,
        no: usize,
        conv: bool,
    ) -> Result<Linear> {
        let dims = if conv { [ni, no] } else { [no, ni] };
        let mut w = self.take(&format!("{name}.weight"), &dims)?;
        if conv {
            let mut dst = vec![0.; w.len()];
            for (i, col) in w.chunks_exact(no).enumerate() {
                for (j, &v) in col.iter().enumerate() {
                    dst[j * ni + i] = v;
                }
            }
            w = dst;
        }
        Linear::new(dev, w, ni, self.bias(name, no, conv)?)
    }
}
