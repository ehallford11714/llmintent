//! Generate a deterministic, tiny local checkpoint for downstream integration tests.
use serde_json::json;
use std::{fs, path::Path};

pub fn write(dir: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(
        dir.join("config.json"),
        json!({"model_type":"gpt2","vocab_size":8,"n_positions":12,
        "n_layer":2,"n_embd":4,"n_head":2,"n_inner":6})
        .to_string(),
    )?;
    let mut header = json!({});
    let mut data = vec![];
    let mut add = |name: &str, shape: &[usize]| {
        let start = data.len();
        for _ in 0..shape.iter().product::<usize>() {
            let v = if name.contains("ln_") && name.ends_with("weight") {
                1.
            } else {
                (((data.len() / 4 + 1) as f32) * 0.73).sin() * 0.3
            };
            data.extend(v.to_le_bytes());
        }
        header[name] = json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]});
    };
    add("wte.weight", &[8, 4]);
    add("wpe.weight", &[12, 4]);
    for i in 0..2 {
        for (name, n, m) in [
            ("attn.c_attn", 4, 12),
            ("attn.c_proj", 4, 4),
            ("mlp.c_fc", 4, 6),
            ("mlp.c_proj", 6, 4),
        ] {
            add(&format!("h.{i}.{name}.weight"), &[n, m]);
            add(&format!("h.{i}.{name}.bias"), &[m]);
        }
        for name in ["ln_1", "ln_2"] {
            add(&format!("h.{i}.{name}.weight"), &[4]);
            add(&format!("h.{i}.{name}.bias"), &[4]);
        }
    }
    add("ln_f.weight", &[4]);
    add("ln_f.bias", &[4]);
    let mut bytes = serde_json::to_vec(&header)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let mut file = (bytes.len() as u64).to_le_bytes().to_vec();
    file.extend(bytes);
    file.extend(data);
    fs::write(dir.join("model.safetensors"), file)?;
    Ok(())
}

#[allow(dead_code)]
fn main() -> anyhow::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("provide an empty test directory");
    write(Path::new(&path))
}
