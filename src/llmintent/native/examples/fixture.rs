//! Generate a deterministic, tiny local checkpoint for downstream integration tests.
#[path = "../src/fixture.rs"]
mod checkpoint_data;
use std::{fs, path::Path};
pub fn write(dir: &Path) -> anyhow::Result<()> {
    let (cfg, file) = checkpoint_data::checkpoint();
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), cfg.to_string())?;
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
