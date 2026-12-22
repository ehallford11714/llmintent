use anyhow::{bail, Context, Result};
use llmintent_native::{devices, Model};
use std::io::{self, BufRead, Read};
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    match args.next().and_then(|x| x.into_string().ok()).as_deref() {
        Some("mcp") => llmintent_native::mcp::serve()?,
        Some("devices") => println!("{}", serde_json::to_string(&devices())?),
        Some("run") => {
            let dir = args.next().context("missing model directory")?;
            let device = args.next().unwrap_or_else(|| "cpu".into());
            let model = Model::load(dir, device.to_str().context("expected device")?)?;
            for line in io::stdin().lock().lines() {
                println!("{}", model.execute(serde_json::from_str(&line?)?)?);
            }
        }
        Some("call") => {
            let name = args.next().context("missing tool name")?;
            let mut input = String::new();
            io::stdin().read_to_string(&mut input)?;
            println!(
                "{}",
                llmintent_native::call_tool(name.to_str().context("expected name")?, &input)?
            );
        }
        _ => bail!(
            "usage: llmintent-engine devices | mcp | run DIR [cpu|gpu|gpu:N|auto] | call TOOL"
        ),
    }
    Ok(())
}
