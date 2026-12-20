use llmintent_native::{call_tool, patch, readout, summarize_logits};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let state = [1., 2.];
    let weights = [1., 0., 0., 1.];
    let edited = patch(&state, Some(&[4., 5.]), &[0])?;
    for row in [&state[..], &edited[..]] {
        println!("{:?}", summarize_logits(&readout(row, &weights)?)?);
    }
    if let Some(python) = std::env::args_os().nth(1) {
        let result = call_tool(python, "li_compile", r#"{"text":"I hear a song \u266b"}"#)?;
        assert!(result.contains("auditory"));
        println!("{}", result);
    }
    Ok(())
}
