use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// Call a named LLMIntent MCP tool using an installed Python interpreter.
/// Input is a JSON object, sent through stdin without shell interpolation.
/// The result is the tool's JSON payload. This launches one process per call.
pub fn call_tool(python: impl AsRef<Path>, name: &str, arguments: &str) -> io::Result<String> {
    if !name.starts_with("li_") || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected an li_ tool name",
        ));
    }
    let mut child = Command::new(python.as_ref())
        .args(["-X", "utf8", "-m", "llmintent.native", "call", name])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().expect("piped stdin");
    // Drain stdout/stderr while feeding large prompts, even if imports fail.
    let result = std::thread::scope(|scope| {
        let writer = scope.spawn(move || input.write_all(arguments.as_bytes()));
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(io::Error::other(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        writer
            .join()
            .map_err(|_| io::Error::other("stdin writer failed"))??;
        String::from_utf8(output.stdout).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    })?;
    Ok(result)
}
