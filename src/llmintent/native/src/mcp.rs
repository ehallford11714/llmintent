//! Native newline-delimited JSON-RPC over stdio. Keep stdout protocol-only.
use crate::tools::{dispatch, tool_catalog, CATALOG};
use anyhow::Result;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn failure(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

pub fn handle(msg: &Value) -> Option<Value> {
    let id = &msg["id"];
    if msg["jsonrpc"] != "2.0" || !msg["method"].is_string() {
        return Some(failure(id, -32600, "Invalid Request"));
    }
    msg.get("id")?;
    let p = &msg["params"];
    let result = match msg["method"].as_str()? {
        "initialize" => {
            let protocol = p["protocolVersion"]
                .as_str()
                .filter(|v| ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"].contains(v))
                .unwrap_or("2025-06-18");
            json!({"protocolVersion":protocol,"serverInfo":{"name":"llmintent-native","version":env!("CARGO_PKG_VERSION")},
                "capabilities":{"resources":{},"tools":{},"prompts":{}},
                "instructions":"Use a local checkpoint directory for model measurements. Offline demonstrations and lexical priors do not establish a model mechanism."})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools":tool_catalog()}),
        "tools/call" => {
            let Some(name) = p["name"].as_str() else {
                return Some(failure(id, -32602, "Expected a tool name"));
            };
            if !tool_catalog().iter().any(|t| t["name"] == name) {
                return Some(failure(id, -32602, "Unknown tool"));
            }
            let args = p.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match dispatch(name, &args, None) {
                Ok(value) => {
                    json!({"content":[{"type":"text","text":value.to_string()}],"isError":false})
                }
                Err(e) => {
                    json!({"content":[{"type":"text","text":format!("{e:#}")}],"isError":true})
                }
            }
        }
        "resources/list" => {
            json!({"resources":[{"name":"LLMIntent anatomy atlas","uri":"anatomy://atlas","mimeType":"application/json"}]})
        }
        "resources/read" if p["uri"] == "anatomy://atlas" => {
            json!({"contents":[{"uri":p["uri"],"mimeType":"application/json","text":json!({"regions":CATALOG["regions"]}).to_string()}]})
        }
        "prompts/list" => {
            json!({"prompts":[{"name":"anatomy_report","description":"Map a prompt onto the region atlas","arguments":[{"name":"text","required":true}]}]})
        }
        "prompts/get" if p["name"] == "anatomy_report" => {
            let Some(text) = p["arguments"]["text"].as_str() else {
                return Some(failure(id, -32602, "Expected text"));
            };
            json!({"messages":[{"role":"user","content":{"type":"text","text":format!("Run li_anatomy and li_draft on the following text. Separate lexical priors from model evidence.\n{text}")}}]})
        }
        "prompts/get" | "resources/read" => {
            return Some(failure(id, -32602, "Unknown resource or prompt"))
        }
        _ => return Some(failure(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}
pub fn serve() -> Result<()> {
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let response = match serde_json::from_str(&line?) {
            Ok(v) => handle(&v),
            Err(_) => Some(failure(&Value::Null, -32700, "Parse error")),
        };
        if let Some(value) = response {
            writeln!(out, "{value}")?;
            out.flush()?;
        }
    }
    Ok(())
}
