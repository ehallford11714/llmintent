use llmintent_native::{call_tool, mcp, tool_catalog, Model};
use serde_json::{json, Value};
use std::collections::HashSet;

fn run(name: &str, args: Value) -> anyhow::Result<Value> {
    Ok(serde_json::from_str(&call_tool(name, &args.to_string())?)?)
}

#[test]
fn entire_catalogue_and_agent_dispatch() -> anyhow::Result<()> {
    let mut names = HashSet::new();
    for item in tool_catalog() {
        let name = item["name"].as_str().unwrap();
        assert!(names.insert(name));
        if name == "li_run" {
            let demo = Model::demo("cpu")?;
            let r = demo.call_tool(name, &json!({"request":{"token_ids":[1,2]}}))?;
            assert!(r["top"].is_array());
            continue;
        }
        let mut args = json!({"text":"I want to hear music and write a song.","state":[1,2],"weights":[1,2,3,4]});
        if name == "li_anatomy" {
            args["draft"] = json!(true);
        }
        let r = run(name, args).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!r.is_null() && r.get("error").is_none(), "{name}");
    }
    assert_eq!(names.len(), 52);
    let agents = run("li_agents", json!({"run_all":true}))?;
    assert_eq!(agents["results"].as_object().unwrap().len(), 27);
    assert!(run("li_not_a_tool", json!({})).is_err());
    assert!(run("li_pipeline", json!({"backend":"tensorflow"})).is_err());
    assert!(run("li_high_value", json!({"real":true})).is_err());
    Ok(())
}
#[test]
fn measured_controls() -> anyhow::Result<()> {
    let m = Model::demo("cpu")?;
    let options =
        json!({"clean":[1,2,3],"corrupt":[3,2,1],"sites":[{"layer":1,"site":"resid_post"}]});
    let patch = m.call_tool("li_transplant", &options)?;
    assert_eq!(patch["identity_delta"], 0.);
    assert_eq!(patch["recovery"], 1.);
    let equal = m.call_tool("li_transplant", &json!({"clean":[1,2,3],"corrupt":[1,2,3]}))?;
    assert_eq!(equal["delta"], 0.);
    assert!(equal["recovery"].is_null());
    let shifts = m.call_tool("li_shift", &options)?;
    assert_eq!(shifts["series"][2]["distribution"]["total_variation"], 0.);
    assert!(
        shifts["series"][0]["distribution"]["total_variation"]
            .as_f64()
            .unwrap()
            > 0.
    );
    let autopsy = m.call_tool("li_autopsy", &options)?;
    assert!(autopsy["reconstruction_error"].as_f64().unwrap() < 1e-5);
    assert!(m
        .call_tool("li_dictionaries", &json!({"dictionary":[[1,2]]}))
        .is_err());
    let attention = m.call_tool("li_attention", &options)?;
    assert!(attention["decompose"]["mix_error"].as_f64().unwrap() < 1e-6);
    assert_eq!(run("li_groundtruth", json!({}))?["passed"], true);
    Ok(())
}

#[test]
fn text_reports_and_observations() -> anyhow::Result<()> {
    let r = run(
        "li_isolates",
        json!({"text":"I want coffee and I cannot wait"}),
    )?;
    assert_eq!(r[0]["confidence"], 0.907);
    assert_eq!(r[1]["confidence"], 0.907);
    assert_eq!(r[0]["typology"], "goal");
    assert_eq!(r[1]["typology"], "constraint");
    let r = run(
        "li_iv",
        json!({"text":"I want coffee","samples":[[0,0,0],[1,1,3],[2,2,6],[3,3,9]]}),
    )?;
    assert_eq!(r["iv"], 3.);
    assert_eq!(r["mock_iv"], false);
    let r = run(
        "li_tripartite_intent",
        json!({"text":"I hear a song","user_intent_score":-0.5,"actuation_score":-0.4}),
    )?;
    assert_eq!(r["mismatch_flags"][0], "over_refusal_from_user_model");
    Ok(())
}
#[test]
fn native_mcp() {
    let rpc = |method: &str, params: Value| {
        mcp::handle(&json!({"jsonrpc":"2.0","id":7,"method":method,"params":params})).unwrap()
    };
    assert_eq!(
        rpc("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .len(),
        52
    );
    assert_eq!(
        rpc("tools/call", json!({"name":"li_compile","arguments":{}}))["result"]["isError"],
        true
    );
    assert_eq!(
        rpc("tools/call", json!({"name":"missing"}))["error"]["code"],
        -32602
    );
    assert!(mcp::handle(&json!({"jsonrpc":"2.0","method":"notifications/initialized"})).is_none());
}
#[test]
fn resident_gpu_matches_cpu() -> anyhow::Result<()> {
    if std::env::var_os("LLMINTENT_TEST_GPU").is_none() {
        return Ok(());
    }
    let cpu = Model::demo("cpu")?;
    let gpu = Model::demo("gpu")?;
    let captures: Vec<_> = [
        "resid_pre",
        "q",
        "k",
        "v",
        "pattern",
        "z",
        "attn_out",
        "resid_mid",
        "mlp",
        "mlp_out",
        "resid_post",
    ]
    .iter()
    .map(|s| json!({"site":s,"layer":1}))
    .collect();
    for op in ["ablate", "scale", "project", "steer", "patch"] {
        let mut e = json!({"op":op,"at":{"site":"v","head":0,"layer":0,"position":0},"indices":[1],"coefficient":0.5});
        if matches!(op, "project" | "patch" | "steer") {
            e["values"] = json!([0.5, -0.25]);
        }
        let req = json!({"token_ids":[1,2,3],"lens":true,"hidden":true,"logits":true,"max_new_tokens":4,"repetition_penalty":1.1,
            "top_k":8,"target":2,"capture":captures,"edits":[e]});
        let a = cpu.execute(req.clone())?;
        let b = gpu.execute(req)?;
        assert_eq!(b["model"]["decoder"], "opencl-resident");
        assert_eq!(a["generated_ids"], b["generated_ids"]);
        assert_eq!(a["top"][0]["id"], b["top"][0]["id"]);
        assert!((a["entropy"].as_f64().unwrap() - b["entropy"].as_f64().unwrap()).abs() < 1e-5);
        let compare = |x: &Value, y: &Value| {
            let u = x.as_array().unwrap();
            let v = y.as_array().unwrap();
            assert_eq!(u.len(), v.len());
            for (x, y) in u.iter().zip(v) {
                assert!(
                    (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-5,
                    "{op} {x} {y}"
                );
            }
        };
        compare(&a["logits"], &b["logits"]);
        compare(&a["hidden"], &b["hidden"]);
        for i in 0..captures.len() {
            compare(&a["captures"][i]["values"], &b["captures"][i]["values"]);
        }
    }
    assert_eq!(gpu.call_tool("li_mechbench", &json!({}))?["passed"], true);
    Ok(())
}
