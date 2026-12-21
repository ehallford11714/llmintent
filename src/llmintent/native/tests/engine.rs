#[path = "../examples/fixture.rs"]
mod fixture;
use llmintent_native::{call_tool, Compute, Model};
use serde_json::{json, Value};
#[test]
fn full_decoder() -> anyhow::Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "llmintent-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    fixture::write(&dir)?;
    let model = Model::load(&dir, "cpu")?;
    let request = json!({"token_ids":[1,2,3],"max_new_tokens":3,"logits":true,"lens":true,
        "capture":[{"layer":0,"site":"pattern","head":1}]});
    let r = model.execute(request.clone())?;
    assert_eq!(r["lens"][1]["top"], r["top"]);
    let sum: f64 = r["captures"][0]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .sum();
    assert!((sum - 1.).abs() < 1e-6);
    assert_eq!(r["top"][0]["id"], r["generated_ids"][0]);
    let mut prefix = vec![json!(1), json!(2), json!(3)];
    for id in r["generated_ids"].as_array().unwrap() {
        assert_eq!(
            model.execute(json!({"token_ids":prefix}))?["top"][0]["id"],
            *id
        );
        prefix.push(id.clone());
    }
    let intervention = json!({"op":"experiment","clean":{"token_ids":[3,2,1]},
        "corrupt":{"token_ids":[1,2,3]},"sites":[{"site":"resid_post","layer":1}],"target":1});
    let exp = model.execute(intervention.clone())?;
    let mut scan = intervention;
    scan["op"] = json!("scan");
    scan["coefficient"] = json!(0.);
    assert_eq!(model.execute(scan)?["effects"][0]["delta"], 0.);
    assert_eq!(model.graph()["edges"].as_array().unwrap().len(), 29);
    assert_eq!(exp["identity_delta"], 0.);
    assert_eq!(exp["clean"]["target"], exp["patched"]["target"]);
    assert_eq!(exp["recovery"], 1.);
    let changed=model.execute(json!({"token_ids":[1,2,3],"edits":[{"op":"ablate","at":{"site":"z","layer":0,"head":0}}],"logits":true}))?;
    assert_ne!(changed["logits"], r["logits"]);
    for bad in [
        json!({"text":"missing tokenizer"}),
        json!({"token_ids":[]}),
        json!({"token_ids":[8]}),
        json!({"token_ids":[1],"max_new_tokens":13}),
        json!({"token_ids":[1],"capture":[{"layer":1,"site":"bad"}]}),
        json!({"token_ids":[1],"capture":[{"layer":1,"site":"k","head":2}]}),
        json!({"token_ids":[1],"edits":[{"at":{"site":"v","layer":0},"op":"steer","values":[1]}]}),
    ] {
        assert!(model.execute(bad).is_err());
    }
    assert_eq!(r, model.execute(request)?);
    for file in ["config.json", "model.safetensors"] {
        std::fs::remove_file(dir.join(file))?;
    }
    std::fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn standalone_tools() -> anyhow::Result<()> {
    let r: Value = serde_json::from_str(&call_tool(
        "li_compile",
        r#"{"text":"I hear a song then see light"}"#,
    )?)?;
    assert!(r["regions"]
        .as_array()
        .unwrap()
        .contains(&json!("auditory")));
    assert_eq!(r["occupancy"]["vision"], 1.);
    assert!(call_tool("li_compile", "[]").is_err());
    assert!(Compute::new("invalid").is_err());
    let cpu = Compute::new("cpu")?;
    assert_eq!(cpu.readout(&[1., 2.], &[1., 0., 0., 1.])?, [1., 2.]);
    assert!(cpu.readout(&[1., 2.], &[1.]).is_err());
    if std::env::var_os("LLMINTENT_TEST_GPU").is_some() {
        let gpu = Compute::new("gpu")?;
        let w: Vec<_> = (0..201).map(|x| (x as f32).sin()).collect();
        let x = vec![1.; 67];
        for (a, b) in cpu.readout(&x, &w)?.iter().zip(gpu.readout(&x, &w)?) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(gpu.info()["gpu_dispatches"], 1);
    }
    Ok(())
}
