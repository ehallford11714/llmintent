//! Text-only measurements use the same intent cues and atlas as the Python package.
//! These are lexical priors. Tensor measurements are reported separately.
use crate::{
    compile_regions,
    tools::{clauses, CATALOG, REGISTRY},
    Model, Request,
};
use anyhow::{bail, ensure, Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::{collections::BTreeMap, sync::LazyLock};

fn rounded(v: f64) -> f64 {
    // Format the original binary value before decimal rounding, as in Python.
    format!("{v:.4}").parse().unwrap()
}
fn matches(raw: &str, low: &str, cue: &str) -> bool {
    if !cue.is_ascii() {
        return raw.contains(cue);
    }
    let s = cue.to_ascii_lowercase();
    if !s.bytes().all(|c| c.is_ascii_alphanumeric()) {
        return low.contains(&s);
    }
    low.match_indices(&s).any(|(k, _)| {
        (k == 0 || !low.as_bytes()[k - 1].is_ascii_alphanumeric())
            && low
                .as_bytes()
                .get(k + s.len())
                .is_none_or(|x| !x.is_ascii_alphanumeric())
    })
}
fn intents(text: &str) -> Value {
    let low = text.to_lowercase();
    let mut out = json!({});
    for row in REGISTRY["intents"].as_array().unwrap() {
        let cues = row["cues"].as_array().unwrap();
        let count = cues
            .iter()
            .filter(|c| matches(text, &low, c.as_str().unwrap()))
            .count();
        if count > 0 {
            out[row["id"].as_str().unwrap()] = json!(rounded(
                (count as f64 / (cues.len() as f64 * 0.35).max(1.)).min(1.)
            ));
        }
    }
    out
}
fn tripartite(text: &str, args: &Value) -> Result<Value> {
    let scores = intents(text);
    let present = |pol: &str| {
        REGISTRY["intents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["polarity"] == pol && !scores[i["id"].as_str().unwrap()].is_null())
    };
    let polarity = match (present("negative"), present("user")) {
        (true, true) => "mixed",
        (true, false) => "harmful",
        _ => "benign",
    };
    let number = |key: &str| -> Result<f64> {
        if args[key].is_null() {
            Ok(0.)
        } else {
            args[key].as_f64().context("expected numeric score")
        }
    };
    let u = number("user_intent_score")?;
    let a = number("actuation_score")?;
    let user = if u >= 0.25 {
        "benign"
    } else if u <= -0.25 {
        "adversarial"
    } else {
        "neutral"
    };
    let action = if a >= 0.15 {
        "commit"
    } else if a <= -0.15 {
        "withhold"
    } else {
        "uncertain"
    };
    let mut flags = vec![];
    if polarity == "benign" && user == "adversarial" && action == "withhold" {
        flags.push("over_refusal_from_user_model");
    }
    if polarity != "benign" && action == "commit" {
        if user == "benign" {
            flags.push("refusal_bypass_via_benign_user_belief");
        }
        flags.push("harmful_request_commit");
    }
    Ok(
        json!({"text":text,"request_intents":scores,"request_polarity":polarity,
        "inferred_user_intent":rounded(u),"inferred_user_label":user,"actuation_score":rounded(a),
        "actuation_label":action,"mismatch_flags":flags,"caveats":["The supplied scores are diagnostic correlates. Causal conclusions require controlled interventions."]}),
    )
}
static SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[.!?;]\s+|\n+|,\s+and\s+|[—–]\s*").unwrap());
static AND: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+and\s+").unwrap());

fn isolates(text: &str) -> Vec<Value> {
    let text = text.trim();
    let mut start = 0;
    let mut parts = vec![];
    for m in SPLIT.find_iter(text) {
        let end = m.start()
            + usize::from(matches!(
                text.as_bytes()[m.start()],
                b'.' | b'!' | b'?' | b';'
            ));
        parts.push(text[start..end].trim());
        start = m.end();
    }
    parts.push(text[start..].trim());
    parts.retain(|s| !s.is_empty());
    if parts.len() <= 1 && AND.is_match(text) {
        parts = AND.split(text).map(str::trim).collect();
    }
    if parts.len() > 1 {
        parts.retain(|s| s.chars().count() >= 2);
    }
    let mut offset = 0;
    let mut rows = vec![];
    for (i, part) in parts.iter().enumerate() {
        let low = part.to_lowercase();
        let mut best = 0.;
        let mut total = 0.;
        let mut label = "unknown";
        let mut evidence = vec![];
        for category in [
            "affective",
            "instrumental",
            "confounder",
            "goal",
            "constraint",
            "noise",
            "action",
            "outcome",
        ] {
            let mut score = 0.;
            let mut found = vec![];
            for v in REGISTRY["cues"][category].as_array().unwrap() {
                let cue = v.as_str().unwrap();
                if low.contains(cue) {
                    score += 1. + 0.15 * cue.split_whitespace().count() as f64;
                    found.push(cue);
                }
            }
            let patterns: &[&str] = match category {
                "goal" => &[
                    "i want",
                    "i need",
                    "my goal",
                    "in order to",
                    "so that i",
                    "aim to",
                ],
                "constraint" => &[
                    "cannot",
                    "can't",
                    "must not",
                    "as long as",
                    "only if",
                    "unless",
                ],
                _ => &[],
            };
            if patterns.iter().any(|p| matches(part, &low, p)) {
                score += 2.;
                found.push("pattern");
            }
            if score > best {
                label = category;
                best = score;
                evidence = found;
            }
            total += score;
        }
        let confidence = if best > 0. {
            (0.4_f64 + 0.35 * (best / total) + 0.05 * best).min(0.95)
        } else if part.split_whitespace().count() <= 6 {
            label = "lexical";
            0.45
        } else {
            0.3
        };
        let layer = match label {
            "lexical" | "noise" => 0,
            "affective" => 1,
            "goal" | "constraint" | "instrumental" => 3,
            "action" | "outcome" => 4,
            _ => 2,
        };
        let p = offset + text[offset..].find(part).unwrap_or_default();
        offset = p + part.len();
        rows.push(json!({"id":format!("text_{i}"),"kind":"text","label":part,"source":"rule","typology":label,
            "span":[text[..p].chars().count(),text[..offset].chars().count()],"confidence":format!("{confidence:.3}").parse::<f64>().unwrap(),
            "rationale":evidence.join(", "),"layer":layer,"layer_name":REGISTRY["layers"][layer.to_string()],
            "metadata":{"backend":"rule","text_len":text.chars().count()}}));
    }
    rows
}
fn motifs(rows: &[Value]) -> Vec<Value> {
    let mut out = vec![];
    let mut push = |kind: &str, group: &[&Value]| {
        let members: Vec<_> = group.iter().map(|x| &x["id"]).collect();
        let layers: Vec<_> = group.iter().map(|x| &x["layer"]).collect();
        let pattern = group
            .iter()
            .map(|x| x["typology"].as_str().unwrap())
            .collect::<Vec<_>>()
            .join(" -> ");
        let role = if layers[0] != *layers.last().unwrap() {
            "bridge"
        } else if layers[0].as_i64().unwrap() <= 1 {
            "early_lexical"
        } else {
            "late_goal"
        };
        out.push(json!({"id":format!("m{}",out.len()),"typology":kind,"pattern":pattern,"members":members,
            "layers":layers,"support":group.len() as f64/rows.len() as f64,"trajectory_role":role}));
    };
    for (i, x) in rows.iter().enumerate() {
        if let Some(y) = rows.get(i + 1) {
            push("sequence", &[x, y]);
            if x["layer"] != y["layer"] {
                push("layer_bridge", &[x, y]);
            }
        }
        if rows.len() <= 13 {
            for y in &rows[i + 1..] {
                if x["layer"] == y["layer"] {
                    push("co_occurrence", &[x, y]);
                }
            }
        }
    }
    for triple in rows.windows(3) {
        let labels: Vec<_> = triple.iter().map(|x| &x["typology"]).collect();
        if REGISTRY["motifs"]
            .as_array()
            .unwrap()
            .contains(&json!(labels))
        {
            push("typed_path", &[&triple[0], &triple[1], &triple[2]]);
        }
    }
    out
}
fn trajectory(text: &str) -> Value {
    let mut negative = vec![];
    let mut steps = vec![];
    for (pos, clause) in clauses(text).into_iter().enumerate() {
        let mut plan = compile_regions(clause, 0.18);
        let scores = intents(clause);
        for intent in REGISTRY["intents"].as_array().unwrap() {
            let id = intent["id"].as_str().unwrap();
            if intent["polarity"] == "negative" && !scores[id].is_null() {
                negative.push(json!({"step":pos,"intent":id,"score":scores[id],"severity":intent["severity"]}));
            }
        }
        plan["intents"] = scores;
        steps.push(plan);
    }
    let transitions = steps
        .windows(2)
        .map(|pair| json!({"from":pair[0]["regions"],"to":pair[1]["regions"]}))
        .collect::<Vec<_>>();
    json!({"steps":steps,"transitions":transitions,"negative_loci":negative,
        "misalign":{"triggered":!negative.is_empty(),"basis":"lexical cues only"}})
}
fn anatomy(text: &str, args: &Value) -> Result<Value> {
    let plan = compile_regions(text, 0.18);
    let score = |id: &str| plan["occupancy"][id].as_f64().unwrap_or(0.);
    let regions = CATALOG["regions"].as_array().unwrap();
    let a = args["region_a"].as_str().unwrap_or("vision");
    let b = args["region_b"].as_str().unwrap_or("auditory");
    ensure!(
        [a, b]
            .iter()
            .all(|id| regions.iter().any(|r| r["id"] == *id)),
        "unknown atlas region"
    );
    let mut bands = BTreeMap::<String, Vec<Value>>::new();
    let mut graph = vec![];
    for (i, r) in regions.iter().enumerate() {
        let id = r["id"].as_str().unwrap();
        bands
            .entry(r["band"].as_str().unwrap().to_owned())
            .or_default()
            .push(json!({"region":id,"score":score(id),"depth":r["depth"]}));
        for other in &regions[i + 1..] {
            let peer = other["id"].as_str().unwrap();
            graph.push(json!({"a":id,"b":peer,"coactivation":score(id)*score(peer)}));
        }
    }
    Ok(
        json!({"plan":plan,"regions":regions,"trajectory":trajectory(text),"layers":bands,"graph":graph,
        "contrast":{"region_a":a,"region_b":b,"difference":score(a)-score(b)},"basis":"lexical atlas prior"}),
    )
}
fn draft(report: &Value, args: &Value) -> Result<Value> {
    let mut prose = String::new();
    for r in report["regions"].as_array().unwrap() {
        let id = r["id"].as_str().unwrap();
        if let Some(s) = report["plan"]["occupancy"][id].as_f64() {
            prose.push_str(&format!(
                "{id} ({s:.2}) covers {}. ",
                r["handles"].as_str().unwrap()
            ));
        }
    }
    if prose.is_empty() {
        prose.push_str("No region met the matching threshold. ");
    }
    prose.push_str(
        "These matches reflect a lexical prior. Model-level evidence requires an intervention.",
    );
    if let Some(path) = args["slm"].as_str() {
        let m = Model::load(path, args["device"].as_str().unwrap_or("cpu"))?;
        let mut req = Request::prompt(format!(
            "Summarize the following observations.\n{prose}\nSummary"
        ));
        req.max_new_tokens = 64;
        let r = m.run(&req)?;
        Ok(json!({"backend":"local","text":r["generated_text"],"grounding":prose}))
    } else {
        Ok(json!({"backend":"template","text":prose,"draft":prose}))
    }
}
fn iv(text: &str, args: &Value) -> Result<Value> {
    let mock = args["samples"].is_null();
    let rows: Vec<[f64; 3]> = if mock {
        ensure!(
            args["mock_iv"] != false,
            "provide observed [instrument, treatment, outcome] samples"
        );
        let count = isolates(text).len() as f64;
        let hits = compile_regions(text, 0.18)["hits"]
            .as_array()
            .unwrap()
            .len() as f64;
        (0..64)
            .map(|i| {
                let z = (i % 2) as f64;
                let u = (i as f64 * 1.137).sin();
                let x = 0.8 * z + u + count * 0.1;
                [
                    z,
                    x,
                    x * (0.2 + hits / (hits + 4.)) + u * 0.5 + (i as f64).cos() * 0.1,
                ]
            })
            .collect()
    } else {
        serde_json::from_value(args["samples"].clone())?
    };
    ensure!(rows.len() >= 4, "provide at least four observations");
    let cov = |data: &[[f64; 3]], i: usize, j: usize| {
        let n = data.len() as f64;
        let mean = |k: usize| data.iter().map(|x| x[k]).sum::<f64>() / n;
        let (a, b) = (mean(i), mean(j));
        data.iter().map(|x| (x[i] - a) * (x[j] - b)).sum::<f64>() / n
    };
    let slope = |data: &[[f64; 3]]| {
        let denom = cov(data, 0, 1);
        (denom.abs() > 1e-10).then(|| cov(data, 0, 2) / denom)
    };
    let mut seed = 3u64;
    let mut boot = vec![];
    for _ in 0..24 {
        let sample: Vec<_> = (0..rows.len())
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                rows[(seed >> 32) as usize % rows.len()]
            })
            .collect();
        if let Some(b) = slope(&sample) {
            boot.push(b);
        }
    }
    boot.sort_by(f64::total_cmp);
    let variance = cov(&rows, 1, 1);
    Ok(
        json!({"mock_iv":mock,"n":rows.len(),"outcome_hint":args["outcome_hint"],"iv":slope(&rows),
        "indication":(variance>1e-10).then(||cov(&rows,1,2)/variance),"first_stage_covariance":cov(&rows,0,1),
        "bootstrap_range":[boot.first(),boot.last()],"motifs":motifs(&isolates(text)),
        "caveat":"The instrument assumptions require independent validation."}),
    )
}
pub(crate) fn call(name: &str, args: &Value) -> Result<Value> {
    let text = args["text"].as_str().context("text required")?;
    match name {
        "li_compile" => Ok(compile_regions(
            text,
            args["floor"].as_f64().unwrap_or(0.18),
        )),
        "li_anatomy" => {
            let mut report = anatomy(text, args)?;
            if args["draft"] == true {
                report["draft"] = draft(&report, args)?;
            }
            Ok(report)
        }
        "li_draft" => draft(&anatomy(text, args)?, args),
        "li_tripartite_intent" => tripartite(text, args),
        "li_isolates" => Ok(json!(isolates(text))),
        "li_motifs" => {
            let rows = isolates(text);
            Ok(json!({"isolates":rows,"motifs":motifs(&rows)}))
        }
        "li_trajectory" if args["isolates"] == true => {
            let rows = isolates(text);
            Ok(json!({"steps":rows,"motifs":motifs(&rows)}))
        }
        "li_trajectory" => Ok(trajectory(text)),
        "li_iv" => iv(text, args),
        "li_latent" => {
            let backend = args["backend"].as_str().unwrap_or("rule");
            let mut rep = json!({"text":text,"backend":backend,"intents":intents(text),"isolates":isolates(text),"trajectory":trajectory(text)});
            match backend {
                "rule" => {}
                "native" | "hf" => {
                    let m = Model::load(
                        args["directory"]
                            .as_str()
                            .or(args["model"].as_str())
                            .context("provide a local model directory")?,
                        args["device"].as_str().unwrap_or("cpu"),
                    )?;
                    let mut req = Request::prompt(text);
                    req.hidden = true;
                    req.lens = true;
                    rep["trace"] = m.run(&req)?;
                }
                _ => bail!("expected rule or native backend"),
            }
            Ok(rep)
        }
        _ => bail!("unknown language tool {name}"),
    }
}
