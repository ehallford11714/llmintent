//! Built-in offline tools shared by all three native interfaces.
use crate::{Compute, Model};
use anyhow::{bail, ensure, Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::{collections::BTreeMap, sync::LazyLock};

static CATALOG: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(include_str!("catalog.json")).unwrap());
static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new("[a-z0-9][a-z0-9'-]*").unwrap());
static CLAUSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[.!?;]\s+|\n+|\s*\b(?:and then|after|then)\b\s+").unwrap());
type Vector = BTreeMap<String, f64>;

fn features(text: &str) -> Vector {
    let s = text.to_lowercase();
    let mut v = Vector::new();
    let mut prev = None;
    for word in WORD.find_iter(&s).map(|m| m.as_str()) {
        *v.entry(format!("w:{word}")).or_default() += 1.;
        if word.len() >= 4 && word.bytes().all(|c| c.is_ascii_alphabetic()) {
            let padded = format!("#{word}#");
            for i in 0..word.len() {
                *v.entry(format!("c:{}", &padded[i..i + 3])).or_default() += 0.25;
            }
        }
        if let Some(w) = prev {
            *v.entry(format!("b:{w} {word}")).or_default() += 0.6;
        }
        prev = Some(word);
    }
    v
}
fn encode(s: &str, idf: &Vector) -> Vector {
    let mut v = features(s);
    v.retain(|k, x| {
        *x *= idf.get(k).unwrap_or(&0.);
        *x > 0.
    });
    let n = v.values().map(|x| x * x).sum::<f64>().sqrt();
    for a in v.values_mut() {
        *a /= n;
    }
    v
}
struct Atlas {
    aliases: Vec<(String, usize)>,
    idf: Vector,
    docs: Vec<Vector>,
}
static ATLAS: LazyLock<Atlas> = LazyLock::new(|| {
    let mut aliases = vec![];
    let mut idf = Vector::new();
    let mut docs = vec![];
    let regions = CATALOG["regions"].as_array().unwrap();
    for (i, r) in regions.iter().enumerate() {
        let names: Vec<_> = r["aliases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap())
            .collect();
        aliases.push((r["id"].as_str().unwrap().replace('_', " "), i));
        aliases.extend(names.iter().map(|a| (a.to_lowercase(), i)));
        let joined = names.join(" ");
        let parts = [
            r["intent"].as_str().unwrap(),
            r["probe"].as_str().unwrap(),
            &joined,
            r["handles"].as_str().unwrap(),
        ];
        for t in parts {
            for key in features(t).into_keys() {
                *idf.entry(key).or_default() += 1.;
            }
        }
        docs.push(parts[..3].join(" "));
    }
    for df in idf.values_mut() {
        *df = (((regions.len() * 4 + 1) as f64) / (*df + 1.)).ln() + 1.;
    }
    aliases.sort_by_key(|(a, _)| std::cmp::Reverse(a.len()));
    Atlas {
        aliases,
        docs: docs.into_iter().map(|s| encode(&s, &idf)).collect(),
        idf,
    }
});
fn clauses(raw: &str) -> Vec<&str> {
    let mut start = 0;
    let mut result = vec![];
    for m in CLAUSE.find_iter(raw) {
        let end = m.start()
            + usize::from(matches!(
                raw.as_bytes()[m.start()],
                b'.' | b'!' | b'?' | b';'
            ));
        let part = raw[start..end].trim();
        if !part.is_empty() {
            result.push(part);
        }
        start = m.end();
    }
    let last = raw[start..].trim();
    if !last.is_empty() {
        result.push(last);
    }
    result
}
pub fn compile_regions(text: &str, floor: f64) -> Value {
    let text = text.trim();
    let mut hits = vec![];
    let mut regions = vec![];
    let mut dropped = vec![];
    let mut occupancy = Vector::new();
    for clause in clauses(text) {
        let s = clause.to_lowercase();
        let mut found = vec![];
        for (a, i) in &ATLAS.aliases {
            if found.iter().any(|(j, _, _, _)| j == i) {
                continue;
            }
            if s.match_indices(a).any(|(k, _)| {
                (k == 0 || !s.as_bytes()[k - 1].is_ascii_alphanumeric())
                    && s.as_bytes()
                        .get(k + a.len())
                        .is_none_or(|c| !c.is_ascii_alphanumeric())
            }) {
                found.push((*i, a.as_str(), "alias", 1.));
            }
        }
        let q = encode(clause, &ATLAS.idf);
        let mut scores: Vec<_> = ATLAS
            .docs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                (
                    i,
                    q.iter()
                        .map(|(k, x)| x * d.get(k).unwrap_or(&0.))
                        .sum::<f64>(),
                )
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (i, best) = scores[0];
        if best >= floor && best - scores[1].1 >= 0.02 && !found.iter().any(|f| f.0 == i) {
            found.push((i, clause, "intent", best));
        }
        if found.is_empty() {
            dropped.push(clause);
        }
        for (i, span, via, score) in found {
            let r = &CATALOG["regions"][i];
            let id = r["id"].as_str().unwrap();
            if !regions.contains(&id) {
                regions.push(id);
            }
            let score = (score * 10000.).round() / 10000.;
            let old = occupancy.entry(id.to_owned()).or_default();
            *old = old.max(score);
            hits.push(
                json!({"region":id,"score":score,"span":span,"via":via,"handles":r["handles"]}),
            );
        }
    }
    let mut notes = vec![];
    if text.is_empty() {
        notes.push("Empty input.");
    } else {
        if hits.is_empty() {
            notes.push("No region cleared the intent floor; nothing was hashed.");
        }
        notes.push(
            "Compile is a closed-catalogue prior, not a claim the model contains these neuropils.",
        );
    }
    json!({"text":text,"hits":hits,"regions":regions,"dropped":dropped,"occupancy":occupancy,"notes":notes})
}

const TOOLS: &[&str] = &[
    "li_status",
    "li_hardware",
    "li_models",
    "li_compile",
    "li_anatomy",
    "li_trajectory",
    "li_readout",
    "li_run",
    "li_mcp_catalog",
];
pub fn call_tool(name: &str, arguments: &str) -> Result<String> {
    let args: Value = serde_json::from_str(arguments)?;
    ensure!(args.is_object(), "expected a JSON object");
    let text = || args["text"].as_str().context("text required");
    let device = args["device"].as_str().unwrap_or("cpu");
    let result = match name {
        "li_mcp_catalog" => json!({"tools":TOOLS}),
        "li_status" => json!({"native":true,"version":env!("CARGO_PKG_VERSION"),"tools":TOOLS,
            "architectures":["gpt2","qwen2","qwen3","llama"]}),
        "li_hardware" => json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,
            "threads":std::thread::available_parallelism().map(usize::from).ok(),"gpus":crate::devices()}),
        "li_models" => {
            let mut models = CATALOG["models"].clone();
            if let Some(f) = args["family"].as_str() {
                models
                    .as_array_mut()
                    .unwrap()
                    .retain(|m| m["family"] == f.to_lowercase());
            }
            models
        }
        "li_compile" => compile_regions(text()?, args["floor"].as_f64().unwrap_or(0.18)),
        "li_anatomy" => json!({"plan":compile_regions(text()?,0.18),"regions":CATALOG["regions"]}),
        "li_trajectory" => {
            let steps = clauses(text()?)
                .into_iter()
                .map(|s| compile_regions(s, 0.18))
                .collect::<Vec<_>>();
            let transitions = steps
                .windows(2)
                .map(|pair| json!({"from":pair[0]["regions"],"to":pair[1]["regions"]}))
                .collect::<Vec<_>>();
            json!({"steps":steps,"transitions":transitions})
        }
        "li_readout" => {
            let exec = Compute::new(device)?;
            let state: Vec<f32> = serde_json::from_value(args["state"].clone())?;
            let w: Vec<f32> = serde_json::from_value(args["weights"].clone())?;
            let scores = exec.readout(&state, &w)?;
            json!({"logits":scores,"compute":exec.info()})
        }
        "li_run" => Model::load(
            args["directory"].as_str().context("directory required")?,
            device,
        )?
        .execute(args["request"].clone())?,
        _ => bail!("unsupported native tool {name}. See li_mcp_catalog"),
    };
    Ok(result.to_string())
}
