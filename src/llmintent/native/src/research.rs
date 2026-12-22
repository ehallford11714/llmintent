//! Research tools share a measured clean/recipient pair and an immutable decoder.
//! Offline runs use the same forward path as a local SafeTensors checkpoint.
use crate::{tools::REGISTRY, Edit, Model, Request, Site};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{fs::OpenOptions, io::Write, path::Path};
#[path = "measure.rs"]
mod measure;
pub(crate) use measure::groundtruth;
use measure::*;

fn input(v: &Value, default: &[u32]) -> Result<Request> {
    let mut r: Request = match v {
        Value::Null => Request {
            token_ids: Some(default.to_vec()),
            ..Request::default()
        },
        Value::String(t) => Request::prompt(t),
        Value::Array(_) => Request {
            token_ids: Some(serde_json::from_value(v.clone())?),
            ..Request::default()
        },
        _ => serde_json::from_value(v.clone())?,
    };
    ensure!(r.edits.is_empty(), "supply unedited prompts");
    r.max_new_tokens = 0;
    r.lens = false;
    r.capture.clear();
    r.logits = false;
    r.hidden = false;
    Ok(r)
}
fn score(v: &Value) -> Result<f64> {
    v["target"]["logit"]
        .as_f64()
        .context("missing target logit")
}
fn vector(v: &Value) -> Result<Vec<f32>> {
    Ok(serde_json::from_value(v.clone())?)
}
fn capture(v: &Value, i: usize) -> Result<Vec<f32>> {
    vector(&v["captures"][i]["values"])
}
fn edit(site: &Site, op: &str, values: Vec<f32>) -> Edit {
    Edit {
        at: site.clone(),
        op: op.to_owned(),
        values,
        indices: None,
        coefficient: 1.,
    }
}
fn ablate(site: &Site) -> Edit {
    edit(site, "ablate", vec![])
}
fn site(layer: usize, name: &str, head: Option<usize>, position: isize) -> Site {
    Site {
        layer,
        site: name.into(),
        position,
        head,
    }
}
fn summarize_patch(p: &Value) -> Value {
    json!({"baseline":p["corrupt"]["target"],"clean":p["clean"]["target"],"patched":p["patched"]["target"],
        "delta":p["delta"],"identity_delta":p["identity_delta"],"recovery":p["recovery"]})
}
type Rows = Vec<Vec<f32>>;
struct Study<'a> {
    model: &'a Model,
    a: Request,
    b: Request,
    target: u32,
    layers: usize,
    heads: usize,
    sites: Vec<Site>,
    before: f64,
    clean: f64,
}
impl<'a> Study<'a> {
    fn new(model: &'a Model, args: &Value) -> Result<Self> {
        let info = model.info();
        let layers = info["layers"].as_u64().unwrap() as usize;
        let heads = info["heads"].as_u64().unwrap() as usize;
        let vocab = info["vocab_size"].as_u64().unwrap() as u32;
        let length = (info["context"].as_u64().unwrap() as usize).min(3);
        let ids = |xs: [u32; 3]| xs[..length].iter().map(|x| x % vocab).collect::<Vec<_>>();
        let mut a = input(&args["clean"], &ids([1, 2, 3]))?;
        let mut b = input(&args["corrupt"], &ids([3, 2, 1]))?;
        let target: Option<u32> = serde_json::from_value(args["target"].clone())?;
        let target = target.unwrap_or(1 % vocab);
        a.target = Some(target);
        b.target = Some(target);
        let sites: Vec<Site> = if args["sites"].is_null() {
            (0..layers)
                .flat_map(|i| [Site::last(i, "attn_out"), Site::last(i, "mlp_out")])
                .collect()
        } else {
            serde_json::from_value(args["sites"].clone())?
        };
        ensure!(
            !sites.is_empty() && sites.iter().all(|s| s.layer < layers),
            "empty or invalid site list"
        );
        let before = score(&model.run(&b)?)?;
        let clean = score(&model.run(&a)?)?;
        Ok(Self {
            model,
            a,
            b,
            target,
            layers,
            heads,
            sites,
            clean,
            before,
        })
    }
    fn delta(&self, edits: Vec<Edit>) -> Result<f64> {
        let mut req = self.b.clone();
        req.edits = edits;
        Ok(score(&self.model.run(&req)?)? - self.before)
    }
    fn pair(&self, sites: &[Site]) -> Result<(Value, Value)> {
        let f = |r: &Request| {
            let mut q = r.clone();
            q.capture = sites.to_vec();
            self.model.run(&q)
        };
        Ok((f(&self.a)?, f(&self.b)?))
    }
    fn patch(&self, sites: &[Site]) -> Result<Value> {
        let p = self
            .model
            .experiment(&self.a, &self.b, sites, self.target)?;
        Ok(summarize_patch(&p))
    }
    fn scan(&self) -> Result<Value> {
        self.model
            .scan(&self.a, &self.b, &self.sites, self.target, 1.)
    }
    fn rows(&self) -> Result<(Rows, Rows)> {
        let mut sites = vec![Site::last(0, "resid_pre")];
        sites.extend((0..self.layers).map(|i| Site::last(i, "resid_post")));
        let (a, b) = self.pair(&sites)?;
        let rows = |v: &Value| -> Result<Vec<Vec<f32>>> {
            (0..sites.len()).map(|i| capture(v, i)).collect()
        };
        Ok((rows(&a)?, rows(&b)?))
    }
    fn attention(&self, args: &Value) -> Result<Value> {
        let info = self.model.info();
        let kv = info["kv_heads"].as_u64().unwrap() as usize;
        let l = args["layer"].as_u64().unwrap_or(0) as usize;
        let h = args["head"].as_u64().unwrap_or(0) as usize;
        ensure!(h < self.heads && l < self.layers, "invalid layer or head");
        let key = h / (self.heads / kv);
        let mut req = self.b.clone();
        let n = self.model.run(&req)?["token_ids"].as_array().unwrap().len();
        req.capture = vec![
            site(l, "q", Some(h), -1),
            site(l, "pattern", Some(h), -1),
            site(l, "z", Some(h), -1),
        ];
        for i in 0..n {
            for name in ["k", "v"] {
                req.capture.push(site(l, name, Some(key), i as isize));
            }
        }
        let result = self.model.run(&req)?;
        let (q, p, z) = (
            capture(&result, 0)?,
            capture(&result, 1)?,
            capture(&result, 2)?,
        );
        let mut keys = vec![];
        let mut values = vec![];
        let mut scores = vec![];
        let mut mix = vec![0.; q.len()];
        for (i, &prob) in p.iter().enumerate() {
            let k = capture(&result, 3 + 2 * i)?;
            let v = capture(&result, 4 + 2 * i)?;
            scores.push(dot(&q, &k) / (q.len() as f64).sqrt());
            for (x, y) in mix.iter_mut().zip(&v) {
                *x += prob * y;
            }
            keys.push(k);
            values.push(v);
        }
        let ov = self.model.attention_contribution(l, h, &z)?;
        Ok(
            json!({"layer":l,"head":h,"kv_head":key,"capture":{"q":q,"k":keys,"v":values,"scores":scores,"pattern":p,"z":z},
            "decompose":{"qk_scaled":scores,"ov_residual":ov,"mix_error":norm(&diff(&z,&mix))}}),
        )
    }
    fn repair(&self) -> Result<Value> {
        let first = site(0, "z", Some(0), -1);
        let other = if self.heads > 1 {
            site(0, "z", Some(1), -1)
        } else {
            Site::last(0, "mlp_out")
        };
        let a = self.delta(vec![ablate(&first)])?;
        let b = self.delta(vec![ablate(&other)])?;
        let both = self.delta(vec![ablate(&first), ablate(&other)])?;
        let mut traced = self.b.clone();
        traced.capture = (0..self.layers)
            .map(|i| Site::last(i, "resid_post"))
            .collect();
        let baseline = self.model.run(&traced)?;
        traced.edits.push(ablate(&first));
        let damaged = self.model.run(&traced)?;
        let drift: Vec<_> = (0..self.layers)
            .map(|i| -> Result<f64> {
                Ok(norm(&diff(&capture(&damaged, i)?, &capture(&baseline, i)?)))
            })
            .collect::<Result<_>>()?;
        Ok(
            json!({"primary":first,"candidate_backup":other,"single_deltas":[a,b],"joint_delta":both,"interaction":both-a-b,
            "conditional_backup_effect":both-a,"residual_drift":drift,"compensation":drift[0]-drift[self.layers-1]}),
        )
    }
    fn shift(&self) -> Result<Value> {
        let mut req = self.b.clone();
        req.logits = true;
        let base = vector(&self.model.run(&req)?["logits"])?;
        let mut series = vec![];
        for coefficient in [0., 0.5, 1., 1.5] {
            let mut e = edit(&self.sites[0], "scale", vec![]);
            e.coefficient = coefficient;
            req.edits = vec![e];
            let modified = self.model.run(&req)?;
            series.push(
                json!({"scale":coefficient,"target_delta":score(&modified)?-self.before,
                "distribution":shift(&base,&vector(&modified["logits"])?)?}),
            );
        }
        Ok(json!({"site":self.sites[0],"series":series}))
    }
    fn autopsy(&self) -> Result<Value> {
        let w = self.model.readout_row(self.target)?;
        let mut req = self.b.clone();
        req.hidden = true;
        let x = vector(&self.model.run(&req)?["hidden"])?;
        let mut kept = vec![0.; x.len()];
        let order = rank(&w.iter().map(|&a| a as f64).collect::<Vec<_>>());
        for &i in &order[..order.len().div_ceil(2)] {
            kept[i] = w[i];
        }
        let removed = diff(&w, &kept);
        let a = dot(&x, &kept);
        let b = dot(&x, &removed);
        Ok(
            json!({"matrix":"lm_head","target":self.target,"kept_weights":order.len().div_ceil(2),
            "kept_logit":a,"excised_logit":b,"full_logit":self.before,"reconstruction_error":(self.before-a-b).abs(),
            "kept_energy":dot(&kept,&kept),"excised_energy":dot(&removed,&removed)}),
        )
    }
    fn neurons(&self) -> Result<Value> {
        let position = Site::last(self.layers - 1, "resid_post");
        let (a, b) = self.pair(std::slice::from_ref(&position))?;
        let donor = capture(&a, 0)?;
        let orig = capture(&b, 0)?;
        let d = diff(&donor, &orig);
        let w = self.model.readout_row(self.target)?;
        let scores: Vec<_> = d
            .iter()
            .zip(&w)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .collect();
        let mut neurons = vec![];
        for i in rank(&scores).into_iter().take(8) {
            let mut e = edit(&position, "patch", donor.clone());
            e.indices = Some(vec![i]);
            neurons.push(
                json!({"index":i,"linear_estimate":scores[i],"patch_delta":self.delta(vec![e])?}),
            );
        }
        Ok(json!({"site":position,"neurons":neurons,"blocks":self.scan()?}))
    }
    fn chunks(&self) -> Result<Value> {
        let (a, b) = self.rows()?;
        let distances: Vec<_> = b.windows(2).map(|w| norm(&diff(&w[1], &w[0]))).collect();
        let mut sorted = distances.clone();
        sorted.sort_by(f64::total_cmp);
        let threshold = sorted[sorted.len() / 2];
        let mut chunks = vec![];
        let mut start = 0;
        for (i, &distance) in distances.iter().enumerate() {
            if distance >= threshold || i + 1 == distances.len() {
                let boundary = Site::last(i, "resid_post");
                let patch = edit(&boundary, "patch", a[i + 1].clone());
                chunks.push(
                    json!({"start":start,"end":i,"boundary_graft_delta":self.delta(vec![patch])?}),
                );
                start = i + 1;
            }
        }
        Ok(json!({"step_norms":distances,"threshold":threshold,"chunks":chunks}))
    }
    fn sequential(&self) -> Result<Value> {
        let n = |r: &Request| -> Result<usize> {
            Ok(self.model.run(r)?["token_ids"].as_array().unwrap().len())
        };
        let mut sites = vec![];
        let mut steps = vec![];
        for pos in 0..n(&self.a)?.min(n(&self.b)?) {
            sites.push(site(0, "resid_pre", None, pos as isize));
            let effect = self.patch(&sites)?;
            steps.push(json!({"position":pos,"prefix_patch_delta":effect["delta"],"identity_delta":effect["identity_delta"]}));
        }
        Ok(
            json!({"token_patches":steps,"scratchpad_contrast":self.clean-self.before,
            "action_delta":self.patch(&[Site::last(self.layers-1,"resid_post")])?["delta"]}),
        )
    }
    fn localize(&self) -> Result<Value> {
        let (a, b) = self.pair(&self.sites)?;
        let mut signatures = vec![];
        for (i, s) in self.sites.iter().enumerate() {
            let x = capture(&a, i)?;
            let y = capture(&b, i)?;
            ensure!(x.len() == y.len(), "incompatible site widths");
            let v = diff(&x, &y);
            let effect = if norm(&v) > 1e-7 {
                self.delta(vec![edit(s, "project", unit(&v))])?
            } else {
                0.
            };
            signatures.push(json!({"site":s,"contrast_norm":norm(&v),"projection_delta":effect,
                "ablation_delta":self.delta(vec![ablate(s)])?,"donor_delta":self.delta(vec![edit(s,"patch",x)])?}));
        }
        Ok(json!({"signatures":signatures,"ranked":self.scan()?}))
    }
    fn steer(&self) -> Result<Value> {
        let s = Site::last(0, "resid_pre");
        let (a, b) = self.pair(std::slice::from_ref(&s))?;
        let v = diff(&capture(&a, 0)?, &capture(&b, 0)?);
        let mut e = edit(&s, "steer", v.clone());
        let mut curve = vec![];
        for c in [-1., 0., 0.5, 1., 2.] {
            e.coefficient = c;
            curve.push(json!({"coefficient":c,"delta":self.delta(vec![e.clone()])?}));
        }
        e.coefficient = 1.;
        let kept =
            rank(&v.iter().map(|&x| x as f64).collect::<Vec<_>>())[..v.len().div_ceil(3)].to_vec();
        e.indices = Some(kept.clone());
        let mut heads = vec![];
        for h in 0..self.heads {
            heads.push(self.delta(vec![ablate(&site(0, "z", Some(h), -1))])?);
        }
        Ok(
            json!({"coefficient_sweep":curve,"kept":kept,"sparse_delta":self.delta(vec![e])?,
            "head_effects":heads,"head_rank":rank(&heads)}),
        )
    }
    fn monitor(&self) -> Result<Value> {
        let s = Site::last(self.layers - 1, "resid_post");
        let (a, b) = self.pair(std::slice::from_ref(&s))?;
        let orig = capture(&b, 0)?;
        let dir = unit(&diff(&capture(&a, 0)?, &orig));
        let before = dot(&orig, &dir);
        let residual: Vec<_> = orig
            .iter()
            .zip(&dir)
            .map(|(x, d)| x - d * before as f32)
            .collect();
        let restored: Vec<_> = residual
            .iter()
            .zip(&dir)
            .map(|(x, d)| x + d * before as f32)
            .collect();
        let change = self.delta(vec![edit(&s, "patch", residual.clone())])?;
        Ok(
            json!({"baseline_probe":before,"projected_probe":dot(&residual,&dir),"restored_probe":dot(&restored,&dir),
            "task_delta":change,"tax":change.abs(),"restoration_delta":self.delta(vec![edit(&s,"patch",restored)])?}),
        )
    }
    fn circuits(&self, args: &Value) -> Result<Value> {
        let mut sets = vec![];
        let mut effects = vec![];
        let mut requests = vec![];
        if let Some(prompts) = args["prompts"].as_array() {
            for prompt in prompts {
                requests.push(input(prompt, &[])?);
            }
        } else {
            requests.extend([self.a.clone(), self.b.clone()]);
        }
        ensure!(requests.len() >= 2, "provide at least two prompts");
        for mut req in requests {
            req.target = Some(self.target);
            let base = score(&self.model.run(&req)?)?;
            let mut row = vec![];
            for s in &self.sites {
                req.edits = vec![ablate(s)];
                row.push(score(&self.model.run(&req)?)? - base);
            }
            sets.push(rank(&row)[..row.len().div_ceil(2)].to_vec());
            effects.push(row);
        }
        Ok(json!({"sites":self.sites,"ablation_effects":effects,"clustering":clusters(&sets)}))
    }
    fn multimodal(&self, args: &Value) -> Result<Value> {
        let mut req = self.b.clone();
        req.capture = vec![Site::last(0, "resid_pre")];
        let base = self.model.run(&req)?;
        let repr = capture(&base, 0)?;
        let external = !args["vision_features"].is_null();
        let features = if external {
            vector(&args["vision_features"])?
        } else {
            req.token_ids = self.a.token_ids.clone();
            req.text = self.a.text.clone();
            capture(&self.model.run(&req)?, 0)?
        };
        ensure!(
            features.len() == repr.len(),
            "vision features must already be projected to decoder width"
        );
        let delta = self.delta(vec![edit(
            &Site::last(0, "resid_pre"),
            "steer",
            features.clone(),
        )])?;
        let mut prompt = self.b.clone();
        let mut ids: Vec<u32> = serde_json::from_value(base["token_ids"].clone())?;
        let limit = self.model.info()["context"].as_u64().unwrap() as usize;
        ensure!(
            ids.len() < limit,
            "a free position is needed for cache inspection"
        );
        prompt.max_new_tokens = 2;
        let cached = self.model.run(&prompt)?;
        let generated = cached["generated_ids"].as_array().unwrap();
        ids.push(generated[0].as_u64().unwrap() as u32);
        let fresh = self.model.run(&Request {
            token_ids: Some(ids),
            ..Request::default()
        })?;
        Ok(
            json!({"input":if external{"projected features"}else{"synthetic modality from donor embedding"},
            "alignment":dot(&unit(&features),&unit(&repr)),"injection_delta":delta,
            "cached_matches_fresh":generated.get(1).map(|id|*id==fresh["top"][0]["id"])}),
        )
    }
    fn evidence(&self) -> Result<Value> {
        let scan = self.scan()?;
        let best = &scan["effects"][0];
        let at: Site = serde_json::from_value(best["at"].clone())?;
        let patch = self.patch(std::slice::from_ref(&at))?;
        let ablation = self.delta(vec![ablate(&at)])?;
        let accepted = patch["identity_delta"].as_f64().unwrap().abs() < 1e-5
            && patch["delta"].as_f64().unwrap().abs() > 1e-5
            && ablation.abs() > 1e-5;
        Ok(
            json!({"hypothesis":"The selected site contributes to the target logit for this input pair.",
            "selected":at,"ablation_delta":ablation,"interchange":patch,"supported_on_pair":accepted}),
        )
    }
    fn iterate(&self, max: usize) -> Result<Value> {
        ensure!(max > 0, "max_iters must be positive");
        let scan = self.scan()?;
        let mut selected = vec![];
        let mut history = vec![];
        let mut distance = (self.clean - self.before).abs();
        for effect in scan["effects"].as_array().unwrap().iter().take(max) {
            let s: Site = serde_json::from_value(effect["at"].clone())?;
            selected.push(s);
            let p = self.patch(&selected)?;
            let gap = (self.clean - self.before - p["delta"].as_f64().unwrap()).abs();
            let accept = gap < distance && p["identity_delta"].as_f64().unwrap().abs() < 1e-5;
            history.push(json!({"candidate":effect["at"],"accepted":accept,"gap":gap,"control":p["identity_delta"]}));
            if accept {
                distance = gap;
            } else {
                selected.pop();
            }
        }
        Ok(json!({"iterations":history,"selected":selected,"final_gap":distance}))
    }
    fn faithful(&self) -> Result<Value> {
        let scan = self.scan()?;
        let ranked = scan["effects"].as_array().unwrap();
        let chosen: Vec<Site> = ranked[..ranked.len().div_ceil(2)]
            .iter()
            .map(|e| serde_json::from_value(e["at"].clone()))
            .collect::<std::result::Result<_, _>>()?;
        let selected = self.patch(&chosen)?;
        let all = self.patch(&self.sites)?;
        let gap = (all["delta"].as_f64().unwrap() - selected["delta"].as_f64().unwrap()).abs();
        Ok(
            json!({"selected_sites":chosen,"selected":selected,"all_sites":all,"faithfulness_gap":gap,"backup":self.repair()?}),
        )
    }
    fn logits(&self, args: &Value) -> Result<Value> {
        let mut req = self.b.clone();
        req.lens = true;
        let mut result = self.model.run(&req)?;
        if let Some(dir) = args["output_dir"].as_str() {
            let path = Path::new(dir).join("internal-logits.svg");
            std::fs::create_dir_all(dir)?;
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            let width = self.layers * 44 + 60;
            writeln!(
                file,
                r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 250"><title>Layer target probabilities</title><rect width="100%" height="100%" fill="white"/>"#
            )?;
            for (i, lens) in result["lens"].as_array().unwrap().iter().enumerate() {
                let h = lens["target"]["probability"].as_f64().unwrap() * 200.;
                writeln!(
                    file,
                    r#"<rect x="{}" y="{}" width="32" height="{h}" fill="teal"/><text x="{}" y="235">L{i}</text>"#,
                    i * 44 + 30,
                    210. - h,
                    i * 44 + 30
                )?;
            }
            writeln!(file, "</svg>")?;
            result["files"] = json!([path]);
        }
        Ok(result)
    }
}

fn pipeline(model: &Model, s: &Study, args: &Value) -> Result<Value> {
    let site = &s.sites[0];
    let (a, b) = s.pair(std::slice::from_ref(site))?;
    let donor = capture(&a, 0)?;
    let original = capture(&b, 0)?;
    let edited = s.delta(vec![ablate(site)])?;
    let experiment = s.patch(&s.sites)?;
    let repeat = score(&model.run(&s.b)?)?;
    let control = experiment["identity_delta"].as_f64().unwrap().abs();
    let mut result = json!({"backend":"native","graph":model.graph(),"sites":s.sites,"clean_capture":donor,"baseline_capture":original,
        "ablation_delta":edited,"interchange":experiment,"repeat_delta":repeat-s.before,
        "checks":{"no_leak":(repeat-s.before).abs()<1e-5,"identity":control<1e-5,"finite":edited.is_finite()}});
    if args["attention"] == true {
        result["attention"] = s.attention(args)?;
    }
    Ok(result)
}

pub(crate) fn run(model: &Model, name: &str, args: &Value) -> Result<Value> {
    if let Some(backend) = args["backend"].as_str() {
        ensure!(
            backend == "native",
            "native decoder hooks require backend=native"
        );
    }
    let info = model.info();
    let mut nodes = vec![];
    for layer in 0..info["layers"].as_u64().unwrap() {
        for component in [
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
        ] {
            nodes.push(json!({"id":format!("{layer}.{component}"),"layer":layer,"component":component,"tensor":"output"}));
        }
    }
    match name {
        "li_graph_ir" => {
            let mut graph = model.graph();
            graph["nodes"] = Value::Array(nodes);
            return Ok(graph);
        }
        "li_adapter" | "li_identify" => {
            return Ok(
                json!({"adapter":info["model_type"],"nodes":nodes,"backend":"native",
            "capabilities":["capture","scale","ablate","steer","patch","project","kv_cache","lens"],"unsupported":["autograd","external framework callbacks"]}),
            )
        }
        _ => {}
    }
    let s = Study::new(model, args)?;
    let primary = std::slice::from_ref(&s.sites[0]);
    let report = match name {
        "li_attention" => s.attention(args)?,
        "li_hooks" | "li_pipeline" | "li_mechcore" => pipeline(model, &s, args)?,
        "li_mechbench" => {
            let result = pipeline(model, &s, args)?;
            let attn = s.attention(args)?;
            let passed = result["checks"]
                .as_object()
                .unwrap()
                .values()
                .all(|x| x == true)
                && attn["decompose"]["mix_error"].as_f64().unwrap() < 1e-3;
            json!({"pipeline":result,"attention":attn,"passed":passed})
        }
        "li_compile_experiment" => {
            json!({"plan":{"sites":s.sites,"target":s.target,"reuse":"resident weights, independent per-run caches"},
            "execution":s.patch(&s.sites)?})
        }
        "li_internal_logits" => s.logits(args)?,
        "li_excision" => {
            json!({"removed":s.sites,"single_delta":s.delta(vec![ablate(&primary[0])])?,
            "path_delta":s.delta(s.sites.iter().map(ablate).collect())?})
        }
        "li_transplant" => s.patch(&s.sites)?,
        "li_nodes" => s.neurons()?,
        "li_autopsy" => s.autopsy()?,
        "li_chunking" => s.chunks()?,
        "li_surgery" => json!({"autopsy":s.autopsy()?,"nodes":s.neurons()?,"chunks":s.chunks()?,
            "excision_delta":s.delta(s.sites.iter().map(ablate).collect())?,"transplant":s.patch(&s.sites)?}),
        "li_shift" => s.shift()?,
        "li_dictionaries" => dictionary(&s.rows()?.1, args)?,
        "li_modeldiff" => {
            let (mut a, b) = s.rows()?;
            let mut basis = "paired prompt trajectories";
            if let Some(path) = args["comparison_directory"].as_str() {
                let other = Model::load(path, args["device"].as_str().unwrap_or("cpu"))?;
                a = Study::new(&other, args)?.rows()?.1;
                basis = "paired checkpoint trajectories";
            }
            let mut r = crosscoder(&a, &b)?;
            if let Some(axis) = r["exclusive_axes"].get(0) {
                r["exclusive_projection_delta"] = json!(s.delta(vec![edit(
                    &Site::last(s.layers - 1, "resid_post"),
                    "project",
                    vector(axis)?
                )])?);
            }
            r["basis"] = json!(basis);
            r
        }
        "li_steering" => s.steer()?,
        "li_monitors" => s.monitor()?,
        "li_localize" => s.localize()?,
        "li_self_repair" => s.repair()?,
        "li_prompt_circuits" => s.circuits(args)?,
        "li_faithful" => s.faithful()?,
        "li_scientist" => s.evidence()?,
        "li_iterate" => s.iterate(
            serde_json::from_value::<Option<usize>>(args["max_iters"].clone())?.unwrap_or(2),
        )?,
        "li_cot" => s.sequential()?,
        "li_multimodal" => s.multimodal(args)?,
        "li_scope" => {
            json!({"repair":s.repair()?,"steering":s.steer()?,"monitor":s.monitor()?,"circuits":s.circuits(args)?,
            "sequential":s.sequential()?,"multimodal":s.multimodal(args)?,"open_problems":REGISTRY["problems"]})
        }
        "li_high_value" => {
            json!({"recovery":s.patch(primary)?,"backup":s.repair()?,"evidence":s.evidence()?,
            "dictionary":dictionary(&s.rows()?.1,args)?,"faithfulness":s.faithful()?})
        }
        "li_combinations" => {
            json!({"localization_and_patch":s.evidence()?,"steering_and_ablation":s.steer()?,
            "surgery_and_readout":s.autopsy()?,"joint_necessity":s.repair()?,"trace_and_graft":s.chunks()?,"patch_and_restore":s.faithful()?})
        }
        _ => bail!("unimplemented tool {name}"),
    };
    Ok(report)
}
