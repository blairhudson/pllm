//! TEST-ONLY native/independent decoder conformance capture owner.
//!
//! Integration snippets (no production fields, hashes, or feature flags):
//! runtime.rs, module scope:
//!   #[cfg(test)]
//!   #[path = "oracle_trace.rs"]
//!   pub(super) mod oracle_trace;
//! runtime.rs, FIRST line of Worker::retire_inputs():
//!   #[cfg(test)]
//!   oracle_trace::retiring(self);
//! program.rs, graph(), immediately BEFORE values.insert(op.id.clone(), output):
//!   #[cfg(test)]
//!   super::runtime::oracle_trace::boundary(
//!       site.selection, &op.id, &output.shape,
//!       output.words.iter().collect(),
//!   );
//! For the explicit physical-lane mapper, add before `let output = match ...`:
//!   #[cfg(test)] let oracle_start = self.nodes.len();
//! and after that match (before values.insert):
//!   #[cfg(test)]
//!   super::runtime::oracle_trace::span(
//!       site.selection, &op.id, oracle_start, self.nodes.len());
//! program.rs, selection loop BEFORE builder.graph(...):
//!   #[cfg(test)]
//!   super::runtime::oracle_trace::boundary(
//!       output, "input.tokens", &tokens.shape, tokens.words.iter().collect());
//! program.rs, AFTER tokens.shape = vec![1, tokens.words.len()]:
//!   #[cfg(test)]
//!   super::runtime::oracle_trace::boundary(
//!       output, "feedback.history", &tokens.shape, tokens.words.iter().collect());
//!
//! Start capture BEFORE compilation. Retirement copies only explicitly requested
//! coordinates, before native liveness retirement; no production owner survives
//! longer. drain() releases complete three-party checkpoints. A source-present
//! audit must drain/replay each bounded checkpoint, not collect its full trace.
//! Boundary metadata itself must also be publicly tiled for a large checkpoint.
//!
//! Actual truncation masks are NOT guessed from arithmetic outputs. Existing
//! private seed-exchange messages are copied ONLY inside this all-party unit
//! test. Outgoing TruncAPr frame headers identify real invocations; public source
//! cursors locate the source AES fills. Python's pinned independent AES fixture
//! reconstructs masks. No core secret/debug API or deterministic seed injection
//! is necessary. Never print or persist these records in benchmark artifacts.
//!
//! Generated conformance runs ordinary native workers and independently replays
//! every truncation lane in Python. Larger geometries must supply reviewed lane
//! maps; the fixture mapper explicitly rejects unsupported layouts. Checked
//! diagnostics are immutable public placements, not private-data-selected sites.

use super::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

const CAPTURE_WORDS: usize = 1 << 20;

#[derive(Clone, serde::Serialize)]
struct Boundary {
    selection: usize,
    id: String,
    shape: Vec<usize>,
    words: Vec<(usize, usize)>,
    oracle_name: Option<String>,
    batch_dimension: bool,
}

type ReadyShares = [Option<Vec<(u64, u64)>>; 3];

#[derive(Default)]
struct Capture {
    enabled: bool,
    boundaries: Vec<Boundary>,
    spans: Vec<serde_json::Value>,
    cache: [BTreeMap<(usize, usize), (u64, u64)>; 3],
    finished: [BTreeSet<usize>; 3],
    ready: BTreeMap<usize, ReadyShares>,
    words: usize,
    metadata_words: usize,
    range_context: Option<RangeContext>,
    guards: Vec<serde_json::Value>,
    streaming_limit: Option<usize>,
    streaming_peak: usize,
}

struct RangeContext {
    selection: usize,
    name: String,
    shape: Vec<usize>,
    original: Vec<(usize, usize)>,
    safe: Vec<(usize, usize)>,
    valid: Vec<(usize, usize)>,
    reductions: Vec<(usize, usize)>,
    sticky: Option<usize>,
    sticky_tiles: Vec<(usize, usize)>,
    bound: Option<i64>,
}

pub(in crate::replicated_decoder) fn range_begin(
    selection: usize,
    op: &str,
    shape: &[usize],
    original: Vec<(usize, usize)>,
) {
    let name = if op == "final_norm" {
        format!("s{selection}/final_norm/input")
    } else {
        let mut parts = op.rsplitn(2, '.');
        let kind = parts.next().unwrap();
        let layer = parts.next().expect("layer RMSNorm name");
        let kind = if kind == "post_norm" {
            "post_attention_norm"
        } else {
            kind
        };
        format!("s{selection}/{layer}/{kind}/input")
    };
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        assert!(state.range_context.is_none());
        state.range_context = Some(RangeContext {
            selection,
            name,
            shape: shape.to_vec(),
            original,
            safe: vec![],
            valid: vec![],
            reductions: vec![],
            sticky: None,
            sticky_tiles: vec![],
            bound: None,
        });
    });
}

pub(in crate::replicated_decoder) fn range_tile(
    bound: i64,
    owner: usize,
    lanes: usize,
    reduction: usize,
    sticky: usize,
) {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        let context = state.range_context.as_mut().expect("RMSNorm guard context");
        context.bound = Some(bound);
        context.safe.extend((0..lanes).map(|i| (owner, i)));
        context.valid.extend((lanes..2 * lanes).map(|i| (owner, i)));
        context.reductions.push((reduction, 0));
        context.sticky = Some(sticky);
        context.sticky_tiles.push((sticky, 0));
    });
}

pub(in crate::replicated_decoder) fn range_end() {
    let context = CAPTURE.with(|slot| slot.borrow_mut().range_context.take().unwrap());
    let Some(bound) = context.bound else {
        return;
    }; // public static proof, no guard/work
    let s = context.selection;
    let prefix = context.name.clone() + "/checked_range/";
    diagnostic(s, &context.name, &context.shape, context.original);
    diagnostic(s, &(prefix.clone() + "safe"), &context.shape, context.safe);
    diagnostic(
        s,
        &(prefix.clone() + "valid"),
        &context.shape,
        context.valid,
    );
    let tiles = context.reductions.len();
    diagnostic(
        s,
        &(prefix.clone() + "all_valid"),
        if tiles == 1 {
            &[]
        } else {
            std::slice::from_ref(&tiles)
        },
        context.reductions,
    );
    diagnostic(
        s,
        &(prefix.clone() + "tile_sticky"),
        &[tiles],
        context.sticky_tiles,
    );
    diagnostic(
        s,
        &(prefix + "sticky"),
        &[],
        vec![(context.sticky.unwrap(), 0)],
    );
    CAPTURE.with(|slot| {
        slot.borrow_mut().guards.push(serde_json::json!({
            "name": context.name, "lower": -bound, "upper": bound, "fallback": 0,
        }))
    });
}

thread_local! {
    static CAPTURE: RefCell<Capture> = RefCell::new(Capture::default());
}

pub(in crate::replicated_decoder) fn enabled() -> bool {
    CAPTURE.with(|slot| slot.borrow().enabled)
}

struct Session;
impl Session {
    fn start() -> Self {
        CAPTURE.with(|slot| {
            assert!(!slot.borrow().enabled, "nested oracle capture");
            *slot.borrow_mut() = Capture {
                enabled: true,
                ..Capture::default()
            };
        });
        Self
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        CAPTURE.with(|slot| {
            let mut state = slot.borrow_mut();
            for cache in &mut state.cache {
                for pair in cache.values_mut() {
                    *pair = (0, 0);
                }
            }
            for parties in state.ready.values_mut() {
                for pairs in parties.iter_mut().flatten() {
                    for pair in pairs {
                        *pair = (0, 0);
                    }
                }
            }
            *state = Capture::default();
        });
    }
}

pub(in crate::replicated_decoder) fn boundary(
    selection: usize,
    id: &str,
    shape: &[usize],
    words: Vec<(usize, usize)>,
) {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        if !state.enabled {
            return;
        }
        assert!(!words.is_empty() && words.len() <= CAPTURE_WORDS);
        assert_eq!(shape.iter().product::<usize>(), words.len());
        assert!(!state
            .boundaries
            .iter()
            .any(|b| b.selection == selection && b.id == id));
        state.metadata_words = state.metadata_words.checked_add(words.len()).unwrap();
        assert!(
            state.metadata_words <= CAPTURE_WORDS,
            "bounded semantic coordinate metadata exhausted"
        );
        state.boundaries.push(Boundary {
            selection,
            id: id.to_owned(),
            shape: shape.to_vec(),
            words,
            oracle_name: None,
            batch_dimension: true,
        });
    });
}

/// Explicit diagnostic view, whose shape already omits batch. Compiler must
/// register actual native coordinates, never reconstructed/fabricated values.
/// Useful for guard input/safe/valid and final aggregate acceptance. Guard-tile
/// scalar reductions require explicit tile metadata; do not pretend a per-tile
/// all_valid scalar is the whole-site aggregate when there is more than one tile.
pub(in crate::replicated_decoder) fn diagnostic(
    selection: usize,
    oracle_name: &str,
    shape: &[usize],
    words: Vec<(usize, usize)>,
) {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        if !state.enabled {
            return;
        }
        assert!(!words.is_empty() && words.len() <= CAPTURE_WORDS);
        assert_eq!(shape.iter().product::<usize>(), words.len());
        assert!(!state
            .boundaries
            .iter()
            .any(|b| b.selection == selection && b.id == oracle_name));
        state.metadata_words = state.metadata_words.checked_add(words.len()).unwrap();
        assert!(
            state.metadata_words <= CAPTURE_WORDS,
            "bounded diagnostic coordinate metadata exhausted"
        );
        state.boundaries.push(Boundary {
            selection,
            id: oracle_name.to_owned(),
            shape: shape.to_vec(),
            words,
            oracle_name: Some(oracle_name.to_owned()),
            batch_dimension: false,
        });
    });
}

pub(in crate::replicated_decoder) fn span(selection: usize, id: &str, start: usize, end: usize) {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        if state.enabled {
            state.spans.push(
                serde_json::json!({"selection": selection, "id": id, "start": start, "end": end}),
            );
        }
    });
}

pub(super) fn retiring(worker: &Worker) {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        if !state.enabled {
            return;
        }
        if matches!(
            worker.program.nodes[worker.step].code,
            Code::TensorLoop { .. }
        ) && worker.loop_offset < worker.program.nodes[worker.step].lanes
        {
            return;
        }
        let role = worker.party as usize;
        if let Some(limit) = state.streaming_limit {
            // Price BOTH cache insertion and every newly ready alias before any
            // private copy. The public preflight includes this construction peak.
            let additions = state.boundaries.iter().flat_map(|b| b.words.iter().copied())
                .filter(|w| w.0 == worker.step && !state.cache[role].contains_key(w))
                .collect::<BTreeSet<_>>();
            let copies: usize = state.boundaries.iter().enumerate()
                .filter(|(i, b)| !state.finished[role].contains(i) && b.words.iter()
                    .all(|w| state.cache[role].contains_key(w) || additions.contains(w)))
                .map(|(_, b)| b.words.len()).sum();
            let peak=state.words.checked_add(2 * (additions.len() + copies)).unwrap();
            assert!(peak<=limit, "stream capture preadmission exceeded");
            state.streaming_peak=state.streaming_peak.max(peak);
        }
        let requested: BTreeSet<_> = state
            .boundaries
            .iter()
            .flat_map(|b| b.words.iter().copied())
            .filter(|(owner, _)| *owner == worker.step)
            .collect();
        for coordinate @ (owner, index) in requested {
            let pair = worker
                .word(owner, index, worker.program.schedule_access())
                .expect("native checkpoint coordinate unavailable");
            if state.cache[role].insert(coordinate, pair).is_none() {
                state.words += 2;
            }
        }
        for index in 0..state.boundaries.len() {
            if state.finished[role].contains(&index) {
                continue;
            }
            let words = &state.boundaries[index].words;
            if !words
                .iter()
                .all(|word| state.cache[role].contains_key(word))
            {
                continue;
            }
            let mut pairs = Vec::new();
            pairs.try_reserve_exact(words.len()).expect("checkpoint reservation failed");
            assert!(pairs.capacity() == words.len(), "checkpoint capacity refused");
            pairs.extend(words.iter().map(|word| state.cache[role][word]));
            state.words += 2 * pairs.len();
            state
                .ready
                .entry(index)
                .or_insert_with(|| std::array::from_fn(|_| None))[role] = Some(pairs);
            state.finished[role].insert(index);
        }
        // A copied coordinate can retire once no unresolved boundary needs it.
        let needed: BTreeSet<_> = state
            .boundaries
            .iter()
            .enumerate()
            .filter(|(index, _)| !state.finished[role].contains(index))
            .flat_map(|(_, b)| b.words.iter().copied())
            .collect();
        let before = state.cache[role].len();
        state.cache[role].retain(|coordinate, _| needed.contains(coordinate));
        state.words -= 2 * (before - state.cache[role].len());
        assert!(
            state.words <= CAPTURE_WORDS,
            "drain bounded checkpoints sooner"
        );
    });
}

fn drain() -> Vec<serde_json::Value> {
    let complete: Vec<_> = CAPTURE.with(|slot| slot.borrow().ready.iter()
        .filter(|(_,p)|p.iter().all(Option::is_some)).map(|(i,_)|*i).collect());
    complete.into_iter().map(|index| {
                let boundary = CAPTURE.with(|slot|slot.borrow().boundaries[index].clone());
                let values = take_ready(index).unwrap();
                let mut record = serde_json::json!({
                    "selection": boundary.selection, "id": boundary.id,
                    "shape": boundary.shape,
                    // Reconstruct this authorized public-fixture checkpoint now;
                    // never retain all three parties' histories in the record queue.
                    "values": values.as_slice(),
                });
                if let Some(name) = &boundary.oracle_name {
                    record["oracle_name"] = serde_json::json!(name);
                    record["batch_dimension"] = serde_json::json!(boundary.batch_dimension);
                }
                record
            }).collect()
}

fn drain_into(records: &mut Vec<serde_json::Value>, words: &mut usize) {
    for record in drain() {
        *words += record["values"].as_array().unwrap().len();
        assert!(*words <= CAPTURE_WORDS,
            "bounded clear-fixture history exhausted; use incremental comparator instead of retaining history");
        records.push(record);
    }
}

/// One admitted alias only. Other ready aliases remain with Capture, not a
/// reconstructed Vec/JSON spool. Collector drain above retains its old API.
fn take_ready(index: usize) -> Option<zeroize::Zeroizing<Vec<i64>>> {
    CAPTURE.with(|slot| {
        let mut state = slot.borrow_mut();
        let parties = state.ready.get(&index)?;
        if !parties.iter().all(Option::is_some) { return None; }
        let n = state.boundaries.get(index)?.words.len();
        let mut clear = zeroize::Zeroizing::new(Vec::new());
        clear.try_reserve_exact(n).ok()?;
        let mut parties = zeroize::Zeroizing::new(state.ready.remove(&index)?.map(Option::unwrap));
        for lane in 0..n {
            for role in 0..3 {
                assert!(parties[role][lane].1 == parties[(role + 1) % 3][lane].0,
                    "stream replicated overlap mismatch");
            }
            clear.push(parties.iter().fold(0u64, |sum, p| sum.wrapping_add(p[lane].0)) as i64);
        }
        for pairs in parties.iter_mut() { pairs.fill((0, 0)); }
        state.words -= 6 * n;
        state.boundaries[index].words.clear();
        state.boundaries[index].words.shrink_to_fit();
        Some(clear)
    })
}

// Exactly one order-only grammar. Python consumes these public descriptors and
// checks them against unchanged run_decoder callbacks/tape requests.
struct StreamGrammar {
    demands: Vec<serde_json::Value>,
}
impl StreamGrammar {
    fn checkpoint(&mut self, name: String, shape: &[usize]) {
        self.demands.push(serde_json::json!({"kind": "C", "name": name, "shape": shape}));
    }
    fn tape(&mut self, owner: &str, name: String, shape: &[usize], shift: usize) {
        self.demands.push(serde_json::json!({"kind": "T", "owner": owner,
            "name": name, "shape": shape, "shift": shift}));
    }
    fn norm(&mut self, owner: &str, name: String, shape: &[usize], guards: &BTreeSet<String>) {
        let input = format!("{name}/input");
        if guards.contains(&input) {
            self.checkpoint(input.clone(), shape);
            let tiles = shape.iter().product::<usize>().div_ceil(128);
            for (suffix, s) in [("safe", shape.to_vec()), ("valid", shape.to_vec()),
                ("all_valid", if tiles == 1 { vec![] } else { vec![tiles] }),
                ("tile_sticky", vec![tiles]), ("sticky", vec![])] {
                self.checkpoint(format!("{input}/checked_range/{suffix}"), &s);
            }
        }
        let rows = &shape[..shape.len()-1];
        for (suffix, scalar) in [("squares", false), ("mean", true),
            ("rsqrt/u", true), ("rsqrt/u2", true), ("rsqrt/u3", true),
            ("rsqrt/u4", true), ("rsqrt/polynomial", true), ("rsqrt/out", true),
            ("normalize", false), ("gamma", false)] {
            self.tape(owner, format!("{name}/{suffix}"), if scalar { rows } else { shape }, 18);
        }
        self.checkpoint(name, shape);
    }
    fn linear(&mut self, owner: &str, name: String, shape: &[usize], checkpoint: String) {
        self.tape(owner, name, shape, 18);
        self.checkpoint(checkpoint, shape);
    }
    fn build(c: &serde_json::Value, guards: &BTreeSet<String>, checked: bool) -> Self {
        let size = |key: &str| c[key].as_u64().unwrap() as usize;
        let (h,k,d,hidden,mid,v,layers) = (size("num_attention_heads"), size("num_key_value_heads"),
            size("head_dim"), size("hidden_size"), size("intermediate_size"), size("vocab_size"), size("num_hidden_layers"));
        let mut g = Self { demands: vec![] };
        for s in 0..2 {
            let n = 2+s;
            let r = format!("s{s}/");
            g.checkpoint(format!("{r}input.tokens"), &[n]);
            g.checkpoint(format!("{r}embedding"), &[n,hidden]);
            for l in 0..layers {
                let p = format!("{r}layer.{l}/");
                let owner = |op: &str| format!("{r}layer.{l}.{op}");
                g.norm(&owner("input_norm"), format!("{p}input_norm"), &[n,hidden], guards);
                for (kind, heads) in [("q",h),("k",k),("v",k)] {
                    let a = format!("{p}{kind}_proj");
                    g.linear(&owner(&format!("{kind}_linear")), a.clone(), &[n,heads*d], a);
                    g.checkpoint(format!("{p}{kind}_heads"), &[heads,n,d]);
                    if kind != "v" {
                        if c["model_type"] == "qwen3" {
                            g.norm(&owner(&format!("{kind}_norm")), format!("{p}{kind}_norm"), &[heads,n,d], guards);
                        }
                        for j in 0..heads { for i in 0..n { for suffix in ["cos","sin"] {
                            g.tape(&owner(&format!("rope_{kind}")), format!("{p}{kind}_rotary/h{j}/p{i}/{suffix}"), &[d], 18);
                        } } }
                        g.checkpoint(format!("{p}{kind}_rotary"), &[heads,n,d]);
                    }
                }
                g.checkpoint(format!("{p}full_prefix_k"), &[k,n,d]);
                g.checkpoint(format!("{p}full_prefix_v"), &[k,n,d]);
                for j in 0..h { for i in 0..n {
                    g.tape(&owner("attention_scores"), format!("{p}scores/h{j}/r{i}"), &[i+1], 18);
                } }
                g.checkpoint(format!("{p}scores"), &[h,n,n]);
                g.tape(&owner("attention_scale"), format!("{p}scale"), &[h,n,n], 18);
                g.checkpoint(format!("{p}scaled_scores"), &[h,n,n]);
                g.checkpoint(format!("{p}causal_mask"), &[h,n,n]);
                for j in 0..h { for i in 0..n {
                    let a = format!("{p}softmax/h{j}/r{i}");
                    g.tape(&owner("softmax"), format!("{a}/reduce"), &[i+1], 5);
                    for t in 0..5 { g.tape(&owner("softmax"), format!("{a}/square.{t}"), &[i+1], 18); }
                    for t in ["c","w","xw","r","e2","out"] {
                        g.tape(&owner("softmax"), format!("{a}/reciprocal/{t}"), &[], 18);
                    }
                    g.tape(&owner("softmax"), format!("{a}/probabilities"), &[i+1], 18);
                } }
                g.checkpoint(format!("{p}probabilities"), &[h,n,n]);
                for j in 0..h { for i in 0..n {
                    g.tape(&owner("attention_values"), format!("{p}context/h{j}/r{i}"), &[d], 18);
                } }
                g.checkpoint(format!("{p}context"), &[h,n,d]);
                g.checkpoint(format!("{p}merged"), &[n,h*d]);
                g.linear(&owner("o_proj"), format!("{p}o_proj"), &[n,hidden], format!("{p}o_proj"));
                g.checkpoint(format!("{p}attention_residual"), &[n,hidden]);
                g.norm(&owner("post_norm"), format!("{p}post_attention_norm"), &[n,hidden], guards);
                for op in ["gate_proj","up_proj"] {
                    g.linear(&owner(op), format!("{p}{op}"), &[n,mid], format!("{p}{op}"));
                }
                for suffix in ["x2","x4","x6","low.x","low.x2","high.x","high.x2","high.x4","high.x6"] {
                    g.tape(&owner("silu"), format!("{p}silu/{suffix}"), &[n,mid], 18);
                }
                g.checkpoint(format!("{p}silu"), &[n,mid]);
                g.linear(&owner("gated_multiply"), format!("{p}gate_up"), &[n,mid], format!("{p}gate_up"));
                g.linear(&owner("down_proj"), format!("{p}down_proj"), &[n,hidden], format!("{p}down_proj"));
                g.checkpoint(format!("{p}output"), &[n,hidden]);
            }
            g.norm(&format!("{r}final_norm"), format!("{r}final_norm"), &[n,hidden], guards);
            g.checkpoint(format!("{r}last_hidden"), &[hidden]);
            g.linear(&format!("{r}output_head"), format!("{r}head"), &[v], format!("{r}logits"));
            g.checkpoint(format!("{r}selected"), &[]);
            g.checkpoint(format!("{r}feedback"), &[n+1]);
        }
        if checked { g.checkpoint("acceptance.valid".into(), &[]); }
        g
    }
}

fn stream_boundary_name(b: &Boundary) -> String {
    if let Some(name) = &b.oracle_name { return name.clone(); }
    let (prefix, op) = if let Some((layer, op)) = b.id.rsplit_once('.') {
        (format!("s{}/{layer}/", b.selection), op)
    } else { (format!("s{}/", b.selection), b.id.as_str()) };
    let alias = match op {
        "token_lookup" => "embedding", "input.tokens" => "input.tokens",
        "feedback.history" => "feedback", "output_head" => "logits",
        "token_selection" | "token_feedback" => "selected",
        "q_linear" => "q_proj", "k_linear" => "k_proj", "v_linear" => "v_proj",
        "rope_q" => "q_rotary", "rope_k" => "k_rotary",
        "key_append" | "key_view" => "full_prefix_k",
        "value_append" | "value_view" => "full_prefix_v",
        "attention_scores" => "scores", "attention_scale" => "scaled_scores",
        "softmax" => "probabilities", "attention_values" => "context",
        "attention_hidden" => "merged", "post_norm" => "post_attention_norm",
        "gated_multiply" => "gate_up", "mlp_residual" => "output", other => other,
    };
    // Dotted root IDs are not layer names.
    if b.id == "input.tokens" { return format!("s{}/input.tokens", b.selection); }
    if b.id == "feedback.history" { return format!("s{}/feedback", b.selection); }
    prefix + alias
}

struct StreamPlan {
    meta: serde_json::Value,
    capture_peak: usize,
    pending_peak: usize,
    records: Vec<usize>,
    record_ends: Vec<usize>,
    span_ends: Vec<usize>,
    terminal: Option<usize>,
}

fn stream_preflight(fixture: &Fixture) -> StreamPlan {
    let (program, clear, config, _, sources, policy, mode, config_bytes) = fixture;
    let checked = policy.range_policy == RangePolicy::Checked;
    CAPTURE.with(|slot| {
        let state = slot.borrow();
        // Separate public construction interval, before any cloned declaration,
        // name tree or JSON owner. No native workers/keys/private captures exist
        // yet. Two declaration copies, geometric Vec capacity and string/tree
        // construction fit this fixed scratch ceiling; no retroactive admission.
        let mut public_size=CountWriter(0);
        serde_json::to_writer(&mut public_size,&state.boundaries).unwrap();
        serde_json::to_writer(&mut public_size,&state.spans).unwrap();
        serde_json::to_writer(&mut public_size,&state.guards).unwrap();
        serde_json::to_writer(&mut public_size,config).unwrap();
        serde_json::to_writer(&mut public_size,config_bytes).unwrap();
        serde_json::to_writer(&mut public_size,sources).unwrap();
        let h=config["num_attention_heads"].as_u64().unwrap() as usize;
        let k=config["num_key_value_heads"].as_u64().unwrap() as usize;
        let layers=config["num_hidden_layers"].as_u64().unwrap() as usize;
        let row_terms=17usize.checked_mul(h).unwrap().checked_add(2usize.checked_mul(k).unwrap()).unwrap();
        let mut demand_ceiling=1usize;
        for n in [2usize,3] {
            let per_layer=110usize.checked_add(row_terms.checked_mul(n).unwrap()).unwrap();
            demand_ceiling=demand_ceiling.checked_add(24usize.checked_add(layers.checked_mul(per_layer).unwrap()).unwrap()).unwrap();
        }
        let construction=public_size.0.checked_mul(8).unwrap()
            .checked_add(demand_ceiling.checked_mul(2048).unwrap()).unwrap();
        assert!(construction<=8<<20 && construction<=MAX_PROGRAM_BYTES,
            "public stream construction refused before allocation");
        let guards: BTreeSet<_> = state.guards.iter().map(|g| g["name"].as_str().unwrap().to_owned()).collect();
        let mut grammar = StreamGrammar::build(config, &guards, checked);
        assert!(grammar.demands.len()<=demand_ceiling, "public grammar count exceeded quote");
        let mut records = vec![];
        let mut used = BTreeSet::new();
        let record_ends: Vec<_> = state.boundaries.iter().map(|b|
            b.words.iter().map(|w| w.0+1).max().unwrap()).collect();
        let span_ends: Vec<_> = state.spans.iter().map(|s| s["end"].as_u64().unwrap() as usize).collect();
        let mut tape_words = vec![0usize; state.spans.len()];
        let mut last_tape = vec![0usize; state.spans.len()];
        let mut checkpoint_words = 0usize;
        for (i,d) in grammar.demands.iter_mut().enumerate() {
            let shape: Vec<_> = d["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
            let words = shape.iter().try_fold(1usize, |n,w| n.checked_mul(*w)).unwrap();
            assert!(words > 0 && words <= CAPTURE_WORDS, "stream individual array bound");
            if d["kind"] == "C" {
                let aliases: Vec<_> = state.boundaries.iter().enumerate()
                    .filter(|(_, b)| stream_boundary_name(b) == d["name"].as_str().unwrap())
                    .map(|(j,b)| {
                        let normalized = if b.batch_dimension { &b.shape[1..] } else { &b.shape[..] };
                        let scalar_feedback = b.id == "token_feedback" && normalized.iter().product::<usize>() == 1;
                        assert!(normalized == shape || scalar_feedback && shape.is_empty(), "stream declaration shape");
                        assert!(used.insert(j), "stream duplicate alias");
                        records.push(j);
                        checkpoint_words = checkpoint_words.checked_add(words).unwrap();
                        j
                    }).collect();
                assert!(!aliases.is_empty(), "stream missing native checkpoint alias");
                d["aliases"] = serde_json::json!(aliases);
                d["end"] = serde_json::json!(aliases.iter().map(|j| record_ends[*j]).max().unwrap());
            } else {
                let owner = d["owner"].as_str().unwrap();
                let matches: Vec<_> = state.spans.iter().enumerate().filter(|(_, s)|
                    format!("s{}/{}", s["selection"].as_u64().unwrap(), s["id"].as_str().unwrap()) == owner).map(|(j,_)| j).collect();
                assert!(matches.len() == 1, "stream exact span owner required");
                let j = matches[0];
                tape_words[j] = tape_words[j].checked_add(words).unwrap();
                last_tape[j] = i;
                d["span"] = serde_json::json!(j);
                d["end"] = serde_json::json!(span_ends[j]);
            }
        }
        assert!(used.len() == state.boundaries.len(), "stream extra native alias");
        let mut intervals: Vec<_> = state.spans.iter().filter(|s| s["start"] != s["end"])
            .map(|s| (s["start"].as_u64().unwrap(),s["end"].as_u64().unwrap())).collect();
        intervals.sort_unstable();
        assert!(intervals.windows(2).all(|w| w[0].1 <= w[1].0), "stream overlapping spans");
        let terminal = if checked && guards.is_empty() {
            let aliases = grammar.demands.last().unwrap()["aliases"].as_array().unwrap();
            assert!(aliases.len() == 1, "checked-empty needs one actual acceptance slot");
            let j = aliases[0].as_u64().unwrap() as usize;
            let b = &state.boundaries[j];
            assert!(b.selection == 0 && b.oracle_name.as_deref() == Some("acceptance.valid")
                && b.shape.is_empty() && b.words.len() == 1 && !b.batch_dimension,
                "checked-empty native acceptance declaration");
            Some(j)
        } else { None };
        let mut frontier = 0usize;
        let mut delivered = BTreeSet::new();
        let (mut capture_peak,mut pending_peak) = (0usize,0usize);
        let mut frontiers = vec![];
        for (i,d) in grammar.demands.iter().enumerate() {
            frontier = frontier.max(d["end"].as_u64().unwrap() as usize);
            assert!(frontier <= program.logical_len());
            // Conservative construction overlap: coordinate union is charged
            // even for already-ready aliases until their semantic delivery.
            let union: BTreeSet<_> = state.boundaries.iter().enumerate()
                .filter(|(j,_)| !delivered.contains(j)).flat_map(|(_,b)| b.words.iter().copied())
                .filter(|w| w.0 < frontier).collect();
            let ready: usize = state.boundaries.iter().enumerate()
                .filter(|(j,_)| !delivered.contains(j) && record_ends[*j] <= frontier)
                .map(|(_,b)| b.words.len()).sum();
            let captured = 6usize.checked_mul(union.len().checked_add(ready).unwrap()).unwrap();
            capture_peak = capture_peak.max(captured);
            let pending: usize = state.spans.iter().enumerate().filter(|(j,s)|
                s["start"].as_u64().unwrap() < frontier as u64 && last_tape[*j] >= i)
                .map(|(j,_)| tape_words[j]).sum();
            pending_peak = pending_peak.max(pending);
            frontiers.push(serde_json::json!([frontier,captured,pending]));
            if d["kind"] == "C" { for j in d["aliases"].as_array().unwrap() {
                delivered.insert(j.as_u64().unwrap() as usize);
            } }
        }
        assert!(capture_peak <= CAPTURE_WORDS && pending_peak <= CAPTURE_WORDS, "stream frontier bound refused");
        let total_tape: usize = tape_words.iter().sum();
        assert!(pending_peak < total_tape, "stream must release, not retain entire tape");
        let boundaries: Vec<_> = state.boundaries.iter().map(|b| serde_json::json!({
            "selection": b.selection, "id": b.id, "shape": b.shape,
            "oracle_name": b.oracle_name, "batch_dimension": b.batch_dimension,
            "coordinates": b.words,
        })).collect();
        let source_words: usize = sources.keys().map(|k| clear[k].len()).sum();
        let mut source_descriptors = serde_json::to_value(sources).unwrap();
        for descriptor in source_descriptors.as_object_mut().unwrap().values_mut() {
            descriptor.as_object_mut().unwrap().remove("public_q18");
        }
        let meta = serde_json::json!({"config": config, "config_bytes": config_bytes, "policy": policy,
            "provenance": "generated", "recipe": "generated-q18-v1", "program": hex(&program.digest()),
            "fixture_mode": mode, "expected_accepted": mode != "checked_invalid",
            "sources": source_descriptors, "boundaries": boundaries, "spans": state.spans, "guards": state.guards,
            "demands": grammar.demands, "frontiers": frontiers, "terminal": terminal,
            "capture_peak": capture_peak, "pending_peak": pending_peak, "tape_words": tape_words,
            "source_words": source_words, "checkpoint_words": checkpoint_words, "total_tape": total_tape,
            "invocations": program.work_budget().operations(), "logical_len": program.logical_len(),
            "outputs": 2, "input_rows": 2});
        // BLOCKED source proof: the estimates below are not a simultaneous
        // actual-owner inventory. In particular, adapt_tapes' per-lane tuple
        // dictionary overlaps masks/layout/residue object arrays; producer Vec
        // capacity and retained Encoded::_owner overlap the old queue BEFORE
        // observe can reject. Do not treat this assertion as capacity evidence.
        // Closing that proof remains mandatory, not waived by this estimate.
        let mut count = CountWriter(0);
        serde_json::to_writer(&mut count, &meta).unwrap();
        let metadata_bytes = count.0;
        let boundary_capacity: usize = state.boundaries.iter().map(|b|
            b.words.capacity()*16 + b.shape.capacity()*8 + b.id.capacity()
                + b.oracle_name.as_ref().map_or(0,String::capacity)).sum();
        let record_max = state.boundaries.iter().map(|b| b.words.len()).max().unwrap();
        let bytes = metadata_bytes.checked_mul(24).unwrap()
            .checked_add(boundary_capacity).unwrap()
            .checked_add(capture_peak.checked_mul(128).unwrap()).unwrap()
            .checked_add(pending_peak.checked_mul(128).unwrap()).unwrap()
            .checked_add(usize::try_from(program.work_budget().operations()).unwrap().checked_mul(512).unwrap()).unwrap()
            .checked_add(source_words.checked_mul(80).unwrap()).unwrap()
            .checked_add(record_max.checked_mul(80).unwrap()).unwrap()
            .checked_add(2 * 524296 + 4096 + 2048 * puma::wire::MAX_FRAME_BYTES + 4096).unwrap();
        assert!(bytes <= MAX_PROGRAM_BYTES, "additional stream owner quote refused");
        StreamPlan { meta, capture_peak, pending_peak, records, record_ends, span_ends, terminal }
    })
}

struct CountWriter(usize);
impl std::io::Write for CountWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.checked_add(b.len()).ok_or(std::io::ErrorKind::InvalidData)?;
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

#[cfg(unix)]
fn stream_send(w: &mut StreamExchange, kind: u8, seq: u32, index: usize, count: usize, payload: &[u8]) -> std::io::Result<()> {
    w.check()?;
    let mut header = [0u8;24];
    header[..4].copy_from_slice(b"POT1"); header[4]=1; header[5]=kind;
    for (at,n) in [(8,seq),(12,u32::try_from(index).unwrap()),(16,u32::try_from(count).unwrap()),
        (20,u32::try_from(payload.len()).unwrap())] { header[at..at+4].copy_from_slice(&n.to_le_bytes()); }
    // Retain even a partially sent frame until owned cleanup completes.
    w.encoded = zeroize::Zeroizing::new(Vec::with_capacity(header.len()+payload.len()));
    w.encoded.extend_from_slice(&header);
    w.encoded.extend_from_slice(payload);
    w.observed.final_write=kind==9;
    if kind == 9 { w.final_encoded = zeroize::Zeroizing::new(w.encoded.to_vec()); }
    w.write_encoded()
}

#[cfg(unix)]
fn stream_command(r: &mut StreamExchange, seq: u32) -> std::io::Result<(u8,usize)> {
    let mut h=[0u8;24]; r.read_exact_bytes(&mut h)?;
    let word=|at| u32::from_le_bytes(h[at..at+4].try_into().unwrap());
    if &h[..4]!=b"POT1" || h[4]!=1 || h[6..8]!=[0,0] || word(8)!=seq
        || !(32..=37).contains(&h[5]) || word(16)!=0 || word(20)!=0 {
        return r.fail(std::io::ErrorKind::InvalidData);
    }
    if h[5]>=34 && word(12)!=0 { return r.fail(std::io::ErrorKind::InvalidData); }
    Ok((h[5],word(12) as usize))
}

// Unix-only TEST adapter. No blocking-pipe fallback, listener, helper thread,
// external dependency or raw-FD ownership reconstruction. This is an exchange
// deadline, not preemption of spawn/native calls or a kernel reap guarantee.
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq)]
enum StreamCancelPhase { Read, WritePending, FinalPending, TrailingRead, LiveExit }

#[cfg(unix)]
#[derive(Debug, Default)]
// Regression observations only: not admission units, capacity quotes or byte guarantees.
struct StreamObservations {
    #[cfg(test)]
    retry_pauses: usize,
    read_calls: usize,
    read_bytes: usize,
    write_bytes: usize,
    write_pending: bool,
    final_write: bool,
    trailing_read: bool,
    trailing_eof: bool,
    live_waits: usize,
    // Only OS/process errors, never protocol bytes or private material.
    // Tuple: syscall site, kind, raw OS code, underlying source if present.
    first_io_error: Option<(&'static str, std::io::ErrorKind, Option<i32>, Option<String>)>,
    cleanup_io_error: Option<(&'static str, std::io::ErrorKind, Option<i32>, Option<String>)>,
}

#[cfg(unix)]
struct StreamExchange {
    child: std::process::Child,
    socket: Option<std::os::unix::net::UnixStream>,
    deadline: std::time::Instant,
    cleanup_allowance: std::time::Duration,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    // Phase-driven cancellation injection for ordinary tiny-peer tests.
    cancel_when: Option<StreamCancelPhase>,
    observed: StreamObservations,
    first_error: Option<std::io::ErrorKind>,
    cleanup_error: Option<std::io::ErrorKind>,
    reaped: bool,
    cleanup_overdue: bool,
    encoded: zeroize::Zeroizing<Vec<u8>>,
    final_encoded: zeroize::Zeroizing<Vec<u8>>,
    clear_payload: zeroize::Zeroizing<Vec<i64>>,
    final_components: Vec<zeroize::Zeroizing<Vec<u64>>>,
}

#[cfg(unix)]
impl StreamExchange {
    const SLICE: std::time::Duration = std::time::Duration::from_millis(20);

    fn spawn(command: &mut std::process::Command, budget: std::time::Duration) -> std::io::Result<Self> {
        use std::os::fd::OwnedFd;
        let deadline = std::time::Instant::now()+budget;
        let (socket, peer) = std::os::unix::net::UnixStream::pair()?;
        // Only the parent endpoint polls. Child descriptors remain blocking.
        socket.set_nonblocking(true)?;
        let input: OwnedFd = peer.try_clone()?.into();
        let output: OwnedFd = peer.into();
        // Command retains its Stdio values after spawn. Give those descriptors
        // back immediately, on both spawn outcomes; otherwise EOF can never arrive.
        command.stdin(std::process::Stdio::from(input))
            .stdout(std::process::Stdio::from(output)).stderr(std::process::Stdio::null());
        let child = command.spawn();
        command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null());
        let mut exchange=Self { child: child?, socket: Some(socket), deadline,
            cleanup_allowance: std::time::Duration::from_secs(2),
            cancelled: Default::default(),
            cancel_when: None, observed: StreamObservations::default(),
            first_error: None, cleanup_error: None, reaped: false, cleanup_overdue: false,
            encoded: zeroize::Zeroizing::new(vec![]), final_encoded: zeroize::Zeroizing::new(vec![]),
            clear_payload: zeroize::Zeroizing::new(vec![]), final_components: vec![] };
        if let Err(error)=exchange.check() {
            exchange.cleanup(); // Spawn can consume D; reject before any INIT.
            return Err(error);
        }
        Ok(exchange)
    }

    fn fail<T>(&mut self, kind: std::io::ErrorKind) -> std::io::Result<T> {
        let first = *self.first_error.get_or_insert(kind);
        Err(first.into())
    }

    fn observe_io_error(&mut self, site: &'static str, error: &std::io::Error, cleanup: bool) {
        let (kind, detail) = if cleanup {
            (self.cleanup_error, &mut self.observed.cleanup_io_error)
        } else {
            (self.first_error, &mut self.observed.first_io_error)
        };
        if kind.is_none() && detail.is_none() {
            *detail=Some((site, error.kind(), error.raw_os_error(),
                std::error::Error::source(error).map(ToString::to_string)));
        }
    }

    fn check(&mut self) -> std::io::Result<std::time::Duration> {
        self.check_at(std::time::Instant::now())
    }

    fn check_at(&mut self, now: std::time::Instant) -> std::io::Result<std::time::Duration> {
        use std::sync::atomic::Ordering;
        if let Some(kind) = self.first_error { return Err(kind.into()); }
        let phase_ready=match self.cancel_when {
            Some(StreamCancelPhase::Read)=>self.observed.read_calls>0,
            Some(StreamCancelPhase::WritePending)=>self.observed.write_bytes>0 && self.observed.write_pending,
            Some(StreamCancelPhase::FinalPending)=>self.observed.final_write && self.observed.write_bytes>0 && self.observed.write_pending,
            Some(StreamCancelPhase::TrailingRead)=>self.observed.trailing_read && self.observed.read_calls>0,
            Some(StreamCancelPhase::LiveExit)=>self.observed.trailing_eof && self.observed.live_waits>0,
            None=>false,
        };
        if phase_ready { self.cancelled.store(true,Ordering::Relaxed); }
        if self.cancelled.load(Ordering::Relaxed) { return self.fail(std::io::ErrorKind::Interrupted); }
        match self.deadline.checked_duration_since(now) {
            Some(left) if !left.is_zero() => Ok(left.min(Self::SLICE)),
            _ => self.fail(std::io::ErrorKind::TimedOut),
        }
    }

    fn retry(error: &std::io::Error) -> bool {
        matches!(error.kind(), std::io::ErrorKind::Interrupted |
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)
    }

    fn retry_pause(&mut self) -> std::io::Result<()> {
        self.retry_pause_with(std::time::Instant::now, std::thread::sleep)
    }

    // Same absolute D on both sides of the bounded sleep. The injected clock
    // and sleeper test this calculation without a second retry algorithm.
    fn retry_pause_with(&mut self, mut now: impl FnMut() -> std::time::Instant,
        mut sleep: impl FnMut(std::time::Duration)) -> std::io::Result<()> {
        let left=self.check_at(now())?;
        #[cfg(test)]
        { self.observed.retry_pauses=self.observed.retry_pauses.saturating_add(1); }
        sleep(left);
        self.check_at(now()).map(|_| ())
    }

    // Shared outcome seam for real direct syscalls and deterministic retry tests.
    // A late syscall return cannot contribute accepted progress.
    fn accept_io(&mut self, result: std::io::Result<usize>, writing: bool) -> std::io::Result<Option<usize>> {
        self.accept_io_at(result,writing,std::time::Instant::now())
    }

    fn accept_io_at(&mut self, result: std::io::Result<usize>, writing: bool,
        now: std::time::Instant) -> std::io::Result<Option<usize>> {
        self.check_at(now)?;
        match result {
            Ok(0) if writing=>self.fail(std::io::ErrorKind::WriteZero),
            Ok(n)=>{
                if writing { self.observed.write_bytes=self.observed.write_bytes.saturating_add(n); }
                else { self.observed.read_bytes=self.observed.read_bytes.saturating_add(n); }
                Ok(Some(n))
            }
            Err(e) if Self::retry(&e)=>Ok(None),
            Err(e)=>{
                self.observe_io_error(if writing { "write" } else { "read" }, &e, false);
                self.fail(e.kind())
            }
        }
    }

    fn write_encoded(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        let mut offset = 0;
        while offset < self.encoded.len() {
            self.check()?;
            let result = self.socket.as_mut().unwrap().write(&self.encoded[offset..]);
            if let Some(n)=self.accept_io(result,true)? {
                offset+=n;
                self.observed.write_pending=offset<self.encoded.len();
            } else {
                self.retry_pause()?;
            }
        }
        self.check().map(|_| ())
    }

    fn read_bytes(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        use std::io::Read;
        loop {
            self.check()?;
            let result = self.socket.as_mut().unwrap().read(bytes);
            self.observed.read_calls=self.observed.read_calls.saturating_add(1);
            if let Some(n)=self.accept_io(result,false)? { return Ok(n); }
            self.retry_pause()?;
        }
    }

    fn read_exact_bytes(&mut self, mut bytes: &mut [u8]) -> std::io::Result<()> {
        while !bytes.is_empty() {
            let n = self.read_bytes(bytes)?;
            if n == 0 { return self.fail(std::io::ErrorKind::UnexpectedEof); }
            bytes = &mut bytes[n..];
        }
        self.check().map(|_| ())
    }

    fn finish_exchange(&mut self) -> std::io::Result<()> {
        self.check()?;
        if let Err(e) = self.socket.as_ref().unwrap().shutdown(std::net::Shutdown::Write) {
            self.observe_io_error("shutdown_write", &e, false);
            return self.fail(e.kind());
        }
        let mut trailing = [0];
        self.observed.trailing_read=true;
        if self.read_bytes(&mut trailing)? != 0 { return self.fail(std::io::ErrorKind::InvalidData); }
        self.observed.trailing_eof=true;
        loop {
            self.check()?;
            let status = self.child.try_wait();
            // try_wait may already have reaped; retain that fact even at D.
            if matches!(status, Ok(Some(_))) { self.reaped = true; }
            if matches!(status, Ok(None)) { self.observed.live_waits=self.observed.live_waits.saturating_add(1); }
            let left = self.check()?;
            match status {
                Ok(Some(status)) if status.success() => return Ok(()),
                Ok(Some(_)) => return self.fail(std::io::ErrorKind::InvalidData),
                Ok(None) => std::thread::sleep(left.min(std::time::Duration::from_millis(5))),
                Err(e) => {
                    self.observe_io_error("try_wait", &e, false);
                    return self.fail(e.kind());
                }
            }
        }
    }

    fn cleanup(&mut self) {
        self.cleanup_observed(|_| {});
    }

    fn record_cleanup_shutdown(error: &mut Option<std::io::ErrorKind>, result: std::io::Result<()>) {
        if let Err(e)=result {
            // Only idempotent local shutdown is benign, never exchange I/O.
            if e.kind()!=std::io::ErrorKind::NotConnected { error.get_or_insert(e.kind()); }
        }
    }

    fn cleanup_observed(&mut self, mut observe: impl FnMut(&Self)) {
        // NativePump and Session remain live outside the inner catch_unwind.
        // C bounds ordinary observation only. At C retain custody and continue
        // owned reap, even if the OS makes this exceed C. Never detach/abandon.
        observe(self);
        let until = std::time::Instant::now()+self.cleanup_allowance;
        if !self.reaped {
            if let Err(e) = self.child.kill() {
                self.observe_io_error("cleanup_kill", &e, true);
                self.cleanup_error.get_or_insert(e.kind());
            }
        }
        if let Some(socket) = &self.socket {
            let result=socket.shutdown(std::net::Shutdown::Both);
            if let Err(e)=&result {
                if e.kind()!=std::io::ErrorKind::NotConnected {
                    self.observe_io_error("cleanup_shutdown_both", e, true);
                }
            }
            Self::record_cleanup_shutdown(&mut self.cleanup_error,result);
        }
        while !self.reaped {
            match self.child.try_wait() {
                Ok(Some(_)) => self.reaped = true,
                Ok(None) => (),
                Err(e) => {
                    self.observe_io_error("cleanup_try_wait", &e, true);
                    self.cleanup_error.get_or_insert(e.kind());
                }
            }
            if !self.reaped {
                if std::time::Instant::now() >= until {
                    self.cleanup_overdue = true;
                    self.cleanup_error.get_or_insert(std::io::ErrorKind::TimedOut);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        observe(self); // Terminal and encoded owners still live after reap.
        drop(self.socket.take()); // Retire actual parent descriptor, not just flag.
    }

    fn resolve(&mut self, result: std::thread::Result<std::io::Result<()>>) -> std::io::Result<()> {
        self.resolve_observed(result, |_| {})
    }

    fn resolve_observed(&mut self, result: std::thread::Result<std::io::Result<()>>,
        observe: impl FnMut(&Self)) -> std::io::Result<()> {
        match result {
            Ok(Ok(())) => (),
            Ok(Err(e)) => {
                self.observe_io_error("resolve_action", &e, false);
                self.first_error.get_or_insert(e.kind());
            }
            Err(_) => { self.first_error.get_or_insert(std::io::ErrorKind::Other); }
        }
        self.cleanup_observed(observe);
        match self.first_error.or(self.cleanup_error) {
            Some(kind) => Err(kind.into()), None => Ok(()),
        }
    }
}

#[cfg(unix)]
impl Drop for StreamExchange {
    fn drop(&mut self) {
        // Emergency fallback only. Normal and caught-unwind paths call resolve
        // explicitly while native owners still live, and expose cleanup failures.
        if !self.reaped { self.cleanup(); }
    }
}

#[cfg(unix)]
struct NativePump<'a> {
    workers: Option<[Option<Worker>;3]>,
    bootstrap: NativeBootstrap,
    queue: Vec<(Party,Party,PeerBytes)>,
    exchange: StreamExchange,
    pending_frames: Vec<(Party,PeerBytes)>,
    active_frame: Option<(Party,Party,PeerBytes)>,
    payload: zeroize::Zeroizing<Vec<u8>>,
    metadata: Vec<u8>,
    spans: &'a [serde_json::Value],
    transitions: usize,
    events: usize,
    event_limit: usize,
    tape_eof: bool,
    capture_highwater: usize,
}
#[cfg(unix)]
impl Drop for NativePump<'_> {
    fn drop(&mut self) {
        // Emergency ordering also retains native fields. Normal outcomes use
        // explicit resolve while these fields live, exposing cleanup errors.
        if !self.exchange.reaped || self.exchange.socket.is_some() {
            self.exchange.cleanup();
        }
    }
}
#[cfg(unix)]
impl NativePump<'_> {
    fn census(&mut self) {
        assert!(self.queue.is_empty(), "frontier is not globally drained");
        let words=CAPTURE.with(|slot| {
            let s=slot.borrow();
            let mut words=0usize;
            for role in 0..3 {
                words+=2*s.cache[role].len();
                for coordinate in s.cache[role].keys() {
                    assert!(s.boundaries.iter().enumerate().any(|(j,b)|
                        !s.finished[role].contains(&j) && b.words.contains(coordinate)),
                        "cache survived its last coordinate consumer");
                }
            }
            for (j,parts) in &s.ready {
                assert!(!s.boundaries[*j].words.is_empty(), "delivered alias retained backing");
                for p in parts.iter().flatten() {
                    assert!(p.capacity()==p.len(), "unquoted ready alias capacity");
                    words+=2*p.capacity();
                }
            }
            assert!(words==s.words && words<=s.streaming_limit.unwrap(), "frontier capture census mismatch");
            s.streaming_peak.max(words)
        });
        self.capture_highwater=self.capture_highwater.max(words);
    }
    fn observe(&mut self, role: usize, frames: Vec<(Party,PeerBytes)>, seq: u32) -> std::io::Result<()> {
        self.pending_frames=frames;
        self.exchange.check()?;
        if self.queue.len().checked_add(self.pending_frames.len()).is_none_or(|n| n>2048) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        while !self.pending_frames.is_empty() {
            self.exchange.check()?;
            let worker=self.workers.as_ref().unwrap()[role].as_ref().unwrap();
            let (_,frame)=&self.pending_frames[0];
            if let Some(e)=truncation(worker,frame) {
                if self.tape_eof || self.events>=self.event_limit { return Err(std::io::ErrorKind::InvalidData.into()); }
                let node=e["node"].as_u64().unwrap();
                let matches: Vec<_>=self.spans.iter().enumerate().filter(|(_,s)|
                    s["start"].as_u64().unwrap()<=node && node<s["end"].as_u64().unwrap()).map(|(j,_)|j).collect();
                if matches.len()!=1 { return Err(std::io::ErrorKind::InvalidData.into()); }
                let span=matches[0];
                let mut payload=[0u8;92];
                let binding=e["binding"].as_str().unwrap().as_bytes();
                for i in 0..32 {
                    let digit=|b:u8| if b<=b'9' {b-b'0'} else {b-b'a'+10};
                    payload[i]=digit(binding[2*i])*16+digit(binding[2*i+1]);
                }
                payload[32]=role as u8; payload[33]=e["to"].as_u64().unwrap() as u8;
                payload[34]=e["phase"].as_u64().unwrap() as u8;
                for (i,key) in ["node","loop_offset","tensor_step","invocation","public_end","pair_end"].iter().enumerate() {
                    payload[36+8*i..44+8*i].copy_from_slice(&e[*key].as_u64().unwrap_or(u64::MAX).to_le_bytes());
                }
                payload[84..88].copy_from_slice(&(e["lanes"].as_u64().unwrap() as u32).to_le_bytes());
                payload[88..92].copy_from_slice(&(span as u32).to_le_bytes());
                stream_send(&mut self.exchange,6,seq,span,1,&payload)?;
                self.events+=1;
            }
            let from=worker.party();
            let (to,frame)=self.pending_frames.remove(0);
            self.queue.push((from,to,frame));
        }
        Ok(())
    }
    fn drive(&mut self, target: usize, seq: u32) -> std::io::Result<()> {
        if self.workers.is_none() { return Err(std::io::ErrorKind::InvalidData.into()); }
        loop {
            self.exchange.check()?;
            if self.transitions>=1_000_000 { return Err(std::io::ErrorKind::InvalidData.into()); }
            self.transitions+=1;
            if !self.queue.is_empty() {
                self.active_frame=Some(self.queue.remove(0));
                let (from,to,frame)=self.active_frame.as_ref().unwrap();
                let role=*to as usize;
                let frames=self.workers.as_mut().unwrap()[role].as_mut().unwrap().receive(frame.as_bytes(),*from)
                     .map_err(|_|std::io::ErrorKind::InvalidData)?;
                // observe retains returned owners before checking D/cancel.
                self.observe(role,frames,seq)?;
                self.active_frame=None;
                continue;
            }
            let workers=self.workers.as_ref().unwrap();
            let len=workers[0].as_ref().unwrap().program.logical_len();
            if workers.iter().flatten().all(|w| if target==len {w.complete()} else {w.step>=target && w.boundary_ready()}) {
                self.exchange.check()?;
                self.census();
                self.exchange.check()?;
                return Ok(());
            }
            // A local Reached is never used as a global drain acknowledgement.
            for role in 0..3 {
                self.exchange.check()?;
                let worker=self.workers.as_mut().unwrap()[role].as_mut().unwrap();
                if worker.complete() || worker.step>=target && worker.boundary_ready() { continue; }
                let frames=if target==len { worker.advance() } else {
                    worker.advance_before(target).map(|p| match p {
                        super::BoundaryProgress::Reached=>vec![], super::BoundaryProgress::Frames(f)=>f,
                    })
                }.map_err(|_|std::io::ErrorKind::InvalidData)?;
                self.observe(role,frames,seq)?;
            }
        }
    }
}

// Ordinary Rust unit regressions, with tiny inline peers using the same Python
// executable already required by the generated POT1 adapter. No fixture/model,
// new harness, helper thread, listener or persistent child. Parent runs these
// only after all source writers freeze. Unix socket support is intentional.
#[cfg(unix)]
mod stream_transport_tests {
    use super::*;
    use std::io::ErrorKind;
    use std::time::{Duration, Instant};

    fn tiny(body: &str, budget: Duration) -> StreamExchange {
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let mut command=std::process::Command::new(root.join(".venv/bin/python"));
        command.arg("-u").arg("-c").arg(format!(
            "import os, sys, time, struct, socket\n{body}"));
        StreamExchange::spawn(&mut command,budget).unwrap()
    }

    fn exercise(body: &str, action: impl FnOnce(&mut StreamExchange) -> std::io::Result<()>)
        -> (StreamExchange, std::io::Result<()>) {
        let mut exchange=tiny(body,Duration::from_secs(2));
        let start=Instant::now();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| action(&mut exchange)));
        let result=exchange.resolve(result);
        assert!(exchange.reaped && exchange.child.try_wait().unwrap().is_some());
        assert!(exchange.socket.is_none(), "parent endpoint still owned after cleanup");
        assert!(exchange.child.stdin.is_none() && exchange.child.stdout.is_none());
        // Loose regression guard, not a hard scheduling/kernel guarantee.
        assert!(start.elapsed()<Duration::from_secs(30), "ordinary cleanup unexpectedly slow");
        (exchange,result)
    }

    #[test]
    fn blocked_read_and_write_reap_exact_child() {
        let (exchange,result)=exercise("time.sleep(60)",|e| e.read_exact_bytes(&mut [0;24]));
        assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
        assert!(exchange.observed.read_calls>0 && exchange.observed.retry_pauses>0);
        assert_eq!(exchange.observed.read_bytes,0);
        let (exchange,result)=exercise("time.sleep(60)",|e| {
            // Far beyond ordinary Unix socket capacity. Stored in owner before I/O.
            e.encoded=zeroize::Zeroizing::new(vec![0;16*1024*1024]);
            e.write_encoded()
        });
        assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
        assert!(exchange.observed.retry_pauses>0);
        assert!(exchange.observed.write_bytes>0 && exchange.observed.write_bytes<exchange.encoded.len()
            && exchange.observed.write_pending);
        let (exchange,result)=exercise("while True:\n os.read(0,1024); time.sleep(0.025)",|e| {
            e.encoded=zeroize::Zeroizing::new(vec![0;16*1024*1024]);
            e.write_encoded()
        });
        assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
        assert!(exchange.observed.retry_pauses>0);
        assert!(exchange.observed.write_bytes>0 && exchange.observed.write_bytes<exchange.encoded.len()
            && exchange.observed.write_pending);
    }

    #[test]
    fn partial_and_trickled_header_body_never_renew_deadline() {
        for (body,size,minimum) in [
            ("os.write(1,b'POT'); time.sleep(60)",24,3),
            ("os.write(1,b'POT1'+bytes(20)+b'x'); time.sleep(60)",32,25),
            ("for i in range(2400):\n os.write(1,b'x'); time.sleep(0.025)",2400,1),
            ("os.write(1,b'POT1'+bytes(20))\nfor i in range(2400):\n os.write(1,b'x'); time.sleep(0.025)",2424,25),
        ] {
            let (exchange,result)=exercise(body,|e| {
                let deadline=e.deadline;
                let mut bytes=vec![0;size];
                let result=e.read_exact_bytes(&mut bytes);
                assert_eq!(e.deadline,deadline);
                result
            });
            assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
            assert!(exchange.observed.read_bytes>=minimum && exchange.observed.read_bytes<size,
                "timeout without required partial progress: {}",exchange.observed.read_bytes);
        }
        // Complete valid command headers do not renew the same D either.
        let completed=std::cell::Cell::new(0);
        let (_,result)=exercise(
            "h=b'POT1'+bytes([1,32,0,0])+struct.pack('<IIII',1,0,0,0)\nwhile True:\n os.write(1,h); time.sleep(0.025)",
            |e| {
                let deadline=e.deadline;
                let result=(||loop { stream_command(e,1)?; completed.set(completed.get()+1); })();
                assert_eq!(e.deadline,deadline);
                result
            });
        assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
        assert!(completed.get()>0,"timeout without a completed command");
    }

    #[test]
    fn truncated_header_body_and_invalid_command_fail() {
        for (body,size) in [ ("os.write(1,b'POT')",24),
            ("os.write(1,b'POT1'+bytes(20)+b'x')",32) ] {
            let (_,result)=exercise(body,|e| e.read_exact_bytes(&mut vec![0;size]));
            assert_eq!(result.unwrap_err().kind(),ErrorKind::UnexpectedEof);
        }
        let (_,result)=exercise("os.write(1,bytes(24))",|e| stream_command(e,1).map(|_| ()));
        assert_eq!(result.unwrap_err().kind(),ErrorKind::InvalidData);
    }

    #[test]
    fn trailing_byte_held_eof_and_exit_stall_fail() {
        for (case,(body,expected)) in [
            // Keep the peer alive through strict parent write-half shutdown;
            // this case must fail on the extra byte, not an earlier disconnect.
            ("os.write(1,b'Rx'); time.sleep(60)",ErrorKind::InvalidData),
            ("os.write(1,b'R'); time.sleep(60)",ErrorKind::TimedOut),
            // stdin and stdout are duplicate descriptors of ONE endpoint.
            // Shut down its write half, not merely fd 1, to make real peer EOF.
            ("os.write(1,b'R'); s=socket.socket(fileno=1); s.shutdown(socket.SHUT_WR); time.sleep(60)",ErrorKind::TimedOut),
            // Exit only after observing the parent's write-half shutdown.
            ("os.write(1,b'R'); sys.stdin.buffer.read(); sys.exit(7)",ErrorKind::InvalidData),
        ].into_iter().enumerate() {
            let nonzero_exit_observed=std::cell::Cell::new(false);
            let (exchange,result)=exercise(body,|e| {
                let mut ready=[0];
                e.read_exact_bytes(&mut ready)?; // Bounded peer-ready observation, same D.
                assert_eq!(ready,[b'R']);
                let result=e.finish_exchange();
                if case==3 {
                    // Observe status before resolve/cleanup can kill the child.
                    assert!(e.observed.trailing_eof && e.reaped,
                        "nonzero-exit case never reached EOF plus exact-child status");
                    assert_eq!(e.child.try_wait()?.unwrap().code(),Some(7));
                    assert_eq!(result.as_ref().unwrap_err().kind(),ErrorKind::InvalidData);
                    nonzero_exit_observed.set(true);
                }
                result
            });
            // Fixed public peer body only; no frame, payload or private capture.
            assert_eq!(result.as_ref().err().map(std::io::Error::kind),Some(expected),
                "body={body:?}, result={result:?}, first={:?}, cleanup={:?}, observed={:?}, reaped={}, endpoint_retired={}, child_stdin_retired={}, child_stdout_retired={}, cleanup_overdue={}",
                exchange.first_error,exchange.cleanup_error,exchange.observed,exchange.reaped,
                exchange.socket.is_none(),exchange.child.stdin.is_none(),
                exchange.child.stdout.is_none(),exchange.cleanup_overdue);
            let o=&exchange.observed;
            assert!(o.trailing_read,"case never reached trailing read");
            match case {
                0=>{
                    assert_eq!(o.read_bytes,2,"extra byte was not accepted");
                    assert!(!o.trailing_eof && o.live_waits==0);
                }
                1=>{
                    assert_eq!(o.read_bytes,1);
                    assert!(!o.trailing_eof && o.live_waits==0,
                        "held-open EOF case crossed into child-exit wait");
                }
                2=>{
                    assert_eq!(o.read_bytes,1);
                    assert!(o.trailing_eof && o.live_waits>0,
                        "exit-stall case never observed EOF plus live-child wait");
                }
                _=>{
                    assert_eq!(o.read_bytes,1);
                    assert!(o.trailing_eof);
                    // Assert outside catch_unwind too: primary InvalidData must
                    // not hide an assertion panic during status observation.
                    assert!(nonzero_exit_observed.get());
                }
            }
        }
    }

    #[test]
    fn valid_pot1_success_eof_exit_and_descriptor_retirement() {
        let stage=std::cell::Cell::new("receive SUCCESS command");
        let (mut exchange,result)=exercise(
            "os.write(1,b'POT1'+bytes([1,37,0,0])+struct.pack('<IIII',1,0,0,0))\nwhile os.read(0,4096): pass",
            |e| {
                assert_eq!(stream_command(e,1)?,(37,0));
                stage.set("send SUCCESS acknowledgment");
                stream_send(e,12,1,0,0,&[])?;
                stage.set("require trailing EOF and successful child exit");
                e.finish_exchange()?;
                stage.set("exchange succeeded; resolve cleanup");
                Ok(())
            });
        // EOF here also proves spawn did not leave a child-end duplicate in
        // Command/parent. resolve retires the parent endpoint after actual reap.
        // Public transport/status diagnostics only. Never print frame/payload,
        // keys, captured shares or panic payloads. This does not relax success
        // or reinterpret any error as an expected platform outcome.
        let child_status=exchange.child.try_wait();
        assert!(result.is_ok(),
            "positive POT1 failed: stage={}, result={result:?}, primary={:?}, cleanup={:?}, reaped={}, endpoint_retired={}, cleanup_overdue={}, child_status={child_status:?}",
            stage.get(),exchange.first_error,exchange.cleanup_error,exchange.reaped,
            exchange.socket.is_none(),exchange.cleanup_overdue);
    }

    #[test]
    fn cleanup_shutdown_ignores_only_not_connected() {
        let mut error=None;
        StreamExchange::record_cleanup_shutdown(&mut error,Err(ErrorKind::NotConnected.into()));
        assert_eq!(error,None);
        for kind in [ErrorKind::PermissionDenied,ErrorKind::BrokenPipe,ErrorKind::Other] {
            let mut error=None;
            StreamExchange::record_cleanup_shutdown(&mut error,Err(kind.into()));
            StreamExchange::record_cleanup_shutdown(&mut error,Err(ErrorKind::NotConnected.into()));
            assert_eq!(error,Some(kind));
        }
    }

    #[test]
    fn real_peer_eof_exit_zero_and_idempotent_local_shutdown() {
        let (exchange,result)=exercise("while os.read(0,4096): pass",|e| {
            e.finish_exchange()?;
            assert!(e.observed.trailing_eof && e.reaped);
            // The real peer has exited. Unix may return either success or
            // ENOTCONN for an additional local shutdown. Neither releases fd
            // ownership here; resolve still drops the actual parent socket.
            match e.socket.as_ref().unwrap().shutdown(std::net::Shutdown::Both) {
                Ok(())=>(),
                Err(error)=>assert_eq!(error.kind(),ErrorKind::NotConnected),
            }
            Ok(())
        });
        assert!(result.is_ok(),"real peer-close cleanup failed: {result:?}, cleanup={:?}",exchange.cleanup_error);
        assert!(exchange.reaped && exchange.socket.is_none());
        assert_eq!(exchange.first_error,None);
        assert_eq!(exchange.cleanup_error,None);
    }

    #[test]
    fn injected_syscall_retries_after_progress_keep_absolute_deadline() {
        for writing in [false,true] {
            for retry in [ErrorKind::Interrupted,ErrorKind::WouldBlock,ErrorKind::TimedOut] {
                let (exchange,result)=exercise("time.sleep(60)",|e| {
                    let deadline=e.deadline;
                    let before=deadline-Duration::from_nanos(1);
                    // Inject the outcome at the SAME seam used after every
                    // direct read/write. This is deterministic outcome/clock
                    // coverage, not a claim to induce kernel EINTR.
                    assert_eq!(e.accept_io_at(Ok(2),writing,before)?,Some(2));
                    assert_eq!(e.accept_io_at(Err(retry.into()),writing,before)?,None);
                    assert_eq!(e.accept_io_at(Ok(1),writing,before)?,Some(1));
                    assert_eq!(e.deadline,deadline);
                    let result=e.accept_io_at(Ok(9),writing,deadline).map(|_| ());
                    assert_eq!(e.deadline,deadline);
                    assert_eq!(if writing {e.observed.write_bytes} else {e.observed.read_bytes},3);
                    result
                });
                assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut);
                assert_eq!(exchange.first_error,Some(ErrorKind::TimedOut));
            }
        }
        let (exchange,result)=exercise("time.sleep(60)",|e| {
            let deadline=e.deadline;
            let before=deadline-Duration::from_nanos(1);
            assert_eq!(e.accept_io_at(Ok(0),false,before)?,Some(0));
            assert_eq!(e.observed.read_bytes,0);
            assert_eq!(e.first_error,None);
            assert_eq!(e.deadline,deadline);
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(exchange.first_error,None);
        for writing in [false,true] {
            for fatal in [ErrorKind::WriteZero,ErrorKind::InvalidInput,ErrorKind::NotConnected] {
                if fatal==ErrorKind::WriteZero && !writing { continue; }
                // Fresh owned child for each fatal result, including write Ok(0).
                let (exchange,result)=exercise("time.sleep(60)",|e| {
                    let deadline=e.deadline;
                    let before=deadline-Duration::from_nanos(1);
                    assert_eq!(e.accept_io_at(Ok(2),writing,before)?,Some(2));
                    let progress=(e.observed.read_bytes,e.observed.write_bytes);
                    let outcome=if fatal==ErrorKind::WriteZero { Ok(0) } else { Err(fatal.into()) };
                    let result=e.accept_io_at(outcome,writing,before).map(|_| ());
                    assert_eq!(result.as_ref().unwrap_err().kind(),fatal);
                    assert_eq!(e.first_error,Some(fatal));
                    assert_eq!(e.accept_io_at(Ok(9),writing,before).unwrap_err().kind(),fatal);
                    assert_eq!(e.accept_io_at(Ok(9),!writing,before).unwrap_err().kind(),fatal);
                    assert_eq!(e.accept_io_at(Err(ErrorKind::BrokenPipe.into()),writing,before)
                        .unwrap_err().kind(),fatal);
                    assert_eq!((e.observed.read_bytes,e.observed.write_bytes),progress);
                    assert_eq!(e.deadline,deadline);
                    if fatal!=ErrorKind::WriteZero {
                        let diagnostic=e.observed.first_io_error.as_ref().unwrap();
                        assert_eq!(diagnostic.0,if writing { "write" } else { "read" });
                        assert_eq!(diagnostic.1,fatal);
                    }
                    result
                });
                assert_eq!(result.unwrap_err().kind(),fatal);
                assert_eq!(exchange.first_error,Some(fatal));
            }
        }
    }

    #[test]
    fn retry_pause_uses_remaining_slice_and_checks_both_boundaries() {
        for case in 0..5 {
            let (exchange,result)=exercise("time.sleep(60)",|e| {
                let deadline=e.deadline;
                let remaining=if case==0 { Duration::from_millis(40) }
                    else if case==2 { Duration::ZERO } else { Duration::from_millis(7) };
                let now=std::cell::Cell::new(deadline-remaining);
                let cancelled=e.cancelled.clone();
                let mut slept=None;
                let result=e.retry_pause_with(||now.get(),|left| {
                    assert!(slept.is_none(),"one retry must sleep only once");
                    assert!(!left.is_zero());
                    slept=Some(left);
                    if case==3 { now.set(deadline); }
                    if case==4 { cancelled.store(true,std::sync::atomic::Ordering::Relaxed); }
                });
                assert_eq!(e.deadline,deadline);
                assert_eq!(slept,match case {
                    0=>Some(Duration::from_millis(20)),
                    2=>None,
                    _=>Some(Duration::from_millis(7)),
                });
                assert_eq!(e.observed.retry_pauses,if case==2 { 0 } else { 1 });
                result
            });
            match case {
                0|1=>assert!(result.is_ok()),
                2|3=>assert_eq!(result.unwrap_err().kind(),ErrorKind::TimedOut),
                _=>assert_eq!(result.unwrap_err().kind(),ErrorKind::Interrupted),
            }
            assert_eq!(exchange.observed.retry_pauses,if case==2 { 0 } else { 1 });
        }
    }

    #[test]
    fn cancel_blocked_read_write_final_eof_and_exit_wait() {
        for operation in 0..5 {
            let body=if operation==4 {
                "os.write(1,b'R'); s=socket.socket(fileno=1); s.shutdown(socket.SHUT_WR); time.sleep(60)"
            } else { "os.write(1,b'R'); time.sleep(60)" };
            let (exchange,result)=exercise(body,|e| {
                let deadline=e.deadline;
                let mut ready=[0];
                e.read_exact_bytes(&mut ready)?;
                assert_eq!(ready,[b'R']);
                e.observed=StreamObservations::default();
                // Arm only after peer readiness. Cancellation itself requires
                // an actual syscall attempt, positive pending write, or accepted
                // EOF plus live-child wait. No pre-ready timer or renewed D.
                if operation==1 { e.encoded=zeroize::Zeroizing::new(vec![0;16*1024*1024]); }
                e.cancel_when=Some(match operation {
                    0=>StreamCancelPhase::Read, 1=>StreamCancelPhase::WritePending,
                    2=>StreamCancelPhase::FinalPending, 3=>StreamCancelPhase::TrailingRead,
                    _=>StreamCancelPhase::LiveExit,
                });
                let result=match operation {
                    0=>e.read_exact_bytes(&mut [0;24]),
                    1=>e.write_encoded(),
                    2=>stream_send(e,9,1,0,0,&vec![0;16*1024*1024]),
                    _=>e.finish_exchange(),
                };
                assert_eq!(e.deadline,deadline);
                result
            });
            assert_eq!(result.unwrap_err().kind(),ErrorKind::Interrupted);
            let o=&exchange.observed;
            match operation {
                0=>assert!(o.read_calls>0),
                1|2=>assert!(o.write_bytes>0 && o.write_pending && (operation!=2 || o.final_write)),
                3=>assert!(o.trailing_read && o.read_calls>0),
                _=>assert!(o.trailing_eof && o.live_waits>0),
            }
        }
    }

    #[test]
    fn first_error_bars_late_work_and_survives_cleanup_error() {
        let (exchange,result)=exercise("os.write(1,bytes(24)); time.sleep(60)",|e| {
            let protocol_error=stream_command(e,1).unwrap_err();
            assert_eq!(protocol_error.kind(),ErrorKind::InvalidData);
            assert_eq!(e.first_error,Some(ErrorKind::InvalidData));
            assert_eq!(e.observed.read_bytes,24);
            // Cancellation AFTER a real malformed-command failure cannot
            // overwrite that primary, send another frame or run native work.
            e.cancelled.store(true,std::sync::atomic::Ordering::Relaxed);
            // Explicit secondary-error injection: never replace public primary.
            e.cleanup_error=Some(ErrorKind::PermissionDenied);
            assert_eq!(e.check().unwrap_err().kind(),ErrorKind::InvalidData);
            let mut late_transition=false;
            if e.check().is_ok() { late_transition=true; }
            assert!(!late_transition);
            stream_send(e,12,1,0,0,&[])
        });
        assert_eq!(result.unwrap_err().kind(),ErrorKind::InvalidData);
        assert_eq!(exchange.cleanup_error,Some(ErrorKind::PermissionDenied));
        assert_eq!(exchange.observed.write_bytes,0);
        let mut pump=NativePump {workers:Some(std::array::from_fn(|_|None)),bootstrap:NativeBootstrap::new(),
            queue:vec![],exchange,pending_frames:vec![],active_frame:None,
            payload:zeroize::Zeroizing::new(vec![]),metadata:vec![],spans:&[],
            transitions:0,events:0,event_limit:0,tape_eof:false,capture_highwater:0};
        // Reuse the genuinely failed/cancelled exchange. If drive crosses its
        // barrier it would touch absent workers and panic.
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||pump.drive(0,1)));
        assert_eq!(pump.exchange.resolve(result).unwrap_err().kind(),ErrorKind::InvalidData);
        assert_eq!(pump.transitions,0);
        assert!(pump.exchange.reaped && pump.exchange.socket.is_none());
    }

    #[test]
    fn terminal_and_native_material_live_through_unwind_cleanup() {
        let session=Session::start();
        CAPTURE.with(|s| {
            let mut s=s.borrow_mut();
            s.ready.insert(0,std::array::from_fn(|_|Some(vec![(1,2)])));
            s.words=6;
        });
        let mut exchange=tiny("time.sleep(60)",Duration::from_secs(2));
        exchange.clear_payload=zeroize::Zeroizing::new(vec![11]);
        exchange.final_components.push(zeroize::Zeroizing::new(vec![22,33]));
        exchange.encoded=zeroize::Zeroizing::new(vec![44]);
        exchange.final_encoded=zeroize::Zeroizing::new(vec![55]);
        // Encoded wire/material custody only. NO live Worker/SetupParty, native
        // transitions, fixture construction or internal native failure coverage.
        let mut raw=vec![0;52];
        raw[..4].copy_from_slice(b"PUM1");
        raw[36]=Party::P0 as u8; raw[37]=Party::P1 as u8;
        raw[38]=puma::MessagePhase::Multiply as u8;
        raw[40..44].copy_from_slice(&1u32.to_le_bytes());
        let frame=||PeerBytes::Arithmetic(puma::Message::decode(&raw,Party::P0,Party::P1).unwrap().encode().unwrap());
        let mut bootstrap=NativeBootstrap::new();
        bootstrap.keys[0]=[3;16];
        bootstrap.shares=zeroize::Zeroizing::new([vec![7],vec![8],vec![9]]);
        let mut seed_raw=[0;54];
        seed_raw[..4].copy_from_slice(b"PUS1");
        seed_raw[36]=Party::P0 as u8; seed_raw[37]=Party::P2 as u8;
        seed_raw[38..].fill(3);
        bootstrap.messages[0]=Some(puma::prss::SeedMessage::decode(&seed_raw,Party::P0,Party::P2).unwrap().encode().unwrap());
        let mut pump=NativePump {workers:None,bootstrap,queue:vec![(Party::P0,Party::P1,frame())],exchange,
            pending_frames:vec![(Party::P1,frame())],active_frame:Some((Party::P0,Party::P1,frame())),
            payload:zeroize::Zeroizing::new(vec![66]),metadata:vec![77],spans:&[],
            transitions:0,events:0,event_limit:0,tape_eof:false,capture_highwater:0};
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::io::Result<()> {
            panic!("fixed transport unwind control")
        }));
        let mut observations=0;
        // Observe the actual kill/reap cleanup, not a second post-cleanup pass.
        let resolved=pump.exchange.resolve_observed(result,|e| {
            observations+=1;
            assert_eq!(e.reaped,observations==2);
            assert!(e.socket.is_some());
            assert_eq!(&*e.clear_payload,&[11]);
            assert_eq!(&*e.final_components[0],&[22,33]);
            assert_eq!(&*e.encoded,&[44]);
            assert_eq!(&*e.final_encoded,&[55]);
            CAPTURE.with(|s| {
                let s=s.borrow();
                assert!(s.enabled && s.words==6 && s.ready[&0].iter().all(Option::is_some));
            });
            assert_eq!(pump.queue[0].2.as_bytes(),raw);
            assert_eq!(pump.pending_frames[0].1.as_bytes(),raw);
            assert_eq!(pump.active_frame.as_ref().unwrap().2.as_bytes(),raw);
            assert_eq!(pump.bootstrap.messages[0].as_ref().unwrap().as_bytes(),seed_raw);
            assert_eq!(pump.bootstrap.keys[0],[3;16]);
            assert_eq!(&pump.bootstrap.shares[0],&vec![7]);
            assert!(pump.workers.is_none() && pump.bootstrap.workers.iter().all(Option::is_none)
                && pump.bootstrap.setups.iter().all(Option::is_none));
            assert_eq!(&*pump.payload,&[66]);
        });
        assert_eq!(resolved.unwrap_err().kind(),ErrorKind::Other);
        assert_eq!(observations,2);
        assert!(pump.exchange.socket.is_none());
        assert_eq!(&*pump.payload,&[66]);
        drop(pump);
        assert!(CAPTURE.with(|s|s.borrow().enabled)); // Session still outside pump.
        drop(session);
        CAPTURE.with(|s|assert!(!s.borrow().enabled && s.borrow().ready.is_empty()));
    }

    #[test]
    fn absolute_boundary_and_preexisting_cancel_refuse_startup() {
        for cancelled in [false,true] {
            let (_,result)=exercise("time.sleep(60)",|e| {
                if cancelled { e.cancelled.store(true,std::sync::atomic::Ordering::Relaxed); }
                else { e.deadline=Instant::now(); }
                stream_send(e,1,0,0,0,&[])
            });
            assert_eq!(result.unwrap_err().kind(),if cancelled {ErrorKind::Interrupted} else {ErrorKind::TimedOut});
        }
    }
}

#[cfg(not(unix))]
fn audit_streaming_fixture(_fixture: Fixture, _mutation: &str, stage: &std::cell::Cell<&'static str>) -> bool {
    stage.set("Unix socket transport required (no blocking-pipe fallback)");
    false
}

#[cfg(unix)]
fn audit_streaming_fixture(fixture: Fixture, mutation: &str, stage: &std::cell::Cell<&'static str>) -> bool {
    // Transport-only authoring slice. HOLD remains on stream_preflight's
    // unsupported multipliers, native producer/owner admission, phase-complete
    // Python census/preparse admission, and integrated native execution. This
    // selector is not thereby executable-ready or a physical memory guarantee.
    // Every refusal is a failed native case. No worker/seed exchange before this
    // public generated-only preflight. Existing compile/admission checks remain.
    stage.set("public preflight / owner quote");
    let plan=stream_preflight(&fixture);
    let (program,clear,_,_,sources,policy,_,_)=fixture;
    CAPTURE.with(|slot| slot.borrow_mut().streaming_limit=Some(plan.capture_peak));
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    stage.set("child spawn / bootstrap");
    let mut command=std::process::Command::new(root.join(".venv/bin/python"));
    command.arg(root.join("tests/replicated_decoder_oracle.py")).arg("--audit-native-stream")
        .arg(MAX_PROGRAM_BYTES.to_string()).arg(mutation);
    let exchange=match StreamExchange::spawn(&mut command,std::time::Duration::from_secs(300)) {
        Ok(exchange)=>exchange, Err(_)=>return false,
    };
    // Keep pump, encoded/clear payloads, unfinished workers and FINAL components
    // OUTSIDE catch_unwind. Caller-owned Session/program/clear/plan also remain
    // live until explicit cleanup below. Worker::finish consumes only its own
    // role; retain each returned component before checking the next transition.
    let spans=plan.meta["spans"].as_array().unwrap();
    let mut pump=NativePump {workers:None,bootstrap:NativeBootstrap::new(),queue:Vec::with_capacity(2048),exchange,
        pending_frames:vec![],active_frame:None,payload:zeroize::Zeroizing::new(vec![]),metadata:vec![],
        spans,transitions:0,events:0,event_limit:usize::try_from(program.work_budget().operations()).unwrap().checked_mul(4).unwrap(),
        tape_eof:false,capture_highwater:0};
    let mut reached_mutation=false;
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::io::Result<()> {
        pump.exchange.check()?;
        let mut count=CountWriter(0); serde_json::to_writer(&mut count,&plan.meta)?;
        let counts=[count.0 as u64,plan.records.len() as u64,plan.span_ends.len() as u64,
            plan.meta["demands"].as_array().unwrap().len() as u64,program.work_budget().operations(),
            plan.meta["source_words"].as_u64().unwrap(),plan.meta["checkpoint_words"].as_u64().unwrap(),
            plan.meta["total_tape"].as_u64().unwrap(),2,2];
        pump.payload=zeroize::Zeroizing::new(counts.iter().flat_map(|n|n.to_le_bytes()).collect());
        stream_send(&mut pump.exchange,1,0,0,10,&pump.payload)?;
        // Exact encoding length was counted without allocating serialized JSON.
        // The temporary encoded owner and parsing/construction overlap are quoted.
        pump.metadata=serde_json::to_vec(&plan.meta)?;
        pump.exchange.check()?;
        for (chunk,bytes) in pump.metadata.chunks(4096).enumerate() { stream_send(&mut pump.exchange,2,0,chunk*4096,bytes.len(),bytes)?; }
        pump.metadata.clear();
        for (index,(key,source)) in sources.iter().enumerate() {
            let row=*source.shape.last().unwrap();
            let chunk=if source.shape.len()==2 {(65536/row).min(128)*row} else {65536};
            for (i,words) in clear[key].chunks(chunk).enumerate() {
                pump.exchange.check()?;
                pump.payload=zeroize::Zeroizing::new(Vec::with_capacity(8+8*words.len()));
                pump.payload.extend_from_slice(&((i*chunk) as u64).to_le_bytes());
                for n in words { pump.payload.extend_from_slice(&n.to_le_bytes()); }
                stream_send(&mut pump.exchange,3,0,index,words.len(),&pump.payload)?;
            }
        }
        pump.payload=zeroize::Zeroizing::new(clear["input.tokens"].iter().flat_map(|n|(*n as u64).to_le_bytes()).collect());
        stream_send(&mut pump.exchange,4,0,0,2,&pump.payload)?;
        stage.set("actual native setup");
        pump.exchange.check()?;
        let seed=make_workers_retained(program.clone(),&clear,None,&mut pump.bootstrap,
            ||pump.exchange.check().map(|_| ()))?;
        pump.workers=Some(std::mem::replace(&mut pump.bootstrap.workers,std::array::from_fn(|_|None)));
        pump.payload=zeroize::Zeroizing::new(vec![0u8;64]);
        for i in 0..3 { pump.payload[16*i..16*i+16].copy_from_slice(&pump.bootstrap.keys[i]); }
        pump.payload[48..].copy_from_slice(&seed.to_le_bytes());
        pump.exchange.check()?;
        stream_send(&mut pump.exchange,5,0,0,4,&pump.payload)?;
        stage.set("demand transport / native transitions");
        let mut seq=1u32;
        let mut next_record=0usize;
        let mut completed_spans=BTreeSet::new();
        let mut components_returned=false;
        let mut checkpoint_eof=false;
        let demands=plan.meta["demands"].as_array().unwrap();
        let mut grammar_cursor=0usize;
        let mut frontier=0usize;
        let mut delivered=BTreeSet::new();
        loop {
            let (kind,index)=stream_command(&mut pump.exchange,seq)?;
            while grammar_cursor<demands.len() {
                let d=&demands[grammar_cursor];
                let consumed=if d["kind"]=="T" { d["end"].as_u64().unwrap() as usize<=frontier }
                    else {d["aliases"].as_array().unwrap().iter().all(|j|delivered.contains(&(j.as_u64().unwrap() as usize)))};
                if !consumed { break; }
                grammar_cursor+=1;
            }
            match kind {
                32 if !components_returned && !pump.tape_eof && index<plan.span_ends.len()
                    && demands.get(grammar_cursor).is_some_and(|d|d["kind"]=="T" && d["span"].as_u64()==Some(index as u64))
                    && completed_spans.insert(index)=> {
                    pump.drive(plan.span_ends[index],seq)?;
                    frontier=frontier.max(plan.span_ends[index]);
                    stream_send(&mut pump.exchange,7,seq,index,0,&[])?;
                }
                33 if next_record<plan.records.len() && plan.records[next_record]==index
                    && demands.get(grammar_cursor).is_some_and(|d|d["kind"]=="C" && d["aliases"].as_array().unwrap().iter().any(|j|j.as_u64()==Some(index as u64))) => {
                    if components_returned {
                        if plan.terminal!=Some(index) { return Err(std::io::ErrorKind::InvalidData.into()); }
                    } else { pump.drive(plan.record_ends[index],seq)?; }
                    frontier=frontier.max(plan.record_ends[index]);
                    pump.exchange.check()?;
                    pump.exchange.clear_payload=take_ready(index).ok_or(std::io::ErrorKind::InvalidData)?;
                    pump.exchange.check()?;
                    if components_returned && mutation=="missing_acceptance" {
                        reached_mutation=true;
                        return Err(std::io::ErrorKind::InvalidData.into());
                    }
                    pump.payload=zeroize::Zeroizing::new(Vec::with_capacity(8*pump.exchange.clear_payload.len()));
                    for n in pump.exchange.clear_payload.iter() { pump.payload.extend_from_slice(&n.to_le_bytes()); }
                    let count=pump.exchange.clear_payload.len();
                    stream_send(&mut pump.exchange,8,seq,index,count,&pump.payload)?;
                    if components_returned && mutation=="acceptance" { reached_mutation=true; }
                    next_record+=1;
                    delivered.insert(index);
                }
                34 if !components_returned && pump.tape_eof => {
                    let missing=&plan.records[next_record..];
                    if !missing.is_empty() && !(missing.len()==1 && plan.terminal==Some(missing[0])) {
                        return Err(std::io::ErrorKind::InvalidData.into());
                    }
                    pump.drive(program.logical_len(),seq)?;
                    if let Some(j)=plan.terminal {
                        CAPTURE.with(|slot| {
                            let s=slot.borrow();
                            let parts=s.ready.get(&j).expect("actual terminal slot missing");
                            assert!(parts.iter().all(Option::is_some), "actual terminal role missing");
                            for role in 0..3 {
                                let own=parts[role].as_ref().unwrap();
                                let next=parts[(role+1)%3].as_ref().unwrap();
                                assert!(own.len()==1 && next.len()==1 && own[0].1==next[0].0,
                                    "actual terminal replicated overlap mismatch");
                            }
                        });
                    }
                    for role in 0..3 {
                        pump.exchange.check()?;
                        let worker=pump.workers.as_mut().unwrap()[role].take().unwrap();
                        let component=worker.finish().map_err(|_|std::io::ErrorKind::InvalidData)?;
                        pump.exchange.final_components.push(component);
                        pump.exchange.check()?;
                    }
                    pump.workers=None;
                    assert!(pump.queue.is_empty());
                    let width=2+usize::from(policy.range_policy==RangePolicy::Checked);
                    pump.payload=zeroize::Zeroizing::new(Vec::with_capacity(24*width));
                    for part in &pump.exchange.final_components { assert!(part.len()==width); for n in part.iter() {pump.payload.extend_from_slice(&n.to_le_bytes());} }
                    components_returned=true;
                    stream_send(&mut pump.exchange,9,seq,0,3*width,&pump.payload)?;
                    if mutation=="pipe_after_final" { reached_mutation=true; }
                }
                35 if !pump.tape_eof && !components_returned && demands.get(grammar_cursor)
                    .is_none_or(|d|d["name"]=="acceptance.valid") => {
                    let last_tape=plan.meta["demands"].as_array().unwrap().iter().filter(|d|d["kind"]=="T")
                        .map(|d|d["end"].as_u64().unwrap() as usize).max().unwrap();
                    pump.drive(last_tape,seq)?;
                    pump.tape_eof=true;
                    stream_send(&mut pump.exchange,10,seq,0,0,&[])?;
                }
                36 if components_returned && !checkpoint_eof && next_record==plan.records.len()=> {
                    CAPTURE.with(|slot| { let s=slot.borrow(); assert!(s.words==0 && s.ready.is_empty()
                        && s.cache.iter().all(BTreeMap::is_empty), "stream terminal retained payload"); });
                    checkpoint_eof=true;
                    stream_send(&mut pump.exchange,11,seq,0,0,&[])?;
                    if mutation=="final_validity" { reached_mutation=true; }
                }
                37 if components_returned && checkpoint_eof && pump.tape_eof && pump.workers.is_none()=> {
                    assert!(pump.capture_highwater<=plan.capture_peak && plan.pending_peak<plan.meta["total_tape"].as_u64().unwrap() as usize);
                    stream_send(&mut pump.exchange,12,seq,0,0,&[])?; break;
                }
                _=>return Err(std::io::ErrorKind::InvalidData.into()),
            }
            seq=seq.checked_add(1).ok_or(std::io::ErrorKind::InvalidData)?;
        }
        pump.exchange.finish_exchange()
    }));
    let result=pump.exchange.resolve(result);
    if mutation!="none" && result.is_err() {
        assert!(reached_mutation, "terminal control failed before its genuine mutation point");
    }
    result.is_ok()
}

#[test]
fn native_generated_streaming_comparator_complete_tensor_oracle() {
    // This selector's documented invocation is serial. Restore hook OUTSIDE
    // unwind; no native error may print private operands or captured shares.
    let previous=std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // Fixed public labels only; never format caught panic payloads, frames,
    // operands, source arrays, keys or captured shares.
    let case=std::cell::Cell::new(("startup",0usize,false,"none"));
    let stage=std::cell::Cell::new("start");
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        native_generated_streaming_cases(&case,&stage)));
    std::panic::set_hook(previous);
    let (mode,mid,checked_empty,control)=case.get();
    assert!(result.is_ok(), "generated native streaming oracle failed: mode={mode}, intermediate={mid}, checked_empty={checked_empty}, control={control}, stage={}",stage.get());
}

fn native_generated_streaming_cases(
    case: &std::cell::Cell<(&'static str,usize,bool,&'static str)>,
    stage: &std::cell::Cell<&'static str>,
) {
    // Parent owns serial ordinary validation. The first packet is generated
    // expanded Q18 only: no trained/compact/source or process-admission claim.
    for (mode,mid,override_policy) in [("static",2,None),
        ("static",2,Some(RangePolicy::Checked)),("checked_valid",2,None),
        ("checked_invalid",2,None),("checked_valid",131,None),("checked_invalid",131,None)] {
        case.set((mode,mid,override_policy.is_some(),"none"));
        stage.set("generated compile / admission / checked-empty guards");
        let _session=Session::start();
        let fixture=generated_with_policy("qwen3",mode,true,true,mid,false,override_policy).unwrap();
        if override_policy.is_some() { CAPTURE.with(|s| assert!(s.borrow().guards.is_empty(), "genuine checked-empty fixture blocked")); }
        assert!(audit_streaming_fixture(fixture,"none",stage), "generated native stream failed");
    }
    // Each control mutates a fresh genuine native checked-empty run, never a
    // synthetic acceptance value or hand-authored final vector.
    for mutation in ["acceptance","final_validity","missing_acceptance","pipe_after_final"] {
        case.set(("static",2,true,mutation));
        stage.set("generated control compile / admission / checked-empty guards");
        let _session=Session::start();
        let fixture=generated_with_policy("qwen3","static",true,true,2,false,Some(RangePolicy::Checked)).unwrap();
        CAPTURE.with(|s|assert!(s.borrow().guards.is_empty(), "checked-empty mutation fixture blocked"));
        assert!(!audit_streaming_fixture(fixture,mutation,stage), "actual terminal mutation accepted");
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut text, byte| {
        write!(text, "{byte:02x}").unwrap();
        text
    })
}

/// Observe outgoing headers immediately after the originating native transition.
/// Do NOT observe queued frames later: the sender's cursors may have advanced.
fn truncation(worker: &Worker, frame: &PeerBytes) -> Option<serde_json::Value> {
    let raw = frame.as_bytes();
    if raw.starts_with(b"PUT2") {
        assert!(
            raw.len() >= 92 && &raw[48..52] == b"PUC1",
            "unsupported compact tensor format"
        );
        assert!(raw[48 + 38] < 10, "compact format cannot carry truncation");
        return None;
    }
    let (inner, tensor_step, invocation) = if raw.starts_with(b"PUT1") {
        assert!(raw.len() >= 92);
        (
            &raw[48..],
            Some(u32::from_le_bytes(raw[44..48].try_into().unwrap())),
            Some(u64::from_le_bytes(raw[36..44].try_into().unwrap())),
        )
    } else {
        (raw, None, None)
    };
    assert!(inner.starts_with(b"PUM1") && inner.len() >= 44);
    // Pinned wire.rs: MaskedInput=10; Correlation=11. Other protocols are NOT
    // truncations, even though they consume PRSS and change source cursors.
    let phase = inner[38];
    if phase != 10 && phase != 11 {
        return None;
    }
    let count = u32::from_le_bytes(inner[40..44].try_into().unwrap()) as usize;
    let lanes = if phase == 11 {
        assert_eq!(count % 2, 0);
        count / 2
    } else {
        count
    };
    let cursors = match &worker.active {
        Active::Tensor(executor) => executor.cursors(),
        Active::Product(runtime) | Active::Idle(runtime) => runtime.cursors(),
        _ => panic!("unexpected truncation owner"),
    };
    Some(serde_json::json!({
        "binding": hex(&inner[4..36]), "role": worker.party as u8, "to": inner[37],
        "phase": phase, "lanes": lanes, "node": worker.step,
        "loop_offset": worker.loop_offset, "tensor_step": tensor_step,
        "invocation": invocation, "public_end": cursors.public_blocks,
        "pair_end": cursors.pair_blocks,
    }))
}

// Shared setup path; streaming keeps this owner outside its unwind boundary.
// Retaining seeds/import scratch is custody, NOT a completed admission quote.
struct NativeBootstrap {
    setups: [Option<multiply::SetupParty>;3],
    messages: [Option<puma::wire::Encoded<puma::prss::SeedMessage>>;3],
    workers: [Option<Worker>;3],
    keys: zeroize::Zeroizing<[[u8;16];3]>,
    shares: zeroize::Zeroizing<[Vec<u64>;3]>,
}

impl NativeBootstrap {
    fn new() -> Self {
        Self {setups:std::array::from_fn(|_|None),messages:std::array::from_fn(|_|None),
            workers:std::array::from_fn(|_|None),keys:zeroize::Zeroizing::new([[0;16];3]),
            shares:zeroize::Zeroizing::new(std::array::from_fn(|_|vec![]))}
    }
}

fn make_workers(
    program: Arc<Program>,
    clear: &BTreeMap<String, Vec<i64>>,
    manifest: Option<&Manifest>,
) -> ([Worker; 3], zeroize::Zeroizing<[[u8; 16]; 3]>, u128) {
    let mut retained=NativeBootstrap::new();
    let seed=make_workers_retained(program,clear,manifest,&mut retained,||Ok(())).unwrap();
    (retained.workers.map(Option::unwrap),retained.keys,seed)
}

fn make_workers_retained(
    program: Arc<Program>,
    clear: &BTreeMap<String, Vec<i64>>,
    manifest: Option<&Manifest>,
    retained: &mut NativeBootstrap,
    mut check: impl FnMut() -> std::io::Result<()>,
) -> std::io::Result<u128> {
    use puma::prss::{PublicContribution, SeedMessage};
    let parties = [Party::P0, Party::P1, Party::P2];
    for i in 0..3 {
        check()?;
        retained.setups[i]=Some(program.setup([42;32],parties[i]).unwrap());
        check()?;
    }
    let mut public: [Option<PublicContribution>;3]=std::array::from_fn(|_|None);
    for i in 0..3 {
        check()?;
        public[i]=Some(retained.setups[i].as_mut().unwrap().contribution().unwrap());
        check()?;
    }
    let public=public.map(Option::unwrap);
    let public_seed = public
        .iter()
        .fold(0u128, |sum, value| sum.wrapping_add(value.value()));
    for (i, setup) in retained.setups.iter_mut().enumerate() {
        for j in 0..3 {
            if i != j {
                check()?;
                setup.as_mut().unwrap()
                    .receive_public(
                        PublicContribution::decode(&public[j].encode(), parties[j]).unwrap(),
                    )
                    .unwrap();
                check()?;
            }
        }
    }
    for i in 0..3 {
        check()?;
        retained.messages[i]=Some(retained.setups[i].as_mut().unwrap().share_seed().unwrap().encode().unwrap());
        check()?;
    }
    for role in 0..3 {
        let raw = retained.messages[role].as_ref().unwrap().as_bytes();
        assert_eq!(raw.len(), 54);
        assert_eq!(&raw[..4], b"PUS1");
        assert_eq!(raw[36], role as u8);
        retained.keys[role].copy_from_slice(&raw[38..54]);
    }
    for i in 0..3 {
        let from = (i + 1) % 3;
        check()?;
        let message = retained.messages[from].as_ref().unwrap();
        retained.setups[i].as_mut().unwrap()
            .receive_seed(
                SeedMessage::decode(message.as_bytes(), parties[from], parties[i]).unwrap(),
            )
            .unwrap();
        check()?;
    }
    for i in 0..3 {
        check()?;
        let source = if let Some(manifest) = manifest {
            // Exercise the same coefficient conversion, ordered streaming,
            // source hashes and statistics recomputation as a real worker.
            let mut importer = PublicSourceImport::new(manifest).unwrap();
            for key in manifest.tensors.keys() {
                for (chunk, values) in clear[key].chunks(113).enumerate() {
                    let mut bytes = Vec::new();
                    for &value in values {
                        let raw = ((value as f64 / ONE as f64) as f32).to_le_bytes();
                        assert_eq!(super::super::source::encode_q18(&raw).unwrap(), value);
                        bytes.extend_from_slice(&raw);
                    }
                    importer.append(key, chunk * 113, &bytes).unwrap();
                }
            }
            Some(importer.finish().unwrap())
        } else {
            PublicSource::test_values(&program, clear)
        };
        retained.workers[i]=Some(Worker::new_with_source(
            program.clone(),
            retained.setups[i].take().unwrap().finish().unwrap(),
            [42; 32],
            source,
        )
        .unwrap());
        check()?;
    }
    for (key, lanes) in program.inputs() {
        let x = &clear[key];
        assert_eq!(x.len(), lanes);
        let first: Vec<_> = (0..lanes)
            .map(|i| 0x123456789abcde00u64.wrapping_add(i as u64))
            .collect();
        let second: Vec<_> = (0..lanes)
            .map(|i| 0x876543210fedcb00u64.wrapping_add(i as u64 * 7))
            .collect();
        let third: Vec<_> = x
            .iter()
            .zip(first.iter().zip(&second))
            .map(|(x, (a, b))| (*x as u64).wrapping_sub(*a).wrapping_sub(*b))
            .collect();
        retained.shares = zeroize::Zeroizing::new([first, second, third]);
        for i in 0..3 {
            check()?;
            retained.workers[i].as_mut().unwrap()
                .import(key, &retained.shares[i], &retained.shares[(i + 1) % 3])
                .unwrap();
            check()?;
        }
    }
    Ok(public_seed)
}

type Fixture = (
    Arc<Program>,
    BTreeMap<String, Vec<i64>>,
    serde_json::Value,
    Option<Manifest>,
    BTreeMap<String, SourceTensor>,
    ExecutionPolicy,
    String,
    Vec<u8>,
);

fn generated(
    family: &str,
    mode: &str,
    tiled_lookup: bool,
    tiled_selection: bool,
    intermediate: usize,
) -> Result<Fixture, String> {
    generated_with_norms(
        family,
        mode,
        tiled_lookup,
        tiled_selection,
        intermediate,
        false,
    )
}

fn generated_with_norms(
    family: &str,
    mode: &str,
    tiled_lookup: bool,
    tiled_selection: bool,
    intermediate: usize,
    certified: bool,
) -> Result<Fixture, String> {
    generated_with_policy(family, mode, tiled_lookup, tiled_selection, intermediate, certified, None)
}

fn generated_with_policy(
    family: &str,
    mode: &str,
    tiled_lookup: bool,
    tiled_selection: bool,
    intermediate: usize,
    certified: bool,
    range_policy: Option<RangePolicy>,
) -> Result<Fixture, String> {
    let wide = matches!(intermediate, 131 | 133);
    let full_vocab = intermediate == 132;
    let hidden = if intermediate == 133 {
        128
    } else if wide {
        72
    } else {
        2
    };
    let vocab = if full_vocab {
        151936
    } else if wide {
        5
    } else {
        3
    };
    let config = serde_json::json!({
        "model_type": family, "hidden_size": hidden, "intermediate_size": if full_vocab { 2 } else { intermediate },
        "num_hidden_layers": if wide { 2 } else { 1 },
        "num_attention_heads": if wide { 4 } else { 1 }, "num_key_value_heads": if wide { 2 } else { 1 },
        "head_dim": if intermediate == 133 { 32 } else if wide { 18 } else { 2 }, "vocab_size": vocab, "tie_word_embeddings": false,
        "hidden_act": "silu", "attention_bias": family == "qwen2",
        "max_position_embeddings": 64, "rope_theta": if wide { 1 } else { 10000 },
        "rms_norm_eps": 0.000001, "attention_dropout": 0.0,
        "use_sliding_window": false, "use_cache": true, "max_window_layers": if wide { 2 } else { 1 },
        "layer_types": vec!["full_attention"; if wide { 2 } else { 1 }],
    });
    let raw = serde_json::to_vec(&config).unwrap();
    let shapes = Program::source_shapes_with_weights(&raw, 2, 2, WeightMode::Public)?;
    let mut clear = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (key, shape) in shapes {
        let n: usize = shape.iter().product();
        let values = if full_vocab && key == "model.embed_tokens.weight" {
            (0..n)
                .map(|i| match (i / hidden, i % hidden) {
                    (0, 0) => ONE / 4,
                    (0, _) => ONE / 8,
                    (1, 0) => -ONE / 4,
                    (1, _) => ONE / 16,
                    (row, 0) if row == vocab - 1 => ONE / 32,
                    (_, 0) => ONE / 16,
                    _ => -ONE / 8,
                })
                .collect()
        } else if full_vocab && key == "lm_head.weight" {
            // Dense small middle rows exercise real rounding across the whole
            // vocabulary, while keeping a decisive last-row/row-zero winner.
            let mut values: Vec<_> = (0..n)
                .map(|i| {
                    let row = i / hidden;
                    let coefficient = if i % hidden == 0 {
                        (row * 7 % 13) as i64 - 6
                    } else {
                        (row * 11 % 17) as i64 - 8
                    };
                    coefficient * (ONE / 8192)
                })
                .collect();
            values[0] = ONE / 32;
            values[1] = 0;
            values[(vocab - 1) * hidden] = -ONE / 16;
            values[(vocab - 1) * hidden + 1] = 0;
            values
        } else if wide && key == "model.embed_tokens.weight" {
            (0..n)
                .map(|i| {
                    let (row, col) = (i / hidden, i % hidden);
                    if col == 0 {
                        match row {
                            0 => ONE / 4,
                            1 => -ONE / 4,
                            2 if mode != "static" => 257 * ONE,
                            _ => ONE / 16,
                        }
                    } else {
                        (i as i64 % 3 - 1) * (ONE / 16)
                    }
                })
                .collect()
        } else if wide && key == "lm_head.weight" {
            let mut values = vec![0; n];
            values[0] = ONE / 32;
            values[if mode == "checked_invalid" {
                2 * hidden
            } else {
                hidden
            }] = -ONE / 32;
            values
        } else if key == "model.embed_tokens.weight" {
            vec![
                ONE / 4,
                ONE / 8,
                -ONE / 4,
                ONE / 16,
                if mode == "static" {
                    ONE / 16
                } else {
                    257 * ONE
                },
                -ONE / 8,
            ]
        } else if key == "lm_head.weight" {
            if mode == "checked_invalid" {
                vec![ONE / 32, 0, 0, 0, -ONE / 32, 0]
            } else if mode == "checked_valid" {
                vec![ONE / 32, 0, -ONE / 32, 0, 0, 0]
            } else {
                vec![ONE / 32, 0, -ONE / 32, ONE / 64, 0, ONE / 32]
            }
        } else if key.contains("norm") {
            vec![ONE; n]
        } else if wide {
            // Period 13 does not divide either head_dim=18 or hidden=72.
            // Unlike period 3, it distinguishes KV groups and query heads.
            let salt: usize = key.bytes().map(usize::from).sum();
            (0..n)
                .map(|i| (((i * 7 + salt) % 13) as i64 - 6) * (ONE / 1024))
                .collect()
        } else {
            (0..n).map(|i| (i as i64 % 3 - 1) * (ONE / 128)).collect()
        };
        let digest = Sha256::digest(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .into();
        sources.insert(
            key.clone(),
            SourceTensor {
                shape,
                lower: *values.iter().min().unwrap(),
                upper: *values.iter().max().unwrap(),
                public_q18: key.contains("norm").then(|| values.clone()),
                digest,
                row_l1: None,
                row_squared_norm: None,
                row_l1_squared_sum: None,
            },
        );
        clear.insert(key, values);
    }
    clear.insert("input.tokens".into(), vec![0, 1]);
    let policy = ExecutionPolicy {
        range_policy: range_policy.unwrap_or(if mode == "static" {
            RangePolicy::Static
        } else {
            RangePolicy::Checked
        }),
        lookup: if tiled_lookup {
            LookupPolicy::Tiled
        } else {
            LookupPolicy::PerToken
        },
        selection: if tiled_selection {
            super::super::policy::SelectionPolicy::Tiled
        } else {
            super::super::policy::SelectionPolicy::Expanded
        },
        ..ExecutionPolicy::default()
    };
    let mut norms = SourceNorms::new();
    if certified {
        let plan = super::super::program::lower_with_weights(&raw, 2, 2, WeightMode::Public)?;
        for (key, (rows, columns, block_rows)) in
            super::super::source_norms::requests(&plan.prefill).map_err(|e| e.to_string())?
        {
            let mut scan = super::super::source_norms::BlockScan::new(rows, columns, block_rows)
                .map_err(|e| e.to_string())?;
            for (offset, values) in clear[&key].chunks(17).enumerate() {
                scan.append(offset * 17, values)
                    .map_err(|e| e.to_string())?;
            }
            norms.insert(key, scan.finish().map_err(|e| e.to_string())?);
        }
    }
    let mut program =
        Program::compile_with_norms(&raw, 2, 2, &sources, WeightMode::Public, policy, &norms)?;
    if certified {
        assert!(!norms.is_empty());
        assert!(program
            .nodes
            .iter()
            .any(|node| matches!(node.code, Code::Product { norm: Some(_), .. })));
    }
    let manifest = if certified {
        program.bind([11; 32], [12; 32]);
        Some(Manifest {
            schema: "pllm.replicated-decoder.manifest.v1".into(),
            weights: WeightMode::Public,
            execution: policy,
            config: raw.clone(),
            rows: 2,
            outputs: 2,
            source: [11; 32],
            composition: [12; 32],
            session: [42; 32],
            tensors: sources.clone(),
            norms,
            program: program.digest(),
        })
    } else {
        None
    };
    Ok((Arc::new(program), clear, config, manifest, sources, policy, mode.to_owned(), raw))
}

#[test]
fn native_certified_attention_complete_tensor_oracle() {
    for family in ["qwen2", "qwen3", "llama"] {
        for mode in ["checked_valid", "checked_invalid"] {
            let _session = Session::start();
            // Distinct two-layer GQA weights; 18-wide heads and 131-wide MLP
            // include partial guard/activation tiles and every causal key.
            let fixture = generated_with_norms(family, mode, true, true, 131, true).unwrap();
            audit_fixture(fixture, mode, true, true);
        }
    }
}

fn audit_case(
    family: &str,
    mode: &str,
    tiled_lookup: bool,
    tiled_selection: bool,
    intermediate: usize,
) {
    let _session = Session::start();
    let fixture = generated(family, mode, tiled_lookup, tiled_selection, intermediate).unwrap();
    audit_fixture(fixture, mode, tiled_lookup, tiled_selection);
}

/// Focused compiler guard/energy regression. Reuses the ordinary native workers,
/// bounded checkpoint capture, actual seed/frame evidence and independent Python
/// RMSNorm/AES oracle. All-party evidence stays in the anonymous test-only pipe.
pub(in crate::replicated_decoder) fn audit_checked_row_energy(
    program: Arc<Program>,
    values: Vec<i64>,
    cap: i64,
    rms_node: usize,
    checkpoints: &[(&str, Vec<(usize, usize)>)],
    rejected: bool,
) -> Vec<[u64; 7]> {
    let _session = Session::start();
    for (name, words) in checkpoints {
        diagnostic(0, name, &[words.len()], words.clone());
    }
    let clear = BTreeMap::from([("x".to_owned(), values.clone())]);
    let (mut workers, keys, public_seed) = make_workers(program, &clear, None);
    let mut queue = Vec::new();
    let mut records = Vec::new();
    let mut record_words = 0;
    let mut events = Vec::new();
    for transition in 0..1_000_000 {
        if workers.iter().all(Worker::complete) {
            break;
        }
        if queue.is_empty() {
            for worker in &mut workers {
                if worker.complete() {
                    continue;
                }
                for (to, frame) in worker.advance().unwrap() {
                    if let Some(event) = truncation(worker, &frame) {
                        events.push(event);
                    }
                    queue.push((worker.party(), to, frame));
                }
            }
        } else {
            for (from, to, frame) in std::mem::take(&mut queue) {
                let worker = &mut workers[to as usize];
                for (next, frame) in worker.receive(frame.as_bytes(), from).unwrap() {
                    if let Some(event) = truncation(worker, &frame) {
                        events.push(event);
                    }
                    queue.push((to, next, frame));
                }
            }
        }
        assert!(queue.len() <= 2048 && events.len() <= CAPTURE_WORDS);
        drain_into(&mut records, &mut record_words);
        assert!(transition < 999_999, "bounded checked-row transitions");
    }
    assert!(queue.is_empty() && workers.iter().all(Worker::complete));
    drain_into(&mut records, &mut record_words);
    assert_eq!(records.len(), checkpoints.len());
    CAPTURE.with(|slot| {
        let state = slot.borrow();
        assert!(state.ready.is_empty() && state.words == 0);
    });
    // Guards, sticky products and argmax must add no truncation sites.
    assert!(events.iter().all(|e| e["node"] == rms_node));
    // Compare every event in observed order, including multiplicity and public
    // PRSS cursor endpoints. Fresh setup changes bindings and randomized pivot
    // role/routes, not these public schedule coordinates. Route completeness is
    // independently checked per invocation by native_mask_tapes below.
    let signature: Vec<_> = events
        .iter()
        .map(|e| {
            [
                e["node"].as_u64().unwrap(),
                e["tensor_step"].as_u64().unwrap(),
                e["loop_offset"].as_u64().unwrap(),
                e["invocation"].as_u64().unwrap(),
                e["lanes"].as_u64().unwrap(),
                e["public_end"].as_u64().unwrap(),
                e["pair_end"].as_u64().unwrap(),
            ]
        })
        .collect();
    assert_eq!(signature.len(), 40); // four directed frames per truncation
    assert_eq!(
        signature
            .iter()
            .map(|e| e[1])
            .collect::<BTreeSet<_>>()
            .len(),
        10
    );
    let final_components = workers.map(|worker| worker.finish().unwrap());
    let payload = zeroize::Zeroizing::new(
        serde_json::to_string(&serde_json::json!({
            "input": values, "cap": cap, "rejected": rejected, "records": records,
            "events": events, "pair_keys": keys.iter().map(|key| hex(key)).collect::<Vec<_>>(),
            "public_seed": hex(&public_seed.to_le_bytes()),
            "final_components": final_components.each_ref().map(|v| v.as_slice()),
        }))
        .unwrap(),
    );
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let script = r#"
import json, sys
sys.path.insert(0, sys.argv[1])
import replicated_decoder_oracle as o
b = json.load(sys.stdin)
x = o.array([b['input']])
c = b['cap']
safe = o.np.where((x >= -c) & (x <= c), x, 0)
valid = bool(o.np.all((x >= -c) & (x <= c)))
assert valid == (not b['rejected'])
events = b['events']
bindings = list(dict.fromkeys(e['binding'] for e in events))
physical = o.native_mask_tapes(events, [bytes.fromhex(k) for k in b['pair_keys']],
    int.from_bytes(bytes.fromhex(b['public_seed']), 'little'), dict.fromkeys(bindings, 18))
suffixes = ['squares', 'mean'] + ['rsqrt/' + s for s in
    ['u', 'u2', 'u3', 'u4', 'polynomial', 'out']] + ['normalize', 'gamma']
assert len(bindings) == len(suffixes) == 10
layout = {}
for binding, suffix in zip(bindings, suffixes):
    lanes = len(physical[binding]['masks'])
    vector = suffix in ('squares', 'normalize', 'gamma')
    assert lanes == (x.shape[-1] if vector else 1)
    layout['norm/' + suffix] = {'shift': 18, 'shape': [1, lanes] if vector else [1],
        'lanes': [[binding, i] for i in range(lanes)]}
tape = o.adapt_tapes(physical, layout)
rms = o.rmsnorm(safe, [o.Q] * x.shape[-1], tape, 'norm')
tape.finish()
later = o.np.where((safe >= -(c//2)) & (safe <= c//2), safe, 0)
sticky = valid and bool(o.np.all((safe >= -(c//2)) & (safe <= c//2)))
records = {r['id']: r['values'] for r in b['records']}
assert records['safe'] == safe.reshape(-1).tolist()
assert records['rms'] == rms.reshape(-1).tolist()
assert records['later_safe'] == later.reshape(-1).tolist()
assert records['first_valid'] == [int(valid)]
assert records['sticky'] == [int(sticky)]
token = max(range(x.shape[-1]), key=lambda i: int(rms[0, i]))
assert token != 0
assert records['selected'] == [token]
final = [sum(p[i] for p in b['final_components']) % (1 << 64) for i in range(2)]
assert final == [token if sticky else 0, int(sticky)]
"#;
    use std::io::Write;
    let mut child = std::process::Command::new(root.join(".venv/bin/python"))
        .arg("-c")
        .arg(script)
        .arg(root.join("tests"))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("oracle Python environment");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let result = child.wait_with_output().unwrap();
    // Do not print captured operands, masks or Python assertion source.
    assert!(
        result.status.success(),
        "independent checked-row stochastic audit failed"
    );
    signature
}

fn audit_fixture(fixture: Fixture, mode: &str, tiled_lookup: bool, tiled_selection: bool) {
    let (program, clear, config, manifest, ..) = fixture;
    CAPTURE.with(|slot| {
        assert!(
            !slot.borrow().boundaries.is_empty(),
            "semantic compile hook missing"
        )
    });
    let (mut workers, keys, public_seed) = make_workers(program, &clear, manifest.as_ref());
    let mut queue: Vec<(Party, Party, PeerBytes)> = Vec::new();
    let mut records = Vec::new();
    let mut record_words = 0;
    let mut events = Vec::new();
    for transition in 0..1_000_000 {
        if workers.iter().all(Worker::complete) {
            break;
        }
        let outgoing = if queue.is_empty() {
            let mut outgoing = Vec::new();
            for worker in &mut workers {
                if worker.complete() {
                    continue;
                }
                let frames = worker.advance().unwrap();
                for (to, frame) in frames {
                    if let Some(event) = truncation(worker, &frame) {
                        events.push(event);
                    }
                    outgoing.push((worker.party(), to, frame));
                }
            }
            outgoing
        } else {
            let mut outgoing = Vec::new();
            for (from, to, frame) in std::mem::take(&mut queue) {
                let worker = &mut workers[to as usize];
                for (next, frame) in worker.receive(frame.as_bytes(), from).unwrap() {
                    if let Some(event) = truncation(worker, &frame) {
                        events.push(event);
                    }
                    outgoing.push((to, next, frame));
                }
            }
            outgoing
        };
        queue = outgoing;
        assert!(queue.len() <= 2048, "bounded test peer queue");
        assert!(
            events.len() <= CAPTURE_WORDS,
            "bounded test truncation evidence"
        );
        drain_into(&mut records, &mut record_words);
        assert!(transition < 999_999, "bounded native transition limit");
    }
    assert!(queue.is_empty() && workers.iter().all(Worker::complete));
    drain_into(&mut records, &mut record_words);
    CAPTURE.with(|slot| {
        let state = slot.borrow();
        assert_eq!(records.len(), state.boundaries.len());
        assert!(state.ready.is_empty() && state.words == 0);
    });
    assert!(!events.is_empty());
    let final_components = workers.map(|worker| worker.finish().unwrap());
    for selection in 0..2 {
        let embedding = records
            .iter()
            .find(|r| r["selection"] == selection && r["id"] == "token_lookup")
            .unwrap();
        let native = embedding["values"][0].as_i64().unwrap();
        assert_eq!(native, clear["model.embed_tokens.weight"][0]);
        let corrupted = native.wrapping_add(1);
        assert_ne!(corrupted, clear["model.embed_tokens.weight"][0]);
    }
    // Private evidence crosses ONLY this unit-test subprocess's anonymous
    // stdin pipe. No files, test output, SDK methods, or benchmark records.
    let shapes = Program::source_shapes_with_weights(
        &serde_json::to_vec(&config).unwrap(),
        2,
        2,
        WeightMode::Public,
    )
    .unwrap();
    let sources: BTreeMap<_, _> = shapes
        .into_iter()
        .map(|(key, shape)| {
            let value = serde_json::json!({"shape": shape, "values": clear[&key]});
            (key, value)
        })
        .collect();
    let spans = CAPTURE.with(|slot| slot.borrow().spans.clone());
    let guards = CAPTURE.with(|slot| slot.borrow().guards.clone());
    assert!(!spans.is_empty(), "semantic span hook missing");
    let bundle = serde_json::json!({
        "config": config, "sources": sources, "input_ids": [0,1], "outputs": 2,
        "pair_keys_hex": keys.iter().map(|key| hex(key)).collect::<Vec<_>>(),
        "public_seed_le_hex": hex(&public_seed.to_le_bytes()),
        "checkpoints": records, "events": events, "spans": spans,
        "final_components": final_components.each_ref().map(|v| v.as_slice()),
        "checked_profile": mode != "static", "expected_accepted": mode != "checked_invalid",
        "guard_schedule": guards,
        "assert_distinct_gqa": config["num_hidden_layers"].as_u64().unwrap() >= 2,
        "fixture_mode": mode, "lookup_tiled": tiled_lookup, "selection_tiled": tiled_selection,
    });
    let payload = zeroize::Zeroizing::new(serde_json::to_string(&bundle).unwrap());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let script = root.join("tests/replicated_decoder_oracle.py");
    let python = root.join(".venv/bin/python");
    use std::io::Write;
    let mut child = std::process::Command::new(python)
        .arg(script)
        .arg("--audit-native-capture")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("oracle Python environment");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "native independent audit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("public oracle case receipt");
    assert_eq!(receipt["mode"], mode);
    assert_eq!(receipt["lookup_tiled"], tiled_lookup);
    assert_eq!(receipt["selection_tiled"], tiled_selection);
    eprintln!("ORACLE_CASE {}", receipt);
}

#[test]
fn native_generated_capture_has_complete_checkpoints_and_actual_truncation_events() {
    let mut cases = 0;
    for family in ["qwen2", "qwen3", "llama"] {
        for mode in ["static", "checked_valid", "checked_invalid"] {
            for tiled_lookup in [false, true] {
                for tiled_selection in [false, true] {
                    audit_case(family, mode, tiled_lookup, tiled_selection, 2);
                    cases += 1;
                }
            }
        }
    }
    audit_case("llama", "static", true, true, 130);
    assert_eq!(cases + 1, 37);
}

#[test]
fn native_multilayer_gqa_guard_tiles_and_tensor_tails() {
    for family in ["qwen2", "qwen3", "llama"] {
        for mode in ["checked_valid", "checked_invalid"] {
            for lookup_tiled in [false, true] {
                for selection_tiled in [false, true] {
                    audit_case(family, mode, lookup_tiled, selection_tiled, 131);
                }
            }
        }
    }
    for mode in ["checked_valid", "checked_invalid"] {
        // 2*128 and 3*128 lanes: complete guard tiles, larger heads.
        audit_case("qwen3", mode, true, true, 133);
    }
}

#[test]
fn native_full_vocabulary_narrow_fixture_admission_and_audit() {
    let _session = Session::start();
    match generated("llama", "static", true, true, 132) {
        Ok(fixture) => {
            eprintln!(
                "generated full-vocabulary fixture admitted: ordinals={}, public compiler bytes={}",
                fixture.0.operation_limit(),
                fixture.0.payload_bytes()
            );
            audit_fixture(fixture, "static", true, true);
        }
        Err(reason) => {
            // Admission failure is a retained result, not a smaller vocabulary
            // rerun or a capacity bypass. Nothing executes after this rejection.
            eprintln!("generated full-vocabulary fixture REJECTED before workers: {reason}");
            assert!(
                reason.contains("bound") || reason.contains("limit") || reason.contains("capacity")
            );
        }
    }
}
