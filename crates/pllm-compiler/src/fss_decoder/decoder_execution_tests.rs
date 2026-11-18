//! Numerical regressions for the file-backed decoder execution capacity.
//! All reconstruction is test-only. Generated controls make no model-quality claim.
use super::*;
use crate::fss_decoder::{
    import::{ImportedProgram, SourceBuilder},
    sdk, transport, Capacity,
};
use serde_json::Value;
use std::collections::BTreeMap;

type OpenTrace = Vec<(usize, usize, Vec<i64>)>;

fn execute_open(program: &Program, prefix: &[u64]) -> (Vec<i64>, OpenTrace) {
    let (a, b) = execute_prefix(program, prefix);
    assert_eq!(a.1.len(), program.nodes.len() * program.selections());
    assert_eq!(a.1.len(), b.1.len());
    let trace =
        a.1.iter()
            .zip(&b.1)
            .enumerate()
            .map(|(ordinal, (a, b))| {
                assert_eq!((a.0, a.1), (b.0, b.1));
                assert_eq!(
                    (a.0, a.1),
                    (ordinal / program.nodes.len(), ordinal % program.nodes.len())
                );
                assert_eq!(
                    a.2.len(),
                    program.nodes[a.1].shape.iter().product::<usize>()
                );
                assert_eq!(a.2.len(), b.2.len());
                (a.0, a.1, reconstructed(&a.2, &b.2))
            })
            .collect();
    (reconstructed(a.0.values(), b.0.values()), trace)
}

fn tiny(capacity: Capacity, tied_maxima: bool) -> (DecoderPlan, Source, ImportedProgram) {
    tiny_with_schedule(capacity, tied_maxima, OnlineSchedule::Serial)
}

fn tiny_with_schedule(
    capacity: Capacity,
    tied_maxima: bool,
    online: OnlineSchedule,
) -> (DecoderPlan, Source, ImportedProgram) {
    tiny_with_admission(capacity, tied_maxima, online, None)
}

pub(super) fn silu_lane_fixture() -> ImportedProgram {
    // Legacy Source admission, not the selected twenty-slot serial contract.
    tiny_with_geometry(Capacity::Decoder, false, OnlineSchedule::WavefrontV1, None, 257, 1).2
}

pub(super) fn tiny_with_admission(
    capacity: Capacity, tied_maxima: bool, online: OnlineSchedule,
    admission: Option<sdk::ResolvedAdmission>,
) -> (DecoderPlan, Source, ImportedProgram) {
    tiny_with_geometry(capacity, tied_maxima, online, admission, 2, 2)
}

fn tiny_with_geometry(
    capacity: Capacity,
    tied_maxima: bool,
    online: OnlineSchedule,
    admission: Option<sdk::ResolvedAdmission>,
    intermediate: usize,
    selections: usize,
) -> (DecoderPlan, Source, ImportedProgram) {
    tiny_with_geometry_observed(capacity, tied_maxima, online, admission, intermediate, selections, None)
}

// Test-only boundary observer: exact submitted name/shape/element offset/bytes;
// Some(second) denotes the sine lane of an append_rotary call, not a weight.
type SourceObserver<'a> = dyn FnMut(&str, &[usize], usize, &[u8], Option<&[u8]>) + 'a;

fn tiny_with_geometry_observed(
    capacity: Capacity,
    tied_maxima: bool,
    online: OnlineSchedule,
    admission: Option<sdk::ResolvedAdmission>,
    intermediate: usize,
    selections: usize,
    mut observer: Option<&mut SourceObserver<'_>>,
) -> (DecoderPlan, Source, ImportedProgram) {
    let (config, semantic, original) = dense_fixture_with_geometry(intermediate, selections);
    let mut builder = if let Some(admission) = admission {
        SourceBuilder::from_resolved(admission, &serde_json::to_vec(&config).unwrap(), 1, selections)
    } else { SourceBuilder::new_with_capacity(
        &serde_json::to_vec(&config).unwrap(),
        1,
        selections,
        sdk::DENSE_ROPE_NUMERIC,
        capacity,
    ) }
    .unwrap();
    let shapes = builder.admitted().unwrap().source_shapes.clone();
    let mut tensors = Vec::new();
    for (name, shape) in shapes {
        let tensor = original.tensors().iter().find(|t| t.id() == name).unwrap();
        assert_eq!(tensor.shape(), shape);
        let mut codes = tensor.values().unwrap().to_vec();
        if tied_maxima && name == "model.embed_tokens.weight" {
            // Tied head rows 1 and 2 are identical; row 0 is distinct. This tests
            // a nonzero winning tie, not an all-zero head or a constant selector.
            codes[4] = codes[2];
            codes[5] = codes[3];
        }
        for (offset, chunk) in codes.chunks(3).enumerate() {
            let bytes: Vec<_> = chunk
                .iter()
                .flat_map(|&v| (v as f32 / 4096.0).to_le_bytes())
                .collect();
            if let Some(observe) = observer.as_mut() {
                observe(&name, &shape, offset * 3, &bytes, None);
            }
            builder
                .append(&name, WeightDtype::F32, offset * 3, &bytes)
                .unwrap();
        }
        tensors.push(Tensor::from_q12(&name, &shape, &codes).unwrap());
    }
    // Original tiny fixture's exact F32 rotary inputs, not Q12-to-F32 rewrites.
    let cos = [
        1f32,
        1.,
        f32::from_bits(0x3f0a5140),
        f32::from_bits(0x3f0a5140),
    ];
    let sin = [
        0f32,
        0.,
        f32::from_bits(0x3f576aa4),
        f32::from_bits(0x3f576aa4),
    ];
    for (name, shape) in builder.admitted().unwrap().rotary_shapes.clone() {
        assert_eq!(shape, [selections, 2]);
        let cos_bytes: Vec<_> = cos[..selections * 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<_> = sin[..selections * 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        if let Some(observe) = observer.as_mut() {
            observe(&name, &shape, 0, &cos_bytes, Some(&sin_bytes));
        }
        builder
            .append_rotary(
                &name,
                0,
                &cos_bytes,
                &sin_bytes,
            )
            .unwrap();
    }
    let imported = builder.seal_with_schedule(online).unwrap();
    assert_eq!(imported.program.capacity(), capacity);
    for tensor in imported.program.source.tensors() {
        assert_eq!(
            tensor.is_file_backed(),
            capacity == Capacity::Decoder && tensor.shape().len() == 2
        );
    }
    (semantic, Source::new(tensors).unwrap(), imported)
}

fn node<'a>(semantic: &DecoderPlan, trace: &'a OpenTrace, step: usize, name: &str) -> &'a [i64] {
    let index = semantic
        .prefill
        .operations
        .iter()
        .position(|op| op.id == name)
        .unwrap();
    let entry = &trace[step * semantic.prefill.operations.len() + index];
    assert_eq!((entry.0, entry.1), (step, index));
    &entry.2
}

fn check_dots(semantic: &DecoderPlan, source: &Source, trace: &OpenTrace) {
    let mut negative_floor = false;
    let mut complete_sum_floor = false;
    let mut positive_weight = false;
    let mut negative_weight = false;
    for &(step, index, ref actual) in trace {
        let op = &semantic.prefill.operations[index];
        if !matches!(op.operator, Op::Linear | Op::OutputHead) {
            continue;
        }
        let weight = source
            .tensors()
            .iter()
            .find(|t| Some(t.id()) == op.attributes["weight"].as_str())
            .unwrap();
        let weights = weight.values().unwrap();
        positive_weight |= weights.iter().any(|&v| v > 0);
        negative_weight |= weights.iter().any(|&v| v < 0);
        let bias = source
            .tensors()
            .iter()
            .find(|t| Some(t.id()) == op.attributes["bias"].as_str());
        let input = node(semantic, trace, step, &op.inputs[0]);
        let (columns, inner) = (weight.shape()[0], weight.shape()[1]);
        assert_eq!(actual.len(), input.len() / inner * columns);
        for (row, x) in input.chunks_exact(inner).enumerate() {
            for col in 0..columns {
                let products: Vec<_> = x
                    .iter()
                    .zip(&weights[col * inner..(col + 1) * inner])
                    .map(|(&a, &b)| i128::from(a) * i128::from(b))
                    .collect();
                let raw: i128 = products.iter().sum();
                let floor = raw.div_euclid(4096);
                let bias = bias.map_or(0, |b| b.values().unwrap()[col]);
                assert_eq!(
                    i128::from(actual[row * columns + col]),
                    floor + i128::from(bias),
                    "complete signed dot step={step} op={} row={row} col={col}",
                    op.id
                );
                negative_floor |= raw < 0 && raw.rem_euclid(4096) != 0 && floor != raw / 4096;
                complete_sum_floor |=
                    floor != products.iter().map(|p| p.div_euclid(4096)).sum::<i128>();
            }
        }
    }
    assert!(positive_weight && negative_weight);
    assert!(
        negative_floor,
        "fixture must distinguish negative floor from truncation"
    );
    assert!(
        complete_sum_floor,
        "fixture must distinguish full-dot from per-product floor"
    );
}

#[test]
fn tiny_qwen2_file_decoder_matches_every_capsule_node_and_private_feedback() {
    let (semantic, source, resident) = tiny(Capacity::Capsule, false);
    let (_, _, paged) = tiny(Capacity::Decoder, false);
    assert_eq!(resident.input_digest, paged.input_digest);
    assert_eq!(
        resident.program.source_digest(),
        paged.program.source_digest()
    );
    assert_eq!(resident.program.profile(), paged.program.profile());
    assert_ne!(resident.program.digest(), paged.program.digest());
    let embedding = source
        .tensors()
        .iter()
        .find(|t| t.id() == "model.embed_tokens.weight")
        .unwrap()
        .values()
        .unwrap();
    let mut logits = Vec::new();
    for token in [0, 1] {
        let reference = execute_open(&resident.program, &[token]);
        let actual = execute_open(&paged.program, &[token]);
        assert_eq!(
            actual, reference,
            "all physical rows, nodes and selections; prefix={token}"
        );
        check_dots(&semantic, &source, &actual.1);
        assert_eq!(
            &node(&semantic, &actual.1, 0, "token_lookup")[..2],
            &embedding[token as usize * 2..token as usize * 2 + 2]
        );
        let selected = actual.0[0] as usize;
        assert_eq!(
            &node(&semantic, &actual.1, 1, "token_lookup")[2..],
            &embedding[selected * 2..selected * 2 + 2]
        );
        for step in 0..2 {
            assert_eq!(
                node(&semantic, &actual.1, step, "token_selection"),
                &[actual.0[step]]
            );
            assert_eq!(
                node(&semantic, &actual.1, step, "token_feedback"),
                &[actual.0[step]]
            );
        }
        logits.push(node(&semantic, &actual.1, 0, "output_head").to_vec());
        if token == 1 {
            // Existing independent tiny source-table oracle from tests.rs.
            assert_eq!(actual.0, [1, 1]);
            assert_eq!(
                node(&semantic, &actual.1, 1, "layer.0.rope_q"),
                [-133, 369, -383, 87]
            );
            assert_eq!(
                node(&semantic, &actual.1, 1, "layer.0.rope_k"),
                [133, -346, 362, -76]
            );
            assert_eq!(
                node(&semantic, &actual.1, 1, "output_head"),
                [-303, 1472, -2622]
            );
        }
    }
    assert_ne!(
        logits[0], logits[1],
        "private input must affect complete logits"
    );
}

#[test]
fn genuine_twenty_selection_stores_actual_code_and_matches_real_driver_full_outputs() {
    use crate::fss_decoder::program::Code;
    // Bound serialized fixture input BEFORE parsing. Not a parser-heap/RSS,
    // NativeBudget, metadata-envelope, or accepted-method-input bound.
    let bytes = include_str!("../../../../paper/reproduction-contracts/fusefss/decoder/tiny-selected-expected.json");
    assert!(bytes.is_ascii() && bytes.len() <= 58_368);
    let golden: Value = serde_json::from_str(bytes).unwrap();
    assert_eq!(golden["schema"], "pllm.fusefss.semantic-execution.v1");
    assert_eq!(golden["fixture_id"], "tiny-selected-token1");
    let encodings = golden["source_encodings"].as_array().unwrap();
    assert_eq!(encodings.len(), 17);
    let encoding = |role: &str| {
        let mut found = encodings.iter().filter(|e| e["name"] == role);
        let result = found.next().unwrap();
        assert!(found.next().is_none());
        assert_eq!(result["dtype"], "f32");
        result
    };
    let bindings = golden["adapter"]["native_bindings"].as_array().unwrap();
    assert_eq!(bindings.len(), 16); // 14 weights + two rotary append names.
    let mut offsets = BTreeMap::<String, usize>::new();
    let (mut calls, mut words) = (0, 0);
    let mut observe = |name: &str, shape: &[usize], offset: usize, submitted: &[u8], sine: Option<&[u8]>| {
        let mut found = bindings.iter().filter(|b| b[0] == name);
        let binding = found.next().expect("unknown submitted source name");
        assert!(found.next().is_none(), "duplicate fixture binding");
        assert_eq!(binding[2], serde_json::json!(shape));
        let next = offsets.entry(name.to_owned()).or_default();
        assert_eq!(offset, *next, "non-contiguous submitted source {name}");
        let role = binding[1].as_str().unwrap();
        let mut check_words = |role: &str, submitted: &[u8]| {
            let source = encoding(role);
            let expected = source["ieee_words"].as_array().unwrap();
            assert_eq!(submitted.len() % 4, 0);
            assert!(!submitted.is_empty());
            for (index, chunk) in submitted.chunks_exact(4).enumerate() {
                let actual = u32::from_le_bytes(chunk.try_into().unwrap());
                let expected = u32::from_str_radix(expected[offset + index].as_str().unwrap(), 16).unwrap();
                assert_eq!(actual, expected, "submitted IEEE {name} {role} offset={offset} index={index}");
                words += 1;
            }
        };
        if let Some(sine) = sine {
            assert_eq!(role, "rope");
            assert_eq!(shape, [2, 2]);
            assert_eq!(submitted.len(), sine.len());
            for lane in ["rope.cos", "rope.sin"] {
                assert_eq!(encoding(lane)["shape"], serde_json::json!([3, 2]));
            }
            check_words("rope.cos", submitted);
            check_words("rope.sin", sine);
        } else {
            assert_ne!(role, "rope");
            assert_eq!(encoding(role)["shape"], serde_json::json!(shape));
            check_words(role, submitted);
        }
        *next += submitted.len() / 4;
        assert!(*next <= shape.iter().product::<usize>());
        calls += 1;
    };
    let resolved = resolved_twenty();
    let owned = resolved.fss_source_admission().unwrap().try_owned().unwrap();
    drop(resolved);
    let (semantic, source, selected) = tiny_with_geometry_observed(
        Capacity::Decoder, false, OnlineSchedule::Serial, Some(owned), 2, 2, Some(&mut observe));
    drop(observe);
    assert_eq!((calls, words, offsets.len()), (24, 62, 16));
    for binding in bindings {
        let shape: Vec<usize> = serde_json::from_value(binding[2].clone()).unwrap();
        assert_eq!(offsets.get(binding[0].as_str().unwrap()), Some(&shape.iter().product::<usize>()));
    }
    assert_eq!(semantic.prefill.operations.len(), 34);
    assert_eq!(selected.program.nodes.len(), 34);
    assert_eq!(golden["nodes"].as_array().unwrap().len(), 68);
    assert_eq!(golden["states"].as_array().unwrap().len(), 2);
    assert_eq!(golden["adapter"]["native_max_positions"], 4);
    assert_eq!(golden["adapter"]["reference_max_positions"], 3);
    assert_eq!(golden["adapter"]["scale_origin"], "derived-coefficient-not-appended-source");
    assert_eq!(golden["adapter"]["digest_scope"], "reference-only-not-native-source-binding");
    let supplement = &golden["adapter"]["rotary_supplement"];
    assert_eq!(supplement["label"], "oracle-capacity-supplement");
    assert_eq!(supplement["row"], 2);
    for (lane, key) in [("rope.cos", "cos_words"), ("rope.sin", "sin_words")] {
        assert_eq!(&encoding(lane)["ieee_words"].as_array().unwrap()[4..], supplement[key].as_array().unwrap());
    }
    // Reference envelope/digests intentionally do not identify native source or
    // original admission. Derived scale is not an observed Source append.
    assert_eq!(encoding("attention_scale")["ieee_words"], serde_json::json!(["3f3504f3"]));
    let (_, _, legacy) = tiny(Capacity::Decoder, false);
    assert!(selected.program.original.is_some());
    assert!(legacy.program.original.is_none());
    assert_ne!(selected.program.digest(), legacy.program.digest());
    assert_eq!(selected.program.source_digest(), legacy.program.source_digest());
    let mut coverage = std::collections::BTreeSet::new();
    for (actual, reference) in selected.program.nodes.iter().zip(&legacy.program.nodes) {
        assert_eq!(format!("{:?}", actual.code), format!("{:?}", reference.code));
        assert_eq!(actual.shape, reference.shape);
        coverage.insert(match actual.code {
            Code::Embedding { positions: false, .. } => "embedding",
            Code::Linear { input_output: false, .. } => "linear/head",
            Code::Norm { layer: false, .. } => "rms",
            Code::Add(..) => "add", Code::Product(..) => "product",
            Code::Activation { silu: true, .. } => "silu", Code::Rotary { .. } => "rotary",
            Code::Scores { .. } => "scores", Code::Scale { .. } => "scale",
            Code::Softmax(..) => "softmax", Code::Values { .. } => "values", Code::Argmax(..) => "argmax",
            Code::Slice { .. } => "slice", Code::Heads { .. } => "heads", Code::Identity(..) => "identity",
            Code::Mask(..) => "mask", Code::Last(..) => "last",
            _ => panic!("unsupported selected Code"),
        });
    }
    for required in ["embedding", "linear/head", "rms", "add", "product", "silu", "rotary", "scores", "scale", "softmax", "values", "argmax", "heads", "identity", "mask", "last"] {
        assert!(coverage.contains(required), "missing actual Code {required}");
    }
    for token in [0, 1] {
        let actual = execute_open(&selected.program, &[token]);
        assert_eq!(actual, execute_open(&legacy.program, &[token]));
        // Independent complete-signed-dot/floor/bias arithmetic, all physical
        // rows, private feedback, every full-vocabulary output, not diagnose().
        check_dots(&semantic, &source, &actual.1);
        if token == 1 {
            assert_eq!(golden["profile"], selected.program.profile());
            assert_eq!(golden["final"]["generated_ids"], serde_json::json!(actual.0));
            assert_eq!(golden["final"]["recipient"], "client-only");
            assert_eq!(golden["final"]["selection_count"], 2);
            assert_eq!(golden["final"]["persistent_kv"], false);
            assert_eq!(actual.1.len(), 68);
            for (ordinal, ((step, index, values), expected)) in actual.1.iter().zip(golden["nodes"].as_array().unwrap()).enumerate() {
                assert_eq!((*step, *index), (ordinal / 34, ordinal % 34));
                let op = &semantic.prefill.operations[*index];
                assert_eq!(expected.as_object().unwrap().len(), 6);
                assert_eq!(expected["selection"], *step);
                assert_eq!(expected["semantic_index"], *index);
                assert_eq!(expected["id"], op.id);
                assert_eq!(expected["shape"], serde_json::json!(selected.program.nodes[*index].shape));
                assert_eq!(expected["fractional"], if matches!(op.operator, Op::GreedyTokenSelection | Op::TokenFeedback) { 0 } else { 12 });
                assert_eq!(expected["values"], serde_json::json!(values), "independent all-values step={step} op={}", op.id);
            }
            let mut prefix = vec![1i64];
            for step in 0..2 {
                let state = &golden["states"][step];
                assert_eq!(state["selection"], step);
                assert_eq!(state["active_prefix_ids_private"], serde_json::json!(prefix));
                assert_eq!(state["active_positions"], serde_json::json!((0..prefix.len()).collect::<Vec<_>>()));
                assert_eq!(state["physical_positions_computed"], serde_json::json!([0, 1]));
                let mut buffer = prefix.clone();
                buffer.resize(2, 0);
                assert_eq!(state["input_token_buffer_private"], serde_json::json!(buffer));
                assert_eq!(state["selected_id_private"], actual.0[step]);
                assert_eq!(node(&semantic, &actual.1, step, "token_selection"), &[actual.0[step]]);
                assert_eq!(node(&semantic, &actual.1, step, "token_feedback"), &[actual.0[step]]);
                prefix.push(actual.0[step]);
                assert_eq!(state["logical_prefix_after_selection_private"], serde_json::json!(prefix));
                assert_eq!(state["persistent_kv"], false);
                assert_eq!(state["released"], false);
            }
            assert_eq!(golden["final"]["token_ids"], serde_json::json!(prefix));
        }
    }
    let owned = resolved_twenty().fss_source_admission().unwrap().try_owned().unwrap();
    let (_, _, ties) = tiny_with_admission(Capacity::Decoder, true, OnlineSchedule::Serial, Some(owned));
    let trace = execute_open(&ties.program, &[1]);
    assert_eq!(trace.0, [1, 1]);
    for step in 0..2 {
        let head = node(&semantic, &trace.1, step, "output_head");
        assert_eq!(head[1], head[2]);
        assert!(head[1] > head[0]);
    }
}

#[test]
fn selected_contract_compares_original_identity_not_merely_pin_syntax() {
    let (config, _, _) = dense_fixture();
    let config = pllm_types::canonical_bytes(&config);
    let resolved = resolved_twenty();
    let contract_owner = SourceBuilder::from_resolved(resolved.fss_source_admission().unwrap().try_owned().unwrap(), &config, 1, 2).unwrap();
    let contract = contract_owner.source_contract(&"1".repeat(64), &"2".repeat(64)).unwrap();
    let (_, _, imported) = tiny_with_admission(Capacity::Decoder, false, OnlineSchedule::Serial,
        Some(resolved.fss_source_admission().unwrap().try_owned().unwrap()));
    assert!(imported.execution_binding.checked_contract_digest(&contract).is_ok());
    let value: Value = serde_json::from_slice(&contract).unwrap();
    assert_eq!(value["configuration"], resolved.configuration_digest().as_str());
    assert_eq!(value["composition"], resolved.composition_digest().as_str());
    assert!(value.get("material_delivery").is_none());
    assert!(value.get("online_schedule").is_none());
    for (key, replacement) in [
        ("configuration", serde_json::json!("3".repeat(64))),
        ("composition", serde_json::json!("4".repeat(64))),
        ("source_config_sha256", serde_json::json!("5".repeat(64))),
        ("material_delivery", serde_json::json!("single")),
        ("online_schedule", serde_json::json!("serial")),
        ("online_schedule", serde_json::json!("tensor-v1")),
        ("output_tokens", serde_json::json!(1)),
    ] {
        let mut wrong = value.clone();
        wrong[key] = replacement;
        assert!(imported.execution_binding.checked_contract_digest(&pllm_types::canonical_bytes(&wrong)).is_err(), "{key}");
    }
    let mut other = canonical_twenty();
    other["name"] = serde_json::json!("different-original-configuration");
    let other = crate::resolve_experiment(&pllm_types::canonical_bytes(&other)).unwrap();
    let foreign = SourceBuilder::from_resolved(other.fss_source_admission().unwrap().try_owned().unwrap(), &config, 1, 2).unwrap();
    let foreign = foreign.source_contract(&"1".repeat(64), &"2".repeat(64)).unwrap();
    assert!(imported.execution_binding.checked_contract_digest(&foreign).is_err());
}

#[test]
fn selected_late_native_error_discards_partial_private_register_and_cancels() {
    struct Late<'a> { inner: HarnessDriver<'a>, completed: usize }
    impl Driver for Late<'_> {
        fn run(&mut self, context: Context, plan: &Plan<'_>, input: &[u64]) -> Result<NativeOutput, Error> {
            let output = self.inner.run(context, plan, input)?;
            self.completed += 1;
            // Both real native roles consumed the second fresh material stream.
            // The first scalar output was already written into private storage.
            if self.completed == 2 { drop(output); Err(Error::Context) } else { Ok(output) }
        }
        fn cancel(&mut self) { self.inner.cancel(); }
        fn observe(&mut self, selection: usize, node: usize, shape: &[usize], shares: &[u64]) {
            self.inner.observe(selection, node, shape, shares);
        }
    }
    let (_, _, imported) = tiny_with_admission(Capacity::Decoder, false, OnlineSchedule::Serial,
        Some(resolved_twenty().fss_source_admission().unwrap().try_owned().unwrap()));
    let program = &imported.program;
    let context = Context { plan: program.digest(), session: [7; 32], operation: [8; 32], first_tensor_index: 0 };
    let mut visits = Visits::default();
    program.visit_material(context, &mut visits).unwrap();
    let expected = visits.records.as_slice();
    let (sender, receiver) = mpsc::sync_channel(0);
    thread::scope(|scope| {
        let worker = |role, send, receive, input| {
            let mut driver = Late { inner: HarnessDriver { role, send, receive,
                trace: Vec::new(), cancelled: false, expected, next: 0 }, completed: 0 };
            let result = Worker::new(program, role, context, Zeroizing::new(vec![input])).unwrap().execute(&mut driver);
            assert!(matches!(result, Err(Error::Context)));
            assert_eq!(driver.completed, 2);
            assert!(driver.inner.cancelled);
            assert!(driver.inner.trace.is_empty(), "partial node output must never publish");
        };
        let a = scope.spawn(move || worker(0, None, Some(receiver), 17));
        let b = scope.spawn(move || worker(1, Some(sender), None, 1u64.wrapping_sub(17) & MASK));
        a.join().unwrap(); b.join().unwrap();
    });
}

#[test]
fn tiny_qwen2_tied_head_keeps_lowest_nonzero_maximum_index() {
    let (semantic, source, resident) = tiny(Capacity::Capsule, true);
    let (_, _, paged) = tiny(Capacity::Decoder, true);
    let actual = execute_open(&paged.program, &[1]);
    assert_eq!(actual, execute_open(&resident.program, &[1]));
    assert_eq!(actual.0, [1, 1]);
    assert!(!source.tensors().iter().any(|t| t.id() == "lm_head.weight"));
    for step in 0..2 {
        let head = node(&semantic, &actual.1, step, "output_head");
        assert_eq!(head[1], head[2]);
        assert!(head[1] > head[0]);
        assert_eq!(node(&semantic, &actual.1, step, "token_feedback"), [1]);
    }
}

#[test]
fn tensor_tournament_keeps_original_nonzero_index_across_an_odd_tail_tie() {
    let (semantic, _, serial) = tiny(Capacity::Decoder, true);
    let (_, _, tensor) = tiny_with_schedule(Capacity::Decoder, true, OnlineSchedule::TensorV1);
    let expected = execute_open(&serial.program, &[1]);
    let actual = execute_open(&tensor.program, &[1]);
    assert_eq!(actual, expected);
    assert_eq!(actual.0, [1, 1]);
    for step in 0..2 {
        let head = node(&semantic, &actual.1, step, "output_head");
        assert_eq!(head[1], head[2]);
        assert!(head[1] > head[0]);
    }
}

#[test]
fn tiny_qwen2_decoder_wire_transport_uses_request_long_file_guard() {
    let (_, _, paged) = tiny(Capacity::Decoder, false);
    let context = Context {
        plan: paged.program.digest(),
        session: [7; 32],
        operation: [8; 32],
        first_tensor_index: 0,
    };
    let admission = transport::admit(&paged.program, context).unwrap();
    assert!(admission.guard_disk_bytes() > 0);
    assert_eq!(
        admission.guard_capacity(),
        admission.primitive_requests_per_party()
    );
    // Existing role-bound native wire harness compares every reconstructed node
    // against direct native execution and verifies all queues retire. It is not
    // a network authentication or SDK benchmark claim.
    assert_eq!(
        transport::tests::serialized_matches_direct(&paged.program),
        [1, 1]
    );
}

fn frozen_key(name: &str) -> String {
    match name {
        "model.embed_tokens.weight" => "embedding".into(),
        "model.norm.weight" => "final.gamma".into(),
        _ => {
            let (layer, suffix) = name
                .strip_prefix("model.layers.")
                .unwrap()
                .split_once('.')
                .unwrap();
            let suffix = match suffix {
                "input_layernorm.weight" => "norm1.gamma",
                "post_attention_layernorm.weight" => "norm2.gamma",
                "self_attn.q_proj.weight" => "q.weight",
                "self_attn.q_proj.bias" => "q.bias",
                "self_attn.k_proj.weight" => "k.weight",
                "self_attn.k_proj.bias" => "k.bias",
                "self_attn.v_proj.weight" => "v.weight",
                "self_attn.v_proj.bias" => "v.bias",
                "self_attn.o_proj.weight" => "o.weight",
                "mlp.gate_proj.weight" => "gate.weight",
                "mlp.up_proj.weight" => "up.weight",
                "mlp.down_proj.weight" => "down.weight",
                _ => panic!("unexpected Qwen2 source {name}"),
            };
            format!("layer.{layer}.{suffix}")
        }
    }
}

fn ieee_bytes(tensor: &Value) -> (WeightDtype, Vec<u8>) {
    let (dtype, width) = match tensor["dtype"].as_str().unwrap() {
        "f32" => (WeightDtype::F32, 4),
        "f16" => (WeightDtype::F16, 2),
        "bf16" => (WeightDtype::Bf16, 2),
        _ => panic!("unexpected frozen dtype"),
    };
    let bytes = tensor["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            let word = u32::from_str_radix(word.as_str().unwrap(), 16).unwrap();
            assert!(width == 4 || word <= u16::MAX as u32);
            word.to_le_bytes()[..width].to_vec()
        })
        .collect();
    (dtype, bytes)
}

fn integers(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

#[test]
fn frozen_qwen2_decoder_matches_every_independent_semantic_oracle_node() {
    let input: Value = serde_json::from_str(include_str!(
        "../../../../paper/reproduction-contracts/fusefss/decoder/inputs.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../../../paper/reproduction-contracts/fusefss/decoder/semantic-expected.json"
    ))
    .unwrap();
    let case = input["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "qwen2-tied-generated")
        .unwrap();
    let oracle = expected["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["fixture_id"] == case["id"])
        .unwrap();
    let d = &case["dimensions"];
    let config = json!({"model_type":"qwen2", "hidden_size":d["hidden"], "intermediate_size":d["intermediate"],
        "num_hidden_layers":d["layers"], "num_attention_heads":d["heads"], "num_key_value_heads":d["kv_heads"],
        "head_dim":d["head_dim"], "vocab_size":d["vocab"], "max_position_embeddings":d["max_positions"],
        "hidden_act":"silu", "rms_norm_eps":"0.000001", "rope_theta":10000, "attention_bias":true,
        "attention_dropout":0, "use_sliding_window":false, "sliding_window":null, "rope_scaling":null,
        "use_cache":true, "max_window_layers":d["layers"], "tie_word_embeddings":case["tied_head"]});
    let prefix: Vec<u64> = integers(&case["prefix"])
        .into_iter()
        .map(|v| v as u64)
        .collect();
    let selections = case["generation_count"].as_u64().unwrap() as usize;
    assert_eq!(prefix, [2, 4]);
    assert_eq!(selections, 3);
    let mut builder = SourceBuilder::new_with_capacity(
        &serde_json::to_vec(&config).unwrap(),
        prefix.len(),
        selections,
        case["profile"].as_str().unwrap(),
        Capacity::Decoder,
    )
    .unwrap();
    let semantic = builder.admitted().unwrap().plan.clone();
    let mut consumed = BTreeMap::new();
    for (name, shape) in builder.admitted().unwrap().source_shapes.clone() {
        let key = frozen_key(&name);
        assert!(consumed.insert(key.clone(), name.clone()).is_none());
        let tensor = &case["tensors"][&key];
        assert_eq!(json!(shape), tensor["shape"]);
        let (dtype, bytes) = ieee_bytes(tensor);
        builder.append(&name, dtype, 0, &bytes).unwrap();
    }
    assert_eq!(
        consumed.len() + 2,
        case["tensors"].as_object().unwrap().len()
    );
    let (_, cos) = ieee_bytes(&case["tensors"]["rope.cos"]);
    let (_, sin) = ieee_bytes(&case["tensors"]["rope.sin"]);
    for (name, shape) in builder.admitted().unwrap().rotary_shapes.clone() {
        let bytes = shape.iter().product::<usize>() * 4;
        builder
            .append_rotary(&name, 0, &cos[..bytes], &sin[..bytes])
            .unwrap();
    }
    let imported = builder.seal().unwrap();
    let program = &imported.program;
    let (tokens, trace) = execute_open(program, &prefix);
    assert_eq!(program.profile(), oracle["profile"].as_str().unwrap());
    assert_eq!(tokens, integers(&oracle["final"]["generated_ids"]));
    let mut ids: Vec<_> = prefix.iter().map(|&v| v as i64).collect();
    ids.extend_from_slice(&tokens);
    assert_eq!(ids, integers(&oracle["final"]["token_ids"]));
    let nodes = oracle["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 186);
    assert_eq!(trace.len(), nodes.len());
    for ((selection, index, values), want) in trace.iter().zip(nodes) {
        assert_eq!(json!(selection), want["selection"]);
        assert_eq!(json!(index), want["semantic_index"]);
        assert_eq!(semantic.prefill.operations[*index].id, want["id"]);
        assert_eq!(json!(program.nodes[*index].shape), want["shape"]);
        assert_eq!(
            *values,
            integers(&want["values"]),
            "selection={selection} node={}",
            want["id"]
        );
    }
    for (step, state) in oracle["states"].as_array().unwrap().iter().enumerate() {
        assert_eq!(
            integers(&state["active_prefix_ids_private"]),
            ids[..prefix.len() + step]
        );
        assert_eq!(state["selected_id_private"].as_i64().unwrap(), tokens[step]);
        assert_eq!(
            node(&semantic, &trace, step, "token_feedback"),
            [tokens[step]]
        );
    }
}
