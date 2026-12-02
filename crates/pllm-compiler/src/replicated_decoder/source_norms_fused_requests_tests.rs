use super::*;

type Requests = BTreeMap<String, (usize, usize, usize)>;

fn op(id: &str, operator: Op, inputs: &[&str], shape: &[u64]) -> ModelOperation {
    ModelOperation {
        id: id.into(), operator, layer: None, state_kind: None,
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        output_shape: shape.to_vec(), attributes: serde_json::json!({}),
    }
}

fn fixture(columns: u64, bias: Option<&str>) -> DecoderGraph {
    let mut linear = op("linear", Op::Linear, &["input"], &[1, 6]);
    linear.attributes = serde_json::json!({"weight":"w"});
    if let Some(key) = bias {
        linear.attributes["bias"] = serde_json::json!(key);
    }
    DecoderGraph {
        mode: pllm_models::DecoderMode::Prefill, batch: 1, query_sequence: 1,
        maximum_key_sequence: 1,
        operations: vec![
            op("input", Op::GeluErf, &[], &[1, columns]), linear,
            op("reshape", Op::Reshape, &["linear"], &[1, 1, 2, 3]),
            op("rotary", Op::RotaryEmbedding, &["reshape"], &[1, 1, 2, 3]),
        ],
        state_inputs: vec![], state_outputs: vec![], output: String::new(),
    }
}

fn standalone(graph: &DecoderGraph) -> Result<(Requests, ImportEnvelope), Error> {
    let requests = requests_funded(graph)?;
    let envelope = requests_envelope(&requests)?;
    Ok((requests, envelope))
}

fn parity(graph: &DecoderGraph) -> Result<(Requests, ImportEnvelope), Error> {
    let before = graph.clone();
    let expected = standalone(graph);
    let actual = requests_funded_fused(graph);
    assert_eq!(actual, expected);
    assert_eq!(requests_funded(graph), requests(graph));
    assert_eq!(graph, &before);
    actual
}

// Inspect the same graph emitter's latch without granting an arbitrary map
// authority. The private candidate still enters the real funded setup.
fn observed(graph: &DecoderGraph) -> (Result<Requests, Error>, Result<ImportEnvelope, Error>, usize) {
    let inner = LegacyQuery {
        operations: &graph.operations,
        producers: graph.operations.iter().enumerate()
            .map(|(index, op)| (op.id.as_str(), index)).collect(),
    };
    let mut query = FusedRequestsQuery {
        inner, envelope: Ok(ImportEnvelope::default()), insertions: 0,
    };
    let requests = requests_with(graph, &mut query);
    (requests, query.envelope, query.insertions)
}

#[test]
fn genuine_weight_bias_empty_and_candidate_string_capacity() {
    let graph = fixture(5, Some("b"));
    let (requests, envelope) = parity(&graph).unwrap();
    assert_eq!(requests, BTreeMap::from([
        ("w".into(), (6, 5, 3)), ("b".into(), (6, 1, 3)),
    ]));
    // Every geometry-derived entry, including bias, passes the standalone
    // payload checks. No synthetic request-map entry supplies this assertion.
    for &(rows, columns, width) in requests.values() {
        assert!(BlockScan::payload_bytes(rows, columns, width).is_ok());
    }
    let (_, accumulated, insertions) = observed(&graph);
    assert_eq!(accumulated, Ok(envelope));
    assert_eq!(insertions, 2);

    let mut spare = String::with_capacity(8192);
    spare.push('w');
    let mut graph = graph;
    graph.operations[1].attributes["weight"] = serde_json::Value::String(spare);
    let (emitted, actual) = parity(&graph).unwrap();
    assert_eq!(actual, envelope);
    assert_eq!(emitted.get_key_value("w").unwrap().0.capacity(), "w".to_owned().capacity());

    graph.operations.clear();
    assert_eq!(parity(&graph), Ok((BTreeMap::new(), ImportEnvelope::default())));
    assert_eq!(observed(&graph).2, 0);
}

#[test]
fn equal_replacements_do_not_charge_again_and_conflicts_remain_binding() {
    let mut graph = fixture(5, Some("b"));
    let (_, expected) = parity(&graph).unwrap();
    for _ in 0..8 {
        graph.operations.push(graph.operations[3].clone());
    }
    assert_eq!(parity(&graph).unwrap().1, expected);
    assert_eq!(observed(&graph).2, 2);

    // Equal weight/bias key with columns=1 is one retained entry, not two.
    let mut graph = fixture(1, Some("w"));
    assert_eq!(parity(&graph).unwrap().0.len(), 1);
    assert_eq!(observed(&graph).2, 1);
    graph.operations[0].output_shape[1] = 5;
    assert_eq!(parity(&graph), Err(Error::Binding));
    assert_eq!(observed(&graph).2, 1); // conflicting replacement never observed
}

// Derive bounded exact-boundary witnesses from genuine emitted entries. Five
// bytes per retained key byte comes from the existing envelope itself; changing
// columns spans residues modulo five without changing record count.
fn at_total(target: usize) -> DecoderGraph {
    for columns in 1..=5 {
        let mut graph = fixture(columns, None);
        let (requests, envelope) = standalone(&graph).unwrap();
        let key_capacity = requests.get_key_value("w").unwrap().0.capacity();
        let fixed = envelope.total_bytes - 5 * key_capacity;
        if target > fixed && (target - fixed) % 5 == 0 {
            let bytes = (target - fixed) / 5;
            assert!(bytes <= MAX_METADATA_BYTES / 5);
            graph.operations[1].attributes["weight"] = serde_json::json!("w".repeat(bytes));
            return graph;
        }
    }
    panic!("bounded column residues must supply exact envelope boundary");
}

#[test]
fn genuine_emission_exact_cap_and_one_byte_over() {
    let exact = at_total(MAX_METADATA_BYTES);
    assert_eq!(parity(&exact).unwrap().1.total_bytes, MAX_METADATA_BYTES);
    let over = at_total(MAX_METADATA_BYTES + 1);
    assert!(requests_funded(&over).is_ok()); // original emitter has no set cap
    assert_eq!(parity(&over), Err(Error::Bounds));
    assert_eq!(observed(&over).1, Err(Error::Bounds));
}

#[test]
fn latched_envelope_bounds_never_masks_later_original_refusal() {
    let over = at_total(MAX_METADATA_BYTES + 1);
    assert_eq!(observed(&over).1, Err(Error::Bounds));

    let mut duplicate = over.clone();
    duplicate.operations.push(duplicate.operations[3].clone());
    let (emitted, latched, insertions) = observed(&duplicate);
    assert!(emitted.is_ok());
    assert_eq!(latched, Err(Error::Bounds));
    assert_eq!(insertions, 1);
    assert_eq!(parity(&duplicate), Err(Error::Bounds));

    let mut conflict = over.clone();
    // Bias runs after the weight's successful insertion and latched Bounds.
    // Ensure conflicting columns, independent of the boundary's chosen residue.
    if conflict.operations[0].output_shape[1] == 1 {
        conflict.operations[0].output_shape[1] = 6;
    }
    conflict.operations[1].attributes["bias"] = conflict.operations[1].attributes["weight"].clone();
    let (emitted, latched, insertions) = observed(&conflict);
    assert_eq!(emitted, Err(Error::Binding));
    assert_eq!(latched, Err(Error::Bounds));
    assert_eq!(insertions, 1);
    assert_eq!(parity(&conflict), Err(Error::Binding));

    for binding in [false, true] {
        let mut graph = over.clone();
        graph.operations.push(if binding {
            op("later", Op::RotaryEmbedding, &["missing"], &[1, 1, 2, 3])
        } else {
            op("later", Op::RotaryEmbedding, &["reshape"], &[])
        });
        assert_eq!(observed(&graph).1, Err(Error::Bounds));
        assert_eq!(parity(&graph), Err(if binding { Error::Binding } else { Error::Shape }));
    }
}

#[test]
fn fused_candidate_stays_disconnected_and_shares_funded_setup() {
    let source = include_str!("source_norms.rs");
    let funded = source.split_once("pub(super) fn requests_funded(").unwrap().1
        .split_once("// Disconnected precursor only.").unwrap().0;
    assert!(funded.contains("funded_requests_body!(graph, mut query, requests_with(graph, &mut query))"));
    let fused = source.split_once("fn requests_funded_fused(").unwrap().1
        .split_once("#[cfg(test)]").unwrap().0;
    assert!(fused.contains("funded_requests_body!(graph, query,"));
    assert!(fused.contains("let requests = requests_with(graph, &mut fused)?;"));
    assert!(fused.contains("Ok((requests, fused.envelope?))"));
    assert!(!fused.contains("requests_envelope("));
    assert!(!fused.contains(".iter("));
    assert!(!include_str!("source/compact_publisher.rs").contains("requests_funded_fused"));
}

#[test]
fn original_payload_and_graph_refusal_order_unchanged() {
    let graph = fixture(5, Some("b"));
    for case in 0..9 {
        let mut changed = graph.clone();
        let expected = match case {
            0 => { changed.operations[3].output_shape.clear(); Error::Shape }
            1 => { changed.operations[3].inputs.clear(); Error::Binding }
            2 => { changed.operations[1].attributes = serde_json::json!({}); Error::Binding }
            3 => { changed.operations[1].inputs.clear(); Error::Binding }
            4 => { changed.operations[1].output_shape.clear(); Error::Shape }
            5 => { changed.operations[0].output_shape.clear(); Error::Shape }
            6 => { changed.operations[1].output_shape[1] = 5; Error::Shape }
            7 => { changed.operations[3].output_shape[3] = 0; Error::Shape }
            _ => { changed.operations[0].output_shape[1] = 16_385; Error::Shape }
        };
        assert_eq!(parity(&changed), Err(expected));
        assert_eq!(observed(&changed).2, 0);
    }
}

// Library-only schedule factory calls through source_norms' test hook. Keep
// assertions here beside the shared fixture cases mounted by both test crates.
pub(super) fn assert_generated_schedule_parity(graph: &DecoderGraph, real_bias: bool) {
    let flat = flat_requests_tests::candidate_for_parity(graph);
    let (requests, envelope) = parity(graph).unwrap();
    assert!(!requests.is_empty());
    assert_eq!(observed(graph).1, Ok(envelope));
    assert_eq!(observed(graph).2, requests.len());
    if real_bias {
        assert!(requests.iter().any(|(key, &(_, columns, _))|
            key.ends_with(".bias") && columns == 1));
    }
    flat_requests_tests::assert_sorted_parity(flat, &Ok(requests));
}
