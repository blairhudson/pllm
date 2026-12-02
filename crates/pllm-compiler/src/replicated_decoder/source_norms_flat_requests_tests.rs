use super::*;
use crate::bounded_index::{
    Error as IndexError, Usage,
    flat_registry::{MutationEvent, SortedRegistry},
};

type Geometry = (usize, usize, usize);

// Test-only candidate. Keep the actual funded resolver inside the scratch
// scope; the initialized prefix stays sorted after each successful insertion.
fn requests_funded_flat(
    graph: &DecoderGraph,
    capacity: usize,
    observe: &mut impl FnMut(&str, Geometry),
) -> Result<SortedRegistry<Geometry>, Error> {
    requests_funded_flat_observed(graph, capacity, observe, &mut |_, _, _, _| {})
}

// Narrow observation boundary for the install-before-compare ownership witness.
// Pointer is identity only: the incoming key has already retired on a duplicate.
fn requests_funded_flat_observed(
    graph: &DecoderGraph,
    capacity: usize,
    observe: &mut impl FnMut(&str, Geometry),
    installed: &mut impl FnMut(
        &SortedRegistry<Geometry>, &Option<(String, Geometry)>, Option<&Geometry>, *const u8,
    ),
) -> Result<SortedRegistry<Geometry>, Error> {
    requests_funded_flat_census(
        graph, capacity, observe, installed, &mut Usage::default(), &mut |_| {},
    )
}

// Observer counts the real mutation path, including duplicates. This is not a
// production work quote: observer allocations, rates and funding are excluded.
fn requests_funded_flat_census(
    graph: &DecoderGraph,
    capacity: usize,
    observe: &mut impl FnMut(&str, Geometry),
    installed: &mut impl FnMut(
        &SortedRegistry<Geometry>, &Option<(String, Geometry)>, Option<&Geometry>, *const u8,
    ),
    usage: &mut Usage,
    emit: &mut impl FnMut(MutationEvent),
) -> Result<SortedRegistry<Geometry>, Error> {
    let flat = funded_requests_body!(graph, mut query, {
        let mut flat = SortedRegistry::new(capacity).map_err(|error| match error {
            IndexError::Capacity => Error::Allocation,
            _ => Error::Bounds,
        })?;
        request_scan!(graph, query, key, geometry, {
            // Observe validated attempts, not only successful new rows.
            // The key still borrows the graph attribute at this point.
            observe(key, geometry);
            let mut incoming = Some((key.to_owned(), geometry));
            let incoming_backing = incoming.as_ref().unwrap().0.as_ptr();
            let displaced = flat.insert_observed(&mut incoming, usage, emit)
                .map_err(|_| Error::Bounds)?;
            installed(&flat, &incoming, displaced.as_ref(), incoming_backing);
            if let Some(previous) = displaced {
                if previous != geometry {
                    return Err(Error::Binding);
                }
            }
        });
        flat
    });
    Ok(flat)
}

pub(super) fn candidate_for_parity(
    graph: &DecoderGraph,
) -> Result<SortedRegistry<Geometry>, Error> {
    // Fixture upper bound, not a policy cap. No preliminary request map.
    let capacity = graph.operations.len().checked_mul(2).unwrap();
    requests_funded_flat(graph, capacity, &mut |_, _| {})
}

pub(super) fn assert_sorted_parity(
    flat: Result<SortedRegistry<Geometry>, Error>,
    expected: &Result<BTreeMap<String, Geometry>, Error>,
) {
    assert_eq!(flat.as_ref().map(|_| ()), expected.as_ref().map(|_| ()));
    if let (Ok(flat), Ok(expected)) = (flat, expected) {
        assert_eq!(flat.rows().len(), expected.len());
        for ((key, geometry), expected_row) in flat.rows().iter().zip(expected) {
            assert_eq!((key, geometry), expected_row);
        }
    }
}

fn op(id: &str, operator: Op, inputs: &[&str], shape: &[u64]) -> ModelOperation {
    ModelOperation {
        id: id.into(),
        operator,
        layer: None,
        state_kind: None,
        inputs: inputs.iter().map(|id| (*id).into()).collect(),
        output_shape: shape.into(),
        attributes: serde_json::json!({}),
    }
}

fn fixture(columns: u64, bias: &str) -> DecoderGraph {
    let mut linear = op("linear", Op::Linear, &["input"], &[1, 6]);
    linear.attributes = serde_json::json!({"weight": "z.weight", "bias": bias});
    DecoderGraph {
        mode: pllm_models::DecoderMode::Prefill,
        batch: 1,
        query_sequence: 1,
        maximum_key_sequence: 1,
        operations: vec![
            op("input", Op::GeluErf, &[], &[1, columns]),
            linear,
            op("reshape", Op::Reshape, &["linear"], &[1, 1, 2, 3]),
            op("rotary", Op::RotaryEmbedding, &["reshape"], &[1, 1, 2, 3]),
        ],
        state_inputs: vec![],
        state_outputs: vec![],
        output: String::new(),
    }
}

fn trace(
    graph: &DecoderGraph,
    capacity: usize,
) -> (Result<SortedRegistry<Geometry>, Error>, Vec<(String, Geometry)>) {
    let mut attempts = Vec::new();
    let result = requests_funded_flat(graph, capacity, &mut |key, geometry| {
        assert!(graph.operations.iter().any(|op| {
            ["weight", "bias"].into_iter().any(|attr| {
                op.attributes
                    .get(attr)
                    .and_then(|v| v.as_str())
                    .is_some_and(|source| std::ptr::eq(source, key))
            })
        }));
        attempts.push((key.to_owned(), geometry));
    });
    (result, attempts)
}

fn borrowed_rows(rows: &[(String, Geometry)]) -> Vec<(&str, Geometry)> {
    rows.iter().map(|(key, geometry)| (key.as_str(), *geometry)).collect()
}

#[test]
fn flat_requests_trace_graph_order_then_sort_and_refuse_one_short() {
    let mut graph = fixture(5, "a.bias");
    let repeat = graph.operations[3].clone();
    let mut other = op("other", Op::Linear, &["input"], &[1, 8]);
    other.attributes = serde_json::json!({"weight": "m.weight"});
    graph.operations.extend([
        repeat,
        other,
        op("later", Op::RotaryEmbedding, &["other"], &[1, 1, 2, 4]),
    ]);
    let expected_attempts = [
        ("z.weight", (6, 5, 3)),
        ("a.bias", (6, 1, 3)),
        ("z.weight", (6, 5, 3)),
        ("a.bias", (6, 1, 3)),
        ("m.weight", (8, 5, 4)),
    ];

    let (flat, attempts) = trace(&graph, 3);
    let flat = flat.unwrap();
    assert_eq!(flat.capacity(), 3);
    assert_eq!(borrowed_rows(&attempts), expected_attempts);
    assert_eq!(borrowed_rows(flat.rows()), [
        ("a.bias", (6, 1, 3)),
        ("m.weight", (8, 5, 4)),
        ("z.weight", (6, 5, 3)),
    ]);
    assert_sorted_parity(Ok(flat), &requests_funded(&graph));

    // Both full-registry duplicates succeed; only the final new key refuses,
    // before a malformed suffix can change the error.
    graph.operations.push(op("bad", Op::RotaryEmbedding, &["reshape"], &[]));
    let (short, attempts) = trace(&graph, 2);
    assert_eq!(short.err(), Some(Error::Bounds));
    assert_eq!(borrowed_rows(&attempts), expected_attempts);
    assert_eq!(requests_funded(&graph), Err(Error::Shape));
}

#[test]
fn flat_requests_equal_geometry_at_capacity_and_conflict_before_bad_suffix() {
    let mut graph = fixture(1, "z.weight");
    let (equal, attempts) = trace(&graph, 1);
    assert_eq!(borrowed_rows(&attempts), [("z.weight", (6, 1, 3)); 2]);
    assert_eq!(borrowed_rows(equal.unwrap().rows()), [("z.weight", (6, 1, 3))]);

    graph.operations.push(op("bad", Op::RotaryEmbedding, &["reshape"], &[]));
    let (equal_then_bad, attempts) = trace(&graph, 1);
    assert_eq!(equal_then_bad.err(), Some(Error::Shape));
    assert_eq!(borrowed_rows(&attempts), [("z.weight", (6, 1, 3)); 2]);

    // Same key, now conflicting columns. Bias runs after weight and the
    // duplicate is checked even though weight filled the registry.
    graph.operations[0].output_shape[1] = 5;
    let (conflict, attempts) = trace(&graph, 1);
    assert_eq!(borrowed_rows(&attempts), [("z.weight", (6, 5, 3)), ("z.weight", (6, 1, 3))]);
    assert_eq!(conflict.err(), Some(Error::Binding));
    assert_eq!(requests_funded(&graph), Err(Error::Binding));
}

#[test]
fn flat_requests_capacity_one_installs_bias_and_retires_duplicate_before_binding() {
    let mut graph = fixture(5, "z.weight");
    graph.operations.push(op("bad", Op::RotaryEmbedding, &["reshape"], &[]));
    let attributes = &graph.operations[1].attributes;
    let weight = attributes["weight"].as_str().unwrap();
    let bias = attributes["bias"].as_str().unwrap();
    assert_eq!(weight, bias);
    assert_ne!(weight.as_ptr(), bias.as_ptr());

    let mut attempts = Vec::new();
    let mut first_backing = None;
    let mut row_backing = None;
    let mut installations = 0;
    let result = requests_funded_flat_observed(
        &graph,
        1,
        &mut |key, geometry| attempts.push((key.to_owned(), geometry)),
        &mut |flat, incoming, displaced, incoming_backing| {
            assert!(incoming.is_none());
            assert_eq!(flat.capacity(), 1);
            assert_eq!(flat.rows().len(), 1);
            let (key, geometry) = &flat.rows()[0];
            assert_eq!(key, "z.weight");
            assert_ne!(key.as_ptr(), weight.as_ptr());
            assert_ne!(key.as_ptr(), bias.as_ptr());
            match installations {
                0 => {
                    assert_eq!(*geometry, (6, 5, 3));
                    assert_eq!(displaced, None);
                    assert_eq!(key.as_ptr(), incoming_backing);
                    first_backing = Some(key.as_ptr());
                    row_backing = Some(flat.rows().as_ptr());
                }
                1 => {
                    // Distinct owned duplicate was consumed; first key survives,
                    // bias is installed and original weight value is displaced.
                    assert_ne!(incoming_backing, first_backing.unwrap());
                    assert_eq!(Some(key.as_ptr()), first_backing);
                    assert_eq!(Some(flat.rows().as_ptr()), row_backing);
                    assert_eq!(*geometry, (6, 1, 3));
                    assert_eq!(displaced, Some(&(6, 5, 3)));
                }
                _ => panic!("unexpected request after conflict"),
            }
            installations += 1;
        },
    );
    assert_eq!(result.err(), Some(Error::Binding));
    assert_eq!(installations, 2);
    assert_eq!(borrowed_rows(&attempts), [("z.weight", (6, 5, 3)), ("z.weight", (6, 1, 3))]);
    // Malformed suffix would return Shape if reached.
    assert_eq!(requests_funded(&graph), Err(Error::Binding));
}

#[test]
fn flat_requests_zero_capacity_and_validation_before_observation() {
    let mut graph = fixture(5, "a.bias");
    let (refused, attempts) = trace(&graph, 0);
    assert_eq!(refused.err(), Some(Error::Bounds));
    assert_eq!(borrowed_rows(&attempts), [("z.weight", (6, 5, 3))]);

    // Invalid weight geometry never reaches the observer, even at zero capacity.
    graph.operations[3].output_shape[3] = 0;
    let (malformed, attempts) = trace(&graph, 0);
    assert_eq!(malformed.err(), Some(Error::Shape));
    assert!(attempts.is_empty());

    graph.operations.clear();
    let (empty, attempts) = trace(&graph, 0);
    let empty = empty.unwrap();
    assert!(attempts.is_empty());
    assert!(empty.rows().is_empty());
    assert_eq!(empty.capacity(), 0);
}

#[test]
fn generated_qwen_four_plus_two_mutation_census_matches_independent_replay() {
    use crate::replicated_decoder::{WeightMode, program::lower_with_weights};
    use MutationEvent::*;
    let config = include_bytes!("../../../../tests/fixtures/qwen25_0_5b_config.json");
    let graphs = lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let mut totals = (0usize, 0usize, 0usize);
    for graph in [&graphs.prefill, &graphs.decode] {
        let mut attempts = Vec::new();
        let mut events = Vec::new();
        let mut usage = Usage::default();
        let flat = requests_funded_flat_census(
            graph, 96,
            &mut |key, geometry| attempts.push((key.to_owned(), geometry)),
            &mut |_, _, _, _| {},
            &mut usage, &mut |event| events.push(event),
        ).unwrap();
        let mut replay: Vec<(String, Geometry)> = Vec::new();
        let mut expected = Vec::new();
        let (mut comparisons, mut pairs, mut swaps) = (0usize, 0usize, 0usize);
        let (mut births, mut duplicates) = (0usize, 0usize);
        let mut birth_comparisons = 0;
        for (key, geometry) in &attempts {
            let start_c = comparisons;
            let start_s = swaps;
            let n = replay.len();
            let rank = replay.iter().position(|(stored, _)| stored.as_str() >= key.as_str())
                .unwrap_or(n);
            let occupied = replay.get(rank).is_some_and(|(stored, _)| stored == key);
            for (index, (stored, _)) in replay.iter().enumerate().take((rank + 1).min(n)) {
                expected.extend([RowProbe(index), ComparatorCall]);
                comparisons += 1;
                let prefix = stored.bytes().zip(key.bytes()).take_while(|(a, b)| a == b).count();
                let mismatch = prefix < stored.len().min(key.len());
                let p = prefix + usize::from(mismatch);
                pairs += p;
                expected.extend(std::iter::repeat_n(BytePair, p));
                expected.push(if mismatch { Mismatch } else { LengthTerminal });
            }
            if occupied {
                duplicates += 1;
                expected.push(Duplicate(rank));
                // to_owned on a borrowed str allocates exactly its byte length.
                expected.push(IncomingKeyReleased { capacity: key.len() });
                assert_eq!(replay[rank].1, *geometry);
                replay[rank].1 = *geometry;
            } else {
                births += 1;
                expected.push(Vacant(rank));
                for index in (rank + 1..=n).rev() {
                    expected.push(Swap(index - 1, index));
                    swaps += 1;
                }
                assert!(comparisons - start_c <= n);
                assert!(swaps - start_s <= n);
                birth_comparisons += comparisons - start_c;
                replay.insert(rank, (key.clone(), *geometry));
            }
        }
        assert_eq!(births, 96);
        assert_eq!(attempts.len(), births + duplicates);
        assert_eq!(events, expected);
        assert_eq!(flat.rows(), replay);
        assert_eq!(usage.comparisons, comparisons as u128);
        assert_eq!(usage.work, (comparisons + pairs + swaps) as u128);
        assert_eq!(events.iter().filter(|e| matches!(e, Mismatch | LengthTerminal)).count(),
            comparisons);
        // Birth-only triangular bounds do not silently include duplicate scans.
        let birth_swap_bound = births * (births - 1) / 2;
        assert!(birth_comparisons <= birth_swap_bound);
        assert!(swaps <= birth_swap_bound);
        assert_sorted_parity(Ok(flat), &requests_funded(graph));
        eprintln!("Qwen {:?} 4+2 metadata-only registry: attempts={} births={births} duplicates={duplicates} C={comparisons} P={pairs} S={swaps}; telemetry, not charged work",
            graph.mode, attempts.len());
        totals.0 += comparisons;
        totals.1 += pairs;
        totals.2 += swaps;
    }
    eprintln!("Qwen 4+2 aggregate registry telemetry C={} P={} S={}", totals.0, totals.1, totals.2);
}
