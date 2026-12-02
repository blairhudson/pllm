//! Include as a child of program.rs; see body_integration_handoff.md.
//! Generated graph, not a checkpoint or full-model qualification.
use super::*;
use crate::replicated_decoder::{
    runtime::body::integration::{
        constructor_entries, restored_state, BoundaryProgress, Compiled, Invocation,
    },
    tests::{execute, workers},
};
use std::mem::size_of;

#[path = "body_integration_restore_tests.rs"]
mod restoration;

fn fixture(checked: bool) -> (Arc<Program>, usize) {
    let mut b = Builder {
        public_weights: true,
        selection: SelectionPolicy::Tiled,
        ..Builder::default()
    };
    let x = b
        .push(
            Code::Input("x".into()),
            3,
            Interval::new(-ONE, ONE).unwrap(),
        )
        .unwrap();
    let y = b
        .push(Code::Input("y".into()), 3, Interval::new(ONE, ONE).unwrap())
        .unwrap();
    let x = b.view(x, vec![3]);
    let y = b.view(y, vec![3]);
    let scores = b.binary(&x.words, &y.words, true).unwrap();
    let scores = b.binary(&scores, &x.words, false).unwrap();
    let end = b.nodes.len();
    let scores = if checked {
        b.checked_bound = Some(ONE);
        let safe = b.checked_view(&scores).unwrap();
        // Success on safe fallback must not clear first check's sticky failure.
        b.checked_bound = Some(2 * ONE);
        b.checked_view(&safe).unwrap()
    } else {
        scores
    };
    let first = b
        .argmax_tree(&View {
            words: scores,
            shape: vec![3],
        })
        .unwrap();
    // Private first selection changes second logits. No reconstruction between
    // selections; original compiler owns both stable tournaments and feedback.
    let token = b.gather(&first.words).unwrap();
    let negative = b.affine(token, None, affine(-1, 0, 0)).unwrap();
    let constant = b
        .push(Code::PublicValues(vec![1]), 1, Interval::new(1, 1).unwrap())
        .unwrap();
    let second_scores = [(token, 0), (negative, 0), (constant, 0)]
        .into_iter()
        .collect();
    let second = b
        .argmax_tree(&View {
            words: second_scores,
            shape: vec![3],
        })
        .unwrap();
    let mut outputs: Vec<_> = first.words.iter().chain(second.words.iter()).collect();
    if checked {
        let valid = b.validity.unwrap();
        let tokens = b.gather(&outputs.iter().copied().collect()).unwrap();
        let flags = b
            .gather(&[(valid, 0), (valid, 0)].into_iter().collect())
            .unwrap();
        let masked = b.product(tokens, flags, None, false).unwrap();
        outputs = vec![(masked, 0), (masked, 1), (valid, 0)];
    }
    (finish_fixture(b, 2, outputs), end)
}

fn finish_fixture(b: Builder, inputs: usize, outputs: Vec<(usize, usize)>) -> Arc<Program> {
    let work = schedule_work(&b.nodes).unwrap();
    let mut last: Vec<_> = (0..b.nodes.len()).collect();
    for (step, node) in b.nodes.iter().enumerate() {
        for id in node.inputs() {
            last[id] = step;
        }
    }
    for &(id, _) in &outputs {
        last[id] = b.nodes.len();
    }
    let mut retire = vec![vec![]; b.nodes.len()];
    for (id, step) in last.into_iter().enumerate() {
        if step < retire.len() {
            retire[step].push(id);
        }
    }
    Arc::new(Program {
        nodes: b.nodes,
        inputs,
        outputs,
        retire,
        digest: [219; 32],
        source_binding: [0; 32],
        request_custody: None,
        payload_bytes: b.allocated,
        work,
    })
}

fn finish_body(mut bodies: [Invocation; 3]) -> [Worker; 3] {
    let mut queue = Vec::new();
    for _ in 0..1000 {
        if queue.is_empty() && bodies.iter().all(Invocation::complete) {
            break;
        }
        if queue.is_empty() {
            for body in &mut bodies {
                let from = body.party();
                queue.extend(
                    body.advance()
                        .unwrap()
                        .into_iter()
                        .map(|(to, raw)| (from, to, raw)),
                );
            }
        } else {
            for (from, to, raw) in std::mem::take(&mut queue) {
                queue.extend(
                    bodies[to as usize]
                        .receive(raw.as_bytes(), from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, raw)| (to, next, raw)),
                );
            }
        }
    }
    assert!(queue.is_empty());
    assert!(bodies.iter().all(Invocation::complete));
    bodies.map(|body| body.finish().unwrap())
}

#[test]
fn compiled_binary_handoff_restores_complete_state_and_two_private_selections() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for (x, expected) in [
                (vec![ONE, ONE, -ONE], vec![0, 2]),
                (vec![-ONE, ONE, ONE], vec![1, 0]),
                (vec![-ONE, 0, ONE], vec![2, 0]),
            ] {
                let (program, end) = fixture(false);
                let compiled = Compiled::new(program.clone(), WeightMode::Public, 2, end).unwrap();
                assert!(compiled.admitted_bytes() <= MAX_PROGRAM_BYTES);
                let clear = BTreeMap::from([("x".into(), x), ("y".into(), vec![ONE; 3])]);
                assert_eq!(execute(workers(program.clone(), &clear)), expected);
                let bodies = workers(program.clone(), &clear)
                    .map(|worker| compiled.clone().begin(worker).unwrap());
                let resumed = finish_body(bodies);
                for worker in &resumed {
                    let (step, started, offset, empty, idle, values) = restored_state(worker);
                    assert_eq!(step, end);
                    assert!(started && empty && idle);
                    assert_eq!(offset, 0);
                    for (id, &present) in values[..end].iter().enumerate() {
                        let retained = program.nodes[end..]
                            .iter()
                            .any(|node| node.inputs().contains(&id))
                            || program.outputs.iter().any(|&(owner, _)| owner == id);
                        assert_eq!(present, retained, "owner {id}");
                    }
                }
                assert_eq!(execute(resumed), expected);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_binary_handoff_rejects_wrong_graph_and_retires_protocol_failure() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, end) = fixture(false);
            assert!(Compiled::new(program.clone(), WeightMode::Private, 2, end).is_err());
            assert!(Compiled::new(program.clone(), WeightMode::Public, 2, end + 1).is_err());
            let compiled = Compiled::new(program.clone(), WeightMode::Public, 2, end).unwrap();
            let clear = BTreeMap::from([("x".into(), vec![0; 3]), ("y".into(), vec![ONE; 3])]);
            let (other, _) = fixture(false);
            let [worker, _, _] = workers(other, &clear);
            assert!(compiled.clone().begin(worker).is_err());
            let [worker, _, _] = workers(program.clone(), &clear);
            let mut body = compiled.clone().begin(worker).unwrap();
            body.advance().unwrap();
            assert!(body.receive(&[], puma::Party::P1).is_err());
            assert!(matches!(body.advance(), Err(Error::Retired)));
            assert!(body.finish().is_err());
            let [worker, _, _] = workers(program, &clear);
            let mut body = compiled.begin(worker).unwrap();
            body.cancel();
            assert!(matches!(body.advance(), Err(Error::Retired)));
            assert!(body.finish().is_err());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_binary_handoff_preserves_sticky_rejection_and_final_masking() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for (x, expected) in [
                (vec![0, ONE / 2, -ONE / 2], vec![1, 0, 1]),
                (vec![ONE, 0, -ONE], vec![0, 0, 0]),
            ] {
                let (program, end) = fixture(true);
                let compiled = Compiled::new(program.clone(), WeightMode::Public, 2, end).unwrap();
                let clear = BTreeMap::from([("x".into(), x), ("y".into(), vec![ONE; 3])]);
                assert_eq!(execute(workers(program.clone(), &clear)), expected);
                let bodies =
                    workers(program, &clear).map(|worker| compiled.clone().begin(worker).unwrap());
                assert_eq!(execute(finish_body(bodies)), expected);
            }
            let (mut program, end) = fixture(false);
            Arc::get_mut(&mut program).unwrap().payload_bytes = MAX_PROGRAM_BYTES;
            let before = constructor_entries();
            assert!(matches!(
                Compiled::new(program, WeightMode::Public, 2, end),
                Err(Error::Bounds)
            ));
            // Fails if admission moves behind the first allocating constructor
            // region, even when a later exact validation still returns Bounds.
            assert_eq!(constructor_entries(), before);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_binary_preflight_prices_live_payload_before_any_constructor_entry() {
    let (mut program, end) = fixture(false);
    // Header still fits, but even fixed primitive workspace cannot coexist.
    Arc::get_mut(&mut program).unwrap().payload_bytes =
        MAX_PROGRAM_BYTES - puma::MAX_ADMITTED_BYTES;
    let before = constructor_entries();
    assert!(matches!(
        Compiled::new(program, WeightMode::Public, 2, end),
        Err(Error::Bounds)
    ));
    assert_eq!(constructor_entries(), before);
    let (program, end) = fixture(false);
    Compiled::new(program, WeightMode::Public, 2, end).unwrap();
    assert_eq!(constructor_entries(), before + 1); // Positive seam control.
}

// Layout/ownership regression, NOT fixed-seed PRSS parity: y is exactly one so
// integer expectations do not depend on stochastic rounding. Fixed entropy is
// supplied by the explicit insecure-test-support factory used below.
#[test]
fn compiled_binary_strides_broadcast_exports_and_ordinary_product_resume() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for n in [2, 3, 17, 128] {
                let mut b = Builder {
                    public_weights: true,
                    ..Builder::default()
                };
                let x = b
                    .push(
                        Code::Input("x".into()),
                        2 * n + 1,
                        Interval::new(-ONE, ONE).unwrap(),
                    )
                    .unwrap();
                let y = b
                    .push(Code::Input("y".into()), 1, Interval::new(ONE, ONE).unwrap())
                    .unwrap();
                let left: Words = (0..n).map(|i| (x, 1 + 2 * i)).collect();
                let right: Words = std::iter::repeat_n((y, 0), n).collect();
                let first = b.binary(&left, &right, true).unwrap();
                let exported_gather = 2;
                let shorter: Words = first.iter().take(n - 1).collect();
                let broadcast: Words = std::iter::repeat_n((y, 0), n - 1).collect();
                let second = b.binary(&shorter, &broadcast, true).unwrap();
                let end = b.nodes.len();
                // Subsequent protected product must consume the restored runtime,
                // not a fresh PRSS setup. Also uses first gather exported as owner.
                let retained: Words = (0..n - 1).map(|i| (exported_gather, i)).collect();
                let ordinary = b.binary(&retained, &broadcast, true).unwrap();
                let outputs: Vec<_> = second
                    .iter()
                    .chain(ordinary.iter())
                    .chain((0..n).map(|i| (exported_gather, i)))
                    .chain([(x, 0), (y, 0)])
                    .collect();
                let program = finish_fixture(b, 2, outputs);
                let compiled = Compiled::new(program.clone(), WeightMode::Public, 2, end).unwrap();
                let x_values: Vec<_> = (0..2 * n + 1)
                    .map(|i| (i as i64 % 5 - 2) * (ONE / 4))
                    .collect();
                let strided: Vec<_> = (0..n).map(|i| x_values[1 + 2 * i] as u64).collect();
                let expected: Vec<_> = strided[..n - 1]
                    .iter()
                    .copied()
                    .chain(strided[..n - 1].iter().copied())
                    .chain(strided.iter().copied())
                    .chain([x_values[0] as u64, ONE as u64])
                    .collect();
                let clear = BTreeMap::from([("x".into(), x_values), ("y".into(), vec![ONE])]);
                assert_eq!(execute(workers(program.clone(), &clear)), expected);
                let bodies =
                    workers(program, &clear).map(|worker| compiled.clone().begin(worker).unwrap());
                assert_eq!(execute(finish_body(bodies)), expected);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_binary_premature_finish_and_pending_drop_release_worker_owners() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, end) = fixture(false);
            let compiled = Compiled::new(program.clone(), WeightMode::Public, 2, end).unwrap();
            let clear = BTreeMap::from([("x".into(), vec![0; 3]), ("y".into(), vec![ONE; 3])]);
            let [worker, _, _] = workers(program.clone(), &clear);
            let before = Arc::strong_count(&program);
            let body = compiled.clone().begin(worker).unwrap();
            assert!(matches!(body.finish(), Err(Error::Phase)));
            assert_eq!(Arc::strong_count(&program), before - 1);
            let [worker, _, _] = workers(program.clone(), &clear);
            let before = Arc::strong_count(&program);
            let mut body = compiled.clone().begin(worker).unwrap();
            assert!(!body.advance().unwrap().is_empty());
            drop(body);
            assert_eq!(Arc::strong_count(&program), before - 1);
            assert_eq!(Arc::strong_count(&compiled), 1);
            // Ownership/no-leak assertion, not a memory-erasure observation.
        })
        .unwrap()
        .join()
        .unwrap();
}

// Real Builder ledger throughout: no payload_bytes override. Repeated gathers
// deliberately reference the same external owner; preflight must price every
// occurrence, not silently substitute the deduplicated Plan input count.
fn pressure_fixture(owner_lanes: usize, width: usize, sites: usize) -> Arc<Program> {
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    let x = b
        .push(
            Code::Input("x".into()),
            owner_lanes,
            Interval::new(0, ONE).unwrap(),
        )
        .unwrap();
    let words: Words = (0..width).map(|i| (x, i)).collect();
    let mut outputs = Vec::new();
    for _ in 0..sites {
        let left = b.gather(&words).unwrap();
        let right = b.gather(&words).unwrap();
        let sum = b.affine(left, Some(right), affine(1, 1, 0)).unwrap();
        // One output lane keeps each complete gather/result owner live. This
        // avoids constructing an unrelated giant output-index vector.
        outputs.extend([(left, 0), (right, 0), (sum, 0)]);
    }
    finish_fixture(b, 1, outputs)
}

#[test]
fn compiled_binary_real_program_pressure_rejects_before_lowering_and_accepts_controls() {
    for (owner_lanes, width, accepted_sites, rejected_sites) in [
        (MAX_VALUES, 1, 1, 2),
        (1, 1, 64, 2600),
        (65536, 65536, 2, 8),
    ] {
        let accepted = pressure_fixture(owner_lanes, width, accepted_sites);
        let before = constructor_entries();
        let end = accepted.nodes.len();
        let compiled = Compiled::new(accepted, WeightMode::Public, 1, end).unwrap();
        assert!(compiled.admitted_bytes() < MAX_PROGRAM_BYTES);
        assert_eq!(constructor_entries(), before + 1);
        drop(compiled);

        let rejected = pressure_fixture(owner_lanes, width, rejected_sites);
        assert!(rejected.payload_bytes() < MAX_PROGRAM_BYTES);
        let inputs = 2 * rejected_sites * owner_lanes * 16;
        let results = rejected_sites * width * 16;
        let exports = 3 * rejected_sites * width * 16;
        if owner_lanes == MAX_VALUES {
            assert!(rejected.payload_bytes() + inputs > MAX_PROGRAM_BYTES);
        } else if width == 1 {
            // 2 repeated inputs + 1 register + 3 nodes + 1 site per triple.
            assert!(4096 * (7 * rejected_sites + 16) > MAX_PROGRAM_BYTES);
        } else {
            let without_exports = rejected.payload_bytes() + inputs + results;
            assert!(without_exports < MAX_PROGRAM_BYTES);
            assert!(without_exports + exports > MAX_PROGRAM_BYTES);
        }
        let end = rejected.nodes.len();
        let before = constructor_entries();
        assert!(matches!(
            Compiled::new(rejected, WeightMode::Public, 1, end),
            Err(Error::Bounds)
        ));
        assert_eq!(constructor_entries(), before);
    }
}

#[test]
fn compiled_binary_rejects_constructible_nonbridge_operands_and_forms() {
    for case in 0..9 {
        let mut b = Builder {
            public_weights: true,
            ..Builder::default()
        };
        let bounds = Interval::new(0, ONE).unwrap();
        let x = b.push(Code::Input("x".into()), 129, bounds).unwrap();
        let y = b
            .push(
                if case == 3 {
                    Code::PublicInput {
                        key: "public-file".into(),
                        digest: [17; 32],
                        row_l1: None,
                        row_squared_norm: None,
                        row_l1_squared_sum: None,
                    }
                } else {
                    Code::Input("y".into())
                },
                129,
                bounds,
            )
            .unwrap();
        let indices: Words = match case {
            0 => [(x, 0), (y, 1), (x, 2)].into_iter().collect(), // Mixed owners.
            1 => [(x, 2), (x, 1), (x, 0)].into_iter().collect(), // Descending.
            2 => [(x, 0), (x, 1), (x, 3)].into_iter().collect(), // Nonaffine.
            4 => (0..129).map(|i| (x, i)).collect(),
            _ => [(x, 0), (x, 1), (x, 2)].into_iter().collect(),
        };
        let right: Words = (0..indices.len()).map(|i| (y, i)).collect();
        let left = b.gather(&indices).unwrap();
        let right = b.gather(&right).unwrap();
        let output = match case {
            4 => b.product(left, right, None, true).unwrap(), // Legal 129-wide primitive.
            5 => b.product(left, right, None, false).unwrap(), // Unscaled product.
            6 => b.affine(left, Some(right), affine(1, -1, 0)).unwrap(),
            7 => b.affine(left, None, affine(1, 0, 0)).unwrap(),
            8 => b
                .product(left, right, Some(MatrixShape::new(1, 3, 1).unwrap()), true)
                .unwrap(),
            _ => b.affine(left, Some(right), affine(1, 1, 0)).unwrap(),
        };
        let program = finish_fixture(b, 2, vec![(output, 0)]);
        let end = program.nodes.len();
        assert!(
            matches!(
                Compiled::new(program, WeightMode::Public, 2, end),
                Err(Error::Binding)
            ),
            "unsupported case {case}"
        );
    }
}

fn two_product_fixture(digest: u8) -> Arc<Program> {
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    let x = b
        .push(Code::Input("x".into()), 3, Interval::new(0, ONE).unwrap())
        .unwrap();
    let words: Words = (0..3).map(|i| (x, i)).collect();
    let first = b.binary(&words, &words, true).unwrap();
    let second = b.binary(&first, &words, true).unwrap();
    let mut program = finish_fixture(b, 1, second.iter().collect());
    Arc::get_mut(&mut program).unwrap().digest = [digest; 32];
    program
}

// Copy transport bytes only, never clone/reset a live protocol/runtime owner.
type BodyFrame = (puma::Party, puma::Party, Vec<u8>);

fn advance_product(bodies: &mut [Invocation; 3]) -> Vec<BodyFrame> {
    let mut frames = Vec::new();
    for body in bodies {
        let from = body.party();
        frames.extend(
            body.advance()
                .unwrap()
                .into_iter()
                .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
        );
    }
    use puma::{MessagePhase::Multiply, Party::*};
    assert_body_transcript(
        &frames,
        &[(P0, P2, Multiply), (P1, P0, Multiply), (P2, P1, Multiply)],
    );
    frames
}

fn assert_body_transcript(
    frames: &[BodyFrame],
    expected: &[(puma::Party, puma::Party, puma::MessagePhase)],
) {
    let actual: Vec<_> = frames
        .iter()
        .map(|(from, to, raw)| {
            let message = puma::Message::decode(raw, *from, *to).unwrap();
            let phase = message.header().phase;
            let words = if phase == puma::MessagePhase::Correlation {
                6
            } else {
                3
            };
            assert_eq!(message.words().len(), words);
            (*from, *to, phase)
        })
        .collect();
    assert_eq!(actual, expected);
}

// multiply::rotate starts protocol::begin only AFTER receiving NextRank's
// rotation. Evaluators emit one opening each; helper emits two corrections and
// finishes locally. The public pivot is OS-seeded, so derive roles from the
// correction sender, then check the entire ordered directed transcript.
fn assert_product_open_transcript(frames: &[BodyFrame]) -> (puma::Party, puma::Party) {
    use puma::{MessagePhase::*, Party::*};
    let helper = frames
        .iter()
        .find_map(|(from, to, raw)| {
            let message = puma::Message::decode(raw, *from, *to).unwrap();
            (message.header().phase == Correlation).then_some(*from)
        })
        .unwrap();
    let a = helper.next();
    let b = a.next();
    let mut expected = Vec::new();
    // advance_product emits P0->P2, P1->P0, P2->P1, in that order.
    for from in [P2, P0, P1] {
        if from == helper {
            expected.extend([(helper, a, Correlation), (helper, b, Correlation)]);
        } else {
            expected.push((from, if from == a { b } else { a }, MaskedInput));
        }
    }
    assert_body_transcript(frames, &expected);
    let binding = &frames[0].2[4..36];
    assert!(frames.iter().all(|(_, _, raw)| &raw[4..36] == binding));
    (a, b)
}

fn take_body_frame(
    frames: &mut Vec<BodyFrame>,
    to: puma::Party,
    phase: puma::MessagePhase,
) -> BodyFrame {
    let index = frames
        .iter()
        .position(|(from, recipient, raw)| {
            *recipient == to
                && puma::Message::decode(raw, *from, *recipient)
                    .unwrap()
                    .header()
                    .phase
                    == phase
        })
        .unwrap();
    frames.remove(index)
}

fn finish_product_open(bodies: &mut [Invocation; 3], mut frames: Vec<BodyFrame>) {
    use puma::MessagePhase::*;
    let (a, b) = assert_product_open_transcript(&frames);
    let binding = frames[0].2[4..36].to_vec();
    let mut reshares = Vec::new();
    for to in [a, b] {
        let opening = take_body_frame(&mut frames, to, MaskedInput);
        assert!(deliver_body_round(bodies, vec![opening]).is_empty());
        let correction = take_body_frame(&mut frames, to, Correlation);
        reshares.extend(deliver_body_round(bodies, vec![correction]));
    }
    assert!(frames.is_empty());
    assert_body_transcript(&reshares, &[(a, b, Reshare), (b, a, Reshare)]);
    assert!(reshares.iter().all(|(_, _, raw)| raw[4..36] == binding));
    assert!(deliver_body_round(bodies, reshares).is_empty());
    // receive never extracts the product or advances the body site cursor.
    assert!(bodies.iter().all(|body| !body.complete()));
}

fn deliver_body_round(bodies: &mut [Invocation; 3], frames: Vec<BodyFrame>) -> Vec<BodyFrame> {
    let mut next = Vec::new();
    for (from, to, raw) in frames {
        next.extend(
            bodies[to as usize]
                .receive(&raw, from)
                .unwrap()
                .into_iter()
                .map(|(recipient, raw)| (to, recipient, raw.as_bytes().to_vec())),
        );
    }
    next
}

#[test]
fn compiled_binary_late_wrong_context_duplicate_and_previous_product_replay_retire() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for attack in 0..3 {
                let program = two_product_fixture(219);
                let compiled =
                    Compiled::new(program.clone(), WeightMode::Public, 1, program.nodes.len())
                        .unwrap();
                let clear = BTreeMap::from([("x".into(), vec![ONE; 3])]);
                let mut bodies =
                    workers(program, &clear).map(|worker| compiled.clone().begin(worker).unwrap());
                let first = advance_product(&mut bodies);
                let replay = first[0].clone();
                let mut pending = deliver_body_round(&mut bodies, first);
                let (a, _) = assert_product_open_transcript(&pending);
                let (from, to, bad) = if attack == 1 {
                    // One genuine masked opening is buffered, but no correction
                    // has arrived. Repeating that same inbox slot must retire.
                    let frame = take_body_frame(&mut pending, a, puma::MessagePhase::MaskedInput);
                    assert!(deliver_body_round(&mut bodies, vec![frame.clone()]).is_empty());
                    frame
                } else {
                    // Finish first product, then enter second with the same live
                    // runtime/cursor. No generic round-count/drain assumption.
                    finish_product_open(&mut bodies, pending);
                    let mut second = advance_product(&mut bodies);
                    assert_eq!((second[0].0, second[0].1), (replay.0, replay.1));
                    assert_ne!(&second[0].2[4..36], &replay.2[4..36]);
                    if attack == 2 {
                        // Previously accepted first-product rotation is invalid
                        // even at the same directed phase in the second product.
                        replay
                    } else {
                        // Real well-formed frame from a different public graph
                        // context at the SAME phase, after a complete product.
                        // Another party also accepts its second rotation first.
                        // Rotation routes do not depend on the random pivot;
                        // foreign open/correction routes need not match ours.
                        // Independent fresh shares are NOT a parity comparison.
                        let progress = second.remove(1);
                        let _progress_frames = deliver_body_round(&mut bodies, vec![progress]);
                        let foreign = two_product_fixture(218);
                        let plan = Compiled::new(
                            foreign.clone(),
                            WeightMode::Public,
                            1,
                            foreign.nodes.len(),
                        )
                        .unwrap();
                        let mut foreign = workers(foreign, &clear)
                            .map(|worker| plan.clone().begin(worker).unwrap());
                        let foreign_first = advance_product(&mut foreign);
                        let foreign_open = deliver_body_round(&mut foreign, foreign_first);
                        finish_product_open(&mut foreign, foreign_open);
                        let foreign_second = advance_product(&mut foreign);
                        let (sender, recipient, expected) = &second[0];
                        let frame = foreign_second
                            .into_iter()
                            .find(|(a, b, _)| a == sender && b == recipient)
                            .unwrap();
                        assert_eq!(frame.2[38], expected[38]);
                        assert_ne!(&frame.2[4..36], &expected[4..36]);
                        frame
                    }
                };
                let body = &mut bodies[to as usize];
                assert!(
                    matches!(body.receive(&bad, from), Err(Error::Binding)),
                    "attack {attack}"
                );
                assert!(!body.complete());
                assert!(matches!(body.advance(), Err(Error::Retired)));
                assert!(matches!(body.receive(&bad, from), Err(Error::Retired)));
                assert!(matches!(body.advance(), Err(Error::Retired)));
                let body = bodies.into_iter().nth(to as usize).unwrap();
                assert!(matches!(body.finish(), Err(Error::Retired)));
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Globally drain ordinary frames before asking any original runtime to advance.
// Reached is local: never enter a body merely because one role reported it.
fn reach_boundary(
    workers: &mut [Worker; 3],
    target: usize,
    compiled: Option<&Compiled>,
) -> Vec<BodyFrame> {
    let mut queue = Vec::<BodyFrame>::new();
    let mut transcript = Vec::new();
    for _ in 0..100_000 {
        if queue.is_empty() {
            let mut reached = 0;
            for worker in workers.iter_mut() {
                let from = worker.party();
                let progress = match compiled {
                    Some(compiled) => compiled.advance_to_start(worker),
                    None => worker.advance_before(target),
                }
                .unwrap();
                match progress {
                    BoundaryProgress::Reached => reached += 1,
                    BoundaryProgress::Frames(frames) => queue.extend(
                        frames
                            .into_iter()
                            .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
                    ),
                }
            }
            if reached == 3 {
                assert!(queue.is_empty());
                for worker in workers.iter_mut() {
                    let state = restored_state(worker);
                    assert_eq!(state.0, target);
                    assert_eq!(state.2, 0);
                    assert!(state.3 && state.4);
                    // Same boundary is idempotent while idle, without PRSS work.
                    let before = boundary_snapshot(worker);
                    assert!(before.shares[target..].iter().all(Option::is_none));
                    assert!(matches!(
                        worker.advance_before(target).unwrap(),
                        BoundaryProgress::Reached
                    ));
                    assert_eq!(boundary_snapshot(worker), before);
                }
                return transcript;
            }
        } else {
            for (from, to, raw) in std::mem::take(&mut queue) {
                transcript.push((from, to, raw.clone()));
                queue.extend(
                    workers[to as usize]
                        .receive(&raw, from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, raw)| (to, next, raw.as_bytes().to_vec())),
                );
            }
        }
    }
    panic!("prefix failed to reach globally drained boundary");
}

// Prefix classes exercise local retirement, ordinary product, Tensor, and a
// 128+1 TensorLoop. All body/suffix products multiply by exact Q18 one.
fn midgraph_fixture(kind: usize, separated: bool) -> (Arc<Program>, [(usize, usize); 2]) {
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    let lanes = if kind == 3 { 129 } else { 3 };
    let bounds = Interval::new(-ONE, ONE).unwrap();
    let x = b.push(Code::Input("x".into()), lanes, bounds).unwrap();
    let y = b
        .push(Code::Input("y".into()), 3, Interval::new(ONE, ONE).unwrap())
        .unwrap();
    let prefix = match kind {
        0 => b.affine(x, None, affine(1, 0, 0)).unwrap(),
        1 => b.product(x, y, None, true).unwrap(),
        2 => b
            .tensor(x, tensor::Program::negative(lanes, bounds).unwrap())
            .unwrap(),
        3 => b
            .tensor_loop(LoopInput::Slice(x), lanes, |n| {
                tensor::Program::negative(n, bounds)
            })
            .unwrap(),
        _ => unreachable!(),
    };
    let left: Words = (0..3).map(|i| (prefix, i)).collect();
    let right: Words = (0..3).map(|i| (y, i)).collect();
    let start = b.nodes.len();
    let first = b.binary(&left, &right, true).unwrap();
    let end = b.nodes.len();
    let next = if separated {
        let owner = b.gather(&first).unwrap();
        let owner = b.affine(owner, None, affine(1, 0, 0)).unwrap();
        (0..3).map(|i| (owner, i)).collect()
    } else {
        first.clone()
    };
    let second_start = b.nodes.len();
    let second = b.binary(&next, &right, true).unwrap();
    let second_end = b.nodes.len();
    let suffix = b.binary(&second, &right, true).unwrap();
    // Preserve complete prefix owner (including TensorLoop tail), a body gather,
    // external inputs, and first result across both seams.
    let outputs = suffix
        .iter()
        .chain(first.iter())
        .chain((0..lanes).map(|i| (prefix, i)))
        .chain((0..3).map(|i| (start, i)))
        .chain([(x, lanes - 1), (y, 0)])
        .collect();
    (
        finish_fixture(b, 2, outputs),
        [(start, end), (second_start, second_end)],
    )
}

fn midgraph_clear(kind: usize) -> BTreeMap<String, Vec<i64>> {
    let lanes = if kind == 3 { 129 } else { 3 };
    BTreeMap::from([
        (
            "x".into(),
            (0..lanes).map(|i| (i as i64 % 3 - 1) * ONE).collect(),
        ),
        ("y".into(), vec![ONE; 3]),
    ])
}

#[test]
fn compiled_midgraph_prefix_body_suffix_and_adjacent_or_separate_intervals() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for kind in 0..4 {
                for separated in [false, true] {
                    let (program, spans) = midgraph_fixture(kind, separated);
                    let clear = midgraph_clear(kind);
                    let prefix: Vec<u64> = clear["x"]
                        .iter()
                        .map(|&x| {
                            if kind >= 2 {
                                u64::from(x < 0)
                            } else {
                                x as u64
                            }
                        })
                        .collect();
                    let expected: Vec<_> = prefix[..3]
                        .iter()
                        .copied()
                        .chain(prefix[..3].iter().copied())
                        .chain(prefix.iter().copied())
                        .chain(prefix[..3].iter().copied())
                        .chain([*clear["x"].last().unwrap() as u64, ONE as u64])
                        .collect();
                    assert_eq!(execute(workers(program.clone(), &clear)), expected);
                    let mut ordinary = workers(program.clone(), &clear);
                    let mut resumed = workers(program.clone(), &clear);
                    for (start, end) in spans {
                        let compiled =
                            Compiled::new(program.clone(), WeightMode::Public, start, end).unwrap();
                        assert!(compiled.admitted_bytes() <= MAX_PROGRAM_BYTES);
                        reach_boundary(&mut resumed, start, Some(&compiled));
                        // Neither target gather nor any later body owner exists.
                        for worker in &resumed {
                            assert!(restored_state(worker).5[start..].iter().all(|&v| !v));
                        }
                        resumed = finish_body(
                            resumed.map(|worker| compiled.clone().begin(worker).unwrap()),
                        );
                        reach_boundary(&mut ordinary, end, None);
                        for (body, original) in resumed.iter().zip(&ordinary) {
                            assert_eq!(restored_state(body), restored_state(original));
                        }
                    }
                    assert_eq!(execute(resumed), expected);
                    assert_eq!(execute(ordinary), expected);
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn bounded_boundary_stops_before_unavailable_source_without_executing_it() {
    let mut b = Builder::default();
    let input = b
        .push(Code::Input("x".into()), 1, Interval::new(0, ONE).unwrap())
        .unwrap();
    let local = b.affine(input, None, affine(1, 0, 0)).unwrap();
    let source = b
        .push(
            Code::PublicInput {
                key: "unavailable".into(),
                digest: [17; 32],
                row_l1: None,
                row_squared_norm: None,
                row_l1_squared_sum: None,
            },
            1,
            Interval::new(0, ONE).unwrap(),
        )
        .unwrap();
    let target = b.nodes.len();
    let read = b.gather(&[(source, 0)].into_iter().collect()).unwrap();
    let program = finish_fixture(b, 1, vec![(local, 0), (read, 0)]);
    // Negative execution sentinel, not a valid source-admission fixture: late
    // public declaration has no installed file. Executing target must fail.
    let clear = BTreeMap::from([("x".into(), vec![ONE])]);
    let mut roles = workers(program, &clear);
    reach_boundary(&mut roles, target, None);
    for role in &roles {
        assert!(!restored_state(role).5[target]);
    }
    assert!(matches!(roles[0].advance(), Err(Error::Binding)));
}

#[test]
fn bounded_boundary_invalid_requests_cancel_and_release_original_owners() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(invalid_boundary_requests)
        .unwrap()
        .join()
        .unwrap();
}

fn invalid_boundary_requests() {
    for case in 0..4 {
        let (program, spans) = midgraph_fixture(1, false);
        let compiled =
            Compiled::new(program.clone(), WeightMode::Public, spans[0].0, spans[0].1).unwrap();
        let clear = midgraph_clear(1);
        let mut roles = workers(program.clone(), &clear);
        match case {
            0 => {
                reach_boundary(&mut roles, spans[0].0, Some(&compiled));
                assert!(matches!(roles[0].advance_before(0), Err(Error::Bounds)));
            }
            1 => assert!(matches!(
                roles[0].advance_before(program.nodes.len()),
                Err(Error::Bounds)
            )),
            2 => {
                // Input declarations retire, then ordinary product becomes active.
                assert!(!roles[0].advance().unwrap().is_empty());
                assert!(matches!(roles[0].test_boundary_state(), Err(Error::Phase)));
                assert!(!roles[0].retired()); // Read-only diagnostic rejection.
                assert!(matches!(roles[0].advance_before(2), Err(Error::Phase)));
            }
            3 => {
                let (foreign, _) = midgraph_fixture(1, false);
                let [mut worker, _, _] = workers(foreign, &clear);
                assert!(matches!(
                    compiled.advance_to_start(&mut worker),
                    Err(Error::Binding)
                ));
                assert!(matches!(worker.advance(), Err(Error::Retired)));
                roles[0].cancel();
            }
            _ => unreachable!(),
        }
        assert!(matches!(roles[0].advance(), Err(Error::Retired)));
        assert!(matches!(
            roles[0].test_boundary_state(),
            Err(Error::Retired)
        ));
        assert!(matches!(
            roles[0].advance_before(spans[0].0),
            Err(Error::Retired)
        ));
        drop(roles);
        assert_eq!(Arc::strong_count(&program), 2); // Caller + compiled, no worker leak.
    }
}

#[test]
fn compiled_midgraph_sticky_prefix_rejection_survives_body_and_later_safe_check() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for rejected in [false, true] {
                let mut b = Builder {
                    public_weights: true,
                    checked_bound: Some(ONE / 2),
                    ..Builder::default()
                };
                let x = b
                    .push(
                        Code::Input("x".into()),
                        3,
                        Interval::new(-ONE, ONE).unwrap(),
                    )
                    .unwrap();
                let y = b
                    .push(Code::Input("y".into()), 3, Interval::new(ONE, ONE).unwrap())
                    .unwrap();
                let words = (0..3).map(|i| (x, i)).collect();
                let safe = b.checked_view(&words).unwrap();
                let valid_before = b.validity.unwrap();
                let start = b.nodes.len();
                let right = (0..3).map(|i| (y, i)).collect();
                let body = b.binary(&safe, &right, true).unwrap();
                let end = b.nodes.len();
                // Force a second check with a wider PUBLIC incoming envelope;
                // runtime safe values pass, but sticky prefix failure must remain.
                let gathered = b.gather(&body).unwrap();
                let widened = b
                    .push(
                        Code::Gather((0..3).map(|i| (gathered, i)).collect()),
                        3,
                        Interval::new(-ONE, ONE).unwrap(),
                    )
                    .unwrap();
                let checked = b
                    .checked_view(&(0..3).map(|i| (widened, i)).collect())
                    .unwrap();
                let valid = b.validity.unwrap();
                let values = b.gather(&checked).unwrap();
                let flags = b
                    .gather(&std::iter::repeat_n((valid, 0), 3).collect())
                    .unwrap();
                let masked = b.product(values, flags, None, false).unwrap();
                let program = finish_fixture(
                    b,
                    2,
                    vec![
                        (masked, 0),
                        (masked, 1),
                        (masked, 2),
                        (valid, 0),
                        (valid_before, 0),
                    ],
                );
                let input = if rejected { ONE } else { ONE / 2 };
                let clear = BTreeMap::from([
                    ("x".into(), vec![input, 0, -ONE / 2]),
                    ("y".into(), vec![ONE; 3]),
                ]);
                let expected = if rejected {
                    vec![0; 5]
                } else {
                    vec![(ONE / 2) as u64, 0, (-ONE / 2) as u64, 1, 1]
                };
                assert_eq!(execute(workers(program.clone(), &clear)), expected);
                let compiled =
                    Compiled::new(program.clone(), WeightMode::Public, start, end).unwrap();
                let mut roles = workers(program.clone(), &clear);
                reach_boundary(&mut roles, start, Some(&compiled));
                for role in &roles {
                    assert!(restored_state(role).5[valid_before]);
                }
                let resumed = finish_body(roles.map(|role| compiled.clone().begin(role).unwrap()));
                for role in &resumed {
                    assert!(restored_state(role).5[valid_before]);
                }
                assert_eq!(execute(resumed), expected);
                // Also compare sticky success/failure under identical PUBLIC
                // deterministic setup, with independent ordinary/body routers.
                let (expected_wire, expected_shares, expected_state) =
                    trace_ordinary_finish(deterministic_workers(program.clone(), &clear));
                let mut reference = deterministic_workers(program.clone(), &clear);
                let mut roles = deterministic_workers(program, &clear);
                let mut wire = reach_boundary(&mut roles, start, Some(&compiled));
                reach_boundary(&mut reference, start, None);
                assert_boundary_parity(&roles, &reference);
                let (body_wire, resumed) =
                    trace_body_finish(roles.map(|role| compiled.clone().begin(role).unwrap()));
                wire.extend(body_wire);
                reach_boundary(&mut reference, end, None);
                assert_boundary_parity(&resumed, &reference);
                let (suffix_wire, shares, state) = trace_ordinary_finish(resumed);
                wire.extend(suffix_wire);
                assert_eq!(wire, expected_wire, "sticky rejected={rejected}");
                assert_eq!(shares, expected_shares, "sticky rejected={rejected}");
                assert_eq!(state, expected_state, "sticky rejected={rejected}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn bounded_boundary_pending_prefix_inbox_and_midgraph_drop_cancel() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for handoff in [false, true] {
                let (program, spans) = midgraph_fixture(1, false);
                let compiled =
                    Compiled::new(program.clone(), WeightMode::Public, spans[0].0, spans[0].1)
                        .unwrap();
                let mut roles = workers(program.clone(), &midgraph_clear(1));
                let mut rotations = Vec::new();
                for role in &mut roles {
                    let from = role.party();
                    let BoundaryProgress::Frames(frames) = compiled.advance_to_start(role).unwrap()
                    else {
                        panic!("product prefix must emit rotations before boundary");
                    };
                    rotations.extend(
                        frames
                            .into_iter()
                            .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
                    );
                }
                let mut openings = Vec::new();
                for (from, to, raw) in rotations {
                    openings.extend(
                        roles[to as usize]
                            .receive(&raw, from)
                            .unwrap()
                            .into_iter()
                            .map(|(next, raw)| (to, next, raw.as_bytes().to_vec())),
                    );
                }
                let (from, to, raw) = openings
                    .into_iter()
                    .find(|(from, to, raw)| {
                        puma::Message::decode(raw, *from, *to)
                            .unwrap()
                            .header()
                            .phase
                            == puma::MessagePhase::MaskedInput
                    })
                    .unwrap();
                assert!(roles[to as usize].receive(&raw, from).unwrap().is_empty());
                assert!(!restored_state(&roles[to as usize]).3);
                assert!(matches!(
                    roles[to as usize].test_boundary_state(),
                    Err(Error::Phase)
                ));
                assert!(!roles[to as usize].retired());
                if handoff {
                    let role = roles.into_iter().nth(to as usize).unwrap();
                    assert!(matches!(compiled.clone().begin(role), Err(Error::Binding)));
                } else {
                    assert!(matches!(
                        compiled.advance_to_start(&mut roles[to as usize]),
                        Err(Error::Phase)
                    ));
                    assert!(matches!(roles[to as usize].advance(), Err(Error::Retired)));
                    drop(roles);
                }
                assert_eq!(Arc::strong_count(&program), 2);
            }
            for cancel in [false, true] {
                let (program, spans) = midgraph_fixture(1, false);
                let compiled =
                    Compiled::new(program.clone(), WeightMode::Public, spans[0].0, spans[0].1)
                        .unwrap();
                let mut roles = workers(program.clone(), &midgraph_clear(1));
                reach_boundary(&mut roles, spans[0].0, Some(&compiled));
                let [role, peer_one, peer_two] = roles;
                // Ignored array fields otherwise stay in the partially moved
                // array until scope exit, retaining their original Program Arcs.
                drop((peer_one, peer_two));
                let mut body = compiled.clone().begin(role).unwrap();
                assert!(!body.advance().unwrap().is_empty());
                if cancel {
                    body.cancel();
                    assert!(matches!(body.advance(), Err(Error::Retired)));
                    assert!(matches!(body.finish(), Err(Error::Retired)));
                } else {
                    drop(body);
                }
                assert_eq!(Arc::strong_count(&program), 2);
                assert_eq!(Arc::strong_count(&compiled), 1);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_midgraph_preflight_keeps_live_prefix_payload_in_original_cap() {
    for (lanes, accepted) in [(MAX_VALUES / 4, true), (MAX_VALUES, false)] {
        let mut b = Builder {
            public_weights: true,
            ..Builder::default()
        };
        let x = b
            .push(
                Code::Input("x".into()),
                lanes,
                Interval::new(0, ONE).unwrap(),
            )
            .unwrap();
        let prefix = b.affine(x, None, affine(1, 0, 0)).unwrap();
        let start = b.nodes.len();
        let words = [(prefix, 0)].into_iter().collect();
        let result = b.binary(&words, &words, false).unwrap();
        let end = b.nodes.len();
        let program = finish_fixture(
            b,
            1,
            vec![(x, 0), (prefix, lanes - 1), result.iter().next().unwrap()],
        );
        assert!(program.payload_bytes() < MAX_PROGRAM_BYTES);
        if !accepted {
            // Two repeated body inputs alone still fit. The original input
            // and live prefix owner must coexist with both copies: their real
            // Builder ledger, not an invented payload override, crosses the cap.
            let repeated_input_bytes = 2 * lanes * 16;
            assert!(repeated_input_bytes < MAX_PROGRAM_BYTES);
            assert!(program.payload_bytes() + repeated_input_bytes >= MAX_PROGRAM_BYTES);
        }
        let before = constructor_entries();
        let result = Compiled::new(program, WeightMode::Public, start, end);
        if accepted {
            assert!(result.unwrap().admitted_bytes() <= MAX_PROGRAM_BYTES);
            assert_eq!(constructor_entries(), before + 1);
        } else {
            assert!(matches!(result, Err(Error::Bounds)));
            assert_eq!(constructor_entries(), before);
        }
    }
}

#[test]
fn compiled_midgraph_body_rotation_replay_retires_ordinary_suffix() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, spans) = midgraph_fixture(1, false);
            let compiled =
                Compiled::new(program.clone(), WeightMode::Public, spans[0].0, spans[1].1).unwrap();
            let mut roles = workers(program, &midgraph_clear(1));
            reach_boundary(&mut roles, spans[0].0, Some(&compiled));
            let mut bodies = roles.map(|role| compiled.clone().begin(role).unwrap());
            let first = advance_product(&mut bodies);
            let (from, to, replay) = first[0].clone();
            let openings = deliver_body_round(&mut bodies, first);
            finish_product_open(&mut bodies, openings);
            let mut resumed = finish_body(bodies);
            for role in &mut resumed {
                assert!(!role.advance().unwrap().is_empty());
            }
            let role = &mut resumed[to as usize];
            assert!(matches!(role.receive(&replay, from), Err(Error::Binding)));
            assert!(matches!(role.advance(), Err(Error::Retired)));
            assert!(matches!(role.receive(&replay, from), Err(Error::Retired)));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compiled_midgraph_prefix_rotation_replay_retires_body() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, spans) = midgraph_fixture(1, false);
            let compiled =
                Compiled::new(program.clone(), WeightMode::Public, spans[0].0, spans[0].1).unwrap();
            let mut roles = workers(program, &midgraph_clear(1));
            let prefix = reach_boundary(&mut roles, spans[0].0, Some(&compiled));
            let (from, to, replay) = prefix
                .into_iter()
                .find(|(from, to, raw)| {
                    puma::Message::decode(raw, *from, *to)
                        .unwrap()
                        .header()
                        .phase
                        == puma::MessagePhase::Multiply
                })
                .unwrap();
            let mut bodies = roles.map(|worker| compiled.clone().begin(worker).unwrap());
            advance_product(&mut bodies);
            let body = &mut bodies[to as usize];
            assert!(matches!(body.receive(&replay, from), Err(Error::Binding)));
            assert!(matches!(body.advance(), Err(Error::Retired)));
            assert!(matches!(body.receive(&replay, from), Err(Error::Retired)));
            let body = bodies.into_iter().nth(to as usize).unwrap();
            assert!(matches!(body.finish(), Err(Error::Retired)));
        })
        .unwrap()
        .join()
        .unwrap();
}

// PUBLIC test keys only. Each call creates fresh consuming runtime owners; equal
// context bindings are intentional. Never mix these graphs' separate routers.
fn deterministic_workers(program: Arc<Program>, clear: &BTreeMap<String, Vec<i64>>) -> [Worker; 3] {
    let context = puma::Context::new([42; 32], program.digest(), 0).unwrap();
    let runtimes = puma::prss::insecure_test_support::fresh_compound_parties(
        context,
        puma::prss::PrssLimits::default(),
    )
    .unwrap();
    let mut roles =
        runtimes.map(|runtime| Worker::new(program.clone(), runtime, [42; 32]).unwrap());
    // Same ordinary input splitting as tests::workers; no masked table oracle.
    for (key, n) in program.inputs() {
        let first: Vec<_> = (0..n)
            .map(|i| 0xc751f00d12345678u64.wrapping_add(i as u64 * 17))
            .collect();
        let second: Vec<_> = (0..n)
            .map(|i| 0x254277811928f93du64.wrapping_add(i as u64 * 311))
            .collect();
        let third: Vec<_> = clear[key]
            .iter()
            .zip(first.iter().zip(&second))
            .map(|(x, (a, b))| (*x as u64).wrapping_sub(*a).wrapping_sub(*b))
            .collect();
        let shares = [first, second, third];
        for (i, role) in roles.iter_mut().enumerate() {
            role.import(key, &shares[i], &shares[(i + 1) % 3]).unwrap();
        }
    }
    roles
}

// Only borrowed local components are copied, into zeroizing test owners. Never
// copy or reset the consuming runtime or its source schedule.
type BoundarySharePair = (zeroize::Zeroizing<Vec<u64>>, zeroize::Zeroizing<Vec<u64>>);

#[derive(Debug, PartialEq, Eq)]
struct BoundarySnapshot {
    step: usize,
    cursors: puma::prss::Cursors,
    shares: Vec<Option<BoundarySharePair>>,
}

fn boundary_snapshot(worker: &Worker) -> BoundarySnapshot {
    let (step, cursors, shares) = worker.test_boundary_state().unwrap();
    BoundarySnapshot {
        step,
        cursors,
        shares: shares
            .map(|value| {
                value.map(|(first, second)| {
                    (
                        zeroize::Zeroizing::new(first.to_vec()),
                        zeroize::Zeroizing::new(second.to_vec()),
                    )
                })
            })
            .collect(),
    }
}

fn assert_boundary_parity(actual: &[Worker; 3], expected: &[Worker; 3]) {
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.party(), expected.party());
        assert_eq!(boundary_snapshot(actual), boundary_snapshot(expected));
    }
}

// P1 source/regression tranche only: actual range guard + guarded SiLU, not
// projection/product/residual/next-RMS closure or source-provenance qualification.
struct NativeActivationFixture {
    program: Arc<Program>,
    checked: usize,
    sticky: usize,
    activation_start: usize,
    activation: usize,
}

fn native_activation_fixture(cap: i64) -> NativeActivationFixture {
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    // Both imports must precede every consumer. Broad public metadata forces
    // real numeric guards, even when the realized activation lanes both pass.
    let prefix = b
        .push(Code::Input("p".into()), 1, Interval::new(0, 1).unwrap())
        .unwrap();
    let x = b
        .push(
            Code::Input("x".into()),
            2,
            Interval::new(-10 * ONE, 10 * ONE).unwrap(),
        )
        .unwrap();
    b.checked_bound = Some(0);
    b.checked_view(&[(prefix, 0)].into_iter().collect()).unwrap();
    b.checked_bound = Some(cap);
    let range_start = b.nodes.len();
    let safe = b
        .checked_view(&[(x, 0), (x, 1)].into_iter().collect())
        .unwrap();
    let checked = range_start + 1; // Input gather, then two-output checked owner.
    assert!(matches!(&b.nodes[checked].code, Code::CheckedRange { .. }));
    assert!(matches!(&b.nodes[checked + 1].code, Code::Gather(_)));
    assert_eq!(b.nodes[checked].lanes, 4);
    let sticky = b.validity.unwrap();
    let activation_start = b.nodes.len();
    let input = b.gather(&safe).unwrap();
    let bounds = b.nodes[input].bounds;
    let activation = b
        .tensor_loop(LoopInput::Slice(input), 2, |n| {
            tensor::Program::activation_guarded(tensor::Activation::Silu, n, bounds)
        })
        .expect("all eager polynomial intermediates must be admitted");
    // Only the ordinary final product may apply request-wide sticky masking.
    let flags = b
        .gather(&[(sticky, 0), (sticky, 0)].into_iter().collect())
        .unwrap();
    let masked = b.product(activation, flags, None, false).unwrap();
    NativeActivationFixture {
        program: finish_fixture(b, 2, vec![(masked, 0), (masked, 1), (sticky, 0)]),
        checked,
        sticky,
        activation_start,
        activation,
    }
}

fn assert_native_snapshot_adjacency(state: &[BoundarySnapshot; 3]) {
    for party in 0..3 {
        let next = (party + 1) % 3;
        assert_eq!(state[party].step, state[next].step);
        assert_eq!(state[party].shares.len(), state[next].shares.len());
        for (owner, (local, peer)) in state[party]
            .shares
            .iter()
            .zip(&state[next].shares)
            .enumerate()
        {
            match (local, peer) {
                (Some((first, second)), Some((peer_first, _))) => {
                    assert_eq!(first.len(), second.len(), "owner {owner}");
                    assert_eq!(second, peer_first, "owner {owner}, party {party}");
                }
                (None, None) => {}
                _ => panic!("replicated owner presence differs: {owner}"),
            }
        }
    }
}

fn native_snapshot_owner(state: &[BoundarySnapshot; 3], owner: usize) -> Vec<u64> {
    // Validate every retained replicated component before reconstructing any.
    assert_native_snapshot_adjacency(state);
    let components = state
        .each_ref()
        .map(|party| &party.shares[owner].as_ref().unwrap().0);
    (0..components[0].len())
        .map(|lane| {
            components[0][lane]
                .wrapping_add(components[1][lane])
                .wrapping_add(components[2][lane])
        })
        .collect()
}

fn observe_native_activation(
    fixture: NativeActivationFixture,
    p: i64,
    checked: [u64; 4],
    sticky: u64,
    activation: [u64; 2],
    final_output: [u64; 3],
) -> Vec<u64> {
    let clear = BTreeMap::from([
        ("p".into(), vec![p]),
        ("x".into(), vec![-9 * ONE, 5 * ONE]),
    ]);
    let mut roles = deterministic_workers(fixture.program.clone(), &clear);
    reach_boundary(&mut roles, fixture.checked + 1, None);
    let state = roles.each_ref().map(boundary_snapshot);
    // CheckedRange stores [safe lanes, lane-local validity], before either
    // output gather runs. These are not the sticky request-wide predicates.
    assert_eq!(native_snapshot_owner(&state, fixture.checked), checked);
    reach_boundary(&mut roles, fixture.activation_start, None);
    let state = roles.each_ref().map(boundary_snapshot);
    assert_eq!(native_snapshot_owner(&state, fixture.sticky), vec![sticky]);
    reach_boundary(&mut roles, fixture.activation + 1, None);
    let state = roles.each_ref().map(boundary_snapshot);
    let realized = native_snapshot_owner(&state, fixture.activation);
    assert_eq!(realized, activation);
    // The ordinary finish driver drains transport, then captures zeroizing
    // replicated owners before finish discloses only first components.
    let (_, shares, state) = trace_ordinary_finish(roles);
    assert_native_snapshot_adjacency(&state);
    for (slot, &(owner, lane)) in fixture.program.outputs.iter().enumerate() {
        for party in 0..3 {
            assert_eq!(
                shares[party][slot],
                state[party].shares[owner].as_ref().unwrap().0[lane]
            );
        }
        assert_eq!(native_snapshot_owner(&state, owner)[lane], final_output[slot]);
    }
    realized
}

#[test]
fn native_valid_activation_lanes_survive_prior_sticky_false() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            assert_eq!(ONE, 262144);
            for p in [0, 1] {
                let sticky = (1 - p) as u64;
                // -9Q is below the -8Q zero-tail pivot; 5Q is above the
                // 4Q identity pivot. Neither exact result depends on a tape.
                observe_native_activation(
                    native_activation_fixture(9 * ONE),
                    p,
                    [(-9 * ONE) as u64, (5 * ONE) as u64, 1, 1],
                    sticky,
                    [0, (5 * ONE) as u64],
                    [0, (5 * ONE) as u64 * sticky, sticky],
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_single_lane_fallback_silu_energy_covers_realized_chain() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            assert_eq!(ONE, 262144);
            // Independent fixture-only Q36 envelopes, not RowEnergyWorkspace:
            // unchanged -9Q selects zero; 5Q selects identity. At fallback zero,
            // all monomial products vanish, leaving high-polynomial constant
            // 2229 exactly, with no stochastic carry at any zero product.
            let e_success = (5 * ONE as u128).pow(2);
            let e_fallback = e_success + 2229u128.pow(2);
            let all_path_b = e_fallback;
            assert!(e_fallback > e_success);
            for p in [0, 1] {
                let unchanged = observe_native_activation(
                    native_activation_fixture(9 * ONE),
                    p,
                    [(-9 * ONE) as u64, (5 * ONE) as u64, 1, 1],
                    (1 - p) as u64,
                    [0, (5 * ONE) as u64],
                    [0, (5 * ONE) as u64 * (1 - p) as u64, (1 - p) as u64],
                );
                let fallback = observe_native_activation(
                    native_activation_fixture(5 * ONE),
                    p,
                    [0, (5 * ONE) as u64, 0, 1],
                    0,
                    [2229, (5 * ONE) as u64],
                    [0, 0, 0],
                );
                let energy = |row: &[u64]| {
                    row.iter()
                        .map(|&x| (x as i64 as i128).pow(2) as u128)
                        .sum::<u128>()
                };
                assert_eq!(energy(&unchanged), e_success);
                assert_eq!(energy(&fallback), e_fallback);
                assert!(energy(&unchanged) <= all_path_b);
                assert!(energy(&fallback) <= all_path_b);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Synthetic native components only. No import/compiler provenance, trained-fit
// claim, RMS output, or production energy certificate follows from this fixture.
struct NativeComponentChain {
    program: Arc<Program>,
    imports: [usize; 6],
    prefix_sticky: usize,
    gate: usize,
    up: usize,
    checked_gate: usize,
    gate_sticky: usize,
    activation_start: usize,
    activation: usize,
    mixed: usize,
    down: usize,
    biased: usize,
    residual: usize,
    checked_rms: usize,
    rms_input: usize,
    sticky: usize,
}

fn native_component_chain(cap: i64, bias: bool) -> NativeComponentChain {
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    let declarations = [
        ("p", 1, 0, 1),
        ("x", 2, 0, ONE),
        ("wg", 4, -9 * ONE, 5 * ONE),
        ("wu", 4, -ONE, ONE),
        ("wd", 4, -ONE, ONE / 2),
        ("bias", 2, -11, 7),
    ];
    let imports = declarations.map(|(key, lanes, lo, hi)| {
        b.push(Code::Input(key.into()), lanes, Interval::new(lo, hi).unwrap())
            .unwrap()
    });
    let [p, x, wg, wu, wd, bias_owner] = imports;
    // Keep even the unused bias import live through the import snapshot. This
    // ordinary gather does not insert an affine bias in the bias-absent case.
    let bias_owner = b
        .gather(&(0..2).map(|i| (bias_owner, i)).collect())
        .unwrap();
    b.checked_bound = Some(0);
    b.checked_view(&[(p, 0)].into_iter().collect()).unwrap();
    let prefix_sticky = b.validity.unwrap();
    let gate = b
        .product(x, wg, Some(MatrixShape::new(1, 2, 2).unwrap()), true)
        .unwrap();
    let up = b
        .product(x, wu, Some(MatrixShape::new(1, 2, 2).unwrap()), true)
        .unwrap();
    b.checked_bound = Some(cap);
    let safe = b
        .checked_view(&(0..2).map(|i| (gate, i)).collect())
        .unwrap();
    // Follow returned view -> safe gather -> CheckedRange owner, never assume
    // an offset in the lowering's emitted node sequence.
    let safe_owner = safe.iter().next().unwrap().0;
    let checked_gate = match &b.nodes[safe_owner].code {
        Code::Gather(words) => words.iter().next().unwrap().0,
        _ => panic!("gate guard did not return its safe gather"),
    };
    assert!(matches!(&b.nodes[checked_gate].code, Code::CheckedRange { .. }));
    let gate_sticky = b.validity.unwrap();
    let activation_start = b.nodes.len();
    let input = b.gather(&safe).unwrap();
    let bounds = b.nodes[input].bounds;
    let activation = b
        .tensor_loop(LoopInput::Slice(input), 2, |n| {
            tensor::Program::activation_guarded(tensor::Activation::Silu, n, bounds)
        })
        .expect("eager guarded SiLU intermediates must be admitted");
    let mixed_words = b
        .binary(
            &(0..2).map(|i| (activation, i)).collect(),
            &(0..2).map(|i| (up, i)).collect(),
            true,
        )
        .unwrap();
    let mixed = mixed_words.iter().next().unwrap().0;
    let down_input = b.gather(&mixed_words).unwrap();
    let down = b
        .product(down_input, wd, Some(MatrixShape::new(1, 2, 2).unwrap()), true)
        .unwrap();
    let biased = if bias {
        b.affine(down, Some(bias_owner), affine(1, 1, 0)).unwrap()
    } else {
        down
    };
    let residual_words = b
        .residual(
            &View {
                words: (0..2).map(|i| (x, i)).collect(),
                shape: vec![1, 2],
            },
            &View {
                words: (0..2).map(|i| (biased, i)).collect(),
                shape: vec![1, 2],
            },
        )
        .unwrap();
    let residual = residual_words.iter().next().unwrap().0;
    b.checked_bound = Some(5 * ONE);
    // Same checked_rows -> row gather entry as graph_driver::rms_norm. Stop
    // before normalization; no gamma, reciprocal square root, or RMS output.
    let rms_words = b.checked_rows(&residual_words, 2).unwrap();
    let safe_owner = rms_words.iter().next().unwrap().0;
    let checked_rms = match &b.nodes[safe_owner].code {
        Code::Gather(words) => words.iter().next().unwrap().0,
        _ => panic!("RMS input guard did not return its safe gather"),
    };
    assert!(matches!(&b.nodes[checked_rms].code, Code::CheckedRange { .. }));
    let sticky = b.validity.unwrap();
    let rms_input = b.gather(&rms_words).unwrap();
    let flags = b
        .gather(&[(sticky, 0), (sticky, 0)].into_iter().collect())
        .unwrap();
    let masked = b.product(rms_input, flags, None, false).unwrap();
    NativeComponentChain {
        program: finish_fixture(b, 6, vec![(masked, 0), (masked, 1), (sticky, 0)]),
        imports,
        prefix_sticky,
        gate,
        up,
        checked_gate,
        gate_sticky,
        activation_start,
        activation,
        mixed,
        down,
        biased,
        residual,
        checked_rms,
        rms_input,
        sticky,
    }
}

// Complete stage tuple: gate, up, checked gate, A, M, D, B, R, RMS input.
type NativeChainRows = [[i128; 2]; 9];

fn native_chain_energy(row: [i128; 2]) -> u128 {
    row.into_iter().map(|x| x.pow(2) as u128).sum()
}

fn native_chain_round(z: i128) -> Vec<i128> {
    let q = ONE as i128;
    let f = z.div_euclid(q);
    if z.rem_euclid(q) == 0 {
        vec![f]
    } else {
        vec![f, f + 1]
    }
}

fn native_chain_dot(left: [i128; 2], right: [i128; 4]) -> Vec<[i128; 2]> {
    // Accumulate full signed raw dots before enumerating their legal carries.
    let first = native_chain_round(left[0] * right[0] + left[1] * right[2]);
    let second = native_chain_round(left[0] * right[1] + left[1] * right[3]);
    first
        .into_iter()
        .flat_map(|a| second.iter().map(move |&b| [a, b]))
        .collect()
}

fn native_chain_oracle(fallback: bool, bias: bool) -> Vec<NativeChainRows> {
    let q = ONE as i128;
    let b = i128::from(bias);
    let a = if fallback { 2229 } else { 0 };
    let mut tuples = Vec::new();
    for gate in native_chain_dot([q, q], [-9 * q, 5 * q, 0, 0]) {
        for up in native_chain_dot([q, q], [-q, q, 0, 0]) {
            let checked = [if fallback { 0 } else { gate[0] }, gate[1]];
            // Independent exact branch equations, not a mirrored polynomial:
            // -9Q -> zero tail, 5Q -> identity, fallback 0 -> constant 2229.
            let activation = [a, 5 * q];
            for m0 in native_chain_round(activation[0] * up[0]) {
                for m1 in native_chain_round(activation[1] * up[1]) {
                    let mixed = [m0, m1];
                    for down in native_chain_dot(mixed, [q / 2, 0, 0, -q]) {
                        let t = -down[0];
                        assert!(if fallback {
                            t == 1114 || t == 1115
                        } else {
                            t == 0
                        });
                        let biased = [down[0] + 7 * b, down[1] - 11 * b];
                        let residual = [q + biased[0], q + biased[1]];
                        assert!(residual.iter().all(|x| x.abs() <= 5 * q));
                        let rows = [
                            gate, up, checked, activation, mixed, down,
                            biased, residual, residual,
                        ];
                        let expected_energy = [
                            106 * q * q,
                            2 * q * q,
                            if fallback { 25 * q * q } else { 106 * q * q },
                            25 * q * q + a * a,
                            25 * q * q + a * a,
                            25 * q * q + t * t,
                            (t - 7 * b).pow(2) + (5 * q + 11 * b).pow(2),
                            (q - t + 7 * b).pow(2) + (4 * q + 11 * b).pow(2),
                            (q - t + 7 * b).pow(2) + (4 * q + 11 * b).pow(2),
                        ];
                        assert_eq!(gate, [-9 * q, 5 * q]);
                        assert_eq!(up, [-q, q]);
                        assert_eq!(mixed, [-a, 5 * q]);
                        assert_eq!(down, [-t, -5 * q]);
                        assert_eq!(biased, [-t + 7 * b, -5 * q - 11 * b]);
                        assert_eq!(residual, [q - t + 7 * b, -4 * q - 11 * b]);
                        for (row, energy) in rows.into_iter().zip(expected_energy) {
                            assert_eq!(native_chain_energy(row), energy as u128);
                        }
                        tuples.push(rows);
                    }
                }
            }
        }
    }
    assert_eq!(tuples.len(), if fallback { 2 } else { 1 });
    tuples
}

fn native_chain_observe(roles: &mut [Worker; 3], target: usize, owner: usize) -> Vec<i128> {
    reach_boundary(roles, target, None);
    let state = roles.each_ref().map(boundary_snapshot);
    native_snapshot_owner(&state, owner)
        .into_iter()
        .map(|x| x as i64 as i128)
        .collect()
}

#[test]
fn native_full_component_chain_preserves_fallback_through_rms_input() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            assert_eq!(ONE, 262144);
            for p in [0, 1] {
                for fallback in [false, true] {
                    for bias in [false, true] {
                        // Build both independent oracle sets before runtime.
                        // Common envelopes cover accepted and fallback paths in
                        // either prefix-sticky context, never observed values.
                        let accepted_rows = native_chain_oracle(false, bias);
                        let fallback_rows = native_chain_oracle(true, bias);
                        let envelopes: [u128; 9] = std::array::from_fn(|stage| {
                            accepted_rows
                                .iter()
                                .chain(&fallback_rows)
                                .map(|rows| native_chain_energy(rows[stage]))
                                .max()
                                .unwrap()
                        });
                        let expected = if fallback {
                            &fallback_rows
                        } else {
                            &accepted_rows
                        };
                        let q = ONE as i128;
                        let sticky = if fallback { 0 } else { 1 - p };
                        // Pair every complete variant-specific stage tuple with
                        // its final disclosure before creating any workers.
                        let expected_outcomes: Vec<_> = expected
                            .iter()
                            .map(|rows| {
                                let final_output = if sticky == 1 {
                                    [rows[8][0], rows[8][1], 1]
                                } else {
                                    [0, 0, 0]
                                };
                                (*rows, final_output)
                            })
                            .collect();
                        let chain = native_component_chain(
                            if fallback { 5 * ONE } else { 9 * ONE }, bias,
                        );
                        let clear = BTreeMap::from([
                            ("p".into(), vec![p as i64]),
                            ("x".into(), vec![ONE, ONE]),
                            ("wg".into(), vec![-9 * ONE, 5 * ONE, 0, 0]),
                            ("wu".into(), vec![-ONE, ONE, 0, 0]),
                            ("wd".into(), vec![ONE / 2, 0, 0, -ONE]),
                            ("bias".into(), vec![7, -11]),
                        ]);
                        let mut roles = deterministic_workers(chain.program.clone(), &clear);
                        reach_boundary(&mut roles, 6, None);
                        let state = roles.each_ref().map(boundary_snapshot);
                        for (owner, key) in chain.imports.into_iter()
                            .zip(["p", "x", "wg", "wu", "wd", "bias"])
                        {
                            let imported: Vec<_> = native_snapshot_owner(&state, owner)
                                .into_iter()
                                .map(|x| x as i64)
                                .collect();
                            assert_eq!(imported, clear[key]);
                        }
                        assert_eq!(
                            native_chain_observe(&mut roles, chain.gate, chain.prefix_sticky),
                            vec![1 - p]
                        );
                        let gate = native_chain_observe(
                            &mut roles, chain.gate + 1, chain.gate,
                        );
                        let up = native_chain_observe(&mut roles, chain.up + 1, chain.up);
                        let checked = native_chain_observe(
                            &mut roles, chain.checked_gate + 1, chain.checked_gate,
                        );
                        assert_eq!(checked, vec![
                            if fallback { 0 } else { -9 * q },
                            5 * q, i128::from(!fallback), 1,
                        ]);
                        assert_eq!(
                            native_chain_observe(
                                &mut roles, chain.activation_start, chain.gate_sticky,
                            ),
                            vec![sticky]
                        );
                        let activation = native_chain_observe(
                            &mut roles, chain.activation + 1, chain.activation,
                        );
                        let mixed = native_chain_observe(
                            &mut roles, chain.mixed + 1, chain.mixed,
                        );
                        let down = native_chain_observe(
                            &mut roles, chain.down + 1, chain.down,
                        );
                        let biased = native_chain_observe(
                            &mut roles, chain.biased + 1, chain.biased,
                        );
                        let residual = native_chain_observe(
                            &mut roles, chain.residual + 1, chain.residual,
                        );
                        let rms_checked = native_chain_observe(
                            &mut roles, chain.checked_rms + 1, chain.checked_rms,
                        );
                        assert_eq!(&rms_checked[..2], residual.as_slice());
                        assert_eq!(&rms_checked[2..], &[1, 1]);
                        let rms_input = native_chain_observe(
                            &mut roles, chain.rms_input + 1, chain.rms_input,
                        );
                        assert_eq!(
                            native_chain_observe(
                                &mut roles, chain.rms_input + 1, chain.sticky,
                            ),
                            vec![sticky]
                        );
                        let realized: NativeChainRows = [
                            gate, up, checked[..2].to_vec(), activation, mixed,
                            down, biased, residual, rms_input,
                        ].map(|row| row.try_into().unwrap());
                        assert!(
                            expected.contains(&realized),
                            "complete rounding-correlated tuple"
                        );
                        for (stage, row) in realized.into_iter().enumerate() {
                            assert!(native_chain_energy(row) <= envelopes[stage]);
                        }
                        // Same consuming workers continue through the final mask.
                        let (_, shares, state) = trace_ordinary_finish(roles);
                        assert_native_snapshot_adjacency(&state);
                        assert_eq!(chain.program.outputs.len(), 3);
                        let final_output: [i128; 3] = std::array::from_fn(|slot| {
                            let (owner, lane) = chain.program.outputs[slot];
                            for party in 0..3 {
                                assert_eq!(
                                    shares[party][slot],
                                    state[party].shares[owner].as_ref().unwrap().0[lane]
                                );
                            }
                            native_snapshot_owner(&state, owner)[lane] as i64 as i128
                        });
                        assert!(
                            expected_outcomes.contains(&(realized, final_output)),
                            "complete rounding-correlated tuple and final disclosure"
                        );
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Ordinary baseline uses ONLY default advance, including across every proposed
// seam. Candidate suffix uses this same driver. Record all bytes in delivery
// order, preserving complete outer tensor frames and every direction/phase.
fn trace_ordinary_finish(
    mut roles: [Worker; 3],
) -> (Vec<BodyFrame>, [Vec<u64>; 3], [BoundarySnapshot; 3]) {
    let mut queue = Vec::<BodyFrame>::new();
    let mut transcript = Vec::new();
    for _ in 0..100_000 {
        if queue.is_empty() {
            if roles.iter().all(Worker::complete) {
                let state = roles.each_ref().map(boundary_snapshot);
                let shares = roles.map(|role| role.finish().unwrap().to_vec());
                return (transcript, shares, state);
            }
            for role in &mut roles {
                if !role.complete() {
                    let from = role.party();
                    queue.extend(
                        role.advance()
                            .unwrap()
                            .into_iter()
                            .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
                    );
                }
            }
        } else {
            for (from, to, raw) in std::mem::take(&mut queue) {
                transcript.push((from, to, raw.clone()));
                queue.extend(
                    roles[to as usize]
                        .receive(&raw, from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, raw)| (to, next, raw.as_bytes().to_vec())),
                );
            }
        }
    }
    panic!("ordinary transcript did not finish");
}

fn trace_body_finish(mut bodies: [Invocation; 3]) -> (Vec<BodyFrame>, [Worker; 3]) {
    let mut queue = Vec::<BodyFrame>::new();
    let mut transcript = Vec::new();
    for _ in 0..100_000 {
        if queue.is_empty() {
            if bodies.iter().all(Invocation::complete) {
                return (transcript, bodies.map(|body| body.finish().unwrap()));
            }
            for body in &mut bodies {
                let from = body.party();
                queue.extend(
                    body.advance()
                        .unwrap()
                        .into_iter()
                        .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
                );
            }
        } else {
            for (from, to, raw) in std::mem::take(&mut queue) {
                transcript.push((from, to, raw.clone()));
                queue.extend(
                    bodies[to as usize]
                        .receive(&raw, from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, raw)| (to, next, raw.as_bytes().to_vec())),
                );
            }
        }
    }
    panic!("body transcript did not finish");
}

#[test]
fn compiled_midgraph_exact_deterministic_full_wire_and_returned_owner_share_parity() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for kind in 0..4 {
                for separated in [false, true] {
                    let (mut program, spans) = midgraph_fixture(kind, separated);
                    // Ordinary final outputs retain every lane of existing live
                    // owners and both returned body results for exact comparison.
                    // Not expanded oracle capture or intermediate reconstruction.
                    let graph = Arc::get_mut(&mut program).unwrap();
                    let mut owners: Vec<_> = graph.outputs.iter().map(|&(id, _)| id).collect();
                    owners.push(spans[1].1 - 1);
                    owners.sort_unstable();
                    owners.dedup();
                    graph.outputs = owners
                        .iter()
                        .flat_map(|&id| (0..graph.nodes[id].lanes).map(move |lane| (id, lane)))
                        .collect();
                    for retired in &mut graph.retire {
                        retired.retain(|id| !owners.contains(id));
                    }
                    if kind == 3 {
                        let Code::TensorLoop {
                            program: tile,
                            tail,
                            ..
                        } = &graph.nodes[2].code
                        else {
                            panic!("expected original tiled prefix");
                        };
                        assert_eq!(tile.lanes(), 128);
                        assert_eq!(tail.as_ref().unwrap().lanes(), 1);
                    }
                    let clear = midgraph_clear(kind);
                    // Completely separate owners/routers, not cloned live state.
                    let baseline = deterministic_workers(program.clone(), &clear);
                    let mut candidate = deterministic_workers(program.clone(), &clear);
                    let mut reference = deterministic_workers(program.clone(), &clear);
                    let (expected_wire, expected_shares, expected_state) =
                        trace_ordinary_finish(baseline);
                    let mut actual_wire = Vec::new();
                    for (start, end) in spans {
                        let compiled =
                            Compiled::new(program.clone(), WeightMode::Public, start, end).unwrap();
                        let prefix = reach_boundary(&mut candidate, start, Some(&compiled));
                        reach_boundary(&mut reference, start, None);
                        assert_boundary_parity(&candidate, &reference);
                        if kind != 0 && actual_wire.is_empty() {
                            assert!(!prefix.is_empty());
                        }
                        actual_wire.extend(prefix);
                        let bodies = candidate.map(|role| compiled.clone().begin(role).unwrap());
                        let (wire, resumed) = trace_body_finish(bodies);
                        assert!(!wire.is_empty());
                        actual_wire.extend(wire);
                        candidate = resumed;
                        reach_boundary(&mut reference, end, None);
                        assert_boundary_parity(&candidate, &reference);
                        // Compare exact prefix through this body seam, without
                        // stripping framing, bindings, headers, payload or order.
                        assert_eq!(
                            actual_wire.as_slice(),
                            &expected_wire[..actual_wire.len()],
                            "kind={kind}, separated={separated}, end={end}"
                        );
                    }
                    let before_suffix = actual_wire.len();
                    let (suffix, actual_shares, actual_state) = trace_ordinary_finish(candidate);
                    assert!(!suffix.is_empty()); // Subsequent ordinary protected product.
                    actual_wire.extend(suffix);
                    assert!(actual_wire.len() > before_suffix);
                    assert_eq!(
                        actual_wire, expected_wire,
                        "kind={kind}, separated={separated}"
                    );
                    assert_eq!(
                        actual_shares, expected_shares,
                        "kind={kind}, separated={separated}"
                    );
                    assert_eq!(
                        actual_state, expected_state,
                        "final live owners/cursors: kind={kind}, separated={separated}"
                    );
                    // State equality includes both actual stored components of
                    // EVERY live owner and all four cursor counters/AES work.
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Candidate fixture only: borrowed compact lowering -> ONE semantic Binary.
// No whole-request admission, checkpoint qualification, or owner-fit claim.
struct CoalescedMultiplyWitness {
    plan: Arc<crate::replicated_decoder::runtime::body::layer::Plan>,
    start: usize,
    end: usize,
    inputs: [usize; 2],
    outputs: Vec<usize>,
    lanes: usize,
    offset: usize,
    operation: pllm_models::ModelOperation,
    // Metadata from the real graph; NOT authentication of synthetic left/right.
    producers: [pllm_models::ModelOperation; 2],
    hidden_producer: pllm_models::ModelOperation,
    fixture_shape: [u64; 4], // batch, prefill rows, hidden width, MLP width
    recipe: [u8; 32],
}

impl CoalescedMultiplyWitness {
    /// Original tiled export -> one packed BODY owner window. Reject gathers,
    /// inputs, past-tail lanes and unrelated owners, not just out-of-range IDs.
    fn packed_word(&self, owner: usize, lane: usize) -> Result<(usize, usize), Error> {
        let relative = owner.checked_sub(self.start).ok_or(Error::Binding)?;
        if owner >= self.end || relative % 3 != 2 {
            return Err(Error::Binding);
        }
        let tile = relative / 3;
        let offset = tile.checked_mul(128).ok_or(Error::Bounds)?;
        if lane >= 128.min(self.lanes.checked_sub(offset).ok_or(Error::Binding)?) {
            return Err(Error::Binding);
        }
        Ok((2, offset + lane))
    }

    // Bind the original Builder interval BEFORE any runtime exists. Reject every
    // unsupported numeric contract rather than normalizing it into a Binary.
    fn check(&self, nodes: &[Node]) -> Result<(), Error> {
        let tiles = self.lanes.div_ceil(128);
        if self.lanes == 0
            || self.operation.operator != Op::Multiply
            || self.operation.inputs.len() != 2
            || self.operation.output_shape
                != [self.fixture_shape[0], self.fixture_shape[1], self.fixture_shape[3]]
            || self.fixture_shape.contains(&0)
            || self.producers[1].inputs.first() != Some(&self.hidden_producer.id)
            || self.hidden_producer.output_shape
                != [self.fixture_shape[0], self.fixture_shape[1], self.fixture_shape[2]]
            || self.producers.iter().enumerate().any(|(side, producer)| {
                producer.id != self.operation.inputs[side]
                    || producer.output_shape != self.operation.output_shape
            })
            || self.operation.output_shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(usize::try_from(d).ok()?)
            }) != Some(self.lanes)
            || self.end != self.start + 3 * tiles
            || self.outputs.len() != tiles
            || self.outputs.iter().copied().ne((0..tiles).map(|i| self.start + 3 * i + 2))
            || self.plan.semantic_sites() != 1
        {
            return Err(Error::Binding);
        }
        if self.plan.input_specs().len() != self.inputs.len() {
            return Err(Error::Binding);
        }
        for (&owner, spec) in self.inputs.iter().zip(self.plan.input_specs()) {
            let source = nodes.get(owner).ok_or(Error::Binding)?;
            if spec.lanes != source.lanes || spec.bounds != source.bounds {
                return Err(Error::Binding);
            }
        }
        let mut hash = Sha256::new();
        for tile in 0..tiles {
            let lanes = 128.min(self.lanes - tile * 128);
            let first = self.start + 3 * tile;
            for (side, &owner) in self.inputs.iter().enumerate() {
                let node = nodes.get(first + side).ok_or(Error::Binding)?;
                let source = nodes.get(owner).ok_or(Error::Binding)?;
                let Code::Gather(words) = &node.code else {
                    return Err(Error::Binding);
                };
                if node.lanes != lanes
                    || node.bounds != source.bounds
                    || words
                        .iter()
                        .ne((0..lanes).map(|i| (owner, self.offset + tile * 128 + i)))
                {
                    return Err(Error::Binding);
                }
                hash_node_header(&mut hash, node.lanes, node.bounds);
                hash_gather(&mut hash, words.iter());
            }
            let node = nodes.get(first + 2).ok_or(Error::Binding)?;
            let Code::Product {
                left,
                right,
                shape,
                rescale,
                norm,
            } = &node.code
            else {
                return Err(Error::Binding);
            };
            let expected_bounds = compact_lowering::product_bounds(
                InputBounds {
                    left: nodes[first].bounds,
                    right: nodes[first + 1].bounds,
                },
                1,
                false,
                true,
                None,
            )?;
            if *left != first
                || *right != first + 1
                || shape.is_some()
                || !rescale
                || norm.is_some()
                || node.lanes != lanes
                || node.bounds != expected_bounds
            {
                return Err(Error::Binding);
            }
            hash_node_header(&mut hash, node.lanes, node.bounds);
            hash_product(&mut hash, *left, *right, *shape, *rescale, norm.as_deref());
            let layout = self.plan.output_layout(tile)?;
            if layout.len() != lanes
                || (0..lanes).any(|i| {
                    layout.word(i).ok() != self.packed_word(first + 2, i).ok()
                })
            {
                return Err(Error::Binding);
            }
        }
        if <[u8; 32]>::from(hash.finalize()) != self.recipe {
            return Err(Error::Binding);
        }
        if schedule_work(&nodes[self.start..self.end])? != self.plan.work_budget() {
            return Err(Error::Binding);
        }
        Ok(())
    }
}

fn coalesced_multiply_fixture() -> (Arc<Program>, CoalescedMultiplyWitness) {
    coalesced_multiply_geometry_fixture(false)
}

fn coalesced_multiply_geometry_fixture(qwen: bool) -> (Arc<Program>, CoalescedMultiplyWitness) {
    use crate::replicated_decoder::runtime::body::{self, layer};
    // Generated model's first Multiply, not a hand-labelled ModelOperation.
    // The small Llama case retains its original offset=3 and signed bounds.
    let config = if qwen {
        serde_json::json!({
            "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864,
            "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
            "vocab_size": 151936, "max_position_embeddings": 32768,
            "hidden_act": "silu", "rms_norm_eps": 0.000001, "rope_theta": 1000000.0,
            "tie_word_embeddings": true, "attention_dropout": 0.0,
            "use_cache": true, "use_sliding_window": false
        })
    } else {
        serde_json::json!({
        "model_type": "llama", "hidden_size": 2, "intermediate_size": 129,
        "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
        "head_dim": 2, "vocab_size": 3, "tie_word_embeddings": false,
        "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 64, "rope_theta": 10000,
        "rms_norm_eps": 0.000001, "attention_dropout": 0.0,
        "use_sliding_window": false, "use_cache": true, "max_window_layers": 1
        })
    };
    let hidden = config["hidden_size"].as_u64().unwrap();
    let mlp = config["intermediate_size"].as_u64().unwrap();
    let config = serde_json::to_vec(&config).unwrap();
    let graph = lower_with_weights(&config, if qwen { 4 } else { 1 }, 1, WeightMode::Public)
        .unwrap()
        .prefill;
    let op = graph
        .operations
        .iter()
        .find(|op| op.operator == Op::Multiply)
        .unwrap();
    let producers = [0, 1].map(|side| {
        graph.operations.iter().take_while(|producer| producer.id != op.id)
            .find(|producer| producer.id == op.inputs[side]).unwrap().clone()
    });
    let fixture_shape = [graph.batch, graph.query_sequence, hidden, mlp];
    let hidden_producer = graph.operations.iter()
        .find(|producer| Some(&producer.id) == producers[1].inputs.first())
        .unwrap().clone();
    let shape: Vec<usize> = op.output_shape.iter().map(|&d| usize::try_from(d).unwrap()).collect();
    let lanes = shape.iter().product::<usize>();
    if qwen {
        assert_eq!(lanes, 4 * 4864);
    }
    let offset = 3;
    let owner_lanes = offset + lanes;
    let tiles = lanes.div_ceil(128);
    let mut b = Builder {
        public_weights: true,
        ..Builder::default()
    };
    let left = b
        .push(
            Code::Input("left".into()),
            owner_lanes,
            Interval::new(-ONE - 1, ONE / 2 + 1).unwrap(),
        )
        .unwrap();
    let right = b
        .push(
            Code::Input("right".into()),
            owner_lanes,
            Interval::new(-ONE / 3, ONE / 5).unwrap(),
        )
        .unwrap();
    // Genuine protected prefix consumes PRSS before the seam. Original inputs
    // remain live for both original gathers and subsequent protected suffix.
    let prefix_left = b.gather(&[(left, 0)].into_iter().collect()).unwrap();
    let prefix_right = b.gather(&[(right, 0)].into_iter().collect()).unwrap();
    let prefix = b.product(prefix_left, prefix_right, None, true).unwrap();
    let view = |owner| View {
        words: (offset..owner_lanes).map(|i| (owner, i)).collect(),
        shape: shape.clone(),
    };
    let a = view(left);
    let c = view(right);
    let start = b.nodes.len();
    let compact = compact_lowering::CompactBinary::lower_unadmitted(&b, op, &a, &c).unwrap();
    assert_eq!(compact.stored_descriptors(), 1);
    assert_eq!(compact.expanded_nodes(), 3 * tiles);
    let mut hash = Sha256::new();
    compact.hash_expanded_nodes(&mut hash);
    let recipe = hash.finalize().into();
    let compact_work = compact.work_budget();
    let original_outputs: Vec<_> = (0..lanes).map(|i| compact.output_word(i).unwrap()).collect();
    assert!(compact.output_word(lanes).is_err());
    let result = b.binary(&a.words, &c.words, true).unwrap();
    let end = b.nodes.len();
    assert_eq!(original_outputs, result.iter().collect::<Vec<_>>());
    assert_eq!(schedule_work(&b.nodes[start..end]).unwrap(), compact_work);

    let specs = [left, right].map(|id| body::Register {
        lanes: b.nodes[id].lanes,
        bounds: b.nodes[id].bounds,
    });
    let mut body = layer::Builder::new(WeightMode::Public, &specs).unwrap();
    let a = body.input(0).unwrap().slice(offset, lanes).unwrap();
    let c = body.input(1).unwrap().slice(offset, lanes).unwrap();
    let output = body.binary(&a, &c, true).unwrap();
    let exports: Vec<_> = (0..lanes).step_by(128)
        .map(|start| output.slice(start, 128.min(lanes - start)).unwrap()).collect();
    let plan = body.finish(&exports).unwrap();
    assert_eq!(plan.semantic_sites(), 1); // One Op::Binary, NOT two BODY Sites.
    assert_eq!(plan.work_budget(), compact_work);
    assert_eq!(compact_work.operations(), tiles as u64);
    let witness = CoalescedMultiplyWitness {
        plan,
        start,
        end,
        inputs: [left, right],
        outputs: (0..tiles).map(|i| start + 3 * i + 2).collect(),
        lanes,
        offset,
        operation: op.clone(),
        producers,
        hidden_producer,
        fixture_shape,
        recipe,
    };
    witness.check(&b.nodes).unwrap();
    let suffix = if qwen {
        // One real protected consumer gathers across two ORIGINAL tile owners.
        // This is not a claimed whole-model downstream projection.
        let crossing = [original_outputs[127], original_outputs[128]].into_iter().collect();
        let rhs = [(right, offset + 127), (right, offset + 128)].into_iter().collect();
        b.binary(&crossing, &rhs, true).unwrap()
    } else {
        b.binary(&result, &view(right).words, true).unwrap()
    };
    let outputs = std::iter::once((prefix, 0))
        .chain(result.iter())
        .chain(suffix.iter())
        .collect();
    let mut program = finish_fixture(b, 2, outputs);
    // Bind recipe AND semantic plan/export identity into the original graph,
    // before either baseline or candidate gets its original Program Arc.
    let mut hash = Sha256::new();
    hash.update(b"coalesced-multiply-candidate-v1");
    hash.update(recipe);
    hash.update(witness.plan.digest());
    hash.update(serde_json::to_vec(&witness.operation).unwrap());
    hash.update(serde_json::to_vec(&witness.producers).unwrap());
    hash.update(serde_json::to_vec(&witness.hidden_producer).unwrap());
    for dimension in witness.fixture_shape {
        hash.update(dimension.to_le_bytes());
    }
    for id in [start, end, left, right, offset, lanes].into_iter()
        .chain(witness.outputs.iter().copied()) {
        hash.update((id as u64).to_le_bytes());
    }
    Arc::get_mut(&mut program).unwrap().digest = hash.finalize().into();
    (program, witness)
}

fn trace_coalesced_finish(
    bodies: [crate::replicated_decoder::runtime::body::layer::Executor; 3],
    suspended: [crate::replicated_decoder::runtime::body::handoff::SuspendedWorker; 3],
    witness: &CoalescedMultiplyWitness,
) -> (Vec<BodyFrame>, [Worker; 3]) {
    let (transcript, finished) = trace_packed_layer_finish(bodies);
    let mut suspended = suspended.into_iter();
    let workers = finished.map(|(runtime, values)| {
        suspended.next().unwrap().restore_owned(
            runtime, witness.end, &witness.outputs, values,
            |values, output, lane| values.word(output, lane),
        ).unwrap()
    });
    (transcript, workers)
}

fn trace_packed_layer_finish(
    mut bodies: [crate::replicated_decoder::runtime::body::layer::Executor; 3],
) -> (
    Vec<BodyFrame>,
    [(multiply::PartyRuntime, crate::replicated_decoder::runtime::body::layer::Values); 3],
) {
    let mut queue = Vec::<BodyFrame>::new();
    let mut transcript = Vec::new();
    for _ in 0..100_000 {
        if queue.is_empty() {
            if bodies.iter().all(|body| body.complete()) {
                return (transcript, bodies.map(|body| body.finish().unwrap()));
            }
            for (party, body) in bodies.iter_mut().enumerate() {
                let from = [puma::Party::P0, puma::Party::P1, puma::Party::P2][party];
                if !body.complete() {
                    queue.extend(
                        body.advance()
                            .unwrap()
                            .into_iter()
                            .map(|(to, raw)| (from, to, raw.as_bytes().to_vec())),
                    );
                }
            }
        } else {
            for (from, to, raw) in std::mem::take(&mut queue) {
                transcript.push((from, to, raw.clone()));
                queue.extend(
                    bodies[to as usize]
                        .receive(&raw, from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, raw)| (to, next, raw.as_bytes().to_vec())),
                );
            }
        }
    }
    panic!("coalesced Binary did not drain");
}

#[test]
fn compact_coalesced_multiply_same_context_exact_tape_parity_candidate() {
    use crate::replicated_decoder::runtime::body::{handoff::SuspendedWorker, layer};
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, witness) = coalesced_multiply_fixture();
            witness.check(&program.nodes).unwrap();
            let clear: BTreeMap<String, Vec<i64>> = BTreeMap::from([
                (
                    "left".into(),
                    (0..132)
                        .map(|i| match i {
                            3 => -ONE - 1,
                            130 => ONE / 2 + 1,
                            131 => -ONE / 2 - 37,
                            _ => -ONE + i as i64 * 911,
                        })
                        .collect(),
                ),
                (
                    "right".into(),
                    (0..132)
                        .map(|i| match i {
                            3 => ONE / 5,
                            130 => -ONE / 3,
                            131 => -ONE / 7 - 19,
                            _ => ONE / 5 - i as i64 * 317,
                        })
                        .collect(),
                ),
            ]);
            for i in [3, 130, 131] {
                assert_ne!(
                    (clear["left"][i] as i128 * clear["right"][i] as i128).rem_euclid(ONE as i128),
                    0
                );
            }
            let edge_products = [3, 130, 131].map(|i| {
                clear["left"][i] as i128 * clear["right"][i] as i128
            });
            assert!(edge_products.iter().any(|&product| product < 0));
            assert!(edge_products.iter().any(|&product| product > 0));
            assert_ne!(edge_products[0], edge_products[1]);
            assert_ne!(edge_products[1], edge_products[2]);
            let baseline = deterministic_workers(program.clone(), &clear);
            let mut candidate = deterministic_workers(program.clone(), &clear);
            let mut reference = deterministic_workers(program.clone(), &clear);
            let (expected_wire, expected_shares, expected_state) = trace_ordinary_finish(baseline);
            let mut actual_wire = reach_boundary(&mut candidate, witness.start, None);
            reach_boundary(&mut reference, witness.start, None);
            assert_boundary_parity(&candidate, &reference);
            assert!(!actual_wire.is_empty());
            for worker in &candidate {
                let cursors = boundary_snapshot(worker).cursors;
                assert!(
                    cursors.pair_blocks > 0 && cursors.public_blocks > 0 && cursors.aes_work > 0
                );
            }
            let begun = candidate.map(|worker| {
                SuspendedWorker::begin(worker, &program, witness.start, &witness.inputs).unwrap()
            });
            let (suspended, bodies): (Vec<_>, Vec<_>) = begun
                .into_iter()
                .map(|(suspended, runtime, inputs)| {
                    (
                        suspended,
                        layer::Executor::new(
                            witness.plan.clone(),
                            runtime,
                            inputs,
                            None,
                            Some(&program),
                        )
                        .unwrap(),
                    )
                })
                .unzip();
            let suspended = suspended.try_into().ok().unwrap();
            let bodies = bodies.try_into().ok().unwrap();
            let (wire, resumed) = trace_coalesced_finish(bodies, suspended, &witness);
            assert!(!wire.is_empty());
            let (from, to, replay) = wire.iter().find(|(from, to, raw)| {
                puma::Message::decode(raw, *from, *to).unwrap().header().phase
                    == puma::MessagePhase::Multiply
            }).unwrap().clone();
            // Exact directed native bytes; no framing/header/binding stripping.
            actual_wire.extend(wire);
            reach_boundary(&mut reference, witness.end, None);
            assert_boundary_parity(&resumed, &reference);
            assert_eq!(actual_wire, expected_wire[..actual_wire.len()]);

            // Replay the BODY region's FIRST 128-lane product into the FIRST
            // ordinary suffix product, also 128 lanes. Original reference
            // workers retain the same Program Arc/context/session and continue
            // their consuming runtime; only operation binding has advanced.
            assert_eq!(program.nodes[witness.start + 2].lanes, 128);
            assert_eq!(program.nodes[witness.end + 2].lanes, 128);
            let mut suffix_start = Vec::<BodyFrame>::new();
            for worker in &mut reference {
                let sender = worker.party();
                suffix_start.extend(worker.advance().unwrap().into_iter()
                    .map(|(next, raw)| (sender, next, raw.as_bytes().to_vec())));
            }
            let (_, _, current) = suffix_start.iter().find(|(sender, next, raw)| {
                *sender == from && *next == to
                    && puma::Message::decode(raw, *sender, *next).unwrap().header().phase
                        == puma::MessagePhase::Multiply
            }).unwrap();
            assert_eq!(current.len(), replay.len());
            assert_ne!(
                puma::Message::decode(current, from, to).unwrap().header().binding,
                puma::Message::decode(&replay, from, to).unwrap().header().binding,
            );
            assert!(matches!(
                reference[to as usize].receive(&replay, from),
                Err(Error::Binding)
            ));
            assert!(matches!(reference[to as usize].advance(), Err(Error::Retired)));
            assert!(matches!(
                reference[to as usize].receive(&replay, from),
                Err(Error::Retired)
            ));
            drop((reference, suffix_start)); // No stale frame is delivered elsewhere.
            let (suffix, actual_shares, actual_state) = trace_ordinary_finish(resumed);
            assert!(!suffix.is_empty());
            actual_wire.extend(suffix);
            assert_eq!(actual_wire, expected_wire);
            assert_eq!(actual_shares, expected_shares);
            assert_eq!(actual_state, expected_state); // Both components + FOUR cursors.
            assert_eq!(program.work.operations(), 5); // Prefix + 2 tiles + 2 suffix tiles.
            let bindings: std::collections::BTreeSet<_> = actual_wire
                .iter()
                .filter_map(|(from, to, raw)| {
                    let header = puma::Message::decode(raw, *from, *to).unwrap().header();
                    (header.phase == puma::MessagePhase::Multiply).then_some(header.binding)
                })
                .collect();
            assert_eq!(bindings.len(), 5);

        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compact_coalesced_multiply_rejects_original_coordinate_and_export_corruption() {
    let (mut program, mut witness) = coalesced_multiply_fixture();
    witness.producers.swap(0, 1);
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.producers.swap(0, 1);
    witness.producers[0].output_shape.swap(0, 2);
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.producers[0].output_shape.swap(0, 2);
    witness.operation.output_shape.swap(0, 2); // Same flattened extent, wrong geometry.
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.operation.output_shape.swap(0, 2);
    witness.fixture_shape[2] += 1; // Hidden width bound to the real upstream producer.
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.fixture_shape[2] -= 1;
    witness.inputs.swap(0, 1);
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.inputs.swap(0, 1);
    witness.outputs.swap(0, 1);
    assert!(matches!(witness.check(&program.nodes), Err(Error::Binding)));
    witness.outputs.swap(0, 1);
    let graph = Arc::get_mut(&mut program).unwrap();
    let original = std::mem::replace(
        &mut graph.nodes[witness.start + 3].code,
        Code::Gather([(witness.inputs[0], 130)].into_iter().collect()),
    );
    // Tail must gather original offset 131, not last full-tile coordinate 130.
    assert!(matches!(witness.check(&graph.nodes), Err(Error::Binding)));
    graph.nodes[witness.start + 3].code = original;
    witness.check(&graph.nodes).unwrap();
}

#[test]
fn compact_qwen_multiply_binary_emission_exact_cap_and_one_short_after_inputs() {
    use crate::replicated_decoder::runtime::body::layer;
    let (program, witness) = coalesced_multiply_geometry_fixture(true);
    let specs = witness.plan.input_specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(witness.offset, 3);
    assert_eq!(witness.lanes, 19_456);
    assert!(specs.iter().all(|spec| spec.lanes == 19_459));
    let tiles = 152;
    assert_eq!(witness.lanes, tiles * 128); // Full BODY tiles, no tail.

    // Independent owner census, not a Builder quote or a Binary cap search.
    // Sizes follow the target ABI; counts and allocator allowances follow the
    // checked source contracts in body_proof_admission.rs/body_families.rs.
    let (region_size, region_owner_size, op_size) =
        layer::Builder::fixture_storage_element_sizes();
    let register_size = std::mem::size_of_val(&specs[0]);
    let prior = size_of::<layer::Builder>()
        + 512
        + 2 * register_size
        + 2 * region_owner_size
        + 2 * (region_size + 64);
    let input_backing = [0, 1].map(|owner| {
        layer::Layout::quote_contiguous(owner, specs[owner].lanes)
            .unwrap()
            .destination_backing_bytes
    });
    let row_scratch = input_backing.map(|backing| 8 * backing + 4096);
    let region_buffer = tiles * region_size + 64;
    let region_allocation_peak = prior + region_buffer + row_scratch.iter().sum::<usize>();
    let output_layout_peak = prior
        + layer::Layout::quote_contiguous(2, witness.lanes)
            .unwrap()
            .construction_peak_bytes;
    // Incoming Binary retains both input layouts. Region Vec and boxed
    // destination coexist, alongside all three replacement Vec allocations.
    // Two full input owner tables grow 2 -> 4; empty Op table grows 0 -> 4.
    let publication_peak = prior
        + input_backing.iter().map(|backing| backing + 64).sum::<usize>()
        + 2 * region_buffer
        + row_scratch[0]
        + (4 * register_size + 64)
        + (4 * region_owner_size + 64)
        + (4 * op_size + 64);
    let required = publication_peak;
    let low = required - 1;
    assert!(region_allocation_peak <= low);
    assert!(output_layout_peak <= low);
    for owner in 0..2 {
        let input_peak = prior
            + layer::Layout::quote_contiguous(owner, specs[owner].lanes)
                .unwrap()
                .construction_peak_bytes;
        assert!(input_peak <= low);
    }
    // This cap covers this builder only, NOT caller-retained fixture owners.
    let inputs = |cap| {
        let mut b = layer::Builder::new_with_baseline(WeightMode::Public, specs, 0, cap)?;
        let left = b.input(0)?.slice(witness.offset, witness.lanes)?;
        let right = b.input(1)?.slice(witness.offset, witness.lanes)?;
        assert_eq!(left.backing_bytes()?, input_backing[0]);
        assert_eq!(right.backing_bytes()?, input_backing[1]);
        Ok::<_, Error>((b, left, right))
    };
    for short in [false, true] {
        // Both source Layouts must exist before the tested emission attempt.
        let (mut b, left, right) = inputs(required - usize::from(short)).unwrap();
        let advances = b.fixture_coordinator_budget();
        assert_eq!(advances, 1);
        let output = b.binary(&left, &right, true);
        if short {
            // Earlier Region and output-layout gates fit: publication alone
            // exceeds this cap, after both source layouts were admitted.
            assert!(matches!(output, Err(Error::Bounds)));
            assert_eq!(b.fixture_coordinator_budget(), advances);
            assert!(matches!(b.input(0), Err(Error::Binding)));
            assert!(matches!(b.binary(&left, &right, true), Err(Error::Binding)));
            assert!(matches!(b.finish(&[left, right]), Err(Error::Binding)));
            // No output Layout or Plan escaped. Private owner tables are not
            // inspectable from this module. No runtime/cursors were constructed.
        } else {
            let output = output.unwrap();
            assert_eq!(output.len(), witness.lanes);
            assert_eq!(output.word(0).unwrap(), (2, 0));
            assert_eq!(output.word(witness.lanes - 1).unwrap(), (2, witness.lanes - 1));
            assert_eq!(b.fixture_coordinator_budget(), advances + tiles as u64);
            // Finalization has its own gate; no claim it fits the emission cap.
        }
    }
    witness.check(&program.nodes).unwrap();
    eprintln!("Qwen Multiply independent Binary-publication cap={required}; one-short={low}; region-allocation peak={region_allocation_peak}; output-layout peak={output_layout_peak}");
}

#[test]
fn compact_qwen_prefill_multiply_descriptor_remap_and_cross_tile_same_tape_candidate() {
    use crate::replicated_decoder::runtime::body::{handoff::SuspendedWorker, layer};
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            // Finite, checkpoint-free emission of ONE generated Multiply only.
            // Does not enter CompactGraph, skip authenticated entry, or activate
            // a production route. Existing BODY capacity gates remain armed.
            let (program, witness) = coalesced_multiply_geometry_fixture(true);
            witness.check(&program.nodes).unwrap();
            assert_eq!(witness.fixture_shape, [1, 4, 896, 4864]);
            assert_eq!(witness.lanes, 19_456);
            assert_eq!(witness.end - witness.start, 456);
            assert_eq!(witness.outputs.len(), 152);
            let stats = witness.plan.statistics();
            assert_eq!(stats.semantic_sites, 1);
            assert_eq!(stats.register_owners, 3); // Two ordered inputs + packed output.
            assert_eq!(stats.range_regions, 154); // Actual built regions, not a census estimate.
            assert_eq!(witness.packed_word(witness.outputs[0], 127).unwrap(), (2, 127));
            assert_eq!(witness.packed_word(witness.outputs[1], 0).unwrap(), (2, 128));
            assert!(witness.packed_word(witness.start, 0).is_err());
            assert!(witness.packed_word(witness.outputs[0], 128).is_err());
            assert!(witness.packed_word(witness.end, 0).is_err());
            assert!(witness.plan.output_layout(152).is_err());
            let specs = witness.plan.input_specs();
            assert!(matches!(
                layer::Builder::new_with_baseline(WeightMode::Public, specs, 0, 0),
                Err(Error::Bounds)
            ));
            let input_only = layer::Builder::input_container_quote(specs).unwrap();
            let mut refused = layer::Builder::new_with_baseline(
                WeightMode::Public, specs, 0, input_only,
            ).unwrap();
            assert!(matches!(refused.input(0), Err(Error::Bounds)));
            assert!(matches!(refused.input(0), Err(Error::Binding)));
            assert!(matches!(refused.finish(&[]), Err(Error::Binding)));
            // Exact counts apply only to the descriptor built above. No request
            // owner fit, whole-census, checkpoint, source or 4+2 capacity claim.
            eprintln!(
                "Qwen first Multiply BODY: lanes={}, sites={}, owners={}, range_regions={}, original_tile_exports={}",
                witness.lanes, stats.semantic_sites, stats.register_owners,
                stats.range_regions, witness.outputs.len()
            );
            let n = witness.offset + witness.lanes;
            let clear = BTreeMap::from([
                ("left".into(), (0..n).map(|i| -ONE + (i % 129) as i64 * 911).collect()),
                ("right".into(), (0..n).map(|i| ONE / 5 - (i % 129) as i64 * 317).collect()),
            ]);
            let baseline = deterministic_workers(program.clone(), &clear);
            let mut candidate = deterministic_workers(program.clone(), &clear);
            let mut reference = deterministic_workers(program.clone(), &clear);
            let (expected_wire, expected_shares, expected_state) = trace_ordinary_finish(baseline);
            let mut actual_wire = reach_boundary(&mut candidate, witness.start, None);
            reach_boundary(&mut reference, witness.start, None);
            assert_boundary_parity(&candidate, &reference);
            assert!(!actual_wire.is_empty()); // Protected prefix already consumed tape.
            let begun = candidate.map(|worker| {
                SuspendedWorker::begin(worker, &program, witness.start, &witness.inputs).unwrap()
            });
            let (suspended, bodies): (Vec<_>, Vec<_>) = begun.into_iter()
                .map(|(suspended, runtime, inputs)| {
                    (suspended, layer::Executor::new(
                        witness.plan.clone(), runtime, inputs, None, Some(&program)
                    ).unwrap())
                }).unzip();
            let (wire, resumed) = trace_coalesced_finish(
                bodies.try_into().ok().unwrap(),
                suspended.try_into().ok().unwrap(),
                &witness,
            );
            assert!(!wire.is_empty());
            actual_wire.extend(wire);
            reach_boundary(&mut reference, witness.end, None);
            assert_boundary_parity(&resumed, &reference);
            assert_eq!(actual_wire, expected_wire[..actual_wire.len()]);
            // Confirm actual next consumer gathers lane 127 and lane 128 from
            // different original owners, then consumes their restored shares.
            let Code::Gather(words) = &program.nodes[witness.end].code else {
                panic!("expected cross-tile consumer gather");
            };
            assert_eq!(words.iter().collect::<Vec<_>>(), vec![
                (witness.outputs[0], 127), (witness.outputs[1], 0)
            ]);
            let (suffix, shares, state) = trace_ordinary_finish(resumed);
            assert!(!suffix.is_empty());
            actual_wire.extend(suffix);
            assert_eq!(actual_wire, expected_wire); // Native bytes, including bindings.
            assert_eq!(shares, expected_shares); // Both replicated components.
            assert_eq!(state, expected_state); // Live owners and all four tape cursors.
            assert_eq!(program.work.operations(), 154); // Prefix + 152 tiles + consumer.
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compact_qwen_multiply_packed_reader_suffix_without_legacy_owner_restore() {
    use crate::replicated_decoder::runtime::body::{handoff::SuspendedWorker, layer};
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (mut program, witness) = coalesced_multiply_geometry_fixture(true);
            let mut b = layer::Builder::new(WeightMode::Public, witness.plan.input_specs()).unwrap();
            let left = b.input(0).unwrap().slice(witness.offset, witness.lanes).unwrap();
            let right = b.input(1).unwrap().slice(witness.offset, witness.lanes).unwrap();
            let packed = b.binary(&left, &right, true).unwrap();
            let window = packed.slice(127, 2).unwrap();
            assert_eq!(window.word(0).unwrap(), (2, 127));
            assert_eq!(window.word(1).unwrap(), (2, 128));
            let suffix = b.binary(&window, &right.slice(127, 2).unwrap(), true).unwrap();
            let plan = b.finish(&[packed, suffix]).unwrap();
            assert_eq!(plan.statistics().semantic_sites, 2);
            assert_eq!(plan.statistics().register_owners, 4);
            assert_eq!(plan.output_layout(0).unwrap().len(), witness.lanes);
            assert_eq!(plan.output_layout(1).unwrap().len(), 2);
            assert!(plan.output_layout(2).is_err());
            let mut hash = Sha256::new();
            hash.update(b"packed-reader-suffix-candidate-v1");
            hash.update(program.digest);
            hash.update(plan.digest());
            Arc::get_mut(&mut program).unwrap().digest = hash.finalize().into();

            let n = witness.offset + witness.lanes;
            let clear = BTreeMap::from([
                ("left".into(), (0..n).map(|i| -ONE + (i % 129) as i64 * 911).collect()),
                ("right".into(), (0..n).map(|i| ONE / 5 - (i % 129) as i64 * 317).collect()),
            ]);
            let (expected_wire, _, expected_state) =
                trace_ordinary_finish(deterministic_workers(program.clone(), &clear));
            let mut candidate = deterministic_workers(program.clone(), &clear);
            let mut actual_wire = reach_boundary(&mut candidate, witness.start, None);
            let begun = candidate.map(|worker| {
                SuspendedWorker::begin(worker, &program, witness.start, &witness.inputs).unwrap()
            });
            let (suspended, bodies): (Vec<_>, Vec<_>) = begun.into_iter().map(
                |(suspended, runtime, inputs)| {
                    (suspended, layer::Executor::new(
                        plan.clone(), runtime, inputs, None, Some(&program),
                    ).unwrap())
                },
            ).unzip();
            let (wire, finished) = trace_packed_layer_finish(bodies.try_into().ok().unwrap());
            actual_wire.extend(wire);
            assert_eq!(actual_wire, expected_wire);
            for (party, (runtime, values)) in finished.into_iter().enumerate() {
                assert_eq!(runtime.cursors(), expected_state[party].cursors);
                for lane in 0..witness.lanes {
                    let owner = witness.outputs[lane / 128];
                    let (first, second) = expected_state[party].shares[owner].as_ref().unwrap();
                    assert_eq!(values.word(0, lane).unwrap(), (first[lane % 128], second[lane % 128]));
                }
                let (first, second) = expected_state[party].shares[program.nodes.len() - 1]
                    .as_ref().unwrap();
                for lane in 0..2 {
                    assert_eq!(values.word(1, lane).unwrap(), (first[lane], second[lane]));
                }
            }
            // Deliberately never restore_owned: suffix read one packed owner
            // window, not 152 installed legacy owners. This finite BODY island
            // does NOT substitute into/resume the enclosing legacy graph, whose
            // outputs still name those IDs. Such resumption needs a new seam.
            drop(suspended);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Test-only correspondence derived from returned native Words and BODY Layout,
/// not a guessed three-node tile recipe. Each interval retains its native owner.
struct PackedOwnerExports {
    intervals: Vec<(usize, usize, usize)>, // native owner, packed start, length
    packed: crate::replicated_decoder::runtime::body::layer::Layout,
}

impl PackedOwnerExports {
    fn new(
        words: &Words,
        packed: &crate::replicated_decoder::runtime::body::layer::Layout,
    ) -> Result<Self, Error> {
        if words.is_empty() || words.len() != packed.len() {
            return Err(Error::Binding);
        }
        let mut intervals: Vec<(usize, usize, usize)> = Vec::new();
        for (offset, (owner, lane)) in words.iter().enumerate() {
            if let Some((previous, start, length)) = intervals.last_mut() {
                if *previous == owner && lane == *length {
                    *length += 1;
                    assert_eq!(*start + *length, offset + 1);
                    continue;
                }
            }
            if lane != 0 || intervals.iter().any(|&(id, _, _)| id == owner) {
                return Err(Error::Binding);
            }
            intervals.push((owner, offset, 1));
        }
        let result = Self { intervals, packed: packed.clone() };
        result.check(words, packed)?;
        Ok(result)
    }

    fn word(&self, owner: usize, lane: usize) -> Result<(usize, usize), Error> {
        let &(_, start, length) = self.intervals.iter()
            .find(|&&(id, _, _)| id == owner).ok_or(Error::Binding)?;
        if lane >= length {
            return Err(Error::Binding);
        }
        self.packed.word(start + lane)
    }

    fn check(
        &self,
        words: &Words,
        packed: &crate::replicated_decoder::runtime::body::layer::Layout,
    ) -> Result<(), Error> {
        if words.len() != packed.len() || packed.len() != self.packed.len() {
            return Err(Error::Binding);
        }
        for (offset, (owner, lane)) in words.iter().enumerate() {
            if self.word(owner, lane)? != packed.word(offset)? {
                return Err(Error::Binding);
            }
        }
        Ok(())
    }
}

fn check_residual_producers(
    operation: &pllm_models::ModelOperation,
    producers: &[pllm_models::ModelOperation; 2],
) -> Result<(), Error> {
    if operation.operator != Op::ResidualAdd
        || operation.layer != Some(0)
        || !operation.id.ends_with(".mlp_residual")
        || operation.inputs.len() != 2
        || !producers[0].id.ends_with(".attention_residual")
        || !producers[1].id.ends_with(".down_proj")
        || producers.iter().enumerate().any(|(side, producer)| {
            operation.inputs[side] != producer.id
                || producer.layer != operation.layer
                || producer.output_shape != operation.output_shape
        })
    {
        return Err(Error::Binding);
    }
    Ok(())
}

#[test]
fn compact_qwen_mlp_residual_packed_owner_and_complete_rows_same_tape_candidate() {
    use crate::replicated_decoder::runtime::body::{
        self, handoff::SuspendedWorker, layer,
    };
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            for query in [4, 5] {
                let config = serde_json::to_vec(&serde_json::json!({
                    "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864,
                    "num_hidden_layers": 24, "num_attention_heads": 14,
                    "num_key_value_heads": 2, "vocab_size": 151936,
                    "max_position_embeddings": 32768, "hidden_act": "silu",
                    "rms_norm_eps": 0.000001, "rope_theta": 1000000.0,
                    "tie_word_embeddings": true, "attention_dropout": 0.0,
                    "use_cache": true, "use_sliding_window": false
                })).unwrap();
                let graph = lower_with_weights(&config, query, 1, WeightMode::Public)
                    .unwrap().prefill;
                let operation = graph.operations.iter().find(|op| {
                    op.layer == Some(0) && op.id.ends_with(".mlp_residual")
                }).unwrap();
                let producers = [0, 1].map(|side| {
                    graph.operations.iter().take_while(|op| op.id != operation.id)
                        .find(|op| op.id == operation.inputs[side]).unwrap().clone()
                });
                check_residual_producers(operation, &producers).unwrap();
                let mut swapped = producers.clone();
                swapped.swap(0, 1);
                assert!(check_residual_producers(operation, &swapped).is_err());
                let mut swapped_ids = operation.clone();
                swapped_ids.inputs.swap(0, 1);
                assert!(check_residual_producers(&swapped_ids, &producers).is_err());
                let shape: Vec<usize> = operation.output_shape.iter()
                    .map(|&d| usize::try_from(d).unwrap()).collect();
                assert_eq!(shape, vec![1, query as usize, 896]);
                let width = *shape.last().unwrap();
                let lanes = shape.iter().product::<usize>();
                let mut native = Builder { public_weights: true, ..Builder::default() };
                // Synthetic isolated inputs, labelled by actual ordered graph edges.
                // No claim that packed Multiply feeds this residual directly.
                let inputs = producers.each_ref().map(|producer| {
                    native.push(Code::Input(producer.id.clone()), lanes,
                        Interval::new(-ONE, ONE).unwrap()).unwrap()
                });
                let views = inputs.map(|owner| View {
                    words: (0..lanes).map(|lane| (owner, lane)).collect(),
                    shape: shape.clone(),
                });
                let start = native.nodes.len();
                let output = native.residual(&views[0], &views[1]).unwrap();
                let end = native.nodes.len();
                let specs = inputs.map(|owner| body::Register {
                    lanes: native.nodes[owner].lanes,
                    bounds: native.nodes[owner].bounds,
                });
                let mut builder = layer::Builder::new(WeightMode::Public, &specs).unwrap();
                let left = builder.input(0).unwrap();
                let right = builder.input(1).unwrap();
                let packed = builder.residual(&left, &right, width).unwrap();
                let exports = PackedOwnerExports::new(&output, &packed).unwrap();
                let plan = builder.finish(&[packed.clone()]).unwrap();
                exports.check(&output, plan.output_layout(0).unwrap()).unwrap();
                let shifted = layer::Layout::concat(&[
                    packed.slice(1, lanes - 1).unwrap(), packed.slice(0, 1).unwrap(),
                ]).unwrap();
                assert!(exports.check(&output, &shifted).is_err());
                for offset in [127, 128, 895, 896] {
                    let (owner, lane) = output.iter().nth(offset).unwrap();
                    assert_eq!(exports.word(owner, lane).unwrap(), packed.word(offset).unwrap());
                }
                for row in 0..lanes / width {
                    let words = output.slice(row * width..(row + 1) * width);
                    let energy = native.row_norm(&words, width).unwrap();
                    let proof = plan.complete_row(&packed.slice(row * width, width).unwrap())
                        .unwrap();
                    assert_eq!(proof.energy(), Some(energy));
                    assert_eq!(proof.producer(), plan.digest());
                    assert_eq!(proof.key().offset, row * width);
                    assert_eq!(proof.key().width, width);
                    if row * width + width < lanes {
                        let shifted_words = output.slice(row * width + 1..(row + 1) * width + 1);
                        assert!(native.row_norm(&shifted_words, width).is_none());
                        assert!(plan.complete_row(
                            &packed.slice(row * width + 1, width).unwrap()
                        ).is_none());
                    }
                }
                assert!(exports.word(start, 0).is_err());
                for &(owner, _, length) in &exports.intervals {
                    assert!(exports.word(owner, length).is_err());
                }
                let stats = plan.statistics();
                assert_eq!(stats.semantic_sites, 1);
                assert_eq!(stats.register_owners, 3);
                assert_eq!(plan.exported_lanes(), lanes);
                assert_eq!(schedule_work(&native.nodes[start..end]).unwrap(), plan.work_budget());
                assert_eq!(plan.work_budget().operations(), 0);
                eprintln!(
                    "isolated Qwen mlp_residual query={query}: stats={}; native interval={start}..{end}; packed export intervals={:?}",
                    serde_json::to_string(&stats).unwrap(), exports.intervals,
                );
                // Sentinel keeps end a valid pre-node boundary. All native
                // result owners stay live; BODY retains one packed export.
                let sentinel = native.gather(&output.slice(127..129)).unwrap();
                let mut program = finish_fixture(native, 2,
                    output.iter().chain([(sentinel, 0), (sentinel, 1)]).collect());
                let mut hash = Sha256::new();
                hash.update(b"isolated-qwen-residual-packed-owner-v1");
                hash.update(plan.digest());
                hash.update(serde_json::to_vec(operation).unwrap());
                hash.update(serde_json::to_vec(&producers).unwrap());
                for (owner, start, length) in &exports.intervals {
                    for value in [owner, start, length] {
                        hash.update((*value as u64).to_le_bytes());
                    }
                }
                Arc::get_mut(&mut program).unwrap().digest = hash.finalize().into();
                let clear = BTreeMap::from([
                    (producers[0].id.clone(), (0..lanes)
                        .map(|i| (i as i64 % 257 - 128) * 911).collect()),
                    (producers[1].id.clone(), (0..lanes)
                        .map(|i| (i as i64 % 131 - 65) * 317).collect()),
                ]);
                let mut reference = deterministic_workers(program.clone(), &clear);
                let mut candidate = deterministic_workers(program.clone(), &clear);
                assert!(reach_boundary(&mut candidate, start, None).is_empty());
                let before: Vec<_> = candidate.iter().map(boundary_snapshot).collect();
                assert!(reach_boundary(&mut reference, end, None).is_empty());
                let begun = candidate.map(|worker| {
                    SuspendedWorker::begin(worker, &program, start, &inputs).unwrap()
                });
                let (suspended, bodies): (Vec<_>, Vec<_>) = begun.into_iter().map(
                    |(suspended, runtime, inputs)| {
                        (suspended, layer::Executor::new(
                            plan.clone(), runtime, inputs, None, Some(&program),
                        ).unwrap())
                    },
                ).unzip();
                let (wire, finished) =
                    trace_packed_layer_finish(bodies.try_into().ok().unwrap());
                assert!(wire.is_empty()); // Residual is exact local ring addition.
                for (party, (runtime, values)) in finished.into_iter().enumerate() {
                    let expected = boundary_snapshot(&reference[party]);
                    assert_eq!(runtime.cursors(), before[party].cursors);
                    assert_eq!(expected.cursors, before[party].cursors);
                    for (offset, (owner, lane)) in output.iter().enumerate() {
                        let (first, second) = expected.shares[owner].as_ref().unwrap();
                        assert_eq!(values.word(0, offset).unwrap(), (first[lane], second[lane]));
                    }
                }
                // Dormant island only: no legacy owner restoration or route admission.
                drop(suspended);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Expanded oracle capture also remains BLOCKED on compact-boundary mapping.

#[test]
fn shared_handoff_preserves_inline_owners_and_existing_fixed_allowance() {
    use crate::replicated_decoder::runtime::body::{
        handoff::{SuspendedWorker, TRANSITION_INLINE_BYTES},
        Executor, Values,
    };
    // The exact pre-extraction Invocation fields, not a discounted worker slot.
    #[allow(dead_code)]
    struct OriginalInvocation {
        compiled: Arc<Compiled>,
        worker: Worker,
        executor: Option<Executor>,
    }
    assert_eq!(size_of::<SuspendedWorker>(), size_of::<Worker>());
    assert_eq!(size_of::<Invocation>(), size_of::<OriginalInvocation>());
    assert!(TRANSITION_INLINE_BYTES + size_of::<&Values>() + 128 <= 4096);
}

#[test]
fn shared_handoff_copies_both_components_and_never_releases_partial_restore() {
    use crate::replicated_decoder::runtime::body::handoff::SuspendedWorker;
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let (program, end) = fixture(false);
            let clear = BTreeMap::from([("x".into(), vec![0; 3]), ("y".into(), vec![ONE; 3])]);
            let [worker, peer_one, peer_two] = deterministic_workers(program.clone(), &clear);
            drop((peer_one, peer_two));
            let snapshot = boundary_snapshot(&worker);
            let before = Arc::strong_count(&program);
            let (suspended, runtime, copies) =
                SuspendedWorker::begin(worker, &program, 2, &[0, 1]).unwrap();
            assert_eq!(runtime.cursors(), snapshot.cursors);
            for (id, copy) in copies.iter().enumerate() {
                let (first, second) = snapshot.shares[id].as_ref().unwrap();
                assert_eq!(copy.first.as_slice(), first.as_slice());
                assert_eq!(copy.second.as_slice(), second.as_slice());
            }
            // First export is already installed; second fails midway through its
            // checked copy. No Worker or partially restored values may escape.
            let calls = std::cell::Cell::new(0);
            let result = suspended.restore(runtime, end, &[end - 2, end - 1], |output, lane| {
                calls.set(calls.get() + 1);
                if output == 1 && lane == 1 {
                    Err(Error::Binding)
                } else {
                    Ok((17, 29))
                }
            });
            assert!(matches!(result, Err(Error::Binding)));
            assert_eq!(calls.get(), 5);
            assert_eq!(Arc::strong_count(&program), before - 1);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn shared_handoff_whole_original_loop_retires_once_without_resetting_runtime() {
    use crate::replicated_decoder::runtime::body::handoff::SuspendedWorker;
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            // Lifecycle-only fixture: no tensor adapter or tensor execution.
            // Feed the existing prefix owner's exports to the shared transition.
            let (program, _) = midgraph_fixture(3, false);
            let [worker, peer_one, peer_two] =
                deterministic_workers(program.clone(), &midgraph_clear(3));
            drop((peer_one, peer_two));
            let before = boundary_snapshot(&worker);
            let (suspended, runtime, copies) =
                SuspendedWorker::begin(worker, &program, 2, &[0]).unwrap();
            let worker = suspended
                .restore(runtime, 3, &[2], |_, lane| {
                    Ok((copies[0].first[lane], copies[0].second[lane]))
                })
                .unwrap();
            let state = restored_state(&worker);
            assert_eq!(state.0, 3);
            assert!(state.1 && state.3 && state.4);
            assert_eq!(state.2, 0);
            let restored = boundary_snapshot(&worker);
            assert_eq!(restored.cursors, before.cursors);
            assert_eq!(restored.shares[2], before.shares[0]);
            for &id in &program.retire[2] {
                assert!(!state.5[id]);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn shared_handoff_two_original_loops_replay_nonempty_last_use_ledgers() {
    use crate::replicated_decoder::runtime::body::handoff::SuspendedWorker;
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            // Original compiler nodes and finish_fixture's unmodified last-use
            // ledger: unlike midgraph_fixture, only the final owner is retained.
            let mut b = Builder {
                public_weights: true,
                ..Builder::default()
            };
            let lanes = 129;
            let bounds = Interval::new(-ONE, ONE).unwrap();
            let input = b.push(Code::Input("x".into()), lanes, bounds).unwrap();
            let first = b
                .tensor_loop(LoopInput::Slice(input), lanes, |n| {
                    tensor::Program::negative(n, bounds)
                })
                .unwrap();
            let first_bounds = b.nodes[first].bounds;
            let second = b
                .tensor_loop(LoopInput::Slice(first), lanes, |n| {
                    tensor::Program::negative(n, first_bounds)
                })
                .unwrap();
            let program = finish_fixture(b, 1, (0..lanes).map(|i| (second, i)).collect());
            let clear = BTreeMap::from([("x".into(), vec![0; lanes])]);
            let [mut worker, peer_one, peer_two] = deterministic_workers(program.clone(), &clear);
            drop((peer_one, peer_two));
            let original = boundary_snapshot(&worker);
            let party = worker.party();

            for (source, output) in [(input, first), (first, second)] {
                let Code::TensorLoop {
                    program: tile,
                    tail,
                    ..
                } = &program.nodes[output].code
                else {
                    panic!("expected original tiled loop");
                };
                assert_eq!(tile.lanes(), 128);
                assert_eq!(tail.as_ref().unwrap().lanes(), 1);
                assert!(!program.retire[output].is_empty());
                assert_eq!(program.retire[output], vec![source]);
                let before = boundary_snapshot(&worker);
                assert!(before.shares[source].is_some());
                assert!(before.shares[output].is_none());
                let (suspended, runtime, copies) =
                    SuspendedWorker::begin(worker, &program, output, &[source]).unwrap();
                assert_eq!(runtime.cursors(), original.cursors);

                // Lifecycle-only checked-export injection, NOT tensor execution
                // or numeric/share parity. Copy both source components through
                // the export callback; return the same consuming runtime unused.
                let calls = std::cell::Cell::new(0);
                worker = suspended
                    .restore(runtime, output + 1, &[output], |index, lane| {
                        assert_eq!(index, 0);
                        calls.set(calls.get() + 1);
                        Ok((copies[0].first[lane], copies[0].second[lane]))
                    })
                    .unwrap();
                assert_eq!(calls.get(), lanes);
                let (step, started, offset, empty, idle, owners) = restored_state(&worker);
                assert_eq!(step, output + 1);
                assert!(started && empty && idle);
                assert_eq!(offset, 0);
                assert!(!owners[source], "original last-use owner must retire");
                assert!(owners[output], "completed export must remain live");
                let after = boundary_snapshot(&worker);
                assert_eq!(after.shares[output], before.shares[source]);
                assert!(after.shares[source].is_none());
                assert_eq!(after.cursors, original.cursors);
                assert_eq!(worker.party(), party);
            }
            assert_eq!(restored_state(&worker).5, vec![false, false, true]);
        })
        .unwrap()
        .join()
        .unwrap();
}
