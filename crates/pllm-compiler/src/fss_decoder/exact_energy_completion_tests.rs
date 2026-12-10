//! Generated-only Decoder 1+2 with separate file-backed owners and native transport.
use super::*;
use crate::fss_decoder::{
    channel::{ClientRequest, Manifest, Request},
    program::Code,
    runtime::tests::dense_fixture,
    source::TensorImport,
    Capacity, OnlineSchedule, WeightDtype,
};

const SPARSE: i64 = 18_000_000;
const DENSE: i64 = 17_000_000;

fn program(exact: bool, bad_padding: bool) -> Program {
    let (_, semantic, source) = dense_fixture();
    let tensors = source
        .tensors
        .iter()
        .map(|tensor| {
            let mut codes = vec![0; tensor.len()];
            if tensor.id() == "model.embed_tokens.weight" {
                codes.copy_from_slice(&[0, 4096, SPARSE, 0, DENSE, DENSE]);
                if bad_padding {
                    codes.swap(0, 4);
                    codes.swap(1, 5);
                }
            } else if tensor.id().ends_with("norm.weight") {
                codes.copy_from_slice(tensor.values().unwrap());
            }
            let payload: Vec<_> = codes
                .iter()
                .flat_map(|&code| (code as f32 / 4096.0).to_le_bytes())
                .collect();
            let mut owner =
                TensorImport::new(tensor.id(), tensor.shape(), Capacity::Decoder).unwrap();
            owner.append(WeightDtype::F32, &payload).unwrap();
            let imported = owner.finish().unwrap();
            let mut read = vec![0; tensor.len()];
            imported.read_range(0, &mut read).unwrap();
            assert_eq!(read, codes);
            imported
        })
        .collect();
    let source = Source::new_with_capacity(tensors, Capacity::Decoder)
        .unwrap()
        .with_rotary(source.rotary)
        .unwrap();
    let source = if exact {
        source.with_generated_exact_energy()
    } else {
        source.with_checked_ranges()
    };
    Program::compile_with_schedule(
        &semantic,
        source,
        2,
        Limits::for_capacity(Capacity::Decoder),
        OnlineSchedule::TensorV1,
    )
    .unwrap()
}

fn oracle(row: [i64; 2], gamma: [i64; 2]) -> [i64; 2] {
    let s = 1 + row.map(|x| (x as i128).pow(2) as u128).iter().sum::<u128>();
    if s >= 1 << 49 {
        return [0; 2];
    }
    let e = s.ilog2();
    let bin = (128 * s) >> e;
    let reciprocal = (((1u128 << 56) / (bin << e)).isqrt()) as i64;
    std::array::from_fn(|i| ((row[i] * reciprocal).div_euclid(4096) * gamma[i]).div_euclid(4096))
}

#[test]
fn exact_energy_completion_owned_sources_masks_and_retirement() {
    for (epoch, (input, bad_padding, fault, expected)) in [
        (1, false, Fault::None, Some([1, 1])),
        (0, false, Fault::None, None), // Nonzero first selection; feedback 2 refuses late.
        (2, false, Fault::None, None), // Active row refusal.
        (1, true, Fault::None, None),  // Inactive physical row looks up invalid token zero.
        (1, false, Fault::ReplayMaterial, None),
        (1, false, Fault::FinishError, None),
    ]
    .into_iter()
    .enumerate()
    {
        let programs: [Program; 3] = std::array::from_fn(|_| program(true, bad_padding));
        let [dealer_program, a_program, b_program] = &programs;
        let legacy = program(false, bad_padding);
        assert_eq!(legacy.source_digest(), dealer_program.source_digest());
        assert_ne!(legacy.digest(), dealer_program.digest());
        assert_ne!(legacy.profile(), dealer_program.profile());
        assert_eq!(
            dealer_program.resources().kernels + 12,
            legacy.resources().kernels
        );
        assert_eq!(
            (
                dealer_program.initial,
                dealer_program.sequence,
                dealer_program.selections
            ),
            (1, 2, 2)
        );
        let mut files = std::collections::BTreeSet::new();
        let mut paths_per_role = None;
        for owner in &programs {
            let backing = owner.source.disk_backing().unwrap();
            assert!(!backing.is_empty());
            assert_eq!(
                owner.source.disk_bytes(),
                dealer_program.source.disk_bytes()
            );
            assert_eq!(*paths_per_role.get_or_insert(backing.len()), backing.len());
            for record in backing {
                assert!(files.insert((record.device, record.file)));
            }
        }
        let manifests = programs
            .each_ref()
            .map(|p| Manifest::new([1; 32], [2; 32], p).unwrap());
        let old = Manifest::new([1; 32], [2; 32], &legacy).unwrap();
        drop(legacy);
        assert!(ClientRequest::new(
            [1; 32],
            [9; 32],
            [
                manifests[0].as_bytes(),
                manifests[1].as_bytes(),
                old.as_bytes()
            ],
            &[input]
        )
        .is_err());
        let mut client = ClientRequest::new(
            [1; 32],
            [epoch as u8 + 1; 32],
            manifests.each_ref().map(Manifest::as_bytes),
            &[input],
        )
        .unwrap();
        let mut a_request = Request::parse(client.manifest_bytes(), &manifests[1]).unwrap();
        let mut b_request = Request::parse(client.manifest_bytes(), &manifests[2]).unwrap();
        let ctx = a_request.context();
        assert_eq!(ctx.plan, dealer_program.digest());
        assert!(Request::parse(client.manifest_bytes(), &old).is_err());
        let scan = admit(dealer_program, ctx).unwrap();
        let r = dealer_program.resources();
        assert_eq!(
            scan.primitive_requests_per_party(),
            r.primitive_requests_per_party
        );
        assert_eq!(scan.kernels(), r.kernels);
        assert_eq!(scan.guard_capacity(), r.primitive_requests_per_party);
        assert!(scan.guard_disk_bytes() > 0);
        assert!(r.work > 0 && r.work <= dealer_program.limits.max_work);
        let ledger = dealer_program.energy.as_ref().unwrap();
        let source = dealer_program.source_digest();
        let input_norm = dealer_program
            .nodes
            .iter()
            .position(|node| matches!(node.code, Code::Norm { .. }))
            .unwrap();
        let Code::Norm {
            input: producer, ..
        } = dealer_program.nodes[input_norm].code
        else {
            unreachable!()
        };
        let limit = (1u128 << 49) - 2;
        assert!(
            ledger
                .row(source, producer, &dealer_program.nodes[producer])
                .unwrap()
                > limit
        );
        assert_eq!(
            dealer_program.norm_row_energy(input_norm).unwrap(),
            Some(limit)
        );
        let affine_consumers = dealer_program
            .nodes
            .iter()
            .enumerate()
            .filter(|(index, node)| ledger.affine(source, *index, node).unwrap().is_some())
            .count();
        assert!(affine_consumers > 0);
        println!(
            "generated 1+2 resources={r:?} guard_disk={} source_disk_per_owner={}",
            scan.guard_disk_bytes(),
            dealer_program.source.disk_bytes()
        );
        for owner in [a_program, b_program] {
            assert_eq!(owner.resources().work, r.work);
            assert_eq!(
                admit(owner, ctx).unwrap().transcript_digest(),
                scan.transcript_digest()
            );
        }
        let a_input = a_request
            .take_input(0, &client.take_input(0).unwrap())
            .unwrap();
        let b_input = b_request
            .take_input(1, &client.take_input(1).unwrap())
            .unwrap();
        let (mut dealer, [mut a, mut b], inspection) = endpoints(fault);
        dealer.audit = Some(Vec::new());
        let (prep, left, right) = thread::scope(|scope| {
            let d = scope.spawn(|| prepare(dealer_program, ctx, &mut dealer));
            let l = scope.spawn(|| execute(a_program, 0, ctx, a_input, &mut a));
            let r = scope.spawn(|| execute(b_program, 1, ctx, b_input, &mut b));
            (d.join().unwrap(), l.join().unwrap(), r.join().unwrap())
        });
        inspection.drained();
        if fault != Fault::None {
            assert!(right.is_err());
            assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
            if fault == Fault::ReplayMaterial {
                assert!(left.is_err() && b.material_calls >= 2);
            } else {
                assert_eq!(b.trace.len(), b_program.nodes.len() * 2);
            }
            a_request.cancel();
            b_request.cancel();
            client.cancel();
            assert!(client.is_consumed());
            assert!(a_request.is_consumed() && b_request.is_consumed());
            for queue in &inspection.materials {
                assert!(queue.state.lock().unwrap().1);
            }
            for queue in &inspection.frames {
                assert!(queue.state.lock().unwrap().1);
            }
            continue;
        }
        prep.unwrap();
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(
            inspection.counts.delivered.load(Ordering::SeqCst),
            2 * r.primitive_requests_per_party
        );
        assert_eq!(a.material_calls, r.primitive_requests_per_party);
        assert_eq!(b.material_calls, r.primitive_requests_per_party);
        let records = dealer.audit.take().unwrap();
        let mut consumed = std::collections::BTreeSet::new();
        for record in records {
            assert!(consumed.insert((record.role, record.kernel.ordinal, record.pc)));
        }
        assert_eq!(a.trace.len(), a_program.nodes.len() * 2);
        let at = |step, node| {
            let i: usize = step * a_program.nodes.len() + node;
            open(&a.trace[i].2, &b.trace[i].2)
        };
        let mut embedding = [[0, 4096], [SPARSE, 0], [DENSE; 2]];
        if bad_padding {
            embedding.swap(0, 2);
        }
        let first = [2, 1, 0][input as usize];
        for (step, second) in [0, first].into_iter().enumerate() {
            let mut gammas = [[4096, 4160], [4032, 4096], [4160, 4032]].into_iter();
            for (node, template) in a_program.nodes.iter().enumerate() {
                if matches!(template.code, Code::Norm { .. }) {
                    let gamma = gammas.next().unwrap();
                    let expected = [input as usize, second].map(|id| oracle(embedding[id], gamma));
                    assert_eq!(
                        at(step, node),
                        expected
                            .into_iter()
                            .flatten()
                            .map(|x| x as u64 & MASK)
                            .collect::<Vec<_>>()
                    );
                }
            }
            assert!(gammas.next().is_none());
        }
        if input == 0 {
            assert_eq!(at(0, a_program.nodes.len() - 1), [2]);
            assert_eq!(&at(1, input_norm)[2..], &[0, 0]);
        }
        if let Some(tokens) = expected {
            for (step, token) in tokens.into_iter().enumerate() {
                assert_eq!(at(step, a_program.nodes.len() - 1), [u64::from(token)]);
            }
        }
        if expected.is_none() {
            assert_eq!(open(left.values(), right.values()), [0, 0]);
        }
        let reply_a = a_request.output(0, left).unwrap();
        let reply_b = b_request.output(1, right).unwrap();
        let result = client.finish(&reply_a, &reply_b);
        match expected {
            Some(tokens) => assert_eq!(&*result.unwrap(), &tokens),
            None => assert!(matches!(result, Err(Error::Domain))),
        }
    }
}
