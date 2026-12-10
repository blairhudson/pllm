//! Compose the original typed O+skip owners with the managed RMSNorm stages.
//! Owners move directly into role threads; only protocol frames cross sockets.
use super::super::super::tiled::producer_at_source;
use super::*;
use crate::shared_allocation::OwnedBudget;

#[derive(Clone, Copy, Debug)]
enum Case {
    Complete,
    MissingRow,
    MissingGamma,
    ReplayRow(ControlFrame),
}

impl Case {
    fn row_refused(self) -> bool {
        matches!(self, Self::MissingRow | Self::ReplayRow(_))
    }
}

fn evaluate<'b>(
    mut managed: Managed<'b, Link>,
    produced: ProducedEvaluator<'b>,
    mut peer: Peer<'_>,
    schedule: rmsnorm::NormSchedule,
    case: Case,
) -> Result<Option<Zeroizing<Vec<u64>>>, Error> {
    let (position, wire, backing) = produced.row;
    let deadline = managed.deadline;
    let budget = managed.admission.budget;
    let (completed, ready) = managed.admission.evaluate_backing(
        position,
        wire,
        backing,
        peer.role,
        produced.storage,
        (
            |bytes| {
                managed
                    .links
                    .read_material(bytes, deadline)
                    .map_err(|_| arithmetic::Error::Context)
            },
            |frame, len| {
                let mut incoming = Zeroizing::new(vec![0; len]);
                peer.exchange(&[frame], &mut incoming, deadline)?;
                Ok(incoming)
            },
        ),
    )?;
    let row = managed.stage_row(position, completed, ready)?;
    rmsnorm::evaluate(
        row,
        &mut peer,
        schedule,
        budget,
        matches!(case, Case::Complete),
    )
}

fn compare(words: &[u64], masks: &[u64], weights: &[i64; WIDTH], skip: &[i64; WIDTH]) {
    let floors: [i128; WIDTH] = std::array::from_fn(|lane| {
        (-7 * i128::from(weights[lane]) + 4096 * i128::from(skip[lane])).div_euclid(4096)
    });
    let energy = 15_032 + floors.iter().map(|value| value * value).sum::<i128>();
    let bucket = 1_i128 << (127 - (energy as u128).leading_zeros());
    let mantissa = (128 * energy).div_euclid(bucket);
    let inverse = (((896_i128 << 55) / (mantissa * bucket)) as u128).isqrt() as i128;
    assert_eq!(words.len(), WIDTH);
    assert_eq!(masks.len(), WIDTH);
    let mut different_from_collapsed = 0;
    for lane in 0..WIDTH {
        let gamma = i128::from(rmsnorm::GAMMA[lane % rmsnorm::GAMMA.len()]);
        let normalized = (floors[lane] * inverse).div_euclid(4096);
        let expected = (normalized * gamma).div_euclid(4096);
        let actual = signed(
            words[lane].wrapping_sub(masks[lane]) & (RING - 1),
            OUTPUT_BITS,
        );
        assert_eq!(i128::from(actual), expected, "gamma floor at lane {lane}");
        let collapsed = (floors[lane] * inverse * gamma).div_euclid(4096 * 4096);
        different_from_collapsed += usize::from(expected != collapsed);
    }
    assert!(different_from_collapsed > 0);
}

fn run(case: Case) -> Option<ControlFrame> {
    let mut position = position();
    position.session = fresh();
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let weights: [i64; WIDTH] = std::array::from_fn(|i| i as i64 * 4099 - 1_820_321);
    let ring_weights = weights.map(|weight| weight as u64 & (RING - 1));
    let skip = std::array::from_fn(|i| (i % 9) as i64 - 4);
    let typed = OwnedBudget::new(1 << 20).unwrap();
    let typed_origin = typed.budget().used_bytes();
    let budgets = [(); 3].map(|()| arithmetic::Budget::new(MEMORY).unwrap());
    let (pin, pending, roles) =
        producer_at_source(position, source, &typed, &ring_weights, &skip, true);
    let mut request =
        LocalTiledNormRequest::admit(position, &pin, pending, budgets.each_ref()).unwrap();
    let ([dealer, left, right], row, _attempt) = request.prepare_managed(roles).unwrap();
    let schedule = rmsnorm::NormSchedule {
        position,
        source,
        guard: GENERATED_ENERGY_GUARD,
        next: interval_position(dealer.issuance.unwrap()),
    };
    let ProducedRow {
        position,
        prepared,
        evaluators: [left_row, right_row],
        _rows,
    } = row;

    let (d0, e0) = UnixStream::pair().unwrap();
    let (d1, e1) = UnixStream::pair().unwrap();
    let (p0, p1) = UnixStream::pair().unwrap();
    let trace = Rc::new(Trace::default());
    let links = [(d0, 0), (d1, 1)].map(|(socket, role)| Link {
        trace: trace.clone(),
        ..Link::new(socket, role)
    });
    let deadline = deadline();
    let dealer = Managed::new(dealer, links, deadline, 4).unwrap();

    thread::scope(|scope| {
        let worker = |role, admission: Admission<'_>, row, socket, peer| {
            let budget = admission.budget;
            let mut link = Link::new(socket, role);
            if role == 1 {
                match case {
                    Case::MissingRow => link.lose_receipt = Some(ROW_STAGED),
                    Case::MissingGamma => link.lose_receipt = Some(b"PLLMGS01"),
                    Case::ReplayRow(frame) => link.replay_row = Some(frame),
                    Case::Complete => (),
                }
            }
            let managed = Managed::new(admission, link, deadline, 2).unwrap();
            let peer = Peer {
                socket: peer,
                role,
                _lease: budget
                    .reserve(size_of::<Peer<'_>>() + row_frame_bytes().unwrap())
                    .unwrap(),
            };
            evaluate(managed, row, peer, schedule, case)
        };
        let left = scope.spawn(move || worker(0, left, left_row, e0, p0));
        let right = scope.spawn(move || worker(1, right, right_row, e1, p1));

        let accepted = dealer.accept_row(position, prepared);
        let masks = if case.row_refused() {
            assert!(matches!(accepted, Err(Error::Context)), "{case:?}");
            assert_eq!(trace.interval_receipts.get(), 0);
            None
        } else {
            let result = rmsnorm::issue(accepted.unwrap(), schedule, &budgets[0]);
            assert_eq!(trace.interval_receipts.get(), 2);
            if matches!(case, Case::Complete) {
                let mut output = result.unwrap();
                let masks = output.terminal_oracle(TERMINAL).unwrap();
                output.retire();
                Some(masks)
            } else {
                assert!(matches!(result, Err(Error::Context)), "{case:?}");
                None
            }
        };
        for (role, evaluator) in [left, right].into_iter().enumerate() {
            let output = evaluator.join().unwrap();
            if let Some(masks) = &masks {
                compare(&output.unwrap().unwrap(), masks, &weights, &skip);
            } else if case.row_refused() {
                assert!(
                    matches!(output, Err(Error::Context)),
                    "{case:?} role {role}"
                );
            } else {
                // Both pending gamma owners observed EOF with no terminal release.
                assert!(output.unwrap().is_none(), "{case:?} role {role}");
            }
        }
    });
    assert_eq!(
        (trace.row_receipts.get(), trace.gamma_receipts.get()),
        match case {
            Case::Complete => (0b11, 0b11),
            Case::MissingRow => (0b01, 0),
            Case::MissingGamma => (0b11, 0b01),
            Case::ReplayRow(_) => (0b11, 0),
        },
        "{case:?}"
    );
    let (_, replay, roles) =
        producer_at_source(position, source, &typed, &ring_weights, &skip, true);
    assert!(matches!(
        request.prepare_managed(roles),
        Err(Error::Consumed)
    ));
    drop((replay, _attempt, _rows));
    assert_eq!(typed.budget().used_bytes(), typed_origin, "{case:?}");
    for budget in &budgets {
        assert_eq!(budget.used_bytes(), 0, "{case:?}");
    }
    trace.right_row.get()
}

#[test]
fn generated_tiled_q24_managed_through_gamma() {
    let old_receipt = run(Case::Complete).unwrap();
    run(Case::MissingRow);
    run(Case::MissingGamma);
    run(Case::ReplayRow(old_receipt));
}
