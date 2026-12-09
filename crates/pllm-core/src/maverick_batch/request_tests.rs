use super::super::super::{
    testing::{self, FixationEvent as Event, Fixture},
    FIELD, MAX_ATTEMPTS,
};
use super::*;

fn inputs() -> [[Vec<u32>; 2]; 2] {
    std::array::from_fn(|batch| {
        std::array::from_fn(|slot| {
            (0..DIMENSION)
                .map(|i| ((i + 1) * (7919 + batch * 103 + slot * 37)) as u32)
                .collect()
        })
    })
}
fn views(x: &[[Vec<u32>; 2]; 2]) -> [[&[u32]; 2]; 2] {
    [[&x[0][0], &x[0][1]], [&x[1][0], &x[1][1]]]
}
fn primary(memory: &Memory, length: usize, event: Event) -> Result<[Sparse; REPETITIONS]> {
    testing::record(event);
    Ok([
        Sparse::from_pairs(
            memory,
            length,
            CHECK_WEIGHT,
            &testing::challenge(length, CHECK_WEIGHT, 0),
        )?,
        Sparse::from_pairs(
            memory,
            length,
            CHECK_WEIGHT,
            &testing::challenge(length, CHECK_WEIGHT, 1),
        )?,
    ])
}
fn fixed_issue(c: &mut Client, x: &[[Vec<u32>; 2]; 2]) -> (Protocol2Request, [[Request; 2]; 2]) {
    let mut draws = 0;
    let out = c
        .issue_request_with(views(x), |m| {
            draws += 1;
            Sparse::from_pairs(
                m,
                LENGTH,
                PRIVACY_WEIGHT,
                &testing::challenge(LENGTH, PRIVACY_WEIGHT, draws),
            )
        })
        .unwrap();
    assert_eq!(draws, 4);
    out
}
fn originals(s: &mut Server, r: &[[Request; 2]; 2]) -> [Reply; 4] {
    [
        s.evaluate(r[0][0].view()).unwrap(),
        s.evaluate(r[0][1].view()).unwrap(),
        s.evaluate(r[1][0].view()).unwrap(),
        s.evaluate(r[1][1].view()).unwrap(),
    ]
}
fn begin(
    c: &mut Client,
    r: Protocol2Request,
    replies: &[ReplyView<'_>],
) -> Result<(ChallengedRequest, [PrimaryChallenge; 2])> {
    c.begin_request_with(r, replies, |m| primary(m, LENGTH, Event::PrimaryDraw))
}
fn finish(
    c: &mut Client,
    r: ChallengedRequest,
    aux: &[AuxiliaryReplyView<'_>],
) -> Result<AcceptedRequest> {
    c.finish_request_with(r, aux, |m| {
        primary(m, SECONDARY_LENGTH, Event::SecondaryDraw)
    })
}

fn exact_product(matrix: &[u32], input: &[u32]) -> Vec<u32> {
    matrix
        .chunks_exact(DIMENSION)
        .map(|row| {
            (row.iter()
                .zip(input)
                .map(|(&a, &b)| u128::from(a) * u128::from(b))
                .sum::<u128>()
                % u128::from(FIELD)) as u32
        })
        .collect()
}

#[test]
fn dependent_request_matches_exact_oracle_or_releases_nothing() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let idle = c.memory_stats().charged_live_bytes;
    let input = inputs();
    let first =
        std::array::from_fn::<_, BATCH_SIZE, _>(|i| exact_product(&f.matrices[i], &input[0][i]));
    let second =
        std::array::from_fn::<_, BATCH_SIZE, _>(|i| exact_product(&f.matrices[i], &first[i]));
    for fault in [
        None,
        Some("ancestor"),
        Some("late original"),
        Some("late auxiliary"),
    ] {
        let mut draws = 0;
        let mut noise = |m: &Memory| {
            draws += 1;
            Sparse::from_pairs(
                m,
                LENGTH,
                PRIVACY_WEIGHT,
                &testing::challenge(LENGTH, PRIVACY_WEIGHT, draws),
            )
        };
        let (owner, frames) = c
            .issue_dependent_request_with(views(&input)[0], &mut noise)
            .unwrap();
        let initial = frames.map(|frame| s.evaluate(frame.view()).unwrap());
        let mut transport = initial[1].view().values.to_vec();
        if fault == Some("ancestor") {
            transport[0] = (transport[0] + 1) % FIELD;
        }
        let mut right = initial[1].view();
        right.values = &transport;
        testing::begin_fixation_trace();
        let (owner, frames) = c
            .continue_dependent_request_with(owner, &[initial[0].view(), right], &mut noise)
            .unwrap();
        transport.fill(FIELD);
        assert_eq!(testing::take_fixation_trace(), [Event::DependentBatchFixed]);

        let last = frames
            .each_ref()
            .map(|frame| s.evaluate(frame.view()).unwrap());
        let mut transport = last[1].view().values.to_vec();
        if fault == Some("late original") {
            transport[0] = (transport[0] + 1) % FIELD;
        }
        let mut right = last[1].view();
        right.values = &transport;
        testing::begin_fixation_trace();
        let owner = c
            .fix_request_originals(owner, 1, &[last[0].view(), right])
            .unwrap();
        let (owner, challenge) = c
            .challenge_request_with(owner, |m| primary(m, LENGTH, Event::PrimaryDraw))
            .unwrap();
        assert_eq!(
            testing::take_fixation_trace(),
            [
                Event::OriginalsFixed,
                Event::OriginalsFixed,
                Event::PrimaryDraw,
                Event::PrimaryDraw,
            ]
        );

        let aux = challenge.map(|challenge| s.project(challenge.view()).unwrap());
        let mut late_aux = aux[1].view();
        let mut transport = late_aux.values.to_vec();
        if fault == Some("late auxiliary") {
            // Perturb the last challenge's last slot orthogonally to its
            // masked input, preserving the corresponding original equation.
            let masked = frames[1].view().values;
            let base = (REPETITIONS - 1) * SECONDARY_DIMENSION + DIMENSION;
            let j = masked.iter().position(|&v| v != 0).unwrap();
            let k = (j + 1) % DIMENSION;
            let p = u64::from(FIELD);
            transport[base + j] =
                ((u64::from(transport[base + j]) + u64::from(masked[k])) % p) as u32;
            transport[base + k] =
                ((u64::from(transport[base + k]) + p - u64::from(masked[j])) % p) as u32;
            assert_ne!(transport, late_aux.values);
            assert_eq!(
                exact_product(&transport[base..], masked),
                exact_product(&late_aux.values[base..], masked)
            );
        }
        late_aux.values = &transport;
        testing::begin_fixation_trace();
        let result = finish(&mut c, owner, &[aux[0].view(), late_aux]);
        assert_eq!(
            testing::take_fixation_trace(),
            [
                Event::AuxiliaryFixed,
                Event::AuxiliaryFixed,
                Event::SecondaryDraw,
                Event::SecondaryDraw,
            ]
        );
        if fault.is_some() {
            assert!(matches!(result, Err(Error::Rejected)));
        } else {
            let accepted = result.unwrap();
            for (batch, expected) in accepted.batches().iter().zip([&first, &second]) {
                for (output, expected) in batch.outputs().iter().zip(expected) {
                    assert_eq!(output.values(), expected);
                }
            }
        }
        assert!(!c.has_live_window());
    }
    assert_eq!(c.attempts_issued(), 8);
    assert_eq!(c.memory_stats().charged_live_bytes, idle);
}

#[test]
fn dependent_transition_retires_on_bad_binding_entropy_or_duplicate() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (mut foreign, _) = f.roles().unwrap();
    let idle = c.memory_stats().charged_live_bytes;
    for fault in 0..4 {
        let (owner, frames) = c.issue_dependent_request(views(&inputs())[0]).unwrap();
        let first = frames.map(|frame| s.evaluate(frame.view()).unwrap());
        let replies = first.each_ref().map(Reply::view);
        match fault {
            0 => assert!(matches!(
                c.continue_dependent_request_with(owner, &[replies[1], replies[0]], |_| {
                    panic!("noise before first originals fixed")
                }),
                Err(Error::Binding)
            )),
            1 => assert!(matches!(
                foreign.continue_dependent_request_with(owner, &replies, |_| {
                    panic!("noise on foreign client")
                }),
                Err(Error::Binding)
            )),
            2 => assert!(matches!(
                c.continue_dependent_request_with(owner, &replies, |_| Err(Error::Randomness)),
                Err(Error::Randomness)
            )),
            _ => {
                let (owner, _) = c.continue_dependent_request(owner, &replies).unwrap();
                assert!(matches!(
                    c.fix_request_originals(owner, 0, &replies),
                    Err(Error::Binding)
                ));
            }
        }
        assert!(!c.has_live_window());
    }
    assert_eq!(c.attempts_issued(), 8);
    assert_eq!(foreign.attempts_issued(), 0);
    assert_eq!(c.memory_stats().charged_live_bytes, idle);
}

#[test]
fn dependent_quote_accounts_for_private_demasks_before_issuing() {
    for short in [false, true] {
        let (mut client, _server) = Fixture::new().roles().unwrap();
        let memory = client.material.memory.clone();
        let ordinary = client.request_allocation_plan().unwrap();
        let dependent = RequestAllocationPlan::quote_dependent(&memory).unwrap();
        assert!(
            dependent.additional_bytes() - ordinary.additional_bytes()
                >= BATCH_SIZE * DIMENSION * size_of::<u32>()
        );
        let stats = memory.stats();
        let _occupied = memory
            .reserve(stats.ceiling_bytes - dependent.quoted_peak_bytes() + usize::from(short))
            .unwrap();
        let mut entropy = false;
        let result = client.issue_dependent_request_with(views(&inputs())[0], |memory| {
            entropy = true;
            Sparse::from_pairs(
                memory,
                LENGTH,
                PRIVACY_WEIGHT,
                &testing::challenge(LENGTH, PRIVACY_WEIGHT, 1),
            )
        });
        if short {
            assert!(matches!(result, Err(Error::Allocation)));
            assert!(!entropy);
        } else {
            assert!(result.is_ok());
            assert!(entropy);
        }
        drop(result);
        assert_eq!(client.attempts_issued(), 2);
        assert!(!client.has_live_window());
    }
}

#[test]
fn four_generated_nonzero_products_atomic_acceptance_and_global_events() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let x = inputs();
    let (r, frames) = fixed_issue(&mut c, &x);
    assert_eq!(c.attempts_issued(), 2);
    assert_eq!(frames[1][0].header.attempt, frames[0][0].header.attempt + 1);
    assert!(s.evaluate(frames[0][0].view()).is_ok());
    // This first frame was spent by the preceding call; build a fresh request.
    drop(r);
    drop(frames);
    let (r, frames) = fixed_issue(&mut c, &x);
    testing::begin_fixation_trace();
    let mut r = r;
    for (ordinal, [left, right]) in frames.iter().enumerate() {
        let left = s.evaluate(left.view()).unwrap();
        let right = s.evaluate(right.view()).unwrap();
        r = c
            .fix_request_originals(r, ordinal, &[left.view(), right.view()])
            .unwrap();
    }
    let (mut r, p) = c
        .challenge_request_with(r, |m| primary(m, LENGTH, Event::PrimaryDraw))
        .unwrap();
    assert_eq!(
        testing::take_fixation_trace(),
        vec![
            Event::OriginalsFixed,
            Event::OriginalsFixed,
            Event::PrimaryDraw,
            Event::PrimaryDraw
        ]
    );
    testing::begin_fixation_trace();
    for (ordinal, challenge) in p.iter().enumerate() {
        let aux = s.project(challenge.view()).unwrap();
        r = c.fix_request_auxiliary(r, ordinal, aux.view()).unwrap();
    }
    assert!(matches!(s.project(p[0].view()), Err(Error::Replay)));
    let accepted = c
        .verify_request_with(r, |m| primary(m, SECONDARY_LENGTH, Event::SecondaryDraw))
        .unwrap();
    assert_eq!(
        testing::take_fixation_trace(),
        vec![
            Event::AuxiliaryFixed,
            Event::AuxiliaryFixed,
            Event::SecondaryDraw,
            Event::SecondaryDraw
        ]
    );
    for (batch, accepted) in accepted.batches().iter().enumerate() {
        for (slot, out) in accepted.outputs().iter().enumerate() {
            let expected = exact_product(&f.matrices[slot], &x[batch][slot]);
            assert_eq!(out.values(), expected);
        }
    }
    assert!(!c.has_live_window());
    assert!(c.memory_stats().charged_peak_bytes <= super::super::super::ALLOCATION_CEILING);
}

#[test]
fn staged_incomplete_duplicate_or_skipped_originals_burn_without_primary_draws() {
    for bad in [None, Some(0), Some(2)] {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let first = [replies[0].view(), replies[1].view()];
        let r = c.fix_request_originals(r, 0, &first).unwrap();
        match bad {
            Some(ordinal) => assert!(matches!(
                c.fix_request_originals(r, ordinal, &first),
                Err(Error::Binding)
            )),
            None => assert!(matches!(
                c.challenge_request_with(r, |_| panic!("primary on incomplete pass")),
                Err(Error::Shape)
            )),
        }
        assert_eq!(c.attempts_issued(), 2);
        assert!(!c.has_live_window());
    }
}

#[test]
fn staged_incomplete_auxiliary_pass_burns_without_secondary_draws() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let (r, primary) = begin(&mut c, r, &replies.each_ref().map(Reply::view)).unwrap();
    let aux = s.project(primary[0].view()).unwrap();
    let r = c.fix_request_auxiliary(r, 0, aux.view()).unwrap();
    assert!(matches!(
        c.verify_request_with(r, |_| panic!("secondary on incomplete pass")),
        Err(Error::Shape)
    ));
    assert_eq!(c.attempts_issued(), 2);
    assert!(!c.has_live_window());
}

#[test]
fn staged_barriers_reject_other_client_after_complete_fixation() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (mut other, _) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let r = c
        .fix_request_originals(r, 0, &[replies[0].view(), replies[1].view()])
        .unwrap();
    let r = c
        .fix_request_originals(r, 1, &[replies[2].view(), replies[3].view()])
        .unwrap();
    assert!(matches!(
        other.challenge_request_with(r, |_| panic!("primary on other client")),
        Err(Error::Binding)
    ));
    assert!(!c.has_live_window());

    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let (mut r, primary) = begin(&mut c, r, &replies.each_ref().map(Reply::view)).unwrap();
    for (ordinal, challenge) in primary.iter().enumerate() {
        let aux = s.project(challenge.view()).unwrap();
        r = c.fix_request_auxiliary(r, ordinal, aux.view()).unwrap();
    }
    assert!(matches!(
        other.verify_request_with(r, |_| panic!("secondary on other client")),
        Err(Error::Binding)
    ));
    assert_eq!(c.attempts_issued(), 4);
    assert_eq!(other.attempts_issued(), 0);
    assert!(!c.has_live_window());
}

#[test]
fn tampering_either_original_batch_releases_no_outputs() {
    for bad in [0, 2] {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let mut changed = replies[bad].view().values.to_vec();
        changed[0] = (changed[0] + 1) % FIELD;
        let mut rv: Vec<_> = replies.iter().map(Reply::view).collect();
        rv[bad].values = &changed;
        let (r, p) = begin(&mut c, r, &rv).unwrap();
        let a = [
            s.project(p[0].view()).unwrap(),
            s.project(p[1].view()).unwrap(),
        ];
        let result = finish(&mut c, r, &[a[0].view(), a[1].view()]);
        assert!(matches!(result, Err(Error::Rejected)));
        assert!(!c.has_live_window());
    }
}

#[test]
fn tampering_either_auxiliary_batch_releases_no_outputs() {
    for bad in 0..2 {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let (r, p) = begin(
            &mut c,
            r,
            &replies.iter().map(Reply::view).collect::<Vec<_>>(),
        )
        .unwrap();
        let a = [
            s.project(p[0].view()).unwrap(),
            s.project(p[1].view()).unwrap(),
        ];
        let mut changed = a[bad].view().values.to_vec();
        changed[0] = (changed[0] + 1) % FIELD;
        let mut av = [a[0].view(), a[1].view()];
        av[bad].values = &changed;
        assert!(matches!(finish(&mut c, r, &av), Err(Error::Rejected)));
        assert!(!c.has_live_window());
    }
}

#[test]
fn wrong_order_session_omission_and_duplicate_retire_without_primary_entropy() {
    for bad in 0..4 {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let mut rv: Vec<_> = replies.iter().map(Reply::view).collect();
        match bad {
            0 => rv.swap(0, 2),
            1 => rv[0].header.session[0] ^= 1,
            2 => {
                rv.pop();
            }
            _ => rv[3] = rv[0],
        }
        assert!(c
            .begin_request_with(r, &rv, |_| panic!(
                "primary before valid complete originals"
            ))
            .is_err());
        assert!(!c.has_live_window());
        assert_eq!(c.attempts_issued(), 2);
    }
}

#[test]
fn wrong_auxiliary_order_refuses_before_secondary_entropy() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let (r, p) = begin(
        &mut c,
        r,
        &replies.iter().map(Reply::view).collect::<Vec<_>>(),
    )
    .unwrap();
    let a = [
        s.project(p[0].view()).unwrap(),
        s.project(p[1].view()).unwrap(),
    ];
    assert!(matches!(
        c.finish_request_with(r, &[a[1].view(), a[0].view()], |_| panic!(
            "secondary before complete valid auxiliaries"
        )),
        Err(Error::Binding)
    ));
    assert!(!c.has_live_window());
}

#[test]
fn drop_busy_entropy_failure_and_attempt_limit_preserve_single_counter() {
    let f = Fixture::new();
    let (mut c, _s) = f.roles().unwrap();
    let x = inputs();
    let (r, _) = fixed_issue(&mut c, &x);
    assert!(matches!(
        c.issue_request_with(views(&x), |_| panic!("busy entropy")),
        Err(Error::Busy)
    ));
    assert_eq!(c.attempts_issued(), 4);
    assert!(c.has_live_window());
    drop(r);
    assert!(!c.has_live_window());
    assert!(matches!(
        c.issue_request_with(views(&x), |_| Err(Error::Randomness)),
        Err(Error::Randomness)
    ));
    assert_eq!(c.attempts_issued(), 6);
    assert!(!c.has_live_window());
    c.control.issued.store(MAX_ATTEMPTS - 1, Ordering::Release);
    assert!(matches!(
        c.issue_request_with(views(&x), |_| panic!("attempt limit entropy")),
        Err(Error::Attempts)
    ));
    let (q, _) = c.issue_query(0, &x[0][0]).unwrap();
    drop(q);
    assert_eq!(c.attempts_issued(), MAX_ATTEMPTS);
}

#[test]
fn complete_quote_exact_fit_one_short_and_no_entropy_before_refusal() {
    for short in [false, true] {
        let f = Fixture::new();
        let (mut c, _s) = f.roles().unwrap();
        let memory = c.material.memory.clone();
        let plan = c.request_allocation_plan().unwrap();
        let stats = c.memory_stats();
        let blocker = memory
            .reserve(
                stats.ceiling_bytes - stats.charged_live_bytes - plan.additional_bytes()
                    + usize::from(short),
            )
            .unwrap();
        let mut entropy = false;
        let result = c.issue_request_with(views(&inputs()), |m| {
            entropy = true;
            Sparse::from_pairs(
                m,
                LENGTH,
                PRIVACY_WEIGHT,
                &testing::challenge(LENGTH, PRIVACY_WEIGHT, 1),
            )
        });
        if short {
            assert!(matches!(result, Err(Error::Allocation)));
            assert!(!entropy);
        } else {
            assert!(result.is_ok());
            assert!(entropy);
        }
        drop(blocker);
        assert_eq!(c.attempts_issued(), 2);
    }
}

#[test]
fn original_copy_allocation_failure_consumes_whole_request_without_challenges() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let memory = c.material.memory.clone();
    let stats = c.memory_stats();
    let blocker = memory
        .reserve(stats.ceiling_bytes - stats.charged_live_bytes)
        .unwrap();
    assert!(matches!(
        c.begin_request_with(
            r,
            &replies.iter().map(Reply::view).collect::<Vec<_>>(),
            |_| panic!("copy failure sampled primary")
        ),
        Err(Error::Allocation)
    ));
    assert!(!c.has_live_window());
    drop(blocker);
}

#[test]
fn dropped_challenged_request_does_not_restore_ordinals() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let (r, _) = begin(
        &mut c,
        r,
        &replies.iter().map(Reply::view).collect::<Vec<_>>(),
    )
    .unwrap();
    drop(r);
    assert!(!c.has_live_window());
    assert_eq!(c.attempts_issued(), 2);
}

#[test]
fn every_partial_noise_failure_cleans_before_releasing_the_window() {
    for fail_at in 0..4 {
        let f = Fixture::new();
        let (mut c, _s) = f.roles().unwrap();
        let before = c.memory_stats().charged_live_bytes;
        let mut draws = 0;
        let result = c.issue_request_with(views(&inputs()), |memory| {
            if draws == fail_at {
                return Err(Error::Randomness);
            }
            draws += 1;
            Sparse::from_pairs(
                memory,
                LENGTH,
                PRIVACY_WEIGHT,
                &testing::challenge(LENGTH, PRIVACY_WEIGHT, draws),
            )
        });
        assert!(matches!(result, Err(Error::Randomness)));
        assert_eq!(draws, fail_at);
        assert!(!c.has_live_window());
        assert_eq!(c.attempts_issued(), 2);
        assert_eq!(c.memory_stats().charged_live_bytes, before);
    }
}

#[test]
fn invalid_input_burns_two_without_entropy_and_cannot_change_shape_or_field() {
    for bad in 0..2 {
        let f = Fixture::new();
        let (mut c, _s) = f.roles().unwrap();
        let mut x = inputs();
        if bad == 0 {
            x[1][1].pop();
        } else {
            x[1][1][0] = FIELD;
        }
        let result = c.issue_request_with(views(&x), |_| panic!("invalid input reached entropy"));
        assert!(matches!(result, Err(Error::Shape) | Err(Error::Field)));
        assert_eq!(c.attempts_issued(), 2);
        assert!(!c.has_live_window());
    }
}

#[test]
fn auxiliary_copy_allocation_failure_is_atomic_and_precedes_secondary() {
    let f = Fixture::new();
    let (mut c, mut s) = f.roles().unwrap();
    let (r, frames) = fixed_issue(&mut c, &inputs());
    let replies = originals(&mut s, &frames);
    let (r, p) = begin(
        &mut c,
        r,
        &replies.iter().map(Reply::view).collect::<Vec<_>>(),
    )
    .unwrap();
    let a = [
        s.project(p[0].view()).unwrap(),
        s.project(p[1].view()).unwrap(),
    ];
    let memory = c.material.memory.clone();
    let stats = c.memory_stats();
    let blocker = memory
        .reserve(stats.ceiling_bytes - stats.charged_live_bytes)
        .unwrap();
    let result = c.finish_request_with(r, &[a[0].view(), a[1].view()], |_| {
        panic!("copy failure sampled secondary")
    });
    assert!(matches!(result, Err(Error::Allocation)));
    assert!(!c.has_live_window());
    assert_eq!(c.attempts_issued(), 2);
    drop(blocker);
}

#[test]
fn secondary_entropy_failure_never_yields_a_first_accepted_batch() {
    for fail_at in 0..2 {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let (r, p) = begin(
            &mut c,
            r,
            &replies.iter().map(Reply::view).collect::<Vec<_>>(),
        )
        .unwrap();
        let a = [
            s.project(p[0].view()).unwrap(),
            s.project(p[1].view()).unwrap(),
        ];
        let mut draws = 0;
        let result = c.finish_request_with(r, &[a[0].view(), a[1].view()], |m| {
            if draws == fail_at {
                return Err(Error::Randomness);
            }
            draws += 1;
            primary(m, SECONDARY_LENGTH, Event::SecondaryDraw)
        });
        assert!(matches!(result, Err(Error::Randomness)));
        assert!(!c.has_live_window());
        assert_eq!(c.attempts_issued(), 2);
    }
}

#[test]
fn either_primary_entropy_failure_retires_both_batches() {
    for fail_at in 0..2 {
        let f = Fixture::new();
        let (mut c, mut s) = f.roles().unwrap();
        let (r, frames) = fixed_issue(&mut c, &inputs());
        let replies = originals(&mut s, &frames);
        let mut draws = 0;
        let result = c.begin_request_with(
            r,
            &replies.iter().map(Reply::view).collect::<Vec<_>>(),
            |m| {
                if draws == fail_at {
                    return Err(Error::Randomness);
                }
                draws += 1;
                primary(m, LENGTH, Event::PrimaryDraw)
            },
        );
        assert!(matches!(result, Err(Error::Randomness)));
        assert!(!c.has_live_window());
        assert_eq!(c.attempts_issued(), 2);
    }
}

#[test]
fn whole_lifecycle_at_minimum_admissible_publication_cap_without_padding() {
    use super::super::super::{preprocess, AllocationPlan};
    let minimum = AllocationPlan::bounded().unwrap().planned_peak_bytes();
    assert!(matches!(
        AllocationPlan::for_shape(DIMENSION, DIMENSION, BATCH_SIZE, minimum - 1),
        Err(Error::Allocation)
    ));
    let plan = AllocationPlan::for_shape(DIMENSION, DIMENSION, BATCH_SIZE, minimum).unwrap();
    let f = Fixture::new();
    let (mut c, mut s) = preprocess(plan, f.source())
        .unwrap()
        .validate(f.source())
        .unwrap()
        .split()
        .unwrap();
    let x = inputs();
    let (r, frames) = fixed_issue(&mut c, &x);
    let replies = originals(&mut s, &frames);
    let (r, p) = begin(
        &mut c,
        r,
        &replies.iter().map(Reply::view).collect::<Vec<_>>(),
    )
    .unwrap();
    let a = [
        s.project(p[0].view()).unwrap(),
        s.project(p[1].view()).unwrap(),
    ];
    let accepted = finish(&mut c, r, &[a[0].view(), a[1].view()]).unwrap();
    assert_eq!(
        accepted
            .batches()
            .iter()
            .map(|b| b.outputs().len())
            .sum::<usize>(),
        4
    );
    assert!(!c.has_live_window());
    assert_eq!(c.attempts_issued(), 2);
    let stats = c.memory_stats();
    assert_eq!(stats.ceiling_bytes, minimum);
    assert!(stats.charged_peak_bytes <= minimum);
    println!("D45 full lifecycle: minimum publication cap {minimum} bytes; charged peak {} bytes; charged live with all four accepted outputs retained {} bytes",stats.charged_peak_bytes,stats.charged_live_bytes);
    // This checks the existing publication floor, NOT an assertion that the
    // conservative request quote is an irrevocable or tight peak reservation.
}
