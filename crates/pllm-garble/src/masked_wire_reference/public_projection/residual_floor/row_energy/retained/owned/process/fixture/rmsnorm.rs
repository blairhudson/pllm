//! Generated fixture conformance through both protected RMSNorm floors.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::control::{
    AcceptedGamma, GammaPosition, IndexPosition, InversePosition, NormalizationPosition,
    ProductPosition, PublicGamma, PublicGammaPin, TruncationPosition,
};

pub(super) const GAMMA: [i16; 8] = [13312, -32768, 4095, -2047, 0, 1, -1, 4096];

static PAIR_WEIGHTS: [[i16; WIDTH]; 2] = {
    let tiles = [[3, -5, 7, -11], [-13, 17, -19, 23]];
    let mut weights = [[0; WIDTH]; 2];
    let mut lane = 0;
    while lane < WIDTH {
        weights[0][lane] = tiles[0][lane / 256];
        weights[1][lane] = tiles[1][lane / 256];
        lane += 1;
    }
    weights
};

static SUCCESSOR_WEIGHTS: [[i16; WIDTH]; 2] = {
    let tiles = [[2, -3, 4, -6], [-8, 10, -11, 13]];
    let mut weights = [[0; WIDTH]; 2];
    let mut lane = 0;
    while lane < WIDTH {
        weights[0][lane] = tiles[0][lane / 256];
        weights[1][lane] = tiles[1][lane / 256];
        lane += 1;
    }
    weights[0][1] = 159;
    weights[1][1] = -236;
    weights
};

#[derive(Clone, Copy)]
pub(super) struct NormSchedule {
    pub(super) position: Position,
    pub(super) source: [u8; 32],
    pub(super) guard: u64,
    pub(super) next: IntervalPosition,
}

impl From<Schedule> for NormSchedule {
    fn from(schedule: Schedule) -> Self {
        Self {
            position: schedule.position,
            source: schedule.pin.source,
            guard: schedule.pin.guard,
            next: schedule.next,
        }
    }
}

struct Successors {
    product: ProductPosition,
    truncation: TruncationPosition,
    index: IndexPosition,
    inverse: InversePosition,
    normalization: NormalizationPosition,
    gamma: GammaPosition,
}

impl Successors {
    fn new(schedule: NormSchedule) -> Self {
        let issuance = |stage: &[u8]| {
            Sha256::new()
                .chain_update(b"generated-width-896-process/rmsnorm/v1\0")
                .chain_update(schedule.next.issuance)
                .chain_update(stage)
                .finalize()
                .into()
        };
        Self {
            product: ProductPosition {
                issuance: issuance(b"product"),
                output_wire: [24; 32],
            },
            truncation: TruncationPosition {
                issuance: issuance(b"tr50,42"),
                output_wire: [25; 32],
            },
            index: IndexPosition {
                issuance: issuance(b"index"),
                output_wire: [26; 32],
            },
            inverse: InversePosition {
                issuance: issuance(b"inverse"),
                output_wire: [27; 32],
            },
            normalization: NormalizationPosition {
                issuance: issuance(b"normalization"),
                output_wire: [28; 32],
            },
            gamma: GammaPosition {
                issuance: issuance(b"gamma"),
                output_wire: [29; 32],
            },
        }
    }
}

fn gamma_codes() -> [i16; WIDTH] {
    std::array::from_fn(|lane| GAMMA[lane % GAMMA.len()])
}

fn bind_gamma(schedule: NormSchedule, codes: &[i16; WIDTH]) -> Result<PublicGamma<'_>, Error> {
    // Every principal supplies its own pin from the immutable local fixture.
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let norm_site = Sha256::digest(b"layer.1.input_norm").into();
    if schedule.source != source || schedule.position.operation != norm_site {
        return Err(Error::Context);
    }
    PublicGamma::bind_at_guard(
        PublicGammaPin {
            source,
            norm_site,
            commitment: PublicGamma::commitment_at_guard(
                source,
                norm_site,
                GENERATED_ENERGY_GUARD,
                &gamma_codes(),
            )?,
        },
        schedule.guard,
        codes,
    )
}

fn accept_once<T>(mut accept: impl FnMut() -> Result<T, Error>) -> Result<T, Error> {
    let accepted = accept();
    assert!(matches!(accept(), Err(Error::Consumed)));
    accepted
}

fn gamma_position(schedule: NormSchedule, reissued: bool) -> GammaPosition {
    let mut next = Successors::new(schedule).gamma;
    if reissued {
        next.issuance = Sha256::new()
            .chain_update(b"generated-width-896-process/gamma-reissue/v1\0")
            .chain_update(next.issuance)
            .finalize()
            .into();
    }
    next
}

pub(super) fn issue<'b>(
    row: AcceptedPair<'b, Link>,
    schedule: NormSchedule,
    budget: &'b arithmetic::Budget,
) -> Result<AcceptedGamma<'b, Link>, Error> {
    issue_gamma(row, schedule, budget, false)
}

pub(super) fn issue_gamma<'b>(
    row: AcceptedPair<'b, Link>,
    schedule: NormSchedule,
    budget: &'b arithmetic::Budget,
    reissued: bool,
) -> Result<AcceptedGamma<'b, Link>, Error> {
    let next = Successors::new(schedule);
    let coefficients = gamma_codes();
    let gamma = bind_gamma(schedule, &coefficients)?;
    let mut interval = row.issue_interval(schedule.next)?;
    let interval = accept_once(|| interval.accept())?;
    let mut product = interval.issue_product(next.product)?;
    let product = accept_once(|| product.accept())?;
    let mut truncation = product.issue_truncation(next.truncation)?;
    let truncation = accept_once(|| truncation.accept())?;
    let mut index = truncation.issue_index(next.index)?;
    let index = accept_once(|| index.accept())?;
    let mut inverse = index.issue_inverse(next.inverse)?;
    let inverse = accept_once(|| inverse.accept())?;
    let mut normalization = inverse.issue_normalization(next.normalization)?;
    let normalization = accept_once(|| normalization.accept())?;
    let mut dealer = normalization.issue_gamma(&gamma, gamma_position(schedule, reissued))?;
    assert!(budget.used_bytes() > 0);
    let result = accept_once(|| dealer.accept());
    println!(
        "generated RMSNorm dealer logical peak: {}",
        budget.admitted_peak_bytes()
    );
    result
}

pub(super) fn evaluate(
    row: PrivateStage<'_, Link>,
    peer: &mut Peer<'_>,
    schedule: NormSchedule,
    budget: &arithmetic::Budget,
    terminal: bool,
) -> Result<Option<Zeroizing<Vec<u64>>>, Error> {
    evaluate_gamma(row, peer, schedule, budget, terminal, None)
}

fn evaluate_gamma(
    row: PrivateStage<'_, Link>,
    peer: &mut Peer<'_>,
    schedule: NormSchedule,
    budget: &arithmetic::Budget,
    terminal: bool,
    pair_case: Option<&str>,
) -> Result<Option<Zeroizing<Vec<u64>>>, Error> {
    let next = Successors::new(schedule);
    let reissued = pair_case == Some(PAIR_REISSUE);
    let coefficients = gamma_codes();
    let gamma = bind_gamma(schedule, &coefficients)?;
    let output = row
        .read_interval(schedule.next)?
        .evaluate(peer, Peer::exchange)?
        .stage()?
        .stage_product(next.product, peer, Peer::exchange)?
        .stage_truncation(next.truncation, peer, Peer::exchange)?
        .stage_index(next.index, peer, Peer::exchange)?
        .stage_inverse(next.inverse, peer, Peer::exchange)?
        .stage_normalization(next.normalization, peer, Peer::exchange)?
        .stage_gamma(
            &gamma,
            gamma_position(schedule, reissued),
            peer,
            Peer::exchange,
        )?;
    assert!(budget.used_bytes() > size_of::<Peer<'_>>() + row_frame_bytes()?);
    println!(
        "generated RMSNorm evaluator {} logical peak: {}",
        peer.role,
        budget.admitted_peak_bytes()
    );
    if let Some(case) = pair_case {
        let [gate, up] = &PAIR_WEIGHTS;
        let mut position = schedule.position;
        let mut role = peer.role;
        // Role 1 still authorizes only the original gamma issuance. The
        // replacement above actually executes with the same inputs and codes.
        let expected_next = gamma_position(schedule, reissued && role == 0);
        let mut expected_gamma = bind_gamma(schedule, &coefficients)?;
        if role == 1 {
            match case {
                PAIR_SOURCE => {
                    let source = [66; 32];
                    let norm_site = position.operation;
                    expected_gamma = PublicGamma::bind_at_guard(
                        PublicGammaPin {
                            source,
                            norm_site,
                            commitment: PublicGamma::commitment_at_guard(
                                source,
                                norm_site,
                                schedule.guard,
                                &coefficients,
                            )?,
                        },
                        schedule.guard,
                        &coefficients,
                    )?;
                }
                PAIR_ROW => position.first_tensor_index += 1,
                PAIR_ROLE => role = 0,
                _ => {}
            }
        }
        let short = (case == PAIR_SHORT).then(|| fill_pair_budget(budget));
        let scanned = Cell::new(false);
        let retired = Cell::new(None);
        if successor_case(case) {
            let [gate, up] = &SUCCESSOR_WEIGHTS;
            let result = output.pair_successor_stand_in(
                position,
                &expected_gamma,
                expected_next,
                [gate, up],
                role,
                peer,
                Peer::exchange,
                &scanned,
                &retired,
            );
            assert!(scanned.get());
            assert_eq!(retired.get(), Some(true), "{case}: evaluator {role}");
            if let Some(mock) = mock_pair::Case::from_name(case) {
                if mock.expects_import(role) {
                    result?;
                } else {
                    assert!(
                        matches!(result, Err(Error::Context)),
                        "{case}: evaluator {role}"
                    );
                }
            } else if matches!(case, PAIR_ACK_LOSS | PAIR_ACK_ROLE | PAIR_ACK_BINDING) {
                assert!(matches!(result, Err(Error::Context)));
            } else {
                result?;
            }
            return Ok(None);
        }
        let result = output.pair_terminal_oracle(
            position,
            &expected_gamma,
            expected_next,
            [gate, up],
            role,
            peer,
            Peer::exchange,
            &scanned,
            &retired,
        );
        drop(short);
        if case == PAIR_SHORT {
            assert!(!scanned.get(), "evaluator {} scanned", peer.role);
            assert!(matches!(result, Err(Error::Resource)));
            return Ok(None);
        }
        if matches!(case, PAIR | PAIR_LATE | PAIR_TERMINAL_LOSS) {
            assert!(scanned.get(), "evaluator {} did not scan", peer.role);
            assert_eq!(retired.get(), Some(true), "{case}: evaluator {}", peer.role);
        }
        if case == PAIR || (case == PAIR_TERMINAL_LOSS && peer.role == 0) {
            let words = result?;
            write_oracle(words.iter());
        } else {
            assert!(
                matches!(result, Err(Error::Context)),
                "{case}: role {}",
                peer.role
            );
        }
        Ok(None)
    } else if terminal {
        output.terminal_oracle(TERMINAL).map(Some)
    } else {
        output.wait_for_retirement()?;
        Ok(None)
    }
}

pub(super) fn evaluate_pair(
    row: PrivateStage<'_, Link>,
    peer: &mut Peer<'_>,
    schedule: NormSchedule,
    budget: &arithmetic::Budget,
    case: &str,
) -> Result<(), Error> {
    evaluate_gamma(row, peer, schedule, budget, false, Some(case)).map(|_| ())
}

pub(super) fn issue_pair(
    owner: AcceptedGamma<'_, Link>,
    schedule: NormSchedule,
    reissued: bool,
    scanned: &Cell<bool>,
    retired: &Cell<Option<bool>>,
) -> Result<Zeroizing<[u64; 2]>, Error> {
    let gamma_codes = gamma_codes();
    let expected = bind_gamma(schedule, &gamma_codes)?;
    let [gate, up] = &PAIR_WEIGHTS;
    owner.pair_terminal_oracle(
        schedule.position,
        &expected,
        gamma_position(schedule, reissued),
        [gate, up],
        scanned,
        retired,
    )
}

pub(super) fn issue_successor_stand_in(
    owner: AcceptedGamma<'_, Link>,
    schedule: NormSchedule,
    scanned: &Cell<bool>,
    retired: &Cell<Option<bool>>,
    on_admitted: &dyn Fn(),
) -> Result<(), Error> {
    let gamma_codes = gamma_codes();
    let expected = bind_gamma(schedule, &gamma_codes)?;
    let [gate, up] = &SUCCESSOR_WEIGHTS;
    owner.pair_successor_stand_in(
        schedule.position,
        &expected,
        gamma_position(schedule, false),
        [gate, up],
        scanned,
        retired,
        on_admitted,
    )
}

pub(super) fn compare(words: [u64; WIDTH], masks: &[u64]) {
    let floor = [-2_i64, -1, 0, 1];
    let energy = 15_032 + (WIDTH / floor.len()) as i64 * floor.iter().map(|x| x * x).sum::<i64>();
    let exponent = (energy as u64).ilog2();
    let bucket = 1_i64 << exponent;
    let multiplier = 1_i64 << (49 - exponent);
    let mantissa = 128 * energy / bucket;
    let index = (mantissa - 128) * 64 + i64::from(exponent);
    let inverse = (((WIDTH as u128) << 55) / (mantissa * bucket) as u128).isqrt() as i64;
    assert_eq!(
        (energy, exponent, multiplier, mantissa, index, inverse),
        (16_376, 13, 1 << 36, 255, 8141, 3_931_097)
    );
    let first = floor.map(|x| (x * inverse).div_euclid(Q12));
    assert_eq!(first, [-1920, -960, 0, 959]);

    assert_eq!(masks.len(), WIDTH);
    let mut different_from_collapsed = 0;
    for (lane, (word, &mask)) in words.into_iter().zip(masks).enumerate() {
        let gamma = i64::from(GAMMA[lane % GAMMA.len()]);
        let x = lane % floor.len();
        let expected = (first[x] * gamma).div_euclid(Q12);
        assert_eq!(expected, [-6240, 7680, 0, -480, 0, -1, 0, 959][lane % 8]);
        assert_eq!(
            signed(word.wrapping_sub(mask) & (RING - 1), OUTPUT_BITS),
            expected,
            "gamma floor at lane {lane}"
        );
        let collapsed = (floor[x] * inverse * gamma).div_euclid(Q12 * Q12);
        different_from_collapsed += usize::from(expected != collapsed);
    }
    assert_eq!(different_from_collapsed, 224);
}
