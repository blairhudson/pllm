//! Generated fixture conformance through both protected RMSNorm floors.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::control::{
    AcceptedGamma, GammaPosition, IndexPosition, InversePosition, NormalizationPosition,
    ProductPosition, PublicGamma, PublicGammaPin, TruncationPosition,
};

pub(super) const GAMMA: [i16; 8] = [13312, -32768, 4095, -2047, 0, 1, -1, 4096];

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

pub(super) fn issue<'b>(
    row: AcceptedPair<'b, Link>,
    schedule: NormSchedule,
    budget: &'b arithmetic::Budget,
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
    let mut dealer = normalization.issue_gamma(&gamma, next.gamma)?;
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
    let next = Successors::new(schedule);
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
        .stage_gamma(&gamma, next.gamma, peer, Peer::exchange)?;
    assert!(budget.used_bytes() > size_of::<Peer<'_>>() + row_frame_bytes()?);
    println!(
        "generated RMSNorm evaluator {} logical peak: {}",
        peer.role,
        budget.admitted_peak_bytes()
    );
    if terminal {
        output.terminal_oracle(TERMINAL).map(Some)
    } else {
        output.wait_for_retirement()?;
        Ok(None)
    }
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
