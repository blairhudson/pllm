//! Consume two independently masked Q24 predecessors without opening either.
use super::*;

/// Out-of-band public source expectations supplied by the authenticated
/// request owner. `handoff` identifies the approved checkpoint/cast contract;
/// the producer IDs identify the two distinct semantic inputs to the add.
/// This pin does not attest checkpoint files or authenticate a request owner.
#[derive(Clone, Copy)]
pub struct SourceProducerPin {
    pub source: [u8; 32],
    pub norm_site: [u8; 32],
    pub handoff: [u8; 32],
    pub predecessors: [[u8; 32]; 2],
    pub guard: u64,
    pub commitment: [u8; 32],
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAMMA: [i16; WIDTH] = [4096; WIDTH];
    const PIN: SourceProducerPin = SourceProducerPin {
        source: [1; 32],
        norm_site: [2; 32],
        handoff: [3; 32],
        predecessors: [[4; 32], [5; 32]],
        guard: GENERATED_ENERGY_GUARD,
        commitment: [0; 32],
    };
    const POSITION: Position = Position {
        plan: [6; 32],
        request: [7; 32],
        session: [8; 32],
        operation: PIN.norm_site,
        first_tensor_index: 9,
        consumer: [10; 32],
        use_ordinal: 1,
    };
    const ISSUANCE: [u8; 32] = [11; 32];

    fn gamma() -> PublicGamma<'static> {
        let commitment =
            PublicGamma::commitment_at_guard(PIN.source, PIN.norm_site, PIN.guard, &GAMMA).unwrap();
        PublicGamma::bind_at_guard(
            PublicGammaPin {
                source: PIN.source,
                norm_site: PIN.norm_site,
                commitment,
            },
            PIN.guard,
            &GAMMA,
        )
        .unwrap()
    }

    #[test]
    fn range_checks_both_rows_and_binds_the_arithmetic() {
        let max = [BOUND - 1; WIDTH];
        let one = [1; WIDTH];
        let two = [2; WIDTH];
        let projection = TiledProjection::new(1, WIDTH, &max, 1, 1).unwrap();
        let residual = TiledProjection::new(1, WIDTH, &one, 1, 1).unwrap();
        let too_wide = TiledProjection::new(1, WIDTH, &two, 1, 1).unwrap();
        let gamma = gamma();
        let pair = [&projection, &residual];
        let pin = SourceProducerPin {
            commitment: PIN.commitment(pair, &gamma).unwrap(),
            ..PIN
        };
        assert!(SourceProducer::new(POSITION, pair, pin, &gamma, ISSUANCE).is_ok());
        assert!(matches!(
            pin.commitment([&projection, &too_wide], &gamma),
            Err(Error::Domain)
        ));
        assert!(matches!(
            SourceProducer::new(POSITION, [&residual, &projection], pin, &gamma, ISSUANCE),
            Err(Error::Context)
        ));
        let foreign = SourceProducerPin {
            handoff: [12; 32],
            ..pin
        };
        assert!(matches!(
            SourceProducer::new(POSITION, pair, foreign, &gamma, ISSUANCE),
            Err(Error::Context)
        ));
    }

    const Q24_PREDECESSORS: [i64; 2] = [-1024, -2048];

    fn completed_tile(row: &mut ProjectionRow<'_, '_>, index: usize, evaluating: bool) {
        // Stand-in for a completed native tile. Only the fixture touches words.
        let mask_word = mask(N) - index as u64;
        let word = if evaluating {
            mask_word.wrapping_add(Q24_PREDECESSORS[index] as u64) & mask(N)
        } else {
            mask_word
        };
        row.evaluating = Some(evaluating);
        row.add([index as u8; 32], &[word; WIDTH]);
    }

    #[test]
    fn consumes_distinct_local_rows_and_adds_in_the_ring() {
        let coeffs = [1; WIDTH];
        let projection = TiledProjection::new(1, WIDTH, &coeffs, 1, 1).unwrap();
        let pair = [&projection; 2];
        let gamma = gamma();
        let pin = SourceProducerPin {
            commitment: PIN.commitment(pair, &gamma).unwrap(),
            ..PIN
        };
        let producer = || SourceProducer::new(POSITION, pair, pin, &gamma, ISSUANCE).unwrap();
        let d = producer();
        let e = producer();
        let mut masks = d.rows().unwrap();
        let mut values = e.rows().unwrap();
        assert_ne!(masks[0].binding, masks[1].binding);
        for (i, (dealer, evaluator)) in masks.iter_mut().zip(&mut values).enumerate() {
            completed_tile(dealer, i, false);
            completed_tile(evaluator, i, true);
        }
        let expected_nonce: [u8; 32] = Sha256::new()
            .chain_update(b"pllm.sigma.role-local-rmsnorm-sum.v1\0")
            .chain_update(d.binding)
            .chain_update(masks[0].nonce.clone().finalize())
            .chain_update(masks[1].nonce.clone().finalize())
            .finalize()
            .into();
        let (dealer, masks) = d.finish(masks, false).unwrap();
        let (evaluator, values) = e.finish(values, true).unwrap();
        assert_eq!(
            (dealer.binding, dealer.nonce),
            (evaluator.binding, evaluator.nonce)
        );
        assert_eq!(dealer.nonce, expected_nonce);
        assert_eq!(dealer.session, POSITION.session);
        assert_eq!(dealer.first, POSITION.first_tensor_index);
        assert_eq!(masks.magic, RESIDUAL_OUTPUT);
        for (&value, &r) in values.masks.iter().zip(masks.masks.iter()) {
            let actual = signed(value.wrapping_sub(r) & mask(N), N);
            assert_eq!(actual, -3072);
            assert_eq!(actual >> SHIFT, -1);
        }
        assert_eq!(
            (Q24_PREDECESSORS[0] >> SHIFT) + (Q24_PREDECESSORS[1] >> SHIFT),
            -2
        );

        let owner = producer();
        let [mut left, mut right] = owner.rows().unwrap();
        completed_tile(&mut left, 0, true);
        completed_tile(&mut right, 1, true);
        assert!(matches!(
            owner.finish([right, left], true),
            Err(Error::Context)
        ));

        // The replacement has the same projection, position and words, but
        // belongs to a different issuance. The first slot has already finished.
        let owner = producer();
        let foreign = SourceProducer::new(POSITION, pair, pin, &gamma, [12; 32]).unwrap();
        let [mut left, mut original] = owner.rows().unwrap();
        let [_, mut replacement] = foreign.rows().unwrap();
        completed_tile(&mut left, 0, true);
        completed_tile(&mut original, 1, true);
        completed_tile(&mut replacement, 1, true);
        assert_eq!(original.words.as_slice(), replacement.words.as_slice());
        assert_ne!(original.binding, replacement.binding);
        assert!(matches!(
            owner.finish([left, replacement], true),
            Err(Error::Context)
        ));

        let owner = producer();
        let [mut left, incomplete] = owner.rows().unwrap();
        completed_tile(&mut left, 0, true);
        assert!(matches!(
            owner.finish([left, incomplete], true),
            Err(Error::Context)
        ));

        for short in 0..2 {
            let owner = producer();
            let mut rows = owner.rows().unwrap();
            for (i, row) in rows.iter_mut().enumerate() {
                completed_tile(row, i, true);
            }
            rows[short].words.truncate(WIDTH - 1);
            assert!(matches!(owner.finish(rows, true), Err(Error::Context)));
        }
    }
}

impl SourceProducerPin {
    /// Bind in projection, residual order. Both inputs use the existing
    /// SiLU/up/public-projection schedule and independent native mask owners.
    /// The product and residual envelopes come from their actual coefficients
    /// and native checked gate/up domains, never from sampled activations.
    pub fn commitment(
        &self,
        projections: [&TiledProjection<'_>; 2],
        gamma: &PublicGamma<'_>,
    ) -> Result<[u8; 32], Error> {
        if [self.source, self.norm_site, self.handoff]
            .into_iter()
            .chain(self.predecessors)
            .any(|value| value == [0; 32])
            || self.predecessors[0] == self.predecessors[1]
            || !gamma.matches_source(self.source, self.norm_site, self.guard)
        {
            return Err(Error::Context);
        }
        let mut bounds = [0; 2];
        let mut hash = Sha256::new()
            .chain_update(b"pllm.sigma.source-producer.q24-add-to-q12-floor.v1\0")
            .chain_update(self.source)
            .chain_update(self.norm_site)
            .chain_update(self.handoff)
            .chain_update(gamma.digest())
            .chain_update(self.guard.to_le_bytes())
            .chain_update([N, OUTPUT_BITS, SHIFT]);
        for ((id, projection), bound) in self
            .predecessors
            .into_iter()
            .zip(projections)
            .zip(&mut bounds)
        {
            if projection.outputs != WIDTH {
                return Err(Error::Domain);
            }
            *bound = SIGNED_MAX - projection.residual_limit;
            hash = hash
                .chain_update(id)
                .chain_update(projection.digest)
                .chain_update(bound.to_le_bytes());
        }
        let [projection, residual] = bounds.map(|bound| {
            let bound = i128::from(bound);
            [-bound, bound]
        });
        super::producer_range::checked_residual_floor(projection, residual)?;
        let sum_bound = bounds[0] + bounds[1];
        let limit = energy_limit(WIDTH, self.guard)?;
        Ok(hash
            .chain_update(sum_bound.to_le_bytes())
            .chain_update(limit.to_le_bytes())
            .finalize()
            .into())
    }
}

/// One role's source-checked schedule, consumed by a managed request slot.
pub struct SourceProducer<'p, 'a> {
    projections: [&'p TiledProjection<'a>; 2],
    pub(super) position: Position,
    issuance: [u8; 32],
    contexts: [Context; 2],
    pub(super) binding: [u8; 32],
    profile: EnergyProfile,
}

impl<'p, 'a> SourceProducer<'p, 'a> {
    pub fn new(
        position: Position,
        projections: [&'p TiledProjection<'a>; 2],
        pin: SourceProducerPin,
        gamma: &PublicGamma<'_>,
        issuance: [u8; 32],
    ) -> Result<Self, Error> {
        if [
            position.plan,
            position.request,
            position.session,
            position.consumer,
            issuance,
        ]
        .contains(&[0; 32])
            || position.operation != pin.norm_site
            || pin.commitment != pin.commitment(projections, gamma)?
            || position
                .first_tensor_index
                .checked_add(projections[0].lanes.max(projections[1].lanes).max(WIDTH) as u64)
                .is_none()
        {
            return Err(Error::Context);
        }
        let hash = Sha256::new()
            .chain_update(b"pllm.sigma.role-local-rmsnorm-producer.v1\0")
            .chain_update(pin.commitment)
            .chain_update(position.plan)
            .chain_update(position.request)
            .chain_update(position.session)
            .chain_update(position.operation)
            .chain_update(position.consumer)
            .chain_update(position.use_ordinal.to_le_bytes())
            .chain_update(position.first_tensor_index.to_le_bytes())
            .chain_update(issuance);
        let binding: [u8; 32] = hash.finalize().into();
        let contexts = [0u8, 1].map(|input| Context {
            plan: binding,
            session: position.session,
            operation: Sha256::new()
                .chain_update(binding)
                .chain_update([input])
                .finalize()
                .into(),
            first_tensor_index: position.first_tensor_index,
        });
        Ok(Self {
            projections,
            position,
            issuance,
            contexts,
            binding,
            profile: EnergyProfile::Source {
                source: pin.source,
                commitment: pin.commitment,
                guard: pin.guard,
                gamma: gamma.digest(),
            },
        })
    }

    pub(super) fn admission<'b>(
        &self,
        principal: Principal,
        budget: &'b arithmetic::Budget,
    ) -> Admission<'b> {
        Admission {
            profile: self.profile,
            ..Admission::new_channel(
                self.position,
                self.projections[0],
                principal,
                self.issuance,
                budget,
            )
        }
    }

    pub(super) fn rows(&self) -> Result<[ProjectionRow<'p, 'a>; 2], Error> {
        let row = |i: usize| {
            self.projections[i].row_with_context(
                self.contexts[i],
                Layout::Unfused,
                MaterialEncoding::Seeded,
            )
        };
        Ok([row(0)?, row(1)?])
    }

    pub(super) fn finish(
        self,
        rows: [ProjectionRow<'p, 'a>; 2],
        evaluating: bool,
    ) -> Result<(Wire, Release), Error> {
        let finish = |i: usize, row: ProjectionRow<'p, 'a>| {
            if !std::ptr::eq(row.projection, self.projections[i])
                || row.binding
                    != binding_with_material(
                        self.contexts[i],
                        self.projections[i].lanes,
                        Layout::Unfused,
                        MaterialEncoding::Seeded,
                    )
            {
                return Err(Error::Context);
            }
            row.finish(evaluating)
        };
        let [projection, residual] = rows;
        super::row_sum::join(
            self.position,
            self.binding,
            [finish(0, projection)?, finish(1, residual)?],
        )
    }
}
