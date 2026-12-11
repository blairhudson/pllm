//! Local generated bridge from the original typed O+skip owners into the
//! retained RMSNorm floor and row-energy stage.
use super::*;
use crate::masked_wire_reference::typed::public_projection_residual::{
    GeneratedTiledProjectionResidualPin, ProjectionResidualDealer, ProjectionResidualRole,
};
use crate::shared_allocation::AllocationContext;

pub struct LocalTiledNormRequest<'b, C: AllocationContext>(Option<Attempt<'b, C>>);

struct Attempt<'b, C: AllocationContext> {
    slots: [Slot<'b>; 3],
    producer: ProjectionResidualDealer<C, 4>,
    #[cfg(all(test, unix))]
    issuance: [u8; 32],
    _lease: Lease<'b>,
}

struct PreparedTiledRow<'b> {
    admissions: [Admission<'b>; 3],
    row: ProducedRow<'b>,
    _attempt: Lease<'b>,
}

impl<'b, C: AllocationContext> LocalTiledNormRequest<'b, C> {
    /// Admit the expected producer from the local generated schedule. The
    /// typed session is request-unique, and the residual's designated consumer
    /// must be this norm site. No external frame can create an admission.
    pub fn admit(
        position: Position,
        expected: &GeneratedTiledProjectionResidualPin,
        producer: ProjectionResidualDealer<C, 4>,
        budgets: [&'b arithmetic::Budget; 3],
    ) -> Result<Self, Error> {
        Self::admit_bound(position, expected, producer, expected.digest(), budgets)
    }

    fn admit_bound(
        position: Position,
        expected: &GeneratedTiledProjectionResidualPin,
        producer: ProjectionResidualDealer<C, 4>,
        producer_pin: [u8; 32],
        [dealer, left, right]: [&'b arithmetic::Budget; 3],
    ) -> Result<Self, Error> {
        let identity = expected.output_tiles[0].identity();
        let source = identity.source().checkpoint();
        if [
            source,
            position.plan,
            position.request,
            position.session,
            position.operation,
            position.consumer,
        ]
        .contains(&[0; 32])
            || position.session != expected.session
            || position.plan != identity.plan()
            || position.operation != expected.recipient
            || position.first_tensor_index != identity.first_tensor_index()
            || !producer.matches_pin(expected)
        {
            return Err(Error::Context);
        }
        let lease = dealer
            .reserve(size_of::<Attempt<'_, C>>())
            .map_err(arithmetic_error)?;
        let mut issuance = [0; 32];
        getrandom::fill(&mut issuance).map_err(|_| Error::Randomness)?;
        let commitment = edge_binding(position, producer_pin, issuance);
        let slot = |budget, principal| Slot {
            admission: Admission {
                position: Some(position),
                source,
                profile: EnergyProfile::Generated { source, commitment },
                principal,
                issuance: None,
                budget,
            },
            expected_backing: commitment,
        };
        let slots = [
            slot(dealer, ROLES[0]),
            slot(left, ROLES[1]),
            slot(right, ROLES[2]),
        ];
        Ok(Self(Some(Attempt {
            slots,
            producer,
            #[cfg(all(test, unix))]
            issuance,
            _lease: lease,
        })))
    }

    /// Consume one scheduled attempt and the paired typed producer. Return
    /// opaque retained energy and floor owners only after bilateral receipt.
    pub fn execute(
        &mut self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<LocalGeneratedEnergy<'b>, Error> {
        let PreparedTiledRow {
            admissions: [_, left, right],
            row,
            _attempt,
        } = self.0.take().ok_or(Error::Consumed)?.prepare(roles)?;
        let [l, r] = row.evaluators;
        let pair = evaluate_pair(
            &row.prepared,
            [(&left, &l.row, l.storage), (&right, &r.row, r.storage)],
        )?;
        drop((l.row, r.row));
        finish_energy(row.prepared, pair)
    }

    #[cfg(all(test, unix))]
    pub(super) fn prepare_managed(
        &mut self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<([Admission<'b>; 3], ProducedRow<'b>, Lease<'b>), Error> {
        let mut attempt = self.0.take().ok_or(Error::Consumed)?;
        for slot in &mut attempt.slots {
            slot.admission.issuance = Some(attempt.issuance);
        }
        let prepared = attempt.prepare(roles)?;
        Ok((prepared.admissions, prepared.row, prepared._attempt))
    }
}

impl<'b, C: AllocationContext> Attempt<'b, C> {
    fn prepare(
        self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<PreparedTiledRow<'b>, Error> {
        let ClaimedTiledRow {
            admissions,
            rows: [(position, wire, backing), left_row, right_row],
            storage: (dealer_storage, [left_storage, right_storage]),
            leases,
            _attempt,
        } = self.claim(roles)?;
        let limit = energy_limit(WIDTH, GENERATED_ENERGY_GUARD)?;
        let prepared =
            admissions[0].prepare_backing(position, wire, backing, limit, dealer_storage)?;
        Ok(PreparedTiledRow {
            admissions,
            row: ProducedRow {
                #[cfg(unix)]
                position,
                prepared,
                evaluators: [
                    ProducedEvaluator {
                        row: left_row,
                        storage: left_storage,
                    },
                    ProducedEvaluator {
                        row: right_row,
                        storage: right_storage,
                    },
                ],
                _rows: leases,
            },
            _attempt,
        })
    }

    fn claim(
        mut self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<ClaimedTiledRow<'b>, Error> {
        let [dealer, left, right] = &mut self.slots;
        let dealer_storage = dealer.admission.reserve_dealer(WIDTH)?;
        let left_storage = left.admission.reserve_evaluator(WIDTH)?;
        let right_storage = right.admission.reserve_evaluator(WIDTH)?;
        let allocate = |slot: &Slot<'b>| {
            let budget = slot.admission.budget;
            let lease = budget
                .reserve(WIDTH * size_of::<u64>())
                .map_err(arithmetic_error)?;
            let mut row = Zeroizing::new(
                crate::shared_allocation::allocate(WIDTH, budget).map_err(arithmetic_error)?,
            );
            row.resize(WIDTH, 0);
            Ok::<_, Error>((row, lease))
        };
        let [(d, d_lease), (l, l_lease), (r, r_lease)] =
            [allocate(dealer)?, allocate(left)?, allocate(right)?];
        let mut rows = [d, l, r];
        let nonce = self
            .producer
            .into_retained_q24(roles, &mut rows)
            .map_err(arithmetic_error)?;
        let accept = |slot: &mut Slot<'b>, masks| {
            let position = slot.admission.position.ok_or(Error::Consumed)?;
            let binding = slot.expected_backing;
            slot.accept(Produced {
                principal: slot.admission.principal,
                wire: Wire {
                    binding,
                    nonce,
                    session: position.session,
                    first: position.first_tensor_index,
                },
                backing: Release {
                    binding,
                    nonce,
                    masks,
                    magic: RESIDUAL_OUTPUT,
                },
            })
        };
        let [d, l, r] = rows;
        let dealer_row = accept(dealer, d)?;
        let left_row = accept(left, l)?;
        let right_row = accept(right, r)?;
        Ok(ClaimedTiledRow {
            admissions: self.slots.map(|slot| slot.admission),
            rows: [dealer_row, left_row, right_row],
            storage: (dealer_storage, [left_storage, right_storage]),
            leases: [d_lease, l_lease, r_lease],
            _attempt: self._lease,
        })
    }
}

struct ClaimedTiledRow<'b> {
    admissions: [Admission<'b>; 3],
    rows: [(Position, Wire, Release); 3],
    storage: (DealerStorage<'b>, [EvaluatorStorage<'b>; 2]),
    leases: [Lease<'b>; 3],
    _attempt: Lease<'b>,
}

#[cfg(test)]
thread_local! {
    static DROP_COMPLETION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn drop_test_completion() -> bool {
    DROP_COMPLETION.with(|drop| drop.replace(false))
}

#[cfg(test)]
mod range_gate;
#[cfg(test)]
mod retention;
#[cfg(test)]
mod tests;
#[cfg(all(test, unix))]
pub(super) use tests::producer_at_source;
