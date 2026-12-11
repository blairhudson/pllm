//! Generated fixture only. The first floor borrows from a single owning
//! request; no independently usable Q24 or first-norm handle is issued.
use super::*;
use crate::masked_wire_reference::typed::{rmsnorm_down, DealerMaskFor, LocalDealerFor, Ring};
use pllm_core::edge_contract::EdgeDescriptor;

pub(super) struct Schedule<'b> {
    pub(super) commitment: [u8; 32],
    down: Option<Down<'b>>,
}

struct Down<'b> {
    second: Position,
    range: range_gate::RangePin,
    fixture_inputs: Option<rmsnorm_down::Pin>,
    _lease: Lease<'b>,
}

impl<'b> Schedule<'b> {
    pub(super) fn check(
        first: Position,
        second: Position,
        range_binding: [u8; 32],
    ) -> Result<Self, Error> {
        if first.plan != second.plan
            || first.request != second.request
            || first.session != second.session
            || first.first_tensor_index != second.first_tensor_index
            || first.operation == second.operation
            || first.consumer == second.consumer
            || [second.operation, second.consumer].contains(&[0; 32])
            || first.use_ordinal.checked_add(1) != Some(second.use_ordinal)
        {
            return Err(Error::Context);
        }
        let commitment = edge_binding(
            second,
            range_binding,
            Sha256::digest(b"pllm.sigma.generated-retained-o-skip/second-add-operand-1").into(),
        );
        Ok(Self {
            commitment,
            down: None,
        })
    }

    pub(super) fn bind_down<C: AllocationContext>(
        &mut self,
        dealer: &LocalDealerFor<C>,
        second: Position,
        range: range_gate::RangePin,
        edges: [EdgeDescriptor; 2],
        masks: &[DealerMaskFor<C, Ring>; 2],
        budget: &'b arithmetic::Budget,
    ) -> Result<(), Error> {
        if range.down_inputs != 1 {
            return Err(Error::Domain);
        }
        let lease = budget
            .reserve(size_of::<Down<'_>>())
            .map_err(arithmetic_error)?;
        let inputs = rmsnorm_down::Pin::capture(
            dealer,
            edges,
            masks,
            range.down_predecessor,
            second.first_tensor_index,
            range.gate_up,
        )
        .map_err(arithmetic_error)?;
        self.commitment = edge_binding(second, self.commitment, inputs.commitment());
        self.down = Some(Down {
            second,
            range,
            fixture_inputs: Some(inputs),
            _lease: lease,
        });
        Ok(())
    }

    /// Retain the preflighted down schedule without constructing gate/up roots.
    /// The schedule commitment already binds the profile and original owners.
    pub(super) fn retain_down(
        &mut self,
        second: Position,
        range: range_gate::RangePin,
        budget: &'b arithmetic::Budget,
    ) -> Result<(), Error> {
        let lease = budget
            .reserve(size_of::<Down<'_>>())
            .map_err(arithmetic_error)?;
        self.down = Some(Down {
            second,
            range,
            fixture_inputs: None,
            _lease: lease,
        });
        Ok(())
    }
}

pub(super) struct Pending<'b, C: AllocationContext> {
    pub(super) request: LocalTiledNormRequest<'b, C>,
    pub(super) schedule: Schedule<'b>,
}

impl<'b, C: AllocationContext> Pending<'b, C> {
    pub(super) fn complete(
        self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<CompletedRequest<'b>, Error> {
        let ClaimedTiledRow {
            admissions: [dealer, left, right],
            rows,
            storage: (dealer_storage, [left_storage, right_storage]),
            leases,
            _attempt,
        } = self.request.0.ok_or(Error::Consumed)?.claim(roles)?;
        let budgets = [dealer.budget, left.budget, right.budget];
        let original = OriginalQ24 {
            backing: Backings {
                rows,
                _retired: RefundSample { budgets, index: 0 },
            },
            _leases: leases,
            _after_refund: RefundSample { budgets, index: 1 },
            _attempt,
        };
        let addresses = original
            .backing
            .rows
            .each_ref()
            .map(|(_, _, row)| row.masks.as_ptr() as usize);
        let [(position, wire, backing), l, r] = &original.backing.rows;
        let identity = continuation_binding(self.schedule.commitment, wire);
        let prepared = dealer.prepare_borrowed(
            *position,
            floor_wire(wire),
            backing,
            energy_limit(WIDTH, GENERATED_ENERGY_GUARD)?,
            dealer_storage,
        )?;
        let pair = evaluate_pair(
            &prepared,
            [(&left, l, left_storage), (&right, r, right_storage)],
        )?;
        let energy = finish_energy(prepared, pair)?;
        Ok(CompletedRequest(Some(ReadyRequest {
            energy,
            original,
            addresses,
            identity,
            down: self.schedule.down,
        })))
    }
}

pub(super) struct CompletedRequest<'b>(Option<ReadyRequest<'b>>);

fn continuation_binding(schedule: [u8; 32], wire: &Wire) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.sigma.generated-retained-o-skip/continuation.v1\0")
        .chain_update(schedule)
        .chain_update(wire.binding)
        .chain_update(wire.nonce)
        .finalize()
        .into()
}

pub(super) struct ReadyRequest<'b> {
    pub(super) energy: LocalGeneratedEnergy<'b>,
    original: OriginalQ24<'b>,
    pub(super) addresses: [usize; 3],
    identity: [u8; 32],
    down: Option<Down<'b>>,
}

impl ReadyRequest<'_> {
    pub(super) fn rows(&self) -> &[(Position, Wire, Release); 3] {
        &self.original.backing.rows
    }

    pub(super) fn assert_deferred_down(&self, second: Position, profile: [u8; 32]) -> usize {
        let down = self.down.as_ref().unwrap();
        assert!(down.fixture_inputs.is_none());
        assert_eq!(down.range.projection, profile);
        assert_eq!(
            edge_binding(down.second, profile, [0; 32]),
            edge_binding(second, profile, [0; 32])
        );
        size_of::<Down<'_>>()
    }
}

struct OriginalQ24<'b> {
    // Drop fields in this order even when preparation or completion fails:
    // zeroize and free all three backings before refunding their leases.
    backing: Backings<'b>,
    _leases: [Lease<'b>; 3],
    _after_refund: RefundSample<'b>,
    _attempt: Lease<'b>,
}

struct Backings<'b> {
    rows: [(Position, Wire, Release); 3],
    _retired: RefundSample<'b>,
}

type RefundTrace = [Option<[usize; 3]>; 2];

thread_local! {
    static REFUND_TRACE: std::cell::Cell<Option<RefundTrace>> = const { std::cell::Cell::new(None) };
}

struct RefundSample<'b> {
    budgets: [&'b arithmetic::Budget; 3],
    index: usize,
}

impl Drop for RefundSample<'_> {
    fn drop(&mut self) {
        REFUND_TRACE.with(|trace| {
            if let Some(mut samples) = trace.get() {
                samples[self.index] = Some(self.budgets.map(|budget| budget.used_bytes()));
                trace.set(Some(samples));
            }
        });
    }
}

/// Observe the live ledger after the backings drop, on both sides of the
/// original leases' destructors rather than after the whole request returns.
pub(super) fn observe_refund(drop_request: impl FnOnce()) -> [[usize; 3]; 2] {
    REFUND_TRACE.with(|trace| trace.set(Some([None; 2])));
    drop_request();
    REFUND_TRACE.with(|trace| trace.take().unwrap().map(Option::unwrap))
}

impl<'b> CompletedRequest<'b> {
    pub(super) fn join_down<C: AllocationContext>(
        &mut self,
        dealer: &LocalDealerFor<C>,
        inputs: rmsnorm_down::Inputs<C>,
        weights: &[u64; WIDTH],
        fail_last_receipt: bool,
    ) -> Result<rmsnorm_down::Completed<C>, Error> {
        let mut ready = self.0.take().ok_or(Error::Consumed)?;
        let Down {
            second,
            range,
            fixture_inputs,
            ..
        } = ready.down.as_mut().ok_or(Error::Context)?;
        let pin = fixture_inputs.take().ok_or(Error::Context)?;
        let second = *second;
        if range_gate::ordered_codes(weights, N)? != range.down_q12 {
            return Err(Error::Context);
        }
        let context = Context {
            plan: ready.identity,
            session: second.session,
            operation: range.down_predecessor,
            first_tensor_index: second.first_tensor_index,
        };
        let down = pin
            .evaluate(
                dealer,
                context,
                inputs,
                weights,
                range.gate_up,
                fail_last_receipt,
            )
            .map_err(arithmetic_error)?;
        down.join_residual(
            second,
            ready.identity,
            ready.rows().each_ref().map(|(_, _, row)| row),
        )
    }

    /// Test witness only. A real continuation must receive authenticated down
    /// owners rather than a schedule and metadata from this fixture.
    pub(super) fn take_for_assertion(
        &mut self,
        schedule: Schedule<'_>,
        predecessor: &Wire,
    ) -> Result<ReadyRequest<'b>, Error> {
        let ready = self.0.take().ok_or(Error::Consumed)?;
        if ready
            .down
            .as_ref()
            .is_some_and(|down| down.fixture_inputs.is_some())
            || continuation_binding(schedule.commitment, predecessor) != ready.identity
        {
            return Err(Error::Context);
        }
        Ok(ready)
    }

    pub(super) fn witness(&self) -> Result<Wire, Error> {
        self.0
            .as_ref()
            .map(|ready| floor_wire(&ready.rows()[0].1))
            .ok_or(Error::Consumed)
    }
}
