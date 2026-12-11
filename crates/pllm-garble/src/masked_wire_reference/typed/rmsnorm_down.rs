//! Generated custody adapter for the native Q24 gate/up -> Q12 SiLU/up
//! product -> Q24 down row. Typed roots here are fixture declarations only.
use super::*;
use crate::masked_wire_reference::{
    self as native,
    public_projection::{
        residual_floor::row_energy::retained::{join_completed_rows, Position},
        sigma_down, Release, TiledProjection,
    },
};
use std::{cell::Cell, rc::Rc};

pub(in crate::masked_wire_reference) struct Inputs<C: AllocationContext> {
    pub masks: [DealerMaskFor<C, Ring>; 2],
    pub values: [[CommonMaskedFor<C, Ring>; 2]; 2],
}

pub(in crate::masked_wire_reference) struct Pin {
    bindings: [Binding; 2],
}

pub(in crate::masked_wire_reference) struct Completed<C: AllocationContext> {
    // Backings retire before the overlap reservation.
    rows: [Release; 3],
    _sample: RefundSample<C>,
    _lease: LeaseFor<C>,
}

type Sample = Rc<Cell<Option<usize>>>;

struct RefundSample<C: AllocationContext>(Option<(C, Sample)>);

impl<C: AllocationContext> Drop for RefundSample<C> {
    fn drop(&mut self) {
        if let Some((context, sample)) = &self.0 {
            sample.set(Some(context.budget().used_bytes()));
        }
    }
}

impl<C: AllocationContext> Completed<C> {
    pub(in crate::masked_wire_reference) fn rows(&self) -> &[Release; 3] {
        &self.rows
    }

    pub(in crate::masked_wire_reference) fn join_residual(
        mut self,
        position: Position,
        binding: [u8; 32],
        residuals: [&Release; 3],
    ) -> Result<Self, native::Error> {
        join_completed_rows(position, binding, &mut self.rows, residuals)?;
        Ok(self)
    }

    /// Observe the budget after all backing destructors and before lease drop.
    pub(in crate::masked_wire_reference) fn sample_before_refund(&mut self) -> Sample {
        let sample = Rc::new(Cell::new(None));
        self._sample.0 = Some((self._lease.budget.share(), Rc::clone(&sample)));
        sample
    }
}

fn projection_error(error: native::Error) -> Error {
    match error {
        native::Error::Domain => Error::Domain,
        native::Error::Context => Error::Context,
        native::Error::Resource => Error::Resource,
        native::Error::Consumed => Error::Consumed,
        native::Error::Randomness => Error::Randomness,
    }
}

impl Pin {
    pub(in crate::masked_wire_reference) fn capture<C: AllocationContext>(
        dealer: &LocalDealerFor<C>,
        edges: [EdgeDescriptor; 2],
        masks: &[DealerMaskFor<C, Ring>; 2],
        producer: [u8; 32],
        row: u64,
        bounds: [u64; 2],
    ) -> Result<Self, Error> {
        if edges[0].identity().wire() == edges[1].identity().wire() {
            return Err(Error::Context);
        }
        let q24 = Numeric::new(50, 24, Interpretation::Signed).map_err(|_| Error::Domain)?;
        for ((mask, edge), bound) in masks.iter().zip(edges).zip(bounds) {
            if edge.identity().first_tensor_index() != row || edge.identity().producer() == producer
            {
                return Err(Error::Context);
            }
            if edge.numeric() != q24 || edge.shape().dimensions() != [1] {
                return Err(Error::Domain);
            }
            let ([lo, hi], _) =
                super::rmsnorm_range_inputs::range_input(dealer, mask, edge, producer)?;
            let limit = i128::from(bound) << 24;
            if lo < -limit || hi > limit {
                return Err(Error::Domain);
            }
        }
        Ok(Self {
            bindings: masks.each_ref().map(|mask| mask.binding),
        })
    }

    pub(in crate::masked_wire_reference) fn commitment(&self) -> [u8; 32] {
        digest(&[
            b"pllm.sigma.generated-down-inputs.v1\0",
            &self.bindings[0].digest(),
            &self.bindings[1].digest(),
        ])
    }

    pub(in crate::masked_wire_reference) fn evaluate<C: AllocationContext>(
        self,
        dealer: &LocalDealerFor<C>,
        context: native::Context,
        inputs: Inputs<C>,
        weights: &[u64],
        [gate, up]: [u64; 2],
        fail_last_receipt: bool,
    ) -> Result<Completed<C>, Error> {
        for (index, (binding, mask)) in self.bindings.into_iter().zip(&inputs.masks).enumerate() {
            dealer.input(binding, context.operation)?;
            if binding.session != context.session
                || binding.descriptor.identity().first_tensor_index() != context.first_tensor_index
                || binding != mask.binding
                || inputs.values.iter().enumerate().any(|(role, values)| {
                    values[index].binding != binding || usize::from(values[index].role) != role
                })
            {
                return Err(Error::Context);
            }
        }
        // Quote the existing one-lane Unfused key estimate plus the three row
        // backings, correction and projection scratch. Fixture accounting only.
        let quote = native::resources(1)
            .map_err(projection_error)?
            .combined_allocation_estimate_bytes
            .checked_add(
                weights
                    .len()
                    .checked_mul(10 * size_of::<u64>())
                    .ok_or(Error::Resource)?,
            )
            .ok_or(Error::Resource)?;
        let lease = LeaseFor::reserve(&dealer.budget, quote)?;
        let projection =
            TiledProjection::new(1, weights.len(), weights, gate, up).map_err(projection_error)?;
        let masks = Zeroizing::new(inputs.masks.each_ref().map(|mask| mask.backing.values()[0]));
        let values = Zeroizing::new(
            inputs
                .values
                .each_ref()
                .map(|role| role.each_ref().map(|input| input.backing.values()[0])),
        );
        let rows = sigma_down::evaluate(
            &projection,
            context,
            &masks,
            [&values[0], &values[1]],
            fail_last_receipt,
        )
        .map_err(projection_error)?;
        Ok(Completed {
            rows,
            _sample: RefundSample(None),
            _lease: lease,
        })
    }
}
