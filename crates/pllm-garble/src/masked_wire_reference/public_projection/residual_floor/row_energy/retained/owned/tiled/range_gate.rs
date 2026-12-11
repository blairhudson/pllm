//! Generated precondition. The down bound comes from the native schedule.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::generated_source_pair;
use crate::masked_wire_reference::typed::{
    public_projection_residual::generated_tiled_o_digest, rmsnorm_range_inputs::range_input,
    DealerMaskFor, GeneratedPinnedAttentionValuesMask, LocalDealerFor, Ring,
};
use pllm_core::edge_contract::{Interpretation, Numeric};
use pllm_core::streamed_matrix::MatrixLayout;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Copy)]
pub(super) struct RangePin {
    pub phase: Phase,
    pub projection: [u8; 32],
    pub down_predecessor: [u8; 32],
    pub o_q12: [u8; 32],
    pub down_q12: [u8; 32],
    pub down_inputs: usize,
    pub gate_up: [u64; 2],
}

pub(super) fn ordered_codes(words: &[u64], bits: u8) -> Result<[u8; 32], Error> {
    let mut hash = Sha256::new();
    for &word in words {
        if word > mask(bits) {
            return Err(Error::Domain);
        }
        let code = i16::try_from(signed(word, bits)).map_err(|_| Error::Domain)?;
        hash.update(code.to_le_bytes());
    }
    Ok(hash.finalize().into())
}

impl RangePin {
    pub(super) fn is_generated_source_pair(self) -> bool {
        self.projection == generated_source_pair::CERTIFICATE
    }

    pub(super) fn generated_source_pair(phase: Phase, down_predecessor: [u8; 32]) -> Self {
        Self {
            phase,
            down_predecessor,
            projection: generated_source_pair::CERTIFICATE,
            o_q12: generated_source_pair::O_Q12,
            down_q12: generated_source_pair::DOWN_Q12,
            down_inputs: 1,
            gate_up: generated_source_pair::LIMITS,
        }
    }

    /// Bind the phase and exact request/row to the original typed input masks.
    /// The expected binding is captured before substitutable execution inputs.
    pub(super) fn bind<C: AllocationContext>(
        self,
        position: Position,
        o: &GeneratedTiledProjectionResidualPin,
        dealer: &LocalDealerFor<C>,
        context: &GeneratedPinnedAttentionValuesMask<C>,
        skip: &[DealerMaskFor<C, Ring>; 4],
    ) -> Result<([u8; 32], [[i128; 2]; 5]), Error> {
        if self.is_generated_source_pair()
            && (self.o_q12 != generated_source_pair::O_Q12
                || self.down_q12 != generated_source_pair::DOWN_Q12
                || self.down_inputs != 1
                || self.gate_up != generated_source_pair::LIMITS)
        {
            return Err(Error::Context);
        }
        let output = o.output_tiles[0].identity();
        let residual = output.producer();
        let source: [u8; 32] = Sha256::digest(b"fixture/generated-qwen2-norm").into();
        if output.source().checkpoint() != source
            || position.plan != output.plan()
            || position.operation != o.recipient
            || position.session != o.session
            || position.first_tensor_index != output.first_tensor_index()
            || [
                self.projection,
                self.down_predecessor,
                position.request,
                position.consumer,
            ]
            .contains(&[0; 32])
            || [residual, o.projection_operation, o.operands[0]].contains(&self.down_predecessor)
        {
            return Err(Error::Context);
        }
        let q12 = Numeric::new(50, 12, Interpretation::Signed).map_err(|_| Error::Domain)?;
        let q24 = Numeric::new(50, 24, Interpretation::Signed).map_err(|_| Error::Domain)?;
        if o.context.numeric() != q12
            || o.context.shape().dimensions() != [1]
            || o.skip_tiles.iter().any(|edge| edge.numeric() != q12)
            || o.output_tiles.iter().any(|edge| edge.numeric() != q24)
        {
            return Err(Error::Domain);
        }
        let mut hash = Sha256::new()
            .chain_update(b"pllm.sigma.generated-rmsnorm-range-input.v1\0")
            .chain_update([match self.phase {
                Phase::Prefill => 0,
                Phase::Decode => 1,
            }])
            .chain_update(self.projection)
            .chain_update(self.down_predecessor)
            .chain_update(o.digest())
            .chain_update(self.o_q12)
            .chain_update(self.down_q12)
            .chain_update((self.down_inputs as u64).to_le_bytes())
            .chain_update(self.gate_up[0].to_le_bytes())
            .chain_update(self.gate_up[1].to_le_bytes());
        let mut ranges = [[0; 2]; 5];
        let owners = std::iter::once(context.as_mask()).chain(skip);
        let edges = std::iter::once(o.context).chain(o.skip_tiles);
        for ((owner, edge), range) in owners.zip(edges).zip(&mut ranges) {
            let (interval, binding) =
                range_input(dealer, owner, edge, residual).map_err(arithmetic_error)?;
            *range = interval;
            hash.update(binding);
        }
        Ok((
            edge_binding(position, hash.finalize().into(), [0; 32]),
            ranges,
        ))
    }

    fn check_coefficients_and_range(
        self,
        o: &GeneratedTiledProjectionResidualPin,
        weights: &[u64],
        down: &[u64],
        [context, a, b, c, d]: [[i128; 2]; 5],
    ) -> Result<(), Error> {
        let [gate, up] = self.gate_up;
        let down_projection = TiledProjection::new(self.down_inputs, WIDTH, down, gate, up)?;
        if generated_tiled_o_digest(MatrixLayout::OutputInput, weights).map_err(arithmetic_error)?
            != o.coefficients
            || ordered_codes(weights, 50)? != self.o_q12
            || ordered_codes(down, N)? != self.down_q12
        {
            return Err(Error::Context);
        }
        let bound = i128::from(SIGNED_MAX - down_projection.residual_limit);
        let quarter = 1i128 << 48;
        for (weights, skip) in weights.chunks(256).zip([a, b, c, d]) {
            let lift = skip.map(|value| value * (1 << SHIFT));
            if lift[0] < -quarter || lift[1] >= quarter {
                return Err(Error::Domain);
            }
            for &weight in weights {
                let dot = checked_dot_range(&[i128::from(signed(weight, 50))], &[context])?;
                if dot[0] < -quarter || dot[1] >= quarter {
                    return Err(Error::Domain);
                }
                let residual = [dot[0] + lift[0], dot[1] + lift[1]];
                super::super::super::producer_range::checked_residual_floor(
                    [-bound, bound],
                    residual,
                )?;
            }
        }
        Ok(())
    }
}

pub(super) struct Inputs<C: AllocationContext> {
    pub context: GeneratedPinnedAttentionValuesMask<C>,
    pub skip: [DealerMaskFor<C, Ring>; 4],
}

/// Check before the original typed producer can allocate O+skip output masks.
/// Consume the exact owners checked above and carry their binding into RMSNorm.
pub(super) fn admit<'w, 'b, C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    position: Position,
    pin: RangePin,
    expected: [u8; 32],
    o: GeneratedTiledProjectionResidualPin,
    weights: &'w [u64],
    down: &[u64],
    inputs: Inputs<C>,
    budgets: [&'b arithmetic::Budget; 3],
) -> Result<
    (
        LocalTiledNormRequest<'b, C>,
        [ProjectionResidualRole<'w, C, 4>; 2],
    ),
    Error,
> {
    admit_inner(
        dealer, position, pin, expected, o, weights, down, inputs, budgets, None,
    )
}

pub(super) fn admit_retaining<'w, 'b, C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    position: Position,
    pin: RangePin,
    expected: [u8; 32],
    o: GeneratedTiledProjectionResidualPin,
    weights: &'w [u64],
    down: &[u64],
    inputs: Inputs<C>,
    budgets: [&'b arithmetic::Budget; 3],
    second: Position,
    down_inputs: Option<(
        [pllm_core::edge_contract::EdgeDescriptor; 2],
        &[DealerMaskFor<C, Ring>; 2],
    )>,
) -> Result<
    (
        retention::Pending<'b, C>,
        [ProjectionResidualRole<'w, C, 4>; 2],
    ),
    Error,
> {
    let mut schedule = retention::Schedule::check(position, second, expected)?;
    if pin.is_generated_source_pair() {
        if down_inputs.is_some() {
            // The BF16 profile must consume the later PairPermit issuance.
            // Diagnostic roots cannot stand in for those typed inputs.
            return Err(Error::Context);
        }
        schedule.retain_down(second, pin, budgets[0])?;
    } else if let Some((edges, masks)) = down_inputs {
        schedule.bind_down(dealer, second, pin, edges, masks, budgets[0])?;
    }
    let (request, roles) = admit_inner(
        dealer,
        position,
        pin,
        expected,
        o,
        weights,
        down,
        inputs,
        budgets,
        Some(&schedule),
    )?;
    Ok((retention::Pending { request, schedule }, roles))
}

#[allow(clippy::too_many_arguments)]
fn admit_inner<'w, 'b, C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    position: Position,
    pin: RangePin,
    expected: [u8; 32],
    o: GeneratedTiledProjectionResidualPin,
    weights: &'w [u64],
    down: &[u64],
    inputs: Inputs<C>,
    budgets: [&'b arithmetic::Budget; 3],
    schedule: Option<&retention::Schedule<'b>>,
) -> Result<
    (
        LocalTiledNormRequest<'b, C>,
        [ProjectionResidualRole<'w, C, 4>; 2],
    ),
    Error,
> {
    use crate::masked_wire_reference::typed::public_projection_residual::generated_tiled_projection_residual;
    let (binding, ranges) = pin.bind(position, &o, dealer, &inputs.context, &inputs.skip)?;
    if binding != expected {
        return Err(Error::Context);
    }
    pin.check_coefficients_and_range(&o, weights, down, ranges)?;
    let (producer, roles) = generated_tiled_projection_residual(
        dealer,
        o,
        MatrixLayout::OutputInput,
        weights,
        inputs.context.into_mask(),
        inputs.skip,
    )
    .map_err(arithmetic_error)?;
    let commitment = schedule.map_or(binding, |schedule| schedule.commitment);
    let request = LocalTiledNormRequest::admit_bound(position, &o, producer, commitment, budgets)?;
    Ok((request, roles))
}
