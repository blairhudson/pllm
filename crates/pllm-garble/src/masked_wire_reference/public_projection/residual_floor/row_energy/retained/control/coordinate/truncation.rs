//! Retained unsigned TR50,42. Only the masked ring8 quotient survives this
//! stage; the original exponent and floor owners pass through unchanged.
use super::*;
use arithmetic::{material, Context, Gate, Spec, Step};

mod index;
pub use index::{
    AcceptedGamma, AcceptedIndex, AcceptedInverse, AcceptedNormalization, GammaDealer, GammaPosition,
    GammaResources, IndexDealer, IndexPosition, IndexResources, InverseDealer, InversePosition,
    InverseResources, NormalizationDealer, NormalizationPosition, NormalizationResources,
    PublicGamma, PublicGammaPin,
};

const SPEC: Spec = Spec {
    bits: 50,
    lanes: 1,
    gate: Gate::Tr { shift: 42 },
};
const TRUNCATION: Staging = Staging {
    ready: b"PLLMTR01",
    permit: b"PLLMTP01",
    staged: b"PLLMTS01",
};

/// Fresh successor pinned independently in the three request owners.
#[derive(Clone, Copy)]
pub struct TruncationPosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

impl TruncationPosition {
    fn context(
        self,
        position: Position,
        row_issuance: [u8; 32],
        source: &ingress::Binding,
        product: ProductPosition,
        predecessor: [u8; 32],
    ) -> Result<Context, Error> {
        let (_, interval_issuance, [energy, multiplier, exponent]) = source.coordinate_source();
        if [[0; 32], row_issuance, interval_issuance, product.issuance].contains(&self.issuance)
            || [energy, multiplier, exponent, product.output_wire].contains(&self.output_wire)
        {
            return Err(Error::Context);
        }
        let operation = Sha256::new()
            .chain_update(b"pllm.sigma.retained.coordinate.unsigned-tr50-42.v1\0")
            .chain_update(predecessor)
            .chain_update(self.issuance)
            .chain_update([50, 42, 8])
            .chain_update(self.output_wire)
            .finalize()
            .into();
        Ok(Context {
            plan: position.plan,
            session: position.session,
            operation,
            input_wire: product.output_wire,
            output_wire: self.output_wire,
            first_tensor_index: position.first_tensor_index,
        })
    }
}

/// Additional logical capacity while predecessor owners remain live.
/// Transport copies belong to the link adapter.
pub struct TruncationResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
    pub packet_per_role: usize,
}

#[allow(dead_code)] // Issuance, moves, and acceptance overlap under admission.
struct IssueControls<'b, Link> {
    context: Context,
    input: AcceptedProduct<'b, Link>,
    issued: Result<(arithmetic::OutputMasks<'b>, [material::Packet<'b>; 2]), arithmetic::Error>,
    handoff: Result<TruncationDealer<'b, Link>, Error>,
    accepted: Result<AcceptedTruncation<'b, Link>, Error>,
    control: [ControlFrame; 4],
}

#[allow(dead_code)] // Native quote covers outbound frames; inbound is local.
struct EvaluateControls<'b, Link> {
    context: Context,
    input: PendingProduct<'b, Link>,
    party: Result<arithmetic::Party<'b>, arithmetic::Error>,
    initial: Result<arithmetic::Frame<'b>, arithmetic::Error>,
    steps: [Result<Step<'b>, arithmetic::Error>; 2],
    incoming: Zeroizing<[u8; arithmetic::SCALAR_FRAME_BYTES]>,
    completion: [Zeroizing<[u8; 32]>; 2],
    handoff: Result<PendingTruncation<'b, Link>, Error>,
    control: [ControlFrame; 2],
}

impl TruncationResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let cost = material::resources(SPEC).map_err(arithmetic_error)?;
        let dealer = material::channel_issuer_bytes(SPEC)
            .map_err(arithmetic_error)?
            .checked_add(size_of::<IssueControls<'_, Link>>())
            .ok_or(Error::Resource)?;
        let evaluator_per_role = cost
            .combined_reservation_bytes
            .checked_add(size_of::<EvaluateControls<'_, Link>>())
            .ok_or(Error::Resource)?;
        let combined = evaluator_per_role
            .checked_mul(2)
            .and_then(|roles| dealer.checked_add(roles))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
            packet_per_role: cost.packet_bytes,
        })
    }
}

struct TruncationCustody<'b, Link> {
    mask: arithmetic::OutputMasks<'b>,
    interval: AcceptedInterval<'b, Link>,
    binding: [u8; 32],
    product: ProductPosition,
    position: TruncationPosition,
    _lease: Lease<'b>,
}

/// Issuance delivers material only; acceptance consumes both staged receipts.
pub struct TruncationDealer<'b, Link>(Option<TruncationCustody<'b, Link>>);

/// Opaque paired authority. The quotient has no production accessor.
pub struct AcceptedTruncation<'b, Link>(TruncationCustody<'b, Link>);

impl<Link: ControlLink> AcceptedTruncation<'_, Link> {
    pub fn retire(self) {
        drop(self.0);
    }
}

impl<'b, Link: ControlLink> TruncationDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedTruncation<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        let row = &mut custody.interval.0.row;
        TRUNCATION.accept(&mut row.continuations, custody.binding, row.deadline)?;
        Ok(AcceptedTruncation(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedProduct<'b, Link> {
    /// Consume the accepted product mask once, on its original authenticated
    /// links. Neither a product permit nor a role receipt can invoke this.
    pub fn issue_truncation(
        mut self,
        next: TruncationPosition,
    ) -> Result<TruncationDealer<'b, Link>, Error> {
        let input = &mut self.0;
        let row = &mut input.interval.0.row;
        live(row.deadline)?;
        let mut reservation = row
            ._lease
            .budget
            .reserve(TruncationResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let native = reservation
            .split(material::channel_issuer_bytes(SPEC).map_err(arithmetic_error)?)
            .map_err(arithmetic_error)?;
        let context = next.context(
            row.position,
            row.issuance,
            input.interval.0.material.binding(),
            input.position,
            input.binding,
        )?;
        let (mask, packets) =
            material::issue_channel_reserved(SPEC, context, input.mask.values(), native)
                .map_err(arithmetic_error)?;
        for (link, packet) in row.continuations.iter_mut().zip(packets) {
            live(row.deadline)?;
            link.send_material(packet.as_bytes(), row.deadline)?;
        }
        live(row.deadline)?;
        let ProductCustody {
            interval, position, ..
        } = self.0;
        Ok(TruncationDealer(Some(TruncationCustody {
            mask,
            interval,
            binding: context.operation,
            product: position,
            position: next,
            _lease: reservation,
        })))
    }
}

pub(in super::super::super) struct PendingTruncation<'b, Link> {
    output: arithmetic::MaskedOutput<'b>,
    interval: PendingInterval<'b, Link>,
    binding: [u8; 32],
    product: ProductPosition,
    position: TruncationPosition,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingProduct<'b, Link> {
    pub(in super::super::super) fn stage_truncation<Peer>(
        mut self,
        next: TruncationPosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingTruncation<'b, Link>, Error> {
        let row = &mut self.interval.row;
        let deadline = row.deadline;
        live(deadline)?;
        let mut reservation = row
            ._lease
            .budget
            .reserve(TruncationResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let native = reservation
            .split(
                material::resources(SPEC)
                    .map_err(arithmetic_error)?
                    .combined_reservation_bytes,
            )
            .map_err(arithmetic_error)?;
        let context = next.context(
            row.position,
            row.issuance,
            self.interval.values.binding(),
            self.position,
            self.binding,
        )?;
        let role = row.input.role;
        let mut party = material::receive_channel_reserved(SPEC, context, role, native, |bytes| {
            row.link
                .read_material(bytes, deadline)
                .map_err(|_| arithmetic::Error::Context)
        })
        .map_err(arithmetic_error)?;
        live(deadline)?;
        let carry = party
            .begin(self.output.values())
            .map_err(arithmetic_error)?;
        let mut incoming = Zeroizing::new([0; arithmetic::SCALAR_FRAME_BYTES]);
        exchange(peer, &[carry.as_bytes()], &mut incoming[..], deadline)?;
        live(deadline)?;
        drop(carry);
        let Step::Frame(share) = party.advance(&incoming[..]).map_err(arithmetic_error)? else {
            return Err(Error::Context);
        };
        exchange(peer, &[share.as_bytes()], &mut incoming[..], deadline)?;
        live(deadline)?;
        drop(share);
        let Step::Output(output) = party.advance(&incoming[..]).map_err(arithmetic_error)? else {
            return Err(Error::Context);
        };
        // Native frames bind the input, role and phase. This last peer-only
        // check confirms both roles reached the same masked ring8 quotient.
        let confirm = |sender| {
            Zeroizing::new(<[u8; 32]>::from(
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained.coordinate.truncation.peer-completion.v1\0")
                    .chain_update(context.operation)
                    .chain_update([sender])
                    .chain_update(output.values()[0].to_le_bytes())
                    .finalize(),
            ))
        };
        let sent = confirm(role);
        let expected = confirm(role ^ 1);
        exchange(peer, &[&sent[..]], &mut incoming[..32], deadline)?;
        if incoming[..32] != expected[..] {
            return Err(Error::Context);
        }
        TRUNCATION.stage(&mut row.link, context.operation, role, deadline)?;
        let Self {
            interval, position, ..
        } = self;
        Ok(PendingTruncation {
            output,
            interval,
            binding: context.operation,
            product: position,
            position: next,
            _lease: reservation,
        })
    }
}

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    /// Run the retained coordinate through TR50,42 and hold private custody
    /// until retirement. Success reports local retirement only.
    #[allow(clippy::too_many_arguments)]
    pub fn run_truncation<Peer>(
        &mut self,
        row: ProjectionRow<'_, '_>,
        mut peer: Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange_row: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
        interval: IntervalPosition,
        product: ProductPosition,
        truncation: TruncationPosition,
        exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_truncation(
            row,
            &mut peer,
            project,
            exchange_row,
            interval,
            product,
            truncation,
            exchange,
        )?
        .wait_for_retirement()
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_completed_truncation<Peer>(
        &mut self,
        row: ProjectionRow<'_, '_>,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange_row: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
        interval: IntervalPosition,
        product: ProductPosition,
        truncation: TruncationPosition,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingTruncation<'b, Link>, Error> {
        self.stage_completed_product(
            row,
            peer,
            project,
            exchange_row,
            interval,
            product,
            &mut exchange,
        )?
        .stage_truncation(truncation, peer, exchange)
    }
}

impl<Link: ControlLink> PendingTruncation<'_, Link> {
    pub(in super::super::super) fn wait_for_retirement(self) -> Result<(), Error> {
        self.interval.wait_for_retirement()
    }
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedTruncation<'_, Link> {
    pub(in super::super::super) fn terminal_oracle(
        &mut self,
        marker: u8,
    ) -> Result<[u64; 2], Error> {
        self.0.interval.notify_terminal_oracle(marker)?;
        Ok([self.0.mask.values()[0], self.0.interval.oracle_masks()[0]])
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingTruncation<'_, Link> {
    pub(in super::super::super) fn terminal_oracle(
        self,
        marker: u8,
    ) -> Result<([u64; 2], usize), Error> {
        let (words, width) = self.interval.terminal_oracle(marker)?;
        Ok(([self.output.values()[0], words[0]], width))
    }
}
