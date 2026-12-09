//! Width-896 coordinate prefix: one additional use of S, producing only a
//! retained unsigned ring50 product. No truncation or table evaluation.
use super::*;
use crate::masked_wire_reference::elementwise_product as product;

mod truncation;
pub use truncation::{
    AcceptedGamma, AcceptedIndex, AcceptedInverse, AcceptedNormalization, AcceptedTruncation,
    GammaDealer, GammaPosition, GammaResources, IndexDealer, IndexPosition, IndexResources,
    InverseDealer, InversePosition, InverseResources, NormalizationDealer, NormalizationPosition,
    NormalizationResources, PublicGamma, PublicGammaPin, TruncationDealer, TruncationPosition,
    TruncationResources,
};

const PRODUCT: Staging = Staging {
    ready: b"PLLMCR01",
    permit: b"PLLMCP01",
    staged: b"PLLMCS01",
};

/// Trusted schedule position, independently pinned at all principals.
#[derive(Clone, Copy)]
pub struct ProductPosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

impl ProductPosition {
    fn context(
        self,
        source: &ingress::Binding,
        position: Position,
        row_issuance: [u8; 32],
        width: usize,
    ) -> Result<product::Context, Error> {
        let (pair, interval_issuance, [energy, multiplier, exponent]) = source.coordinate_source();
        if width != WIDTH
            || [[0; 32], row_issuance, interval_issuance].contains(&self.issuance)
            || energy == multiplier
            || [energy, multiplier, exponent].contains(&self.output_wire)
        {
            return Err(Error::Context);
        }
        let stage = Sha256::new()
            .chain_update(b"pllm.sigma.retained.interval50.unsigned-ring50.s-times-u.v1\0")
            .chain_update(pair)
            .chain_update(self.issuance)
            .chain_update([50, 50, 50])
            .chain_update(energy)
            .chain_update(multiplier)
            .chain_update(self.output_wire)
            .finalize()
            .into();
        Ok(product::Context {
            region: position.plan,
            stage,
            inputs: [energy, multiplier],
            output: self.output_wire,
            first: position.first_tensor_index,
        })
    }
}

type Counter<'b> = &'b arithmetic::Budget;

/// Additional peak logical reservation while the Interval50 and floor owners
/// are live. Transport copies belong to the link adapter.
pub struct ProductResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
    pub packet_per_role: usize,
}

#[allow(dead_code)] // Inline native/packet move slots overlap during issuance.
struct IssueControls<'b, Link> {
    input: AcceptedInterval<'b, Link>,
    context: product::Context,
    packets: [MaterialPacket<'b>; 2],
    handoff: Result<ProductDealer<'b, Link>, Error>,
    accepted: Result<AcceptedProduct<'b, Link>, Error>,
    control: [ControlFrame; 4],
}

#[allow(dead_code)] // Native product quote separately covers outgoing/incoming frame bytes.
struct EvaluateControls<'b, Link> {
    input: PendingInterval<'b, Link>,
    context: product::Context,
    party: Result<product::PartyFor<Counter<'b>>, arithmetic::Error>,
    frame: Result<product::FrameFor<Counter<'b>>, arithmetic::Error>,
    output: Result<product::OutputFor<Counter<'b>>, arithmetic::Error>,
    energy: Zeroizing<u64>,
    completion: [Zeroizing<[u8; 32]>; 2],
    handoff: Result<PendingProduct<'b, Link>, Error>,
    control: [ControlFrame; 2],
}

impl ProductResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let dealer = product::channel::issuer_bytes(1).map_err(arithmetic_error)?
            + size_of::<IssueControls<'_, Link>>();
        let evaluator_per_role = product::channel::receiver_bytes(1).map_err(arithmetic_error)?
            + size_of::<EvaluateControls<'_, Link>>();
        let combined = dealer
            .checked_add(evaluator_per_role.checked_mul(2).ok_or(Error::Resource)?)
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
            packet_per_role: product::channel::packet_bytes(1),
        })
    }
}

#[allow(dead_code)] // All owners remain live through acceptance and retirement.
struct ProductCustody<'b, Link> {
    mask: product::MasksFor<Counter<'b>>,
    interval: AcceptedInterval<'b, Link>,
    position: ProductPosition,
    binding: [u8; 32],
    _lease: Lease<'b>,
}

/// Single dealer attempt. Packet delivery is not acceptance.
pub struct ProductDealer<'b, Link>(Option<ProductCustody<'b, Link>>);

/// Opaque dealer authority, minted only after both product staged receipts.
pub struct AcceptedProduct<'b, Link>(ProductCustody<'b, Link>);

impl<Link: ControlLink> AcceptedProduct<'_, Link> {
    pub fn retire(self) {
        let Self(custody) = self;
        drop(custody);
    }
}

impl<'b, Link: ControlLink> ProductDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedProduct<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        let row = &mut custody.interval.0.row;
        PRODUCT.accept(&mut row.continuations, custody.binding, row.deadline)?;
        Ok(AcceptedProduct(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedInterval<'b, Link> {
    /// Use the original S mask a second time, paired with this interval's u
    /// mask. The exponent and floors stay in their original owners.
    pub fn issue_product(
        mut self,
        next: ProductPosition,
    ) -> Result<ProductDealer<'b, Link>, Error> {
        let row = &mut self.0.row;
        live(row.deadline)?;
        let mut reservation = row
            ._lease
            .budget
            .reserve(ProductResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let native = reservation
            .split(product::channel::issuer_bytes(1).map_err(arithmetic_error)?)
            .map_err(arithmetic_error)?;
        let width = row
            .dealer
            .floors
            .tiles
            .iter()
            .map(|tile| tile.values().len())
            .sum();
        let material = &self.0.material;
        let context = next.context(material.binding(), row.position, row.issuance, width)?;
        let (mask, packets) = product::channel::issue_reserved(
            context,
            std::slice::from_ref(&*row.dealer.mask),
            material.multiplier_mask(),
            native,
        )
        .map_err(arithmetic_error)?;
        for (link, packet) in row.continuations.iter_mut().zip(packets) {
            live(row.deadline)?;
            link.send_material(packet.as_bytes(), row.deadline)?;
        }
        live(row.deadline)?;
        Ok(ProductDealer(Some(ProductCustody {
            mask,
            interval: self,
            position: next,
            binding: context.stage,
            _lease: reservation,
        })))
    }
}

/// Role-local provisional owner. No scalar/result accessor or acceptance.
#[allow(dead_code)]
pub(in super::super) struct PendingProduct<'b, Link> {
    output: product::OutputFor<Counter<'b>>,
    interval: PendingInterval<'b, Link>,
    position: ProductPosition,
    binding: [u8; 32],
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingInterval<'b, Link> {
    pub(in super::super) fn stage_product<Peer>(
        mut self,
        next: ProductPosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingProduct<'b, Link>, Error> {
        let row = &mut self.row;
        let deadline = row.deadline;
        live(deadline)?;
        let mut reservation = row
            ._lease
            .budget
            .reserve(ProductResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let native = reservation
            .split(product::channel::receiver_bytes(1).map_err(arithmetic_error)?)
            .map_err(arithmetic_error)?;
        let width = row
            .input
            .floors
            .tiles
            .iter()
            .map(|tile| tile.values().len())
            .sum();
        let context = next.context(self.values.binding(), row.position, row.issuance, width)?;
        let role = row.input.role;
        // This packet can only be issued by the accepted Interval50 owner.
        // An Interval50 permit or receipt cannot authorize this operation.
        let mut party = product::channel::receive_reserved(context, 1, role, native, |bytes| {
            row.link
                .read_material(bytes, deadline)
                .map_err(|_| arithmetic::Error::Context)
        })
        .map_err(arithmetic_error)?;
        live(deadline)?;
        let (energy, multiplier) = self
            .values
            .take_coordinate_operands()
            .map_err(arithmetic_error)?;
        let outgoing = party
            .begin(std::slice::from_ref(&*energy), multiplier)
            .map_err(arithmetic_error)?;
        drop(energy);
        let mut incoming = Zeroizing::new([0; product::SCALAR_FRAME_BYTES]);
        exchange(peer, &[outgoing.as_bytes()], &mut incoming[..], deadline)?;
        live(deadline)?;
        let output = party.finish(&incoming[..]).map_err(arithmetic_error)?;
        drop(outgoing);
        // Only the evaluator peer receives proof of the common masked result.
        let confirm = |role| {
            Zeroizing::new(<[u8; 32]>::from(
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained.coordinate.peer-completion.v1\0")
                    .chain_update(context.stage)
                    .chain_update([role])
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
        PRODUCT.stage(&mut row.link, context.stage, role, deadline)?;
        Ok(PendingProduct {
            output,
            interval: self,
            position: next,
            binding: context.stage,
            _lease: reservation,
        })
    }
}

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    /// Drive the coordinate prefix on the same authenticated peer endpoint
    /// from projection through retirement. Success means local retirement.
    #[allow(clippy::too_many_arguments)]
    pub fn run_product<Peer>(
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
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_product(
            row,
            &mut peer,
            project,
            exchange_row,
            interval,
            product,
            &mut exchange,
        )?
        .wait_for_retirement()
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_completed_product<Peer>(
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
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingProduct<'b, Link>, Error> {
        self.stage_completed_interval(row, peer, project, exchange_row, interval, &mut exchange)?
            .stage_product(product, peer, exchange)
    }
}

impl<Link: ControlLink> PendingProduct<'_, Link> {
    pub(in super::super) fn wait_for_retirement(self) -> Result<(), Error> {
        let mut pending = self;
        let row = &mut pending.interval.row;
        row.link.wait_for_retirement(row.deadline)
    }
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedProduct<'_, Link> {
    pub(in super::super) fn terminal_oracle(&mut self, marker: u8) -> Result<[u64; 2], Error> {
        self.0.interval.notify_terminal_oracle(marker)?;
        Ok([self.0.mask.values()[0], self.0.interval.oracle_masks()[0]])
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingProduct<'_, Link> {
    pub(in super::super) fn terminal_oracle(
        mut self,
        marker: u8,
    ) -> Result<([u64; 2], usize), Error> {
        let row = &mut self.interval.row;
        let mut terminal = [0];
        row.link.read_material(&mut terminal, row.deadline)?;
        if terminal != [marker] {
            return Err(Error::Context);
        }
        live(row.deadline)?;
        Ok((
            [
                self.output.values()[0],
                self.interval.values.oracle_words()[0],
            ],
            row.input
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum(),
        ))
    }
}
