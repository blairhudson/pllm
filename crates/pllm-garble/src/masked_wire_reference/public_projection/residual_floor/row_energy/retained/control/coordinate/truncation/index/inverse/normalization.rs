//! First protected Q12 normalization floor. Keep the original floor row on
//! its authenticated links; only fresh per-tile products consume the inverse.
use super::*;
use crate::masked_wire_reference::elementwise_product as multiply;
use arithmetic::{material, Context, Gate, Spec, Step};

mod gamma;
pub use gamma::{
    AcceptedGamma, GammaDealer, GammaPosition, GammaResources, PublicGamma, PublicGammaPin,
};

const TILES: usize = WIDTH.div_ceil(MAX_LANES);
const NORMALIZATION: Staging = Staging {
    ready: b"PLLMNR01",
    permit: b"PLLMNP01",
    staged: b"PLLMNS01",
};

/// Fresh successor pinned by all three request owners.
#[derive(Clone, Copy)]
pub struct NormalizationPosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

struct Schedule {
    row: Position,
    binding: [u8; 32],
}

impl Schedule {
    fn new(
        row: Position,
        row_issuance: [u8; 32],
        producer: Binding,
        inverse: InversePosition,
        predecessor: [u8; 32],
        next: NormalizationPosition,
        lanes: impl Iterator<Item = usize>,
    ) -> Result<Self, Error> {
        // The managed floor producer checks both Q24 endpoints before issuing
        // any floor tile; the inverse owner certified every table entry.
        // The product must fit the strict signed GapARS50 quarter-ring range.
        let bound = BOUND.checked_mul(native::TABLE_MAX).ok_or(Error::Domain)?;
        if WIDTH != 896
            || OUTPUT_BITS != 50
            || SHIFT != 12
            || BOUND != 1 << 19
            || bound != 263_295_731_236_864
            || bound >= 1 << (OUTPUT_BITS - 2)
            || !lanes.eq((0..TILES).map(tile_lanes))
        {
            return Err(Error::Domain);
        }
        if !producer.managed
            || [[0; 32], row_issuance, inverse.issuance].contains(&next.issuance)
            || [[0; 32], inverse.output_wire].contains(&next.output_wire)
            || row.first_tensor_index.checked_add(WIDTH as u64).is_none()
        {
            return Err(Error::Context);
        }
        let binding = Sha256::new()
            .chain_update(b"pllm.sigma.retained.normalization-first-floor.v1\0")
            .chain_update(producer.digest)
            .chain_update(predecessor)
            .chain_update(next.issuance)
            .chain_update(next.output_wire)
            .chain_update((WIDTH as u64).to_le_bytes())
            .chain_update((MAX_LANES as u64).to_le_bytes())
            .chain_update([OUTPUT_BITS, SHIFT])
            .chain_update(bound.to_le_bytes())
            .finalize()
            .into();
        Ok(Self { row, binding })
    }

    fn tile(&self, tile: usize) -> (multiply::Context, Context) {
        let first = self.row.first_tensor_index + (tile * MAX_LANES) as u64;
        let identify = |tag| {
            Sha256::new()
                .chain_update(self.binding)
                .chain_update(first.to_le_bytes())
                .chain_update((tile_lanes(tile) as u64).to_le_bytes())
                .chain_update([tag])
                .finalize()
                .into()
        };
        let product = multiply::Context {
            region: self.row.plan,
            stage: identify(0),
            inputs: [identify(1), identify(2)],
            output: identify(3),
            first,
        };
        let floor = Context {
            plan: self.row.plan,
            session: self.row.session,
            operation: identify(4),
            input_wire: product.output,
            output_wire: identify(5),
            first_tensor_index: first,
        };
        (product, floor)
    }
}

fn tile_lanes(tile: usize) -> usize {
    (WIDTH - tile * MAX_LANES).min(MAX_LANES)
}

fn profile(lanes: usize) -> Spec {
    Spec {
        bits: OUTPUT_BITS,
        lanes,
        gate: Gate::GapArs { shift: SHIFT },
    }
}

/// Additional logical capacity with both predecessor owners live. The link
/// adapter covers external transport copies.
pub struct NormalizationResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
}

#[allow(dead_code)] // Concrete transition slots in addition to primitive leases.
struct IssueControls<'b, Link> {
    input: AcceptedInverse<'b, Link>,
    output: Result<NormalizationDealer<'b, Link>, Error>,
    accepted: Result<AcceptedNormalization<'b, Link>, Error>,
    masks: [Option<arithmetic::OutputMasks<'b>>; TILES],
    product: Result<
        (
            multiply::MasksFor<&'b arithmetic::Budget>,
            [MaterialPacket<'b>; 2],
        ),
        arithmetic::Error,
    >,
    floor: Result<(arithmetic::OutputMasks<'b>, [material::Packet<'b>; 2]), arithmetic::Error>,
    broadcast: Zeroizing<[u64; MAX_LANES]>,
    schedule: Schedule,
    contexts: (multiply::Context, Context),
    control: [ControlFrame; 4],
}

#[allow(dead_code)] // Includes complete peer-only agreement and receive storage.
struct EvaluateControls<'b, Link> {
    input: PendingInverse<'b, Link>,
    output: Result<PendingNormalization<'b, Link>, Error>,
    tiles: [Option<arithmetic::MaskedOutput<'b>>; TILES],
    product: Result<multiply::PartyFor<&'b arithmetic::Budget>, arithmetic::Error>,
    product_frame: Result<multiply::FrameFor<&'b arithmetic::Budget>, arithmetic::Error>,
    product_output: Result<multiply::OutputFor<&'b arithmetic::Budget>, arithmetic::Error>,
    floor: Result<arithmetic::Party<'b>, arithmetic::Error>,
    steps: [Result<Step<'b>, arithmetic::Error>; 2],
    broadcast: Zeroizing<[u64; MAX_LANES]>,
    incoming: Zeroizing<Vec<u8>>,
    agreement: Sha256,
    completion: [Zeroizing<[u8; 32]>; 3],
    schedule: Schedule,
    contexts: (multiply::Context, Context),
    control: [ControlFrame; 2],
}

impl NormalizationResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let mut dealer = size_of::<IssueControls<'_, Link>>();
        let mut evaluator_per_role = size_of::<EvaluateControls<'_, Link>>();
        // Fund the entire row before the first packet. Keep retained outputs
        // charged without relying on releases from previously executed tiles.
        for tile in 0..TILES {
            let lanes = tile_lanes(tile);
            let spec = profile(lanes);
            let product_issuer =
                multiply::channel::issuer_bytes(lanes).map_err(arithmetic_error)?;
            let floor_issuer = material::channel_issuer_bytes(spec).map_err(arithmetic_error)?;
            dealer = dealer
                .checked_add(product_issuer)
                .and_then(|bytes| bytes.checked_add(floor_issuer))
                .ok_or(Error::Resource)?;
            let product_receiver =
                multiply::channel::receiver_bytes(lanes).map_err(arithmetic_error)?;
            let material = material::resources(spec).map_err(arithmetic_error)?;
            let arithmetic = arithmetic::resources(spec).map_err(arithmetic_error)?;
            evaluator_per_role = evaluator_per_role
                .checked_add(product_receiver)
                .and_then(|bytes| bytes.checked_add(material.combined_reservation_bytes))
                .and_then(|bytes| bytes.checked_add(arithmetic.frame_bytes))
                .ok_or(Error::Resource)?;
        }
        let combined = evaluator_per_role
            .checked_mul(2)
            .and_then(|roles| roles.checked_add(dealer))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
        })
    }
}

struct Custody<'b, Link> {
    masks: [arithmetic::OutputMasks<'b>; TILES],
    row: AcceptedPair<'b, Link>,
    binding: [u8; 32],
    position: NormalizationPosition,
    _lease: Lease<'b>,
}

/// Material delivery grants no authority to publish or use the result.
pub struct NormalizationDealer<'b, Link>(Option<Custody<'b, Link>>);

/// Opaque paired first-floor result. No decoder or individual role release.
pub struct AcceptedNormalization<'b, Link>(Custody<'b, Link>);

impl<Link: ControlLink> AcceptedNormalization<'_, Link> {
    pub fn retire(self) {
        drop(self.0);
    }
}

impl<'b, Link: ControlLink> NormalizationDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedNormalization<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        NORMALIZATION.accept(
            &mut custody.row.continuations,
            custody.binding,
            custody.row.deadline,
        )?;
        Ok(AcceptedNormalization(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedInverse<'b, Link> {
    pub fn issue_normalization(
        self,
        next: NormalizationPosition,
    ) -> Result<NormalizationDealer<'b, Link>, Error> {
        let InverseCustody {
            mask,
            mut row,
            binding,
            position,
            _lease,
        } = self.0;
        let deadline = row.deadline;
        live(deadline)?;
        let schedule = Schedule::new(
            row.position,
            row.issuance,
            row.dealer.binding,
            position,
            binding,
            next,
            row.dealer
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len()),
        )?;
        let mut lease = row
            ._lease
            .budget
            .reserve(NormalizationResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let mut masks = [const { None }; TILES];
        for (tile, (input, slot)) in row.dealer.floors.tiles.iter().zip(&mut masks).enumerate() {
            live(deadline)?;
            let lanes = tile_lanes(tile);
            let (product, floor) = schedule.tile(tile);
            let (product_mask, products) = {
                let broadcast = Zeroizing::new([*mask.word(); MAX_LANES]);
                let native = lease
                    .split(multiply::channel::issuer_bytes(lanes).map_err(arithmetic_error)?)
                    .map_err(arithmetic_error)?;
                multiply::channel::issue_reserved(
                    product,
                    input.values(),
                    &broadcast[..lanes],
                    native,
                )
                .map_err(arithmetic_error)?
            };
            let spec = profile(lanes);
            let native = lease
                .split(material::channel_issuer_bytes(spec).map_err(arithmetic_error)?)
                .map_err(arithmetic_error)?;
            let (output, floors) =
                material::issue_channel_reserved(spec, floor, product_mask.values(), native)
                    .map_err(arithmetic_error)?;
            for ((link, product), floor) in row.continuations.iter_mut().zip(products).zip(floors) {
                live(deadline)?;
                link.send_material(product.as_bytes(), deadline)?;
                link.send_material(floor.as_bytes(), deadline)?;
            }
            *slot = Some(output);
        }
        live(deadline)?;
        Ok(NormalizationDealer(Some(Custody {
            masks: masks.map(|tile| tile.expect("complete scheduled coverage")),
            row,
            binding: schedule.binding,
            position: next,
            _lease: lease,
        })))
    }
}

pub(in super::super::super::super::super::super) struct PendingNormalization<'b, Link> {
    outputs: [arithmetic::MaskedOutput<'b>; TILES],
    row: PrivateStage<'b, Link>,
    binding: [u8; 32],
    position: NormalizationPosition,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingInverse<'b, Link> {
    pub(in super::super::super::super::super::super) fn stage_normalization<Peer>(
        self,
        next: NormalizationPosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingNormalization<'b, Link>, Error> {
        let Self {
            output,
            mut row,
            binding,
            position,
            _lease,
        } = self;
        let deadline = row.deadline;
        live(deadline)?;
        let schedule = Schedule::new(
            row.position,
            row.issuance,
            row.input.binding,
            position,
            binding,
            next,
            row.input
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len()),
        )?;
        let budget = row._lease.budget;
        let mut lease = budget
            .reserve(NormalizationResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let role = row.input.role;
        let mut outputs = [const { None }; TILES];
        let mut agreement = Sha256::new()
            .chain_update(b"pllm.sigma.retained.normalization.peer-completion.v1\0")
            .chain_update(schedule.binding);
        for (tile, (input, slot)) in row.input.floors.tiles.iter().zip(&mut outputs).enumerate() {
            live(deadline)?;
            let lanes = tile_lanes(tile);
            let (product, floor) = schedule.tile(tile);
            let mut read = |bytes: &mut [u8]| {
                row.link
                    .read_material(bytes, deadline)
                    .map_err(|_| arithmetic::Error::Context)
            };
            let native = lease
                .split(multiply::channel::receiver_bytes(lanes).map_err(arithmetic_error)?)
                .map_err(arithmetic_error)?;
            let mut product =
                multiply::channel::receive_reserved(product, lanes, role, native, &mut read)
                    .map_err(arithmetic_error)?;
            let spec = profile(lanes);
            let cost = material::resources(spec).map_err(arithmetic_error)?;
            let native = lease
                .split(cost.combined_reservation_bytes)
                .map_err(arithmetic_error)?;
            let mut floor = material::receive_channel_reserved(spec, floor, role, native, read)
                .map_err(arithmetic_error)?;
            let contribution = {
                let broadcast = Zeroizing::new([output.values()[0]; MAX_LANES]);
                product
                    .begin(input.values(), &broadcast[..lanes])
                    .map_err(arithmetic_error)?
            };
            let frame_bytes = arithmetic::resources(spec)
                .map_err(arithmetic_error)?
                .frame_bytes;
            let mut incoming = Zeroizing::new(
                crate::shared_allocation::allocate(frame_bytes, budget)
                    .map_err(arithmetic_error)?,
            );
            incoming.resize(frame_bytes, 0);
            let product_bytes = contribution.as_bytes().len();
            let product_input = incoming.get_mut(..product_bytes).ok_or(Error::Context)?;
            exchange(peer, &[contribution.as_bytes()], product_input, deadline)?;
            live(deadline)?;
            let product = product.finish(product_input).map_err(arithmetic_error)?;
            let output = finish_floor(
                &mut floor,
                product.values(),
                &mut incoming,
                peer,
                deadline,
                &mut exchange,
            )?;
            for word in output.values() {
                agreement.update(word.to_le_bytes());
            }
            *slot = Some(output);
        }
        confirm(agreement, role, peer, deadline, &mut exchange)?;
        NORMALIZATION.stage(&mut row.link, schedule.binding, role, deadline)?;
        Ok(PendingNormalization {
            outputs: outputs.map(|tile| tile.expect("complete scheduled coverage")),
            row,
            binding: schedule.binding,
            position: next,
            _lease: lease,
        })
    }
}

fn finish_floor<'b, Peer>(
    floor: &mut arithmetic::Party<'b>,
    words: &[u64],
    incoming: &mut [u8],
    peer: &mut Peer,
    deadline: Instant,
    exchange: &mut impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
) -> Result<arithmetic::MaskedOutput<'b>, Error> {
    let carry = floor.begin(words).map_err(arithmetic_error)?;
    exchange(peer, &[carry.as_bytes()], incoming, deadline)?;
    live(deadline)?;
    drop(carry);
    let Step::Frame(share) = floor.advance(incoming).map_err(arithmetic_error)? else {
        return Err(Error::Context);
    };
    exchange(peer, &[share.as_bytes()], incoming, deadline)?;
    live(deadline)?;
    let Step::Output(output) = floor.advance(incoming).map_err(arithmetic_error)? else {
        return Err(Error::Context);
    };
    Ok(output)
}

fn confirm<Peer>(
    agreement: Sha256,
    role: u8,
    peer: &mut Peer,
    deadline: Instant,
    exchange: &mut impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
) -> Result<(), Error> {
    let confirmation = |sender| {
        Zeroizing::new(<[u8; 32]>::from(
            agreement.clone().chain_update([sender]).finalize(),
        ))
    };
    let sent = confirmation(role);
    let expected = confirmation(role ^ 1);
    let mut incoming = Zeroizing::new([0; 32]);
    live(deadline)?;
    exchange(peer, &[&sent[..]], &mut incoming[..], deadline)?;
    if *incoming != *expected {
        return Err(Error::Context);
    }
    Ok(())
}

impl<Link: ControlLink> PendingNormalization<'_, Link> {
    pub(in super::super::super::super::super::super) fn wait_for_retirement(
        mut self,
    ) -> Result<(), Error> {
        self.row.link.wait_for_retirement(self.row.deadline)
    }
}

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    /// Run through the first normalization floor. Success reports local
    /// retirement only; no production accessor exposes the result.
    #[allow(clippy::too_many_arguments)]
    pub fn run_normalization<Peer>(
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
        index: IndexPosition,
        inverse: InversePosition,
        normalization: NormalizationPosition,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_inverse(
            row,
            &mut peer,
            project,
            exchange_row,
            interval,
            product,
            truncation,
            index,
            inverse,
            &mut exchange,
        )?
        .stage_normalization(normalization, &mut peer, exchange)?
        .wait_for_retirement()
    }

    /// Run both signed floors and keep the second result on its original link
    /// until retirement. The public source must come from local admission.
    #[allow(clippy::too_many_arguments)]
    pub fn run_public_gamma<Peer>(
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
        index: IndexPosition,
        inverse: InversePosition,
        normalization: NormalizationPosition,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_inverse(
            row,
            &mut peer,
            project,
            exchange_row,
            interval,
            product,
            truncation,
            index,
            inverse,
            &mut exchange,
        )?
        .stage_normalization(normalization, &mut peer, &mut exchange)?
        .stage_gamma(gamma, next, &mut peer, exchange)?
        .wait_for_retirement()
    }
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedNormalization<'_, Link> {
    pub(in super::super::super::super::super::super) fn terminal_oracle(
        &mut self,
        marker: u8,
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        for link in &mut self.0.row.continuations {
            link.send_material(&[marker], self.0.row.deadline)?;
        }
        Ok(Zeroizing::new(
            self.0
                .masks
                .iter()
                .flat_map(|tile| tile.values().iter().copied())
                .collect(),
        ))
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingNormalization<'_, Link> {
    pub(in super::super::super::super::super::super) fn terminal_oracle(
        mut self,
        marker: u8,
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        let mut incoming = [0];
        self.row
            .link
            .read_material(&mut incoming, self.row.deadline)?;
        if incoming != [marker] {
            return Err(Error::Context);
        }
        live(self.row.deadline)?;
        Ok(Zeroizing::new(
            self.outputs
                .iter()
                .flat_map(|tile| tile.values().iter().copied())
                .collect(),
        ))
    }
}
