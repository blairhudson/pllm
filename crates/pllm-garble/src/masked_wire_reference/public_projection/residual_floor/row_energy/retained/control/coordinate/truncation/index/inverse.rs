//! Paired width-896 inverse selection. The dealer retains the output mask
//! with its floor owner; each evaluator retains its masked output and floors
//! on its original link until the owning request retires.
use super::*;
use crate::masked_wire_reference::source_lookup::{self, retained_inverse as native};

mod normalization;
pub use normalization::{
    AcceptedGamma, AcceptedNormalization, GammaDealer, GammaPosition, GammaResources,
    NormalizationDealer, NormalizationPosition, NormalizationResources, PublicGamma, PublicGammaPin,
};

const INVERSE: Staging = Staging {
    ready: b"PLLMVR01",
    permit: b"PLLMVP01",
    staged: b"PLLMVS01",
};

/// Fresh successor pinned independently by all three request owners.
#[derive(Clone, Copy)]
pub struct InversePosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

/// Additional logical capacity while original index and floor owners are live.
/// The link adapter owns any additional transport copies.
pub struct InverseResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
    pub packet_per_role: usize,
}

#[allow(dead_code)] // Simultaneous source, issued packets and return-owner slots.
struct IssueControls<'b, Link> {
    input: AcceptedIndex<'b, Link>,
    issued: Result<native::Issued<'b>, source_lookup::Error>,
    accepted: Result<AcceptedInverse<'b, Link>, Error>,
    control: [ControlFrame; 5],
}

#[allow(dead_code)] // Includes last peer-only confirmation and staged receipt.
struct EvaluateControls<'b, Link> {
    input: PendingIndex<'b, Link>,
    evaluated: Result<native::Evaluated<'b>, source_lookup::Error>,
    confirmation: [Zeroizing<[u8; 32]>; 3],
    staged: Result<PendingInverse<'b, Link>, Error>,
    control: [ControlFrame; 2],
}

impl InverseResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let quote = native::quote().map_err(arithmetic_error)?;
        let dealer = quote
            .dealer
            .checked_add(size_of::<IssueControls<'_, Link>>())
            .ok_or(Error::Resource)?;
        let evaluator_per_role = quote
            .evaluator
            .checked_add(size_of::<EvaluateControls<'_, Link>>())
            .ok_or(Error::Resource)?;
        let combined = evaluator_per_role
            .checked_mul(2)
            .and_then(|roles| roles.checked_add(dealer))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
            packet_per_role: quote.packet,
        })
    }
}

struct InverseCustody<'b, Link> {
    mask: native::DealerOutput<'b>,
    row: AcceptedPair<'b, Link>,
    binding: [u8; 32],
    position: InversePosition,
    _lease: Lease<'b>,
}

/// Single attempt. Material delivery does not authorize publication.
pub struct InverseDealer<'b, Link>(Option<InverseCustody<'b, Link>>);

/// Opaque paired ring50/Q12 output authority, retaining the original floors.
/// Only both staged receipts can create this owner.
pub struct AcceptedInverse<'b, Link>(InverseCustody<'b, Link>);

impl<Link: ControlLink> AcceptedInverse<'_, Link> {
    pub fn retire(self) {
        drop(self.0);
    }
}

impl<'b, Link: ControlLink> InverseDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedInverse<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        INVERSE.accept(
            &mut custody.row.continuations,
            custody.binding,
            custody.row.deadline,
        )?;
        Ok(AcceptedInverse(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedIndex<'b, Link> {
    /// Consume the sealed index once and deliver only role-local material.
    pub fn issue_inverse(self, next: InversePosition) -> Result<InverseDealer<'b, Link>, Error> {
        let IndexCustody {
            mask,
            mut row,
            binding,
            position,
            _lease,
        } = self.0;
        let deadline = row.deadline;
        live(deadline)?;
        let budget = row._lease.budget;
        let mut lease = budget
            .reserve(InverseResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let native = lease
            .split(native::quote().map_err(arithmetic_error)?.dealer)
            .map_err(arithmetic_error)?;
        let input = InverseIndexLoan {
            word: &mask,
            budget,
            principal: Principal::Dealer,
            row: row.position,
            row_issuance: row.issuance,
            predecessor: binding,
            position,
        };
        let native::Issued {
            masks,
            packets,
            binding,
        } = native::issue(input, next, native).map_err(arithmetic_error)?;
        for (link, packet) in row.continuations.iter_mut().zip(packets) {
            live(deadline)?;
            link.send_material(packet.as_bytes(), deadline)?;
        }
        live(deadline)?;
        Ok(InverseDealer(Some(InverseCustody {
            mask: masks,
            row,
            binding,
            position: next,
            _lease: lease,
        })))
    }
}

pub(in super::super::super::super::super) struct PendingInverse<'b, Link> {
    output: source_lookup::MaskedOutput<'b>,
    row: PrivateStage<'b, Link>,
    binding: [u8; 32],
    position: InversePosition,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingIndex<'b, Link> {
    pub(in super::super::super::super::super) fn stage_inverse<Peer>(
        self,
        next: InversePosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingInverse<'b, Link>, Error> {
        let Self {
            output,
            mut row,
            binding,
            position,
            _lease,
        } = self;
        let deadline = row.deadline;
        live(deadline)?;
        let budget = row._lease.budget;
        let mut lease = budget
            .reserve(InverseResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let native = lease
            .split(native::quote().map_err(arithmetic_error)?.evaluator)
            .map_err(arithmetic_error)?;
        let role = row.input.role;
        let input = InverseIndexLoan {
            word: &output,
            budget,
            principal: Principal::Evaluator(role),
            row: row.position,
            row_issuance: row.issuance,
            predecessor: binding,
            position,
        };
        let native::Evaluated { output, binding } = native::evaluate(
            input,
            next,
            role,
            native,
            |bytes| {
                row.link
                    .read_material(bytes, deadline)
                    .map_err(|_| source_lookup::Error::Context)
            },
            |outgoing, incoming| {
                live(deadline).map_err(|_| source_lookup::Error::Context)?;
                exchange(peer, outgoing, incoming, deadline)
                    .map_err(|_| source_lookup::Error::Context)
            },
        )
        .map_err(arithmetic_error)?;
        let completion = |sender| {
            Zeroizing::new(<[u8; 32]>::from(
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained.recsqrt13.peer-completion.v1\0")
                    .chain_update(binding)
                    .chain_update([sender])
                    .chain_update(output.values()[0].to_le_bytes())
                    .finalize(),
            ))
        };
        let sent = completion(role);
        let expected = completion(role ^ 1);
        let mut incoming = Zeroizing::new([0; 32]);
        live(deadline)?;
        exchange(peer, &[&sent[..]], &mut incoming[..], deadline)?;
        if *incoming != *expected {
            return Err(Error::Context);
        }
        INVERSE.stage(&mut row.link, binding, role, deadline)?;
        Ok(PendingInverse {
            output,
            row,
            binding,
            position: next,
            _lease: lease,
        })
    }
}

impl<Link: ControlLink> PendingInverse<'_, Link> {
    pub(in super::super::super::super::super) fn wait_for_retirement(
        mut self,
    ) -> Result<(), Error> {
        self.row.link.wait_for_retirement(self.row.deadline)
    }
}

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    /// Run the protected inverse lookup through role-local retirement.
    #[allow(clippy::too_many_arguments)]
    pub fn run_inverse<Peer>(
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
        exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_inverse(
            row, &mut peer, project, exchange_row, interval, product, truncation, index,
            inverse, exchange,
        )?
        .wait_for_retirement()
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_completed_inverse<Peer>(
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
        index: IndexPosition,
        inverse: InversePosition,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingInverse<'b, Link>, Error> {
        self.stage_completed_truncation(
            row,
            peer,
            project,
            exchange_row,
            interval,
            product,
            truncation,
            &mut exchange,
        )?
        .stage_index(index, peer, &mut exchange)?
        .stage_inverse(inverse, peer, exchange)
    }
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedInverse<'_, Link> {
    pub(in super::super::super::super::super) fn terminal_oracle(
        &mut self,
        marker: u8,
    ) -> Result<u64, Error> {
        let row = &mut self.0.row;
        assert_eq!(
            row.dealer
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum::<usize>(),
            WIDTH
        );
        for link in &mut row.continuations {
            link.send_material(&[marker], row.deadline)?;
        }
        Ok(*self.0.mask.word())
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingInverse<'_, Link> {
    pub(in super::super::super::super::super) fn terminal_oracle(
        mut self,
        marker: u8,
    ) -> Result<u64, Error> {
        let mut received = [0];
        self.row
            .link
            .read_material(&mut received, self.row.deadline)?;
        if received != [marker] {
            return Err(Error::Context);
        }
        live(self.row.deadline)?;
        assert_eq!(
            self.row
                .input
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum::<usize>(),
            WIDTH
        );
        Ok(self.output.values()[0])
    }
}
