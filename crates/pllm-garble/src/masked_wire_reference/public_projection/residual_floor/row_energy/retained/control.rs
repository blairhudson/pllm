//! Managed retained row release on fixed, authenticated role links.
use super::*;
use crate::masked_wire_reference::source_lookup::interval50::ingress;
use std::time::{Duration, Instant};

const READY: &[u8; 8] = b"PLLMMR01";
const PERMIT: &[u8; 8] = b"PLLMMP01";
const STAGED: &[u8; 8] = b"PLLMMS01";
const MAX_ATTEMPT: Duration = Duration::from_secs(120);
pub const CONTROL_BYTES: usize = 41;
pub type ControlFrame = [u8; CONTROL_BYTES];

/// A trusted transport adapter for one authenticated endpoint. Control I/O
/// must use the supplied absolute deadline and one exact record per call.
/// Dropping the endpoint closes it; a replacement connection cannot take over.
pub trait ControlLink {
    fn read_control(&mut self, frame: &mut ControlFrame, deadline: Instant) -> Result<(), Error>;
    fn send_control(&mut self, frame: &ControlFrame, deadline: Instant) -> Result<(), Error>;
    fn read_material(&mut self, bytes: &mut [u8], deadline: Instant) -> Result<(), Error>;
    fn send_material(&mut self, bytes: &[u8], deadline: Instant) -> Result<(), Error>;
    /// Hold custody until EOF, cancellation or the absolute deadline.
    fn wait_for_retirement(&mut self, deadline: Instant) -> Result<(), Error>;
}

fn live(deadline: Instant) -> Result<(), Error> {
    if Instant::now() >= deadline {
        return Err(Error::Context);
    }
    Ok(())
}

fn frame(kind: &[u8; 8], binding: Binding, role: u8) -> ControlFrame {
    let mut frame = [0; CONTROL_BYTES];
    frame[..8].copy_from_slice(kind);
    frame[8] = role;
    frame[9..].copy_from_slice(&binding.digest);
    frame
}

fn receive(
    kind: &[u8; 8],
    binding: Binding,
    role: u8,
    mut read: impl FnMut(&mut ControlFrame) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut incoming = [0; CONTROL_BYTES];
    read(&mut incoming)?;
    if incoming != frame(kind, binding, role) {
        return Err(Error::Context);
    }
    Ok(())
}

struct Attempt<'b, Link> {
    admission: Admission<'b>,
    links: Link,
    deadline: Instant,
    _lease: Lease<'b>,
}

impl<'b, Link> Attempt<'b, Link> {
    fn new(
        admission: Admission<'b>,
        links: Link,
        deadline: Instant,
        control_slots: usize,
    ) -> Result<Self, Error> {
        let now = Instant::now();
        if deadline <= now || deadline.duration_since(now) > MAX_ATTEMPT {
            return Err(Error::Context);
        }
        let _lease = admission
            .budget
            .reserve(size_of::<Self>() + control_slots * CONTROL_BYTES)
            .map_err(arithmetic_error)?;
        Ok(Self {
            admission,
            links,
            deadline,
            _lease,
        })
    }
}

/// One slot in the authenticated request owner, with role 0 and role 1
/// endpoints pinned at admission. Construct only at local schedule admission,
/// never from an incoming frame or a reconnect. Keep even the spent owner
/// until the request retires.
pub struct ManagedRequest<'b, Link>(Option<Attempt<'b, [Link; 2]>>);

impl<'b, Link: ControlLink> ManagedRequest<'b, Link> {
    pub fn new(
        position: Position,
        source: &TiledProjection<'_>,
        issuance: [u8; 32],
        budget: &'b arithmetic::Budget,
        links: [Link; 2],
        deadline: Instant,
    ) -> Result<Self, Error> {
        let admission =
            Admission::new_channel(position, source, Principal::Dealer, issuance, budget);
        Ok(Self(Some(Attempt::new(admission, links, deadline, 4)?)))
    }

    /// Burn the slot before any producer I/O. `project` is the already
    /// authorized predecessor driver; it must observe the same deadline.
    pub fn finish(
        &mut self,
        row: ProjectionRow<'_, '_>,
        residual: &[i64],
        project: impl FnOnce(&mut ProjectionRow<'_, '_>, [&mut Link; 2], Instant) -> Result<(), Error>,
    ) -> Result<AcceptedPair<'b, Link>, Error> {
        let mut attempt = self.0.take().ok_or(Error::Consumed)?;
        let Attempt {
            admission,
            links,
            deadline,
            ..
        } = &mut attempt;
        let deadline = *deadline;
        live(deadline)?;
        let position = admission.claim(&row, Principal::Dealer)?;
        let issuance = admission.issuance.ok_or(Error::Context)?;
        let [left, right] = &mut *links;
        let prepared = admission.prepare_claimed(position, row, residual, |row| {
            project(row, [left, right], deadline)
        })?;
        for link in &mut *links {
            link.send_material(prepared.addend(), deadline)?;
        }
        for tile in prepared.tiles() {
            for (role, link) in links.iter_mut().enumerate() {
                link.send_material(tile.floor[role].as_bytes(), deadline)?;
                link.send_material(tile.product[role].as_bytes(), deadline)?;
            }
        }
        let pending = prepared.retire_packets();
        let binding = pending.0.binding;
        for (role, link) in links.iter_mut().enumerate() {
            receive(READY, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
        }
        for (role, link) in links.iter_mut().enumerate() {
            link.send_control(&frame(PERMIT, binding, role as u8), deadline)?;
        }
        for (role, link) in links.iter_mut().enumerate() {
            receive(STAGED, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
        }
        live(deadline)?;
        let Attempt { links, _lease, .. } = attempt;
        // Sole acceptance: past both staged receipts, move all three owners
        // together. Every earlier exit drops pending material and both links.
        Ok(AcceptedPair {
            dealer: pending.0,
            continuations: links,
            position,
            issuance,
            deadline,
            _lease,
        })
    }
}

/// One accepted pair of opaque continuation endpoints, with dealer material
/// still in its original owner. No API splits this into individual releases.
pub struct AcceptedPair<'b, Link> {
    pub(super) dealer: DealerInput<'b>,
    pub(super) continuations: [Link; 2],
    position: Position,
    issuance: [u8; 32],
    deadline: Instant,
    _lease: Lease<'b>,
}

/// Fixed successor from authenticated schedule state. The same fresh issuance
/// and ordered wires must be pinned independently at all three principals.
#[derive(Clone, Copy)]
pub struct IntervalPosition {
    pub issuance: [u8; 32],
    pub exponent_wire: [u8; 32],
    pub multiplier_wire: [u8; 32],
}

/// Additional logical capacity while all retained predecessor owners are live.
/// Excludes any external transport copies made by a link adapter.
pub struct IntervalResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
    pub packet_per_role: usize,
}

impl IntervalResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let native = ingress::quote().map_err(arithmetic_error)?;
        let dealer_owner = size_of::<IntervalDealer<'_, Link>>();
        let evaluator_owner = size_of::<IntervalEvaluator<'_, Link>>()
            .checked_add(size_of::<PendingInterval<'_, Link>>())
            .ok_or(Error::Resource)?;
        let dealer = native
            .dealer
            .checked_add(dealer_owner)
            .ok_or(Error::Resource)?;
        let evaluator_per_role = native
            .evaluator
            .checked_add(evaluator_owner)
            .ok_or(Error::Resource)?;
        let combined = evaluator_owner
            .checked_mul(2)
            .and_then(|eval| eval.checked_add(dealer_owner))
            .and_then(|owners| owners.checked_add(native.combined))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
            packet_per_role: ingress::PACKET_BYTES,
        })
    }
}

pub(in crate::masked_wire_reference) struct IntervalMaskLoan<'a> {
    input: &'a DealerInput<'a>,
    admission: IntervalReadLoan<'a>,
}

impl IntervalMaskLoan<'_> {
    pub(in crate::masked_wire_reference) fn mask(&self) -> u64 {
        *self.input.mask
    }

    pub(in crate::masked_wire_reference) fn admission(&self) -> &IntervalReadLoan<'_> {
        &self.admission
    }
}

// Only the accepted/staged control owners mint these local loans. They cannot
// be decoded from a frame; the evaluator loan carries no mask or scalar.
pub(in crate::masked_wire_reference) struct IntervalReadLoan<'a> {
    predecessor: [u8; 32],
    budget: &'a arithmetic::Budget,
    principal: Principal,
    input_owner: Option<usize>,
}

impl IntervalReadLoan<'_> {
    pub(in crate::masked_wire_reference) fn admits(
        &self,
        predecessor: [u8; 32],
        budget: &arithmetic::Budget,
        principal: Principal,
    ) -> bool {
        self.predecessor == predecessor
            && std::ptr::eq(self.budget, budget)
            && self.principal == principal
    }

    pub(in crate::masked_wire_reference) fn role(&self) -> Option<u8> {
        match self.principal {
            Principal::Evaluator(role) => Some(role),
            Principal::Dealer => None,
        }
    }

    pub(in crate::masked_wire_reference) fn input_owner(&self) -> Option<usize> {
        self.input_owner
    }
}

fn input_owner(input: &EvaluatorInput<'_>) -> usize {
    // Import and evaluation hold the original nonempty floor allocation live.
    // Its address is a local identity only, never dereferenced or serialized.
    input.floors.tiles.as_ptr().addr()
}

pub(in crate::masked_wire_reference) struct IntervalValueLoan<'a, 'b>(&'a mut EvaluatorInput<'b>);

impl IntervalValueLoan<'_, '_> {
    pub(in crate::masked_wire_reference) fn take_masked(
        self,
        predecessor: [u8; 32],
        budget: &arithmetic::Budget,
        role: u8,
        owner: usize,
    ) -> Result<Zeroizing<u64>, arithmetic::Error> {
        let input = self.0;
        if !input.binding.managed
            || input.binding.digest != predecessor
            || input.role != role
            || !std::ptr::eq(input.floors._lease.budget, budget)
            || input.floors.tiles.is_empty()
            || input_owner(input) != owner
        {
            return Err(arithmetic::Error::Context);
        }
        Ok(std::mem::replace(&mut input.word, Zeroizing::new(0)))
    }
}

/// Dealer custody after issuing both role packets. No mask, packet, or endpoint
/// accessor; dropping the owner retires both endpoints together.
#[allow(dead_code)]
pub struct IntervalDealer<'b, Link> {
    _material: ingress::DealerMaterial<'b>,
    _row: AcceptedPair<'b, Link>,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> AcceptedPair<'b, Link> {
    /// Consume an accepted retained position before any Interval50 allocation
    /// or I/O. Both packets are complete before either is sent; a failed send
    /// closes both links. Only fresh role-local material crosses those links.
    pub fn issue_interval(
        mut self,
        next: IntervalPosition,
    ) -> Result<IntervalDealer<'b, Link>, Error> {
        live(self.deadline)?;
        let binding = ingress::Binding::new(
            self.position,
            self.dealer.binding.digest,
            self.issuance,
            next,
        )
        .map_err(arithmetic_error)?;
        let quote = IntervalResources::for_link::<Link>()?;
        let mut reservation = self
            ._lease
            .budget
            .reserve(quote.dealer)
            .map_err(arithmetic_error)?;
        let owner = reservation
            .split(size_of::<IntervalDealer<'_, Link>>())
            .map_err(arithmetic_error)?;
        let loan = IntervalMaskLoan {
            input: &self.dealer,
            admission: IntervalReadLoan {
                predecessor: self.dealer.binding.digest,
                budget: self._lease.budget,
                principal: Principal::Dealer,
                input_owner: None,
            },
        };
        let (material, packets) =
            ingress::issue(loan, binding, reservation).map_err(arithmetic_error)?;
        for (link, packet) in self.continuations.iter_mut().zip(packets) {
            live(self.deadline)?;
            link.send_material(packet.as_bytes(), self.deadline)?;
        }
        live(self.deadline)?;
        Ok(IntervalDealer {
            _material: material,
            _row: self,
            _lease: owner,
        })
    }
}

/// The evaluator-side slot for the same authorized position and issuance.
pub struct EvaluatorRequest<'b, Link>(Option<Attempt<'b, Link>>);

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    pub fn new(
        position: Position,
        source: &TiledProjection<'_>,
        role: u8,
        issuance: [u8; 32],
        budget: &'b arithmetic::Budget,
        link: Link,
        deadline: Instant,
    ) -> Result<Self, Error> {
        if role > 1 {
            return Err(Error::Context);
        }
        let admission = Admission::new_channel(
            position,
            source,
            Principal::Evaluator(role),
            issuance,
            budget,
        );
        Ok(Self(Some(Attempt::new(admission, link, deadline, 2)?)))
    }

    /// Stage privately and hold the owners only for the bounded attempt.
    pub fn run<Peer>(
        &mut self,
        row: ProjectionRow<'_, '_>,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(), Error> {
        let mut staged = self.stage(row, peer, project, exchange)?;
        staged.link.wait_for_retirement(staged.deadline)
    }

    /// Consume the same local request slot as `run`. Read one fresh role
    /// packet only after privately staging predecessor custody. No evaluation
    /// or release occurs here.
    pub fn stage_interval<Peer>(
        &mut self,
        row: ProjectionRow<'_, '_>,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
        expected: IntervalPosition,
    ) -> Result<IntervalEvaluator<'b, Link>, Error> {
        self.stage(row, peer, project, exchange)?
            .read_interval(expected)
    }

    /// Drive Interval50 over the same authenticated peer endpoint that stages
    /// row energy. `peer` must own that endpoint. The trusted adapter exchanges
    /// exact records under the original deadline without retaining frame copies
    /// or replacing the endpoint. Failure drops the local peer and dealer links.
    pub fn run_interval<Peer>(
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
        expected: IntervalPosition,
        exchange_interval: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingInterval<'b, Link>, Error> {
        self.stage_interval(row, &mut peer, project, exchange_row, expected)?
            .evaluate(peer, exchange_interval)
    }

    /// A permit authorizes private staging only. The evaluator-only peer
    /// exchange never passes through the dealer link.
    pub(super) fn stage<Peer>(
        &mut self,
        mut row: ProjectionRow<'_, '_>,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        mut exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<PrivateStage<'b, Link>, Error> {
        let mut attempt = self.0.take().ok_or(Error::Consumed)?;
        let Attempt {
            admission,
            links: link,
            deadline,
            ..
        } = &mut attempt;
        let deadline = *deadline;
        live(deadline)?;
        let Principal::Evaluator(role) = admission.principal else {
            return Err(Error::Context);
        };
        let position = admission.claim(&row, Principal::Evaluator(role))?;
        let issuance = admission.issuance.ok_or(Error::Context)?;
        let storage = admission.reserve_evaluator(row.projection.outputs)?;
        project(&mut row, link, peer, deadline)?;
        let (completed, ready) = admission.evaluate_channel_claimed(
            position,
            row,
            role,
            storage,
            |bytes| {
                link.read_material(bytes, deadline)
                    .map_err(|_| arithmetic::Error::Context)
            },
            |outgoing, expected| exchange(peer, outgoing, expected, deadline),
        )?;
        let binding = ready.binding;
        link.send_control(&frame(READY, binding, role), deadline)?;
        receive(PERMIT, binding, role, |record| {
            link.read_control(record, deadline)
        })?;
        live(deadline)?;
        let Attempt {
            links: link,
            _lease,
            ..
        } = attempt;
        let mut staged = PrivateStage {
            input: completed.0,
            link,
            position,
            issuance,
            deadline,
            _lease,
        };
        // Only public attempt/output identity. Neither the masked word nor
        // its peer-only completion digest enters the staged receipt.
        staged
            .link
            .send_control(&frame(STAGED, binding, role), deadline)?;
        Ok(staged)
    }
}

/// Provisional role-local custody. Dropping it erases local staging and closes
/// the attempt endpoint. There is no local conversion to an accepted input.
#[allow(dead_code)] // Held for the owning consumer; no scalar export.
pub(super) struct PrivateStage<'b, Link> {
    pub(super) input: EvaluatorInput<'b>,
    pub(super) link: Link,
    position: Position,
    issuance: [u8; 32],
    deadline: Instant,
    _lease: Lease<'b>,
}

/// Fresh evaluator custody of one role's material and its original floor tiles
/// and masked scalar. Both outputs still require a paired evaluation protocol.
pub struct IntervalEvaluator<'b, Link> {
    material: ingress::EvaluatorMaterial<'b>,
    row: PrivateStage<'b, Link>,
    lease: Lease<'b>,
}

/// Paired masked outputs and independently retained original floors. No
/// release or output accessor exists at the current boundary.
#[allow(dead_code)]
pub struct PendingInterval<'b, Link> {
    values: ingress::PendingValues<'b>,
    row: PrivateStage<'b, Link>,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> IntervalEvaluator<'b, Link> {
    pub(super) fn evaluate<Peer>(
        self,
        mut peer: Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingInterval<'b, Link>, Error> {
        let Self {
            material,
            mut row,
            mut lease,
        } = self;
        let deadline = row.deadline;
        live(deadline)?;
        let pending_lease = lease
            .split(size_of::<PendingInterval<'_, Link>>())
            .map_err(arithmetic_error)?;
        let values = material
            .evaluate(IntervalValueLoan(&mut row.input), |outgoing, incoming| {
                live(deadline).map_err(|_| arithmetic::Error::Context)?;
                exchange(&mut peer, outgoing, incoming, deadline)
                    .map_err(|_| arithmetic::Error::Context)
            })
            .map_err(arithmetic_error)?;
        live(deadline)?;
        Ok(PendingInterval {
            values,
            row,
            _lease: pending_lease,
        })
    }
}

#[cfg(test)]
impl<'b, Link: ControlLink> IntervalEvaluator<'b, Link> {
    pub(super) fn evaluate_wrong_input_owner<Peer>(
        mut self,
        peer: Peer,
    ) -> Result<PendingInterval<'b, Link>, Error> {
        // Replace the owner with an equal-content allocation on the same
        // budget, keeping the original backing alive to rule out address reuse.
        let floors = &mut self.row.input.floors.tiles;
        let mut original = std::mem::take(floors);
        floors.extend(original.drain(..));
        let result = self.evaluate(peer, |_, _, _, _| panic!("foreign owner reached peer I/O"));
        drop(original);
        result
    }
}

#[cfg(test)]
impl<Link> PendingInterval<'_, Link> {
    pub(super) fn oracle(&self) -> ([u64; 2], usize) {
        (
            self.values.oracle_words(),
            self.row
                .input
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum(),
        )
    }
}

#[cfg(test)]
impl<Link> IntervalDealer<'_, Link> {
    pub(super) fn oracle_masks(&self) -> [u64; 2] {
        self._material.oracle_masks()
    }
}

impl<'b, Link: ControlLink> PrivateStage<'b, Link> {
    pub(super) fn read_interval(
        mut self,
        expected: IntervalPosition,
    ) -> Result<IntervalEvaluator<'b, Link>, Error> {
        live(self.deadline)?;
        let binding = ingress::Binding::new(
            self.position,
            self.input.binding.digest,
            self.issuance,
            expected,
        )
        .map_err(arithmetic_error)?;
        let quote = IntervalResources::for_link::<Link>()?;
        let mut reservation = self
            ._lease
            .budget
            .reserve(quote.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let owner = reservation
            .split(
                size_of::<IntervalEvaluator<'_, Link>>() + size_of::<PendingInterval<'_, Link>>(),
            )
            .map_err(arithmetic_error)?;
        let admission = IntervalReadLoan {
            predecessor: self.input.binding.digest,
            budget: self._lease.budget,
            principal: Principal::Evaluator(self.input.role),
            input_owner: Some(input_owner(&self.input)),
        };
        let material = ingress::read(admission, binding, reservation, |bytes| {
            self.link
                .read_material(bytes, self.deadline)
                .map_err(|_| arithmetic::Error::Context)
        })
        .map_err(arithmetic_error)?;
        live(self.deadline)?;
        Ok(IntervalEvaluator {
            material,
            row: self,
            lease: owner,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_rejects_foreign_binding_role_and_phase() {
        let expected = Binding {
            digest: [3; 32],
            managed: true,
        };
        for (phase, wrong_phase) in [(READY, PERMIT), (STAGED, READY)] {
            for foreign in [
                frame(wrong_phase, expected, 0),
                frame(phase, expected, 1),
                frame(
                    phase,
                    Binding {
                        digest: [4; 32],
                        ..expected
                    },
                    0,
                ),
            ] {
                assert_eq!(
                    receive(phase, expected, 0, |bytes| {
                        *bytes = foreign;
                        Ok(())
                    }),
                    Err(Error::Context)
                );
            }
        }
    }
}
