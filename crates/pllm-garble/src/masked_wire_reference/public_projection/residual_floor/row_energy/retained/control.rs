//! Managed retained row release on fixed, authenticated role links.
use super::*;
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
            _lease,
        })
    }
}

/// One accepted pair of opaque continuation endpoints, with dealer material
/// still in its original owner. No API splits this into individual releases.
#[allow(dead_code)] // Consumed by a separate native successor in a later slice.
pub struct AcceptedPair<'b, Link> {
    pub(super) dealer: DealerInput<'b>,
    pub(super) continuations: [Link; 2],
    _lease: Lease<'b>,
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
    deadline: Instant,
    _lease: Lease<'b>,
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
