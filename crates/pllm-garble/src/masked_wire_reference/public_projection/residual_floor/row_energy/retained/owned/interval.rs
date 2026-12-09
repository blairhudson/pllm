//! Local schedule adapter for the generated width-896 energy profile.
use super::super::control::{Attempt as Managed, PendingInterval};
use super::*;
#[cfg(test)]
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
use std::{
    io::{Read, Write},
    os::unix::net::UnixStream,
    time::Instant,
};

/// Both protected Interval50 outputs and all three original retained owners.
/// Keeps each role's peer and dealer endpoint live until retirement.
struct LocalGeneratedInterval<'b> {
    dealer: AcceptedInterval<'b, Link>,
    roles: [RoleInterval<'b>; 2],
}

impl LocalGeneratedInterval<'_> {
    fn retire(self) {
        let Self { dealer, roles } = self;
        dealer.retire();
        drop(roles);
    }
}

struct RoleInterval<'b> {
    #[allow(dead_code)] // Custody until the next owning subscriber.
    pending: PendingInterval<'b, Link>,
    _peer: Peer<'b>,
}

impl<'b> LocalGeneratedRequest<'_, '_, 'b> {
    /// Execute one locally approved generated row through managed Interval50.
    /// `next` is the trusted local schedule's independently selected successor;
    /// the role links and predecessor handles are created inside this attempt.
    /// Returns after bilateral acceptance and local retirement of all owners.
    pub fn execute_interval(
        &mut self,
        gate: &[i64],
        up: &[i64],
        residual: &[i64],
        next: IntervalPosition,
        deadline: Instant,
    ) -> Result<(), Error> {
        self.run_interval(gate, up, residual, next, deadline, Fault::None)?
            .retire();
        Ok(())
    }

    fn run_interval(
        &mut self,
        gate: &[i64],
        up: &[i64],
        residual: &[i64],
        next: IntervalPosition,
        deadline: Instant,
        fault: Fault,
    ) -> Result<LocalGeneratedInterval<'b>, Error> {
        let mut attempt = self.0.take().ok_or(Error::Consumed)?;
        // Only the admitted generated producer can mark its three original
        // retention slots managed, before any retained binding is minted.
        for slot in &mut attempt.slots {
            slot.admission.issuance = Some(attempt.issuance);
        }
        let ([d0, d1], [l, r]) = links(&fault)?;
        let [a, b] = socket_pair()?;
        let [dealer, left, right] = &attempt.slots;
        // Reserve the managed endpoints before any projection or row material.
        let dealer_lease = Managed::<[Link; 2]>::reserve(&dealer.admission, deadline, 4)?;
        let left_lease = Managed::<Link>::reserve(&left.admission, deadline, 2)?;
        let right_lease = Managed::<Link>::reserve(&right.admission, deadline, 2)?;
        let row_frame_bytes = row_frame_bytes()?;
        let a = Peer::new(a, left.admission.budget, row_frame_bytes)?;
        let b = Peer::new(b, right.admission.budget, row_frame_bytes)?;
        let ProducedRow {
            position,
            prepared,
            evaluators: [left_row, right_row],
            _rows,
        } = attempt.prepare(gate, up, residual)?;
        let [dealer, left, right] = attempt.slots.map(|slot| slot.admission);
        let dealer = Managed::reserved(dealer, [d0, d1], deadline, dealer_lease);
        let left = Managed::reserved(left, l, deadline, left_lease);
        let right = Managed::reserved(right, r, deadline, right_lease);
        // Each task takes exactly one original evaluator backing and its fixed
        // role links all the way through the row and Interval50 staging.
        let fault = &fault;
        thread::scope(|scope| {
            let left = thread::Builder::new()
                .spawn_scoped(scope, move || evaluate(left, left_row, a, next, fault))
                .map_err(|_| Error::Resource)?;
            let Ok(right) = thread::Builder::new()
                .spawn_scoped(scope, move || evaluate(right, right_row, b, next, fault))
            else {
                // Close the live role's material link before the scope joins it.
                drop(dealer);
                return Err(Error::Resource);
            };
            let accepted = dealer
                .accept_row(position, prepared)
                .and_then(|row| row.issue_interval(next))
                .and_then(|mut stage| stage.accept());
            let left = left.join().map_err(|_| Error::Context)?;
            let right = right.join().map_err(|_| Error::Context)?;
            Ok(LocalGeneratedInterval {
                dealer: accepted?,
                roles: [left?, right?],
            })
        })
    }
}

fn evaluate<'b>(
    mut managed: Managed<'b, Link>,
    produced: ProducedEvaluator<'b>,
    mut peer: Peer<'b>,
    next: IntervalPosition,
    #[cfg_attr(not(test), allow(unused_variables))] fault: &Fault,
) -> Result<RoleInterval<'b>, Error> {
    let (position, wire, backing) = produced.row;
    let Principal::Evaluator(role) = managed.admission.principal else {
        return Err(Error::Context);
    };
    let deadline = managed.deadline;
    let (completed, ready) = managed.admission.evaluate_backing(
        position,
        wire,
        backing,
        role,
        produced.storage,
        (
            |bytes| {
                managed
                    .links
                    .read_material(bytes, deadline)
                    .map_err(|_| arithmetic::Error::Context)
            },
            |outgoing, expected| {
                let mut incoming = Zeroizing::new(vec![0; expected]);
                peer.exchange(&[outgoing], &mut incoming, deadline)?;
                Ok(incoming)
            },
        ),
    )?;
    #[cfg(test)]
    let next = if matches!(fault, Fault::SubstituteSuccessor) && role == 1 {
        IntervalPosition {
            exponent_wire: [99; 32],
            ..next
        }
    } else {
        next
    };
    let interval = managed
        .stage_row(position, completed, ready)?
        .read_interval(next)?;
    #[cfg(test)]
    if matches!(fault, Fault::SubstituteOwner) && role == 1 {
        return interval
            .evaluate_wrong_input_owner(&mut peer)
            .map(|_| unreachable!());
    }
    let pending = interval.evaluate(&mut peer, Peer::exchange)?.stage()?;
    Ok(RoleInterval {
        pending,
        _peer: peer,
    })
}

pub(super) fn row_frame_bytes() -> Result<usize, Error> {
    let lanes = WIDTH.min(MAX_LANES);
    let floor = arithmetic::resources(profile(lanes)).map_err(arithmetic_error)?;
    // The two incoming floor frames can coexist. Interval50 accounts for its
    // own receive buffers, as does the retained row completion exchange.
    Ok((2 * floor.frame_bytes).max(tile_cost(lanes)?.peer_bytes))
}

fn socket_pair() -> Result<[UnixStream; 2], Error> {
    let (a, b) = UnixStream::pair().map_err(|_| Error::Resource)?;
    Ok([a, b])
}

pub(super) fn timeout(deadline: Instant) -> Result<std::time::Duration, Error> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or(Error::Context)
}

pub(super) fn read(stream: &mut UnixStream, bytes: &mut [u8], deadline: Instant) -> Result<(), Error> {
    // Reapply the absolute deadline on short reads as well.
    let mut rest = bytes;
    while !rest.is_empty() {
        stream
            .set_read_timeout(Some(timeout(deadline)?))
            .map_err(|_| Error::Context)?;
        let received = stream.read(rest).map_err(|_| Error::Context)?;
        if received == 0 {
            return Err(Error::Context);
        }
        rest = &mut rest[received..];
    }
    Ok(())
}

pub(super) fn write(stream: &mut UnixStream, bytes: &[u8], deadline: Instant) -> Result<(), Error> {
    let mut rest = bytes;
    while !rest.is_empty() {
        stream
            .set_write_timeout(Some(timeout(deadline)?))
            .map_err(|_| Error::Context)?;
        let sent = stream.write(rest).map_err(|_| Error::Context)?;
        if sent == 0 {
            return Err(Error::Context);
        }
        rest = &rest[sent..];
    }
    Ok(())
}

struct Peer<'b> {
    socket: UnixStream,
    _lease: Lease<'b>,
}

impl<'b> Peer<'b> {
    fn new(
        socket: UnixStream,
        budget: &'b arithmetic::Budget,
        row_frame_bytes: usize,
    ) -> Result<Self, Error> {
        let _lease = budget
            .reserve(size_of::<Self>() + row_frame_bytes)
            .map_err(arithmetic_error)?;
        Ok(Self { socket, _lease })
    }

    fn exchange(
        &mut self,
        outgoing: &[&[u8]],
        incoming: &mut [u8],
        deadline: Instant,
    ) -> Result<(), Error> {
        for bytes in outgoing {
            write(&mut self.socket, bytes, deadline)?;
        }
        read(&mut self.socket, incoming, deadline)
    }
}

struct Link {
    socket: UnixStream,
    #[cfg(test)]
    receipt: Option<ReceiptFault>,
}

enum Fault {
    None,
    #[cfg(test)]
    SubstituteOwner,
    #[cfg(test)]
    SubstituteSuccessor,
    #[cfg(test)]
    LoseLastReceipt(Arc<AtomicU8>),
}

#[cfg(test)]
enum ReceiptFault {
    ObserveFirst(Arc<AtomicU8>),
    DropLast(Arc<AtomicU8>),
}

fn links(
    #[cfg_attr(not(test), allow(unused_variables))] fault: &Fault,
) -> Result<([Link; 2], [Link; 2]), Error> {
    let [d0, l] = socket_pair()?.map(|socket| Link {
        socket,
        #[cfg(test)]
        receipt: None,
    });
    let [d1, r] = socket_pair()?.map(|socket| Link {
        socket,
        #[cfg(test)]
        receipt: None,
    });
    #[cfg(test)]
    let (d0, r) = if let Fault::LoseLastReceipt(trace) = fault {
        (
            Link {
                receipt: Some(ReceiptFault::ObserveFirst(trace.clone())),
                ..d0
            },
            Link {
                receipt: Some(ReceiptFault::DropLast(trace.clone())),
                ..r
            },
        )
    } else {
        (d0, r)
    };
    Ok(([d0, d1], [l, r]))
}

impl ControlLink for Link {
    fn read_control(&mut self, frame: &mut ControlFrame, deadline: Instant) -> Result<(), Error> {
        read(&mut self.socket, frame, deadline)?;
        #[cfg(test)]
        if let Some(ReceiptFault::ObserveFirst(trace)) = &self.receipt {
            if frame.starts_with(b"PLLMIS01\0") {
                trace.fetch_or(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn send_control(&mut self, frame: &ControlFrame, deadline: Instant) -> Result<(), Error> {
        #[cfg(test)]
        if let Some(ReceiptFault::DropLast(trace)) = &self.receipt {
            if frame.starts_with(b"PLLMIS01\x01") {
                // Local stage returns as if it sent the receipt. Dealer sees EOF.
                self.socket
                    .shutdown(std::net::Shutdown::Write)
                    .map_err(|_| Error::Context)?;
                trace.fetch_or(2, Ordering::Relaxed);
                return Ok(());
            }
        }
        write(&mut self.socket, frame, deadline)
    }

    fn read_material(&mut self, bytes: &mut [u8], deadline: Instant) -> Result<(), Error> {
        read(&mut self.socket, bytes, deadline)
    }

    fn send_material(&mut self, bytes: &[u8], deadline: Instant) -> Result<(), Error> {
        write(&mut self.socket, bytes, deadline)
    }

    fn wait_for_retirement(&mut self, deadline: Instant) -> Result<(), Error> {
        self.socket
            .set_read_timeout(Some(timeout(deadline)?))
            .map_err(|_| Error::Context)?;
        match self.socket.read(&mut [0]) {
            Ok(0) => Ok(()),
            _ => Err(Error::Context),
        }
    }
}

#[cfg(test)]
mod tests;
