//! One-shot, role-local conformance adapter for inherited UNIX endpoints.
//! Only native material and protocol frames cross these links; active owners
//! are constructed and retired in their own processes.
use super::super::control::{Attempt as Managed, PrivateStage};
use super::interval::{read, row_frame_bytes, timeout, write};
use super::*;
use std::{cell::Cell, io::Read, net::Shutdown, os::unix::net::UnixStream, rc::Rc, time::Instant};

mod fixture;
mod mock_pair;

const PREFLIGHT: [u8; 1] = [1];
const ROW_STAGED: &[u8; 8] = b"PLLMMS01";

#[derive(Clone, Copy)]
struct Schedule {
    position: Position,
    pin: GeneratedEnergyPin,
    issuance: [u8; 32],
    next: IntervalPosition,
}

impl Schedule {
    fn owner<'b>(
        self,
        projection: &TiledProjection<'_>,
        principal: Principal,
        budget: &'b arithmetic::Budget,
    ) -> Result<Admission<'b>, Error> {
        if self.issuance == [0; 32] {
            return Err(Error::Context);
        }
        // Validate the locally scheduled successor before producer I/O. The
        // actual predecessor binding is minted only after the producer runs.
        crate::masked_wire_reference::source_lookup::interval50::ingress::Binding::new(
            self.position,
            [1; 32],
            self.issuance,
            self.next,
        )
        .map_err(arithmetic_error)?;
        let mut admission =
            Admission::new_generated(self.position, projection, self.pin, principal, budget)?;
        admission.issuance = Some(self.issuance);
        Ok(admission)
    }

    fn row<'p, 'a>(
        self,
        projection: &'p TiledProjection<'a>,
    ) -> Result<ProjectionRow<'p, 'a>, Error> {
        projection.row_with_context(
            producer_context(self.position, self.pin, self.issuance),
            LAYOUT,
            MATERIAL,
        )
    }
}

// Caller has checked these very slices against its trusted fixture policy.
// Shape and range are checked here too, before any packet is produced.
struct Inputs<'a> {
    gate: &'a [i64],
    up: &'a [i64],
    residual: &'a [i64],
}

struct Dealer<'p, 'a, 'b> {
    schedule: Schedule,
    projection: &'p TiledProjection<'a>,
    managed: Managed<'b, [Link; 2]>,
}

struct DealerReady<'b> {
    schedule: Schedule,
    managed: Managed<'b, [Link; 2]>,
    prepared: Prepared<'b>,
    producer: TileMaterial,
    _projection: Lease<'b>,
}

impl<'p, 'a, 'b> Dealer<'p, 'a, 'b> {
    fn new(
        schedule: Schedule,
        projection: &'p TiledProjection<'a>,
        links: [Link; 2],
        budget: &'b arithmetic::Budget,
        deadline: Instant,
    ) -> Result<Self, Error> {
        if links.each_ref().map(|link| link.role) != [0, 1] {
            return Err(Error::Context);
        }
        let admission = schedule.owner(projection, Principal::Dealer, budget)?;
        let managed = Managed::new(admission, links, deadline, 4)?;
        Ok(Self {
            schedule,
            projection,
            managed,
        })
    }

    fn prepare(mut self, inputs: Inputs<'_>) -> Result<DealerReady<'b>, Error> {
        self.projection.validate_inputs(inputs.gate, inputs.up)?;
        self.projection
            .validate_energy_inputs(inputs.residual, self.managed.admission.profile.guard())?;
        let lease = reserve_projection(self.projection, self.managed.admission.budget)?;
        let row = self.schedule.row(self.projection)?;
        let admission = &mut self.managed.admission;
        let position = admission.claim(&row, Principal::Dealer)?;
        let mut producer = None;
        let prepared = admission.prepare_claimed(position, row, inputs.residual, |row| {
            producer = Some(TileMaterial::issue(row, inputs.gate, inputs.up)?);
            Ok(())
        })?;
        Ok(DealerReady {
            schedule: self.schedule,
            managed: self.managed,
            prepared,
            producer: producer.ok_or(Error::Context)?,
            _projection: lease,
        })
    }
}

impl<'b> DealerReady<'b> {
    fn accept_row(self) -> Result<AcceptedPair<'b, Link>, Error> {
        let projection_lease = self._projection;
        let Self {
            schedule,
            mut managed,
            prepared,
            producer,
            ..
        } = self;
        for link in &mut managed.links {
            let mut ready = [0];
            read(&mut link.socket, &mut ready, managed.deadline)?;
            if ready != PREFLIGHT {
                return Err(Error::Context);
            }
        }
        producer.deliver(&mut managed.links, managed.deadline)?;
        drop(projection_lease);
        managed.accept_row(schedule.position, prepared)
    }
}

struct TileMaterial {
    packets: [Zeroizing<Vec<u8>>; 2],
    correction: Zeroizing<Vec<u8>>,
    input: Zeroizing<Vec<u8>>,
}

impl TileMaterial {
    fn issue(row: &mut ProjectionRow<'_, '_>, gate: &[i64], up: &[i64]) -> Result<Self, Error> {
        let (context, width) = row.next_tile().ok_or(Error::Context)?;
        let (mut client, parties) =
            issue_reference_with_material(context, width, LAYOUT, MATERIAL)?;
        let (input, correction) = row.prepare_next(&mut client, gate, up)?;
        let input = Zeroizing::new(input);
        let correction = Zeroizing::new(correction);
        let [left, right] = parties.map(transport::export_party);
        Ok(Self {
            packets: [left?, right?],
            correction,
            input,
        })
    }

    fn deliver(self, links: &mut [Link; 2], deadline: Instant) -> Result<(), Error> {
        for (packet, link) in self.packets.into_iter().zip(links) {
            for frame in [&*packet, &*self.correction, &*self.input] {
                link.send_material(frame, deadline)?;
            }
        }
        Ok(())
    }
}

fn reserve_projection<'b>(
    projection: &TiledProjection<'_>,
    budget: &'b arithmetic::Budget,
) -> Result<Lease<'b>, Error> {
    // This bounded adapter retains exactly one tile's issuer packets. It uses
    // the existing combined expanded-material estimate on either side plus
    // exact wire lengths and row/frame scratch; native energy leases are separate.
    let lanes = projection.lanes;
    let resources = resources_with_layout(lanes, LAYOUT)?;
    let [left, right] = transport::material_packet_bytes(lanes, LAYOUT, MATERIAL)?;
    let bytes = resources.combined_allocation_estimate_bytes
        + left
        + right
        + resources.peer_frame_bytes
        + transport::PACKET_HEADER
        + (2 * lanes * usize::from(N)).div_ceil(8)
        + 4 * frame_bytes(projection.outputs)?
        + size_of::<TileMaterial>();
    budget.reserve(bytes).map_err(arithmetic_error)
}

struct Evaluator<'p, 'a, 'b> {
    schedule: Schedule,
    row: ProjectionRow<'p, 'a>,
    storage: EvaluatorStorage<'b>,
    addend: Zeroizing<Vec<u8>>,
    managed: Managed<'b, Link>,
    peer: Peer<'b>,
    _projection: Lease<'b>,
}

impl<'p, 'a, 'b> Evaluator<'p, 'a, 'b> {
    fn new(
        schedule: Schedule,
        projection: &'p TiledProjection<'a>,
        role: u8,
        link: Link,
        peer: UnixStream,
        budget: &'b arithmetic::Budget,
        deadline: Instant,
    ) -> Result<Self, Error> {
        if link.role != role {
            return Err(Error::Context);
        }
        let admission = schedule.owner(projection, Principal::Evaluator(role), budget)?;
        let managed = Managed::new(admission, link, deadline, 2)?;
        let peer = Peer {
            socket: peer,
            role,
            _lease: budget
                .reserve(size_of::<Peer<'_>>() + row_frame_bytes()?)
                .map_err(arithmetic_error)?,
        };
        let storage = managed.admission.reserve_evaluator(projection.outputs)?;
        let _projection = reserve_projection(projection, budget)?;
        let row = schedule.row(projection)?;
        let addend = Zeroizing::new(vec![0; frame_bytes(projection.outputs)?]);
        Ok(Self {
            schedule,
            row,
            storage,
            addend,
            managed,
            peer,
            _projection,
        })
    }

    fn stage(self) -> Result<(PrivateStage<'b, Link>, Peer<'b>, IntervalPosition), Error> {
        let projection_lease = self._projection;
        let Self {
            schedule,
            mut row,
            storage,
            mut addend,
            mut managed,
            mut peer,
            ..
        } = self;
        let role = peer.role;
        let deadline = managed.deadline;
        let position = managed.admission.claim(&row, Principal::Evaluator(role))?;
        write(&mut managed.links.socket, &PREFLIGHT, deadline)?;
        row.evaluate_next_channel(
            role,
            |bytes| managed.links.read_material(bytes, deadline),
            |frame, bound| peer.projection_exchange(frame, bound, deadline),
        )?;
        managed.links.read_material(&mut addend, deadline)?;
        let (completed, ready) = managed.admission.evaluate_claimed(
            position,
            row,
            role,
            storage,
            &addend,
            (
                |bytes| {
                    managed
                        .links
                        .read_material(bytes, deadline)
                        .map_err(|_| arithmetic::Error::Context)
                },
                |frame, len| {
                    let mut incoming = Zeroizing::new(vec![0; len]);
                    peer.exchange(&[frame], &mut incoming, deadline)?;
                    Ok(incoming)
                },
            ),
        )?;
        drop(addend);
        drop(projection_lease);
        Ok((
            managed.stage_row(position, completed, ready)?,
            peer,
            schedule.next,
        ))
    }
}

struct Peer<'b> {
    socket: UnixStream,
    role: u8,
    _lease: Lease<'b>,
}

impl Peer<'_> {
    fn projection_exchange(
        &mut self,
        frame: &[u8],
        bound: usize,
        deadline: Instant,
    ) -> Result<Zeroizing<Vec<u8>>, Error> {
        let len = (frame.len() as u32).to_le_bytes();
        if self.role == 0 {
            self.send(&[&len, frame], deadline)?;
        }
        let mut len_in = [0; 4];
        read(&mut self.socket, &mut len_in, deadline)?;
        let size = u32::from_le_bytes(len_in) as usize;
        if !(crate::masked_wire_reference::HEADER..=bound).contains(&size) {
            return Err(Error::Context);
        }
        let mut incoming = Zeroizing::new(vec![0; size]);
        read(&mut self.socket, &mut incoming, deadline)?;
        if self.role == 1 {
            self.send(&[&len, frame], deadline)?;
        }
        Ok(incoming)
    }

    fn send(&mut self, frames: &[&[u8]], deadline: Instant) -> Result<(), Error> {
        for frame in frames {
            write(&mut self.socket, frame, deadline)?;
        }
        Ok(())
    }

    fn exchange(
        &mut self,
        outgoing: &[&[u8]],
        incoming: &mut [u8],
        deadline: Instant,
    ) -> Result<(), Error> {
        if self.role == 0 {
            self.send(outgoing, deadline)?;
        }
        read(&mut self.socket, incoming, deadline)?;
        if self.role == 1 {
            self.send(outgoing, deadline)?;
        }
        Ok(())
    }
}

struct Link {
    socket: UnixStream,
    role: u8,
    trace: Rc<Trace>,
    lose_receipt: Option<&'static [u8; 8]>,
    replay_row: Option<ControlFrame>,
    replay_pair_ready: Option<ControlFrame>,
    lose_pair_terminal: bool,
    corrupt_ack_byte: Option<usize>,
    mock_pair: Option<mock_pair::Case>,
    mock_import_slot: Option<mock_pair::ImportSlot>,
    mock_import_armed: bool,
    stale_ack: Option<ControlFrame>,
    stale_imported: Option<ControlFrame>,
}

#[derive(Default)]
struct Trace {
    sent_material: Cell<usize>,
    row_receipts: Cell<u8>,
    right_row: Cell<Option<ControlFrame>>,
    interval_receipts: Cell<usize>,
    gamma_receipts: Cell<u8>,
    pair_ready: Cell<u8>,
    right_pair_ready: Cell<Option<ControlFrame>>,
    pair_grants: Cell<u8>,
    pair_staged: Cell<u8>,
    pair_final: Cell<u8>,
    pair_ack: Cell<u8>,
    pair_admit: Cell<u8>,
    pair_delivered: Cell<u8>,
    right_ack: Cell<Option<ControlFrame>>,
    mock_delivery: Cell<u8>,
    mock_imported: Cell<u8>,
    right_imported: Cell<Option<ControlFrame>>,
    mock_marker: Cell<u8>,
    mock_release_entered: Cell<bool>,
}

impl Link {
    fn new(socket: UnixStream, role: u8) -> Self {
        Self {
            socket,
            role,
            trace: Rc::default(),
            lose_receipt: None,
            replay_row: None,
            replay_pair_ready: None,
            lose_pair_terminal: false,
            corrupt_ack_byte: None,
            mock_pair: None,
            mock_import_slot: None,
            mock_import_armed: false,
            stale_ack: None,
            stale_imported: None,
        }
    }
}

impl ControlLink for Link {
    fn read_control(&mut self, frame: &mut ControlFrame, deadline: Instant) -> Result<(), Error> {
        read(&mut self.socket, frame, deadline)?;
        if frame.starts_with(ROW_STAGED) {
            self.trace
                .row_receipts
                .set(self.trace.row_receipts.get() | (1 << self.role));
            if self.role == 1 {
                self.trace.right_row.set(Some(*frame));
            }
        }
        if frame.starts_with(b"PLLMIS01") {
            self.trace
                .interval_receipts
                .set(self.trace.interval_receipts.get() + 1);
        }
        if frame.starts_with(b"PLLMGS01") {
            let received = self.trace.gamma_receipts.get();
            assert_eq!(received, (1 << self.role) - 1);
            self.trace.gamma_receipts.set(received | (1 << self.role));
        }
        if frame.starts_with(b"PLLMUR01") {
            self.trace
                .pair_ready
                .set(self.trace.pair_ready.get() | (1 << self.role));
            if self.role == 1 {
                self.trace.right_pair_ready.set(Some(*frame));
                if let Some(stale) = self.replay_pair_ready.take() {
                    *frame = stale;
                }
            }
        }
        if frame.starts_with(b"PLLMUS01") {
            self.trace
                .pair_staged
                .set(self.trace.pair_staged.get() | (1 << self.role));
        }
        if frame.starts_with(b"PLLMUA01") {
            self.trace
                .pair_ack
                .set(self.trace.pair_ack.get() | (1 << self.role));
            if self.role == 1 && self.mock_pair.is_some() {
                self.trace.right_ack.set(Some(*frame));
                if let Some(stale) = self.stale_ack.take() {
                    assert_ne!(*frame, stale);
                    *frame = stale;
                }
            }
        }
        if frame.starts_with(b"PLLMUV01") {
            self.trace
                .pair_delivered
                .set(self.trace.pair_delivered.get() | (1 << self.role));
        }
        Ok(())
    }

    fn send_control(&mut self, frame: &ControlFrame, deadline: Instant) -> Result<(), Error> {
        use mock_pair::Case;
        if self.role == 1 {
            match self.mock_pair {
                Some(Case::SecondAdmit) if frame.starts_with(b"PLLMUD01") => {
                    return Err(Error::Context);
                }
                Some(Case::MalformedDelivered) if frame.starts_with(b"PLLMUV01") => {
                    let mut malformed = *frame;
                    malformed[0] ^= 1;
                    return write(&mut self.socket, &malformed, deadline);
                }
                _ => {}
            }
        }
        if self
            .lose_receipt
            .is_some_and(|kind| frame.starts_with(kind))
        {
            self.socket
                .shutdown(Shutdown::Write)
                .map_err(|_| Error::Context)?;
            return Ok(());
        }
        if frame.starts_with(b"PLLMUA01") {
            if let Some(index) = self.corrupt_ack_byte.take() {
                let mut corrupt = *frame;
                corrupt[index] ^= 1;
                return write(&mut self.socket, &corrupt, deadline);
            }
        }
        let frame = if frame.starts_with(ROW_STAGED) {
            self.replay_row.as_ref().unwrap_or(frame)
        } else {
            frame
        };
        write(&mut self.socket, frame, deadline)?;
        if frame.starts_with(b"PLLMUG01") {
            assert_eq!(self.trace.gamma_receipts.get(), 0b11);
            assert_eq!(self.trace.pair_ready.get(), 0b11);
            self.trace
                .pair_grants
                .set(self.trace.pair_grants.get() | (1 << self.role));
        }
        if frame.starts_with(b"PLLMUF01") {
            assert_eq!(self.trace.pair_staged.get(), 0b11);
            self.trace
                .pair_final
                .set(self.trace.pair_final.get() | (1 << self.role));
        }
        if frame.starts_with(b"PLLMUD01") {
            assert_eq!(self.trace.pair_ack.get(), 0b11);
            self.trace
                .pair_admit
                .set(self.trace.pair_admit.get() | (1 << self.role));
        }
        Ok(())
    }

    fn read_material(&mut self, bytes: &mut [u8], deadline: Instant) -> Result<(), Error> {
        read(&mut self.socket, bytes, deadline)
    }

    fn send_material(&mut self, bytes: &[u8], deadline: Instant) -> Result<(), Error> {
        if bytes == [10] {
            assert_eq!(self.trace.pair_staged.get(), 0b11);
            if self.lose_pair_terminal {
                return Err(Error::Context);
            }
        }
        write(&mut self.socket, bytes, deadline)?;
        self.trace
            .sent_material
            .set(self.trace.sent_material.get() + bytes.len());
        Ok(())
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

    fn mock_pair_pins(&self, descriptors: &mut [[u8; 32]; 2], certificate: &mut [u8; 32]) {
        if self.role == 1 {
            match self.mock_pair {
                Some(mock_pair::Case::Descriptor) => descriptors[0][0] ^= 1,
                Some(mock_pair::Case::Certificate) => certificate[0] ^= 1,
                _ => {}
            }
        }
    }

    fn mock_pair_after_ack(&self, deadline: Instant) -> Instant {
        if self.mock_pair == Some(mock_pair::Case::Deadline) {
            Instant::now()
        } else {
            deadline
        }
    }

    fn mock_pair_arm(&mut self, admission: [u8; 32]) {
        if self.mock_pair.is_some() {
            assert!(!std::mem::replace(&mut self.mock_import_armed, true));
            self.mock_import_slot = Some(mock_pair::ImportSlot::new(self.role, admission));
        }
    }

    fn mock_pair_deliver(
        &mut self,
        admission: [u8; 32],
        budget: &arithmetic::Budget,
        deadline: Instant,
    ) -> Result<(), Error> {
        mock_pair::deliver(self, admission, budget, deadline)
    }

    fn mock_pair_import(
        &mut self,
        budget: &arithmetic::Budget,
        deadline: Instant,
    ) -> Result<(), Error> {
        mock_pair::import(self, budget, deadline)
    }

    fn mock_pair_release(
        links: &mut [Self; 2],
        admission: [u8; 32],
        budget: &arithmetic::Budget,
        deadline: Instant,
    ) -> Result<(), Error> {
        let result = mock_pair::release(links, admission, budget, deadline);
        if links[0].trace.mock_release_entered.get() {
            assert!(matches!(
                mock_pair::release(links, admission, budget, deadline),
                Err(Error::Consumed)
            ));
        }
        result
    }
}
