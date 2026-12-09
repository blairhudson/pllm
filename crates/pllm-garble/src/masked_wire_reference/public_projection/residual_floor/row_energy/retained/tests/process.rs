//! Generated Qwen-width row, with two independently held evaluator sockets.
//! Test-only terminal files are separate from both protocol links.
use super::*;
use crate::compact_dpf::gpu127;
use std::{
    cell::{Cell, RefCell},
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    net::Shutdown,
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
    rc::Rc,
    sync::atomic::Ordering,
    time::Instant,
};

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Full;
const EXCHANGES: usize = 3 * WIDTH.div_ceil(MAX_LANES) + 1;
const SUCCESS: &str = "complete";
const LATE: &str = "late-disconnect";
const REPEAT: &str = "repeated-ready";
const FOREIGN: &str = "foreign-ready";
const SECOND_PERMIT: &str = "second-permit-write";
const INTERVAL: &str = "interval-ingress";
const INTERVAL_DEALER_SHORT: &str = "interval-dealer-one-byte-short";
const INTERVAL_EVALUATOR_SHORT: &str = "interval-evaluator-one-byte-short";
const INTERVAL_WRONG_ROLE: &str = "interval-wrong-role";
const INTERVAL_WRONG_REQUEST: &str = "interval-wrong-request";
const INTERVAL_TRUNCATED: &str = "interval-truncated";
const INTERVAL_BAD_MULTIPLIER: &str = "interval-bad-multiplier";
const INTERVAL_PAIRED: &str = "interval-paired";
const INTERVAL_WRONG_OWNER: &str = "interval-wrong-owner";
const INTERVAL_SECOND_CHILD: &str = "interval-second-child";
const INTERVAL_CONFIRMATION: &str = "interval-asymmetric-confirmation";
const INTERVAL_SECOND_PERMIT: &str = "interval-second-permit";
const INTERVAL_RECEIPT_LOSS: &str = "interval-receipt-loss";
const PRODUCT_PAIRED: &str = "interval-product-paired";
const PRODUCT_SHORT: &str = "interval-product-one-byte-short";
const PRODUCT_FOREIGN: &str = "interval-product-foreign-issuance";
const PRODUCT_RECEIPT_LOSS: &str = "interval-product-receipt-loss";
const TRUNCATION_PAIRED: &str = "interval-product-truncation-paired";
const TRUNCATION_DEALER_SHORT: &str = "interval-product-truncation-dealer-short";
const TRUNCATION_EVALUATOR_SHORT: &str = "interval-product-truncation-evaluator-short";
const TRUNCATION_RECEIPT_LOSS: &str = "interval-product-truncation-receipt-loss";
const INDEX_PAIRED: &str = "interval-product-truncation-index-paired";
const INDEX_FOREIGN: &str = "interval-product-truncation-index-foreign";
const INDEX_RECEIPT_LOSS: &str = "interval-product-truncation-index-receipt-loss";
const INVERSE_PAIRED: &str = "interval-product-truncation-index-inverse-paired";
const INVERSE_FOREIGN: &str = "interval-product-truncation-index-inverse-foreign";
const INVERSE_SHORT: &str = "interval-product-truncation-index-inverse-evaluator-short";
const INVERSE_RECEIPT_LOSS: &str = "interval-product-truncation-index-inverse-receipt-loss";
const NORMALIZATION_PAIRED: &str = "interval-product-truncation-index-inverse-normalization-paired";
const NORMALIZATION_ORDER: &str = "interval-product-truncation-index-inverse-normalization-order";
const NORMALIZATION_INNER: &str = "interval-product-truncation-index-inverse-normalization-inner";
const NORMALIZATION_SHORT: &str = "interval-product-truncation-index-inverse-normalization-short";
const NORMALIZATION_LATE: &str = "interval-product-truncation-index-inverse-normalization-late";
const GAMMA_PAIRED: &str = "interval-product-truncation-index-inverse-normalization-gamma-paired";
const GAMMA_SOURCE: &str = "interval-product-truncation-index-inverse-normalization-gamma-source";
const GAMMA_ORDER: &str = "interval-product-truncation-index-inverse-normalization-gamma-order";
const GAMMA_SHORT: &str = "interval-product-truncation-index-inverse-normalization-gamma-short";
const GAMMA_LATE: &str = "interval-product-truncation-index-inverse-normalization-gamma-late";
const TERMINAL_ORACLE: u8 = 1;

fn interval_case(case: &str) -> bool {
    case.starts_with("interval-")
}

fn interval_acceptance_case(case: &str) -> bool {
    product_case(case)
        || matches!(
            case,
            INTERVAL_PAIRED
                | INTERVAL_SECOND_CHILD
                | INTERVAL_CONFIRMATION
                | INTERVAL_SECOND_PERMIT
                | INTERVAL_RECEIPT_LOSS
        )
}

fn product_case(case: &str) -> bool {
    case.starts_with("interval-product-")
}

fn truncation_case(case: &str) -> bool {
    case.starts_with("interval-product-truncation-")
}

fn index_case(case: &str) -> bool {
    case.starts_with("interval-product-truncation-index-")
}

fn inverse_case(case: &str) -> bool {
    case.starts_with("interval-product-truncation-index-inverse-")
}

fn normalization_case(case: &str) -> bool {
    case.starts_with("interval-product-truncation-index-inverse-normalization-")
}

fn gamma_case(case: &str) -> bool {
    matches!(
        case,
        GAMMA_PAIRED | GAMMA_SOURCE | GAMMA_ORDER | GAMMA_SHORT | GAMMA_LATE
    )
}

fn gamma_position(issuance: [u8; 32]) -> GammaPosition {
    GammaPosition {
        issuance: Sha256::digest(normalization_position(issuance).issuance).into(),
        output_wire: [54; 32],
    }
}

fn gamma_codes() -> [i16; WIDTH] {
    std::array::from_fn(|i| [4378, -4378, 4095, -2047, 0, 1, -1, 4096][i % 8])
}

fn gamma_pin(codes: &[i16; WIDTH], source: [u8; 32]) -> PublicGammaPin {
    let norm_site = POSITION.operation;
    PublicGammaPin {
        source,
        norm_site,
        commitment: PublicGamma::commitment(source, norm_site, codes).unwrap(),
    }
}

fn gamma_source() -> [u8; 32] {
    Sha256::digest(b"generated width-896 public gamma fixture v1").into()
}

fn normalization_position(issuance: [u8; 32]) -> NormalizationPosition {
    NormalizationPosition {
        issuance: Sha256::digest(inverse_position(issuance).issuance).into(),
        output_wire: [53; 32],
    }
}

fn inverse_position(issuance: [u8; 32]) -> InversePosition {
    InversePosition {
        issuance: Sha256::digest(index_position(issuance).issuance).into(),
        output_wire: [52; 32],
    }
}

fn index_position(issuance: [u8; 32]) -> IndexPosition {
    IndexPosition {
        issuance: Sha256::digest(truncation_position(issuance).issuance).into(),
        output_wire: [14; 32],
    }
}

fn truncation_position(issuance: [u8; 32]) -> TruncationPosition {
    TruncationPosition {
        issuance: Sha256::digest(product_position(issuance).issuance).into(),
        output_wire: [8; 32],
    }
}

fn product_position(issuance: [u8; 32]) -> ProductPosition {
    ProductPosition {
        issuance: Sha256::digest(interval_position(issuance).issuance).into(),
        output_wire: [51; 32],
    }
}

fn interval_position(issuance: [u8; 32]) -> IntervalPosition {
    IntervalPosition {
        issuance: Sha256::digest(issuance).into(),
        exponent_wire: [13; 32],
        multiplier_wire: [50; 32],
    }
}

fn row<'p>(source: &'p TiledProjection<'_>) -> ProjectionRow<'p, 'p> {
    source
        .row(
            POSITION.session,
            POSITION.first_tensor_index,
            LAYOUT,
            MATERIAL,
        )
        .unwrap()
}

fn timed(stream: UnixStream) -> UnixStream {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream
}

fn receive(stream: &mut UnixStream, bytes: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    let mut result = Zeroizing::new(vec![0; bytes]);
    stream.read_exact(&mut result)?;
    Ok(result)
}

#[derive(Default)]
struct Trace {
    permit_writes: Cell<usize>,
    left_staged: Cell<bool>,
    second_write_failed: Cell<bool>,
    interval_packets: Cell<usize>,
    interval_ready: Cell<usize>,
    interval_permits: Cell<usize>,
    interval_receipts: Cell<usize>,
    interval_receipt_lost: Cell<bool>,
    product_packets: Cell<usize>,
    product_permits: Cell<usize>,
    product_receipts: Cell<usize>,
    product_receipt_lost: Cell<bool>,
    truncation_packets: Cell<usize>,
    truncation_permits: Cell<usize>,
    truncation_receipts: Cell<usize>,
    truncation_receipt_lost: Cell<bool>,
    index_starts: Cell<usize>,
    index_permits: Cell<usize>,
    index_receipts: Cell<usize>,
    index_receipt_lost: Cell<bool>,
    inverse_packets: Cell<usize>,
    inverse_permits: Cell<usize>,
    inverse_receipts: Cell<usize>,
    inverse_receipt_lost: Cell<bool>,
    normalization_products: [Cell<usize>; 2],
    first_normalization_product: RefCell<Option<Zeroizing<Vec<u8>>>>,
    normalization_permits: Cell<usize>,
    normalization_receipts: Cell<usize>,
    normalization_fault: Cell<bool>,
    gamma_packets: Cell<usize>,
    gamma_permits: Cell<usize>,
    gamma_receipts: Cell<usize>,
    gamma_receipt_lost: Cell<bool>,
}

struct Link {
    socket: UnixStream,
    case: String,
    role: u8,
    dealer_trace: Option<Rc<Trace>>,
}

fn bound(stream: &UnixStream, deadline: Instant) -> Result<(), Error> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(Error::Context);
    }
    let timeout = Some(remaining.min(Duration::from_secs(30)));
    stream
        .set_read_timeout(timeout)
        .map_err(|_| Error::Context)?;
    stream
        .set_write_timeout(timeout)
        .map_err(|_| Error::Context)
}

impl ControlLink for Link {
    fn read_control(&mut self, frame: &mut ControlFrame, deadline: Instant) -> Result<(), Error> {
        let mut length = [0];
        self.read_material(&mut length, deadline)?;
        if usize::from(length[0]) != frame.len() {
            return Err(Error::Context);
        }
        self.read_material(frame, deadline)?;
        if let Some(trace) = &self.dealer_trace {
            match &frame[..8] {
                b"PLLMIR01" => trace.interval_ready.set(trace.interval_ready.get() + 1),
                b"PLLMIS01" => {
                    if self.case == INTERVAL_RECEIPT_LOSS && self.role == 1 {
                        assert_eq!(trace.interval_receipts.get(), 1);
                        trace.interval_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace
                        .interval_receipts
                        .set(trace.interval_receipts.get() + 1);
                }
                b"PLLMCS01" => {
                    if self.case == PRODUCT_RECEIPT_LOSS && self.role == 1 {
                        assert_eq!(trace.product_receipts.get(), 1);
                        trace.product_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace.product_receipts.set(trace.product_receipts.get() + 1);
                }
                b"PLLMTS01" => {
                    if self.case == TRUNCATION_RECEIPT_LOSS && self.role == 1 {
                        assert_eq!(trace.truncation_receipts.get(), 1);
                        trace.truncation_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace
                        .truncation_receipts
                        .set(trace.truncation_receipts.get() + 1);
                }
                b"PLLMXS01" => {
                    if self.case == INDEX_RECEIPT_LOSS && self.role == 1 {
                        assert_eq!(trace.index_receipts.get(), 1);
                        trace.index_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace.index_receipts.set(trace.index_receipts.get() + 1);
                }
                b"PLLMVS01" => {
                    if self.case == INVERSE_RECEIPT_LOSS && self.role == 1 {
                        assert_eq!(trace.inverse_receipts.get(), 1);
                        trace.inverse_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace.inverse_receipts.set(trace.inverse_receipts.get() + 1);
                }
                b"PLLMNS01" => {
                    if self.case == NORMALIZATION_LATE && self.role == 1 {
                        assert_eq!(trace.normalization_receipts.get(), 1);
                        trace.normalization_fault.set(true);
                        return Err(Error::Context);
                    }
                    trace
                        .normalization_receipts
                        .set(trace.normalization_receipts.get() + 1);
                }
                b"PLLMGS01" => {
                    if self.case == GAMMA_LATE && self.role == 1 {
                        assert_eq!(trace.gamma_receipts.get(), 1);
                        trace.gamma_receipt_lost.set(true);
                        return Err(Error::Context);
                    }
                    trace.gamma_receipts.set(trace.gamma_receipts.get() + 1);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn send_control(&mut self, frame: &ControlFrame, deadline: Instant) -> Result<(), Error> {
        let mut record = [0; 1 + 2 * CONTROL_BYTES];
        record[0] = CONTROL_BYTES as u8;
        record[1..=CONTROL_BYTES].copy_from_slice(frame);
        if let Some(trace) = self.dealer_trace.clone() {
            let late_permit = matches!(
                (self.case.as_str(), &frame[..8]),
                (SECOND_PERMIT, b"PLLMMP01") | (INTERVAL_SECOND_PERMIT, b"PLLMIP01")
            );
            if late_permit && self.role == 1 {
                assert!(trace.left_staged.get());
                self.socket.shutdown(Shutdown::Write).unwrap();
                bound(&self.socket, deadline)?;
                let failure = self
                    .socket
                    .write_all(&record[..=CONTROL_BYTES])
                    .unwrap_err();
                assert_eq!(failure.kind(), io::ErrorKind::BrokenPipe);
                trace.second_write_failed.set(true);
                return Err(Error::Context);
            }
            self.send_material(&record[..=CONTROL_BYTES], deadline)?;
            let staged_phase = if &frame[..8] == b"PLLMXB01" {
                assert_eq!(trace.truncation_receipts.get(), 2);
                trace.index_starts.set(trace.index_starts.get() + 1);
                return Ok(());
            } else if &frame[..8] == b"PLLMGP01" {
                trace.gamma_permits.set(trace.gamma_permits.get() + 1);
                b"PLLMGS01"
            } else if &frame[..8] == b"PLLMNP01" {
                trace
                    .normalization_permits
                    .set(trace.normalization_permits.get() + 1);
                b"PLLMNS01"
            } else if &frame[..8] == b"PLLMVP01" {
                trace.inverse_permits.set(trace.inverse_permits.get() + 1);
                b"PLLMVS01"
            } else if &frame[..8] == b"PLLMXP01" {
                trace.index_permits.set(trace.index_permits.get() + 1);
                b"PLLMXS01"
            } else if &frame[..8] == b"PLLMTP01" {
                trace
                    .truncation_permits
                    .set(trace.truncation_permits.get() + 1);
                b"PLLMTS01"
            } else if &frame[..8] == b"PLLMCP01" {
                trace.product_permits.set(trace.product_permits.get() + 1);
                b"PLLMCS01"
            } else if &frame[..8] == b"PLLMIP01" {
                trace.interval_permits.set(trace.interval_permits.get() + 1);
                b"PLLMIS01"
            } else {
                trace.permit_writes.set(trace.permit_writes.get() + 1);
                b"PLLMMS01"
            };
            if late_permit {
                assert_eq!(self.role, 0);
                self.socket.shutdown(Shutdown::Write).unwrap();
                let mut staged = [0; CONTROL_BYTES];
                self.read_control(&mut staged, deadline)?;
                assert_eq!(&staged[..8], staged_phase);
                assert_eq!(staged[8..], frame[8..]);
                trace.left_staged.set(true);
            }
            return Ok(());
        }
        if self.role == 1 && &frame[..8] == b"PLLMMR01" {
            if self.case == FOREIGN {
                record[10] ^= 1;
            }
            if self.case == REPEAT {
                record[0] *= 2;
                record[1 + CONTROL_BYTES..].copy_from_slice(frame);
                return self.send_material(&record, deadline);
            }
        }
        self.send_material(&record[..=CONTROL_BYTES], deadline)
    }

    fn read_material(&mut self, bytes: &mut [u8], deadline: Instant) -> Result<(), Error> {
        assert!(
            !(self.case == INTERVAL_EVALUATOR_SHORT && self.role == 1 && bytes.len() == 1040),
            "under-capacity import read material"
        );
        if self.case == TRUNCATION_EVALUATOR_SHORT && self.role == 1 {
            assert_ne!(
                bytes.len(),
                TruncationResources::for_link::<Link>()
                    .unwrap()
                    .packet_per_role,
                "under-capacity truncation read"
            );
        }
        if self.case == INVERSE_SHORT && self.role == 1 {
            assert_ne!(
                bytes.len(),
                InverseResources::for_link::<Link>()
                    .unwrap()
                    .packet_per_role,
                "under-capacity inverse read"
            );
        }
        bound(&self.socket, deadline)?;
        self.socket.read_exact(bytes).map_err(|_| Error::Context)
    }

    fn send_material(&mut self, bytes: &[u8], deadline: Instant) -> Result<(), Error> {
        bound(&self.socket, deadline)?;
        if let Some(trace) = &self.dealer_trace {
            if gamma_case(&self.case)
                && trace.normalization_receipts.get() == 2
                && bytes.starts_with(b"PLLMSA02")
            {
                trace.gamma_packets.set(trace.gamma_packets.get() + 1);
            }
            if normalization_case(&self.case)
                && trace.inverse_receipts.get() == 2
                && bytes.starts_with(b"PLLMSP02")
            {
                let count = &trace.normalization_products[usize::from(self.role)];
                let tile = count.get();
                count.set(tile + 1);
                if self.role == 1 && self.case == NORMALIZATION_ORDER {
                    if tile == 0 {
                        *trace.first_normalization_product.borrow_mut() =
                            Some(Zeroizing::new(bytes.to_vec()));
                    } else if tile == 1 {
                        let first = trace
                            .first_normalization_product
                            .borrow_mut()
                            .take()
                            .unwrap();
                        assert_eq!(first.len(), bytes.len());
                        trace.normalization_fault.set(true);
                        return self.socket.write_all(&first).map_err(|_| Error::Context);
                    }
                }
                if self.role == 1 && self.case == NORMALIZATION_INNER && tile == 1 {
                    // Keep the outer envelope valid and break the ring50
                    // canonical encoding of the last coefficient.
                    let mut invalid = Zeroizing::new(bytes.to_vec());
                    let checksum = invalid.len() - 32;
                    invalid[checksum - 1] |= 0x80;
                    let digest = Sha256::digest(&invalid[..checksum]);
                    invalid[checksum..].copy_from_slice(&digest);
                    trace.normalization_fault.set(true);
                    return self.socket.write_all(&invalid).map_err(|_| Error::Context);
                }
            }
            if bytes.starts_with(b"PLLMRI01") {
                assert_eq!(trace.index_receipts.get(), 2);
                trace.inverse_packets.set(trace.inverse_packets.get() + 1);
            }
            if product_case(&self.case) && bytes.starts_with(b"PLLMSP02") && bytes.len() == 144 {
                trace.product_packets.set(trace.product_packets.get() + 1);
            }
            if truncation_case(&self.case)
                && trace.product_receipts.get() == 2
                && bytes.starts_with(b"PLLMSA02")
            {
                trace
                    .truncation_packets
                    .set(trace.truncation_packets.get() + 1);
            }
            if bytes.starts_with(b"PLLMIV01") {
                trace.interval_packets.set(trace.interval_packets.get() + 1);
                if self.case == INTERVAL_TRUNCATED && self.role == 1 {
                    self.socket
                        .write_all(&bytes[..bytes.len() - 1])
                        .map_err(|_| Error::Context)?;
                    return self
                        .socket
                        .shutdown(Shutdown::Write)
                        .map_err(|_| Error::Context);
                }
                if self.role == 1
                    && matches!(
                        self.case.as_str(),
                        INTERVAL_WRONG_ROLE | INTERVAL_WRONG_REQUEST | INTERVAL_BAD_MULTIPLIER
                    )
                {
                    let mut foreign = Zeroizing::new(bytes.to_vec());
                    let checksum = foreign.len() - 32;
                    match self.case.as_str() {
                        INTERVAL_WRONG_ROLE => foreign[9] ^= 1,
                        INTERVAL_WRONG_REQUEST => foreign[16] ^= 1,
                        INTERVAL_BAD_MULTIPLIER => foreign[checksum - 1] |= 0x80,
                        _ => unreachable!(),
                    }
                    let digest = Sha256::digest(&foreign[..checksum]);
                    foreign[checksum..].copy_from_slice(&digest);
                    return self.socket.write_all(&foreign).map_err(|_| Error::Context);
                }
            }
        }
        self.socket.write_all(bytes).map_err(|_| Error::Context)
    }

    fn wait_for_retirement(&mut self, deadline: Instant) -> Result<(), Error> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::Context);
        }
        let timeout = remaining.min(Duration::from_secs(30));
        if let Err(error) = self.socket.set_read_timeout(Some(timeout)) {
            // Darwin rejects timeout updates after disconnect. The staged
            // write already set a bounded read timeout; still verify EOF.
            if error.kind() != io::ErrorKind::InvalidInput {
                return Err(Error::Context);
            }
        }
        if self.socket.read(&mut [0]).map_err(|_| Error::Context)? != 0 {
            return Err(Error::Context);
        }
        Ok(())
    }
}

fn exchange(
    peer: &mut UnixStream,
    role: u8,
    bytes: &[u8],
    expected: usize,
) -> io::Result<Zeroizing<Vec<u8>>> {
    if role == 0 {
        peer.write_all(bytes)?;
    }
    let incoming = receive(peer, expected)?;
    if role == 1 {
        peer.write_all(bytes)?;
    }
    Ok(incoming)
}

fn exchange_interval(
    peer: &mut UnixStream,
    role: u8,
    outgoing: &[&[u8]],
    incoming: &mut [u8],
    deadline: Instant,
) -> Result<(), Error> {
    bound(peer, deadline)?;
    let send = |peer: &mut UnixStream| -> Result<(), Error> {
        for part in outgoing {
            peer.write_all(part).map_err(|_| Error::Context)?;
        }
        Ok(())
    };
    if role == 0 {
        send(peer)?;
    }
    peer.read_exact(incoming).map_err(|_| Error::Context)?;
    if role == 1 {
        send(peer)?;
    }
    Ok(())
}

fn issue_projection(
    row: &mut ProjectionRow<'_, '_>,
    links: [&mut Link; 2],
    deadline: Instant,
) -> Result<(), Error> {
    let (context, lanes) = row.next_tile().unwrap();
    let (mut client, parties) =
        issue_reference_with_material(context, lanes, LAYOUT, MATERIAL).unwrap();
    let (input, correction) = row.prepare_next(&mut client, &[0], &[0]).unwrap();
    for (link, party) in links.into_iter().zip(parties) {
        link.send_material(&transport::export_party(party).unwrap(), deadline)?;
        link.send_material(&correction, deadline)?;
        link.send_material(&input, deadline)?;
    }
    Ok(())
}

fn evaluate_projection(
    row: &mut ProjectionRow<'_, '_>,
    role: u8,
    dealer: &mut UnixStream,
    peer: &mut UnixStream,
) {
    let (context, lanes) = row.next_tile().unwrap();
    let sizes = transport::material_packet_bytes(lanes, LAYOUT, MATERIAL).unwrap();
    let material = receive(dealer, sizes[usize::from(role)]).unwrap();
    let mut party =
        transport::import_party_with_material(&material, context, lanes, LAYOUT, role, MATERIAL)
            .unwrap();
    let correction = receive(dealer, frame_bytes(WIDTH).unwrap()).unwrap();
    let masked_input = receive(
        dealer,
        transport::PACKET_HEADER + (2 * lanes * usize::from(N)).div_ceil(8),
    )
    .unwrap();
    let mut frame = transport::start(&mut party, &masked_input).unwrap();
    loop {
        let incoming = exchange(peer, role, &frame, frame.len()).unwrap();
        match party.advance(&incoming).unwrap() {
            Step::Send(next) => frame = next,
            Step::Done(output) => {
                row.evaluate_next(output, &correction).unwrap();
                return;
            }
        }
    }
}

#[test]
#[ignore = "child entry point; run retained_width_896_cross_process"]
fn evaluator() {
    let Ok(role) = std::env::var("PLLM_RETAINED_ROLE") else {
        return;
    };
    let role = role.parse::<u8>().unwrap();
    let case = std::env::var("PLLM_RETAINED_CASE").unwrap();
    let hex = std::env::var("PLLM_RETAINED_ISSUANCE").unwrap();
    let issuance = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    let dealer = timed(UnixStream::from(
        io::stdin().as_fd().try_clone_to_owned().unwrap(),
    ));
    let mut peer = timed(UnixStream::from(
        io::stderr().as_fd().try_clone_to_owned().unwrap(),
    ));
    let coefficients = [0; WIDTH];
    let source = TiledProjection::new(1, WIDTH, &coefficients, 1, 1).unwrap();
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut request = EvaluatorRequest::new(
        POSITION,
        &source,
        role,
        issuance,
        &budget,
        Link {
            socket: dealer,
            case: case.clone(),
            role,
            dealer_trace: None,
        },
        deadline,
    )
    .unwrap();
    let project = |row: &mut ProjectionRow<'_, '_>,
                   dealer: &mut Link,
                   peer: &mut UnixStream,
                   deadline: Instant| {
        bound(&dealer.socket, deadline)?;
        bound(peer, deadline)?;
        evaluate_projection(row, role, &mut dealer.socket, peer);
        Ok(())
    };
    let mut rounds = 0;
    if interval_acceptance_case(&case) {
        let mut interval_round = 0;
        let before_scan = Cell::new(0);
        let pending = request.stage_completed_interval(
            row(&source),
            &mut peer,
            project,
            |peer, outgoing, expected, deadline| {
                bound(peer, deadline)?;
                rounds += 1;
                if rounds == EXCHANGES {
                    before_scan.set(gpu127::measured_aes_blocks());
                }
                exchange(peer, role, outgoing, expected).map_err(|_| Error::Context)
            },
            interval_position(issuance),
            |peer, outgoing, incoming, deadline| {
                interval_round += 1;
                if interval_round == 1 {
                    assert_eq!(
                        gpu127::measured_aes_blocks() - before_scan.get(),
                        gpu127::interval50::resources().unwrap().work.aes_blocks
                    );
                }
                let lengths: Vec<_> = outgoing.iter().map(|part| part.len()).collect();
                assert_eq!(
                    lengths,
                    match interval_round {
                        1 => &[96, 96][..],
                        2 => &[84, 84][..],
                        3 => &[32][..],
                        _ => panic!("unexpected Interval50 exchange"),
                    }
                );
                exchange_interval(peer, role, outgoing, incoming, deadline)?;
                if case == INTERVAL_SECOND_CHILD && role == 1 && interval_round == 2 {
                    // Leave exponent intact; make multiplier look like the
                    // exponent frame. Native validation must reject child 2.
                    incoming.copy_within(..84, 84);
                }
                if case == INTERVAL_CONFIRMATION && role == 1 && interval_round == 3 {
                    // Role 0 received the authentic confirmation. Only role 1
                    // detects a mismatched peer confirmation.
                    incoming[0] ^= 1;
                }
                Ok(())
            },
        );
        assert_eq!(rounds, EXCHANGES);
        if product_case(&case) {
            assert_eq!(interval_round, 3);
            let mut next = product_position(issuance);
            if case == PRODUCT_FOREIGN && role == 1 {
                next.issuance[0] ^= 1;
            }
            let quote = ProductResources::for_link::<Link>().unwrap();
            let fill = budget
                .reserve((64 << 20) - budget.used_bytes() - quote.evaluator_per_role)
                .unwrap();
            let mut product_round = 0;
            let staged = pending.unwrap().stage_product(
                next,
                &mut peer,
                |peer, outgoing, incoming, deadline| {
                    product_round += 1;
                    assert_eq!(outgoing.len(), 1);
                    assert_eq!(outgoing[0].len(), [84, 32][product_round - 1]);
                    exchange_interval(peer, role, outgoing, incoming, deadline)
                },
            );
            assert_eq!(budget.admitted_peak_bytes(), 64 << 20);
            drop(fill);
            match case.as_str() {
                PRODUCT_PAIRED => {
                    assert_eq!(product_round, 2);
                    let (words, floor_width) =
                        staged.unwrap().terminal_oracle(TERMINAL_ORACLE).unwrap();
                    assert_eq!(floor_width, WIDTH);
                    write_pair(words);
                }
                PRODUCT_RECEIPT_LOSS => {
                    assert_eq!(product_round, 2);
                    staged.unwrap().wait_for_retirement().unwrap();
                }
                PRODUCT_SHORT | PRODUCT_FOREIGN => {
                    assert!(matches!(staged, Err(Error::Context)));
                    let expected_rounds = usize::from(case == PRODUCT_FOREIGN && role == 0);
                    assert_eq!(product_round, expected_rounds);
                }
                _ if truncation_case(&case) => {
                    assert_eq!(product_round, 2);
                    let quote = TruncationResources::for_link::<Link>().unwrap();
                    let short = case == TRUNCATION_EVALUATOR_SHORT && role == 1;
                    let fill = budget
                        .reserve(
                            (64 << 20) - budget.used_bytes() - quote.evaluator_per_role
                                + usize::from(short),
                        )
                        .unwrap();
                    if short {
                        budget.fail_after.store(1, Ordering::SeqCst);
                    }
                    let mut rounds = 0;
                    let staged = staged.unwrap().stage_truncation(
                        truncation_position(issuance),
                        &mut peer,
                        |peer, outgoing, incoming, deadline| {
                            rounds += 1;
                            assert_eq!(outgoing.len(), 1);
                            assert_eq!(outgoing[0].len(), [84, 84, 32][rounds - 1]);
                            exchange_interval(peer, role, outgoing, incoming, deadline)
                        },
                    );
                    drop(fill);
                    match case.as_str() {
                        TRUNCATION_PAIRED => {
                            assert_eq!(rounds, 3);
                            let (words, floor_width) =
                                staged.unwrap().terminal_oracle(TERMINAL_ORACLE).unwrap();
                            assert_eq!(floor_width, WIDTH);
                            write_pair(words);
                        }
                        TRUNCATION_RECEIPT_LOSS => {
                            assert_eq!(rounds, 3);
                            staged.unwrap().wait_for_retirement().unwrap();
                        }
                        _ if index_case(&case) => {
                            assert_eq!(rounds, 3);
                            let pending = staged.unwrap();
                            let quote = IndexResources::for_link::<Link>().unwrap();
                            let fill = budget
                                .reserve(
                                    (64 << 20) - budget.used_bytes() - quote.evaluator_per_role,
                                )
                                .unwrap();
                            let mut position = index_position(issuance);
                            if case == INDEX_FOREIGN && role == 1 {
                                position.issuance[0] ^= 1;
                            }
                            let mut index_rounds = 0;
                            let staged = pending.stage_index(
                                position,
                                &mut peer,
                                |peer, outgoing, incoming, deadline| {
                                    index_rounds += 1;
                                    assert_eq!(outgoing.len(), 1);
                                    assert_eq!(outgoing[0].len(), 32);
                                    exchange_interval(peer, role, outgoing, incoming, deadline)
                                },
                            );
                            assert_eq!(budget.admitted_peak_bytes(), 64 << 20);
                            if case == INDEX_FOREIGN {
                                assert!(matches!(staged, Err(Error::Context)));
                                assert_eq!(index_rounds, usize::from(role == 0));
                            } else {
                                assert_eq!(index_rounds, 1);
                                let pending = staged.unwrap();
                                if case == INDEX_PAIRED {
                                    write_words([pending
                                        .terminal_oracle(TERMINAL_ORACLE)
                                        .unwrap()]);
                                } else if inverse_case(&case) {
                                    drop(fill);
                                    let quote = InverseResources::for_link::<Link>().unwrap();
                                    let short = case == INVERSE_SHORT && role == 1;
                                    let _fill = budget
                                        .reserve(
                                            (64 << 20)
                                                - budget.used_bytes()
                                                - quote.evaluator_per_role
                                                + usize::from(short),
                                        )
                                        .unwrap();
                                    if short {
                                        budget.fail_after.store(1, Ordering::SeqCst);
                                    }
                                    let mut position = inverse_position(issuance);
                                    if case == INVERSE_FOREIGN && role == 1 {
                                        position.issuance[0] ^= 1;
                                    }
                                    let before = gpu127::measured_aes_blocks();
                                    let mut rounds = 0;
                                    let output = pending.stage_inverse(
                                        position,
                                        &mut peer,
                                        |peer, outgoing, incoming, deadline| {
                                            rounds += 1;
                                            exchange_interval(
                                                peer, role, outgoing, incoming, deadline,
                                            )
                                        },
                                    );
                                    if short {
                                        assert!(matches!(output, Err(Error::Resource)));
                                        assert_eq!(budget.fail_after.load(Ordering::SeqCst), 1);
                                        assert_eq!(gpu127::measured_aes_blocks(), before);
                                        assert_eq!(rounds, 0);
                                    } else if matches!(
                                        case.as_str(),
                                        INVERSE_FOREIGN | INVERSE_SHORT
                                    ) {
                                        assert!(matches!(output, Err(Error::Context)));
                                        assert_eq!(rounds, usize::from(role == 0));
                                    } else {
                                        assert_eq!(rounds, 3);
                                        assert_eq!(gpu127::measured_aes_blocks() - before, 126);
                                        let output = output.unwrap();
                                        if case == INVERSE_PAIRED {
                                            write_words([output
                                                .terminal_oracle(TERMINAL_ORACLE)
                                                .unwrap()]);
                                        } else if normalization_case(&case) {
                                            drop(_fill);
                                            let quote =
                                                NormalizationResources::for_link::<Link>().unwrap();
                                            let short = case == NORMALIZATION_SHORT && role == 1;
                                            let _fill_normalization = budget
                                                .reserve(
                                                    (64 << 20)
                                                        - budget.used_bytes()
                                                        - quote.evaluator_per_role
                                                        + usize::from(short),
                                                )
                                                .unwrap();
                                            if short {
                                                budget.fail_after.store(1, Ordering::SeqCst);
                                            }
                                            let mut rounds = 0;
                                            let staged = output.stage_normalization(
                                                normalization_position(issuance),
                                                &mut peer,
                                                |peer, outgoing, incoming, deadline| {
                                                    rounds += 1;
                                                    exchange_interval(
                                                        peer, role, outgoing, incoming, deadline,
                                                    )
                                                },
                                            );
                                            if gamma_case(&case) {
                                                assert_eq!(
                                                    rounds,
                                                    3 * WIDTH.div_ceil(MAX_LANES) + 1
                                                );
                                                drop(_fill_normalization);
                                                let pending = staged.unwrap();
                                                let quote =
                                                    GammaResources::for_link::<Link>().unwrap();
                                                let _fill = budget
                                                    .reserve(
                                                        (64 << 20)
                                                            - budget.used_bytes()
                                                            - quote.evaluator_per_role,
                                                    )
                                                    .unwrap();
                                                let mut codes = gamma_codes();
                                                let mut source = gamma_source();
                                                if role == 1 && case == GAMMA_ORDER {
                                                    codes.swap(0, 1);
                                                }
                                                if role == 1 && case == GAMMA_SOURCE {
                                                    source[0] ^= 1;
                                                }
                                                // Independently admitted but incompatible metadata on role 1.
                                                let gamma = PublicGamma::bind(
                                                    gamma_pin(&codes, source),
                                                    &codes,
                                                )
                                                .unwrap();
                                                let mut rounds = 0;
                                                let staged = pending.stage_gamma(
                                                    &gamma,
                                                    gamma_position(issuance),
                                                    &mut peer,
                                                    |peer, outgoing, incoming, deadline| {
                                                        rounds += 1;
                                                        exchange_interval(
                                                            peer, role, outgoing, incoming,
                                                            deadline,
                                                        )
                                                    },
                                                );
                                                match case.as_str() {
                                                    GAMMA_PAIRED | GAMMA_LATE => {
                                                        let pending = staged.unwrap();
                                                        assert_eq!(
                                                            rounds,
                                                            2 * WIDTH.div_ceil(MAX_LANES) + 1
                                                        );
                                                        if case == GAMMA_PAIRED {
                                                            write_oracle_words(
                                                                &pending
                                                                    .terminal_oracle(
                                                                        TERMINAL_ORACLE,
                                                                    )
                                                                    .unwrap(),
                                                            );
                                                        } else {
                                                            pending.wait_for_retirement().unwrap();
                                                        }
                                                    }
                                                    _ => {
                                                        assert!(matches!(
                                                            staged,
                                                            Err(Error::Context)
                                                        ));
                                                        assert!(
                                                            rounds
                                                                <= usize::from(
                                                                    case != GAMMA_SHORT
                                                                        && role == 0
                                                                )
                                                        );
                                                    }
                                                }
                                            } else {
                                                match case.as_str() {
                                                    NORMALIZATION_PAIRED | NORMALIZATION_LATE => {
                                                        assert_eq!(
                                                            rounds,
                                                            3 * WIDTH.div_ceil(MAX_LANES) + 1
                                                        );
                                                        let pending = staged.unwrap();
                                                        if case == NORMALIZATION_PAIRED {
                                                            write_oracle_words(
                                                                &pending
                                                                    .terminal_oracle(
                                                                        TERMINAL_ORACLE,
                                                                    )
                                                                    .unwrap(),
                                                            );
                                                        } else {
                                                            pending.wait_for_retirement().unwrap();
                                                        }
                                                    }
                                                    NORMALIZATION_SHORT if short => {
                                                        assert_eq!(rounds, 0);
                                                        assert_eq!(
                                                            budget
                                                                .fail_after
                                                                .load(Ordering::SeqCst),
                                                            1
                                                        );
                                                        assert!(matches!(
                                                            staged,
                                                            Err(Error::Resource)
                                                        ));
                                                    }
                                                    NORMALIZATION_SHORT => {
                                                        assert!(rounds <= 1);
                                                        assert!(matches!(
                                                            staged,
                                                            Err(Error::Context)
                                                        ));
                                                    }
                                                    NORMALIZATION_ORDER | NORMALIZATION_INNER => {
                                                        assert_eq!(
                                                            rounds,
                                                            3 + usize::from(role == 0)
                                                        );
                                                        assert!(matches!(
                                                            staged,
                                                            Err(Error::Context)
                                                        ));
                                                    }
                                                    _ => unreachable!(),
                                                }
                                            }
                                        } else {
                                            output.wait_for_retirement().unwrap();
                                        }
                                    }
                                } else {
                                    pending.wait_for_retirement().unwrap();
                                }
                            }
                        }
                        _ if short => {
                            assert!(matches!(staged, Err(Error::Resource)));
                            assert_eq!(rounds, 0);
                            assert_eq!(budget.fail_after.load(Ordering::SeqCst), 1);
                        }
                        _ => {
                            assert!(matches!(staged, Err(Error::Context)));
                            assert_eq!(rounds, usize::from(case == TRUNCATION_EVALUATOR_SHORT));
                        }
                    }
                }
                _ => unreachable!(),
            }
        } else if case == INTERVAL_PAIRED {
            let (words, floor_width) = pending.unwrap().terminal_oracle(TERMINAL_ORACLE).unwrap();
            assert_eq!(floor_width, WIDTH);
            assert_eq!(interval_round, 3);
            write_pair(words);
        } else if case == INTERVAL_RECEIPT_LOSS || (case == INTERVAL_SECOND_PERMIT && role == 0) {
            pending.unwrap().wait_for_retirement().unwrap();
            assert_eq!(interval_round, 3);
        } else {
            assert!(matches!(pending, Err(Error::Context)));
            let expected_rounds = if case == INTERVAL_SECOND_CHILD && role == 1 {
                2
            } else {
                3
            };
            assert_eq!(interval_round, expected_rounds);
        }
        drop(peer);
        assert!(matches!(
            request.run_interval(
                row(&source),
                (),
                |_, _, _, _| panic!("replayed projection"),
                |_, _, _, _| panic!("replayed row exchange"),
                interval_position(issuance),
                |_, _, _, _| panic!("replayed Interval50 exchange")
            ),
            Err(Error::Consumed)
        ));
        assert_eq!(budget.used_bytes(), 0);
        return;
    }
    let result = request.stage(
        row(&source),
        &mut peer,
        project,
        |peer, outgoing, expected, deadline| {
            bound(peer, deadline)?;
            rounds += 1;
            let incoming = exchange(peer, role, outgoing, expected).map_err(|_| Error::Context)?;
            if case == LATE && role == 1 && rounds == EXCHANGES {
                // Final completion was sent, but this role will never send Ready.
                peer.shutdown(Shutdown::Both).unwrap();
                return Err(Error::Context);
            }
            Ok(incoming)
        },
    );
    assert_eq!(rounds, EXCHANGES);
    assert!(matches!(
        request.stage(
            row(&source),
            &mut peer,
            |_, _, _, _| panic!("replayed admission read material"),
            |_, _, _, _| panic!("replayed admission exchanged material")
        ),
        Err(Error::Consumed)
    ));
    if interval_case(&case) {
        let staged = result.unwrap();
        let quote = IntervalResources::for_link::<Link>().unwrap();
        assert_eq!(quote.packet_per_role, 1040);
        let short = case == INTERVAL_EVALUATOR_SHORT && role == 1;
        let live_before = budget.used_bytes();
        let fill = budget
            .reserve((64 << 20) - live_before - quote.evaluator_per_role + usize::from(short))
            .unwrap();
        let imported = staged.read_interval(interval_position(issuance));
        if short {
            assert!(matches!(imported, Err(Error::Resource)));
        } else if case == INTERVAL_DEALER_SHORT
            || (role == 1
                && matches!(
                    case.as_str(),
                    INTERVAL_WRONG_ROLE
                        | INTERVAL_WRONG_REQUEST
                        | INTERVAL_TRUNCATED
                        | INTERVAL_BAD_MULTIPLIER
                ))
        {
            assert!(matches!(imported, Err(Error::Context)));
        } else {
            let imported = imported.unwrap();
            assert_eq!(budget.admitted_peak_bytes(), 64 << 20);
            assert!(budget.used_bytes() > live_before);
            if case == INTERVAL_WRONG_OWNER {
                let evaluation = if role == 1 {
                    let before = gpu127::measured_aes_blocks();
                    let result = imported.evaluate_wrong_input_owner(&mut peer);
                    assert_eq!(gpu127::measured_aes_blocks(), before);
                    result
                } else {
                    imported.evaluate(&mut peer, |peer, outgoing, incoming, deadline| {
                        assert_eq!(outgoing.len(), 2);
                        exchange_interval(peer, role, outgoing, incoming, deadline)
                    })
                };
                assert!(matches!(evaluation, Err(Error::Context)));
            } else {
                drop(imported);
            }
        }
        drop(fill);
    } else if case == SUCCESS || (case == SECOND_PERMIT && role == 0) {
        let mut staged = result.unwrap();
        assert!(budget.used_bytes() > 0);
        if case == SUCCESS {
            let mut terminal = [0];
            staged.link.read_material(&mut terminal, deadline).unwrap();
            assert_eq!(terminal, [TERMINAL_ORACLE]);
            write_terminal_oracle(&staged.input);
        } else {
            staged.link.wait_for_retirement(deadline).unwrap();
        }
        drop(staged);
    } else {
        assert!(matches!(result, Err(Error::Context)));
    }
    assert_eq!(budget.used_bytes(), 0);
}

fn write_pair(words: [u64; 2]) {
    write_words(words);
}

fn write_words<const N: usize>(words: [u64; N]) {
    write_oracle_words(&words);
}

fn write_oracle_words(words: &[u64]) {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(std::env::var_os("PLLM_RETAINED_ORACLE").unwrap())
        .unwrap();
    for word in words {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
}

fn write_terminal_oracle(input: &EvaluatorInput<'_>) {
    let mut oracle = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(std::env::var_os("PLLM_RETAINED_ORACLE").unwrap())
        .unwrap();
    let words = std::iter::once(&*input.word)
        .chain(input.floors.tiles.iter().flat_map(|tile| tile.values()));
    for word in words {
        oracle.write_all(&word.to_le_bytes()).unwrap();
    }
}

struct Worker(Child);

impl Worker {
    fn join(&mut self, deadline: Instant, case: &str) {
        while Instant::now() < deadline {
            if let Some(status) = self.0.try_wait().unwrap() {
                assert!(status.success(), "{case}: evaluator failed");
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("{case}: evaluator did not retire before deadline");
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn retained_width_896_cross_process() {
    run_process_cases(&[SUCCESS, LATE, REPEAT, FOREIGN, SECOND_PERMIT]);
}

#[test]
fn retained_width_896_interval_ingress() {
    run_process_cases(&[
        INTERVAL,
        INTERVAL_DEALER_SHORT,
        INTERVAL_EVALUATOR_SHORT,
        INTERVAL_WRONG_ROLE,
        INTERVAL_WRONG_REQUEST,
        INTERVAL_TRUNCATED,
        INTERVAL_BAD_MULTIPLIER,
    ]);
}

#[test]
fn retained_width_896_interval_paired_evaluation() {
    run_process_cases(&[
        INTERVAL_PAIRED,
        INTERVAL_WRONG_OWNER,
        INTERVAL_SECOND_CHILD,
        INTERVAL_CONFIRMATION,
        INTERVAL_SECOND_PERMIT,
        INTERVAL_RECEIPT_LOSS,
    ]);
}

#[test]
fn retained_width_896_interval_coordinate_product() {
    run_process_cases(&[
        PRODUCT_PAIRED,
        PRODUCT_SHORT,
        PRODUCT_FOREIGN,
        PRODUCT_RECEIPT_LOSS,
    ]);
}

#[test]
fn retained_width_896_interval_coordinate_truncation() {
    run_process_cases(&[
        TRUNCATION_PAIRED,
        TRUNCATION_DEALER_SHORT,
        TRUNCATION_EVALUATOR_SHORT,
        TRUNCATION_RECEIPT_LOSS,
    ]);
}

#[test]
fn retained_width_896_inverse_table_index() {
    run_process_cases(&[INDEX_PAIRED, INDEX_FOREIGN, INDEX_RECEIPT_LOSS]);
}

#[test]
fn retained_width_896_protected_inverse_lookup() {
    run_process_cases(&[
        INVERSE_PAIRED,
        INVERSE_FOREIGN,
        INVERSE_SHORT,
        INVERSE_RECEIPT_LOSS,
    ]);
}

#[test]
fn retained_width_896_first_protected_normalization_floor() {
    run_process_cases(&[
        NORMALIZATION_PAIRED,
        NORMALIZATION_ORDER,
        NORMALIZATION_INNER,
        NORMALIZATION_SHORT,
        NORMALIZATION_LATE,
    ]);
}

#[test]
fn retained_width_896_public_gamma_second_floor() {
    run_process_cases(&[
        GAMMA_PAIRED,
        GAMMA_SOURCE,
        GAMMA_ORDER,
        GAMMA_SHORT,
        GAMMA_LATE,
    ]);
}

#[test]
fn public_gamma_pin_rejects_wrong_source_order_site_and_coarse_bound() {
    let mut codes = gamma_codes();
    let pin = gamma_pin(&codes, gamma_source());
    assert!(PublicGamma::bind(pin, &codes).is_ok());
    let wrong_source = PublicGammaPin {
        source: [9; 32],
        ..pin
    };
    let wrong_site = PublicGammaPin {
        norm_site: [8; 32],
        ..pin
    };
    assert!(matches!(
        PublicGamma::bind(wrong_source, &codes),
        Err(Error::Context)
    ));
    assert!(matches!(
        PublicGamma::bind(wrong_site, &codes),
        Err(Error::Context)
    ));
    codes.swap(0, 1);
    assert!(matches!(
        PublicGamma::bind(pin, &codes),
        Err(Error::Context)
    ));
    for invalid in [-4379, 4379, i16::MIN] {
        codes[WIDTH - 1] = invalid;
        assert!(matches!(PublicGamma::bind(pin, &codes), Err(Error::Domain)));
    }
}

fn run_process_cases(cases: &[&str]) {
    let executable = std::env::current_exe().unwrap();
    let (_, module) = module_path!().split_once("::").unwrap();
    let child_name = format!("{module}::evaluator");
    let coefficients = [0; WIDTH];
    let source = TiledProjection::new(1, WIDTH, &coefficients, 1, 1).unwrap();
    let low = -((BOUND << SHIFT) as i64);
    let high = (((BOUND + 1) << SHIFT) - 1) as i64;
    let residual = (0..WIDTH)
        .map(|index| [low, high, -4097, -1][index % 4])
        .collect::<Vec<_>>();
    let mut unit_residual = vec![1i64 << SHIFT; WIDTH];
    unit_residual[0] = 0; // One guard plus 895 squared unit floors.
    let mut normalization_residual = (0..WIDTH)
        .map(|lane| if lane % 2 == 0 { -1 } else { 4097 })
        .collect::<Vec<_>>();
    normalization_residual[0] = 0;
    normalization_residual[1..4].fill(-4097);
    for &case in cases {
        let residual = if normalization_case(case) {
            normalization_residual.as_slice()
        } else if index_case(case) {
            unit_residual.as_slice()
        } else {
            residual.as_slice()
        };
        let deadline = Instant::now() + Duration::from_secs(90);
        let oracle = tempfile::tempdir().unwrap();
        let paths = [0, 1].map(|role| oracle.path().join(role.to_string()));
        let mut issuance = [0; 32];
        getrandom::fill(&mut issuance).unwrap();
        let hex: String = issuance.iter().map(|byte| format!("{byte:02x}")).collect();
        let (a_peer, b_peer) = UnixStream::pair().unwrap();
        let [(left, mut left_worker), (right, mut right_worker)] =
            [(0, a_peer), (1, b_peer)].map(|(role, peer)| {
                let (dealer, evaluator) = UnixStream::pair().unwrap();
                let process = Command::new(&executable)
                    .args(["--ignored", "--exact", &child_name])
                    .env("PLLM_RETAINED_ROLE", role.to_string())
                    .env("PLLM_RETAINED_CASE", case)
                    .env("PLLM_RETAINED_ISSUANCE", &hex)
                    .env("PLLM_RETAINED_ORACLE", &paths[role])
                    .stdin(Stdio::from(OwnedFd::from(evaluator)))
                    .stderr(Stdio::from(OwnedFd::from(peer)))
                    .spawn()
                    .unwrap();
                (timed(dealer), Worker(process))
            });
        let budget = arithmetic::Budget::new(64 << 20).unwrap();
        let trace = Rc::new(Trace::default());
        let mut sockets = [Some(left), Some(right)];
        let links = [0, 1].map(|role| Link {
            socket: sockets[role].take().unwrap(),
            case: case.to_owned(),
            role: role as u8,
            dealer_trace: Some(trace.clone()),
        });
        let mut request =
            ManagedRequest::new(POSITION, &source, issuance, &budget, links, deadline).unwrap();
        let accepted = request.finish(row(&source), residual, issue_projection);
        assert!(matches!(
            request.finish(row(&source), residual, |_, _, _| panic!(
                "replayed producer I/O"
            )),
            Err(Error::Consumed)
        ));
        // Keep original dealer custody through both evaluator processes.
        let mut interval_acceptance = None;
        let mut product_acceptance = None;
        let mut product_oracle = None;
        let mut truncation_acceptance = None;
        let mut truncation_oracle = None;
        let mut index_acceptance = None;
        let mut index_oracle = None;
        let mut inverse_acceptance = None;
        let mut inverse_oracle = None;
        let mut normalization_acceptance = None;
        let mut normalization_oracle = None;
        let mut gamma_acceptance = None;
        let mut gamma_oracle = None;
        let (accepted, interval) = if interval_case(case) {
            let quote = IntervalResources::for_link::<Link>().unwrap();
            assert_eq!(quote.combined, quote.dealer + 2 * quote.evaluator_per_role);
            let pair = accepted.ok().unwrap();
            let short = case == INTERVAL_DEALER_SHORT;
            let fill = budget
                .reserve((64 << 20) - budget.used_bytes() - quote.dealer + usize::from(short))
                .unwrap();
            let mut interval = pair.issue_interval(interval_position(issuance));
            if interval_acceptance_case(case) {
                let dealer = interval.as_mut().ok().unwrap();
                let mut result = dealer.accept();
                assert!(matches!(dealer.accept(), Err(Error::Consumed)));
                assert!(paths.iter().all(|path| !path.exists()));
                if product_case(case) {
                    assert_eq!(trace.interval_receipts.get(), 2);
                    let accepted = result.ok().unwrap();
                    let quote = ProductResources::for_link::<Link>().unwrap();
                    assert_eq!(quote.combined, quote.dealer + 2 * quote.evaluator_per_role);
                    assert_eq!(quote.packet_per_role, 144);
                    // Refill against the new quote while all predecessors remain live.
                    drop(fill);
                    let short = case == PRODUCT_SHORT;
                    let mut fill = budget
                        .reserve(
                            (64 << 20) - budget.used_bytes() - quote.dealer + usize::from(short),
                        )
                        .unwrap();
                    let issued = accepted.issue_product(product_position(issuance));
                    if short {
                        assert!(matches!(issued, Err(Error::Resource)));
                        assert_eq!(trace.product_packets.get(), 0);
                    } else {
                        let mut dealer = issued.ok().unwrap();
                        let mut result = dealer.accept();
                        assert!(matches!(dealer.accept(), Err(Error::Consumed)));
                        assert!(paths.iter().all(|path| !path.exists()));
                        if truncation_case(case) {
                            assert_eq!(trace.product_receipts.get(), 2);
                            let accepted = result.ok().unwrap();
                            drop(fill);
                            let quote = TruncationResources::for_link::<Link>().unwrap();
                            assert_eq!(quote.combined, quote.dealer + 2 * quote.evaluator_per_role);
                            let short = case == TRUNCATION_DEALER_SHORT;
                            fill = budget
                                .reserve(
                                    (64 << 20) - budget.used_bytes() - quote.dealer
                                        + usize::from(short),
                                )
                                .unwrap();
                            let before = gpu127::measured_aes_blocks();
                            if short {
                                budget.fail_after.store(1, Ordering::SeqCst);
                            }
                            let mut result = accepted
                                .issue_truncation(truncation_position(issuance))
                                .and_then(|mut dealer| {
                                    let accepted = dealer.accept();
                                    assert!(matches!(dealer.accept(), Err(Error::Consumed)));
                                    accepted
                                });
                            if short {
                                assert_eq!(budget.fail_after.load(Ordering::SeqCst), 1);
                                assert_eq!(gpu127::measured_aes_blocks(), before);
                            }
                            assert!(paths.iter().all(|path| !path.exists()));
                            if index_case(case) {
                                let accepted = result.ok().unwrap();
                                drop(fill);
                                let quote = IndexResources::for_link::<Link>().unwrap();
                                assert_eq!(
                                    quote.combined,
                                    quote.dealer + 2 * quote.evaluator_per_role
                                );
                                fill = budget
                                    .reserve((64 << 20) - budget.used_bytes() - quote.dealer)
                                    .unwrap();
                                let mut dealer =
                                    accepted.issue_index(index_position(issuance)).ok().unwrap();
                                let mut result = dealer.accept();
                                assert!(matches!(dealer.accept(), Err(Error::Consumed)));
                                assert!(paths.iter().all(|path| !path.exists()));
                                if inverse_case(case) {
                                    let accepted = result.ok().unwrap();
                                    drop(fill);
                                    let quote = InverseResources::for_link::<Link>().unwrap();
                                    assert_eq!(
                                        quote.combined,
                                        quote.dealer + 2 * quote.evaluator_per_role
                                    );
                                    fill = budget
                                        .reserve((64 << 20) - budget.used_bytes() - quote.dealer)
                                        .unwrap();
                                    inverse_acceptance = Some(
                                        accepted
                                            .issue_inverse(inverse_position(issuance))
                                            .and_then(|mut dealer| {
                                                let accepted = dealer.accept();
                                                assert!(matches!(
                                                    dealer.accept(),
                                                    Err(Error::Consumed)
                                                ));
                                                assert!(paths.iter().all(|path| !path.exists()));
                                                accepted
                                            }),
                                    );
                                    if let Some(Ok(accepted)) = &mut inverse_acceptance {
                                        if normalization_case(case) {
                                            let accepted =
                                                inverse_acceptance.take().unwrap().ok().unwrap();
                                            drop(fill);
                                            let quote =
                                                NormalizationResources::for_link::<Link>().unwrap();
                                            assert_eq!(
                                                quote.combined,
                                                quote.dealer + 2 * quote.evaluator_per_role
                                            );
                                            fill = budget
                                                .reserve(
                                                    (64 << 20) - budget.used_bytes() - quote.dealer,
                                                )
                                                .unwrap();
                                            let result = accepted
                                                .issue_normalization(normalization_position(
                                                    issuance,
                                                ))
                                                .and_then(|mut dealer| {
                                                    let accepted = dealer.accept();
                                                    assert!(matches!(
                                                        dealer.accept(),
                                                        Err(Error::Consumed)
                                                    ));
                                                    accepted
                                                });
                                            assert!(paths.iter().all(|path| !path.exists()));
                                            if gamma_case(case) {
                                                let accepted = result.ok().unwrap();
                                                drop(fill);
                                                let quote =
                                                    GammaResources::for_link::<Link>().unwrap();
                                                assert_eq!(
                                                    quote.combined,
                                                    quote.dealer + 2 * quote.evaluator_per_role
                                                );
                                                let short = case == GAMMA_SHORT;
                                                fill = budget
                                                    .reserve(
                                                        (64 << 20)
                                                            - budget.used_bytes()
                                                            - quote.dealer
                                                            + usize::from(short),
                                                    )
                                                    .unwrap();
                                                let codes = gamma_codes();
                                                let gamma = PublicGamma::bind(
                                                    gamma_pin(&codes, gamma_source()),
                                                    &codes,
                                                )
                                                .unwrap();
                                                let result = accepted
                                                    .issue_gamma(&gamma, gamma_position(issuance))
                                                    .and_then(|mut dealer| {
                                                        let accepted = dealer.accept();
                                                        assert!(matches!(
                                                            dealer.accept(),
                                                            Err(Error::Consumed)
                                                        ));
                                                        accepted
                                                    });
                                                assert!(paths.iter().all(|path| !path.exists()));
                                                gamma_acceptance = Some(result);
                                                if let Some(Ok(accepted)) = &mut gamma_acceptance {
                                                    assert_eq!(case, GAMMA_PAIRED);
                                                    gamma_oracle = Some(
                                                        accepted
                                                            .terminal_oracle(TERMINAL_ORACLE)
                                                            .unwrap(),
                                                    );
                                                }
                                            } else if let Ok(accepted) =
                                                normalization_acceptance.insert(result)
                                            {
                                                assert_eq!(case, NORMALIZATION_PAIRED);
                                                normalization_oracle = Some(
                                                    accepted
                                                        .terminal_oracle(TERMINAL_ORACLE)
                                                        .unwrap(),
                                                );
                                            }
                                        } else {
                                            assert_eq!(case, INVERSE_PAIRED);
                                            inverse_oracle = Some(
                                                accepted.terminal_oracle(TERMINAL_ORACLE).unwrap(),
                                            );
                                        }
                                    }
                                } else {
                                    if let Ok(accepted) = &mut result {
                                        assert_eq!(case, INDEX_PAIRED);
                                        index_oracle = Some(
                                            accepted.terminal_oracle(TERMINAL_ORACLE).unwrap(),
                                        );
                                    }
                                    index_acceptance = Some(result);
                                }
                            } else {
                                if let Ok(accepted) = &mut result {
                                    assert_eq!(case, TRUNCATION_PAIRED);
                                    truncation_oracle =
                                        Some(accepted.terminal_oracle(TERMINAL_ORACLE).unwrap());
                                }
                                truncation_acceptance = Some(result);
                            }
                        } else {
                            if let Ok(accepted) = &mut result {
                                assert_eq!(case, PRODUCT_PAIRED);
                                product_oracle =
                                    Some(accepted.terminal_oracle(TERMINAL_ORACLE).unwrap());
                            }
                            product_acceptance = Some(result);
                        }
                    }
                    (None, Some((interval, fill)))
                } else {
                    if let Ok(accepted) = &mut result {
                        assert_eq!(case, INTERVAL_PAIRED);
                        accepted.notify_terminal_oracle(TERMINAL_ORACLE).unwrap();
                    }
                    interval_acceptance = Some(result);
                    (None, Some((interval, fill)))
                }
            } else {
                (None, Some((interval, fill)))
            }
        } else {
            let mut accepted = accepted;
            if let Ok(pair) = &mut accepted {
                assert_eq!(case, SUCCESS);
                assert!(paths.iter().all(|path| !path.exists()));
                // Test-only terminal consumer. Neither evaluator receives this
                // signal until the request gate has accepted both receipts.
                for link in &mut pair.continuations {
                    link.send_material(&[TERMINAL_ORACLE], deadline).unwrap();
                    link.socket.shutdown(Shutdown::Write).unwrap();
                }
            }
            (Some(accepted), None)
        };
        for worker in [&mut left_worker, &mut right_worker] {
            worker.join(deadline, case);
        }
        if let Some((interval, fill)) = interval {
            if case == INTERVAL_DEALER_SHORT {
                assert!(matches!(interval, Err(Error::Resource)));
                assert_eq!(trace.interval_packets.get(), 0);
            } else {
                // Evaluator short can close its link before the second write.
                if case != INTERVAL_EVALUATOR_SHORT {
                    assert!(interval.is_ok());
                    assert_eq!(trace.interval_packets.get(), 2);
                } else {
                    assert!(matches!(interval, Ok(_) | Err(Error::Context)));
                    assert!((1..=2).contains(&trace.interval_packets.get()));
                }
                assert_eq!(budget.admitted_peak_bytes(), 64 << 20);
            }
            if product_case(case) {
                match case {
                    PRODUCT_PAIRED => {
                        assert_eq!(trace.product_receipts.get(), 2);
                        check_coordinate_oracle(product_oracle.unwrap(), paths, residual, 0);
                        product_acceptance.unwrap().unwrap().retire();
                    }
                    TRUNCATION_PAIRED => {
                        assert_eq!(trace.truncation_packets.get(), 2);
                        assert_eq!(trace.truncation_receipts.get(), 2);
                        check_coordinate_oracle(truncation_oracle.unwrap(), paths, residual, 42);
                        truncation_acceptance.unwrap().unwrap().retire();
                    }
                    INDEX_PAIRED | INDEX_FOREIGN | INDEX_RECEIPT_LOSS => {
                        assert_eq!(trace.index_starts.get(), 2);
                        assert_eq!(
                            trace.index_permits.get(),
                            if case == INDEX_FOREIGN { 0 } else { 2 }
                        );
                        if case == INDEX_PAIRED {
                            assert_eq!(trace.index_receipts.get(), 2);
                            check_index_oracle(index_oracle.unwrap(), paths, residual);
                            index_acceptance.unwrap().unwrap().retire();
                        } else {
                            assert!(matches!(index_acceptance, Some(Err(Error::Context))));
                            assert_eq!(
                                trace.index_receipts.get(),
                                usize::from(case == INDEX_RECEIPT_LOSS)
                            );
                            assert_eq!(trace.index_receipt_lost.get(), case == INDEX_RECEIPT_LOSS);
                            assert!(paths.iter().all(|path| !path.exists()));
                        }
                    }
                    INVERSE_PAIRED | INVERSE_FOREIGN | INVERSE_SHORT | INVERSE_RECEIPT_LOSS => {
                        assert_eq!(trace.index_receipts.get(), 2);
                        if case == INVERSE_SHORT {
                            // The short evaluator can close before the dealer
                            // reaches its material write on the second link.
                            assert!((1..=2).contains(&trace.inverse_packets.get()));
                        } else {
                            assert_eq!(trace.inverse_packets.get(), 2);
                        }
                        if case == INVERSE_PAIRED {
                            assert_eq!(trace.inverse_permits.get(), 2);
                            assert_eq!(trace.inverse_receipts.get(), 2);
                            check_inverse_oracle(inverse_oracle.unwrap(), paths, residual);
                            inverse_acceptance.unwrap().unwrap().retire();
                        } else {
                            assert!(matches!(inverse_acceptance, Some(Err(Error::Context))));
                            assert_eq!(
                                trace.inverse_permits.get(),
                                if case == INVERSE_RECEIPT_LOSS { 2 } else { 0 }
                            );
                            assert_eq!(
                                trace.inverse_receipts.get(),
                                usize::from(case == INVERSE_RECEIPT_LOSS)
                            );
                            assert_eq!(
                                trace.inverse_receipt_lost.get(),
                                case == INVERSE_RECEIPT_LOSS
                            );
                            assert!(paths.iter().all(|path| !path.exists()));
                        }
                    }
                    case if gamma_case(case) => {
                        assert_eq!(trace.normalization_receipts.get(), 2);
                        let complete = matches!(case, GAMMA_PAIRED | GAMMA_LATE);
                        assert_eq!(trace.gamma_permits.get(), if complete { 2 } else { 0 });
                        assert_eq!(trace.gamma_receipt_lost.get(), case == GAMMA_LATE);
                        let result = gamma_acceptance.unwrap();
                        match case {
                            GAMMA_PAIRED => {
                                assert_eq!(trace.gamma_receipts.get(), 2);
                                check_normalization_oracle(
                                    &gamma_oracle.unwrap(),
                                    &paths,
                                    residual,
                                    Some(&gamma_codes()),
                                );
                                result.unwrap().retire();
                            }
                            GAMMA_SHORT => {
                                assert_eq!(trace.gamma_packets.get(), 0);
                                assert!(matches!(result, Err(Error::Resource)));
                            }
                            _ => {
                                assert_eq!(
                                    trace.gamma_receipts.get(),
                                    usize::from(case == GAMMA_LATE)
                                );
                                assert!(matches!(result, Err(Error::Context)));
                            }
                        }
                        if complete {
                            assert_eq!(trace.gamma_packets.get(), 2 * WIDTH.div_ceil(MAX_LANES));
                        }
                        if case != GAMMA_PAIRED {
                            assert!(paths.iter().all(|path| !path.exists()));
                        }
                    }
                    NORMALIZATION_PAIRED | NORMALIZATION_ORDER | NORMALIZATION_INNER
                    | NORMALIZATION_SHORT | NORMALIZATION_LATE => {
                        assert_eq!(trace.inverse_receipts.get(), 2);
                        let result = normalization_acceptance.unwrap();
                        let complete = matches!(case, NORMALIZATION_PAIRED | NORMALIZATION_LATE);
                        assert_eq!(
                            trace.normalization_permits.get(),
                            if complete { 2 } else { 0 }
                        );
                        if complete {
                            for count in &trace.normalization_products {
                                assert_eq!(count.get(), WIDTH.div_ceil(MAX_LANES));
                            }
                        }
                        assert_eq!(
                            trace.normalization_fault.get(),
                            matches!(
                                case,
                                NORMALIZATION_LATE | NORMALIZATION_INNER | NORMALIZATION_ORDER
                            )
                        );
                        if case == NORMALIZATION_PAIRED {
                            assert_eq!(trace.normalization_receipts.get(), 2);
                            check_normalization_oracle(
                                &normalization_oracle.unwrap(),
                                &paths,
                                residual,
                                None,
                            );
                            result.unwrap().retire();
                        } else {
                            assert!(matches!(result, Err(Error::Context)));
                            assert_eq!(
                                trace.normalization_receipts.get(),
                                usize::from(case == NORMALIZATION_LATE)
                            );
                            assert!(paths.iter().all(|path| !path.exists()));
                        }
                    }
                    TRUNCATION_DEALER_SHORT
                    | TRUNCATION_EVALUATOR_SHORT
                    | TRUNCATION_RECEIPT_LOSS => {
                        match case {
                            TRUNCATION_DEALER_SHORT => {
                                assert!(matches!(
                                    truncation_acceptance,
                                    Some(Err(Error::Resource))
                                ));
                                assert_eq!(trace.truncation_packets.get(), 0);
                                assert_eq!(trace.truncation_permits.get(), 0);
                            }
                            TRUNCATION_EVALUATOR_SHORT => {
                                assert!(matches!(truncation_acceptance, Some(Err(Error::Context))));
                                assert_eq!(trace.truncation_permits.get(), 0);
                            }
                            TRUNCATION_RECEIPT_LOSS => {
                                assert!(matches!(truncation_acceptance, Some(Err(Error::Context))));
                                assert_eq!(trace.truncation_permits.get(), 2);
                                assert_eq!(trace.truncation_receipts.get(), 1);
                                assert!(trace.truncation_receipt_lost.get());
                            }
                            _ => unreachable!(),
                        }
                        assert!(paths.iter().all(|path| !path.exists()));
                    }
                    PRODUCT_SHORT | PRODUCT_FOREIGN | PRODUCT_RECEIPT_LOSS => {
                        if case != PRODUCT_SHORT {
                            assert!(matches!(product_acceptance, Some(Err(Error::Context))));
                            assert_eq!(trace.product_packets.get(), 2);
                        }
                        if case == PRODUCT_RECEIPT_LOSS {
                            assert_eq!(trace.product_permits.get(), 2);
                            assert_eq!(trace.product_receipts.get(), 1);
                            assert!(trace.product_receipt_lost.get());
                        } else {
                            assert_eq!(trace.product_permits.get(), 0);
                        }
                        assert!(paths.iter().all(|path| !path.exists()));
                    }
                    _ => unreachable!(),
                }
            } else if case == INTERVAL_PAIRED {
                let accepted = interval_acceptance.unwrap().unwrap();
                assert_eq!(trace.interval_receipts.get(), 2);
                check_interval_oracle(accepted.oracle_masks(), paths, residual);
                accepted.retire();
            } else {
                if interval_acceptance_case(case) {
                    assert!(matches!(interval_acceptance, Some(Err(Error::Context))));
                }
                match case {
                    INTERVAL_CONFIRMATION => {
                        assert_eq!(trace.interval_ready.get(), 1);
                        assert_eq!(trace.interval_permits.get(), 0);
                    }
                    INTERVAL_SECOND_PERMIT => {
                        assert_eq!(trace.interval_ready.get(), 2);
                        assert_eq!(trace.interval_permits.get(), 1);
                        assert_eq!(trace.interval_receipts.get(), 1);
                        assert!(trace.second_write_failed.get());
                    }
                    INTERVAL_RECEIPT_LOSS => {
                        assert_eq!(trace.interval_permits.get(), 2);
                        assert_eq!(trace.interval_receipts.get(), 1);
                        assert!(trace.interval_receipt_lost.get());
                    }
                    _ => {}
                }
                assert!(
                    paths.iter().all(|path| !path.exists()),
                    "{case}: partial result or scalar export"
                );
            }
            drop(interval);
            drop(fill);
        } else if case == SUCCESS {
            assert_eq!(trace.permit_writes.get(), 2);
            check_terminal_oracle(accepted.unwrap().ok().unwrap().dealer, paths, residual);
        } else {
            assert!(matches!(accepted, Some(Err(Error::Context))), "{case}");
            let late_write = case == SECOND_PERMIT;
            assert_eq!(trace.permit_writes.get(), usize::from(late_write), "{case}");
            assert_eq!(trace.left_staged.get(), late_write, "{case}");
            assert_eq!(trace.second_write_failed.get(), late_write, "{case}");
            assert!(
                paths.iter().all(|path| !path.exists()),
                "{case}: partial result"
            );
        }
        assert_eq!(budget.used_bytes(), 0, "{case}: dealer reservations");
    }
}

fn oracle_index(residual: &[i64]) -> u64 {
    let energy = 1 + residual
        .iter()
        .map(|x| x.div_euclid(4096).pow(2) as u64)
        .sum::<u64>();
    assert_eq!(energy, 896);
    let exponent = energy.ilog2();
    let mantissa = 128 * energy / (1 << exponent) - 128;
    let index = 64 * mantissa + u64::from(exponent);
    assert_eq!(index, 6153);
    index
}

fn check_inverse_oracle(mask: u64, paths: [std::path::PathBuf; 2], residual: &[i64]) {
    let index = oracle_index(residual);
    let denominator = (128 + u128::from(index / 64)) << (index % 64);
    let expected = ((896u128 << 55) / denominator).isqrt() as u64;
    assert_eq!(expected, 16_777_216);
    let [left, right] = paths.map(|path| Zeroizing::new(fs::read(path).unwrap()));
    assert_eq!(*left, *right);
    let word = u64::from_le_bytes(left.as_slice().try_into().unwrap());
    assert!(word < 1 << 50 && mask < 1 << 50);
    assert_eq!(word.wrapping_sub(mask) & ((1 << 50) - 1), expected);
}

fn check_normalization_oracle(
    masks: &[u64],
    paths: &[std::path::PathBuf; 2],
    residual: &[i64],
    gamma: Option<&[i16; WIDTH]>,
) {
    let floors = residual
        .iter()
        .map(|value| i128::from(value.div_euclid(4096)));
    let energy = 1 + floors
        .clone()
        .map(|value| value.pow(2) as u128)
        .sum::<u128>();
    let exponent = energy.ilog2();
    let denominator = ((128 * energy) >> exponent) << exponent;
    let inverse = (((896u128) << 55) / denominator).isqrt() as i128;
    assert!(floors
        .clone()
        .any(|value| value < 0 && (value * inverse) % 4096 != 0));
    let [left, right] = paths
        .each_ref()
        .map(|path| Zeroizing::new(fs::read(path).unwrap()));
    assert_eq!(*left, *right);
    assert_eq!(left.len(), WIDTH * 8);
    assert_eq!(masks.len(), WIDTH);
    let ring = 1i128 << 50;
    let mut negative_nonmultiple = false;
    let mut differs_from_collapsed = false;
    for (lane, ((word, &mask), value)) in left.chunks_exact(8).zip(masks).zip(floors).enumerate() {
        let word = i128::from(u64::from_le_bytes(word.try_into().unwrap()));
        assert!(word < ring && i128::from(mask) < ring);
        let actual = (word - i128::from(mask)).rem_euclid(ring);
        let normalized = (value * inverse).div_euclid(4096);
        let expected = if let Some(gamma) = gamma {
            let code = i128::from(gamma[lane]);
            let product = normalized * code;
            let floor = product.div_euclid(4096);
            negative_nonmultiple |= product < 0 && product % 4096 != 0;
            differs_from_collapsed |= floor != (value * inverse * code).div_euclid(4096 * 4096);
            floor
        } else {
            normalized
        };
        assert_eq!(actual, expected.rem_euclid(ring), "lane {lane}");
    }
    if gamma.is_some() {
        assert!(negative_nonmultiple);
        assert!(differs_from_collapsed);
    }
}

fn check_index_oracle(mask: u64, paths: [std::path::PathBuf; 2], residual: &[i64]) {
    let expected = oracle_index(residual);
    let [left, right] = paths.map(|path| Zeroizing::new(fs::read(path).unwrap()));
    assert_eq!(*left, *right);
    let word = u64::from_le_bytes(left.as_slice().try_into().unwrap());
    assert!(word < 8192 && mask < 8192);
    assert_eq!((word + 8192 - mask) % 8192, expected);
}

fn check_coordinate_oracle(
    masks: [u64; 2],
    paths: [std::path::PathBuf; 2],
    residual: &[i64],
    shift: u32,
) {
    let energy = 1 + residual
        .iter()
        .map(|x| x.div_euclid(4096).pow(2) as u128)
        .sum::<u128>();
    let exponent = energy.ilog2();
    let multiplier = 1u128 << (49 - exponent);
    let expected = [
        (((energy * multiplier) % (1 << 50)) >> shift) as u64,
        u64::from(exponent),
    ];
    let [left, right] = paths.map(|path| Zeroizing::new(fs::read(path).unwrap()));
    assert_eq!(left.len(), 16);
    assert_eq!(*left, *right);
    for (i, bits) in [50 - shift, 13].into_iter().enumerate() {
        let word = u64::from_le_bytes(left[8 * i..8 * (i + 1)].try_into().unwrap());
        assert_eq!(word.wrapping_sub(masks[i]) & ((1 << bits) - 1), expected[i]);
    }
}

fn check_interval_oracle(masks: [u64; 2], paths: [std::path::PathBuf; 2], residual: &[i64]) {
    let energy = GUARD
        + residual
            .iter()
            .map(|x| x.div_euclid(1 << SHIFT).pow(2) as u64)
            .sum::<u64>();
    let exponent = energy.ilog2();
    let expected = [u64::from(exponent), 1u64 << (49 - exponent)];
    let [left, right] = paths.map(|path| Zeroizing::new(fs::read(path).unwrap()));
    assert_eq!(left.len(), 16);
    assert_eq!(*left, *right);
    for (index, bits) in [13, 50].into_iter().enumerate() {
        let start = index * 8;
        let word = u64::from_le_bytes(left[start..start + 8].try_into().unwrap());
        assert_eq!(
            word.wrapping_sub(masks[index]) & ((1 << bits) - 1),
            expected[index]
        );
    }
}

fn check_terminal_oracle(
    dealer: DealerInput<'_>,
    paths: [std::path::PathBuf; 2],
    residual: &[i64],
) {
    let floors: Vec<_> = residual.iter().map(|x| x.div_euclid(1 << SHIFT)).collect();
    let energy = GUARD + floors.iter().map(|x| (x * x) as u64).sum::<u64>();
    assert_eq!(
        dealer
            .floors
            .tiles
            .iter()
            .map(|tile| tile.values().len())
            .sum::<usize>(),
        WIDTH
    );
    for path in paths {
        let bytes = Zeroizing::new(fs::read(path).unwrap());
        assert_eq!(bytes.len(), (WIDTH + 1) * 8);
        let mut words = bytes
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()));
        assert_eq!(
            words.next().unwrap().wrapping_sub(*dealer.mask) & (RING - 1),
            energy
        );
        let masks = dealer.floors.tiles.iter().flat_map(|tile| tile.values());
        for ((word, mask), floor) in words.zip(masks).zip(&floors) {
            assert_eq!(
                signed(word.wrapping_sub(*mask) & (RING - 1), OUTPUT_BITS),
                *floor
            );
        }
    }
}
