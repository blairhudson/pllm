//! Public fixture tokens only. The inherited endpoint supplies role identity.
use super::super::super::control::{frame, live, receive, CONTROL_BYTES};
use super::*;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Case {
    Success,
    StaleAck,
    Descriptor,
    Certificate,
    Deadline,
    SecondAdmit,
    MalformedDelivered,
    SwappedToken,
    AlteredPayload,
    ReceiptSuccess,
    ReceiptWrongRole,
    ReceiptRetagged,
    ReceiptLost,
    ReceiptStale,
    ReceiptDuplicate,
    ReceiptExpired,
}

impl Case {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        Some(match name.strip_prefix("post-norm-pair-mock-")? {
            "success" => Self::Success,
            "stale-ack" => Self::StaleAck,
            "descriptor" => Self::Descriptor,
            "certificate" => Self::Certificate,
            "deadline" => Self::Deadline,
            "second-admit" => Self::SecondAdmit,
            "malformed-delivered" => Self::MalformedDelivered,
            "swapped-token" => Self::SwappedToken,
            "altered-payload" => Self::AlteredPayload,
            "receipt-success" => Self::ReceiptSuccess,
            "receipt-wrong-role" => Self::ReceiptWrongRole,
            "receipt-retagged" => Self::ReceiptRetagged,
            "receipt-lost" => Self::ReceiptLost,
            "receipt-stale" => Self::ReceiptStale,
            "receipt-duplicate" => Self::ReceiptDuplicate,
            "receipt-expired" => Self::ReceiptExpired,
            _ => return None,
        })
    }

    pub(super) fn expects_import(self, role: u8) -> bool {
        match self {
            Self::Success
            | Self::ReceiptSuccess
            | Self::ReceiptLost
            | Self::ReceiptStale
            | Self::ReceiptDuplicate
            | Self::ReceiptExpired => true,
            Self::SwappedToken
            | Self::AlteredPayload
            | Self::ReceiptWrongRole
            | Self::ReceiptRetagged => role == 0,
            _ => false,
        }
    }

    pub(super) fn uses_receipts(self) -> bool {
        matches!(
            self,
            Self::ReceiptSuccess
                | Self::ReceiptWrongRole
                | Self::ReceiptRetagged
                | Self::ReceiptLost
                | Self::ReceiptStale
                | Self::ReceiptDuplicate
                | Self::ReceiptExpired
        )
    }
}

const BYTES: usize = 1 + 8 + 32;
const WORKSPACE: usize = 2 * BYTES + size_of::<Sha256>() + 3 * 32;
const RECEIPT_WORKSPACE: usize = 3 * CONTROL_BYTES + size_of::<ImportSlot>() + WORKSPACE;
const IMPORTED: &[u8; 8] = b"PLLMUI01";
const SUCCESSOR: &[u8; 8] = b"PLLMUX01";

struct Token([u8; BYTES]);

pub(super) struct ImportSlot {
    role: u8,
    admission: [u8; 32],
    nonce: [u8; 32],
    payload_digest: [u8; 32],
}

impl ImportSlot {
    pub(super) fn new(role: u8, admission: [u8; 32]) -> Self {
        // Derived locally from the scheduled admission (pair, ordered
        // descriptors, certificate and issuance), never from the record.
        let nonce = Sha256::new()
            .chain_update(b"pllm.sigma.generated.mock-import-nonce.v1\0")
            .chain_update(admission)
            .chain_update([role])
            .finalize()
            .into();
        Self {
            role,
            admission,
            nonce,
            payload_digest: Sha256::digest(payload(role)).into(),
        }
    }

    fn receipt(&self, kind: &[u8; 8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(b"pllm.sigma.generated.mock-import-control.v1\0")
            .chain_update(kind)
            .chain_update(self.admission)
            .chain_update(self.nonce)
            .chain_update([self.role])
            .chain_update(self.payload_digest)
            .finalize()
            .into()
    }
}

fn payload(role: u8) -> [u8; 8] {
    [b'M', b'O', b'C', b'K', 0, 0, 0, role]
}

fn binding(pin: &ImportSlot, bytes: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.sigma.generated.mock-import.v1\0")
        .chain_update(pin.admission)
        .chain_update(pin.nonce)
        .chain_update([pin.role])
        .chain_update(bytes)
        .finalize()
        .into()
}

impl Token {
    fn new(pin: &ImportSlot, payload: [u8; 8]) -> Self {
        let mut bytes = [0; BYTES];
        bytes[0] = pin.role;
        bytes[1..9].copy_from_slice(&payload);
        bytes[9..].copy_from_slice(&binding(pin, &payload));
        Self(bytes)
    }

    fn consume(self, pin: &ImportSlot) -> Result<(), Error> {
        let payload = &self.0[1..9];
        let digest: [u8; 32] = Sha256::digest(payload).into();
        if self.0[0] != pin.role
            || self.0[9..] != binding(pin, payload)
            || digest != pin.payload_digest
        {
            return Err(Error::Context);
        }
        Ok(())
    }
}

fn consume(slot: &mut Option<ImportSlot>, token: Token) -> Result<ImportSlot, Error> {
    let pin = slot.take().ok_or(Error::Consumed)?;
    token.consume(&pin)?;
    Ok(pin)
}

pub(super) fn deliver(
    link: &mut Link,
    admission: [u8; 32],
    budget: &arithmetic::Budget,
    deadline: Instant,
) -> Result<(), Error> {
    let Some(case) = link.mock_pair else {
        return Ok(());
    };
    assert_eq!(link.trace.pair_delivered.get(), 0b11);
    assert_eq!(link.trace.mock_delivery.get(), (1 << link.role) - 1);
    let _lease = budget
        .reserve(RECEIPT_WORKSPACE)
        .map_err(arithmetic_error)?;
    let role = if link.role == 1 && matches!(case, Case::SwappedToken | Case::ReceiptWrongRole) {
        0
    } else {
        link.role
    };
    let mut bytes = payload(role);
    if link.role == 1 && case == Case::ReceiptRetagged {
        bytes[0] ^= 1;
    }
    let mut token = Token::new(&ImportSlot::new(role, admission), bytes);
    if link.role == 1 && case == Case::AlteredPayload {
        token.0[1] ^= 1;
    }
    write(&mut link.socket, &token.0, deadline)?;
    link.trace.mock_delivery.set((1 << (link.role + 1)) - 1);
    Ok(())
}

pub(super) fn import(
    link: &mut Link,
    budget: &arithmetic::Budget,
    deadline: Instant,
) -> Result<(), Error> {
    let Some(case) = link.mock_pair else {
        return Ok(());
    };
    // A read failure retires the slot too. After a complete read, consume
    // takes the local slot before it inspects any bytes.
    let _lease = budget
        .reserve(RECEIPT_WORKSPACE)
        .map_err(arithmetic_error)?;
    let mut token = Token([0; BYTES]);
    let incoming = read(&mut link.socket, &mut token.0, deadline);
    let after_barrier = matches!(
        case,
        Case::Success | Case::SwappedToken | Case::AlteredPayload
    ) || case.uses_receipts();
    assert_eq!(
        incoming.is_ok(),
        after_barrier,
        "{case:?}: role {}",
        link.role
    );
    if let Err(error) = incoming {
        assert!(link.mock_import_slot.take().is_some());
        return Err(error);
    }
    let replay = Token(token.0);
    let result = consume(&mut link.mock_import_slot, token);
    assert_eq!(result.is_ok(), case.expects_import(link.role));
    assert!(matches!(
        consume(&mut link.mock_import_slot, replay),
        Err(Error::Consumed)
    ));
    let pin = result?;
    if !case.uses_receipts() {
        return Ok(());
    }
    if link.role == 1 && case == Case::ReceiptLost {
        return link
            .socket
            .shutdown(Shutdown::Write)
            .map_err(|_| Error::Context);
    }
    link.send_control(&frame(IMPORTED, pin.receipt(IMPORTED), pin.role), deadline)?;
    if link.role == 0 && case == Case::ReceiptSuccess {
        receive(SUCCESSOR, pin.receipt(SUCCESSOR), pin.role, |record| {
            link.read_control(record, deadline)
        })?;
    }
    Ok(())
}

pub(super) fn release(
    links: &mut [Link; 2],
    admission: [u8; 32],
    budget: &arithmetic::Budget,
    deadline: Instant,
) -> Result<(), Error> {
    let Some(case) = links[0].mock_pair.filter(|case| case.uses_receipts()) else {
        return Ok(());
    };
    let trace = links[0].trace.clone();
    if trace.mock_release_entered.replace(true) {
        return Err(Error::Consumed);
    }
    let _lease = budget
        .reserve(RECEIPT_WORKSPACE)
        .map_err(arithmetic_error)?;
    assert_eq!(trace.mock_delivery.get(), 0b11);
    let mut first = None;
    for link in links.iter_mut() {
        let pin = ImportSlot::new(link.role, admission);
        receive(IMPORTED, pin.receipt(IMPORTED), link.role, |record| {
            link.read_control(record, deadline)?;
            let mut receipt_deadline = deadline;
            if link.role == 0 {
                first = Some(*record);
            } else {
                trace.right_imported.set(Some(*record));
                match case {
                    Case::ReceiptStale => {
                        let stale = link.stale_imported.take().unwrap();
                        assert_ne!(*record, stale);
                        *record = stale;
                    }
                    Case::ReceiptDuplicate => *record = first.unwrap(),
                    Case::ReceiptExpired => receipt_deadline = Instant::now(),
                    _ => {}
                }
            }
            live(receipt_deadline)
        })?;
        trace
            .mock_imported
            .set(trace.mock_imported.get() | (1 << link.role));
    }
    live(deadline)?;
    assert_eq!(trace.mock_imported.get(), 0b11);
    let pin = ImportSlot::new(0, admission);
    links[0].send_control(&frame(SUCCESSOR, pin.receipt(SUCCESSOR), 0), deadline)?;
    trace.mock_marker.set(trace.mock_marker.get() + 1);
    Ok(())
}
