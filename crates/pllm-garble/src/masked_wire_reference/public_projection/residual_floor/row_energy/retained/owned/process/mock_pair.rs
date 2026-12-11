//! Public fixture tokens only. The inherited endpoint supplies role identity.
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
            _ => return None,
        })
    }

    pub(super) fn expects_import(self, role: u8) -> bool {
        match self {
            Self::Success => true,
            Self::SwappedToken | Self::AlteredPayload => role == 0,
            _ => false,
        }
    }
}

const BYTES: usize = 1 + 8 + 32;
const WORKSPACE: usize = 2 * BYTES + size_of::<Sha256>() + 3 * 32;

struct Token([u8; BYTES]);

pub(super) struct ImportSlot {
    role: u8,
    admission: [u8; 32],
}

impl ImportSlot {
    pub(super) fn new(role: u8, admission: [u8; 32]) -> Self {
        Self { role, admission }
    }
}

fn payload(role: u8) -> [u8; 8] {
    [b'M', b'O', b'C', b'K', 0, 0, 0, role]
}

fn binding(admission: [u8; 32], role: u8, bytes: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.sigma.generated.mock-import.v1\0")
        .chain_update(admission)
        .chain_update([role])
        .chain_update(bytes)
        .finalize()
        .into()
}

impl Token {
    fn new(admission: [u8; 32], role: u8) -> Self {
        let mut bytes = [0; BYTES];
        bytes[0] = role;
        let payload = payload(role);
        bytes[1..9].copy_from_slice(&payload);
        bytes[9..].copy_from_slice(&binding(admission, role, &payload));
        Self(bytes)
    }

    fn consume(self, expected_role: u8, admission: [u8; 32]) -> Result<(), Error> {
        let expected = binding(admission, expected_role, &payload(expected_role));
        let received = binding(admission, self.0[0], &self.0[1..9]);
        if self.0[0] != expected_role || self.0[9..] != received || received != expected {
            return Err(Error::Context);
        }
        Ok(())
    }
}

fn consume(slot: &mut Option<ImportSlot>, token: Token) -> Result<(), Error> {
    let ImportSlot { role, admission } = slot.take().ok_or(Error::Consumed)?;
    token.consume(role, admission)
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
    let _lease = budget.reserve(WORKSPACE).map_err(arithmetic_error)?;
    let role = if link.role == 1 && case == Case::SwappedToken {
        0
    } else {
        link.role
    };
    let mut token = Token::new(admission, role);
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
    let _lease = budget.reserve(WORKSPACE).map_err(arithmetic_error)?;
    let mut token = Token([0; BYTES]);
    let incoming = read(&mut link.socket, &mut token.0, deadline);
    let after_barrier = matches!(
        case,
        Case::Success | Case::SwappedToken | Case::AlteredPayload
    );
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
    result
}
