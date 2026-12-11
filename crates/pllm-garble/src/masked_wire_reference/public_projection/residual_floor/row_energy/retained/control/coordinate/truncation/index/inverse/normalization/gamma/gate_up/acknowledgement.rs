//! Generated control-only successor. No opaque packets, keys or masks.
use super::*;

const FINAL: &[u8; 8] = b"PLLMUF01";
const ACK: &[u8; 8] = b"PLLMUA01";
const ADMIT: &[u8; 8] = b"PLLMUD01";
const DELIVERED: &[u8; 8] = b"PLLMUV01";

// Frozen inputs and certificate from benchmarks/research/sigma_gate_up_envelope.py.
const GAMMA: [u8; 32] = [
    0xd1, 0x1f, 0x98, 0xf2, 0x75, 0xa7, 0x47, 0xa2, 0x0a, 0xe2, 0x58, 0x68, 0xb7, 0x4c, 0x77, 0xaa,
    0x58, 0x02, 0x72, 0xca, 0x63, 0x54, 0x85, 0xb8, 0xbf, 0x5d, 0xe3, 0x57, 0x46, 0x92, 0x77, 0x2e,
];
const COEFFICIENTS: [[u8; 32]; 2] = [
    [
        0xa8, 0xa7, 0xc9, 0x2c, 0x6a, 0xb8, 0x29, 0x76, 0x9e, 0x2a, 0x98, 0xf3, 0xc3, 0x33, 0xe6,
        0xa9, 0x56, 0x0b, 0xee, 0xae, 0xb7, 0xc1, 0x8d, 0x0e, 0x0c, 0xae, 0x43, 0xf7, 0xf0, 0xe2,
        0x7b, 0x5a,
    ],
    [
        0x14, 0x68, 0x8b, 0xfe, 0xae, 0x85, 0x06, 0xf5, 0xee, 0xfa, 0xb0, 0xff, 0xb1, 0xfa, 0x5f,
        0x67, 0xeb, 0xf1, 0xcf, 0x6e, 0x9d, 0xd2, 0xa0, 0xfa, 0x25, 0x5a, 0x2d, 0x89, 0xcf, 0x2a,
        0x32, 0x1e,
    ],
];
const CERTIFICATE: [u8; 32] = [
    0x3d, 0x2c, 0xa6, 0xbf, 0x21, 0x83, 0xa7, 0x1e, 0x7e, 0x0e, 0xd9, 0x3d, 0xa5, 0x76, 0x82, 0x41,
    0x53, 0xd2, 0x45, 0x3d, 0xc0, 0xfb, 0xd1, 0x11, 0x50, 0x72, 0x2a, 0x5a, 0x62, 0x66, 0x18, 0x6d,
];

fn packed_digest(codes: &[i16; WIDTH]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for code in codes {
        hash.update(code.to_le_bytes());
    }
    hash.finalize().into()
}

pub(super) fn binding(
    pair: [u8; 32],
    position: Position,
    row_issuance: [u8; 32],
    gamma_position: GammaPosition,
    gamma: &PublicGamma<'_>,
    rows: [&[i16; WIDTH]; 2],
    #[cfg(test)] link: &impl ControlLink,
) -> Result<[u8; 32], Error> {
    if gamma.energy_guard != Some(15_032)
        || packed_digest(gamma.codes) != GAMMA
        || rows.map(packed_digest) != COEFFICIENTS
    {
        return Err(Error::Context);
    }
    let issuance: [u8; 32] = Sha256::new()
        .chain_update(b"pllm.sigma.generated.successor-issuance.v1\0")
        .chain_update(row_issuance)
        .chain_update(gamma_position.issuance)
        .finalize()
        .into();
    if [[0; 32], row_issuance, gamma_position.issuance].contains(&issuance) {
        return Err(Error::Context);
    }
    // Independently derived fixture descriptors: named, distinct output
    // wires, Q24, lane zero, same locally scheduled consumer and issuance.
    let descriptor = |branch: &[u8]| {
        Sha256::new()
            .chain_update(b"pllm.sigma.generated.successor-wire.v1\0q24\0")
            .chain_update(0u64.to_le_bytes())
            .chain_update(position.consumer)
            .chain_update(issuance)
            .chain_update(branch)
            .finalize()
    };
    let pins: ([[u8; 32]; 2], [u8; 32]) = (
        [descriptor(b"gate").into(), descriptor(b"up").into()],
        CERTIFICATE,
    );
    #[cfg(test)]
    let pins = {
        let (mut descriptors, mut certificate) = pins;
        link.mock_pair_pins(&mut descriptors, &mut certificate);
        (descriptors, certificate)
    };
    let ([gate, up], certificate) = pins;
    Ok(Sha256::new()
        .chain_update(b"pllm.sigma.generated.successor-admission.v1\0")
        .chain_update(pair)
        .chain_update(gate)
        .chain_update(up)
        .chain_update(certificate)
        .chain_update(issuance)
        .finalize()
        .into())
}

pub(super) fn admit(
    links: &mut [impl ControlLink; 2],
    binding: [u8; 32],
    deadline: Instant,
) -> Result<(), Error> {
    #[cfg(test)]
    let mut deadline = deadline;
    for (sent, received) in [(FINAL, ACK), (ADMIT, DELIVERED)] {
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            link.send_control(&frame(sent, binding, role as u8), deadline)?;
        }
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            receive(received, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
            #[cfg(test)]
            if received == ACK && role == 0 {
                deadline = link.mock_pair_after_ack(deadline);
            }
        }
    }
    live(deadline)
}

pub(super) fn receive_admission(
    link: &mut impl ControlLink,
    binding: [u8; 32],
    role: u8,
    deadline: Instant,
) -> Result<(), Error> {
    for (received, sent) in [(FINAL, ACK), (ADMIT, DELIVERED)] {
        live(deadline)?;
        receive(received, binding, role, |record| {
            link.read_control(record, deadline)
        })?;
        live(deadline)?;
        link.send_control(&frame(sent, binding, role), deadline)?;
    }
    live(deadline)
}
