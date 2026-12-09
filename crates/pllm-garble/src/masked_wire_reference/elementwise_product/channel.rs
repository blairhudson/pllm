//! Trusted dealer channel for the consuming role-local product. The enclosing
//! computation supplies one fresh position and consumes it even on failure.
use super::*;
use crate::material_wire::{self, MaterialPacket, ENVELOPE_BYTES};

const MAGIC: &[u8; 8] = b"PLLMSP02";
const KIND: u8 = 1;
const RECORD: usize = size_of::<[u64; 3]>();

pub(in crate::masked_wire_reference) fn packet_bytes(lanes: usize) -> usize {
    ENVELOPE_BYTES + RECORD * lanes
}

fn nonce(context: Context) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.masked-wire.elementwise-product.role-channel.v1\0")
        .chain_update(context.stage)
        .finalize()
        .into()
}

pub(in crate::masked_wire_reference) fn issue<'b>(
    context: Context,
    first: &[u64],
    second: &[u64],
    budget: &'b Budget,
) -> Result<(MasksFor<&'b Budget>, [MaterialPacket<'b>; 2]), Error> {
    let cost = resources_for::<&Budget>(first.len())?;
    let lease = budget.reserve(cost.combined_bytes)?;
    issue_with_packets(context, first, second, lease, None)
}

pub(in crate::masked_wire_reference) fn issuer_bytes(lanes: usize) -> Result<usize, Error> {
    add(
        resources_for::<&Budget>(lanes)?.combined_bytes,
        mul(2, packet_bytes(lanes))?,
    )
}

/// Packet bytes and native issuance must both be admitted before entropy.
/// The enclosing transition covers inline packet owners through delivery.
pub(in crate::masked_wire_reference) fn issue_reserved<'b>(
    context: Context,
    first: &[u64],
    second: &[u64],
    mut lease: LeaseFor<&'b Budget>,
) -> Result<(MasksFor<&'b Budget>, [MaterialPacket<'b>; 2]), Error> {
    if lease.bytes != issuer_bytes(first.len())? {
        return Err(Error::Resource);
    }
    let bytes = packet_bytes(first.len());
    let packets = [lease.split(bytes)?, lease.split(bytes)?];
    issue_with_packets(context, first, second, lease, Some(packets))
}

fn issue_with_packets<'b>(
    context: Context,
    first: &[u64],
    second: &[u64],
    lease: LeaseFor<&'b Budget>,
    packets: Option<[LeaseFor<&'b Budget>; 2]>,
) -> Result<(MasksFor<&'b Budget>, [MaterialPacket<'b>; 2]), Error> {
    let budget = lease.budget;
    let nonce = nonce(context);
    let (masks, [left, right]) =
        issue_with_nonce(context, first, second, lease, Some(nonce), |bytes| {
            getrandom::fill(bytes).map_err(|_| Error::Randomness)
        })?;
    let encode = |party: PartyFor<&'b Budget>, reserved: Option<LeaseFor<&'b Budget>>| {
        let execution = party.execution.as_ref().ok_or(Error::Consumed)?;
        let self_owned = reserved.is_none();
        let lease = match reserved {
            Some(lease) => lease,
            None => budget.reserve(packet_bytes(party.lanes))?,
        };
        let packet = material_wire::packet_reserved(
            MAGIC,
            KIND,
            party.role,
            party.binding,
            nonce,
            RECORD * party.lanes,
            lease,
            |bytes| {
                for coefficients in execution.coefficients.iter() {
                    for coefficient in coefficients {
                        bytes.extend_from_slice(&coefficient.to_le_bytes());
                    }
                }
                Ok(())
            },
        )?;
        if self_owned {
            packet.into_self_owned()
        } else {
            Ok(packet)
        }
    };
    let [a, b] = packets.map_or([None, None], |leases| leases.map(Some));
    Ok((masks, [encode(left, a)?, encode(right, b)?]))
}

pub(in crate::masked_wire_reference) fn receiver_bytes(lanes: usize) -> Result<usize, Error> {
    add(
        resources_for::<&Budget>(lanes)?.party_bytes,
        MaterialPacket::owned_reservation_bytes(packet_bytes(lanes))?,
    )
}

pub(in crate::masked_wire_reference) fn receive<'b>(
    context: Context,
    lanes: usize,
    role: u8,
    budget: &'b Budget,
    read: impl FnOnce(&mut [u8]) -> Result<(), Error>,
) -> Result<PartyFor<&'b Budget>, Error> {
    receive_reserved(
        context,
        lanes,
        role,
        budget.reserve(receiver_bytes(lanes)?)?,
        read,
    )
}

pub(in crate::masked_wire_reference) fn receive_reserved<'b>(
    context: Context,
    lanes: usize,
    role: u8,
    mut admission: LeaseFor<&'b Budget>,
    read: impl FnOnce(&mut [u8]) -> Result<(), Error>,
) -> Result<PartyFor<&'b Budget>, Error> {
    let cost = resources_for::<&Budget>(lanes)?;
    context.check(lanes)?;
    if role > 1 {
        return Err(Error::Context);
    }
    let nonce = nonce(context);
    let binding = binding(context, lanes, &nonce);
    if admission.bytes != receiver_bytes(lanes)? {
        return Err(Error::Resource);
    }
    let budget = admission.budget;
    let packet = MaterialPacket::read_reserved(admission.split(packet_bytes(lanes))?, read)?;
    let body = material_wire::open(&packet, MAGIC, KIND, role, binding, nonce, RECORD * lanes)?;
    let mut coefficients = coefficients(lanes, budget)?;
    for (slot, record) in coefficients.iter_mut().zip(body.chunks_exact(RECORD)) {
        *slot = *material_wire::decode_fixed_words(record, BITS)?;
    }
    let execution = Execution {
        coefficients,
        local: zeros_u64(lanes, budget)?,
        common: [0; 32],
        begun: false,
    };
    let lease = admission.split(cost.party_bytes)?;
    Ok(PartyFor {
        context,
        binding,
        lanes,
        role,
        execution: Some(execution),
        lease,
    })
}
