//! Public metadata for a future native one-lane channel. This module only
//! builds expected context and associated data; it grants no packet custody.

use super::{binding, material_wire, quote, CoefficientCarryRole, Context, Error, PublicSchedule};
use sha2::{Digest, Sha256};

#[cfg(test)]
mod delivery;
#[cfg(test)]
mod public_done;

const LANES: u64 = 256; // Generated packed addresses (polynomial 0, coefficient 0..256).
const MAX_LIFETIME_NS: u64 = 60_000_000_000;
const DOMAIN: &[u8] = b"pllm.bumblebee.native_role_packet.v1\0";
const AAD_BYTES: usize = DOMAIN.len() + 1 + 4 * 32 + 12 + 8 + 4;

/// Independently derive this context on both sides before issuing material.
/// BFV and layout commitments come from trusted fixture inputs, never the
/// delivered role packet. Thus the same fields bind the inner carry frames.
struct LaneContext(Context);

impl LaneContext {
    fn new(context: Context, bfv: [u8; 32], layout: [u8; 32]) -> Result<Self, Error> {
        if context.first_tensor_index >= LANES
            || [
                context.plan,
                context.session,
                context.operation,
                bfv,
                layout,
            ]
            .contains(&[0; 32])
        {
            return Err(Error::Context);
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm.bumblebee.native_carry_operation.v1\0");
        hash.update(context.operation);
        hash.update(bfv);
        hash.update(layout);
        Ok(Self(Context {
            operation: hash.finalize().into(),
            ..context
        }))
    }
}

#[derive(Clone, Copy)]
struct ExpectedRole {
    role: CoefficientCarryRole,
    // Launch-scoped native identities, distinct from the logical recipient in
    // the in-process codec. They are pinned by the trusted launcher.
    issuer: [u8; 32],
    recipient: [u8; 32],
    issuance: [u8; 32],
    nonce: [u8; 12],
    expires_at_ns: u64,
}

impl ExpectedRole {
    // `now_ns` is read locally from the same host monotonic clock domain as
    // the deadline. Recheck at claim and before activation/publication.
    fn check_live(&self, now_ns: u64) -> Result<(), Error> {
        match self.expires_at_ns.checked_sub(now_ns) {
            Some(1..=MAX_LIFETIME_NS) => Ok(()),
            _ => Err(Error::Context),
        }
    }

    /// Use the locally rebuilt schedule and the context passed to native carry
    /// issuance. Widths, ordered gate recipe, plan, session, operation and
    /// ordinal are all covered by the existing schedule binding.
    fn associated_data(
        &self,
        context: &LaneContext,
        schedule: &PublicSchedule,
        now_ns: u64,
    ) -> Result<[u8; AAD_BYTES], Error> {
        self.check_live(now_ns)?;
        if [self.issuer, self.recipient, self.issuance].contains(&[0; 32])
            || self.issuer == self.recipient
        {
            return Err(Error::Context);
        }
        let role = self.role.circuit_id();
        let packet_bytes = self.packet_bytes(schedule)?;
        let mut aad = [0; AAD_BYTES];
        let mut tail = &mut aad[..];
        for field in [
            DOMAIN,
            &[role],
            &self.issuer,
            &self.recipient,
            &binding(context.0, schedule),
            &self.issuance,
            &self.nonce,
            &self.expires_at_ns.to_le_bytes(),
            &packet_bytes.to_le_bytes(),
        ] {
            let (slot, rest) = tail.split_at_mut(field.len());
            slot.copy_from_slice(field);
            tail = rest;
        }
        Ok(aad)
    }

    fn packet_bytes(&self, schedule: &PublicSchedule) -> Result<u32, Error> {
        let role = usize::from(self.role.circuit_id());
        let bytes = quote(schedule)?.key_bytes[role]
            .checked_add(material_wire::ENVELOPE_BYTES)
            .ok_or(Error::Resource)?;
        u32::try_from(bytes).map_err(|_| Error::Resource)
    }
}

#[cfg(test)]
mod tests;
