//! Dormant generated one-lane role codec. The only admission is custody of the
//! immutable packet built by the local issuer from consuming phase-zero material.
//! A checksum or a received byte buffer cannot construct this capability.
//!
//! Remote admission needs confidential authenticated delivery of the exact bytes
//! and independent issuer, recipient, program/session/context, role, issuance
//! and expiry expectations. It must verify those before atomically claiming
//! the role's reservation, then burn on failure/cancel/expiry. Neither this
//! local handoff nor the shared envelope implements that registry.

use super::{
    schedule_binding, schedule_resources, Error, Material, Party, Progress, Receiver, Resources,
    Sender,
};
use crate::boolean::shared_codec::material::{decoder_matches, write_evaluator, Reader};
use crate::boolean::shared_codec::PublicSchedule;
use crate::material_wire::{self, MaterialPacket};
use crate::shared_allocation::{allocate, Budget, Error as AllocationError, Lease};
use crate::shared_coefficient_carry::{
    recipient, record_generated_coefficient_carry, CoefficientCarryMaterial, CoefficientCarryParty,
    CoefficientCarryRole, OUTPUTS, OUTPUT_BITS, WIDTHS,
};
use crate::shared_rescale_reference::Context;
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

mod admission;

const MAGIC: &[u8; 8] = b"PLLMBCR1";
const KIND: u8 = 1;
const INPUT_BITS: usize = WIDTHS[0] + WIDTHS[1] + WIDTHS[2];

/// In-process, move-only proof of provenance for these exact owned bytes.
/// Role, context and issuance must still match the recipient's expectation.
pub(crate) struct VerifiedRolePacket<'b> {
    packet: MaterialPacket<'b>,
    recipient: [u8; 32],
    _cover: Lease<'b>,
}

pub(crate) struct RestoredRole<'b> {
    // Keep charged until the party and any remaining secrets are retired.
    party: CoefficientCarryParty,
    _lease: Lease<'b>,
}

struct RestoreStage<'p, 'b> {
    // Poisoned/partial decodes erase before releasing either covering lease.
    packet: MaterialPacket<'p>,
    lease: Lease<'b>,
}

struct ExportStage<'b> {
    party: Party,
    _lease: Lease<'b>,
}

fn allocation(error: AllocationError) -> Error {
    match error {
        AllocationError::Context => Error::Context,
        _ => Error::Resource,
    }
}

fn quote(schedule: &PublicSchedule) -> Result<Resources, Error> {
    let shape = schedule.geometry();
    if shape.inputs != 2 * INPUT_BITS || shape.outputs != OUTPUT_BITS * OUTPUTS {
        return Err(Error::Context);
    }
    Ok(schedule_resources(
        INPUT_BITS,
        shape.outputs,
        OUTPUTS,
        shape.ciphertext_bytes,
        shape.constant_bytes,
        shape.metadata_bytes,
        shape.wires,
    ))
}

fn binding(context: Context, schedule: &PublicSchedule) -> [u8; 32] {
    schedule_binding(context, &WIDTHS, OUTPUT_BITS, OUTPUTS, schedule.digest())
}

pub(crate) fn export<'b>(
    material: CoefficientCarryMaterial,
    role: CoefficientCarryRole,
    context: Context,
    budget: &'b Budget,
) -> Result<([u8; 32], VerifiedRolePacket<'b>), Error> {
    // Reconstruct only the bounded public recipe. No secret copy or RNG.
    let schedule = record_generated_coefficient_carry()?;
    let resources = quote(&schedule)?;
    let recipient = recipient(context, role);
    let id = role.circuit_id();
    let party = material.0.import(id, recipient)?;
    let lease = budget
        .reserve(resources.allocation_bytes)
        .map_err(allocation)?;
    let source = ExportStage {
        party,
        _lease: lease,
    };
    let party = &source.party;
    if party.phase != 0
        || party.input_widths != WIDTHS
        || party.words != WIDTHS.len()
        || party.bits != OUTPUT_BITS
        || party.outputs != OUTPUTS
        || party.binding != binding(context, &schedule)
        || party.resources != resources
    {
        return Err(Error::Context);
    }
    let issuance = party.nonce;
    let cover = budget.reserve(capability_bytes()).map_err(allocation)?;
    let packet = material_wire::packet(
        MAGIC,
        KIND,
        id,
        party.binding,
        issuance,
        resources.key_bytes[usize::from(id)],
        budget,
        |out| match (&party.material, role) {
            (Some(Material::Sender(a)), CoefficientCarryRole::Provider)
                if a.inputs.id() == party.nonce
                    && schedule.matches_sender(&a.inputs)
                    && a.pads.len() == INPUT_BITS
                    && a.masks.len() == OUTPUTS
                    && a.labels.is_empty() =>
            {
                a.inputs.write_ordered_pairs(out);
                for pads in &*a.pads {
                    out.extend_from_slice(&pads[0]);
                    out.extend_from_slice(&pads[1]);
                }
                for mask in &*a.masks {
                    out.extend_from_slice(&mask.to_le_bytes());
                }
                Ok(())
            }
            (Some(Material::Receiver(b)), CoefficientCarryRole::Client)
                if b.program.issuance_id() == party.nonce
                    && schedule.matches_program(&b.program)
                    && decoder_matches(&b.decoder, party.nonce, OUTPUT_BITS * OUTPUTS)
                    && b.choices.len() == INPUT_BITS
                    && b.pads.len() == INPUT_BITS
                    && b.requested.is_empty() =>
            {
                for (&choice, pad) in b.choices.iter().zip(&*b.pads) {
                    if choice > 1 {
                        return Err(AllocationError::Context);
                    }
                    out.push(choice);
                    out.extend_from_slice(pad);
                }
                write_evaluator(&b.program, &b.decoder, out);
                Ok(())
            }
            _ => Err(AllocationError::Context),
        },
    )
    .and_then(MaterialPacket::into_self_owned)
    .map_err(allocation)?;
    drop(source);
    Ok((
        issuance,
        VerifiedRolePacket {
            packet,
            recipient,
            _cover: cover,
        },
    ))
}

fn capability_bytes() -> usize {
    std::mem::size_of::<VerifiedRolePacket<'_>>() - std::mem::size_of::<MaterialPacket<'_>>()
}

impl VerifiedRolePacket<'_> {
    /// Compare a candidate against bytes already in trusted local custody.
    /// Comparison does not consume the capability or admit the candidate.
    pub(crate) fn verify_exact_bytes(&self, candidate: &[u8]) -> Result<(), Error> {
        if bool::from(self.packet.as_bytes().ct_eq(candidate)) {
            Ok(())
        } else {
            Err(Error::Context)
        }
    }

    /// Transfer only the sealed byte owner. No copy, decoding or new issuance.
    pub(crate) fn into_budget<'b>(
        self,
        budget: &'b Budget,
    ) -> Result<VerifiedRolePacket<'b>, Error> {
        let cover = budget.reserve(capability_bytes()).map_err(allocation)?;
        Ok(VerifiedRolePacket {
            packet: self.packet.into_budget(budget).map_err(allocation)?,
            recipient: self.recipient,
            _cover: cover,
        })
    }

    /// Trusted `role` and `context` reconstruct the expected recipient. The
    /// expected issuance comes from issuer/recipient coordination, never
    /// from the received packet's own header.
    pub(crate) fn restore<'b>(
        self,
        role: CoefficientCarryRole,
        context: Context,
        expected_issuance: [u8; 32],
        budget: &'b Budget,
    ) -> Result<RestoredRole<'b>, Error> {
        if self.recipient != recipient(context, role) {
            return Err(Error::Context);
        }
        restore_packet(self.packet, role, context, expected_issuance, budget)
    }
}

// Owns the authenticated input until bounded restoration completes. Callers
// must establish custody or authenticate exact bytes before reaching here.
fn restore_packet<'b>(
    packet: MaterialPacket<'_>,
    role: CoefficientCarryRole,
    context: Context,
    expected_issuance: [u8; 32],
    budget: &'b Budget,
) -> Result<RestoredRole<'b>, Error> {
    let schedule = record_generated_coefficient_carry()?;
    let resources = quote(&schedule)?;
    let lease = budget
        .reserve(resources.allocation_bytes)
        .map_err(allocation)?;
    let stage = RestoreStage { packet, lease };
    let party = decode(
        &stage.packet,
        schedule,
        resources,
        role,
        context,
        expected_issuance,
        budget,
    )?;
    drop(stage.packet);
    Ok(RestoredRole {
        party,
        _lease: stage.lease,
    })
}

// Private structural decoder: production reaches this only through the sealed
// capability. Tests also exercise it directly with trusted malformed fixtures.
fn decode(
    packet: &MaterialPacket<'_>,
    schedule: PublicSchedule,
    resources: Resources,
    role: CoefficientCarryRole,
    context: Context,
    issuance: [u8; 32],
    budget: &Budget,
) -> Result<CoefficientCarryParty, Error> {
    let id = role.circuit_id();
    let binding = binding(context, &schedule);
    let body = material_wire::open(
        packet,
        MAGIC,
        KIND,
        id,
        binding,
        issuance,
        resources.key_bytes[usize::from(id)],
    )
    .map_err(allocation)?;
    let mut reader = Reader::new(body);
    let material = match role {
        CoefficientCarryRole::Provider => {
            let inputs = schedule
                .read_inputs(&mut reader, issuance, budget)
                .map_err(allocation)?;
            let mut pads = Zeroizing::new(allocate(INPUT_BITS, budget).map_err(allocation)?);
            for _ in 0..INPUT_BITS {
                let zero = reader.take().map_err(allocation)?;
                let one = reader.take().map_err(allocation)?;
                pads.push([*zero, *one]);
            }
            let mut masks = Zeroizing::new(allocate(OUTPUTS, budget).map_err(allocation)?);
            for _ in 0..OUTPUTS {
                masks.push(u64::from_le_bytes(*reader.take().map_err(allocation)?));
            }
            Material::Sender(Sender {
                inputs,
                pads,
                masks,
                labels: Zeroizing::new(Vec::new()),
            })
        }
        CoefficientCarryRole::Client => {
            let mut choices = Zeroizing::new(allocate(INPUT_BITS, budget).map_err(allocation)?);
            let mut pads = Zeroizing::new(allocate(INPUT_BITS, budget).map_err(allocation)?);
            for _ in 0..INPUT_BITS {
                let &[choice] = reader.take().map_err(allocation)?;
                if choice > 1 {
                    return Err(Error::Context);
                }
                choices.push(choice);
                pads.push(*reader.take().map_err(allocation)?);
            }
            let (program, decoder) = schedule
                .read_evaluator(&mut reader, issuance, budget)
                .map_err(allocation)?;
            Material::Receiver(Receiver {
                program,
                decoder,
                choices,
                pads,
                requested: Zeroizing::new(Vec::new()),
            })
        }
    };
    reader.finish().map_err(allocation)?;
    let mut input_widths = allocate(WIDTHS.len(), budget).map_err(allocation)?;
    input_widths.extend_from_slice(&WIDTHS);
    Ok(CoefficientCarryParty {
        role,
        party: Party {
            id,
            bits: OUTPUT_BITS,
            words: WIDTHS.len(),
            input_widths,
            outputs: OUTPUTS,
            binding,
            nonce: issuance,
            phase: 0,
            material: Some(material),
            resources,
        },
    })
}

impl RestoredRole<'_> {
    pub(crate) fn start(&mut self, words: &[u64]) -> Result<Vec<u8>, Error> {
        self.party.start(words)
    }

    pub(crate) fn advance(&mut self, frame: &[u8]) -> Result<Progress, Error> {
        self.party.advance(frame)
    }

    pub(crate) fn cancel(&mut self) {
        self.party.cancel();
    }
}

#[cfg(test)]
mod tests;
