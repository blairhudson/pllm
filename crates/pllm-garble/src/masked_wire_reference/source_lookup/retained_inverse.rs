//! Retained width-896 RecSqrt profile. Only the original index owner can loan
//! its mask or role-local value. Packets contain one GPU point key and one
//! correction/Select lane, never a table, dealer mask, or peer lane.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::{
    InverseIndexLoan, InversePosition, Principal, WIDTH,
};
use crate::material_wire::{self, MaterialPacket};
use crate::shared_allocation::Lease;

const MAGIC: &[u8; 8] = b"PLLMRI01";
const KIND: u8 = 1;
const GPU_BYTES: usize = 147;
const ENTRIES: usize = 8192;
const NUMERATOR: u128 = (WIDTH as u128) << 55;
pub(in crate::masked_wire_reference) const TABLE_MAX: u64 = 502_196_753;
const BODY_BYTES: usize = GPU_BYTES + correction::CorrectionFor::<&Budget>::FRESH_LANE_BYTES;
const PACKET_BYTES: usize = BODY_BYTES + material_wire::ENVELOPE_BYTES;
const SPEC: Spec = Spec {
    index_bits: 13,
    output_bits: 50,
    lanes: 1,
    boundary: Boundary::Reconstructed,
};
pub(in crate::masked_wire_reference) const TABLE_SHA256: [u8; 32] = [
    0xe6, 0x6c, 0xfc, 0x18, 0xd4, 0x93, 0xe2, 0x0c, 0xe9, 0x3d, 0xed, 0x5b, 0x2c, 0xf1, 0x97, 0x2e,
    0x03, 0xf6, 0x31, 0xd2, 0x76, 0x80, 0x32, 0x88, 0xb0, 0x3a, 0x46, 0x54, 0xcd, 0xcf, 0x4a, 0x06,
];

fn entry(index: usize) -> u64 {
    (NUMERATOR / (((128 + index / 64) as u128) << (index % 64))).isqrt() as u64
}

fn certify(entries: impl Fn(usize) -> u64, mut retain: impl FnMut(u64)) -> Result<(), Error> {
    let mut hash = Sha256::new();
    let mut maximum = 0;
    for index in 0..ENTRIES {
        let value = entries(index);
        let square = u128::from(value).pow(2);
        let divisor = ((128 + (index >> 6)) as u128) * (1u128 << (index & 63));
        // Prove the integer floor independently via its two adjacent squares.
        // Bound the candidate before squaring its successor.
        if value > TABLE_MAX
            || square
                .checked_mul(divisor)
                .is_none_or(|lower| lower > NUMERATOR)
            || (u128::from(value) + 1)
                .pow(2)
                .checked_mul(divisor)
                .is_some_and(|upper| upper <= NUMERATOR)
        {
            return Err(Error::Context);
        }
        maximum = maximum.max(value);
        hash.update(value.to_le_bytes());
        retain(value);
    }
    if maximum != TABLE_MAX || <[u8; 32]>::from(hash.finalize()) != TABLE_SHA256 {
        return Err(Error::Context);
    }
    Ok(())
}

struct Binding {
    digest: [u8; 32],
    issuance: [u8; 32],
    context: Context,
}

impl Binding {
    fn new<'a>(
        loan: InverseIndexLoan<'a>,
        next: InversePosition,
        budget: &Budget,
        principal: Principal,
    ) -> Result<(Self, &'a u64), Error> {
        let (row, predecessor, input_wire, word) = loan
            .bind(next, budget, principal)
            .map_err(|_| Error::Context)?;
        let numeric_contract = Sha256::new()
            .chain_update(b"pllm.sigma.retained.recsqrt13.width896.numeric.v1\0")
            .chain_update((WIDTH as u64).to_le_bytes())
            .chain_update([13, 0, 50, 12])
            .chain_update(TABLE_SHA256)
            .finalize()
            .into();
        let internal_wire = |tag| {
            Sha256::new()
                .chain_update(b"pllm.sigma.retained.recsqrt13.wire.v1\0")
                .chain_update(predecessor)
                .chain_update(next.issuance)
                .chain_update(next.output_wire)
                .chain_update([tag])
                .finalize()
                .into()
        };
        let context = Context {
            plan: row.plan,
            session: row.session,
            operation: predecessor,
            input_wire,
            output_wire: next.output_wire,
            arithmetic_wire: internal_wire(0),
            correction_wire: internal_wire(1),
            select_wire: internal_wire(2),
            numeric_contract,
            first_tensor_index: row.first_tensor_index,
        };
        context.validate(1)?;
        let digest = invocation_binding(SPEC, context, TABLE_SHA256, next.issuance);
        Ok((
            Self {
                digest,
                issuance: next.issuance,
                context,
            },
            word,
        ))
    }

    fn select(&self) -> selection::Context {
        select_context(self.context, self.digest)
    }
}

// Only authenticated one-role ingress can produce this codec authority after
// the exact envelope and GPU key have been checked.
pub(super) struct IngressSeal(Binding);
impl IngressSeal {
    pub(super) fn consume(self) -> ([u8; 32], selection::Context) {
        (self.0.digest, self.0.select())
    }
}

type Counter<'b> = &'b Budget;
type Child<'b> = correction::CorrectionFor<Counter<'b>>;
type ChildMasks<'b> = correction::CorrectionMasksFor<Counter<'b>>;

pub(in crate::masked_wire_reference) struct Quote {
    pub dealer: usize,
    pub evaluator: usize,
    pub packet: usize,
}

#[allow(dead_code)] // Concrete codec/factory overlap in addition to native leases.
struct DealerControls<'b> {
    binding: Binding,
    keys: [GpuKey; 2],
    build: correction::CorrectionBuildFor<Counter<'b>>,
    issued: correction::CorrectionResult<Counter<'b>>,
    encoding: Zeroizing<Vec<u8>>,
    packets: [Result<MaterialPacket<'b>, Error>; 2],
    returned: Result<(ChildMasks<'b>, [MaterialPacket<'b>; 2], [u8; 32]), Error>,
}

#[allow(dead_code)] // Includes peer receive buffer separate from native send frames.
struct EvaluatorControls<'b> {
    binding: Binding,
    packet: MaterialPacket<'b>,
    seal: IngressSeal,
    key: GpuKey,
    child: Result<Child<'b>, Error>,
    execution: Execution,
    party: Party<'b>,
    steps: [Result<Step<'b>, Error>; 2],
    incoming: Zeroizing<[u8; first_frame_bytes(SPEC)]>,
}

fn native() -> Result<(Profile, Resources, correction::CorrectionResources), Error> {
    let profile = Profile::new(13).map_err(gpu_error)?;
    let gpu = profile.layernorm13_resources().map_err(gpu_error)?;
    if gpu.codec_bytes != GPU_BYTES {
        return Err(Error::Resource);
    }
    let child = correction::resources_validated::<&Budget>(
        correction::ValidatedDescriptor::norm_inverse(),
    )?;
    let resources = resources_parts::<&Budget>(SPEC, gpu, child)?;
    if resources.select_frame_bytes > first_frame_bytes(SPEC) {
        return Err(Error::Resource);
    }
    Ok((profile, resources, child))
}

pub(in crate::masked_wire_reference) fn quote() -> Result<Quote, Error> {
    let (_, resources, child) = native()?;
    Ok(Quote {
        dealer: add(&[
            child.combined,
            2 * PACKET_BYTES,
            GPU_BYTES,
            ALLOCATOR,
            WORKSPACE,
            size_of::<DealerControls<'_>>(),
        ])?,
        evaluator: add(&[
            resources.party_reservation_bytes,
            PACKET_BYTES,
            size_of::<EvaluatorControls<'_>>(),
        ])?,
        packet: PACKET_BYTES,
    })
}

/// Dealer-only output mask and role packets. The link owner sends each packet
/// once, on the same channel that staged the predecessor.
pub(in crate::masked_wire_reference) struct Issued<'b> {
    pub masks: DealerOutput<'b>,
    pub packets: [MaterialPacket<'b>; 2],
    pub binding: [u8; 32],
}

pub(in crate::masked_wire_reference) struct DealerOutput<'b> {
    masks: ChildMasks<'b>,
}

impl DealerOutput<'_> {
    pub(in crate::masked_wire_reference) fn word(&self) -> &u64 {
        &self.masks.values[0]
    }
}

pub(in crate::masked_wire_reference) fn issue<'b>(
    loan: InverseIndexLoan<'_>,
    next: InversePosition,
    mut lease: Lease<'b>,
) -> Result<Issued<'b>, Error> {
    if lease.bytes != quote()?.dealer {
        return Err(Error::Resource);
    }
    let budget = lease.budget;
    let (binding, word) = Binding::new(loan, next, budget, Principal::Dealer)?;
    if *word > mask(13) {
        return Err(Error::Context);
    }
    certify(entry, |_| {})?;
    let (profile, _, child) = native()?;
    let mut fill = |bytes: &mut [u8]| getrandom::fill(bytes).map_err(|_| Error::Randomness);
    let mut build = correction::prepare_validated(
        correction::ValidatedDescriptor::norm_inverse(),
        lease.split(child.combined)?,
    )?;
    let point = Zeroizing::new(0u64.wrapping_sub(*word) & mask(13));
    let keys = GpuKey::issue_with(profile, *point, |bytes| {
        fill(bytes).map_err(|_| gpu127::Error::Randomness)
    })
    .map_err(gpu_error)?;
    build.push_norm13_keypair(Norm13KeyLane { index: 0 }, &mut fill)?;
    let (masks, parties) = build.finish_norm13(
        Norm13IssueSeal {
            spec: SPEC,
            binding: binding.digest,
            select_context: binding.select(),
        },
        fill,
    )?;
    let encode = |role: u8, lease| {
        material_wire::packet_reserved(
            MAGIC,
            KIND,
            role,
            binding.digest,
            binding.issuance,
            BODY_BYTES,
            lease,
            |out| {
                let key = keys[usize::from(role)]
                    .material_with_reservation(GPU_BYTES, |_| {
                        budget.allocation().map_err(allocation_error)
                    })
                    .map_err(gpu_error)?;
                out.extend_from_slice(&key);
                parties[usize::from(role)].write_inverse_lane(out)
            },
        )
    };
    let packets = [
        encode(0, lease.split(PACKET_BYTES)?)?,
        encode(1, lease.split(PACKET_BYTES)?)?,
    ];
    Ok(Issued {
        masks: DealerOutput { masks },
        packets,
        binding: binding.digest,
    })
}

pub(in crate::masked_wire_reference) struct Evaluated<'b> {
    pub output: MaskedOutput<'b>,
    pub binding: [u8; 32],
}

pub(in crate::masked_wire_reference) fn evaluate<'b>(
    loan: InverseIndexLoan<'_>,
    next: InversePosition,
    role: u8,
    mut lease: Lease<'b>,
    read: impl FnOnce(&mut [u8]) -> Result<(), Error>,
    mut exchange: impl FnMut(&[&[u8]], &mut [u8]) -> Result<(), Error>,
) -> Result<Evaluated<'b>, Error> {
    if lease.bytes != quote()?.evaluator {
        return Err(Error::Resource);
    }
    if role > 1 {
        return Err(Error::Context);
    }
    let budget = lease.budget;
    let (binding, word) = Binding::new(loan, next, budget, Principal::Evaluator(role))?;
    let (profile, resources, child) = native()?;
    let mut scanner = lease.split(resources.party_reservation_bytes)?;
    let child_lease = scanner.split(child.party)?;
    let packet = MaterialPacket::read_reserved(lease.split(PACKET_BYTES)?, read)?;
    let bytes = material_wire::open(
        &packet,
        MAGIC,
        KIND,
        role,
        binding.digest,
        binding.issuance,
        BODY_BYTES,
    )?;
    let key = GpuKey::decode(profile, role, &bytes[..GPU_BYTES]).map_err(gpu_error)?;
    let digest = binding.digest;
    let mut table = Zeroizing::new(allocate(ENTRIES, budget)?);
    certify(entry, |value| table.push(value))?;
    let correction =
        Child::read_inverse_lane(IngressSeal(binding), role, &bytes[GPU_BYTES..], child_lease)?;
    drop(packet);
    let mut lanes = allocate(1, budget)?;
    lanes.push(LookupLane { key });
    let mut counts = Zeroizing::new(allocate(1, budget)?);
    counts.push(0);
    let mut party = PartyFor {
        role,
        spec: SPEC,
        binding: digest,
        state: Some(Execution {
            lanes,
            table,
            sums: zeros(1, budget)?,
            counts,
        }),
        correction,
        lease: scanner,
    };
    let first = party.begin(std::slice::from_ref(word))?;
    let mut incoming = Zeroizing::new([0; first_frame_bytes(SPEC)]);
    exchange(&[first.as_bytes()], &mut incoming[..resources.frame_bytes])?;
    drop(first);
    let StepFor::Frame(select) = party.advance(&incoming[..resources.frame_bytes])? else {
        return Err(Error::Context);
    };
    exchange(
        &[select.as_bytes()],
        &mut incoming[..resources.select_frame_bytes],
    )?;
    drop(select);
    let StepFor::Reconstructed(output) =
        party.advance(&incoming[..resources.select_frame_bytes])?
    else {
        return Err(Error::Context);
    };
    Ok(Evaluated {
        output,
        binding: digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_inverse_certifies_complete_table_and_rejects_wrong_entry() {
        let mut count = 0;
        certify(entry, |_| count += 1).unwrap();
        assert_eq!(count, ENTRIES);
        assert_eq!(entry(6153), 16_777_216);
        assert_eq!(
            certify(|index| entry(index) + u64::from(index == 8191), |_| {}),
            Err(Error::Context)
        );
    }
}
