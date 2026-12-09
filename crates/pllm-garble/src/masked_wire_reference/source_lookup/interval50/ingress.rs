//! Role-local Interval50 import and provisional paired evaluation.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::{
    IntervalMaskLoan, IntervalPosition, IntervalReadLoan, IntervalValueLoan, Position, Principal,
};
use crate::material_wire::{self, MaterialPacket};

const MAGIC: &[u8; 8] = b"PLLMIV01";
const KIND: u8 = 1;
const GPU_BYTES: usize = 744;
const CHILD_BYTES: usize = correction::CorrectionFor::<&Budget>::FRESH_LANE_BYTES;
const BODY_BYTES: usize = GPU_BYTES + 2 * CHILD_BYTES;
pub(in crate::masked_wire_reference) const PACKET_BYTES: usize =
    BODY_BYTES + material_wire::ENVELOPE_BYTES;

pub(in crate::masked_wire_reference) struct Binding {
    pair: [u8; 32],
    nonce: [u8; 32],
    outputs: [Context; 2],
}

impl Binding {
    pub(in crate::masked_wire_reference) fn new(
        position: Position,
        predecessor: [u8; 32],
        producer_issuance: [u8; 32],
        successor: IntervalPosition,
    ) -> Result<Self, Error> {
        let IntervalPosition {
            issuance,
            exponent_wire,
            multiplier_wire,
        } = successor;
        if issuance == producer_issuance || issuance == [0; 32] || exponent_wire == multiplier_wire
        {
            return Err(Error::Context);
        }
        // Predecessor includes plan, request, session, operation, row, ordered
        // use, source, producer issuance and the checked unsigned Q24 bound.
        let pair: [u8; 32] = Sha256::new()
            .chain_update(b"pllm.sigma.retained.unsigned-q24.interval50.v1\0")
            .chain_update(predecessor)
            .chain_update(issuance)
            .chain_update([13, 50])
            .chain_update(exponent_wire)
            .chain_update(multiplier_wire)
            .finalize()
            .into();
        let outputs = [exponent_wire, multiplier_wire].map(|output_wire| {
            let internal_wire = |purpose| {
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained.interval50.internal-wire.v1\0")
                    .chain_update(pair)
                    .chain_update(output_wire)
                    .chain_update([purpose])
                    .finalize()
                    .into()
            };
            Context {
                plan: position.plan,
                session: position.session,
                operation: position.consumer,
                input_wire: predecessor,
                output_wire,
                arithmetic_wire: internal_wire(0),
                correction_wire: internal_wire(1),
                select_wire: internal_wire(2),
                numeric_contract: pair,
                first_tensor_index: position.first_tensor_index,
            }
        });
        for context in outputs {
            context.validate(1)?;
        }
        Ok(Self {
            pair,
            nonce: issuance,
            outputs,
        })
    }

    pub(in crate::masked_wire_reference) fn coordinate_source(
        &self,
    ) -> ([u8; 32], [u8; 32], [[u8; 32]; 3]) {
        (
            self.pair,
            self.nonce,
            [
                self.outputs[0].input_wire,
                self.outputs[1].output_wire,
                self.outputs[0].output_wire,
            ],
        )
    }
}

fn table() -> [u8; 32] {
    use crate::masked_wire_reference::typed::layernorm4::table::intervals;
    let entries =
        intervals().map(|entry| [entry.start, entry.end, entry.exponent, entry.multiplier]);
    payload_identity(&entries)
}

type Counter<'b> = &'b Budget;

pub(in crate::masked_wire_reference) struct Quote {
    pub dealer: usize,
    pub evaluator: usize,
    pub combined: usize,
}

// Named overlap slots cover the local encoder/decoder and returned native
// owner. Native scan, correction, Select and frame workspace use the existing
// Interval50 quote; packet and key codec backing are separate.
#[allow(dead_code)]
struct EncodeControls<'b> {
    issued: Issued<Counter<'b>>,
    encoded_key: Zeroizing<Vec<u8>>,
    packets: [Option<MaterialPacket<'b>>; 2],
    returning: DealerMaterial<'b>,
}

#[allow(dead_code)]
struct DecodeControls<'b> {
    packet: MaterialPacket<'b>,
    key: GpuKey,
    seals: [IntervalIssueSeal; 2],
    children: [Option<correction::CorrectionFor<Counter<'b>>>; 2],
    select_words: Zeroizing<[u64; 5]>,
    correction_words: Zeroizing<[u64; 2]>,
    returning: EvaluatorMaterial<'b>,
}

const PEER_BYTES: usize = 2 * first_frame_bytes(spec(13));

#[allow(dead_code)] // Simultaneous role-local transition and peer I/O slots.
struct EvaluateControls<'b> {
    input: IntervalValueLoan<'b, 'b>,
    masked: Zeroizing<u64>,
    key: GpuKey,
    owner: EvaluatorMaterial<'b>,
    frames: [FrameFor<Counter<'b>>; 2],
    incoming: Zeroizing<[u8; PEER_BYTES]>,
    completion: [Zeroizing<[u8; 32]>; 2],
    result: Result<PendingValues<'b>, Error>,
}

pub(in crate::masked_wire_reference) fn quote() -> Result<Quote, Error> {
    let native = resources::<Counter<'_>>()?;
    let dealer = add(&[
        native.combined,
        2 * PACKET_BYTES,
        GPU_BYTES,
        ALLOCATOR,
        size_of::<EncodeControls<'_>>(),
    ])?;
    let evaluator = add(&[
        native.party,
        PACKET_BYTES,
        size_of::<DecodeControls<'_>>(),
        size_of::<EvaluateControls<'_>>(),
    ])?;
    let combined = add(&[dealer, mul(2, evaluator)?])?;
    if combined > MAX_ALLOCATION_BYTES {
        return Err(Error::Resource);
    }
    Ok(Quote {
        dealer,
        evaluator,
        combined,
    })
}

#[allow(dead_code)] // Retained for the owning continuation; no output access.
pub(in crate::masked_wire_reference) struct DealerMaterial<'b> {
    masks: [correction::CorrectionMasksFor<Counter<'b>>; 2],
    binding: Binding,
    _lease: LeaseFor<Counter<'b>>,
}

pub(in crate::masked_wire_reference) struct EvaluatorMaterial<'b> {
    key: GpuKey,
    children: [correction::CorrectionFor<Counter<'b>>; 2],
    binding: Binding,
    role: u8,
    owner: usize,
    scan_leases: [Option<LeaseFor<Counter<'b>>>; 2],
    _lease: LeaseFor<Counter<'b>>,
}

/// Both masked results, kept together and private until a future owning region.
#[allow(dead_code)]
pub(in crate::masked_wire_reference) struct PendingValues<'b> {
    bodies: [MaskedOutputFor<Counter<'b>>; 2],
    // Original masked S, moved from the row and used once by the scan.
    // Only the owning coordinate successor may use it again.
    energy: Option<Zeroizing<u64>>,
    binding: Binding,
    _role: u8,
    _lease: LeaseFor<Counter<'b>>,
}

impl DealerMaterial<'_> {
    pub(in crate::masked_wire_reference) fn pair(&self) -> [u8; 32] {
        self.binding.pair
    }

    pub(in crate::masked_wire_reference) fn binding(&self) -> &Binding {
        &self.binding
    }

    pub(in crate::masked_wire_reference) fn multiplier_mask(&self) -> &[u64] {
        &self.masks[1].values
    }

    pub(in crate::masked_wire_reference) fn into_exponent_mask(self) -> Zeroizing<u64> {
        Zeroizing::new(self.masks[0].values[0])
    }
}

impl PendingValues<'_> {
    pub(in crate::masked_wire_reference) fn pair(&self) -> [u8; 32] {
        self.binding.pair
    }

    pub(in crate::masked_wire_reference) fn binding(&self) -> &Binding {
        &self.binding
    }

    pub(in crate::masked_wire_reference) fn take_coordinate_operands(
        &mut self,
    ) -> Result<(Zeroizing<u64>, &[u64]), Error> {
        let energy = self.energy.take().ok_or(Error::Consumed)?;
        Ok((energy, self.bodies[1].values()))
    }

    pub(in crate::masked_wire_reference) fn into_exponent_word(self) -> Zeroizing<u64> {
        Zeroizing::new(self.bodies[0].values()[0])
    }
}

impl<'b> EvaluatorMaterial<'b> {
    pub(in crate::masked_wire_reference) fn evaluate(
        self,
        input: IntervalValueLoan<'_, '_>,
        mut exchange: impl FnMut(&[&[u8]], &mut [u8]) -> Result<(), Error>,
    ) -> Result<PendingValues<'b>, Error> {
        let Self {
            key,
            mut children,
            binding,
            role,
            owner,
            mut scan_leases,
            _lease,
        } = self;
        let masked =
            input.take_masked(binding.outputs[0].input_wire, _lease.budget, role, owner)?;
        let allowance = gpu127::interval50::resources().map_err(gpu_error)?.work;
        let bindings = seals(binding.outputs, table(), binding.nonce).map(|seal| seal.binding);
        let frames = begin_children(
            &key,
            *masked,
            allowance,
            role,
            bindings,
            &mut scan_leases,
            &mut children,
        )?;
        drop(key);
        let mut incoming = Zeroizing::new([0; PEER_BYTES]);
        let [StepFor::Frame(exponent), StepFor::Frame(multiplier)] =
            exchange_children(&mut children, frames, &mut incoming[..], &mut exchange)?
        else {
            return Err(Error::Context);
        };
        let [StepFor::Reconstructed(exponent), StepFor::Reconstructed(multiplier)] =
            exchange_children(
                &mut children,
                [exponent, multiplier],
                &mut incoming[..],
                &mut exchange,
            )?
        else {
            return Err(Error::Context);
        };
        // Only the authenticated evaluator peer receives this confirmation.
        // It proves both ordered native outputs were computed and agree.
        let completion = |sender| {
            let digest: [u8; 32] = Sha256::new()
                .chain_update(b"pllm.sigma.retained.interval50.peer-completion.v1\0")
                .chain_update(binding.pair)
                .chain_update([sender])
                .chain_update(exponent.values()[0].to_le_bytes())
                .chain_update(multiplier.values()[0].to_le_bytes())
                .finalize()
                .into();
            Zeroizing::new(digest)
        };
        let outgoing = completion(role);
        let expected = completion(role ^ 1);
        let received = &mut incoming[..outgoing.len()];
        exchange(&[&outgoing[..]], received)?;
        if received != &expected[..] {
            return Err(Error::Context);
        }
        Ok(PendingValues {
            bodies: [exponent, multiplier],
            energy: Some(masked),
            binding,
            _role: role,
            _lease,
        })
    }
}

fn exchange_children<'b>(
    children: &mut [correction::CorrectionFor<Counter<'b>>; 2],
    frames: [FrameFor<Counter<'b>>; 2],
    incoming: &mut [u8],
    exchange: &mut impl FnMut(&[&[u8]], &mut [u8]) -> Result<(), Error>,
) -> Result<[StepFor<Counter<'b>>; 2], Error> {
    let [exponent, multiplier] = frames.each_ref().map(FrameFor::as_bytes);
    let peer = incoming
        .get_mut(..exponent.len() + multiplier.len())
        .ok_or(Error::Resource)?;
    exchange(&[exponent, multiplier], peer)?;
    let (exponent, multiplier) = peer.split_at(exponent.len());
    advance_children(children, [exponent, multiplier])
}

#[cfg(test)]
impl PendingValues<'_> {
    pub(in crate::masked_wire_reference) fn oracle_words(&self) -> [u64; 2] {
        self.bodies.each_ref().map(|body| body.values()[0])
    }
}

#[cfg(test)]
impl DealerMaterial<'_> {
    pub(in crate::masked_wire_reference) fn oracle_masks(&self) -> [u64; 2] {
        self.masks.each_ref().map(|body| body.values[0])
    }
}

pub(in crate::masked_wire_reference) fn issue<'b>(
    input: IntervalMaskLoan<'_>,
    binding: Binding,
    mut reservation: LeaseFor<Counter<'b>>,
) -> Result<(DealerMaterial<'b>, [MaterialPacket<'b>; 2]), Error> {
    if !input.admission().admits(
        binding.outputs[0].input_wire,
        reservation.budget,
        Principal::Dealer,
    ) {
        return Err(Error::Context);
    }
    if reservation.bytes != quote()?.dealer {
        return Err(Error::Resource);
    }
    let native = resources::<Counter<'_>>()?;
    let packet_leases = [
        reservation.split(PACKET_BYTES)?,
        reservation.split(PACKET_BYTES)?,
    ];
    let children = [
        reservation.split(native.child[0].combined)?,
        reservation.split(native.child[1].combined)?,
    ];
    let retained = reservation.split(size_of::<DealerMaterial<'_>>())?;
    let Issued {
        keys: [k0, k1],
        masks,
        parties: [left, right],
        ..
    } = issue_material(
        input.mask(),
        binding.outputs,
        table(),
        children,
        Some(binding.nonce),
        &mut |bytes| getrandom::fill(bytes).map_err(|_| Error::Randomness),
    )?;
    let [left_lease, right_lease] = packet_leases;
    let encode =
        |role, key: &GpuKey, children: &[correction::CorrectionFor<Counter<'b>>; 2], lease| {
            material_wire::packet_reserved(
                MAGIC,
                KIND,
                role,
                binding.pair,
                binding.nonce,
                BODY_BYTES,
                lease,
                |out| {
                    let key = key
                        .material_with_reservation(GPU_BYTES, |_| {
                            reservation
                                .budget
                                .allocation()
                                .map_err(|_| gpu127::Error::Allocation)
                        })
                        .map_err(gpu_error)?;
                    out.extend_from_slice(&key);
                    children[0].write_interval_lane(out)?;
                    children[1].write_interval_lane(out)?;
                    Ok(())
                },
            )
        };
    let packets = [
        encode(0, &k0, &left, left_lease)?,
        encode(1, &k1, &right, right_lease)?,
    ];
    Ok((
        DealerMaterial {
            masks,
            binding,
            _lease: retained,
        },
        packets,
    ))
}

/// Called only after retiring the authenticated local ingress slot. The caller
/// obtains `binding` from its own predecessor and schedule, never the packet.
pub(in crate::masked_wire_reference) fn read<'b>(
    admission: IntervalReadLoan<'_>,
    binding: Binding,
    mut reservation: LeaseFor<Counter<'b>>,
    read_exact: impl FnOnce(&mut [u8]) -> Result<(), Error>,
) -> Result<EvaluatorMaterial<'b>, Error> {
    let role = admission.role().ok_or(Error::Context)?;
    let owner = admission.input_owner().ok_or(Error::Context)?;
    if role > 1
        || !admission.admits(
            binding.outputs[0].input_wire,
            reservation.budget,
            Principal::Evaluator(role),
        )
    {
        return Err(Error::Context);
    }
    if reservation.bytes != quote()?.evaluator {
        return Err(Error::Resource);
    }
    let native = resources::<Counter<'_>>()?;
    let mut retained =
        reservation.split(add(&[native.party, size_of::<EvaluateControls<'_>>()])?)?;
    let left = retained.split(native.child[0].party)?;
    let right = retained.split(native.child[1].party)?;
    let scan_leases = [
        Some(retained.split(native.scan_bytes[0])?),
        Some(retained.split(native.scan_bytes[1])?),
    ];
    let packet = MaterialPacket::read_reserved(reservation.split(PACKET_BYTES)?, read_exact)?;
    let bytes = material_wire::open(
        &packet,
        MAGIC,
        KIND,
        role,
        binding.pair,
        binding.nonce,
        BODY_BYTES,
    )?;
    let profile = Profile::new(50).map_err(gpu_error)?;
    let key = GpuKey::decode(profile, role, &bytes[..GPU_BYTES]).map_err(gpu_error)?;
    let [exponent, multiplier] = seals(binding.outputs, table(), binding.nonce);
    let children = [
        correction::CorrectionFor::read_interval_lane(
            exponent,
            role,
            &bytes[GPU_BYTES..GPU_BYTES + CHILD_BYTES],
            left,
        )?,
        correction::CorrectionFor::read_interval_lane(
            multiplier,
            role,
            &bytes[GPU_BYTES + CHILD_BYTES..],
            right,
        )?,
    ];
    Ok(EvaluatorMaterial {
        key,
        children,
        binding,
        role,
        owner,
        scan_leases,
        _lease: retained,
    })
}
