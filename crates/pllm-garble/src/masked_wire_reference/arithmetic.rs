//! D16/D17 bounded CPU masked-wire TR, GapARS and DReLU.
//!
//! Distinct approved GPU-derived DPF / full-output-ring mask profile, NOT the
//! leaking pinned CPU implementation or the existing Q12 gated-block profile.
//! A local research dealer issues two separate party-local owners. Each owns
//! only its own key/constants. Frames bind public context, input, role and phase;
//! they are NOT authenticated, replay-persistent or malicious-output verified.
//! GapARS requires the caller's unwrapped input in [-2^(n-2), 2^(n-2)); this
//! owner does not reconstruct or prove that private range. Caller input masks
//! must be fresh; only output masks are freshly sampled here.

use super::{mask, rescale};
pub use crate::shared_allocation::{Budget, Error};
use crate::{
    compact_dpf::gpu127::{self, GpuKey, Profile},
    shared_allocation::{
        allocate, AllocationContext, LeaseFor, OwnedBudgetContext, MAX_ALLOCATION_BYTES,
    },
};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use zeroize::Zeroizing;

pub const DOMAIN: &str = "pllm.sigma.gpu127-full-ring-masks.v1";
pub const MAX_LANES: usize = super::MAX_LANES;
const MAGIC: &[u8; 8] = b"PLLMSA01";
const HEADER: usize = 8 + 32 + 32 + 1 + 1 + 2;
pub(super) const SCALAR_FRAME_BYTES: usize = HEADER + size_of::<u64>();
const ALLOCATOR: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Exact unsigned floor, reduced to the n-shift output ring. Signed floor
    /// has the same reduced-ring representation.
    Tr { shift: u8 },
    /// Exact signed floor in the original ring, conditional on the quarter-ring
    /// public promise above. No saturation or runtime range disclosure.
    GapArs { shift: u8 },
    /// Same signed floor and quarter-ring promise, with a full-width output
    /// mask in a larger ring. The masked input itself stays in the input ring.
    GapArsWide { shift: u8, output_bits: u8 },
    /// One-bit XOR-masked [signed input >= 0], including zero.
    Drelu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub bits: u8,
    pub lanes: usize,
    pub gate: Gate,
}
impl Spec {
    fn geometry(self) -> Result<(Profile, u8, usize), Error> {
        if !(3..=64).contains(&self.bits) || !(1..=MAX_LANES).contains(&self.lanes) {
            return Err(Error::Domain);
        }
        let (comparison, output, frames) = match self.gate {
            Gate::Tr { shift } if shift > 0 && shift < self.bits => (shift, self.bits - shift, 2),
            Gate::GapArs { shift } if shift > 0 && shift < self.bits - 1 => (shift, self.bits, 2),
            Gate::GapArsWide { shift, output_bits }
                if shift > 0
                    && shift < self.bits - 1
                    && (self.bits + 1..=64).contains(&output_bits) =>
            {
                (shift, output_bits, 2)
            }
            Gate::Drelu => (self.bits - 1, 1, 1),
            _ => return Err(Error::Domain),
        };
        // Public zero-extension, not truncation: GPU-derived DPF supports >=8
        // bits. Short low-bit comparisons retain their exact threshold/query.
        let profile = Profile::new(comparison.max(8)).map_err(primitive)?;
        Ok((profile, output, frames))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub plan: [u8; 32],
    pub session: [u8; 32],
    pub operation: [u8; 32],
    pub input_wire: [u8; 32],
    pub output_wire: [u8; 32],
    pub first_tensor_index: u64,
}
impl Context {
    fn validate(self, lanes: usize) -> Result<(), Error> {
        if self.input_wire == self.output_wire {
            return Err(Error::Context);
        }
        self.first_tensor_index
            .checked_add(lanes as u64)
            .ok_or(Error::Resource)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resources {
    pub output_bits: u8,
    pub comparison_bits: u8,
    pub logical_key_bits_per_party: usize,
    /// Exact RNG byte requests, including nonce, key roots, full output masks
    /// and arithmetic/Boolean correlation splits. Not an entropy/security claim.
    pub random_bytes: usize,
    pub output_mask_entropy_bits: usize,
    pub paired_issue_aes_blocks: usize,
    pub evaluation_aes_blocks_per_party: usize,
    pub frames_per_party: usize,
    pub frame_bytes: usize,
    pub total_peer_frame_bytes: usize,
    /// Resident lane backing, NOT delivery bytes. See `material::resources` for
    /// consuming process-local delivery; logical key bits are NOT wire bytes.
    pub party_material_payload_bytes: usize,
    pub borrowed_input_mask_bytes: usize,
    pub borrowed_masked_input_bytes: usize,
    pub dealer_reservation_bytes: usize,
    pub party_reservation_bytes: usize,
    pub combined_reservation_bytes: usize,
}

#[cfg(test)]
fn frame_charge(spec: Spec) -> usize {
    frame_charge_for::<&Budget>(spec)
}
fn frame_charge_for<C: AllocationContext>(spec: Spec) -> usize {
    HEADER + 8 * spec.lanes + size_of::<FrameFor<C>>() + ALLOCATOR
}
#[cfg(test)]
fn output_charge(spec: Spec) -> usize {
    output_charge_for::<&Budget>(spec)
}
fn output_charge_for<C: AllocationContext>(spec: Spec) -> usize {
    8 * spec.lanes + size_of::<MaskedOutputFor<C>>() + ALLOCATOR
}

/// Public-only checked admission, before allocation or randomness. Prices fixed
/// inline DPF keys, all lane vectors, retained frames and output owners, masks,
/// and a 16 KiB logical stack/AES allowance. Not an allocator/RSS guarantee.
pub fn resources(spec: Spec) -> Result<Resources, Error> {
    resources_for_context::<&Budget>(spec)
}

pub(crate) fn resources_for_context<C: AllocationContext>(spec: Spec) -> Result<Resources, Error> {
    let (profile, output_bits, frames) = spec.geometry()?;
    let key = profile.resources();
    let constants = match spec.gate {
        Gate::Tr { .. } => 2 * usize::from(output_bits),
        Gate::GapArs { .. } | Gate::GapArsWide { .. } => 3 * usize::from(output_bits),
        Gate::Drelu => 1,
    };
    let per_lane_random = match spec.gate {
        Gate::Tr { .. } => 64,
        Gate::GapArs { .. } | Gate::GapArsWide { .. } => 72,
        Gate::Drelu => 48,
    };
    let material = spec.lanes * size_of::<Lane>();
    let party = size_of::<PartyFor<C>>()
        + material
        + 24 * spec.lanes
        + 3 * ALLOCATOR
        + frames * frame_charge_for::<C>(spec)
        + output_charge_for::<C>(spec)
        + (8 << 10);
    let dealer =
        size_of::<OutputMasksFor<C>>() + 16 * spec.lanes + ALLOCATOR + C::TRANSIENT_LINK_BYTES;
    let combined = 2 * party + dealer;
    if combined > MAX_ALLOCATION_BYTES {
        return Err(Error::Resource);
    }
    Ok(Resources {
        output_bits,
        comparison_bits: profile.bits(),
        logical_key_bits_per_party: spec.lanes * (key.logical_key_bits + constants),
        random_bytes: 32 + per_lane_random * spec.lanes,
        output_mask_entropy_bits: usize::from(output_bits) * spec.lanes,
        paired_issue_aes_blocks: key.paired_issue_aes_blocks * spec.lanes,
        evaluation_aes_blocks_per_party: key.point_or_less_aes_blocks * spec.lanes,
        frames_per_party: frames,
        frame_bytes: HEADER + 8 * spec.lanes,
        total_peer_frame_bytes: 2 * frames * (HEADER + 8 * spec.lanes),
        party_material_payload_bytes: material,
        borrowed_input_mask_bytes: 8 * spec.lanes,
        borrowed_masked_input_bytes: 16 * spec.lanes,
        dealer_reservation_bytes: dealer,
        party_reservation_bytes: party,
        combined_reservation_bytes: combined,
    })
}

fn primitive(error: gpu127::Error) -> Error {
    match error {
        gpu127::Error::Domain | gpu127::Error::Encoding => Error::Domain,
        gpu127::Error::Resource => Error::Resource,
        gpu127::Error::Allocation => Error::Allocation,
        gpu127::Error::Randomness => Error::Randomness,
    }
}
fn zeros(len: usize, budget: &Budget) -> Result<Zeroizing<Vec<u64>>, Error> {
    let mut v = allocate(len, budget)?;
    v.resize(len, 0);
    Ok(Zeroizing::new(v))
}
fn draw(bits: u8, fill: &mut impl FnMut(&mut [u8]) -> Result<(), Error>) -> Result<u64, Error> {
    let mut bytes = Zeroizing::new([0; 8]);
    fill(&mut *bytes)?;
    Ok(u64::from_le_bytes(*bytes) & mask(bits))
}
pub(super) fn split(
    value: u64,
    bits: u8,
    fill: &mut impl FnMut(&mut [u8]) -> Result<(), Error>,
) -> Result<[u64; 2], Error> {
    // Keep the correlation erased even when the split's RNG draw fails.
    let value = Zeroizing::new(value);
    let left = Zeroizing::new(draw(bits, fill)?);
    Ok([*left, value.wrapping_sub(*left) & mask(bits)])
}

struct Lane {
    key: GpuKey,
    constants: Zeroizing<[u64; 3]>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Fresh,
    Carry,
    Output,
}
struct Execution {
    lanes: Vec<Lane>,
    input: Zeroizing<Vec<u64>>,
    local: Zeroizing<Vec<u64>>,
    input_digest: [u8; 32],
    phase: Phase,
}

// Opaque moved carry result. No raw/share accessor or public issuer.
pub(super) struct TerminalLocalFor<C: AllocationContext> {
    values: Zeroizing<Vec<u64>>,
    role: u8,
    binding: [u8; 32],
    _lease: LeaseFor<C>,
}
impl<C: AllocationContext> TerminalLocalFor<C> {
    // Actual one-party share, lent only by the closed both-ready parent.
    pub(super) fn share_values(&self) -> &[u64] {
        &self.values
    }
    pub(super) fn add_beta(
        &mut self,
        material: &mut super::typed::gapars_terminal::MaterialFor<C>,
        beta: &super::typed::CommonMaskedFor<C, super::typed::Ring>,
    ) -> Result<(), Error> {
        material.apply(self.role, self.binding, beta, &mut self.values)
    }

    #[cfg(test)]
    pub(super) fn test_values(&self) -> &[u64] {
        &self.values
    }
}

pub(super) fn terminal_move_bytes<C: AllocationContext>() -> usize {
    2 * size_of::<Execution>()
        + 2 * size_of::<PartyFor<C>>()
        + 2 * size_of::<Option<Execution>>()
        + 2 * size_of::<TerminalLocalFor<C>>()
}

/// No Clone/Debug/clear-mask getters. One party's material only. Failed calls
/// consume it; enclosing orchestration must also retire the other party.
pub type Party<'a> = PartyFor<&'a Budget>;
pub type OwnedParty = PartyFor<OwnedBudgetContext>;
pub struct PartyFor<C: AllocationContext> {
    id: u8,
    spec: Spec,
    binding: [u8; 32],
    state: Option<Execution>,
    lease: LeaseFor<C>,
}
pub type OutputMasks<'a> = OutputMasksFor<&'a Budget>;
pub struct OutputMasksFor<C: AllocationContext> {
    values: Zeroizing<Vec<u64>>,
    _lease: LeaseFor<C>,
}
impl<C: AllocationContext> OutputMasksFor<C> {
    /// Trusted dealer/composition boundary only. Never supplied to an evaluator.
    pub fn values(&self) -> &[u64] {
        &self.values
    }
}
pub type Frame<'a> = FrameFor<&'a Budget>;
pub struct FrameFor<C: AllocationContext> {
    bytes: Zeroizing<Vec<u8>>,
    _lease: LeaseFor<C>,
}
impl<C: AllocationContext> FrameFor<C> {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}
pub type MaskedOutput<'a> = MaskedOutputFor<&'a Budget>;
pub struct MaskedOutputFor<C: AllocationContext> {
    values: Zeroizing<Vec<u64>>,
    _lease: LeaseFor<C>,
}
impl<C: AllocationContext> MaskedOutputFor<C> {
    /// Common output + full-ring mask, or DReLU XOR its independent bit mask.
    pub fn values(&self) -> &[u64] {
        &self.values
    }
}
pub type Step<'a> = StepFor<&'a Budget>;
pub enum StepFor<C: AllocationContext> {
    Frame(FrameFor<C>),
    Output(MaskedOutputFor<C>),
}

pub fn issue<'a>(
    spec: Spec,
    context: Context,
    input_masks: &[u64],
    budget: &'a Budget,
) -> Result<(OutputMasks<'a>, [Party<'a>; 2]), Error> {
    issue_with(spec, context, input_masks, budget, |bytes| {
        getrandom::fill(bytes).map_err(|_| Error::Randomness)
    })
}

pub(super) fn issue_with<'a>(
    spec: Spec,
    context: Context,
    input_masks: &[u64],
    budget: &'a Budget,
    fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
) -> Result<(OutputMasks<'a>, [Party<'a>; 2]), Error> {
    let cost = resources(spec)?;
    context.validate(spec.lanes)?;
    if input_masks.len() != spec.lanes || input_masks.iter().any(|v| v & !mask(spec.bits) != 0) {
        return Err(Error::Domain);
    }
    let reservation = budget.reserve(cost.combined_reservation_bytes)?;
    issue_reserved_with(spec, context, input_masks, reservation, fill)
}

/// Consume an exact slice of aggregate admission; never refund and reacquire.
pub(crate) fn issue_reserved_with<C: AllocationContext>(
    spec: Spec,
    context: Context,
    input_masks: &[u64],
    reservation: LeaseFor<C>,
    fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
) -> Result<(OutputMasksFor<C>, [PartyFor<C>; 2]), Error> {
    issue_reserved_with_nonce(spec, context, input_masks, reservation, None, fill)
}

fn issue_reserved_with_nonce<C: AllocationContext>(
    spec: Spec,
    context: Context,
    input_masks: &[u64],
    mut reservation: LeaseFor<C>,
    nonce: Option<[u8; 32]>,
    mut fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
) -> Result<(OutputMasksFor<C>, [PartyFor<C>; 2]), Error> {
    let cost = resources_for_context::<C>(spec)?;
    context.validate(spec.lanes)?;
    if input_masks.len() != spec.lanes || input_masks.iter().any(|v| v & !mask(spec.bits) != 0) {
        return Err(Error::Domain);
    }
    if reservation.bytes != cost.combined_reservation_bytes {
        return Err(Error::Resource);
    }
    let allocation = reservation.budget.share();
    let budget = allocation.budget();
    // Declare every lease before secret owners: failure unwinding must erase
    // material before returning any of its capacity to the shared budget.
    // Split errors also occur before allocation or randomness.
    let a = reservation.split(cost.party_reservation_bytes)?;
    let b = reservation.split(cost.party_reservation_bytes)?;
    let mut masks = zeros(spec.lanes, budget)?;
    let new_execution = || -> Result<Execution, Error> {
        Ok(Execution {
            lanes: allocate(spec.lanes, budget)?,
            input: zeros(spec.lanes, budget)?,
            local: zeros(spec.lanes, budget)?,
            input_digest: [0; 32],
            phase: Phase::Fresh,
        })
    };
    let mut left = new_execution()?;
    let mut right = new_execution()?;
    let nonce = match nonce {
        Some(nonce) => nonce,
        None => {
            let mut nonce = [0; 32];
            fill(&mut nonce)?;
            nonce
        }
    };
    let binding = binding(spec, context, nonce);
    let (profile, output_bits, _) = spec.geometry()?;
    for (index, &rin) in input_masks.iter().enumerate() {
        let rin = Zeroizing::new(rin);
        // D17: always sample the COMPLETE output ring, never a one-bit mask
        // for a multi-bit reconstructed arithmetic result.
        let rout = Zeroizing::new(draw(output_bits, &mut fill)?);
        masks[index] = *rout;
        let (point, constants) = match spec.gate {
            Gate::Tr { shift } | Gate::GapArs { shift } | Gate::GapArsWide { shift, .. } => {
                let gap = !matches!(spec.gate, Gate::Tr { .. });
                let boolean = Zeroizing::new(draw(1, &mut fill)?);
                let carry = Zeroizing::new(split(*boolean, output_bits, &mut fill)?);
                let wrap = Zeroizing::new(if gap {
                    split(
                        (*rin >> (spec.bits - 1)) << (spec.bits - shift),
                        output_bits,
                        &mut fill,
                    )?
                } else {
                    [0; 2]
                });
                let correction = Zeroizing::new(split(
                    rout.wrapping_sub(*rin >> shift).wrapping_sub(if gap {
                        1 << (spec.bits - shift - 2)
                    } else {
                        0
                    }),
                    output_bits,
                    &mut fill,
                )?);
                (
                    *rin & mask(shift),
                    Zeroizing::new([
                        [carry[0], wrap[0], correction[0]],
                        [carry[1], wrap[1], correction[1]],
                    ]),
                )
            }
            Gate::Drelu => {
                let neg = Zeroizing::new(0u64.wrapping_sub(*rin) & mask(spec.bits));
                let value = Zeroizing::new(*rout ^ (*neg >> (spec.bits - 1)) ^ 1);
                let shares = Zeroizing::new(split(*value, 1, &mut fill)?);
                (
                    *neg & mask(spec.bits - 1),
                    Zeroizing::new([[shares[0], 0, 0], [shares[1], 0, 0]]),
                )
            }
        };
        let point = Zeroizing::new(point);
        let [a, b] = GpuKey::issue_with(profile, *point, |bytes| {
            fill(bytes).map_err(|_| gpu127::Error::Randomness)
        })
        .map_err(primitive)?;
        left.lanes.push(Lane {
            key: a,
            constants: Zeroizing::new(constants[0]),
        });
        right.lanes.push(Lane {
            key: b,
            constants: Zeroizing::new(constants[1]),
        });
    }
    Ok((
        OutputMasksFor {
            values: masks,
            _lease: reservation,
        },
        [
            PartyFor {
                id: 0,
                spec,
                binding,
                state: Some(left),
                lease: a,
            },
            PartyFor {
                id: 1,
                spec,
                binding,
                state: Some(right),
                lease: b,
            },
        ],
    ))
}

fn binding(spec: Spec, context: Context, nonce: [u8; 32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(DOMAIN.as_bytes());
    hash.update(Profile::DOMAIN.as_bytes());
    hash.update([spec.bits]);
    hash.update((spec.lanes as u64).to_le_bytes());
    hash.update(match spec.gate {
        Gate::Tr { shift } => [0, shift],
        Gate::GapArs { shift } => [1, shift],
        Gate::Drelu => [2, 0],
        Gate::GapArsWide { shift, .. } => [3, shift],
    });
    if let Gate::GapArsWide { output_bits, .. } = spec.gate {
        hash.update([output_bits]);
    }
    for part in [
        context.plan,
        context.session,
        context.operation,
        context.input_wire,
        context.output_wire,
        nonce,
    ] {
        hash.update(part);
    }
    hash.update(context.first_tensor_index.to_le_bytes());
    hash.finalize().into()
}

impl<C: AllocationContext> PartyFor<C> {
    pub(super) fn terminal_identity(&self) -> Result<(u8, [u8; 32]), Error> {
        if self.spec
            != (Spec {
                bits: 50,
                lanes: 4,
                gate: Gate::GapArs { shift: 12 },
            })
        {
            return Err(Error::Domain);
        }
        Ok((self.id, self.binding))
    }

    pub(super) fn finish_terminal_carry(
        mut self,
        peer: &[u8],
    ) -> Result<TerminalLocalFor<C>, Error> {
        self.terminal_identity()?;
        let mut state = self.state.take().ok_or(Error::Consumed)?;
        if state.phase != Phase::Carry {
            return Err(Error::Context);
        }
        self.validate_peer(&state, peer)?;
        self.finish_carry(&mut state, peer)?;
        Ok(TerminalLocalFor {
            values: state.local,
            role: self.id,
            binding: self.binding,
            _lease: self.lease,
        })
    }

    fn finish_carry(&self, state: &mut Execution, peer: &[u8]) -> Result<(), Error> {
        let (shift, gap, output_bits) = match self.spec.gate {
            Gate::Tr { shift } => (shift, false, self.spec.bits - shift),
            Gate::GapArs { shift } => (shift, true, self.spec.bits),
            Gate::GapArsWide { shift, output_bits } => (shift, true, output_bits),
            Gate::Drelu => return Err(Error::Domain),
        };
        for (index, word) in peer[HEADER..].chunks_exact(8).enumerate() {
            let opened = state.local[index] ^ u64::from_le_bytes(word.try_into().unwrap());
            state.local[index] = rescale::finish(
                self.id,
                state.input[index],
                self.spec.bits,
                shift,
                gap,
                output_bits,
                &state.lanes[index].constants,
                opened,
            );
        }
        Ok(())
    }

    pub fn cancel(&mut self) {
        self.state = None;
    }

    pub fn begin(&mut self, masked: &[u64]) -> Result<FrameFor<C>, Error> {
        let mut state = self.state.take().ok_or(Error::Consumed)?;
        if state.phase != Phase::Fresh
            || masked.len() != self.spec.lanes
            || masked.iter().any(|v| v & !mask(self.spec.bits) != 0)
        {
            return Err(Error::Domain);
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm.sigma.masked-arithmetic-input.v1");
        for (index, (&input, lane)) in masked.iter().zip(&state.lanes).enumerate() {
            state.input[index] = input;
            hash.update(input.to_le_bytes());
            state.local[index] = match self.spec.gate {
                Gate::Tr { shift } | Gate::GapArs { shift } | Gate::GapArsWide { shift, .. } => {
                    let adjusted = rescale::adjusted(
                        input,
                        self.spec.bits,
                        !matches!(self.spec.gate, Gate::Tr { .. }),
                    );
                    u64::from(lane.key.less(adjusted & mask(shift)).map_err(primitive)?)
                        ^ (lane.constants[0] & 1)
                }
                Gate::Drelu => {
                    (u64::from(self.id) * (input >> (self.spec.bits - 1)))
                        ^ u64::from(
                            lane.key
                                .less(mask(self.spec.bits - 1) - (input & mask(self.spec.bits - 1)))
                                .map_err(primitive)?,
                        )
                        ^ lane.constants[0]
                }
            };
        }
        state.input_digest = hash.finalize().into();
        state.phase = if self.spec.gate == Gate::Drelu {
            Phase::Output
        } else {
            Phase::Carry
        };
        let frame = self.frame(&state)?;
        self.state = Some(state);
        Ok(frame)
    }

    pub fn advance(&mut self, peer: &[u8]) -> Result<StepFor<C>, Error> {
        let mut state = self.state.take().ok_or(Error::Consumed)?;
        self.validate_peer(&state, peer)?;
        if state.phase == Phase::Carry {
            self.finish_carry(&mut state, peer)?;
            state.phase = Phase::Output;
            let frame = self.frame(&state)?;
            self.state = Some(state);
            Ok(StepFor::Frame(frame))
        } else {
            let output_bits = self.spec.geometry()?.1;
            for (index, word) in peer[HEADER..].chunks_exact(8).enumerate() {
                let other = u64::from_le_bytes(word.try_into().unwrap());
                state.local[index] = if self.spec.gate == Gate::Drelu {
                    state.local[index] ^ other
                } else {
                    state.local[index].wrapping_add(other) & mask(output_bits)
                };
            }
            let lease = self.lease.split(output_charge_for::<C>(self.spec))?;
            Ok(StepFor::Output(MaskedOutputFor {
                values: state.local,
                _lease: lease,
            }))
        }
    }

    fn frame(&mut self, state: &Execution) -> Result<FrameFor<C>, Error> {
        let mut bytes = Zeroizing::new(allocate(
            HEADER + 8 * self.spec.lanes,
            self.lease.budget.budget(),
        )?);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&self.binding);
        bytes.extend_from_slice(&state.input_digest);
        bytes.extend_from_slice(&[self.id, if state.phase == Phase::Carry { 0 } else { 1 }]);
        bytes.extend_from_slice(&(self.spec.lanes as u16).to_le_bytes());
        for value in &*state.local {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let lease = self.lease.split(frame_charge_for::<C>(self.spec))?;
        Ok(FrameFor {
            bytes,
            _lease: lease,
        })
    }

    fn validate_peer(&self, state: &Execution, peer: &[u8]) -> Result<(), Error> {
        if state.phase == Phase::Fresh {
            return Err(Error::Context);
        }
        if peer.len() != HEADER + 8 * self.spec.lanes
            || &peer[..8] != MAGIC
            || peer[8..40] != self.binding
            || peer[40..72] != state.input_digest
            || peer[72] != 1 - self.id
            || peer[73] != if state.phase == Phase::Carry { 0 } else { 1 }
            || peer[74..76] != (self.spec.lanes as u16).to_le_bytes()
        {
            return Err(Error::Context);
        }
        let bits = if state.phase == Phase::Carry {
            1
        } else {
            self.spec.geometry()?.1
        };
        if peer[HEADER..]
            .chunks_exact(8)
            .any(|word| u64::from_le_bytes(word.try_into().unwrap()) & !mask(bits) != 0)
        {
            return Err(Error::Domain);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

pub mod material;
