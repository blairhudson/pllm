//! Generated-only carry for the pinned BumbleBee coefficient-phase profile.
//! Starts after role-local CRT and divmod; uses the in-memory reference issuer.
use crate::boolean::shared_codec::{GateRecipe, PublicSchedule, ScheduleRecorder};
use crate::shared_circuit::{
    build_schedule, check_schedule_limits, issue_widths, Party, Progress, Resources, RoleMaterial,
    MAX_WIRES,
};
use crate::shared_rescale_reference::{Context, Error};
use sha2::{Digest, Sha256};

const Q: u128 = 68_719_230_977 * 68_719_403_009;
const T: u64 = 1_073_692_673;
const LIMB_BITS: usize = 36;
const RADIX: u64 = 1 << LIMB_BITS;
// Sum widths include the carry bits, which are zero in each local input.
pub(crate) const WIDTHS: [usize; 3] = [LIMB_BITS + 1, LIMB_BITS + 1, 31];
pub(crate) const OUTPUT_BITS: usize = 64;
pub(crate) const OUTPUTS: usize = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CoefficientCarryRole {
    Client,
    Provider,
}

impl CoefficientCarryRole {
    // Physical client (sharing role 0) evaluates. Physical provider (sharing
    // role 1) garbles and receives the output mask. Yao uses reversed IDs.
    pub(crate) fn circuit_id(self) -> u8 {
        match self {
            Self::Client => 1,
            Self::Provider => 0,
        }
    }
}

/// Opaque move-only, in-memory role handoff, with no serialization API.
pub struct CoefficientCarryMaterial(pub(crate) RoleMaterial);

pub struct CoefficientCarryParty {
    pub(crate) role: CoefficientCarryRole,
    pub(crate) party: Party,
}

pub(crate) fn recipient(context: Context, role: CoefficientCarryRole) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"pllm.shared_coefficient_carry.recipient.v1\0");
    hash.update(context.plan);
    hash.update(context.session);
    hash.update(context.operation);
    hash.update(context.first_tensor_index.to_le_bytes());
    hash.update([role.circuit_id()]);
    hash.finalize().into()
}

/// Issue one coefficient's material in physical [client, provider] order.
/// `Resources` retains shared-circuit [sender, receiver] ([provider, client])
/// order. Context and recipient authentication belong to the caller.
pub fn issue_generated_coefficient_carry(
    context: Context,
) -> Result<([CoefficientCarryMaterial; 2], Resources), Error> {
    let ([provider, client], resources) = issue_widths(
        &WIDTHS,
        OUTPUT_BITS,
        OUTPUTS,
        MAX_WIRES,
        context,
        carry_topology,
    )?;
    let client = client.into_role_material(recipient(context, CoefficientCarryRole::Client))?;
    let provider =
        provider.into_role_material(recipient(context, CoefficientCarryRole::Provider))?;
    Ok((
        [
            CoefficientCarryMaterial(client),
            CoefficientCarryMaterial(provider),
        ],
        resources,
    ))
}

impl CoefficientCarryMaterial {
    pub fn import(
        self,
        role: CoefficientCarryRole,
        context: Context,
    ) -> Result<CoefficientCarryParty, Error> {
        Ok(CoefficientCarryParty {
            role,
            party: self.0.import(role.circuit_id(), recipient(context, role))?,
        })
    }
}

impl CoefficientCarryParty {
    /// Supply [remainder low, remainder high, quotient hint] from one local
    /// divmod by Q. Provider divides `T * share + floor(Q/2)`; client divides
    /// `T * share`. Ranges are checked; honest CRT/divmod provenance is assumed.
    pub fn start(&mut self, words: &[u64]) -> Result<Vec<u8>, Error> {
        let max_hint = match self.role {
            CoefficientCarryRole::Client => T - 1,
            CoefficientCarryRole::Provider => T,
        };
        self.party.start_checked(words, |words| {
            let &[low, high, hint] = words else {
                return false;
            };
            low < RADIX
                && high < RADIX
                && (u128::from(high) << LIMB_BITS) + u128::from(low) < Q
                && hint <= max_hint
        })
    }

    /// Completion returns one ring-64 share: provider gets the mask, client
    /// gets the centered result minus the mask. Neither output opens the sum.
    pub fn advance(&mut self, peer_frame: &[u8]) -> Result<Progress, Error> {
        self.party.advance(peer_frame)
    }

    pub fn cancel(&mut self) {
        self.party.cancel();
    }
}

/// Rebuild only the fixed one-coefficient program, without creating an issuance.
pub(crate) fn record_generated_coefficient_carry() -> Result<PublicSchedule, Error> {
    check_schedule_limits(&WIDTHS, OUTPUT_BITS, OUTPUTS, MAX_WIRES)?;
    let mut recorder = ScheduleRecorder::new(MAX_WIRES).map_err(|_| Error::Resource)?;
    let outputs = build_schedule(
        &mut recorder,
        &WIDTHS,
        OUTPUT_BITS,
        OUTPUTS,
        carry_topology,
        |b, bits| b.private_mask_word(bits).map_err(|_| Error::Domain),
    )?;
    recorder.finish(outputs).map_err(|_| Error::Domain)
}

fn increment_if<B: GateRecipe>(
    b: &mut B,
    word: &[B::Wire],
    mut carry: B::Wire,
) -> Result<Vec<B::Wire>, String> {
    let mut result = Vec::with_capacity(word.len());
    for (index, &bit) in word.iter().enumerate() {
        result.push(b.xor(bit, carry)?);
        if index + 1 < word.len() {
            carry = b.and(bit, carry)?;
        }
    }
    Ok(result)
}

fn carry_topology<B: GateRecipe>(
    b: &mut B,
    words: &[Vec<B::Wire>],
) -> Result<Vec<Vec<B::Wire>>, String> {
    let low = &words[0];
    let mut remainder = low[..LIMB_BITS].to_vec();
    remainder.extend(increment_if(b, &words[1], low[LIMB_BITS])?);
    let below_q = b.below_constant(&remainder, Q)?;
    let carry = b.not(below_q)?;
    let quotient = increment_if(b, &words[2], carry)?;

    // Quotient is in [0, 2T]. Subtract T or 2T according to the two
    // centered thresholds, then sign-extend before shared-circuit masking.
    let boundary = T / 2 + 1;
    let below_first = b.below_constant(&quotient, boundary.into())?;
    let below_second = b.below_constant(&quotient, (boundary + T).into())?;
    let correct = b.not(below_first)?;
    let twice = b.not(below_second)?;
    let once = b.xor(correct, twice)?;
    let zero = b.constant(false)?;
    let minus_t = T.wrapping_neg();
    let minus_two_t = (2 * T).wrapping_neg();
    let correction: Vec<_> = (0..quotient.len())
        .map(
            |bit| match ((minus_t >> bit) & 1, (minus_two_t >> bit) & 1) {
                (1, 0) => once,
                (0, 1) => twice,
                (1, 1) => correct,
                _ => zero,
            },
        )
        .collect();
    let mut centered = b.add_unsigned(&quotient, &correction)?;
    let sign = centered[centered.len() - 1];
    centered.resize(OUTPUT_BITS, sign);
    Ok(vec![centered])
}

#[cfg(test)]
pub(crate) mod tests;
