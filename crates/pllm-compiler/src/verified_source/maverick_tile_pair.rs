//! Inactive, in-process bridge for a single D32 tile and a Protocol-2 pair.
use super::{admit_reader, Error, Fp8Projection, Fp8Tile, OwnedExternalCharge};
use pllm_core::field_float::{import_bf16_q8_into, q8_to_field, Block128Geometry};
use pllm_core::maverick_batch::{
    preprocess, AcceptedBatch, AllocationPlan, Client, CodeDescription, Error as CapsuleError,
    Server, SetupInputs, BATCH_SIZE, CHECK_WEIGHT, DIMENSION, FIELD, LENGTH, MAX_ATTEMPTS,
    PRIVACY_WEIGHT, REPETITIONS, SECONDARY_DIMENSION, SECONDARY_LENGTH,
};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use zeroize::Zeroizing;

const WORDS: usize = DIMENSION * DIMENSION;
const IMPORT_WORK: usize = 8 * WORDS;
const CENTERED_LIMIT: u64 = (FIELD as u64 - 1) / 2;

#[derive(Debug)]
pub(in super::super) enum PairError {
    Source(Error),
    Capsule(CapsuleError),
    NoWrap,
    Cancelled,
    #[cfg(test)]
    LostReceipt,
}

impl From<Error> for PairError {
    fn from(error: Error) -> Self {
        Self::Source(error)
    }
}

impl From<CapsuleError> for PairError {
    fn from(error: CapsuleError) -> Self {
        Self::Capsule(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct TilePin {
    source: [u8; 32],
    operation: [u8; 32],
    row: usize,
    column: usize,
}

impl Fp8Projection<'_> {
    pub(in super::super) fn tile_pin(&self, row: usize, column: usize) -> TilePin {
        TilePin {
            source: self.1.source,
            operation: self.1.operation,
            row,
            column,
        }
    }
}

/// Code descriptions are supplied separately from their intended pins. Each
/// role is ordered and bound; structural acceptance is not code certification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct CodePins {
    pub(in super::super) privacy: [[u8; 32]; BATCH_SIZE],
    pub(in super::super) primary: [u8; 32],
    pub(in super::super) secondary: [u8; 32],
}

#[derive(Clone, Copy)]
pub(in super::super) struct PairCodes<'a> {
    pub(in super::super) privacy: [CodeDescription<'a>; BATCH_SIZE],
    pub(in super::super) primary: CodeDescription<'a>,
    pub(in super::super) secondary: CodeDescription<'a>,
}

impl PairCodes<'_> {
    fn pins(self) -> Result<CodePins, CapsuleError> {
        Ok(CodePins {
            privacy: [self.privacy[0].digest()?, self.privacy[1].digest()?],
            primary: self.primary.digest()?,
            secondary: self.secondary.digest()?,
        })
    }
}

#[cfg(any(test, feature = "lifecycle-test-support"))]
pub(in super::super) fn identity_codes<'a>(
    indices: &'a [u32; SECONDARY_LENGTH],
    ones: &'a [u32; SECONDARY_LENGTH],
) -> PairCodes<'a> {
    let code = |dimension| {
        let len = dimension * pllm_core::maverick_batch::REPEAT;
        CodeDescription {
            field: FIELD,
            dimension,
            first_permutation: &indices[..len],
            second_permutation: &indices[..len],
            first_scale: &ones[..len],
            second_scale: &ones[..len],
        }
    };
    PairCodes {
        privacy: [code(DIMENSION); BATCH_SIZE],
        primary: code(DIMENSION),
        secondary: code(SECONDARY_DIMENSION),
    }
}

#[derive(Debug, Clone, Copy)]
pub(in super::super) struct PairBinding {
    pub(in super::super) tile: TilePin,
    pub(in super::super) codes: CodePins,
    pub(in super::super) algebra: [u8; 32],
}

impl TilePin {
    fn context(self, codes: CodePins) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"pllm.maverick.d32.tile-pair.v1\0");
        hash.update(self.source);
        hash.update(self.operation);
        hash.update((self.row as u64).to_le_bytes());
        hash.update((self.column as u64).to_le_bytes());
        for code in codes
            .privacy
            .into_iter()
            .chain([codes.primary, codes.secondary])
        {
            hash.update(code);
        }
        hash.finalize().into()
    }
}

pub(in super::super) struct PublishedTilePair<'p, 'r> {
    protocol: PairProtocol,
    max_row_l1: u64,
    projection: &'p Fp8Projection<'r>,
    // Covers all live capsule/scratch owners until after both roles retire.
    charge: OwnedExternalCharge,
}

struct PairProtocol {
    client: Client,
    server: Server,
    binding: PairBinding,
    #[cfg(test)]
    fault: Option<ReplyFault>,
}

pub(in super::super) struct AcceptedTilePair<'a> {
    accepted: AcceptedBatch,
    _charge: &'a OwnedExternalCharge,
}

impl AcceptedTilePair<'_> {
    pub(in super::super) fn accepted(&self) -> &AcceptedBatch {
        &self.accepted
    }
}

// Fixed bridge scratch, including incoming copies in the fault test,
// temporary conversion buffers and simultaneous move/control slots.
const BRIDGE_BYTES: usize = 4 * (size_of::<[i64; WORDS]>() + size_of::<[u32; WORDS]>())
    + 8 * size_of::<PublishedTilePair<'static, 'static>>()
    + 16 * size_of::<[u32; REPETITIONS * SECONDARY_DIMENSION]>();

const CODE_PIN_WORK: u64 = 64 * (3 * LENGTH + SECONDARY_LENGTH) as u64;

fn capsule_work(plan: AllocationPlan, attempts: u32) -> u64 {
    // Setup: pays both complete encode passes, word/byte validation,
    // hashes, copies and erasure. Each encoded word costs fewer than 32
    // scalar visits across the two passes; bytes cover all public words.
    let setup = 32 * plan.public_payload_bytes() as u64;
    // Per pair: original dot terms, both auxiliary projections, code and
    // verification work, and worst-case bounded rejection draws (32 per
    // position and 32 per coefficient). Include the whole attempt horizon.
    let pair = 16
        * (BATCH_SIZE * WORDS
            + REPETITIONS * SECONDARY_DIMENSION * CHECK_WEIGHT
            + 32 * SECONDARY_LENGTH
            + 64 * (BATCH_SIZE * PRIVACY_WEIGHT + 2 * REPETITIONS * CHECK_WEIGHT));
    setup
        + pair as u64 * u64::from(attempts)
        + 2 * BRIDGE_BYTES as u64
        + (IMPORT_WORK + 6 * WORDS) as u64
}

impl<'p, 'r> Fp8Tile<'p, 'r> {
    pub(in super::super) fn publish_pair(
        self,
        expected: TilePin,
        expected_codes: CodePins,
        codes: PairCodes<'_>,
    ) -> Result<PublishedTilePair<'p, 'r>, PairError> {
        let projection = self.projection;
        let (window, _, _) = self.numeric();
        let tile = projection.tile_pin(window.row_start, window.column_start);
        // Digest validates shapes before scanning and hashes only bounded
        // descriptor words. Refusal pays for this pass without buying a capsule.
        projection.0.reader.prepay_bootstrap(CODE_PIN_WORK)?;
        if tile != expected || codes.pins()? != expected_codes {
            return Err(CapsuleError::Binding.into());
        }
        let plan = AllocationPlan::bounded()?;
        let charge = {
            let inspection = projection.0.reader.inspect_idle()?;
            admit_reader(
                &inspection.parts(),
                plan.planned_peak_bytes()
                    .checked_add(BRIDGE_BYTES)
                    .ok_or(Error::Bounds)?,
                capsule_work(plan, MAX_ATTEMPTS),
            )?
        };
        let mut row_sums = [0; DIMENSION];
        let mut matrix = Zeroizing::new([0_u32; WORDS]);
        self.import_field(&mut matrix, &mut row_sums)?;
        Ok(PublishedTilePair {
            protocol: PairProtocol::publish(plan, tile, expected_codes, codes, &matrix)?,
            max_row_l1: row_sums.into_iter().max().unwrap_or(0),
            projection,
            charge,
        })
    }

    fn import_field(
        &self,
        matrix: &mut [u32; WORDS],
        row_sums: &mut [u64],
    ) -> Result<(), PairError> {
        let mut q8 = Zeroizing::new([0_i64; WORDS]);
        self.import_q8(&mut q8)?;
        for (row, sum) in q8.chunks_exact(DIMENSION).zip(row_sums) {
            *sum = row
                .iter()
                .try_fold(*sum, |sum, word| sum.checked_add(word.unsigned_abs()))
                .filter(|&l1| l1 <= CENTERED_LIMIT)
                .ok_or(PairError::NoWrap)?;
        }
        for (out, &word) in matrix.iter_mut().zip(q8.iter()) {
            *out = q8_to_field(word);
        }
        Ok(())
    }

    fn import_q8(&self, output: &mut [i64; WORDS]) -> Result<(), CapsuleError> {
        let [rows, columns] = self.projection.0.shape();
        let (window, weights, scales) = self.numeric();
        Block128Geometry::new(rows, columns)
            .and_then(|geometry| {
                geometry.import_q8_window(window, weights, scales, output, IMPORT_WORK)
            })
            .map_err(|_| CapsuleError::Field)
    }
}

impl PairProtocol {
    fn publish(
        plan: AllocationPlan,
        tile: TilePin,
        expected_codes: CodePins,
        codes: PairCodes<'_>,
        matrix: &[u32; WORDS],
    ) -> Result<Self, PairError> {
        let (client, server, algebra) =
            split_pair(plan, tile.context(expected_codes), codes, matrix)?;
        Ok(Self {
            client,
            server,
            binding: PairBinding {
                tile,
                codes: expected_codes,
                algebra,
            },
            #[cfg(test)]
            fault: None,
        })
    }
}

fn split_pair(
    plan: AllocationPlan,
    context: [u8; 32],
    codes: PairCodes<'_>,
    matrix: &[u32; WORDS],
) -> Result<(Client, Server, [u8; 32]), CapsuleError> {
    let intended = SetupInputs {
        matrices: [matrix; BATCH_SIZE],
        privacy_codes: codes.privacy,
        primary_code: codes.primary,
        secondary_code: codes.secondary,
    };
    let publication = preprocess(plan, intended)?.validate(intended)?;
    let algebra = publication.view().binding;
    let (client, server) = publication.split_with_context(context)?;
    Ok((client, server, algebra))
}

impl PublishedTilePair<'_, '_> {
    pub(in super::super) fn binding(&self) -> PairBinding {
        self.protocol.binding
    }

    /// Clear, local projection probe. The evaluator receives only protocol
    /// messages. The accepted pair borrows this single charged capsule owner.
    pub(in super::super) fn verify_pair(
        &mut self,
        inputs: [&[u16; DIMENSION]; BATCH_SIZE],
    ) -> Result<AcceptedTilePair<'_>, PairError> {
        // Rejected numeric premises do not open a protocol attempt. Still pay
        // for every validation, even repeated refusals on the same capsule.
        self.projection
            .0
            .reader
            .prepay_bootstrap(16 * (BATCH_SIZE * DIMENSION) as u64)?;
        let mut q8 = Zeroizing::new([0_i64; DIMENSION]);
        let mut field = Zeroizing::new([[0_u32; DIMENSION]; BATCH_SIZE]);
        for (input, output) in inputs.into_iter().zip(field.iter_mut()) {
            import_bf16_q8_into(input, &mut *q8, 8 * DIMENSION).map_err(|_| CapsuleError::Field)?;
            let max_input = q8.iter().map(|word| word.unsigned_abs()).max().unwrap_or(0);
            if self
                .max_row_l1
                .checked_mul(max_input)
                .is_none_or(|bound| bound > CENTERED_LIMIT)
            {
                return Err(PairError::NoWrap);
            }
            for (out, &word) in output.iter_mut().zip(q8.iter()) {
                *out = q8_to_field(word);
            }
        }
        let accepted = self.protocol.verify([&field[0], &field[1]])?;
        Ok(AcceptedTilePair {
            accepted,
            _charge: &self.charge,
        })
    }
}

impl PairProtocol {
    fn verify(&mut self, field: [&[u32]; BATCH_SIZE]) -> Result<AcceptedBatch, CapsuleError> {
        verify_pair(
            &mut self.client,
            &mut self.server,
            field,
            #[cfg(test)]
            self.fault,
        )
    }
}

fn verify_pair(
    client: &mut Client,
    server: &mut Server,
    field: [&[u32]; BATCH_SIZE],
    #[cfg(test)] fault: Option<ReplyFault>,
) -> Result<AcceptedBatch, CapsuleError> {
    let (batch, requests) = client.issue_batch(field)?;
    let first = server.evaluate(requests[0].view())?;
    let last = server.evaluate(requests[1].view())?;
    let last = last.view();
    #[cfg(test)]
    let mut original = Zeroizing::new([0; DIMENSION]);
    #[cfg(test)]
    let last = if fault == Some(ReplyFault::Original) {
        perturb(&mut *original, last.values);
        pllm_core::maverick_batch::ReplyView {
            values: &*original,
            ..last
        }
    } else {
        last
    };
    let originals = [first.view(), last];
    #[cfg(test)]
    let originals = if fault == Some(ReplyFault::SwapSlots) {
        [originals[1], originals[0]]
    } else {
        originals
    };
    let (batch, challenge) = client.begin_verification(batch, &originals)?;
    let auxiliary = server.project(challenge.view())?;
    let auxiliary = auxiliary.view();
    #[cfg(test)]
    let mut values = Zeroizing::new([0; REPETITIONS * SECONDARY_DIMENSION]);
    #[cfg(test)]
    let auxiliary = if fault == Some(ReplyFault::Auxiliary) {
        perturb(&mut *values, auxiliary.values);
        pllm_core::maverick_batch::AuxiliaryReplyView {
            values: &*values,
            ..auxiliary
        }
    } else {
        auxiliary
    };
    client.finish_batch(batch, auxiliary)
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplyFault {
    Original,
    Auxiliary,
    SwapSlots,
}

#[cfg(test)]
fn perturb(output: &mut [u32], original: &[u32]) {
    for (index, (out, &word)) in output.iter_mut().zip(original).enumerate() {
        *out = (word + 1 + index as u32) % FIELD;
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_tile_pair_tests.rs"]
mod tests;

#[path = "maverick_projection.rs"]
pub(in super::super) mod projection;
