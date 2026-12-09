//! Request-local causal scores from the sealed generated D32 prefill.
//! The K append/suffix are views of the verified rotary words; no KV state is published.
use super::*;
use pllm_core::field_float::{rsqrt_rn32, score_row_bf16_into, score_row_bf16_work, RSQRT_WORK};

const KV_HEADS: usize = 1;
const GROUP_SIZE: usize = Q_HEADS / KV_HEADS;
const SCORES_PER_HEAD: usize = POSITIONS * (POSITIONS + 1) / 2;
const STATE_CAPACITY: u64 = POSITIONS as u64 + 1;
const STATE_LAYOUT: &str = "batch_kv_heads_sequence_feature";
const PREFILL_CONTROLS: [&str; 3] = [
    POSITION_EDGE,
    "input.attention_mask",
    "input.sequence_lengths",
];
type ScoreWords = [[u16; SCORES_PER_HEAD]; Q_HEADS];

// Compact score storage (including moves and cleanup) and fixed row-kernel,
// binding and call controls. Q/K are borrowed from the already charged prefix.
const SCORE_SCRATCH_BYTES: usize = 8 * size_of::<ScoreWords>() + 4096;

struct ScoreBinding<'r> {
    reader: &'r RawReader,
    rotary_operations: [usize; 2],
    alpha_bits: u32,
}

pub(in super::super::super::super::super::super) struct ScoreRequest<'p, 'r, 'i> {
    rotary: RotaryRequest<'p, 'r, 'i>,
    binding: ScoreBinding<'r>,
    row_work: [usize; POSITIONS],
    #[cfg(test)]
    bad_last_query: bool,
    charge: OwnedExternalCharge,
}

pub(in super::super::super::super::super::super) struct ScoreOutput<'r> {
    words: Zeroizing<ScoreWords>,
    binding: ScoreBinding<'r>,
    _charge: OwnedExternalCharge,
}

fn score_quote(
    operation_count: usize,
    state_count: usize,
) -> Result<(u64, [usize; POSITIONS]), Error> {
    let mut row_work = [0; POSITIONS];
    let mut kernel_work = 0usize;
    for (slot, work) in row_work.iter_mut().enumerate() {
        *work = score_row_bf16_work(slot + 1, WIDTH).map_err(|_| Error::Bounds)?;
        kernel_work = kernel_work
            .checked_add(Q_HEADS * *work)
            .ok_or(Error::Bounds)?;
    }
    // Includes the head-edge scan, append/view/score/scale/mask and state
    // scans, exact scale selection, output zero-fill and worst-case cleanup.
    let binding_work = operation_count
        .checked_add(state_count)
        .and_then(|count| count.checked_mul(24 * (NAME + 64)))
        .ok_or(Error::Bounds)?;
    let total = kernel_work
        .checked_add(RSQRT_WORK + 2 * SCORE_SCRATCH_BYTES)
        .and_then(|work| work.checked_add(binding_work))
        .ok_or(Error::Bounds)?;
    Ok((u64::try_from(total).map_err(|_| Error::Bounds)?, row_work))
}

impl<'p, 'r, 'i> ScoreRequest<'p, 'r, 'i> {
    pub(in super::super::super::super::super::super) fn admit(
        sources: [&'p Fp8Projection<'r>; 3],
        origins: [TilePin; 3],
        code_pins: CodePins,
        codes: PairCodes<'i>,
        norm: &RawFirstNormActivation,
        spec: RotarySpec<'_>,
    ) -> Result<Self, PairError> {
        let reader = sources[0].0.reader;
        if sources
            .iter()
            .any(|source| !std::ptr::eq(source.0.reader, norm.reader()))
        {
            return Err(Error::Binding.into());
        }
        let (binding, row_work, charge) = {
            let inspection = reader.inspect_idle()?;
            let parts = inspection.parts();
            let graph = &parts.final_custody.original.plan().prefill;
            let (work, row_work) = score_quote(graph.operations.len(), graph.state_outputs.len())?;
            let charge = admit_reader(&parts, SCORE_SCRATCH_BYTES, work)?;
            let heads = bind_heads(&graph.operations, sources.map(|source| &source.0))?;
            (bind_scores(reader, graph, heads.rotary)?, row_work, charge)
        };
        let rotary = RotaryRequest::admit(sources, origins, code_pins, codes, norm, spec)?;
        Ok(Self {
            rotary,
            binding,
            row_work,
            #[cfg(test)]
            bad_last_query: false,
            charge,
        })
    }

    pub(in super::super::super::super::super::super) fn run(
        self,
    ) -> Result<ScoreOutput<'r>, PairError> {
        let rotary = self.rotary.run()?;
        #[cfg(test)]
        let rotary = {
            let mut rotary = rotary;
            if self.bad_last_query {
                rotary.words.q[Q_HEADS - 1][POSITIONS - 1][WIDTH - 1] = 0x7fc0;
            }
            rotary
        };
        self.binding.finish(rotary, self.row_work, self.charge)
    }
}

fn binds_prefill_controls(op: &ModelOperation, producer: &ModelOperation) -> bool {
    let [positions, mask, lengths] = PREFILL_CONTROLS;
    op.inputs.as_slice() == [producer.id.as_str(), positions, mask, lengths]
        && op.attributes["absolute_write_positions_input"].as_str() == Some(positions)
        && op.attributes["padding_mask_input"].as_str() == Some(mask)
        && op.attributes["valid_lengths_input"].as_str() == Some(lengths)
}

fn bind_scores<'r>(
    reader: &'r RawReader,
    graph: &DecoderGraph,
    rotary: [&ModelOperation; 2],
) -> Result<ScoreBinding<'r>, Error> {
    let [q, k] = rotary;
    let positions = POSITIONS as u64;
    let kv_shape = [1, KV_HEADS as u64, positions, WIDTH as u64];
    let state_shape = [1, KV_HEADS as u64, STATE_CAPACITY, WIDTH as u64];
    let score_shape = [1, Q_HEADS as u64, positions, positions];
    if graph.mode != DecoderMode::Prefill
        || graph.batch != 1
        || graph.query_sequence != positions
        || graph.maximum_key_sequence != positions
        || !graph.state_inputs.is_empty()
        || q.output_shape != [1, Q_HEADS as u64, positions, WIDTH as u64]
        || k.output_shape != kv_shape
    {
        return Err(Error::Binding);
    }
    let follow = |producer: &ModelOperation, operator, kind| {
        unique(&graph.operations, |op| {
            op.operator == operator
                && op.layer == Some(0)
                && op.state_kind == kind
                && op.inputs.first() == Some(&producer.id)
        })
    };
    let attr_count = |op: &ModelOperation| op.attributes.as_object().map(|attrs| attrs.len());
    let append = follow(k, ModelOperator::KvCacheAppend, Some(StateKind::Key))?;
    let state = append.attributes["attention_domain"]
        .as_object()
        .ok_or(Error::Binding)?;
    let mut state_outputs = graph
        .state_outputs
        .iter()
        .filter(|output| output.layer == Some(0) && output.kind == StateKind::Key);
    let key_output = state_outputs.next().ok_or(Error::Binding)?;
    if !binds_prefill_controls(append, k)
        || append.output_shape != state_shape
        || attr_count(append) != Some(8)
        || append.attributes["state"].as_str() != Some("state.layer.0.key")
        || append.attributes["mode"].as_str() != Some("initialize")
        || append.attributes["state_capacity"].as_u64() != Some(STATE_CAPACITY)
        || append.attributes["state_layout"].as_str() != Some(STATE_LAYOUT)
        || state.len() != 3
        || state.get("layout").and_then(|value| value.as_str()) != Some(STATE_LAYOUT)
        || state
            .get("maximum_sequence")
            .and_then(|value| value.as_u64())
            != Some(positions)
        || state
            .get("includes_current")
            .and_then(|value| value.as_bool())
            != Some(true)
        || state_outputs.next().is_some()
        || key_output.id != append.id
        || key_output.shape != state_shape
        || key_output.maximum_sequence != STATE_CAPACITY
    {
        return Err(Error::Binding);
    }
    let visible = follow(append, ModelOperator::CacheSuffix, Some(StateKind::Key))?;
    if !binds_prefill_controls(visible, append)
        || visible.output_shape != kv_shape
        || attr_count(visible) != Some(6)
        || visible.attributes["axis"].as_u64() != Some(2)
        || visible.attributes["maximum_sequence"].as_u64() != Some(positions)
        || visible.attributes["semantics"].as_str() != Some("visible_valid_prefix")
    {
        return Err(Error::Binding);
    }
    let scores = follow(q, ModelOperator::AttentionScores, None)?;
    let scale = follow(scores, ModelOperator::AttentionScale, None)?;
    let mask = follow(scale, ModelOperator::CausalMask, None)?;
    let head_dim = scale.attributes["head_dim"]
        .as_u64()
        .ok_or(Error::Binding)?;
    if scores.inputs.as_slice() != [q.id.as_str(), visible.id.as_str()]
        || scores.output_shape != score_shape
        || attr_count(scores) != Some(1)
        || scores.attributes["group_size"].as_u64() != Some(GROUP_SIZE as u64)
        || scale.inputs.as_slice() != [scores.id.as_str()]
        || scale.output_shape != score_shape
        || attr_count(scale) != Some(1)
        || head_dim != WIDTH as u64
        || mask.inputs.as_slice() != [scale.id.as_str(), POSITION_EDGE]
        || mask.output_shape != score_shape
        || attr_count(mask) != Some(0)
    {
        return Err(Error::Binding);
    }

    Ok(ScoreBinding {
        reader,
        rotary_operations: operation_indices(&graph.operations, rotary)?,
        alpha_bits: rsqrt_rn32(head_dim as f32)
            .map_err(|_| Error::Binding)?
            .to_bits(),
    })
}

impl<'r> ScoreBinding<'r> {
    fn finish(
        self,
        rotary: RotaryOutput<'_, 'r>,
        row_work: [usize; POSITIONS],
        mut charge: OwnedExternalCharge,
    ) -> Result<ScoreOutput<'r>, PairError> {
        if !std::ptr::eq(self.reader, rotary.binding.reader)
            || self.rotary_operations != rotary.binding.rotary_operations
            || rotary.binding.spec != RotarySpec::generated_prefill()
        {
            return Err(Error::Binding.into());
        }
        let mut words = Zeroizing::new([[0; SCORES_PER_HEAD]; Q_HEADS]);
        // Accepted prefill fills all eight consecutive positions. Apply the
        // sealed mask by slicing to the causal prefix, never by scoring padding.
        for (head, (rows, output)) in rotary.query().iter().zip(words.iter_mut()).enumerate() {
            let keys = rotary.key()[head / GROUP_SIZE].as_flattened();
            let mut start = 0;
            for (position, (query, work)) in rows.iter().zip(row_work).enumerate() {
                let visible = position + 1;
                score_row_bf16_into(
                    query,
                    &keys[..visible * WIDTH],
                    self.alpha_bits,
                    &mut output[start..start + visible],
                    work,
                )
                .map_err(|_| CapsuleError::Field)?;
                start += visible;
            }
        }
        drop(rotary);
        charge
            .resize_payload(size_of::<ScoreWords>() + size_of::<ScoreBinding<'r>>())
            .map_err(|_| Error::Bounds)?;
        Ok(ScoreOutput {
            words,
            binding: self,
            _charge: charge,
        })
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_scores_tests.rs"]
mod tests;
