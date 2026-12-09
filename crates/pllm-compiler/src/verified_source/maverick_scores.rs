//! Request-local causal scores and context from the sealed generated D32 prefill.
//! The K/V append/suffix are views of verified words; no KV state is published.
use super::*;
use pllm_core::field_float::{
    context_row_bf16_into, context_row_bf16_work, rsqrt_rn32, score_row_bf16_into,
    score_row_bf16_work, softmax_row_bf16_into, softmax_row_bf16_scratch_words,
    softmax_row_bf16_work, RSQRT_WORK,
};

#[path = "maverick_o_integer.rs"]
mod output_projection;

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
const SCORE_SCRATCH_BYTES: usize =
    8 * (size_of::<ScoreWords>() + size_of::<HeadWords<KV_HEADS>>()) + 4096;

struct ScoreBinding<'r> {
    reader: &'r RawReader,
    rotary_operations: [usize; 2],
    value_operation: usize,
    alpha_bits: u32,
}

struct ScoreRequest<'p, 'r, 'i> {
    rotary: RotaryRequest<'p, 'r, 'i>,
    binding: ScoreBinding<'r>,
    row_work: [usize; POSITIONS],
    #[cfg(test)]
    bad_last_query: bool,
    charge: OwnedExternalCharge,
}

struct ScoreOutput<'r> {
    words: Zeroizing<ScoreWords>,
    value: Zeroizing<Inputs<WIDTH>>,
    binding: ScoreBinding<'r>,
    _charge: OwnedExternalCharge,
}

#[derive(Clone, Copy)]
struct RowWork {
    softmax: usize,
    context: usize,
}

struct ContextQuote {
    scratch_words: usize,
    bytes: usize,
    work: u64,
    rows: [RowWork; POSITIONS],
}

struct AttentionAdmission<'r> {
    binding: ScoreBinding<'r>,
    context_operation: usize,
    score_work: [usize; POSITIONS],
    score_charge: OwnedExternalCharge,
    context: ContextQuote,
    context_charge: OwnedExternalCharge,
}

pub(in super::super::super::super::super::super) struct ContextRequest<'p, 'r, 'i> {
    score: ScoreRequest<'p, 'r, 'i>,
    context_operation: usize,
    quote: ContextQuote,
    #[cfg(test)]
    fault: Option<ArithmeticFault>,
    charge: OwnedExternalCharge,
}

#[cfg(test)]
enum ArithmeticFault {
    Softmax,
    Context,
}

pub(in super::super::super::super::super::super) struct ContextOutput {
    words: Zeroizing<HeadWords<Q_HEADS>>,
    #[cfg(test)]
    probabilities: Zeroizing<ScoreWords>,
    _charge: OwnedExternalCharge,
}

fn context_quote(graph: &DecoderGraph) -> Result<ContextQuote, Error> {
    let scratch_words = softmax_row_bf16_scratch_words(POSITIONS).map_err(|_| Error::Bounds)?;
    let bytes = 8 * (size_of::<HeadWords<Q_HEADS>>() + size_of::<ScoreWords>())
        + scratch_words * size_of::<u64>()
        + 4096;
    let mut rows = [RowWork {
        softmax: 0,
        context: 0,
    }; POSITIONS];
    let mut kernel_work = 0usize;
    for (slot, row) in rows.iter_mut().enumerate() {
        row.softmax = softmax_row_bf16_work(slot + 1).map_err(|_| Error::Bounds)?;
        row.context = context_row_bf16_work(slot + 1, WIDTH).map_err(|_| Error::Bounds)?;
        kernel_work = kernel_work
            .checked_add(Q_HEADS * (row.softmax + row.context))
            .ok_or(Error::Bounds)?;
    }
    // Includes V append/suffix, softmax and weighted-value edge scans, and
    // allocation, staging, moves and retirement of all context-local storage.
    let binding_work = graph
        .operations
        .len()
        .checked_add(graph.state_outputs.len())
        .and_then(|count| count.checked_mul(16 * (NAME + 64)))
        .ok_or(Error::Bounds)?;
    let work = kernel_work
        .checked_add(2 * bytes)
        .and_then(|work| work.checked_add(binding_work))
        .ok_or(Error::Bounds)?;
    Ok(ContextQuote {
        scratch_words,
        bytes,
        work: u64::try_from(work).map_err(|_| Error::Bounds)?,
        rows,
    })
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

impl<'p, 'r, 'i> ContextRequest<'p, 'r, 'i> {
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
        let admission = admit_attention(reader, sources.map(|source| &source.0))?;
        let rotary = RotaryRequest::admit(sources, origins, code_pins, codes, norm, spec)?;
        Ok(Self {
            score: ScoreRequest {
                rotary,
                binding: admission.binding,
                row_work: admission.score_work,
                #[cfg(test)]
                bad_last_query: false,
                charge: admission.score_charge,
            },
            context_operation: admission.context_operation,
            quote: admission.context,
            #[cfg(test)]
            fault: None,
            charge: admission.context_charge,
        })
    }

    pub(in super::super::super::super::super::super) fn run(
        self,
    ) -> Result<ContextOutput, PairError> {
        let Self {
            score,
            context_operation: _,
            quote,
            mut charge,
            #[cfg(test)]
            fault,
        } = self;
        let mut scratch = Zeroizing::new(Vec::new());
        scratch
            .try_reserve_exact(quote.scratch_words)
            .map_err(|_| Error::Bounds)?;
        scratch.resize(quote.scratch_words, 0u64);
        let score = score.run()?;
        #[cfg(test)]
        let mut score = score;
        let mut probabilities = Zeroizing::new([[0; SCORES_PER_HEAD]; Q_HEADS]);
        let mut words = Zeroizing::new([[[0; WIDTH]; POSITIONS]; Q_HEADS]);
        for (head, output) in words.iter_mut().enumerate() {
            let mut start = 0;
            for (pos, (row, work)) in output.iter_mut().zip(quote.rows).enumerate() {
                let visible = pos + 1;
                let end = start + visible;
                #[cfg(test)]
                if head == Q_HEADS - 1
                    && pos == POSITIONS - 1
                    && matches!(fault, Some(ArithmeticFault::Softmax))
                {
                    score.words[head][end - 1] = 0x7fc0;
                }
                let probabilities = &mut probabilities[head][start..end];
                softmax_row_bf16_into(
                    &score.words[head][start..end],
                    probabilities,
                    &mut scratch,
                    work.softmax,
                )
                .map_err(|_| CapsuleError::Field)?;
                #[cfg(test)]
                if head == Q_HEADS - 1
                    && pos == POSITIONS - 1
                    && matches!(fault, Some(ArithmeticFault::Context))
                {
                    score.value[pos][WIDTH - 1] = 0x7fc0;
                }
                let values = &std::array::from_ref(&*score.value)[head / GROUP_SIZE][..visible];
                context_row_bf16_into(probabilities, values.as_flattened(), row, work.context)
                    .map_err(|_| CapsuleError::Field)?;
                start = end;
            }
        }
        drop((score, scratch));
        let payload = size_of::<HeadWords<Q_HEADS>>();
        #[cfg(test)]
        let payload = payload + size_of::<ScoreWords>();
        #[cfg(not(test))]
        drop(probabilities);
        charge.resize_payload(payload).map_err(|_| Error::Bounds)?;
        Ok(ContextOutput {
            words,
            #[cfg(test)]
            probabilities,
            _charge: charge,
        })
    }
}

fn admit_attention<'r>(
    reader: &'r RawReader,
    sources: [&RawTensor<'_>; 3],
) -> Result<AttentionAdmission<'r>, Error> {
    let inspection = reader.inspect_idle()?;
    let parts = inspection.parts();
    let graph = &parts.final_custody.original.plan().prefill;
    let (work, score_work) = score_quote(graph.operations.len(), graph.state_outputs.len())?;
    let score_charge = admit_reader(&parts, SCORE_SCRATCH_BYTES, work)?;
    let context = context_quote(graph)?;
    let context_charge = admit_reader(&parts, context.bytes, context.work)?;
    let heads = bind_heads(&graph.operations, sources)?;
    let (binding, mask) = bind_scores(reader, graph, heads.rotary, sources[2].operation)?;
    let context_op = bind_context(graph, mask, heads.value)?;
    let context_operation = graph
        .operations
        .iter()
        .position(|op| std::ptr::eq(op, context_op))
        .ok_or(Error::Binding)?;
    Ok(AttentionAdmission {
        binding,
        context_operation,
        score_work,
        score_charge,
        context,
        context_charge,
    })
}

impl<'r> ScoreRequest<'_, 'r, '_> {
    fn run(self) -> Result<ScoreOutput<'r>, PairError> {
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

fn follow<'g>(
    graph: &'g DecoderGraph,
    producer: &ModelOperation,
    operator: ModelOperator,
    kind: Option<StateKind>,
) -> Result<&'g ModelOperation, Error> {
    unique(&graph.operations, |op| {
        op.operator == operator
            && op.layer == Some(0)
            && op.state_kind == kind
            && op.inputs.first() == Some(&producer.id)
    })
}

fn attr_count(op: &ModelOperation) -> Option<usize> {
    op.attributes.as_object().map(|attrs| attrs.len())
}

fn bind_visible_prefix<'g>(
    graph: &'g DecoderGraph,
    producer: &ModelOperation,
    kind: StateKind,
    state_name: &str,
) -> Result<&'g ModelOperation, Error> {
    let positions = POSITIONS as u64;
    let kv_shape = [1, KV_HEADS as u64, positions, WIDTH as u64];
    let state_shape = [1, KV_HEADS as u64, STATE_CAPACITY, WIDTH as u64];
    let append = follow(graph, producer, ModelOperator::KvCacheAppend, Some(kind))?;
    let state = append.attributes["attention_domain"]
        .as_object()
        .ok_or(Error::Binding)?;
    let mut state_outputs = graph
        .state_outputs
        .iter()
        .filter(|output| output.layer == Some(0) && output.kind == kind);
    let state_output = state_outputs.next().ok_or(Error::Binding)?;
    if producer.output_shape != kv_shape
        || !binds_prefill_controls(append, producer)
        || append.output_shape != state_shape
        || attr_count(append) != Some(8)
        || append.attributes["state"].as_str() != Some(state_name)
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
        || state_output.id != append.id
        || state_output.shape != state_shape
        || state_output.maximum_sequence != STATE_CAPACITY
    {
        return Err(Error::Binding);
    }
    let visible = follow(graph, append, ModelOperator::CacheSuffix, Some(kind))?;
    if !binds_prefill_controls(visible, append)
        || visible.output_shape != kv_shape
        || attr_count(visible) != Some(6)
        || visible.attributes["axis"].as_u64() != Some(2)
        || visible.attributes["maximum_sequence"].as_u64() != Some(positions)
        || visible.attributes["semantics"].as_str() != Some("visible_valid_prefix")
    {
        return Err(Error::Binding);
    }
    Ok(visible)
}

fn bind_scores<'r, 'g>(
    reader: &'r RawReader,
    graph: &'g DecoderGraph,
    rotary: [&ModelOperation; 2],
    value_operation: usize,
) -> Result<(ScoreBinding<'r>, &'g ModelOperation), Error> {
    let [q, k] = rotary;
    let positions = POSITIONS as u64;
    let score_shape = [1, Q_HEADS as u64, positions, positions];
    if graph.mode != DecoderMode::Prefill
        || graph.batch != 1
        || graph.query_sequence != positions
        || graph.maximum_key_sequence != positions
        || !graph.state_inputs.is_empty()
        || q.output_shape != [1, Q_HEADS as u64, positions, WIDTH as u64]
    {
        return Err(Error::Binding);
    }
    let visible = bind_visible_prefix(graph, k, StateKind::Key, "state.layer.0.key")?;
    let scores = follow(graph, q, ModelOperator::AttentionScores, None)?;
    let scale = follow(graph, scores, ModelOperator::AttentionScale, None)?;
    let mask = follow(graph, scale, ModelOperator::CausalMask, None)?;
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

    let binding = ScoreBinding {
        reader,
        rotary_operations: operation_indices(&graph.operations, rotary)?,
        value_operation,
        alpha_bits: rsqrt_rn32(head_dim as f32)
            .map_err(|_| Error::Binding)?
            .to_bits(),
    };
    Ok((binding, mask))
}

fn bind_context<'g>(
    graph: &'g DecoderGraph,
    mask: &ModelOperation,
    value: &ModelOperation,
) -> Result<&'g ModelOperation, Error> {
    let visible = bind_visible_prefix(graph, value, StateKind::Value, "state.layer.0.value")?;
    let probabilities = follow(graph, mask, ModelOperator::Softmax, None)?;
    let context = follow(graph, probabilities, ModelOperator::AttentionValues, None)?;
    if attr_count(value) != Some(1)
        || probabilities.inputs.as_slice() != [mask.id.as_str()]
        || probabilities.output_shape != mask.output_shape
        || attr_count(probabilities) != Some(1)
        || probabilities.attributes["axis"].as_i64() != Some(-1)
        || context.inputs.as_slice() != [probabilities.id.as_str(), visible.id.as_str()]
        || context.output_shape != [1, Q_HEADS as u64, POSITIONS as u64, WIDTH as u64]
        || attr_count(context) != Some(1)
        || context.attributes["group_size"].as_u64() != Some(GROUP_SIZE as u64)
    {
        return Err(Error::Binding);
    }
    Ok(context)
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
            || self.value_operation != rotary.words._source[2].0.operation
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
        // Move the exact, verified V owner; neither rebuild V nor retain Q/K.
        let RotaryOutput {
            words: QkvOutput { v: value, .. },
            ..
        } = rotary;
        charge
            .resize_payload(
                size_of::<ScoreWords>()
                    + size_of::<HeadWords<KV_HEADS>>()
                    + size_of::<ScoreBinding<'r>>(),
            )
            .map_err(|_| Error::Bounds)?;
        Ok(ScoreOutput {
            words,
            value,
            binding: self,
            _charge: charge,
        })
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_scores_tests.rs"]
mod tests;
