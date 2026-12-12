//! In-process first-layer Q/K head norms and V reshape. No KV state is created.
use super::super::super::super::{
    admit_reader, data_start, raw_clear_producer, RawGraph, RawRegistration, RawTensor, NAME,
};
use super::*;
use pllm_core::field_float::{rms_norm_bf16_row_into, rms_norm_bf16_row_work};
use pllm_models::{ModelOperation, ModelOperator, StateKind};
use std::sync::Arc;

#[path = "maverick_rotary.rs"]
pub(in super::super::super::super) mod rotary;

pub(super) const WIDTH: usize = 128;
const Q_HEADS: usize = SIDE / WIDTH;
const HEAD_NORMS: usize = (Q_HEADS + 1) * POSITIONS;
type Gamma = Zeroizing<[u16; WIDTH]>;
type HeadWords<const HEADS: usize> = [[[u16; WIDTH]; POSITIONS]; HEADS];
type Full<'p, 'r, 'i> = PreparedProjection<'p, 'r, 'i, SIDE, SIDE>;
type Narrow<'p, 'r, 'i> = PreparedProjection<'p, 'r, 'i, WIDTH, SIDE>;

pub(in super::super::super::super) struct QkvRequest<'p, 'r, 'i> {
    q: Full<'p, 'r, 'i>,
    k: Narrow<'p, 'r, 'i>,
    v: Narrow<'p, 'r, 'i>,
    q_gamma: Gamma,
    k_gamma: Gamma,
    norm_operations: [usize; 2],
    horizon: AttemptHorizon,
    #[cfg(test)]
    final_fault: Option<ReplyFault>,
    charge: OwnedExternalCharge,
}

pub(in super::super::super::super) struct QkvOutput<'p, 'r> {
    q: Zeroizing<HeadWords<Q_HEADS>>,
    k: Zeroizing<HeadWords<1>>,
    v: Zeroizing<Inputs<WIDTH>>,
    _source: [&'p Fp8Projection<'r>; 3],
    norm_operations: [usize; 2],
    _charge: OwnedExternalCharge,
}

impl QkvOutput<'_, '_> {
    pub(in super::super::super::super) fn query(&self) -> &HeadWords<Q_HEADS> {
        &self.q
    }

    pub(in super::super::super::super) fn key(&self) -> &HeadWords<1> {
        &self.k
    }

    pub(in super::super::super::super) fn value(&self) -> &HeadWords<1> {
        std::array::from_ref(&*self.v)
    }
}

fn prefix_quote(plan: AllocationPlan, grids: [CapsuleGrid; 3]) -> Result<(usize, u64), PairError> {
    let [q, k, v] = grids;
    let (q_bytes, q_work) = quote::<SIDE, SIDE>(plan, q)?;
    let (k_bytes, k_work) = quote::<WIDTH, SIDE>(plan, k)?;
    let (v_bytes, v_work) = quote::<WIDTH, SIDE>(plan, v)?;
    let norm_bytes = 8
        * (size_of::<HeadWords<Q_HEADS>>()
            + 2 * size_of::<HeadWords<1>>()
            + 2 * size_of::<Gamma>()
            + WIDTH * 2)
        + 4096;
    // All prepared tiles and private results coexist. Only one capsule is
    // published at a time. Source windows retain their ordinary reader charges.
    let bytes = q_bytes + k_bytes + v_bytes - 2 * plan.planned_peak_bytes() + norm_bytes;
    let row_work = rms_norm_bf16_row_work(WIDTH).map_err(|_| Error::Bounds)?;
    let work = q_work + k_work + v_work + (HEAD_NORMS * row_work + 2 * norm_bytes) as u64;
    Ok((bytes, work))
}

impl<'p, 'r, 'i> QkvRequest<'p, 'r, 'i> {
    pub(in super::super::super::super) fn admit(
        sources: [&'p Fp8Projection<'r>; 3],
        origins: [TilePin; 3],
        code_pins: CodePins,
        codes: PairCodes<'i>,
        norm: &RawFirstNormActivation,
    ) -> Result<Self, PairError> {
        let [q, k, v] = sources;
        if sources.map(|source| source.tile_pin(0, 0)) != origins {
            return Err(CapsuleError::Binding.into());
        }
        if norm.shape() != [1, POSITIONS, SIDE] {
            return Err(Error::Shape.into());
        }
        let inputs = [
            norm.words_for_linear(&q.0)?,
            norm.words_for_linear(&k.0)?,
            norm.words_for_linear(&v.0)?,
        ];
        let grids = [
            bound_grid::<SIDE, SIDE>(q.0.shape(), &q.1)?,
            bound_grid::<WIDTH, SIDE>(k.0.shape(), &k.1)?,
            bound_grid::<WIDTH, SIDE>(v.0.shape(), &v.1)?,
        ];
        let plan = AllocationPlan::bounded()?;
        let (bytes, work) = prefix_quote(plan, grids)?;
        let reader = norm.reader();
        let (charge, gamma_ops) = {
            let inspection = reader.inspect_idle()?;
            let parts = inspection.parts();
            let graph = &parts.final_custody.original.plan().prefill;
            // Each of the bounded edge/role scans visits the same sealed graph;
            // gamma names visit the sealed inventory, with no caller namespace.
            let binding_work = (16 * graph.operations.len()
                + 2 * parts.physical.inventory.tensors.len()) as u64
                * (NAME as u64 + 64);
            let charge = admit_reader(
                &parts,
                bytes,
                work.checked_add(binding_work).ok_or(Error::Bounds)?,
            )?;
            let heads = bind_heads(&graph.operations, [&q.0, &k.0, &v.0])?;
            (charge, operation_indices(&graph.operations, heads.norms)?)
        };
        if codes.pins()? != code_pins {
            return Err(CapsuleError::Binding.into());
        }
        let (q_gamma, k_gamma) = {
            let operation = reader.begin_operation()?;
            let gammas = {
                let inspection = operation.inspect()?;
                let parts = inspection.parts();
                let ops = &parts.final_custody.original.plan().prefill.operations;
                (
                    read_gamma(&parts, &ops[gamma_ops[0]])?,
                    read_gamma(&parts, &ops[gamma_ops[1]])?,
                )
            };
            operation.commit()?;
            gammas
        };
        Ok(Self {
            q: Full::prepare(q, grids[0], code_pins, codes, plan, inputs[0])?,
            k: Narrow::prepare(k, grids[1], code_pins, codes, plan, inputs[1])?,
            v: Narrow::prepare(v, grids[2], code_pins, codes, plan, inputs[2])?,
            q_gamma,
            k_gamma,
            norm_operations: gamma_ops,
            horizon: AttemptHorizon {
                next: 0,
                limit: grids.iter().map(|grid| grid.batch_count() as usize).sum(),
            },
            #[cfg(test)]
            final_fault: None,
            charge,
        })
    }

    pub(in super::super::super::super) fn run(mut self) -> Result<QkvOutput<'p, 'r>, PairError> {
        let sources = [self.q.source, self.k.source, self.v.source];
        let q = self.q.run(
            &mut self.horizon,
            #[cfg(test)]
            None,
        )?;
        let q = norm_heads::<Q_HEADS, SIDE>(q, &self.q_gamma)?;
        let k = self.k.run(
            &mut self.horizon,
            #[cfg(test)]
            None,
        )?;
        let k = norm_heads::<1, WIDTH>(k, &self.k_gamma)?;
        let v = self.v.run(
            &mut self.horizon,
            #[cfg(test)]
            self.final_fault,
        )?;
        if self.horizon.next != self.horizon.limit {
            return Err(CapsuleError::Attempts.into());
        }
        Ok(QkvOutput {
            q,
            k,
            v,
            _source: sources,
            norm_operations: self.norm_operations,
            _charge: self.charge,
        })
    }
}

fn norm_heads<const HEADS: usize, const ROWS: usize>(
    words: Zeroizing<Inputs<ROWS>>,
    gamma: &Gamma,
) -> Result<Zeroizing<HeadWords<HEADS>>, PairError> {
    let mut output = Zeroizing::new([[[0; WIDTH]; POSITIONS]; HEADS]);
    for (head, rows) in output.iter_mut().enumerate() {
        for (row, input) in rows.iter_mut().zip(words.iter()) {
            rms_norm_bf16_row_into(&input[head * WIDTH..][..WIDTH], gamma.as_slice(), row)
                .map_err(|_| CapsuleError::Field)?;
        }
    }
    Ok(output)
}

fn unique<'a>(
    ops: &'a [ModelOperation],
    predicate: impl Fn(&ModelOperation) -> bool,
) -> Result<&'a ModelOperation, Error> {
    let mut found = ops.iter().filter(|op| predicate(op));
    let op = found.next().ok_or(Error::Binding)?;
    if found.next().is_some() {
        return Err(Error::Binding);
    }
    Ok(op)
}

pub(super) struct HeadEdges<'a> {
    norms: [&'a ModelOperation; 2],
    rotary: [&'a ModelOperation; 2],
    value: &'a ModelOperation,
}

fn operation_indices(
    ops: &[ModelOperation],
    selected: [&ModelOperation; 2],
) -> Result<[usize; 2], Error> {
    let index = |selected| {
        ops.iter()
            .position(|op| std::ptr::eq(op, selected))
            .ok_or(Error::Binding)
    };
    Ok([index(selected[0])?, index(selected[1])?])
}

pub(super) fn bind_heads<'a>(
    ops: &'a [ModelOperation],
    sources: [&RawTensor<'_>; 3],
) -> Result<HeadEdges<'a>, Error> {
    let consumer = |producer: &ModelOperation, operator, input_count, kind| {
        unique(ops, |op| {
            op.layer == producer.layer
                && op.operator == operator
                && op.state_kind == kind
                && op.inputs.len() == input_count
                && op.inputs.first() == Some(&producer.id)
        })
    };
    let heads = |source: &RawTensor<'_>, count| {
        let linear = ops.get(source.operation).ok_or(Error::Binding)?;
        if !matches!(source.graph, RawGraph::Prefill)
            || linear.layer != Some(0)
            || linear.operator != ModelOperator::Linear
            || linear.output_shape != [1, POSITIONS as u64, count * WIDTH as u64]
        {
            return Err(Error::Binding);
        }
        let heads = consumer(linear, ModelOperator::Reshape, 1, None)?;
        if heads.output_shape != [1, count, POSITIONS as u64, WIDTH as u64]
            || heads.attributes["layout"].as_str() != Some("batch_heads_sequence_feature")
        {
            return Err(Error::Binding);
        }
        Ok(heads)
    };
    let normalized = |head: &ModelOperation| {
        let norm = consumer(head, ModelOperator::RmsNorm, 1, None)?;
        if norm.output_shape != head.output_shape
            || raw_clear_producer::direct_norm_epsilon(norm)? != 0x358637bd
        {
            return Err(Error::Binding);
        }
        let rope = consumer(norm, ModelOperator::RotaryEmbedding, 2, None)?;
        Ok((norm, rope))
    };
    let (q, q_role) = normalized(heads(sources[0], Q_HEADS as u64)?)?;
    let (k, k_role) = normalized(heads(sources[1], 1)?)?;
    let v = heads(sources[2], 1)?;
    // Bind the shared semantic rotary descriptor. This does not authorize
    // interpreting its coefficient profile as D32 BF16 arithmetic.
    if q_role.attributes != k_role.attributes {
        return Err(Error::Binding);
    }
    for (norm, rope) in [(q, q_role), (k, k_role)] {
        if rope.output_shape != norm.output_shape
            || rope.inputs[1] != "input.positions"
            || rope.attributes["pairing"].as_str() != Some("split_half")
            || rope.attributes["position_policy"].as_str() != Some("sequential_absolute")
            || rope.attributes["rotary_dimensions"].as_u64() != Some(WIDTH as u64)
        {
            return Err(Error::Binding);
        }
    }
    consumer(q_role, ModelOperator::AttentionScores, 2, None)?;
    consumer(
        k_role,
        ModelOperator::KvCacheAppend,
        4,
        Some(StateKind::Key),
    )?;
    consumer(v, ModelOperator::KvCacheAppend, 4, Some(StateKind::Value))?;
    if q.attributes["weight"] == k.attributes["weight"] {
        return Err(Error::Binding);
    }
    Ok(HeadEdges {
        norms: [q, k],
        rotary: [q_role, k_role],
        value: v,
    })
}

fn read_gamma(parts: &RawRegistration<'_>, norm: &ModelOperation) -> Result<Gamma, Error> {
    let weight = norm.attributes["weight"].as_str().ok_or(Error::Binding)?;
    let mut matches = parts
        .physical
        .inventory
        .tensors
        .iter()
        .filter(|t| t.name == weight);
    let tensor = matches.next().ok_or(Error::Binding)?;
    if matches.next().is_some() {
        return Err(Error::Binding);
    }
    raw_clear_producer::check_norm_gamma(tensor, WIDTH, 2 * WIDTH)?;
    let backing = parts
        .physical
        .files
        .get(tensor.file)
        .ok_or(Error::Binding)?;
    let file = backing.file.as_ref().ok_or(Error::Binding)?;
    let original = backing.original.upgrade().ok_or(Error::Binding)?;
    if !Arc::ptr_eq(file, &original) {
        return Err(Error::Binding);
    }
    let start = data_start(file)?;
    let begin = start.checked_add(tensor.begin).ok_or(Error::Bounds)?;
    let end = start.checked_add(tensor.end).ok_or(Error::Bounds)?;
    if end > file.size() {
        return Err(Error::Bounds);
    }
    let mut bytes = Zeroizing::new([0; 2 * WIDTH]);
    file.read(begin, bytes.as_mut())
        .map_err(|_| Error::Binding)?;
    let mut gamma = Gamma::new([0; WIDTH]);
    for (word, bytes) in gamma.iter_mut().zip(bytes.chunks_exact(2)) {
        *word = u16::from_le_bytes([bytes[0], bytes[1]]);
        if *word & 0x7f80 == 0x7f80 {
            return Err(Error::Binding);
        }
    }
    Ok(gamma)
}

#[cfg(all(test, unix))]
#[path = "maverick_qkv_tests.rs"]
mod tests;
