//! Source-bound D32 rotary for the bounded generated prefill fixture.
//! The original descriptor stays Q30/libm. Only this explicit binding selects
//! the qualified D32 table and the existing split-half BF16 scalar kernel.
use super::super::super::super::super::RawReader;
use super::*;
use pllm_core::field_float::{rope_bf16_supplied_into, rope_bf16_supplied_work};
use pllm_models::{DecoderGraph, DecoderMode};
use sha2::{Digest, Sha256};

#[path = "maverick_scores.rs"]
pub(in super::super::super::super::super) mod scores;

const LAYOUT: &str = "batch_heads_sequence_feature";
const D32_PROFILE: &str = "pllm.numeric.rope.d32.rn32-coefficients.bf16-split-half.v1";
const SEMANTIC_PROFILE: &str = "pllm.numeric.rope.q30.libm.v1";
const POSITION_EDGE: &str = "input.positions";
const THETA: u64 = 10_000;
const ABSOLUTE_POSITIONS: [u64; POSITIONS] = [0, 1, 2, 3, 4, 5, 6, 7];
type Coefficients = [[[u16; WIDTH / 2]; 2]; POSITIONS];
// Replay with python -m benchmarks.research.maverick_rotary_fixture_oracle.
static COEFFICIENTS: Coefficients = include!("maverick_rotary_coefficients.in");
const TABLE_PIN: [u8; 32] = [
    0x4e, 0x02, 0xf1, 0x8d, 0x9d, 0xf3, 0xa0, 0xcd, 0x1d, 0xb1, 0x70, 0x58, 0xd1, 0x54, 0x56, 0x03,
    0x69, 0x18, 0x0b, 0xde, 0x02, 0x4e, 0x8a, 0xe5, 0x8a, 0xb5, 0x7a, 0x55, 0x61, 0xc2, 0x02, 0xe3,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super::super::super::super) struct RotarySpec<'a> {
    pub(in super::super::super::super::super) positions: [u64; POSITIONS],
    pub(in super::super::super::super::super) layout: &'a str,
    pub(in super::super::super::super::super) numeric_profile: &'a str,
    pub(in super::super::super::super::super) table_pin: [u8; 32],
}

impl RotarySpec<'static> {
    pub(in super::super::super::super::super) const fn generated_prefill() -> Self {
        Self {
            positions: ABSOLUTE_POSITIONS,
            layout: LAYOUT,
            numeric_profile: D32_PROFILE,
            table_pin: TABLE_PIN,
        }
    }
}

struct RotaryBinding<'r> {
    reader: &'r RawReader,
    spec: RotarySpec<'static>,
    norm_operations: [usize; 2],
    rotary_operations: [usize; 2],
}

pub(in super::super::super::super::super) struct RotaryRequest<'p, 'r, 'i> {
    prefix: QkvRequest<'p, 'r, 'i>,
    binding: RotaryBinding<'r>,
    _scratch: OwnedExternalCharge,
}

pub(in super::super::super::super::super) struct RotaryOutput<'p, 'r> {
    words: QkvOutput<'p, 'r>,
    binding: RotaryBinding<'r>,
    _charge: OwnedExternalCharge,
}

impl RotaryOutput<'_, '_> {
    pub(in super::super::super::super::super) fn query(&self) -> &HeadWords<Q_HEADS> {
        self.words.query()
    }

    pub(in super::super::super::super::super) fn key(&self) -> &HeadWords<1> {
        self.words.key()
    }

    pub(in super::super::super::super::super) fn value(&self) -> &HeadWords<1> {
        self.words.value()
    }
}

// Logical envelope: one zeroizing result row, two duplicated public
// coefficient rows, and fixed binding/validation and call controls. Neither
// the static coefficient table nor the already charged prefix is copied here.
const SCRATCH_BYTES: usize = 8 * size_of::<[u16; WIDTH]>() + 4096;

fn rotary_quote(operation_count: usize) -> Result<u64, Error> {
    let row_work = rope_bf16_supplied_work(WIDTH).map_err(|_| Error::Bounds)?;
    // Independent of the prefix quote: bounded edge scans, table SHA-256,
    // duplication, row copies/wipes and fixed controls. No CPU/stack claim.
    let binding_work = operation_count
        .checked_mul(16 * (NAME + 64))
        .ok_or(Error::Bounds)?;
    let work = (HEAD_NORMS * row_work + 2 * SCRATCH_BYTES + 64 * size_of::<Coefficients>())
        .checked_add(binding_work)
        .ok_or(Error::Bounds)?;
    u64::try_from(work).map_err(|_| Error::Bounds)
}

impl<'p, 'r, 'i> RotaryRequest<'p, 'r, 'i> {
    pub(in super::super::super::super::super) fn admit(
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
        let (binding, scratch) = {
            let inspection = reader.inspect_idle()?;
            let parts = inspection.parts();
            let graph = &parts.final_custody.original.plan().prefill;
            let charge =
                admit_reader(&parts, SCRATCH_BYTES, rotary_quote(graph.operations.len())?)?;
            check_table(spec, &COEFFICIENTS)?;
            let heads = bind_heads(&graph.operations, sources.map(|source| &source.0))?;
            let binding = bind_rotary(reader, graph, heads)?;
            (binding, charge)
        };
        let prefix = QkvRequest::admit(sources, origins, code_pins, codes, norm)?;
        Ok(Self {
            prefix,
            binding,
            _scratch: scratch,
        })
    }

    pub(in super::super::super::super::super) fn run(
        self,
    ) -> Result<RotaryOutput<'p, 'r>, PairError> {
        let Self {
            prefix,
            binding,
            _scratch,
        } = self;
        binding.finish(prefix.run()?, _scratch)
    }
}

fn check_table(spec: RotarySpec<'_>, table: &Coefficients) -> Result<(), Error> {
    if spec != RotarySpec::generated_prefill() {
        return Err(Error::Binding);
    }
    let mut digest = Sha256::new();
    for word in table.iter().flatten().flatten() {
        digest.update(word.to_le_bytes());
    }
    let actual: [u8; 32] = digest.finalize().into();
    if actual != TABLE_PIN {
        return Err(Error::Binding);
    }
    Ok(())
}

fn bind_rotary<'r>(
    reader: &'r RawReader,
    graph: &DecoderGraph,
    heads: HeadEdges<'_>,
) -> Result<RotaryBinding<'r>, Error> {
    if graph.mode != DecoderMode::Prefill
        || graph.batch != 1
        || graph.query_sequence != POSITIONS as u64
    {
        return Err(Error::Binding);
    }
    for (norm, rotary) in heads.norms.into_iter().zip(heads.rotary) {
        let attrs = rotary.attributes.as_object().ok_or(Error::Binding)?;
        if rotary.inputs.as_slice() != [norm.id.as_str(), POSITION_EDGE]
            || attrs.len() != 8
            || rotary.attributes["theta"].as_u64() != Some(THETA)
            || rotary.attributes["rotary_dimensions"].as_u64() != Some(WIDTH as u64)
            || rotary.attributes["coefficient_profile"].as_str() != Some(SEMANTIC_PROFILE)
            || rotary.attributes["pairing"].as_str() != Some("split_half")
            || rotary.attributes["position_policy"].as_str() != Some("sequential_absolute")
            || rotary.attributes["input_layout"].as_str() != Some(LAYOUT)
            || rotary.attributes["output_layout"].as_str() != Some(LAYOUT)
            || rotary.attributes["tail_policy"].as_str() != Some("unchanged")
        {
            return Err(Error::Binding);
        }
    }
    Ok(RotaryBinding {
        reader,
        spec: RotarySpec::generated_prefill(),
        norm_operations: operation_indices(&graph.operations, heads.norms)?,
        rotary_operations: operation_indices(&graph.operations, heads.rotary)?,
    })
}

impl<'r> RotaryBinding<'r> {
    fn finish<'p>(
        self,
        mut words: QkvOutput<'p, 'r>,
        mut charge: OwnedExternalCharge,
    ) -> Result<RotaryOutput<'p, 'r>, PairError> {
        if words.norm_operations != self.norm_operations
            || words
                ._source
                .iter()
                .any(|source| !std::ptr::eq(source.0.reader, self.reader))
        {
            return Err(Error::Binding.into());
        }
        let work = rope_bf16_supplied_work(WIDTH).map_err(|_| Error::Bounds)?;
        let mut rotated = Zeroizing::new([0; WIDTH]);
        for (slot, position) in self.spec.positions.into_iter().enumerate() {
            let [cos, sin] = &COEFFICIENTS[position as usize];
            let duplicate = |half: &[u16; WIDTH / 2]| {
                std::array::from_fn::<_, WIDTH, _>(|i| half[i % (WIDTH / 2)])
            };
            let (cos, sin) = (duplicate(cos), duplicate(sin));
            for head in words.q.iter_mut().chain(words.k.iter_mut()) {
                let row = &mut head[slot];
                rope_bf16_supplied_into(row, &cos, &sin, rotated.as_mut(), work)
                    .map_err(|_| CapsuleError::Field)?;
                row.copy_from_slice(rotated.as_slice());
            }
        }
        drop(rotated);
        // The prefix keeps its existing charge and V owner. Retire only the
        // rotary scratch, leaving the additional binding charged with the result.
        charge
            .resize_payload(size_of::<RotaryBinding<'r>>())
            .map_err(|_| Error::Bounds)?;
        Ok(RotaryOutput {
            words,
            binding: self,
            _charge: charge,
        })
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_rotary_tests.rs"]
mod tests;
