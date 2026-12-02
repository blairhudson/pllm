//! Inactive extraction scaffolding. No production caller, grant, or tariff.
//!
//! UNPRICED: actual execution, certificate acquisition, first query, all typed
//! factory/transport/residual sites, and eventual original-root handoff. Usage
//! below is only the bounded_index logical meter, never a CPU or K/V/P quote.
//! TestCover is deliberately NOT a source authority or production reservation.
//! Finite backing bound excludes external test telemetry (Rc/RefCell/Vec).
//! Only first outer payload has a prospective, separate same-root test allowance;
//! this is not a full phase, work, controller, cleanup or production-fit quote.
//!
//! Frozen source-site families for later pricing (none priced here):
//! - checked_for/finite: borrowed plan/operation/input/object iterators, usize and
//!   u128 checked Option endpoints, FiniteBounds and Result residuals;
//! - attribute/preceding_width/existing: real serde map::Iter, reverse slice Iter,
//!   borrowed String/str/value endpoints, cached Option<usize>, Usage, Ordering;
//! - empty_pair_vec: ExactBuffer<Pair> construction and empty-prefix transfer,
//!   staged Vec<Pair>, exact-capacity check, and constructor error mapping;
//! - weight/bias: ShapeSpec/array/closure captures, nested exact_box<u8/usize>
//!   ExactBuffer prefixes, Box/Vec/String transports and owned FromUtf8Error;
//! - commit: Ready/Option<Pair>, String/Vec headers, old Vec and incoming equal
//!   name, mem::replace endpoints and actual retirement under retained cover;
//! - order/count/finish: heapsort/SortState/callback/Key endpoints, checked usize
//!   products/sums, simultaneous outer owners, pop/push/reverse and return;
//! - finished registry inventory: phase/count witness in actual owner layout;
//!   phase checks, borrowed capacity walk, checked byte totals and result are
//!   UNPRICED, not part of the existing owner work;
//! - every fallible site: concrete Result<T,E>, Result<Infallible,E>,
//!   ControlFlow<Result<Infallible,E>,T>, caller/map/receive and retained owners.
//! - custody: actual TestCover ABI only; original-root continuation ABI, refusal
//!   tail and Collection handoff remain absent/HOLD, not guessed scalar rows.

use super::{MAX_PUBLIC_SOURCE_VALUES, MAX_VALUES, WeightMode};
use crate::bounded_index::{self, ExactBuffer, Usage, keyed::Key};
use pllm_models::{DecoderPlan, ModelOperation, ModelOperator as Op};
use pllm_garble::shared_allocation::{OwnedBudget, OwnedExternalCharge};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

type Pair = (String, Vec<usize>);

// Reusable initialized-prefix mechanics, not a second projection driver/owner.
// Factories remain ExactBuffer at the existing staged/deferred boundaries; these
// leaves neither allocate nor retire enclosing owners or issue authority.
pub(super) mod initialized_pairs {
    pub(in crate::replicated_decoder) use crate::bounded_index::flat_registry::initialized_pairs::{
        compare, first_equal, push_from,
    };

    // Cached ordinal comes from the unchanged initialized prefix. Return old
    // value to caller custody; first stored key and its backing remain untouched.
    pub(super) fn replace_value<V>(rows: &mut [(String, V)], index: usize, value: V) -> V {
        std::mem::replace(&mut rows[index].1, value)
    }

    // Caller supplies an empty exact destination AFTER its deferred factory and
    // overlap checkpoint. n pops + n pushes + floor(n/2) reverse swaps, no clones,
    // growth, allocation or child retirement. Old outer retirement stays caller's.
    pub(super) fn ordered_transfer<T>(source: &mut Vec<T>, destination: &mut Vec<T>) {
        assert!(destination.is_empty());
        assert_eq!(destination.capacity(), source.len());
        while let Some(row) = source.pop() { destination.push(row); }
        destination.reverse();
    }
}

// All semantic locals cross nested macro boundaries explicitly. No helper
// implicitly captures a local introduced by a different expansion.
macro_rules! storage {
    (legacy, attribute, $op:ident, $key:literal) => {
        $op.attributes.get($key).and_then(|v| v.as_str())
    };
    (sequence, attribute, $op:ident, $key:literal) => {
        attribute(&$op.attributes, $key)
    };
    (legacy, init, $plan:ident, $certificate:ident, $cover:ident) => { BTreeMap::new() };
    (sequence, init, $plan:ident, $certificate:ident, $cover:ident) => {
        ProjectionOwners::new($certificate.checked_for($plan)?, $cover)?
    };
    (legacy, known_init) => { BTreeMap::new() };
    (sequence, known_init) => { 0usize };
    (legacy, dims, $($d:expr),+) => { vec![$($d),+] };
    (sequence, dims, $a:expr) => { ShapeSpec { dims: [$a, 0], rank: 1 } };
    (sequence, dims, $a:expr, $b:expr) => { ShapeSpec { dims: [$a, $b], rank: 2 } };
    (legacy, linear_dims, $a:expr, $b:expr) => { vec![$a, $b,] };
    (sequence, linear_dims, $a:expr, $b:expr) => { ShapeSpec { dims: [$a, $b], rank: 2 } };
    (legacy, input, $known:ident, $op:ident, $plan:ident, $shapes:ident) => {
        *$known.get(&$op.inputs[0]).ok_or("missing linear input")?
    };
    (sequence, input, $known:ident, $op:ident, $plan:ident, $shapes:ident) => {
        preceding_width(&$plan.prefill.operations[..$known], &$op.inputs[0],
            &mut $shapes.lookup_usage).ok_or("missing linear input")?
    };
    (legacy, weight, $shapes:ident, $name:ident, $shape:ident, $s:ident) => {
        if $shapes.get($name).is_some_and(|$s| $s != &$shape) {
            return Err("conflicting replicated source shape".into());
        }
        $shapes.insert($name.into(), $shape);
    };
    (sequence, weight, $shapes:ident, $name:ident, $shape:ident, $s:ident) => {
        $shapes.weight($name, $shape)?;
    };
    (legacy, bias, $shapes:ident, $name:ident, $op:ident) => {
        $shapes.insert($name.into(), vec![*$op.output_shape.last().unwrap() as usize]);
    };
    (sequence, bias, $shapes:ident, $name:ident, $op:ident) => {
        $shapes.bias($name, || *$op.output_shape.last().unwrap() as usize)?;
    };
    (legacy, complete, $known:ident, $op:ident) => {
        $known.insert($op.id.clone(), *$op.output_shape.last().unwrap() as usize);
    };
    (sequence, complete, $known:ident, $op:ident) => {
        let _ = *$op.output_shape.last().unwrap() as usize;
        $known += 1;
    };
    (legacy, order, $shapes:ident) => {};
    (sequence, order, $shapes:ident) => { $shapes.order()?; };
    (legacy, values, $shapes:ident) => { $shapes.values() };
    (sequence, values, $shapes:ident) => { $shapes.work.iter().map(|pair| &pair.1) };
    (legacy, projected, $shapes:ident, $count:ident, $vocabulary:ident) => {
        Ok(($shapes, $vocabulary))
    };
    (sequence, projected, $shapes:ident, $count:ident, $vocabulary:ident) => {
        Ok(PendingProjection::new($shapes,
            $count.expect("checked surviving source words"), $vocabulary))
    };
}

// Whole function item, not a block relying on invocation-local hygiene.
// certificate/cover are syntax placeholders unused by the legacy expansion.
macro_rules! shape_driver {
    ($emit:ident, $strategy:ident, $function:ident,
     ($plan:ident, $weights:ident $(, $arg:ident : $ty:ty)*), $result:ty,
     ($vocabulary:ident, $shapes:ident, $known:ident, $op:ident,
      $name:ident, $shape:ident, $count:ident, $total:ident, $n:ident,
      $d:ident, $s:ident), $certificate:ident, $cover:ident) => {
        $emit! {
            fn $function($plan: &DecoderPlan, $weights: WeightMode $(, $arg: $ty)*) -> $result {
                let $vocabulary = $plan.prefill.operations.iter()
                    .find(|$op| $op.operator == Op::OutputHead)
                    .ok_or("missing complete head")?.output_shape[1] as usize;
                let mut $shapes = storage!($strategy, init, $plan, $certificate, $cover);
                let mut $known = storage!($strategy, known_init);
                for $op in &$plan.prefill.operations {
                    if let Some($name) = storage!($strategy, attribute, $op, "weight") {
                        let $shape = match $op.operator {
                            Op::GeluErf | Op::Tanh | Op::AttentionMask => return Err("source-FP32 operators have no replicated decoder source contract".into()),
                            Op::TokenLookup => storage!($strategy, dims, $vocabulary, *$op.output_shape.last().unwrap() as usize),
                            Op::RmsNorm => storage!($strategy, dims, *$op.output_shape.last().unwrap() as usize),
                            Op::Linear | Op::OutputHead => storage!($strategy, linear_dims,
                                *$op.output_shape.last().unwrap() as usize,
                                storage!($strategy, input, $known, $op, $plan, $shapes)),
                            _ => return Err("unsupported replicated source operator".into()),
                        };
                        storage! { $strategy, weight, $shapes, $name, $shape, $s }
                    }
                    if let Some($name) = storage!($strategy, attribute, $op, "bias") {
                        storage! { $strategy, bias, $shapes, $name, $op }
                    }
                    storage! { $strategy, complete, $known, $op }
                }
                storage! { $strategy, order, $shapes }
                let $count = storage!($strategy, values, $shapes).try_fold(0usize, |$total, $shape| {
                    let $n = $shape.iter().try_fold(1usize, |$n, $d| $n.checked_mul(*$d))?;
                    $total.checked_add($n)
                });
                if $count.is_none_or(|$n| {
                    $n > if $weights == WeightMode::Public { MAX_PUBLIC_SOURCE_VALUES } else { MAX_VALUES }
                }) {
                    return Err("replicated source payload limit".into());
                }
                storage! { $strategy, projected, $shapes, $count, $vocabulary }
            }
        }
    };
}

macro_rules! emit_item { ($item:item) => { $item }; }
shape_driver!(emit_item, legacy, legacy_projection, (plan, weights),
    Result<(BTreeMap<String, Vec<usize>>, usize), String>,
    (vocabulary, shapes, known, op, name, shape, count, total, n, d, s), unused, unused);
shape_driver!(emit_item, sequence, sequence_pending_projection,
    (plan, weights, certificate: Certificate, cover: TestCover),
    Result<PendingProjection, ProjectionError>,
    (vocabulary, shapes, known, op, name, shape, count, total, n, d, s), certificate, cover);

// Compatibility entry for finished-owner tests. The shared driver itself stops
// before the final factory, outer overlap, retirement and finish/count witness.
fn sequence_projection(
    plan: &DecoderPlan, weights: WeightMode, certificate: Certificate, cover: TestCover,
) -> Result<(ProjectionOwners, usize), ProjectionError> {
    sequence_pending_projection(plan, weights, certificate, cover)?.finish()
}

// Private fields prevent intervening callers from changing sorted work or its
// checked count. Moving this owner carries the same TestCover; dropping it needs
// neither a final allocation nor a finished-registry witness.
mod pending {
    use super::{ProjectionError, ProjectionOwners};

    pub(super) struct PendingProjection {
        owners: ProjectionOwners,
        source_words: usize,
        vocabulary: usize,
    }

    impl PendingProjection {
        pub(super) fn new(owners: ProjectionOwners, source_words: usize, vocabulary: usize) -> Self {
            Self { owners, source_words, vocabulary }
        }

        pub(super) fn finish(self) -> Result<(ProjectionOwners, usize), ProjectionError> {
            let Self { mut owners, source_words, vocabulary } = self;
            owners.finish(source_words)?;
            Ok((owners, vocabulary))
        }
    }
}
use pending::PendingProjection;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProjectionError {
    Semantic(&'static str),
    Storage(bounded_index::Error),
    BoundOverflow,
    FirstOuterReservation,
    Injected,
    Phase,
}
impl From<&'static str> for ProjectionError {
    fn from(value: &'static str) -> Self { Self::Semantic(value) }
}
impl From<bounded_index::Error> for ProjectionError {
    fn from(value: bounded_index::Error) -> Self { Self::Storage(value) }
}

#[derive(Clone, Copy)]
struct ShapeSpec { dims: [usize; 2], rank: usize }

/// Test-supplied immutable-domain premises, NOT an unknown-M admission route.
/// Dimension VALUES are deliberately absent. Caller certifies operation/name/ID/
/// attribute bounds and existing well-formed shape/input premises beforehand.
#[derive(Clone, Copy)]
struct Certificate { operations: usize, name_bytes: usize, id_bytes: usize, attributes: usize }

#[derive(Debug)]
struct FiniteBounds {
    candidates: usize,
    comparisons: u128,
    sort_work: u128,
    backing: u128,
    attribute_successors: u128,
    known_comparisons: u128,
}
impl Certificate {
    // Only first ExactBuffer<Pair> backing; no observed capacity or full phase.
    fn first_outer_payload_bytes(self) -> Result<usize, ProjectionError> {
        self.operations.checked_mul(2)
            .and_then(|count| count.checked_mul(std::mem::size_of::<Pair>()))
            .ok_or(ProjectionError::BoundOverflow)
    }

    // This domain check is also UNPRICED test scaffolding. It grants nothing.
    fn checked_for(self, plan: &DecoderPlan) -> Result<Self, ProjectionError> {
        if plan.prefill.operations.len() > self.operations { return Err(ProjectionError::BoundOverflow); }
        for op in &plan.prefill.operations {
            if op.id.len() > self.id_bytes || op.inputs.iter().any(|s| s.len() > self.id_bytes) {
                return Err(ProjectionError::BoundOverflow);
            }
            if let Some(object) = op.attributes.as_object() {
                if object.len() > self.attributes { return Err(ProjectionError::BoundOverflow); }
                for key in ["weight", "bias"] {
                    if object.get(key).and_then(|v| v.as_str()).is_some_and(|s| s.len() > self.name_bytes) {
                        return Err(ProjectionError::BoundOverflow);
                    }
                }
            }
        }
        Ok(self)
    }

    // Fixed checked scalar DAG. Finite bounds only, NOT complete body/query price.
    fn finite(self) -> Result<FiniteBounds, ProjectionError> {
        let overflow = ProjectionError::BoundOverflow;
        let m = self.operations.checked_mul(2).ok_or(overflow)?;
        let e = m as u128;
        let n = self.operations as u128;
        let comparisons = bounded_index::sort_comparison_bound(m)?;
        let sort_work = comparisons.checked_mul((self.name_bytes as u128).checked_add(4).ok_or(overflow)?)
            .and_then(|x| x.checked_add(e)).ok_or(overflow)?;
        let backing = e.checked_mul(2).and_then(|x| x.checked_mul(std::mem::size_of::<Pair>() as u128))
            .and_then(|x| x.checked_add(e.checked_mul(self.name_bytes as u128)?))
            .and_then(|x| x.checked_add(e.checked_mul(2)?.checked_mul(std::mem::size_of::<usize>() as u128)?))
            .ok_or(overflow)?;
        let attribute_successors = e.checked_mul((self.attributes as u128).checked_add(1).ok_or(overflow)?).ok_or(overflow)?;
        let previous = if n == 0 { 0 } else { n - 1 };
        let known_comparisons = n.checked_mul(previous).ok_or(overflow)? / 2;
        // Check comparison-span envelopes before invoking unchecked Usage adds.
        let known_span = known_comparisons.checked_mul((self.id_bytes as u128).checked_add(1).ok_or(overflow)?).ok_or(overflow)?;
        let shape_comparisons = e.checked_mul(if e == 0 { 0 } else { e - 1 }).ok_or(overflow)? / 2;
        let shape_span = shape_comparisons.checked_mul((self.name_bytes as u128).checked_add(1).ok_or(overflow)?).ok_or(overflow)?;
        known_span.checked_add(shape_span).ok_or(overflow)?;
        known_comparisons.checked_add(shape_comparisons).ok_or(overflow)?;
        Ok(FiniteBounds { candidates: m, comparisons, sort_work, backing, attribute_successors, known_comparisons })
    }
}

fn attribute<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    let object = value.as_object()?;
    let mut iter: serde_json::map::Iter<'a> = object.iter();
    while let Some((name, value)) = iter.next() {
        if name.len() == key.len() && name.as_bytes() == key.as_bytes() {
            return value.as_str();
        }
    }
    None
}

fn preceding_width(prefix: &[ModelOperation], input: &str, usage: &mut Usage) -> Option<usize> {
    for op in prefix.iter().rev() {
        usage.comparisons += 1;
        if op.id.as_str().compare(&input, usage).is_eq() {
            return Some(*op.output_shape.last().unwrap() as usize);
        }
    }
    None
}

#[derive(Default)]
struct Observations {
    events: Vec<(&'static str, usize, usize)>,
    last_outer_vec_ptr: Option<*const Pair>,
    searches: usize,
    cover_drops: usize,
    fail: Option<&'static str>,
    panic: Option<&'static str>,
    // Observer owns only Budget handle, never a second payload charge.
    budget: Option<OwnedBudget>,
    baseline_bytes: usize,
    sponsor_bytes: usize,
    first_outer_bytes: usize,
    root_id: usize,
    budget_samples: Vec<(&'static str, usize, usize)>,
}
// Independent finite fixture capacity boundary, including payload AND controls.
// NOT a projection resource quote, query/work tariff, security grant or RSS bound.
const TEST_SPONSOR_PAYLOAD_BYTES: usize = 1 << 20;

// Move-only external charge acquired by test harness BEFORE factories. Ordinary
// payload fields in ProjectionOwners retire first; this actual charge retires last.
struct TestCover {
    observations: Rc<RefCell<Observations>>,
    // Separate first-outer allowance; the original fixture sponsor is unchanged
    // and continues to cover later live owners, transports and control fixtures.
    first_outer_charge: Option<OwnedExternalCharge>,
    charge: OwnedExternalCharge,
}
impl TestCover {
    fn observe(&self, site: &'static str) {
        let mut trace = self.observations.borrow_mut();
        let observer = trace.budget.as_ref().expect("real test sponsor");
        assert!(self.charge.is_for(observer.budget()));
        let root_id = std::ptr::from_ref(self.charge.budget()) as usize;
        let used = observer.budget().used_bytes();
        assert_eq!(root_id, trace.root_id);
        assert_eq!(self.charge.charged_bytes(), trace.sponsor_bytes);
        let first_outer_bytes = self.first_outer_charge.as_ref().map_or(0, |charge| {
            assert!(charge.is_for(observer.budget()));
            charge.charged_bytes()
        });
        assert_eq!(first_outer_bytes, trace.first_outer_bytes);
        assert_eq!(used, trace.baseline_bytes + trace.sponsor_bytes + first_outer_bytes);
        trace.budget_samples.push((site, root_id, used));
    }
}
impl Drop for TestCover {
    fn drop(&mut self) {
        self.observe("cover-after-children");
        self.observations.borrow_mut().cover_drops += 1;
        // No reacquisition/refund protocol here: charge's ordinary Drop releases
        // reservation after this callback and after preceding payload fields.
    }
}

// Actual partial owners; nested exact_box's ExactBuffer<T> remains a helper local
// under the still-live TestCover, not falsely described as already in this enum.
enum ChildStage {
    Empty,
    OuterVec(Vec<Pair>),
    WeightDimsBox(Box<[usize]>),
    WeightDims(Vec<usize>),
    WeightNameBox { dims: Vec<usize>, bytes: Box<[u8]> },
    WeightNameBytes { dims: Vec<usize>, bytes: Vec<u8> },
    BiasNameBox(Box<[u8]>),
    BiasNameBytes(Vec<u8>),
    BiasName(String),
    BiasDimsBox { name: String, dims: Box<[usize]> },
    Ready(Pair),
    Utf8Failure { error: std::string::FromUtf8Error, dims: Option<Vec<usize>> },
}

#[derive(Debug, Eq, PartialEq)]
struct RegistryInventory {
    unique_rows: usize,
    outer_capacity_bytes: usize,
    child_capacity_bytes: usize,
    source_words: usize,
}

struct ProjectionOwners {
    work: Vec<Pair>,
    final_seq: Vec<Pair>,
    stage: ChildStage,
    replacement_old_vec: Option<Vec<usize>>,
    incoming_pair: Option<Pair>,
    incoming_name: Option<String>,
    bounds: FiniteBounds,
    lookup_usage: Usage,
    sort_usage: Usage,
    // None until finish succeeds, including the existing finish checkpoint.
    finished_source_words: Option<usize>,
    // Last: actual ordinary payload fields retire before test continuation.
    cover: TestCover,
}
impl ProjectionOwners {
    fn new(certificate: Certificate, mut cover: TestCover) -> Result<Self, ProjectionError> {
        let first_outer_payload_bytes = certificate.first_outer_payload_bytes()?;
        let bounds = certificate.finite()?;
        // Reserve from the existing root BEFORE any first-outer factory entry.
        // Requested payload comes only from checked certificate arithmetic.
        let charge = cover.observations.borrow().budget.as_ref().expect("real test sponsor")
            .charge_external(first_outer_payload_bytes)
            .map_err(|_| ProjectionError::FirstOuterReservation)?;
        cover.observations.borrow_mut().first_outer_bytes = charge.charged_bytes();
        cover.first_outer_charge = Some(charge);
        let mut owners = Self {
            work: Vec::new(), final_seq: Vec::new(), stage: ChildStage::Empty,
            replacement_old_vec: None, incoming_pair: None, incoming_name: None,
            bounds, lookup_usage: Usage::default(), sort_usage: Usage::default(),
            finished_source_words: None, cover,
        };
        owners.work = owners.empty_pair_vec(owners.bounds.candidates)?;
        Ok(owners)
    }

    fn checkpoint(&self, event: &'static str) -> Result<(), ProjectionError> {
        self.cover.observe(event);
        let mut trace = self.cover.observations.borrow_mut();
        trace.events.push((event, self.work.len(), self.final_seq.capacity()));
        assert_ne!(trace.panic, Some(event), "external test seam");
        if trace.fail == Some(event) { return Err(ProjectionError::Injected); }
        Ok(())
    }

    fn empty_pair_vec(&mut self, count: usize) -> Result<Vec<Pair>, ProjectionError> {
        self.checkpoint("outer-before-new")?;
        let exact = ExactBuffer::new(count)?;
        self.stage = ChildStage::OuterVec(exact.into_initialized_vec());
        // Keep the transferred owner under cover through verification and refusal.
        let ChildStage::OuterVec(result) = &self.stage else { unreachable!() };
        if !result.is_empty() || result.capacity() != count {
            return Err(bounded_index::Error::Capacity.into());
        }
        self.cover.observations.borrow_mut().last_outer_vec_ptr = Some(result.as_ptr());
        self.checkpoint("outer-vec")?;
        let ChildStage::OuterVec(result) = self.take_stage() else { unreachable!() };
        Ok(result)
    }

    fn take_stage(&mut self) -> ChildStage {
        std::mem::replace(&mut self.stage, ChildStage::Empty)
    }

    fn existing(&mut self, name: &str) -> Option<usize> {
        self.cover.observations.borrow_mut().searches += 1;
        initialized_pairs::first_equal(&self.work, name, &mut self.lookup_usage)
    }

    fn weight(&mut self, name: &str, spec: ShapeSpec) -> Result<(), ProjectionError> {
        if self.finished_source_words.is_some() { return Err(ProjectionError::Phase); }
        self.checkpoint("weight-before-dims")?;
        self.stage = ChildStage::WeightDimsBox(bounded_index::exact_box(spec.rank, |i| spec.dims[i])?);
        self.checkpoint("weight-dims-box")?;
        let ChildStage::WeightDimsBox(dims) = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::WeightDims(dims.into_vec());
        let existing = self.existing(name); // ONE lookup; carried through commit.
        if let (Some(index), ChildStage::WeightDims(dims)) = (existing, &self.stage) {
            if self.work[index].1 != *dims {
                return Err("conflicting replicated source shape".into());
            }
        }
        self.checkpoint("weight-before-name")?;
        // Earlier dimensions stay staged during nested exact_box prefix/error.
        let bytes = bounded_index::exact_box(name.len(), |i| name.as_bytes()[i])?;
        let ChildStage::WeightDims(dims) = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::WeightNameBox { dims, bytes };
        self.checkpoint("weight-name-box")?;
        let ChildStage::WeightNameBox { dims, bytes } = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::WeightNameBytes { dims, bytes: bytes.into_vec() };
        self.checkpoint("weight-name-bytes")?;
        let ChildStage::WeightNameBytes { dims, bytes } = self.take_stage() else { unreachable!() };
        // Keep previous child installed while UTF-8's Result owns/moves bytes.
        self.stage = ChildStage::WeightDims(dims);
        let converted = String::from_utf8(bytes);
        let ChildStage::WeightDims(dims) = self.take_stage() else { unreachable!() };
        self.stage = match converted {
            Ok(name) => ChildStage::Ready((name, dims)),
            Err(error) => ChildStage::Utf8Failure { error, dims: Some(dims) },
        };
        self.commit(existing)
    }

    fn bias(&mut self, name: &str, width: impl FnOnce() -> usize) -> Result<(), ProjectionError> {
        if self.finished_source_words.is_some() { return Err(ProjectionError::Phase); }
        self.checkpoint("bias-before-name")?;
        self.stage = ChildStage::BiasNameBox(bounded_index::exact_box(name.len(), |i| name.as_bytes()[i])?);
        self.checkpoint("bias-name-box")?;
        let ChildStage::BiasNameBox(bytes) = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::BiasNameBytes(bytes.into_vec());
        self.checkpoint("bias-name-bytes")?;
        let ChildStage::BiasNameBytes(bytes) = self.take_stage() else { unreachable!() };
        self.stage = match String::from_utf8(bytes) {
            Ok(name) => ChildStage::BiasName(name),
            Err(error) => ChildStage::Utf8Failure { error, dims: None },
        };
        if matches!(self.stage, ChildStage::Utf8Failure { .. }) {
            return Err(ProjectionError::Storage(bounded_index::Error::Capacity));
        }
        self.checkpoint("bias-before-dims")?;
        let last = width();
        let dims = bounded_index::exact_box(1, |_| last)?;
        let ChildStage::BiasName(owned_name) = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::BiasDimsBox { name: owned_name, dims };
        self.checkpoint("bias-dims-box")?;
        let ChildStage::BiasDimsBox { name: owned_name, dims } = self.take_stage() else { unreachable!() };
        self.stage = ChildStage::Ready((owned_name, dims.into_vec()));
        let existing = self.existing(name);
        self.commit(existing)
    }

    fn commit(&mut self, existing: Option<usize>) -> Result<(), ProjectionError> {
        if matches!(self.stage, ChildStage::Utf8Failure { .. }) {
            return Err(ProjectionError::Storage(bounded_index::Error::Capacity));
        }
        self.checkpoint("ready")?;
        let ChildStage::Ready(pair) = self.take_stage() else { unreachable!() };
        if let Some(index) = existing {
            let (name, dims) = pair;
            self.incoming_name = Some(name);
            self.replacement_old_vec = Some(initialized_pairs::replace_value(&mut self.work, index, dims));
            self.checkpoint("replacement-old")?;
            drop(self.incoming_name.take());
            drop(self.replacement_old_vec.take());
        } else {
            self.incoming_pair = Some(pair);
            self.checkpoint("incoming-pair")?;
            // Certificate E=2N dominates births. No reallocation or second search.
            initialized_pairs::push_from(&mut self.work, &mut self.incoming_pair);
        }
        Ok(())
    }

    fn order(&mut self) -> Result<(), ProjectionError> {
        if self.finished_source_words.is_some() { return Err(ProjectionError::Phase); }
        self.checkpoint("before-sort")?;
        bounded_index::heapsort(&mut self.work, &mut self.sort_usage,
            |a, b, usage| initialized_pairs::compare(&a.0, &b.0, usage));
        debug_assert!(self.sort_usage.comparisons <= self.bounds.comparisons);
        debug_assert!(self.sort_usage.work <= self.bounds.sort_work);
        Ok(())
    }

    // source_words comes from the driver's checked surviving-row fold.
    fn finish(&mut self, source_words: usize) -> Result<(), ProjectionError> {
        if self.finished_source_words.is_some() || !matches!(self.stage, ChildStage::Empty)
            || self.final_seq.capacity() != 0 || self.replacement_old_vec.is_some()
            || self.incoming_pair.is_some() || self.incoming_name.is_some()
        {
            return Err(ProjectionError::Phase);
        }
        if self.work.capacity() != self.work.len() {
            self.final_seq = self.empty_pair_vec(self.work.len())?;
            self.checkpoint("outer-overlap")?;
            initialized_pairs::ordered_transfer(&mut self.work, &mut self.final_seq);
            // Retire actual old empty outer owner only after the transfer.
            drop(std::mem::replace(&mut self.work, std::mem::take(&mut self.final_seq)));
            self.checkpoint("finished")?;
        }
        self.finished_source_words = Some(source_words);
        Ok(())
    }

    // Observation only: no reservation or retirement authority. Count is read
    // from the finish witness, never re-derived from dimension values.
    fn registry_inventory(&self) -> Result<RegistryInventory, ProjectionError> {
        let source_words = self.finished_source_words.ok_or(ProjectionError::Phase)?;
        let outer_capacity_bytes = self.work.capacity().checked_mul(std::mem::size_of::<Pair>())
            .ok_or(ProjectionError::BoundOverflow)?;
        let child_capacity_bytes = self.work.iter().try_fold(0usize, |bytes, (name, dims)| {
            let dims_bytes = dims.capacity().checked_mul(std::mem::size_of::<usize>())?;
            bytes.checked_add(name.capacity())?.checked_add(dims_bytes)
        }).ok_or(ProjectionError::BoundOverflow)?;
        Ok(RegistryInventory { unique_rows: self.work.len(), outer_capacity_bytes, child_capacity_bytes, source_words })
    }

    fn shapes(&self) -> &[Pair] { &self.work }
}

// Inactive metadata primitives only. No evaluator, certificate scan pricing,
// instrumentation pricing, production authority or projection tariff yet.
#[path = "source_shape_projection_quote.rs"]
mod quote;

#[path = "source_shape_projection_tests.rs"]
mod tests;
