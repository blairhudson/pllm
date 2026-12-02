//! Scalar conversion/reach and fixed Experiment-fact witness only.
//! Selector diagnostics do not price loop control, cursor/stack operations,
//! target dispatch, fact updates or finalization, or scalar helpers and retirement.
//! No already-paid query, ledger action, or whole-build parity claim. Removed
//! Value/container allocations and all tree teardown are excluded.
use super::{json::{ExperimentProjection, Projection}, *};
use crate::replicated_decoder::sdk::{SourceStorage, SourceStorageError};

fn limits() -> Limits {
    Limits {
        max_source_bytes: 4096, max_nodes: 512, max_depth: DEPTH,
        max_string_bytes: 4096, max_number_bytes: 128,
        max_number_work: 1 << 20, max_work: 1 << 20,
        max_payload_bytes: usize::MAX,
    }
}

// Ordinary count quote and one span replay, not an observer/classification scan.
fn replay(raw: &[u8]) -> Result<Vec<Span>, Error> {
    std::str::from_utf8(raw).map_err(|_| Error::Syntax)?;
    let scan = |output| {
        let mut meter = Meter { used: 0, limit: limits().max_work };
        Scanner::<DEPTH, false> {
            raw, position: 0, stack: [Frame::EMPTY; DEPTH], active: 0,
            stats: SourceCounts::default(), meter: &mut meter, output,
            limits: limits(),
        }.run()
    };
    let counts = scan(None)?;
    let mut spans = vec![Span::EMPTY; counts.spans];
    assert_eq!(scan(Some(&mut spans))?, counts);
    Ok(spans)
}

enum Scalar<'a> {
    String(&'a str),
    Number(&'a Number),
}

// Emission indices already encode depth-first source order, including keys and
// overwritten duplicate subtrees. Never jump via next: that would skip children.
// Each helper result dies before the next helper; no Value is built here.
fn scalar_witness(
    builder: &Builder<'_>,
    mut converted: impl FnMut(usize, Scalar<'_>),
) -> Result<(), Error> {
    for (index, span) in builder.spans.iter().enumerate() {
        match span.kind {
            Kind::String => {
                let string = builder.string(index)?;
                converted(index, Scalar::String(&string));
            }
            Kind::Number => {
                let number = builder.number(index)?;
                converted(index, Scalar::Number(&number));
            }
            _ => (),
        }
    }
    Ok(())
}

fn builder<'a>(raw: &'a [u8], spans: &'a [Span], budget: u128) -> Builder<'a> {
    Builder { raw, spans, numeric: Cell::new(Meter { used: 0, limit: budget }) }
}

type Facts = <ExperimentProjection as Projection>::Facts;

/// Inert visit and comparison bounds from the completed ordinary quote.
/// Not an operation inventory: excludes control/backing and all helper work.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::plan_input) struct SelectorEvents {
    span_visits: usize,
    key_dispatches: usize,
    key_literal_bytes: usize,
    selected_value_probes: usize,
    selected_value_bytes: usize,
}

impl SelectorEvents {
    pub(in crate::plan_input) fn from_counts(counts: SourceCounts) -> Result<Self, Error> {
        // One ordered visit per span; each selected key dispatch and selected
        // literal value probe happens at most once per raw member.
        Ok(Self {
            span_visits: counts.spans,
            key_dispatches: counts.map_entries,
            key_literal_bytes: mul(counts.map_entries, 18)?,
            selected_value_probes: counts.map_entries,
            selected_value_bytes: mul(counts.map_entries, 7)?,
        })
    }
}

#[test]
fn selector_events_count_ignored_and_replaced_members_and_refuse_overflow() {
    let raw = br#"{"x":[{"y":0}],"\u0078":null}"#;
    let mut meter = Meter { used: 0, limit: limits().max_work };
    let counts = Scanner::<DEPTH, false> {
        raw, position: 0, stack: [Frame::EMPTY; DEPTH], active: 0,
        stats: SourceCounts::default(), meter: &mut meter, output: None, limits: limits(),
    }.run().unwrap();
    assert_eq!(SelectorEvents::from_counts(counts), Ok(SelectorEvents {
        span_visits: 8,
        key_dispatches: 3,
        key_literal_bytes: 54,
        selected_value_probes: 3,
        selected_value_bytes: 21,
    }));
    let overflow = SourceCounts { map_entries: usize::MAX / 18 + 1, ..SourceCounts::default() };
    assert_eq!(SelectorEvents::from_counts(overflow), Err(Error::Overflow));
}

#[derive(Clone, Copy)]
enum ObjectPath {
    Root,
    Pipeline,
    Components,
    Linear,
    Params,
    Budget,
}

#[derive(Clone, Copy)]
enum Target {
    Object(ObjectPath),
    Storage,
    Weights,
    RangePolicy,
    Activation,
    Forbidden,
    Input,
    Output,
}

impl ObjectPath {
    fn member(self, key: &str) -> Option<Target> {
        self.member_counted(key).0
    }

    fn member_counted(self, key: &str) -> (Option<Target>, LiteralComparisons) {
        use ObjectPath::*;
        let bytes = key.as_bytes();
        let mut comparisons = LiteralComparisons::default();
        // Path and byte length select a single literal, except the seven-byte
        // Params pair. Its first byte selects the suffix to compare, without
        // comparing that byte again. Count the discriminant byte once, not
        // the operations a compiler uses to dispatch it.
        let (literal, target): (&[u8], Target) = match (self, bytes.len()) {
            (Root, 8) => (b"pipeline", Target::Object(Pipeline)),
            (Root, 6) => (b"budget", Target::Object(Budget)),
            (Pipeline, 10) => (b"components", Target::Object(Components)),
            (Components, 6) => (b"linear", Target::Object(Linear)),
            (Linear, 6) => (b"params", Target::Object(Params)),
            (Params, 7) => {
                comparisons.byte_comparisons += 1;
                let (suffix, target): (&[u8], Target) = match bytes[0] {
                    b's' => (b"torage", Target::Storage),
                    b'w' => (b"eights", Target::Weights),
                    _ => return (None, comparisons),
                };
                let matched = comparisons.matches(&bytes[1..], suffix);
                return (matched.then_some(target), comparisons);
            }
            (Params, 12) => (b"range_policy", Target::RangePolicy),
            (Params, 18) => (b"max_abs_activation", Target::Activation),
            (Params, 6) => (b"lookup", Target::Forbidden),
            (Params, 9) => (b"selection", Target::Forbidden),
            (Params, 14) => (b"peer_transport", Target::Forbidden),
            (Budget, 16) => (b"max_input_tokens", Target::Input),
            (Budget, 14) => (b"max_new_tokens", Target::Output),
            _ => return (None, comparisons),
        };
        let matched = comparisons.matches(bytes, literal);
        (matched.then_some(target), comparisons)
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct LiteralComparisons {
    byte_comparisons: usize,
}

impl LiteralComparisons {
    fn matches(&mut self, bytes: &[u8], literal: &[u8]) -> bool {
        if bytes.len() != literal.len() {
            return false;
        }
        for index in 0..literal.len() {
            self.byte_comparisons += 1;
            if bytes[index] != literal[index] {
                return false;
            }
        }
        true
    }
}

// Selected-value comparisons have a separate bound, at most seven bytes.
fn selected_text(scalar: Option<Scalar<'_>>, literal: &[u8]) -> bool {
    matches!(scalar, Some(Scalar::String(text))
        if LiteralComparisons::default().matches(text.as_bytes(), literal))
}

fn unsigned(scalar: Option<Scalar<'_>>) -> Option<u64> {
    match scalar {
        Some(Scalar::Number(number)) => number.as_u64(),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ScheduledKey {
    index: usize,
    object_end: usize,
    path: ObjectPath,
}

#[derive(Default)]
struct KeySchedule {
    // Root / pipeline / components / linear / params is the deepest path.
    // Only keys[..depth] are live. Each ancestor's next sibling follows the
    // entire child subtree, so only the top can be due at this index.
    keys: [Option<ScheduledKey>; 5],
    depth: usize,
}

impl KeySchedule {
    fn push(&mut self, key: ScheduledKey) {
        self.keys[self.depth] = Some(key);
        self.depth += 1;
    }

    fn take_due(&mut self, index: usize, spans: &[Span]) -> Option<ObjectPath> {
        let top = self.depth.checked_sub(1)?;
        let mut key = self.keys[top].unwrap();
        if key.index != index {
            return None;
        }
        let value = index + 1;
        let sibling = spans[value].next;
        if sibling < key.object_end {
            key.index = sibling;
            self.keys[top] = Some(key);
        } else {
            // No exit event to process later. The pending value still runs
            // before any ancestor sibling; a selected object can push here.
            self.depth = top;
        }
        Some(key.path)
    }
}

#[derive(Default)]
struct Params {
    compact: Option<bool>,
    public_weights: bool,
    checked_range: bool,
    activation: Option<Option<u32>>,
    // No member value can undo presence; only ancestor replacement can.
    forbidden_present: bool,
}

// Named fixed state, not an admission owner or externally supplied fact record.
// No source-length storage and no Value/container construction.
struct ExperimentState {
    schedule: KeySchedule,
    // Root is seeded at span zero; otherwise this is the next span's value.
    pending: Option<Target>,
    params: Params,
    input: Option<u64>,
    output: Option<u64>,
}

impl Default for ExperimentState {
    fn default() -> Self {
        Self {
            schedule: KeySchedule::default(),
            pending: Some(Target::Object(ObjectPath::Root)),
            params: Params::default(),
            input: None,
            output: None,
        }
    }
}

// Inert typed backing terms for the existing preflight diagnostic. Not an
// exhaustive operation/temporary inventory, physical stack bound, or custody
// claim. Excludes iteration/branch temporaries and helper or wrapper backing.
pub(super) fn selector_control_bytes() -> Result<usize, Error> {
    let terms = [
        size_of::<ExperimentState>(),
        size_of::<(&Builder<'_>, &[Span], &mut ExperimentState, &mut KeySchedule)>(),
        size_of::<(usize, Option<Scalar<'_>>)>(),
        size_of::<(Option<ObjectPath>, Option<Target>, ScheduledKey, Params)>(),
        size_of::<(LiteralComparisons, &[u8], &[u8], usize, bool)>(),
        size_of::<(Result<u32, std::num::TryFromIntError>, Option<u64>, Option<Option<u32>>)>(),
        size_of::<Result<SourceStorage, SourceStorageError>>(),
        size_of::<Result<Facts, Error>>(),
    ];
    terms.into_iter().try_fold(0, |sum, term| add(sum, mul(2, term)?))
}

pub(super) fn experiment_witness(builder: &Builder<'_>) -> Result<Facts, Error> {
    let spans = builder.spans;
    let mut state = ExperimentState::default();
    // Scan every emitted span, including ignored and overwritten subtrees.
    // Schedule jumps affect only key eligibility, never scalar helper reach.
    for (index, span) in spans.iter().enumerate() {
        let string;
        let number;
        let scalar = match span.kind {
            Kind::String => {
                string = builder.string(index)?;
                Some(Scalar::String(&string))
            }
            Kind::Number => {
                number = builder.number(index)?;
                Some(Scalar::Number(&number))
            }
            _ => None,
        };
        if let Some(target) = state.pending.take() {
            match target {
                Target::Object(path) => {
                    // Replace all earlier descendants even if this value
                    // is not an object or omits fields from the previous one.
                    match path {
                        ObjectPath::Root => (),
                        ObjectPath::Budget => (state.input, state.output) = (None, None),
                        _ => state.params = Params::default(),
                    }
                    let first_key = index + 1;
                    if span.kind == Kind::Object && first_key < span.next {
                        state.schedule.push(ScheduledKey {
                            index: first_key,
                            object_end: span.next,
                            path,
                        });
                    }
                }
                Target::Storage => state.params.compact = Some(selected_text(scalar, b"compact")),
                Target::Weights => state.params.public_weights = selected_text(scalar, b"public"),
                Target::RangePolicy => state.params.checked_range = selected_text(scalar, b"checked"),
                Target::Activation => {
                    state.params.activation = Some(unsigned(scalar).and_then(|n| u32::try_from(n).ok()));
                }
                Target::Forbidden => state.params.forbidden_present = true,
                Target::Input => state.input = unsigned(scalar),
                Target::Output => state.output = unsigned(scalar),
            }
        } else if let Some(path) = state.schedule.take_due(index, spans) {
            let Some(Scalar::String(key)) = scalar else {
                panic!("ordinary replay must emit an object key here");
            };
            // Replay emits the value immediately after its key.
            state.pending = path.member(key);
        }
    }

    let ExperimentState { params, input, output, .. } = state;
    let storage = match params.compact {
        None => Ok(SourceStorage::Expanded),
        Some(false) => Err(SourceStorageError::NoncanonicalChoice),
        Some(true) if params.public_weights
            && params.checked_range
            && params.activation.flatten().is_some_and(|n| (1..=1024).contains(&n))
            && !params.forbidden_present => Ok(SourceStorage::Compact),
        Some(true) => Err(SourceStorageError::UnsupportedCompactComposition),
    };
    Ok(ExperimentProjection::scalar_facts_for_test(
        storage, params.public_weights, params.checked_range, params.activation, input, output,
    ))
}

// Restore existing TLS even when an assertion fails. No candidate tariff or
// original-ledger debit is inferred from these helper/factory observations.
struct Controls((usize, Option<usize>, Option<usize>), usize);
impl Controls {
    fn save() -> Self {
        Self(FACTORIES.with(Cell::get), NUMBER_CALLS.with(Cell::get))
    }
    fn reset(fail: Option<usize>) {
        FACTORIES.with(|state| state.set((0, fail, None)));
        NUMBER_CALLS.with(|calls| calls.set(0));
    }
}
impl Drop for Controls {
    fn drop(&mut self) {
        FACTORIES.with(|state| state.set(self.0));
        NUMBER_CALLS.with(|calls| calls.set(self.1));
    }
}

fn assert_experiment(raw: &str, expected: Result<Facts, Error>) {
    let _controls = Controls::save();
    let compare = |build: fn(&Builder<'_>) -> Result<Facts, Error>| {
        let spans = replay(raw.as_bytes())?;
        build(&builder(raw.as_bytes(), &spans, limits().max_number_work))
    };
    Controls::reset(None);
    let ordinary = compare(|builder| builder.json(0).map(|tree| ExperimentProjection::observe(&tree)));
    let number_calls = NUMBER_CALLS.with(Cell::get);
    Controls::reset(None);
    let candidate = compare(experiment_witness);
    assert_eq!(candidate, expected, "candidate: {raw}");
    assert_eq!(ordinary, expected, "final-tree oracle: {raw}");
    assert_eq!(NUMBER_CALLS.with(Cell::get), number_calls, "{raw}");
}

fn experiment(params: &str, budget: &str) -> String {
    format!(r#"{{"pipeline":{{"components":{{"linear":{{"params":{params}}}}}}},"budget":{budget}}}"#)
}

#[test]
fn experiment_scalar_witness_length_first_literal_comparisons() {
    // Independent accepted spellings, tested through actual key dispatch.
    for (path, key) in [
        (ObjectPath::Root, "pipeline"),
        (ObjectPath::Root, "budget"),
        (ObjectPath::Pipeline, "components"),
        (ObjectPath::Components, "linear"),
        (ObjectPath::Linear, "params"),
        (ObjectPath::Params, "storage"),
        (ObjectPath::Params, "weights"),
        (ObjectPath::Params, "range_policy"),
        (ObjectPath::Params, "max_abs_activation"),
        (ObjectPath::Params, "lookup"),
        (ObjectPath::Params, "selection"),
        (ObjectPath::Params, "peer_transport"),
        (ObjectPath::Budget, "max_input_tokens"),
        (ObjectPath::Budget, "max_new_tokens"),
    ] {
        let (target, count) = path.member_counted(key);
        assert!(target.is_some(), "{key}");
        assert_eq!(count.byte_comparisons, key.len(), "{key}");
        assert!(count.byte_comparisons <= 18, "{key}");
        assert!(path.member(&format!("{key}x")).is_none());
        assert!(path.member(&key[..key.len() - 1]).is_none());
        for index in 0..key.len() {
            let mut different = key.as_bytes().to_vec();
            different[index] = b'!';
            let different = std::str::from_utf8(&different).unwrap();
            let (target, count) = path.member_counted(different);
            assert!(target.is_none(), "{different}");
            assert_eq!(count.byte_comparisons, index + 1, "{different}");
        }
    }
    for path in [
        ObjectPath::Root, ObjectPath::Pipeline, ObjectPath::Components,
        ObjectPath::Linear, ObjectPath::Params, ObjectPath::Budget,
    ] {
        assert!(path.member("").is_none());
        assert!(path.member(&"s".repeat(4096)).is_none());
        assert!(path.member("storagé").is_none());
    }
    for (key, bytes) in [
        ("", 0),
        ("!torage", 1),
        ("s!orage", 2),
        ("w!ights", 2),
        ("max_abs_activatio!", 18),
        ("storagé", 0),
    ] {
        let (target, actual) = ObjectPath::Params.member_counted(key);
        assert!(target.is_none(), "{key}");
        assert_eq!(actual.byte_comparisons, bytes, "{key}");
    }
    // Selected string values use the same length-first primitive, but are
    // distinct episodes, outside member dispatch's key-only counters.
    for literal in [b"compact".as_slice(), b"public", b"checked"] {
        let text = std::str::from_utf8(literal).unwrap();
        let mut selected_value = LiteralComparisons::default();
        assert!(selected_value.matches(text.as_bytes(), literal));
        assert_eq!(selected_value.byte_comparisons, literal.len());
        assert!(selected_value.byte_comparisons <= 7);
        assert!(selected_text(Some(Scalar::String(text)), literal));
        assert!(!selected_text(Some(Scalar::String(&format!("{text}x"))), literal));
        assert!(!selected_text(Some(Scalar::String(&text[..text.len() - 1])), literal));
        for index in 0..literal.len() {
            let mut different = literal.to_vec();
            different[index] = b'!';
            let different = std::str::from_utf8(&different).unwrap();
            assert!(!selected_text(Some(Scalar::String(different)), literal));
        }
    }
}

#[test]
fn experiment_scalar_witness_nested_final_child_resumes_parent_sibling() {
    let facts = ExperimentProjection::scalar_facts_for_test;
    // Final selected scalar runs before resuming the root's budget key.
    assert_experiment(
        &experiment(
            r#"{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}"#,
            r#"{"max_input_tokens":8,"max_new_tokens":2}"#,
        ),
        Ok(facts(Ok(SourceStorage::Compact), true, true, Some(Some(1)), Some(8), Some(2))),
    );
    // A final ignored key advances the schedule without arming a value. Its
    // subtree still converts scalars before resuming an intermediate sibling.
    assert_experiment(
        r#"{"pipeline":{"components":{"linear":{"params":{"weights":"public","extra":[{"params":1}]},
                 "par\u0061ms":{"range_policy":"checked"}}}},"budget":{"max_new_tokens":2}}"#,
        Ok(facts(Ok(SourceStorage::Expanded), false, true, None, None, Some(2))),
    );
}

#[test]
fn experiment_scalar_witness_long_unselected_keys_and_wrong_choice_suffixes() {
    let facts = ExperimentProjection::scalar_facts_for_test;
    let long_key = "storage".repeat(128);
    let long_choice = "compact".repeat(128);
    let params = format!(
        r#"{{"storage":"{long_choice}","weights":"publicx","range_policy":"checkedx","{long_key}":"compact"}}"#
    );
    assert_experiment(&experiment(&params, "{}"), Ok(facts(
        Err(SourceStorageError::NoncanonicalChoice), false, false, None, None, None,
    )));
    // Long irrelevant key still runs ordinary scalar helpers; no selective
    // skipping may hide a numeric refusal behind bounded key dispatch.
    assert_experiment(&format!(r#"{{"{long_key}":[1e999]}}"#), Err(Error::InvalidNumber));
}

#[test]
fn experiment_scalar_witness_each_scalar_factory_refusal_stops_replay() {
    let _controls = Controls::save();
    let raw = br#"{"budget":{"max_input_tokens":8,"max_new_tokens":2},"ignored":["x",3]}"#;
    let spans = replay(raw).unwrap();
    Controls::reset(None);
    let expected = ExperimentProjection::scalar_facts_for_test(
        Ok(SourceStorage::Expanded), false, false, None, Some(8), Some(2),
    );
    assert_eq!(experiment_witness(&builder(raw, &spans, limits().max_number_work)), Ok(expected));
    let factories = allocation_factories_for_test();
    assert_eq!(factories, 8); // five strings and three numbers; no container sites.
    for (index, (ordinary_fail, numeric_prefix)) in [
        (1, 0), (2, 0), (3, 0), (5, 1), (6, 1), (9, 2), (11, 2), (12, 2),
    ].into_iter().enumerate() {
        let candidate_fail = index + 1;
        Controls::reset(Some(ordinary_fail));
        let ordinary = builder(raw, &spans, limits().max_number_work).json(0);
        assert_eq!(ordinary.err(), Some(Error::Factory));
        assert_eq!(allocation_factories_for_test(), ordinary_fail);
        assert_eq!(NUMBER_CALLS.with(Cell::get), numeric_prefix);
        Controls::reset(Some(candidate_fail));
        let result = experiment_witness(&builder(raw, &spans, limits().max_number_work));
        assert_eq!(result, Err(Error::Factory));
        assert_eq!(allocation_factories_for_test(), candidate_fail);
        assert_eq!(NUMBER_CALLS.with(Cell::get), numeric_prefix);
    }
    Controls::reset(None);
    let ordinary = builder(raw, &spans, limits().max_number_work).json(0).unwrap();
    assert_eq!(ExperimentProjection::observe(&ordinary), expected);
    assert_eq!(NUMBER_CALLS.with(Cell::get), 3);
    Controls::reset(None);
    assert_eq!(
        experiment_witness(&builder(raw, &spans, limits().max_number_work)),
        Ok(expected),
    );
    assert_eq!(NUMBER_CALLS.with(Cell::get), 3);
    // Harness reset is not an admission retry or proof of funded retirement.
}

#[test]
fn experiment_scalar_witness_pins_presence_and_storage_results() {
    use SourceStorage::{Compact, Expanded};
    use SourceStorageError::{NoncanonicalChoice, UnsupportedCompactComposition};
    let facts = ExperimentProjection::scalar_facts_for_test;
    let empty = facts(Ok(Expanded), false, false, None, None, None);
    for raw in [
        "null", "true", "17", r#""pipeline""#,
        r#"[{"pipeline":{"components":{"linear":{"params":{"storage":"compact"}}}},"budget":{"max_input_tokens":1}}]"#,
        r#"{"pipeline.components.linear.params":{"storage":"compact"},"budget.max_input_tokens":1}"#,
    ] {
        assert_experiment(raw, Ok(empty));
    }

    for (params, storage, public, checked, activation) in [
        (r#"{}"#, Ok(Expanded), false, false, None),
        (r#"{"storage":null,"max_abs_activation":null}"#, Err(NoncanonicalChoice), false, false, Some(None)),
        (r#"{"storage":[],"max_abs_activation":{}}"#, Err(NoncanonicalChoice), false, false, Some(None)),
        (r#"{"storage":"expanded","max_abs_activation":1.0}"#, Err(NoncanonicalChoice), false, false, Some(None)),
        (r#"{"max_abs_activation":4294967296}"#, Ok(Expanded), false, false, Some(None)),
        (r#"{"storage":"compact","weights":"public","range_policy":"checked"}"#,
            Err(UnsupportedCompactComposition), true, true, None),
        (r#"{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":0}"#,
            Err(UnsupportedCompactComposition), true, true, Some(Some(0))),
        (r#"{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1025}"#,
            Err(UnsupportedCompactComposition), true, true, Some(Some(1025))),
        (r#"{"storage":"compact","weights":"private","range_policy":"checked","max_abs_activation":1}"#,
            Err(UnsupportedCompactComposition), false, true, Some(Some(1))),
        (r#"{"storage":"compact","weights":"public","range_policy":false,"max_abs_activation":1}"#,
            Err(UnsupportedCompactComposition), true, false, Some(Some(1))),
        (r#"{"storage":"c\u006fmpact","weights":"public","range_policy":"checked","max_abs_activation":1024,
             "extra":[{"lookup":null,"selection":true,"peer_transport":false}]}"#,
            Ok(Compact), true, true, Some(Some(1024))),
    ] {
        let raw = experiment(params, r#"{"max_input_tokens":18446744073709551615,"max_new_tokens":"2"}"#);
        assert_experiment(&raw, Ok(facts(storage, public, checked, activation, Some(u64::MAX), None)));
    }

    // Presence alone blocks compact, including null and wrong kinds. Each
    // field is tested independently; nested occurrences above do not count.
    for key in [r#"l\u006fokup"#, r#"selecti\u006fn"#, r#"peer_transp\u006frt"#] {
        for value in ["null", "false", "[]", "{}"] {
            let params = format!(
                r#"{{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1,"{key}":1,"{key}":{value}}}"#
            );
            let expected = facts(Err(UnsupportedCompactComposition), true, true, Some(Some(1)), None, Some(2));
            assert_experiment(&experiment(&params, r#"{"max_input_tokens":1.0,"max_new_tokens":2}"#), Ok(expected));
        }
    }
}

#[test]
fn experiment_scalar_witness_keeps_last_decoded_member_not_subtree_union() {
    use SourceStorage::{Compact, Expanded};
    use SourceStorageError::NoncanonicalChoice;
    let facts = ExperimentProjection::scalar_facts_for_test;
    let empty = facts(Ok(Expanded), false, false, None, None, None);
    for (raw, expected) in [
        // Root member replacement: preserve only new descendants on each path.
        (r#"{"pipeline":{"components":{"linear":{"params":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}}}},
             "pipel\u0069ne":{"components":{"linear":{"params":{"weights":"public"}}}},
             "budget":{"max_input_tokens":8,"max_new_tokens":2},"budg\u0065t":{"max_new_tokens":3}}"#,
            facts(Ok(Expanded), true, false, None, None, Some(3))),
        // Wrong-kind replacement must clear earlier facts, and keys under an
        // array at a selected path must not count as members of that path.
        (r#"{"pipel\u0069ne":{"components":{"linear":{"params":{"weights":"public"}}}},
             "pipeline":[{"components":{"linear":{"params":{"weights":"public"}}}}],
             "budget":{"max_input_tokens":8},"budg\u0065t":null}"#, empty),
        (r#"{"pipeline":{"components":{"linear":{"params":{"weights":"public","storage":"compact"}}},
                         "compon\u0065nts":{"linear":null}}}"#, empty),
        (r#"{"pipeline":{"components":{"linear":{"params":{"weights":"public","storage":"compact"}},
                                       "lin\u0065ar":{"params":null}}}}"#, empty),
        // Replacement params discard forbidden presence, rather than keeping
        // it latched from an earlier duplicate.
        (r#"{"pipeline":{"components":{"linear":{"params":{"lookup":null,"selection":[],"peer_transport":false},
             "par\u0061ms":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}}}}}"#,
            facts(Ok(Compact), true, true, Some(Some(1)), None, None)),
        (r#"{"pipeline":{"components":{"linear":{"params":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1},
             "par\u0061ms":false}}}}"#, empty),
        // Leaf replacements run in both directions (invalid to valid and
        // valid to null/wrong kind); the final decoded spelling is decisive.
        (r#"{"pipeline":{"components":{"linear":{"params":{"storage":false,"\u0073torage":"compact",
             "weights":"private","\u0077eights":"public","range_policy":[],"range_polic\u0079":"checked",
             "max_abs_activation":null,"max_abs_\u0061ctivation":1}}}},
             "budget":{"max_input_tokens":false,"max_input_to\u006bens":8,"max_new_tokens":2,"max_new_token\u0073":[]}}"#,
            facts(Ok(Compact), true, true, Some(Some(1)), Some(8), None)),
        (r#"{"pipeline":{"components":{"linear":{"params":{"\u0073torage":"compact","storage":null,
             "\u0077eights":"public","weights":{},"range_polic\u0079":"checked","range_policy":null,
             "max_abs_\u0061ctivation":1,"max_abs_activation":[]}}}}}"#,
            facts(Err(NoncanonicalChoice), false, false, Some(None), None, None)),
    ] {
        assert_experiment(raw, Ok(expected));
    }

    // Empty replacements have no selected child to mask a missing reset.
    // At each level, deleting only the duplicate changes empty back to Compact.
    let compact = facts(Ok(Compact), true, true, Some(Some(1)), None, None);
    let params = r#"{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}"#;
    let prefix = r#"{"pipeline":{"components":{"linear":{"params":"#;
    for (earlier_end, escaped, close) in [
        ("}}", r#"compon\u0065nts"#, "}}"),
        ("}", r#"lin\u0065ar"#, "}}}"),
        ("", r#"par\u0061ms"#, "}}}}"),
    ] {
        let earlier = format!("{prefix}{params}{earlier_end}");
        assert_experiment(&format!("{earlier}{close}"), Ok(compact));
        assert_experiment(&format!(r#"{earlier},"{escaped}":{{}}{close}"#), Ok(empty));
    }
}

#[test]
fn experiment_scalar_witness_refuses_overwritten_and_unselected_bad_scalars() {
    for raw in [
        r#"{"pipeline":{"components":{"linear":{"params":{"max_abs_activation":1e999,"max_abs_\u0061ctivation":1}}}}}"#,
        r#"{"pipeline":{"unknown":[{"nested":1e999}]},"pipel\u0069ne":null}"#,
        r#"{"unknown":[{"nested":1e999}],"unkn\u006fwn":null}"#,
        r#"[{"budget":{"max_input_tokens":1e999}}]"#,
        "1e999",
    ] {
        assert_experiment(raw, Err(Error::InvalidNumber));
    }
    assert_experiment(r#"{"unknown":[1e999,]}"#, Err(Error::Syntax));
}

#[test]
fn scalar_refusal_preserves_source_occurrences_and_late_syntax_precedence() {
    let _controls = Controls::save();
    for (raw, strings, ordinary_factories) in [
        (br#"{"x":1e999,"\u0078":0}"#.as_slice(), &[(1, "x")][..], 2),
        (br#"["\u0061",1e999,"\u0062"]"#.as_slice(), &[(1, "a")][..], 3),
        (b"1e999".as_slice(), &[][..], 1),
    ] {
        let spans = replay(raw).unwrap();
        Controls::reset(None);
        let ordinary = builder(raw, &spans, limits().max_number_work).json(0);
        assert_eq!(ordinary.err(), Some(Error::InvalidNumber));
        assert_eq!(NUMBER_CALLS.with(Cell::get), 1);
        // These literal ordinary sites pin string conversion reach separately
        // from the candidate, whose omitted array/map sites cannot be compared.
        assert_eq!(allocation_factories_for_test(), ordinary_factories);
        Controls::reset(None);
        let mut reached = 0;
        let candidate = scalar_witness(
            &builder(raw, &spans, limits().max_number_work),
            |index, scalar| {
                let Scalar::String(text) = scalar else { panic!("bad number converted"); };
                assert_eq!((index, text), strings[reached]);
                reached += 1;
            },
        );
        assert_eq!(candidate, Err(Error::InvalidNumber));
        assert_eq!(reached, strings.len());
        assert_eq!(NUMBER_CALLS.with(Cell::get), 1);
    }
    // Both paths must finish ordinary scanning before entering any helper.
    let raw = br#"["\u0061",1e999,]"#;
    for candidate in [false, true] {
        Controls::reset(None);
        let result = replay(raw).and_then(|spans| {
            let builder = builder(raw, &spans, limits().max_number_work);
            if candidate {
                scalar_witness(&builder, |_, _| panic!("syntax must win"))
            } else {
                builder.json(0).map(drop)
            }
        });
        assert_eq!(result, Err(Error::Syntax));
        assert_eq!(NUMBER_CALLS.with(Cell::get), 0);
        assert_eq!(allocation_factories_for_test(), 0);
    }
}

#[test]
fn successful_nested_replay_keeps_overwritten_scalar_conversion_order() {
    let _controls = Controls::save();
    let raw = br#"{"x":["\u0061",1],"\u0078":{"z":2}}"#;
    let spans = replay(raw).unwrap();
    Controls::reset(None);
    let ordinary = builder(raw, &spans, limits().max_number_work).json(0).unwrap();
    assert_eq!(ordinary, serde_json::json!({"x":{"z":2}}));
    assert_eq!(NUMBER_CALLS.with(Cell::get), 2); // includes overwritten 1
    Controls::reset(None);
    let mut reached = 0;
    scalar_witness(&builder(raw, &spans, limits().max_number_work), |index, scalar| {
        match (reached, index, scalar) {
            (0, 1, Scalar::String("x"))
            | (1, 3, Scalar::String("a"))
            | (3, 5, Scalar::String("x"))
            | (4, 7, Scalar::String("z")) => (),
            (2, 4, Scalar::Number(number)) => assert_eq!(number.as_u64(), Some(1)),
            (5, 8, Scalar::Number(number)) => {
                assert_eq!(number, ordinary["x"]["z"].as_number().unwrap());
            }
            _ => panic!("unexpected scalar order"),
        }
        reached += 1;
    }).unwrap();
    assert_eq!(reached, 6);
    assert_eq!(NUMBER_CALLS.with(Cell::get), 2);
}

#[test]
fn root_number_kind_rounding_and_exact_helper_first_admission() {
    let _controls = Controls::save();
    for raw in [
        b"0".as_slice(), b"-0", b"-9223372036854775808",
        b"18446744073709551615", b"18446744073709551616",
        b"1.234567890123456789", b"1e-999",
    ] {
        let spans = replay(raw).unwrap();
        let exact = number_work(raw.len(), 1).unwrap();
        // Root number has no removed container/string sites: both paths enter
        // the very same numeric debit/factory/helper sequence.
        for (budget, fail, expected) in [
            (exact - 1, None, Some(Error::WorkLimit)),
            (exact, Some(1), Some(Error::Factory)),
            (exact, None, None),
        ] {
            Controls::reset(fail);
            let ordinary = builder(raw, &spans, budget).json(0);
            assert_eq!(ordinary.as_ref().err().copied(), expected);
            let calls = NUMBER_CALLS.with(Cell::get);
            let factories = allocation_factories_for_test();
            Controls::reset(fail);
            let mut reached = 0;
            let candidate = scalar_witness(&builder(raw, &spans, budget), |index, scalar| {
                let Scalar::Number(number) = scalar else { panic!("number expected"); };
                let Value::Number(reference) = ordinary.as_ref().unwrap() else { panic!("number expected"); };
                assert_eq!(index, 0);
                assert_eq!(number, reference);
                assert_eq!((number.is_u64(), number.is_i64(), number.is_f64()),
                    (reference.is_u64(), reference.is_i64(), reference.is_f64()));
                reached += 1;
            });
            assert_eq!(candidate.err(), expected);
            assert_eq!(reached, usize::from(expected.is_none()));
            assert_eq!(NUMBER_CALLS.with(Cell::get), calls);
            assert_eq!(allocation_factories_for_test(), factories);
        }
    }
}
