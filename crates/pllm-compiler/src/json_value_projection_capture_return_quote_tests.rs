//! Independent typed K/V/P arithmetic and narrow local source fences. No builds
//! or operational projection are needed to describe these two return arms.
use super::*;
use crate::logical_quote::{event_work, EMPTY};
use std::alloc::Layout;

#[derive(Debug, PartialEq, Eq)]
struct Endpoint { layout: [usize; 2], loan: [usize; 2], tag: bool }
fn endpoint<T>(tag: bool) -> Endpoint {
    let value = Layout::new::<T>();
    let loan = Layout::new::<&mut T>();
    Endpoint { layout: [value.size(), value.align()], loan: [loan.size(), loan.align()], tag }
}
struct Row { id: &'static str, kind: &'static str, kvp: [u128; 3], cells: Vec<Endpoint> }
fn b<T>(id: &'static str, tag: bool) -> Row {
    let n = Layout::new::<T>().size() as u128;
    Row { id, kind: "B", kvp: [0, 1, n + n], cells: vec![endpoint::<T>(tag), endpoint::<T>(tag)] }
}
fn h<T>(id: &'static str, tag: bool) -> Row {
    Row { id, kind: "H", kvp: [0, 1, Layout::new::<T>().size() as u128
        + 2 * Layout::new::<bool>().size() as u128], cells: vec![endpoint::<T>(tag), endpoint::<bool>(false)] }
}
fn c<A, T>(id: &'static str, tag: bool) -> Row {
    let a = Layout::new::<A>().size() as u128;
    let t = Layout::new::<T>().size() as u128;
    Row { id, kind: "C", kvp: [1, 1, a + t + a + t], cells: vec![
        endpoint::<A>(false), endpoint::<A>(false), endpoint::<T>(tag), endpoint::<T>(tag)] }
}
fn t<T>(id: &'static str, n: u128) -> Row {
    Row { id, kind: "transfer", kvp: [0, 0, n * Layout::new::<T>().size() as u128], cells: vec![] }
}
// Retirement contributes one K per cell, its logical tag visit to V, and two
// reference-width transfers to P. Independent of production event_work/fold.
fn arithmetic(row: &Row) -> [u128; 3] {
    let mut kvp = row.kvp;
    for cell in &row.cells {
        kvp[0] += 1;
        kvp[1] += u128::from(cell.tag);
        kvp[2] += 2 * cell.loan[0] as u128;
    }
    kvp
}
fn check(actual: &[Event], expected: Vec<Row>) -> [u128; 3] {
    assert_eq!(actual.len(), expected.len());
    let mut total = [0; 3];
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((a.id, a.kind, a.kvp, a.count), (e.id, e.kind, e.kvp, e.cells.len()));
        for (a, e) in a.cells[..a.count].iter().zip(&e.cells) {
            assert_eq!(Endpoint { layout: a.layout, loan: a.loan, tag: a.tag }, *e);
            assert_eq!(e.loan, [8, 8]);
        }
        assert!(a.cells[a.count..].iter().all(|cell| *cell == EMPTY));
        let kvp = arithmetic(&e);
        assert_eq!(event_work(*a), Ok(kvp.into_iter().sum()));
        for i in 0..3 { total[i] += kvp[i]; }
    }
    assert_eq!(fold(actual), Ok(total.into_iter().sum()));
    total
}

#[test]
fn independent_typed_rows_and_exact_freeze() {
    assert!(reviewed_layout(), "refuse or rederive this ABI; never silently reprice; \
        observed (size, align): {:?}", [
        observed::<usize>("usize"), observed::<&mut Option<D>>("&mut Option<D>"),
        observed::<bool>("bool"), observed::<()>("()"), observed::<u128>("u128"),
        observed::<Value>("Value"), observed::<R>("R"), observed::<D>("D"),
        observed::<Option<D>>("Option<D>"), observed::<E>("E"), observed::<A>("A"),
        observed::<F>("F"), observed::<P>("P"), observed::<Y>("Y"),
    ]);
    // Explicit types, not aliases copied from the production row table.
    let m = check(MATCH, vec![
        h::<Result<Value, Error>>("Run.result.match", true),
        b::<Value>("Ok.value", true), b::<Error>("Err.error", true),
    ]);
    let success = check(SUCCESS, vec![
        b::<<ExperimentProjection as Projection>::Facts>("facts.inner", false),
        c::<Value, ()>("drop.value.explicit.argument.only", false),
        t::<<ExperimentProjection as Projection>::Facts>("facts.block.forward", 1),
        b::<<ExperimentProjection as Projection>::Facts>("facts.outer", false),
        t::<<ExperimentProjection as Projection>::Facts>("Projected.facts", 1),
        t::<u128>("Projected.c9_work", 1), t::<OwnedCharged<Vec<u8>>>("Projected.original", 1),
        b::<Projected<<ExperimentProjection as Projection>::Facts>>("Projected.aggregate", false),
        b::<Result<Projected<<ExperimentProjection as Projection>::Facts>, NativeError>>("Ok.Projected", true),
        t::<Result<Projected<<ExperimentProjection as Projection>::Facts>, NativeError>>("build.return", 2),
    ]);
    let error = check(ERROR, vec![
        b::<Option<Error>>("failure.Some", true), t::<Option<Error>>("failure.store", 1),
        b::<NativeError>("NativeError.Resource", true),
        b::<Result<Projected<<ExperimentProjection as Projection>::Facts>, NativeError>>("Err.Resource", true),
        t::<Result<Projected<<ExperimentProjection as Projection>::Facts>, NativeError>>("build.return", 2),
    ]);
    // Separate K/V/P checksums include logical cell retirement, not drop glue.
    assert_eq!(m, [6, 8, 196]);
    assert_eq!(success, [13, 7, 1272]);
    assert_eq!(error, [6, 9, 549]);
    assert_eq!(70 + 101 + 39, 210);
    assert_eq!(131 + 134 + 48 + 131 + 48 + 16 + 40 + 259 + 261 + 224, 1292);
    assert_eq!(39 + 1 + 39 + 261 + 224, 564);
    assert_eq!(FIXED_CAPTURE_RETURN_ONLY, Ok(CaptureReturnOnly {
        match_and_payloads: 210, success: 1292, error: 564, total: 2066,
    }));
    assert_eq!(FIXED_CAPTURE_RETURN_ONLY, quote_capture_return_only());
    assert_eq!(finish(u128::MAX, 1, 0), Err(QuoteError::Overflow));
    assert_eq!(finish(0, u128::MAX, 1), Err(QuoteError::Overflow));
    assert_eq!(finish(u64::MAX as u128, 0, 1), Err(QuoteError::Overflow));
    assert_eq!(finish(u64::MAX as u128, 0, 0).unwrap().total, u64::MAX);
}

fn observed<T>(name: &'static str) -> (&'static str, (usize, usize)) {
    let layout = Layout::new::<T>();
    (name, (layout.size(), layout.align()))
}

// These narrow bodies contain no string literals. Strip line comments, retain
// all punctuation, and balance nested braces rather than stopping at Run's or
// the inner facts block's first closing brace. Do not scan observer/other bodies.
fn uncomment(source: &str) -> String {
    source.lines().map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .collect::<Vec<_>>().join("\n")
}
fn compact(source: &str) -> String { uncomment(source).split_whitespace().collect() }
fn body(source: &str, signature: &str) -> String {
    let source = uncomment(source);
    assert_eq!(source.matches(signature).count(), 1, "ambiguous source selector");
    let start = source.find(signature).unwrap();
    let open = start + source[start..].find('{').unwrap();
    let mut depth = 0;
    for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
        match byte { b'{' => depth += 1, b'}' => depth -= 1, _ => () }
        if depth == 0 { return compact(&source[open + 1..open + offset]); }
    }
    panic!("unterminated selected body");
}

#[test]
fn source_selectors_pin_only_capture_and_local_build_fn_boundary() {
    let source = include_str!("json_value_projection.rs");
    let _: fn(super::super::Capture<'static>) -> Result<Projected<F>, NativeError> =
        super::super::Capture::build::<ExperimentProjection>;
    let source_tokens = compact(source);
    for signature in [
        "fn build<P: Projection>(self) -> Result<Projected<P::Facts>, NativeError>",
        "fn build_fn<P: Projection>(capture: Capture<'_>,) -> impl FnOnce(&Budget) -> Result<Projected<P::Facts>, NativeError> + '_",
    ] {
        assert!(source_tokens.contains(&compact(signature)), "changed return boundary: {signature}");
    }
    assert_eq!(body(source, "fn build<P: Projection>"), compact(r#"
        match (Run {
            original: &self.original, limits: self.limits,
            counts: self.counts, work: self.work,
        }).run() {
            Ok(value) => {
                let facts = {
                    #[cfg(test)] let retired = probes::AfterValue(&self.original);
                    #[cfg(test)] #[allow(clippy::redundant_locals)] let value = value;
                    #[cfg(test)] probes::mark(probes::Kind::Observe);
                    let facts = P::observe(&value);
                    drop(value);
                    #[cfg(test)] drop(retired);
                    facts
                };
                #[cfg(test)] probes::mark(probes::Kind::BeforeOutput);
                Ok(Projected { facts, c9_work: self.work.total, original: self.original, })
            }
            Err(error) => {
                *self.failure = Some(error);
                Err(NativeError::Resource)
            }
        }
    "#));
    assert_eq!(body(source, "fn build_fn<P: Projection>"), compact("move |_| capture.build::<P>()"));
    // Scope regression: nested braces and a later similarly named item cannot
    // truncate or broaden the selected body.
    assert_eq!(body("fn selected() { { nested() } tail() } fn other() { excluded() }", "fn selected()"),
        "{nested()}tail()");
    assert_eq!(SUCCESS.iter().filter(|e| e.kind == "C").map(|e| e.id).collect::<Vec<_>>(),
        ["drop.value.explicit.argument.only"]);
    assert!(MATCH.iter().chain(SUCCESS).chain(ERROR).all(|e| e.id != "observe.return" && e.id != "Run.return"));
}

#[test]
fn source_oracle_pins_row_generic_types_and_mutable_retirement_loans() {
    // Layout arithmetic cannot distinguish same-size types. Pin only the local
    // alias declarations and row initializers, not unrelated quotation code.
    let source = include_str!("json_value_projection_capture_return_quote.rs");
    assert!(body(source, "fn quote_capture_return_only()").starts_with(&compact(
        "if !reviewed_layout() { return Err(QuoteError::UnsupportedLayout); }",
    )), "quote must refuse unsupported layouts before folding rows");
    let source = compact(source);
    for alias in [
        "type A = OwnedCharged<Vec<u8>>;",
        "type F = <ExperimentProjection as Projection>::Facts;",
        "type P = Projected<F>;", "type D = Error;", "type E = NativeError;",
        "type Y = Result<P, E>;", "type R = Result<Value, D>;",
    ] {
        assert_eq!(source.matches(&compact(alias)).count(), 1, "changed row alias: {alias}");
    }
    for (name, expected) in [
        ("MATCH", r#"
            branch::<R>("Run.result.match", true),
            bind::<Value>("Ok.value", true), bind::<D>("Err.error", true),
        "#),
        ("SUCCESS", r#"
            bind::<F>("facts.inner", false),
            call::<Value, ()>("drop.value.explicit.argument.only", false),
            transfer::<F>("facts.block.forward", 1), bind::<F>("facts.outer", false),
            transfer::<F>("Projected.facts", 1), transfer::<u128>("Projected.c9_work", 1),
            transfer::<A>("Projected.original", 1), bind::<P>("Projected.aggregate", false),
            bind::<Y>("Ok.Projected", true), transfer::<Y>("build.return", 2),
        "#),
        ("ERROR", r#"
            bind::<Option<D>>("failure.Some", true), transfer::<Option<D>>("failure.store", 1),
            bind::<E>("NativeError.Resource", true), bind::<Y>("Err.Resource", true),
            transfer::<Y>("build.return", 2),
        "#),
    ] {
        let selector = compact(&format!("const {name}: &[Event] = &["));
        assert_eq!(source.matches(&selector).count(), 1, "ambiguous row selector: {name}");
        let rows = source.split_once(&selector).unwrap().1.split_once("];").unwrap().0;
        assert_eq!(rows, compact(expected), "changed row generic types: {name}");
    }

    // Read-only shared-source fence: &T and &mut T have equal widths, but only
    // the latter is the reviewed logical retirement loan. No residency claim.
    assert_eq!(body(include_str!("logical_quote.rs"), "fn cell<T>"), compact(r#"
        Cell { layout: [size_of::<T>(), align_of::<T>()],
            loan: [size_of::<&mut T>(), align_of::<&mut T>()], tag }
    "#));
}
