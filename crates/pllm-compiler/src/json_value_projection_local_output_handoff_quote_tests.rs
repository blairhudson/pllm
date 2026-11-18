//! Independent typed K/V/P oracle and narrow source fences. No payer or
//! retirement qualification: these describe local logical cells only.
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

// These nominal types deliberately do not use the production aliases. Opaque
// M alone is inferred from the same factory used by construct_local.
type Payload = Projected<<ExperimentProjection as Projection>::Facts>;
type NativeResult = Result<OwnedCharged<Payload>, NativeError>;
type LocalResult = Result<OwnedCharged<Payload>, Error>;
type NativeResidual = Result<Infallible, NativeError>;
type NativeFlow = ControlFlow<NativeResidual, Payload>;

fn independent<'a, M>(_: fn(&'a Option<Error>) -> M) {
    assert!(reviewed_layout::<M>(), "refuse or rederive reviewed ABI");
    assert_eq!((size_of::<M>(), align_of::<M>()), (8, 8));
    assert_eq!((size_of::<(M, (NativeError,))>(), align_of::<(M, (NativeError,))>()), (16, 8));
    assert_eq!((size_of::<(NativeResult, M)>(), align_of::<(NativeResult, M)>()), (144, 16));
    let rows = [
        check(FORWARD_AND_TRY, vec![
            t::<Result<Payload, NativeError>>("build_fn.return", 2),
            c::<(Result<Payload, NativeError>,), NativeFlow>("try_build.Try.branch", true),
            h::<Result<Payload, NativeError>>("Try.result.match", true),
            b::<Payload>("Try.Ok.value", false), b::<NativeError>("Try.Err.error", true),
            b::<NativeResidual>("Try.Err.residual", true),
            b::<NativeFlow>("Try.Continue", true), b::<NativeFlow>("Try.Break", true),
            t::<NativeFlow>("Try.branch.return", 2),
            h::<NativeFlow>("question.flow.match", true),
            b::<Payload>("question.Continue.payload", false),
            b::<NativeResidual>("question.Break.residual", true),
        ]),
        check(BUILD_SUCCESS, vec![
            b::<Payload>("try_build.payload", false), t::<Payload>("OwnedCharged.payload", 1),
            t::<OwnedExternalCharge>("OwnedCharged.charge.self", 1),
            b::<OwnedCharged<Payload>>("OwnedCharged.aggregate", false),
            b::<NativeResult>("try_build.Ok", true), t::<NativeResult>("try_build.success.return", 2),
        ]),
        check(BUILD_ERROR, vec![
            c::<(NativeResidual,), NativeResult>("question.FromResidual", true),
            h::<NativeResidual>("FromResidual.match", true),
            b::<NativeError>("FromResidual.Err.error", true),
            c::<(NativeError,), NativeError>("From.identity", true),
            t::<NativeError>("From.identity.return", 2),
            b::<NativeResult>("FromResidual.Err", true), t::<NativeResult>("FromResidual.return", 2),
            t::<NativeResult>("try_build.error.return", 2),
        ]),
        check(&mapper_schedule::<M>(), vec![
            b::<NativeResult>("construct_local.result", true),
            b::<&Option<Error>>("mapper.failure.loan", false),
            c::<(&Option<Error>,), M>("mapper.factory", false),
            t::<&Option<Error>>("mapper.capture.failure", 1),
            b::<M>("mapper.closure", false), t::<M>("mapper.factory.return", 2),
            c::<(NativeResult, M), LocalResult>("Result.map_err", true),
            h::<NativeResult>("map_err.result.match", true),
        ]),
        check(MAP_SUCCESS, vec![
            b::<OwnedCharged<Payload>>("map_err.Ok.output", false),
            b::<LocalResult>("map_err.Ok", true), t::<LocalResult>("map_err.success.arm.forward", 1),
        ]),
        check(&map_error::<M>(), vec![
            b::<NativeError>("map_err.Err.native", true),
            c::<(M, (NativeError,)), Error>("mapper.FnOnce", true),
            b::<Option<Error>>("mapper.failure.copy", true),
            b::<Error>("mapper.Error.Native.eager", true),
            c::<(Option<Error>, Error), Error>("Option.unwrap_or", true),
            h::<Option<Error>>("unwrap_or.match", true), b::<Error>("unwrap_or.Some.error", true),
            t::<Error>("unwrap_or.Some.forward", 1), t::<Error>("unwrap_or.None.default.forward", 1),
            t::<Error>("unwrap_or.return", 2), t::<Error>("mapper.return", 2),
            b::<LocalResult>("map_err.Err", true), t::<LocalResult>("map_err.error.arm.forward", 1),
        ]),
        check(RETURN, vec![t::<LocalResult>("map_err.return", 2), t::<LocalResult>("construct_local.return", 2)]),
    ];
    assert_eq!(rows, [[23, 24, 2378], [6, 5, 1216], [16, 14, 1261],
        [18, 11, 1274], [4, 4, 704], [22, 23, 761], [0, 0, 512]]);
    assert_eq!(rows.map(|kvp| kvp.into_iter().sum::<u128>()), [2425, 1227, 1291, 1303, 712, 806, 512]);
    assert_eq!(quote_with_mapper::<M>(), Ok(LocalOutputHandoffOnly {
        forward_and_try: 2425, build_success: 1227, build_error: 1291,
        mapper_schedule: 1303, map_success: 712, map_error: 806, returns: 512, total: 8276,
    }));
    assert_eq!(FIXED_LOCAL_OUTPUT_HANDOFF_ONLY, quote_with_mapper::<M>());
}

#[test]
fn independent_typed_rows_layouts_and_exact_freeze() { independent(error_mapper); }

#[test]
fn checked_folds_refuse_overflow_and_unsupported_mapper_layouts() {
    assert_eq!(finish([u128::MAX, 1, 0, 0, 0, 0, 0]), Err(QuoteError::Overflow));
    assert_eq!(finish([0, 0, 0, 0, 0, u128::MAX, 1]), Err(QuoteError::Overflow));
    assert_eq!(finish([u64::MAX as u128, 0, 0, 0, 0, 0, 1]), Err(QuoteError::Overflow));
    assert_eq!(finish([u64::MAX as u128, 0, 0, 0, 0, 0, 0]).unwrap().total, u64::MAX);
    assert_eq!(quote_with_mapper::<()>(), Err(QuoteError::UnsupportedLayout));
    let mut bad = transfer::<u8>("overflow", 1);
    bad.kvp = [u128::MAX, 1, 0];
    assert_eq!(event_work(bad), Err(QuoteError::Overflow));
    bad.kvp = [0, 0, u128::MAX];
    assert_eq!(fold(&[bad, transfer::<u8>("one", 1)]), Err(QuoteError::Overflow));
}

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
fn exact_native_try_build_and_local_mapper_sources_preserve_boundaries_and_order() {
    let native = include_str!("../../pllm-garble/src/shared_allocation.rs");
    assert_eq!(body(native, "pub fn try_build<T>"), compact(r#"
        let inline_bytes = size_of::<OwnedCharged<T>>()
            .checked_sub(size_of::<Self>()).ok_or(Error::Resource)?;
        let payload_bytes = self.payload_bytes().checked_add(inline_bytes).ok_or(Error::Resource)?;
        self.resize_payload(payload_bytes)?;
        let payload = build(self.budget())?;
        Ok(OwnedCharged { payload, charge: self, })
    "#));
    let source = include_str!("json_value_projection.rs");
    assert_eq!(body(source, "fn build_fn<P: Projection>"), compact("move |_| capture.build::<P>()"));
    assert_eq!(body(source, "fn error_mapper("), compact(
        "move |native| failure.unwrap_or(Error::Native(native))"));
    assert!(compact(source).contains(&compact(
        "fn error_mapper(failure: &Option<Error>) -> impl FnOnce(NativeError) -> Error + '_")));
    assert_eq!(body(source, "fn construct_local<P: Projection>"), compact(r#"
        let mut meter = Meter { used: quote.resources.work.quotation, limit: quote.limits.max_work, };
        meter.pay(quote.resources.work.construction)?;
        meter.pay(quote.resources.work.numeric)?;
        meter.pay(quote.resources.work.census)?;
        let payload = construction_payload::<P>(&quote)?;
        quote.charge.resize_payload(payload).map_err(Error::Native)?;
        let ValueQuote { original, charge, limits, counts, resources } = quote;
        let mut failure = None;
        let result = charge.try_build(build_fn::<P>(Capture {
            original, limits, counts, work: resources.work, failure: &mut failure,
        }));
        result.map_err(error_mapper(&failure))
    "#));
    // Same-width immutable loans are not the reviewed logical retirement cells.
    assert_eq!(body(include_str!("logical_quote.rs"), "fn cell<T>"), compact(r#"
        Cell { layout: [size_of::<T>(), align_of::<T>()],
            loan: [size_of::<&mut T>(), align_of::<&mut T>()], tag }
    "#));
    assert_eq!(body("fn selected() { { nested() } tail() } fn other() { excluded() }", "fn selected()"),
        "{nested()}tail()");
}

#[test]
fn mapper_keeps_saved_parser_error_and_native_fallback() {
    for native in [NativeError::Domain, NativeError::Unsupported, NativeError::Resource,
        NativeError::Allocation, NativeError::Randomness, NativeError::Context, NativeError::Consumed]
    {
        assert_eq!(error_mapper(&None)(native), Error::Native(native));
        assert_eq!(error_mapper(&Some(Error::InvalidNumber))(native), Error::InvalidNumber);
    }
}

#[test]
fn source_oracle_pins_generic_types_not_merely_same_widths() {
    let source = include_str!("json_value_projection_local_output_handoff_quote.rs");
    assert!(body(source, "fn quote_with_mapper<M>").starts_with(&compact(
        "if !reviewed_layout::<M>() { return Err(QuoteError::UnsupportedLayout); }")));
    assert_eq!(body(source, "fn quote_local_output_handoff_only<'a, M>"), "quote_with_mapper::<M>()");
    let tokens = compact(source);
    for alias in ["type F = <ExperimentProjection as Projection>::Facts;", "type P = Projected<F>;",
        "type E = NativeError;", "type D = Error;", "type Y = Result<P, E>;",
        "type O = OwnedCharged<P>;", "type Q = Result<O, E>;", "type Z = Result<O, D>;",
        "type Residual = Result<Infallible, E>;", "type Flow = ControlFlow<Residual, P>;"]
    {
        assert_eq!(tokens.matches(&compact(alias)).count(), 1, "changed row alias: {alias}");
    }
    for (name, expected) in [
        ("FORWARD_AND_TRY", r#"
            transfer::<Y>("build_fn.return", 2),
            call::<(Y,), Flow>("try_build.Try.branch", true),
            branch::<Y>("Try.result.match", true),
            bind::<P>("Try.Ok.value", false), bind::<E>("Try.Err.error", true),
            bind::<Residual>("Try.Err.residual", true),
            bind::<Flow>("Try.Continue", true), bind::<Flow>("Try.Break", true),
            transfer::<Flow>("Try.branch.return", 2),
            branch::<Flow>("question.flow.match", true),
            bind::<P>("question.Continue.payload", false),
            bind::<Residual>("question.Break.residual", true),
        "#),
        ("BUILD_SUCCESS", r#"
            bind::<P>("try_build.payload", false), transfer::<P>("OwnedCharged.payload", 1),
            transfer::<OwnedExternalCharge>("OwnedCharged.charge.self", 1),
            bind::<O>("OwnedCharged.aggregate", false), bind::<Q>("try_build.Ok", true),
            transfer::<Q>("try_build.success.return", 2),
        "#),
        ("BUILD_ERROR", r#"
            call::<(Residual,), Q>("question.FromResidual", true),
            branch::<Residual>("FromResidual.match", true), bind::<E>("FromResidual.Err.error", true),
            call::<(E,), E>("From.identity", true), transfer::<E>("From.identity.return", 2),
            bind::<Q>("FromResidual.Err", true), transfer::<Q>("FromResidual.return", 2),
            transfer::<Q>("try_build.error.return", 2),
        "#),
        ("MAP_SUCCESS", r#"
            bind::<O>("map_err.Ok.output", false), bind::<Z>("map_err.Ok", true),
            transfer::<Z>("map_err.success.arm.forward", 1),
        "#),
        ("RETURN", r#"
            transfer::<Z>("map_err.return", 2), transfer::<Z>("construct_local.return", 2),
        "#),
    ] {
        let selector = compact(&format!("const {name}: &[Event] = &["));
        assert_eq!(tokens.matches(&selector).count(), 1, "ambiguous row selector: {name}");
        assert_eq!(tokens.split_once(&selector).unwrap().1.split_once("];").unwrap().0, compact(expected));
    }
    assert_eq!(body(source, "fn mapper_schedule<M>"), compact(r#"
        [bind::<Q>("construct_local.result", true),
         bind::<&Option<D>>("mapper.failure.loan", false),
         call::<(&Option<D>,), M>("mapper.factory", false),
         transfer::<&Option<D>>("mapper.capture.failure", 1),
         bind::<M>("mapper.closure", false), transfer::<M>("mapper.factory.return", 2),
         call::<(Q, M), Z>("Result.map_err", true), branch::<Q>("map_err.result.match", true)]
    "#));
    assert_eq!(body(source, "fn map_error<M>"), compact(r#"
        [bind::<E>("map_err.Err.native", true), call::<(M, (E,)), D>("mapper.FnOnce", true),
         bind::<Option<D>>("mapper.failure.copy", true), bind::<D>("mapper.Error.Native.eager", true),
         call::<(Option<D>, D), D>("Option.unwrap_or", true),
         branch::<Option<D>>("unwrap_or.match", true), bind::<D>("unwrap_or.Some.error", true),
         transfer::<D>("unwrap_or.Some.forward", 1), transfer::<D>("unwrap_or.None.default.forward", 1),
         transfer::<D>("unwrap_or.return", 2), transfer::<D>("mapper.return", 2),
         bind::<Z>("map_err.Err", true), transfer::<Z>("map_err.error.arm.forward", 1)]
    "#));
    assert!(tokens.contains(&compact("quote_local_output_handoff_only(error_mapper)")));
}
