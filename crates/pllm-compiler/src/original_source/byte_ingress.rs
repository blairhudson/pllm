//! Compiler-private borrowed-byte ingress, not checkpoint authentication.
//!
//! Caller retains the ACTUAL SourceAdmission and a separate terminal charge
//! outside every consuming operation, Result/error adapter and catch_unwind.
//! Neither OwnedBudget nor terminal capacity retains Context. Successful return
//! does not enforce this private lexical obligation on a subsequent caller.
//! Initial root/controller construction uses the existing metadata-only boundary;
//! a refused first reservation is NOT claimed prepaid or invariably burned.
//! No Python, filesystem, entropy, allocator internals, CPU/RSS, production entry,
//! source authentication, or whole-publisher qualification is introduced here.
use super::*;
use pllm_garble::shared_allocation::{OwnedBudget, OwnedBudgetResources};

const EXPERIMENT_BYTES: usize = 32 << 10;

/// Const accounting implication of successful `import_experiment`, not a
/// runtime certificate for an arbitrary Value on the same counter.
pub(crate) struct ImportedExperimentObjectBound(usize);

impl ImportedExperimentObjectBound {
    pub(crate) const fn members(&self) -> usize {
        self.0
    }
}

pub(crate) const IMPORTED_EXPERIMENT_OBJECT_BOUND: ImportedExperimentObjectBound =
    ImportedExperimentObjectBound(crate::plan_input::object_members_from_byte_limit(EXPERIMENT_BYTES));

/// Owns the REAL existing phase, not a numeric permit, duplicate ledger or root.
/// Only reserve_byte_ingress constructs this wrapper, after its entry debit.
/// Legacy reserve_bootstrap_phase(..., 0) cannot bypass the new entry envelope.
/// No fields/layouts/fees of the existing phase or H are changed.
pub(crate) struct ByteIngressPhase { phase: ReserveBootstrapPhase }

/// Exact legacy acquisition order: charge -> try_build inline admission -> copy
/// window -> Vec reserve/exact-capacity refusal -> copy. No parser here. Legacy
/// caller retains its old error mapping and limits. Work is the caller's duty.
pub(crate) fn acquire_raw(
    root: &OwnedBudget, raw: &[u8],
) -> Result<OwnedCharged<Vec<u8>>, NativeError> {
    root.charge_external(raw.len())?.try_build(|_| {
        root.budget().admit_peak(
            root.budget().used_bytes().checked_add(raw.len())
                .ok_or(NativeError::Resource)?,
        )?;
        #[cfg(test)]
        raw_checkpoint(1)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(raw.len()).map_err(|_| NativeError::Resource)?;
        if bytes.capacity() != raw.len() { return Err(NativeError::Resource); }
        #[cfg(test)]
        raw_checkpoint(2)?;
        bytes.extend_from_slice(raw);
        #[cfg(test)]
        RAW_COPY.with(|record| record.set((record.get().0 + 1, bytes.as_ptr() as usize)));
        Ok(bytes)
    })
}

/// Same compiler C9 semantic limits; only the document's raw ceiling differs.
/// Kept generic: original_source must not import a decoder-specific codec.
pub(crate) fn json_limits(max_source_bytes: usize) -> json::Limits {
    json::Limits { max_source_bytes, ..bootstrap_json_limits() }
}

type ReserveArguments = (
    &'static mut SourceAdmission, OwnedExternalCharge, &'static OwnedExternalCharge,
);
type IngressArguments = (
    &'static ByteIngressPhase, &'static SourceAdmission, &'static OwnedBudget,
    &'static OwnedExternalCharge, &'static [u8], OwnedExternalCharge,
);
type CheckArguments = (
    &'static ByteIngressPhase, &'static SourceAdmission, &'static OwnedBudget,
    &'static OwnedExternalCharge, usize, usize, &'static OwnedExternalCharge,
);
type QueryArguments = (
    &'static ByteIngressPhase, &'static SourceAdmission, &'static OwnedExternalCharge,
);
type RawArguments = (&'static OwnedBudget, &'static [u8]);
type RootArguments = (OwnedExternalCharge, DecoderWorkload);
type ContextArguments = (OwnedExternalCharge, Option<Ledger>);
type ChargeArguments = (&'static OwnedBudget, usize);
type JsonQuoteArguments = (OwnedCharged<Vec<u8>>, OwnedExternalCharge, json::Limits);
// ValueQuote::construct's try_build closure: original moves, the three Copy
// fields copy, and failure is borrowed. These are boundary copies, not another
// scanner/Run/Meter allocation or a second reservation of the raw payload.
type JsonConstructCapture = (
    OwnedCharged<Vec<u8>>, json::Limits, json::SourceCounts, json::Resources,
    &'static mut Option<json::Error>,
);
type JsonFailureArguments = (&'static Option<json::Error>, NativeError);
type ReserveUpdateCapture = (usize, usize);
type ReserveUpdateArguments = (&'static mut ReserveUpdateCapture, usize);

// Independent capacity, NOT traffic S or an assumed spare budget. Four logical
// producer/TX/RX/return endpoints; actual enum padding and residuals are retained.
const fn endpoints<T, E>() -> usize {
    fixed_mul(4, fixed_sum(&[
        size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, E>>(),
        size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, E>, T>>(),
        size_of::<Result<std::convert::Infallible, E>>(),
    ]))
}
// Before working exists: bootstrap_bytes and retained spare arithmetic families.
// After consuming working: the native try_build result and its Try
// residuals still need caller backing through the JSON/compiler error adapters.
const ARITHMETIC_TERMINAL_BYTES: usize = fixed_sum(&[
    endpoints::<usize, json::Error>(), endpoints::<usize, census::Error>(),
    endpoints::<usize, pllm_types::bounded_canonical::borrowed::Error>(),
]);
const IMPORT_NATIVE_TAIL_BYTES: usize = endpoints::<OwnedCharged<ImportedValue>, NativeError>();
const JSON_BOUNDARY_BYTES: usize = fixed_sum(&[
    fixed_mul(2, size_of::<JsonQuoteArguments>()),
    fixed_mul(2, size_of::<JsonConstructCapture>()),
    fixed_mul(2, size_of::<JsonFailureArguments>()),
    fixed_mul(2, size_of::<&Budget>()), // try_build callback's actual/formal
    fixed_mul(4, size_of::<Option<json::Error>>()),
]);
// Initial OwnedBudget::new is NOT backed by a terminal that does not yet exist.
// Its existing initial_reserved_bytes retain: origin Budget, Result<Budget>,
// OwnedBudgetResources, Result<OwnedBudgetResources>, Result<OwnedBudget>, Arc
// destination/handle and Result<(),NativeError>, plus inline OwnedBudget. Their
// single native move/return slots stay on that counter until the last handle;
// this recipe adds no second new/resources call or extra native bootstrap owner.
// The initial resources array/fold is the existing bounded metadata-only layout
// quotation, not storage retrospectively sponsored by the later terminal. Once
// terminal is reserved it covers the additional compiler propagation/captures
// below. The importer working inventory separately backs scanner, Run, Meter,
// Builder, counts, resources and initialized data while that working owner lives;
// JSON_BOUNDARY_BYTES backs the extra caller/capture copies and surviving failure
// local, and IMPORT_NATIVE_TAIL_BYTES survives consumption of that working owner.
// Retained [usize;29] cells A0/A1 exclusively back the actual/formal acquire
// tuple (including the whole slice); CheckArguments is only the old surrogate.
// A2/A3 back four FixedControl selves each for BODY/BYTE.total_work; query uses
// A2. Two raw/compiler five-cell families need322>232 on the reviewed ABI, so
// these arrays NEVER back the final native-to-compiler mapper output family.
// Instead the complete census Resources/error pool lends logical [0,672) to
// C0..C3, stride168, whole slots40/40/40/40/8; tests independently check sizes,
// offsets, alignment and all twenty corresponding cells. Its tail stays spare,
// not concurrently counted as original census cells. This is ledger subdivision,
// not a physical arena, allocation, release, second owner or traffic-S credit.
// C Result/ControlFlow/residual cells stay distinct from C T custody: C0.T is
// success producer, C1.T is wrapper `original`; configuration moves via C2.T
// raw actual and C3.T prepare formal/local, through identity/limits/debit, then
// into JSON actual/formal tuples. Experiment moves C1.T directly there. Neither
// wrapper `?` nor entry into preparation releases the census-to-C assignment;
// later runtime census reuse waits for all T and adapter transfers to retire.
// Error/unwind before JSON retires raw during cleanup, without census reuse.
// Native family N0/N1.Result back raw return producer/TX, N2/N3.Result back
// whole (native Result, actual Error::Native function item) actual/formal.
// NativeError cells2/3 back error producer/TX, cells0/1 whole mapper tuples;
// compiler Error cells4..7 back its output, distinct from Quote cells0..3 and
// C Result/residual cells. Native ControlFlow/full residual cells stay native.
// Earlier factory/peak endpoints retire before these ordered reuses. The actual
// item and whole tuple inequalities are independent test obligations, not an
// assumption that a function pointer or native residual is a compiler cell.
const TERMINAL_BYTES: usize = fixed_sum(&[
    ARITHMETIC_TERMINAL_BYTES, IMPORT_NATIVE_TAIL_BYTES, JSON_BOUNDARY_BYTES,
    fixed_mul(2, size_of::<ReserveArguments>()),
    fixed_mul(2, size_of::<IngressArguments>()),
    fixed_mul(2, size_of::<CheckArguments>()),
    fixed_mul(2, size_of::<QueryArguments>()),
    fixed_mul(2, size_of::<RawArguments>()),
    fixed_mul(2, size_of::<RootArguments>()),
    fixed_mul(2, size_of::<ContextArguments>()),
    fixed_mul(2, size_of::<ChargeArguments>()),
    fixed_mul(2, size_of::<(&OwnedBudget, &[u8])>()), // copy closure actual/formal
    endpoints::<SourceAdmission, Error>(), endpoints::<ReserveBootstrapPhase, Error>(),
    endpoints::<ByteIngressPhase, Error>(),
    endpoints::<Arc<OwnedCharged<Context>>, Error>(),
    endpoints::<OwnedCharged<Context>, NativeError>(),
    endpoints::<Context, NativeError>(),
    endpoints::<PrivatePreparedConfiguration, Error>(),
    endpoints::<OwnedExternalCharge, NativeError>(),
    endpoints::<OwnedCharged<Vec<u8>>, NativeError>(),
    endpoints::<OwnedCharged<ImportedValue>, Error>(),
    endpoints::<OwnedCharged<ImportedValue>, json::Error>(),
    endpoints::<json::ValueQuote, json::Error>(),
    endpoints::<usize, Error>(), endpoints::<usize, NativeError>(),
    endpoints::<u64, Error>(), endpoints::<(), Error>(), endpoints::<(), NativeError>(),
    endpoints::<u64, std::num::TryFromIntError>(),
    endpoints::<usize, std::num::TryFromIntError>(),
    endpoints::<Vec<u8>, NativeError>(), endpoints::<json::Limits, Error>(),
    endpoints::<(), std::collections::TryReserveError>(),
    endpoints::<MutexGuard<'static, Ledger>, std::sync::PoisonError<MutexGuard<'static, Ledger>>>(),
    endpoints::<census::Resources, census::Error>(),
    endpoints::<pllm_types::bounded_canonical::borrowed::Resources,
        pllm_types::bounded_canonical::borrowed::Error>(),
    endpoints::<Layout, std::alloc::LayoutError>(),
    endpoints::<(Layout, usize), std::alloc::LayoutError>(),
    fixed_mul(4, size_of::<json::Limits>()),
    fixed_mul(4, size_of::<(usize, pllm_types::bounded_canonical::borrowed::Order)>()),
    fixed_mul(2, size_of::<Failure<'static>>()),
    fixed_mul(4, size_of::<[usize; 29]>()), // retained A0/A1 acquire; A2/A3 total_work
    fixed_mul(2, size_of::<std::array::IntoIter<usize, 29>>()),
    fixed_mul(4, size_of::<[usize; 22]>()), // original context inventory/fold
    fixed_mul(2, size_of::<std::array::IntoIter<usize, 22>>()),
    // Explicit partition of the former sixteen scalar cells: native updater
    // capture/arguments after terminal admission, then eight arithmetic locals.
    fixed_mul(2, size_of::<ReserveUpdateCapture>()),
    fixed_mul(2, size_of::<ReserveUpdateArguments>()),
    fixed_mul(8, size_of::<usize>()), fixed_mul(8, size_of::<bool>()),
    fixed_mul(8, size_of::<Error>()), fixed_mul(8, size_of::<NativeError>()),
    size_of::<&SourceAdmission>(), size_of::<&OwnedExternalCharge>(),
]);

// The normalization is the existing logical F(L,M), not a decimal work tariff.
// Each retained source-line unit expands to <=16 lanes and <=16 bounded leaves
// plus its terminals (272); nominal cross-products include whole Results and
// ControlFlow/residual forms. Source/helper expansion rows below deliberately
// retain whole function lines, including conservative inactive branches.
pub(super) const NOMINAL: usize = fixed_max(&[
    QUERY_NOMINAL, fixed_nominal!(ReserveArguments), fixed_nominal!(IngressArguments),
    fixed_nominal!(CheckArguments), fixed_nominal!(QueryArguments),
    fixed_nominal!(RawArguments), fixed_nominal!(OwnedBudgetResources),
    fixed_nominal!(OwnedBudget), fixed_nominal!(Vec<u8>),
    fixed_nominal!(OwnedCharged<Vec<u8>>), fixed_nominal!(json::ValueQuote),
    fixed_nominal!(Failure<'static>), fixed_nominal!([usize; 29]),
    fixed_nominal!(std::array::IntoIter<usize, 29>),
    fixed_nominal!(ByteIngressPhase), fixed_nominal!(census::Resources),
    fixed_nominal!(pllm_types::bounded_canonical::borrowed::Resources),
    fixed_nominal!(std::collections::TryReserveError),
    fixed_nominal!((Layout, usize)),
    fixed_nominal!(RootArguments), fixed_nominal!(ContextArguments),
    fixed_nominal!(ChargeArguments), fixed_nominal!(Context),
    fixed_nominal!(JsonQuoteArguments), fixed_nominal!(JsonConstructCapture),
    fixed_nominal!(JsonFailureArguments), fixed_nominal!(Option<json::Error>),
    fixed_nominal!(ReserveUpdateCapture), fixed_nominal!(ReserveUpdateArguments),
    // Name the repaired pairs even where the inherited cross-product already
    // dominates them. Poison/try-reserve are not errors in fixed_nominal!'s grid.
    fixed_error_nominal!(usize, json::Error),
    fixed_error_nominal!(usize, census::Error),
    fixed_error_nominal!(usize, pllm_types::bounded_canonical::borrowed::Error),
    fixed_error_nominal!(OwnedCharged<ImportedValue>, NativeError),
    fixed_error_nominal!(MutexGuard<'static, Ledger>, std::sync::PoisonError<MutexGuard<'static, Ledger>>),
    fixed_error_nominal!((), std::collections::TryReserveError),
]);

#[cfg(test)]
#[test]
fn bounded_ingress_nominal_alias_is_exact() {
    assert_eq!(super::BYTE_INGRESS_NOMINAL_MAX, NOMINAL);
}

// Named existing finite helper closures. Std Layout/Arc/Mutex/Vec and the atomic
// update primitive remain their existing opaque logical operations, not physical
// instruction/retry claims. A native reserve calls reserve_update once logically.
const RESERVE_NATIVE_LINES: usize = fixed_sum(&[16, 6, 4]); // reserve/update/error
const CHARGE_NATIVE_LINES: usize = fixed_sum(&[10, RESERVE_NATIVE_LINES]);
const RESIZE_NATIVE_LINES: usize = fixed_sum(&[12, RESERVE_NATIVE_LINES, 4]);
const BUILD_NATIVE_LINES: usize = fixed_sum(&[18, RESIZE_NATIVE_LINES, 4]);
const ARC_LINES: usize = fixed_sum(&[15, fixed_mul(2, 3)]);
const ATTEMPT_LINES: usize = fixed_sum(&[30, 7, 48, ARC_LINES, fixed_mul(4, 3)]);
// Initial successful recipe ONLY: one OwnedBudget::new; root, terminal, phase
// charges; SourceAdmission::new; one root/phase floor query each; this reservation.
// Existing context's 22-cell fold is bounded by 24 iterations + two terminals. Root
// query/new check each evaluate the existing context inventory; no fee/layout
// constant of H or legacy source construction is changed.
const CONTEXT_LINES: usize = fixed_sum(&[29, fixed_mul(26, 4), ARC_LINES, 3]);
const ENTRY_LINES: usize = fixed_sum(&[
    16, 8, 15, ATTEMPT_LINES, // new wrapper, terminal check, reserve phase
    3, 14, 13, 35, fixed_mul(9, 2), RESERVE_NATIVE_LINES, // OwnedBudget creation
    fixed_mul(3, CHARGE_NATIVE_LINES),
    15, 11, BUILD_NATIVE_LINES, // admission/new_context
    fixed_mul(3, fixed_sum(&[5, CONTEXT_LINES, 6])),
    48, ARC_LINES, 3, // caller primitive-controller floor query
    // Nine concrete calls in the recipe: new budget; three floor queries;
    // three charge_external calls; new admission; reserve_byte_ingress. Each
    // retains producer/TX/RX/return argument/Result transition units. Arbitrary
    // surrounding caller control is NOT priced by this finite recipe.
    fixed_mul(9, 4),
    13, // Budget::allocation (opaque allocator operation, cfg-test branches kept)
    13, 8, 6, 4, // Admission/Context/OwnedBudget drop + release_bytes
    fixed_mul(3, 9), // three initial charge drops: 5-line Drop + 4-line release
]);
// Getter directly returns a const Result: entry, value, exit, then whole Result
// producer/TX/RX/return. No runtime census/layout fold remains in this getter;
// later JSON census/parser work and legacy dynamic quoting remain unchanged.
const JSON_BOOTSTRAP_LINES: usize = fixed_sum(&[1, 1, 1, 1, 1, 1, 1]);
// Finite helper homes (<=16 control lanes, <=16 leaves each, plus terminals):
// validate expands check_ingress/check_terminal/check_usable, 5/5/6 units.
// check_terminal's identity unit sponsors budget->charge.budget (3+3) and
// is_for->budget (3+3), at most13 lanes including caller. Payload accessors use
// lanes2..4 in their own call-site units; check_usable/debit/Failure similarly
// sponsor root.payload there. Query's QUERY.total_work uses lanes2..9 of its
// debit call-site unit; its self endpoints occupy A2, not result scalar cells.
// CHECK's four helper units have exclusive homes:
// C1 BODY.total_work (8 controls), C2 BYTE.total_work (8),
// C3 prefix budget->used_bytes (3+3), C4 budget->admit_peak (3+7).
// Acquire identity checks sponsor their two accessor chains in separate units
// (at most13 lanes); its three checked adds each retain a three-unit expansion.
// Raw callback budget accessors/used_bytes use its own source units, NOT C3/C4;
// callback admit_peak has BODY's separate seven-unit row. Native charge/build/
// resize/reserve retain the expansions above, including callback and release.
// Std Arc/atomic/checked arithmetic/Option/Result/Try remain logical leaves:
// argument producers/transfers1..4, application5, return6, adapter7..8,
// Result9, Try10, ControlFlow11, residual12, return13, branch/retirement14..16.
// Separately expanded repository helpers are never re-expanded as these leaves.
const VALIDATE_LINES: usize = fixed_sum(&[5, 5, 6]); // check_ingress/terminal/usable
const DEBIT_LINES: usize = 11;
const CHECK_LINES: usize = fixed_sum(&[
    24, VALIDATE_LINES, DEBIT_LINES, 8, fixed_mul(3, 3), 4,
    JSON_BOOTSTRAP_LINES,
]);
const QUERY_LINES: usize = fixed_sum(&[
    14, VALIDATE_LINES, DEBIT_LINES, JSON_BOOTSTRAP_LINES, 16,
    fixed_mul(2, 4), CHARGE_NATIVE_LINES, // scalar return + caller working charge
]);
const BODY_LINES: usize = fixed_sum(&[
    24, 14, CHECK_LINES, // experiment + config wrappers; shared checked acquisition
    25, CHARGE_NATIVE_LINES, BUILD_NATIVE_LINES, 7, // extracted raw factory/peak
    16, 12, 3, fixed_mul(2, DEBIT_LINES), // prepare/config limits/Experiment fee
    16, 12, fixed_mul(4, 4), // failure guard/limits; four Result adapter endpoints
    16, 13, 8, fixed_mul(2, 9), // phase/admission/Context; raw + working guard drops
]);
const ENTRY: FixedControl = fixed_cover(ENTRY_LINES, NOMINAL);
const QUERY: FixedControl = fixed_cover(QUERY_LINES, NOMINAL);
const BODY: FixedControl = fixed_cover(BODY_LINES, NOMINAL);
// One byte's read/write/live/dead/retirement fits one normalized unit, M=u8.
// This deliberately replaces the unaccepted (0,4B,3B,B) proposal. Vec capacity
// is uninitialized; the one bulk copy creates exactly B initialized u8 cells.
// No traversal/parser fee is hidden here; parser retains its existing allowance.
const BYTE: FixedControl = fixed_cover(1, size_of::<u8>());
pub(super) const fn sum_work(terms: &[u64]) -> u64 {
    let mut total = 0u64;
    let mut index = 0;
    while index < terms.len() {
        total = match total.checked_add(terms[index]) {
            Some(total) => total, None => panic!("private cut work overflow"),
        };
        index += 1;
    }
    total
}
pub(super) const fn stage_s_entry_work(nominal: usize) -> u64 {
    fixed_cover(ENTRY_LINES, nominal).total_work()
}
const MAX_INGRESS_WORK: u64 = sum_work(&[
    ENTRY.total_work(), 1, QUERY.total_work(), QUERY.total_work(),
    BODY.total_work(), BODY.total_work(),
    match BYTE.total_work().checked_mul((EXPERIMENT_BYTES + BOOTSTRAP_CONFIG_BYTES) as u64) {
        Some(bytes) => bytes, None => panic!("private cut byte work overflow"),
    },
    1_000_000_000, 1_000_000_000,
]);
const PRIVATE_H_WORK: u64 = sum_work(&[
    COVER_RESERVE_WORK, super::QUERY_WORK, BODY_WORK, EARLY_EXPOSE_WORK,
]);
const MAX_PRIVATE_CUT_FIXED_WORK: u64 = sum_work(&[MAX_INGRESS_WORK, PRIVATE_H_WORK]);
// Actual target sizeof/cross-product maxima participate through ENTRY/QUERY/
// BODY and the unchanged H constants, not symbolic guessed M or unused S.
// This is the finite recipe: entry once, two working queries, one maximum-size
// Experiment, one maximum-size config, one H reserve/query/body/resources call.
// Conditional readiness ONLY: actual additional model/source/factory/request-
// grant work AND any included extra callers/policy/repeats must be independently
// paid on this same ledger and <= this residual (or the smaller residual of a
// restricted actual ledger/limits). The constant neither grants that work nor
// promises every generic model fits. No geometry/issuer/adapters are activated.
const MAX_PRIVATE_CUT_REMAINING_WORK: u64 = match BOOTSTRAP_SOURCE_WORK.checked_sub(MAX_PRIVATE_CUT_FIXED_WORK) {
    Some(remaining) => remaining,
    None => panic!("maximum private ingress plus H controls exceeds existing SOURCE ceiling"),
};
const _: () = {
    assert!(ENTRY.total_work() > 0 && QUERY.total_work() > 0 && BODY.total_work() > 0);
    assert!(MAX_PRIVATE_CUT_REMAINING_WORK > 0);
};

fn work(raw_bytes: usize) -> Result<u64, Error> {
    let bytes = u64::try_from(raw_bytes).map_err(|_| Error::Overflow)?;
    BODY.total_work().checked_add(BYTE.total_work().checked_mul(bytes)
        .ok_or(Error::Overflow)?).ok_or(Error::Overflow)
}

// Borrowed Experiment must burn on Err/unwind even though its phase stays with
// caller. No observer/second Arc, refund, configuration authority, or retry token.
struct Failure<'a> { attempt: &'a PrimitiveAttempt, complete: bool }
impl Drop for Failure<'_> {
    fn drop(&mut self) {
        if !self.complete {
            if let Some(ledger) = &self.attempt.root.payload().ledger {
                let mut ledger = match ledger.lock() {
                    Ok(ledger) => ledger, Err(poisoned) => poisoned.into_inner(),
                };
                ledger.burned = true;
            }
        }
    }
}

fn check_terminal(admission: &SourceAdmission, terminal: &OwnedExternalCharge) -> Result<(), Error> {
    if !terminal.is_for(admission.root.budget()) { return Err(Error::Counter); }
    if terminal.payload_bytes() < TERMINAL_BYTES { return Err(Error::Capacity); }
    Ok(())
}

impl SourceAdmission {
    pub(crate) const fn byte_ingress_terminal_bytes() -> usize { TERMINAL_BYTES }

    /// One fixed successful initial recipe, described by ENTRY_LINES above.
    /// Caller owns admission AND terminal across this call and its returned tail.
    /// No claim pays arbitrary upstream caller operations or pre-Context refusal.
    pub(crate) fn reserve_byte_ingress(
        &mut self, controller: OwnedExternalCharge, terminal: &OwnedExternalCharge,
    ) -> Result<ByteIngressPhase, Error> {
        check_terminal(self, terminal)?;
        let phase = self.reserve_bootstrap_phase(controller, ENTRY.total_work())?;
        Ok(ByteIngressPhase { phase })
    }

    pub(crate) fn reserve_byte_ingress_stage_s(
        &mut self, controller: OwnedExternalCharge, terminal: &OwnedExternalCharge,
    ) -> Result<ByteIngressPhase, Error> {
        check_terminal(self, terminal)?;
        let phase = self.reserve_bootstrap_phase(controller, STAGE_S_FIRST_VISITS)?;
        Ok(ByteIngressPhase { phase })
    }
}

// Same control skeleton for both expansions. The slot after the debit likewise
// returns the ordinary source, never an alternate output owner.
macro_rules! experiment_import_body {
    (
        let mut $failure:ident = $arm:expr;
        let $original:ident = $acquire:expr;
        let $limits:ident = $json_limits:expr;
        $payer:ident.phase.attempt.debit($fee:expr)?;
        let $source:ident = $build:expr;
        $guard:ident.complete = true;
        Ok($returned:ident)
    ) => {{
        let mut $failure = $arm;
        let $original = $acquire;
        let $limits = $json_limits;
        $payer.phase.attempt.debit($fee)?;
        let $source = $build;
        $guard.complete = true;
        Ok($returned)
    }};
}

// Capture the ordinary importer once. The test expansion substitutes its fee
// operand and splices an inventory borrow between quote and construct.
macro_rules! define_experiment_importers {
    (
        $(#[$doc:meta])*
        $vis:vis fn $name:ident(&mut $this:ident, $($arg:ident: $ty:ty),+ $(,)?)
            -> $output:ty
        {
            let mut $failure:ident = $arm:expr;
            let $original:ident = $acquire:expr;
            let $limits:ident = $json_limits:expr;
            $payer:ident.phase.attempt.debit($fee:expr)?;
            let $source:ident = $json:ident::quote($raw_owner:ident, $working_owner:ident, $limits_arg:ident)
                .map_err($quote_error:expr)?.construct().map_err($factory_error:expr)?;
            $guard:ident.complete = true;
            Ok($returned:ident)
        }
    ) => {
        $(#[$doc])*
        $vis fn $name(&mut $this, $($arg: $ty),+) -> $output {
            experiment_import_body! {
                let mut $failure = $arm;
                let $original = $acquire;
                let $limits = $json_limits;
                $payer.phase.attempt.debit($fee)?;
                let $source = $json::quote($raw_owner, $working_owner, $limits_arg)
                    .map_err($quote_error)?.construct().map_err($factory_error)?;
                $guard.complete = true;
                Ok($returned)
            }
        }

        // Sole caller reserves the candidate terminal before the Stage S
        // reservation. No new checks, quotation or conversions before debit.
        #[cfg(test)]
        fn import_experiment_inventory_for_test(&mut $this, $($arg: $ty),+) -> $output {
            experiment_import_body! {
                let mut $failure = $arm;
                let $original = $acquire;
                let $limits = $json_limits;
                $payer.phase.attempt.debit(guarded_inventory_tests::DEBIT)?;
                let $source = {
                    guarded_inventory_tests::hit_quote();
                    let quote = $json::quote($raw_owner, $working_owner, $limits_arg).map_err($quote_error)?;
                    guarded_inventory_tests::hit_inventory();
                    let borrowed = &quote;
                    let result = borrowed.experiment_scalar_inventory_for_test();
                    match result {
                        Ok(inventory) => {
                            guarded_inventory_tests::saw_inventory(inventory);
                        },
                        Err(error) => {
                            let error = match error {
                                $json::Error::Overflow => Error::Overflow,
                                _ => Error::Quote,
                            };
                            drop(quote);
                            return Err(error);
                        }
                    }
                    guarded_inventory_tests::hit_construct();
                    quote.construct().map_err($factory_error)?
                };
                $guard.complete = true;
                Ok($returned)
            }
        }
    };
}

impl ByteIngressPhase {
    fn check_ingress(&self, admission: &SourceAdmission, terminal: &OwnedExternalCharge) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.phase.attempt.root, &admission.root) { return Err(Error::Counter); }
        check_terminal(admission, terminal)?;
        self.phase.attempt.check_usable()
    }

    /// Paid metadata query. Returned scalar is capacity, not an authority.
    /// Caller reserves working BEFORE import; terminal already covers failures
    /// of this query and of that subsequent child reservation.
    pub(crate) fn byte_ingress_working_bytes(
        &self, admission: &SourceAdmission, terminal: &OwnedExternalCharge,
    ) -> Result<usize, Error> {
        let mut failure = Failure { attempt: &self.phase.attempt, complete: false };
        self.check_ingress(admission, terminal)?;
        self.phase.attempt.debit(QUERY.total_work())?;
        let bytes = json::bootstrap_bytes().map_err(|_| Error::Quote)?;
        failure.complete = true;
        Ok(bytes)
    }

    fn acquire_ingress(
        &self, admission: &SourceAdmission, root: &OwnedBudget,
        terminal: &OwnedExternalCharge, raw: &[u8], maximum: usize,
        working: &OwnedExternalCharge,
    ) -> Result<OwnedCharged<Vec<u8>>, Error> {
        self.check_ingress(admission, terminal)?;
        if !std::ptr::eq(root.budget(), self.phase.attempt.root.budget())
            || !working.is_for(self.phase.attempt.root.budget()) { return Err(Error::Counter); }
        if raw.is_empty() || raw.len() > maximum { return Err(Error::Capacity); }
        // Checked fixed controls and byte events paid on the SAME actual attempt
        // before bootstrap metadata query, child admission, allocation or copy.
        self.phase.attempt.debit(work(raw.len())?)?;
        let required = json::bootstrap_bytes().map_err(|_| Error::Quote)?;
        if working.payload_bytes() < required { return Err(Error::Capacity); }
        // Prospective raw child + its exact inline padding + borrowed copy window.
        // Parent terminal stays independently reserved if ANY child step fails.
        let raw_charge = add(raw.len(), size_of::<OwnedCharged<Vec<u8>>>())?;
        let peak = add(add(root.budget().used_bytes(), raw_charge)?, raw.len())?;
        root.budget().admit_peak(peak).map_err(Error::Native)?;
        acquire_raw(root, raw).map_err(Error::Native)
    }

    define_experiment_importers! {
    /// Nonconsuming Experiment import. Every admitted failure is sticky even
    /// though caller retains phase. Existing compiler JSON semantics unchanged.
    pub(crate) fn import_experiment(
        &mut self, admission: &SourceAdmission, root: &OwnedBudget,
        terminal: &OwnedExternalCharge, raw: &[u8], working: OwnedExternalCharge,
    ) -> Result<OwnedCharged<ImportedValue>, Error> {
        let mut failure = Failure { attempt: &self.phase.attempt, complete: false };
        let original = self.acquire_ingress(admission, root, terminal, raw, EXPERIMENT_BYTES, &working)?;
        let limits = json_limits(EXPERIMENT_BYTES);
        // Existing importer allowance BEFORE quote/parser; never LegacyReported.
        self.phase.attempt.debit(u64::try_from(limits.max_work).map_err(|_| Error::Overflow)?)?;
        let source = json::quote(original, working, limits).map_err(|_| Error::Quote)?
            .construct().map_err(|_| Error::Factory)?;
        failure.complete = true;
        Ok(source)
    }
    }

    /// Consuming config acquisition. Only existing prepare_configuration creates
    /// genuine PrivatePreparedConfiguration and pays its 10^9 allowance ONCE.
    pub(crate) fn acquire_configuration(
        self, admission: &SourceAdmission, root: &OwnedBudget,
        terminal: &OwnedExternalCharge, raw: &[u8], working: OwnedExternalCharge,
    ) -> Result<PrivatePreparedConfiguration, Error> {
        let original = self.acquire_ingress(admission, root, terminal, raw, BOOTSTRAP_CONFIG_BYTES, &working)?;
        self.phase.prepare_configuration(original, working)
    }
}

#[cfg(test)]
#[path = "guarded_inventory_tests.rs"]
mod guarded_inventory_tests;

#[cfg(all(test, unix))]
impl ByteIngressPhase {
    pub(super) fn first_operation_attempt(&self) -> &PrimitiveAttempt {
        &self.phase.attempt
    }
}

#[cfg(test)]
impl ByteIngressPhase {
    /// Nominal stop at the actual paid Experiment quote. No alternate quote,
    /// debit, traversal, resize, factory, or header/config dispatch here.
    pub(crate) fn experiment_scalar_prefix_for_test(
        &mut self, admission: &SourceAdmission, root: &OwnedBudget,
        terminal: &OwnedExternalCharge, raw: &[u8], working: OwnedExternalCharge,
    ) -> Result<json::ValueQuote, Error> {
        let mut failure = Failure { attempt: &self.phase.attempt, complete: false };
        let original = self.acquire_ingress(admission, root, terminal, raw, EXPERIMENT_BYTES, &working)?;
        let limits = json_limits(EXPERIMENT_BYTES);
        self.phase.attempt.debit(u64::try_from(limits.max_work).map_err(|_| Error::Overflow)?)?;
        let quote = json::quote(original, working, limits).map_err(|_| Error::Quote)?;
        failure.complete = true;
        Ok(quote)
    }

    /// Exercise the real Experiment prefix under its failure guard, but choose
    /// the test-only construction at the quote boundary. No production importer
    /// or funded projection path uses this splice.
    pub(crate) fn with_experiment_quote_for_test<T>(
        &mut self, admission: &SourceAdmission, root: &OwnedBudget,
        terminal: &OwnedExternalCharge, raw: &[u8], working: OwnedExternalCharge,
        construct: impl FnOnce(json::ValueQuote, *const u8) -> Result<T, json::Error>,
    ) -> Result<T, Error> {
        let mut failure = Failure { attempt: &self.phase.attempt, complete: false };
        let before = RAW_COPY.with(|copy| copy.get().0);
        let original = self.acquire_ingress(admission, root, terminal, raw, EXPERIMENT_BYTES, &working)?;
        let pointer = original.payload().as_ptr();
        assert_ne!(pointer, raw.as_ptr());
        assert!(std::ptr::eq(original.budget(), root.budget()));
        assert_eq!(RAW_COPY.with(|copy| copy.get()), (before + 1, pointer as usize));
        let limits = json_limits(EXPERIMENT_BYTES);
        self.phase.attempt.debit(u64::try_from(limits.max_work).map_err(|_| Error::Overflow)?)?;
        let quote = json::quote(original, working, limits).map_err(|_| Error::Quote)?;
        let result = construct(quote, pointer).map_err(|_| Error::Factory)?;
        failure.complete = true;
        Ok(result)
    }
}

#[cfg(test)]
impl SourceAdmission {
    pub(crate) fn byte_ingress_configured_for_test(&self) -> bool {
        self.root.payload().configured.get().is_some()
    }
}

#[cfg(test)]
thread_local! {
    static RAW_FAULT: std::cell::Cell<Option<(u8, bool)>> = const { std::cell::Cell::new(None) };
    static RAW_COPY: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Thread-local observation of completed copies and the latest destination.
#[cfg(test)]
pub(crate) fn raw_copy_snapshot_for_test() -> (usize, usize) {
    RAW_COPY.with(std::cell::Cell::get)
}

#[cfg(test)]
fn raw_checkpoint(point: u8) -> Result<(), NativeError> {
    RAW_FAULT.with(|fault| {
        if let Some((armed, unwind)) = fault.get() {
            if armed == point {
                fault.set(None);
                if unwind { panic!("borrowed raw acquisition checkpoint {point}"); }
                return Err(NativeError::Allocation);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
    const BAD_EPSILON: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":-1,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;

    fn workload() -> DecoderWorkload {
        DecoderWorkload { batch: 1, max_input_tokens: 4, max_new_tokens: 2 }
    }
    fn unreserved(limit: usize) -> (OwnedBudget, SourceAdmission, OwnedExternalCharge) {
        RAW_FAULT.with(|fault| fault.set(None));
        RAW_COPY.with(|copy| copy.set((0, 0)));
        let budget = OwnedBudget::new(limit).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let controller = budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
        let admission = SourceAdmission::new(controller, workload()).unwrap();
        (budget, admission, terminal)
    }
    fn reserve(budget: &OwnedBudget, admission: &mut SourceAdmission, terminal: &OwnedExternalCharge)
        -> Result<ByteIngressPhase, Error>
    {
        admission.reserve_byte_ingress(budget.charge_external(
            OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), terminal)
    }
    fn fresh() -> (OwnedBudget, SourceAdmission, OwnedExternalCharge, ByteIngressPhase) {
        let (budget, mut admission, terminal) = unreserved(MAX_ALLOCATION_BYTES);
        let phase = reserve(&budget, &mut admission, &terminal).unwrap();
        (budget, admission, terminal, phase)
    }
    fn working(budget: &OwnedBudget, admission: &SourceAdmission, terminal: &OwnedExternalCharge,
        phase: &ByteIngressPhase) -> OwnedExternalCharge
    {
        let bytes = phase.byte_ingress_working_bytes(admission, terminal).unwrap();
        budget.charge_external(bytes).unwrap()
    }
    fn ledger(admission: &SourceAdmission) -> (u64, bool) {
        let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
        (ledger.used, ledger.burned)
    }
    fn ceiling(admission: &SourceAdmission, limit: u64) {
        admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().limit = limit;
    }
    fn copies() -> usize { RAW_COPY.with(|copy| copy.get().0) }
    fn padded(len: usize) -> Vec<u8> {
        let mut raw = vec![b' '; len];
        raw[..2].copy_from_slice(b"{}");
        raw
    }
    fn limits() -> Limits {
        Limits {
            expansion: DecoderExpansionBudget { max_layers: 8, max_feature_width: 128,
                max_attention_heads: 8, max_vocabulary: 128, max_tensor_elements: 32768 },
            factory: ConfigLowererLimits { max_operations_per_phase: 256, max_string_bytes: 1024,
                max_attribute_nodes: 32768, max_retained_strings: 1 << 20,
                max_factory_bytes: 64 << 20 },
            max_work: BOOTSTRAP_SOURCE_WORK, max_working_payload: MAX_ALLOCATION_BYTES,
        }
    }
    fn request() -> source_work::RequestSourceLimits {
        // Normal unit-test fixture, never a production request-source issuer.
        source_work::RequestSourceLimits { epochs: 2,
            control_bytes: request_source_control_bytes().unwrap(),
            blocks_per_record: 4096, blocks_total: 21845,
            source_domain_bytes: b"pllm.replicated-decoder.source-descriptors.v1".len() as u64,
            row_energy_domain_bytes: b"public-row-l1-energy/v1".len() as u64,
            norm_domain_bytes: b"pllm.replicated-decoder.public-source-block-norms.v1".len() as u64,
            combined_domain_bytes: b"pllm.replicated-decoder.norm-certified-source.v1".len() as u64 }
    }

    #[test]
    fn append_experiment_scalar_inventory_pair_stops_after_paid_ordinary_quote() {
        for (raw, syntax_ok) in [
            (br#"{"x":[1e999],"\u0078":null,"budget":{"max_new_tokens":2}}"#.as_slice(), true),
            (br#"{"x":[1e999,]}"#, false),
        ] {
            let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let terminal = budget.charge_external(TERMINAL_BYTES).unwrap();
            let controller = budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
            let mut admission = SourceAdmission::new_append_s(controller, workload(), u64::MAX).unwrap();
            assert_eq!(ledger(&admission), (APPEND_INITIAL_USED, false));
            let controller = budget.charge_external(
                OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap();
            let mut phase = admission.reserve_byte_ingress_stage_s(controller, &terminal).unwrap();
            let floor = budget.budget().used_bytes();
            let storage = working(&budget, &admission, &terminal, &phase);
            let before = ledger(&admission).0;
            let copy_count = copies();
            let factories = crate::plan_input::allocation_factories_for_test();
            let result = phase.experiment_scalar_prefix_for_test(
                &admission, &budget, &terminal, raw, storage,
            );
            if syntax_ok {
                // Unactivated quote/trace pair ONLY, outside the paid guard.
                // Missing payer: enclosing query quote/debit/refusal/return.
                // Neither the prefix debit nor its importer allowance sponsors
                // this work. No claim of exact/one-short query admission.
                let quote = result.unwrap();
                let mut trace = Vec::new();
                let counts = quote.counts();
                let inventory = quote.experiment_scalar_inventory_pair_for_test(
                    |e| trace.push(e),
                ).unwrap();
                assert_eq!(inventory, [
                    counts.spans, counts.map_entries, counts.map_entries.checked_mul(18).unwrap(),
                    counts.map_entries, counts.map_entries.checked_mul(7).unwrap(),
                ]);
                assert_eq!(trace.iter().map(|e| e.id).collect::<Vec<_>>(), [
                    "inventory.query", "quote.counts", "counts", "inventory.from_counts",
                    "counts.spans", "counts.map_entries", "members.checked_mul.18",
                    "literal_bytes.option", "literal_bytes.match", "literal_bytes.n",
                    "literal_bytes.some", "members.checked_mul.7", "value_bytes.option",
                    "value_bytes.match", "value_bytes.n", "value_bytes.some",
                    "inventory.array.elements", "inventory.fields", "inventory.Ok.payload",
                    "inventory.ok", "from_counts.success.return", "run.result",
                    "run.forward.return",
                ]);
                type InventoryResult = Result<[usize; 5], json::Error>;
                let returns = trace.iter().filter(|e| matches!(
                    e.id, "from_counts.success.return" | "run.forward.return"
                )).map(|e| crate::logical_quote::event_work(*e).unwrap()).sum::<u128>();
                assert_eq!(returns, 4 * size_of::<InventoryResult>() as u128);
                assert_eq!(trace.last(), Some(&crate::logical_quote::transfer::<InventoryResult>(
                    "run.forward.return", 2,
                )));
                assert!(crate::logical_quote::fold(&trace).unwrap()
                    <= u128::from(json::ValueQuote::EXPERIMENT_SCALAR_INVENTORY_WORK.unwrap()));
            } else {
                assert!(matches!(result, Err(Error::Quote)));
            }
            assert_eq!(ledger(&admission), (before + work(raw.len()).unwrap()
                + u64::try_from(json_limits(EXPERIMENT_BYTES).max_work).unwrap(), !syntax_ok));
            assert_eq!(copies(), copy_count + 1);
            assert_eq!(crate::plan_input::allocation_factories_for_test(), factories);
            assert_eq!(budget.budget().used_bytes(), floor);
            assert!(!admission.byte_ingress_configured_for_test());
        }
    }

    #[test]
    fn stage_b_terminal_partition_covers_acquire_and_mapper() {
        use std::convert::Infallible;
        use std::ops::ControlFlow;
        use pllm_types::bounded_canonical::borrowed;

        type ActualAcquireArgs = (
            &'static ByteIngressPhase, &'static SourceAdmission, &'static OwnedBudget,
            &'static OwnedExternalCharge, &'static [u8], usize,
            &'static OwnedExternalCharge,
        );

        // Independent whole-type oracle: no terminal, endpoint or fee helpers.
        fn five_cells<T, E>() -> [Layout; 5] {
            [
                Layout::new::<T>(),
                Layout::new::<Option<T>>(),
                Layout::new::<Result<T, E>>(),
                Layout::new::<ControlFlow<Result<Infallible, E>, T>>(),
                Layout::new::<Result<Infallible, E>>(),
            ]
        }
        fn family_size(cells: &[Layout; 5]) -> usize {
            cells.iter().map(|cell| cell.pad_to_align().size()).sum()
        }
        fn family_align(cells: &[Layout; 5]) -> usize {
            cells.iter().map(Layout::align).max().unwrap()
        }
        // Infer the actual constructor item, without function-pointer coercion,
        // a unit surrogate or a replacement closure. The bound also establishes
        // that its output is exactly the compiler Error of standalone cells4..7.
        fn native_adapter_layouts<F: FnOnce(NativeError) -> Error>(_: F)
            -> (&'static str, Layout, Layout)
        {
            (std::any::type_name::<F>(), Layout::new::<F>(),
                Layout::new::<(Result<OwnedCharged<Vec<u8>>, NativeError>, F)>())
        }

        let actual = Layout::new::<ActualAcquireArgs>();
        let mut reconstructed = Layout::from_size_align(0, 1).unwrap();
        for field in [
            Layout::new::<&ByteIngressPhase>(), Layout::new::<&SourceAdmission>(),
            Layout::new::<&OwnedBudget>(), Layout::new::<&OwnedExternalCharge>(),
            Layout::new::<&[u8]>(), Layout::new::<usize>(),
            Layout::new::<&OwnedExternalCharge>(),
        ] {
            reconstructed = reconstructed.extend(field).unwrap().0;
        }
        let reconstructed = reconstructed.pad_to_align();
        let array = Layout::new::<[usize; 29]>();
        let control = Layout::new::<FixedControl>();
        let mapper = five_cells::<OwnedCharged<Vec<u8>>, Error>();
        let mapper_sum = family_size(&mapper);
        let mapper_two_endpoints = 2 * mapper_sum;
        let mapper_align = family_align(&mapper);
        let census = five_cells::<census::Resources, census::Error>();
        let borrowed = five_cells::<borrowed::Resources, borrowed::Error>();
        // Independently enumerate the complete retained census inventory: four
        // producer/TX/RX/return copies, not a production endpoint/count helper.
        let census_endpoints = [
            Layout::new::<census::Resources>(),
            Layout::new::<Option<census::Resources>>(),
            Layout::new::<Result<census::Resources, census::Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, census::Error>, census::Resources>>(),
            Layout::new::<Result<Infallible, census::Error>>(),
            Layout::new::<census::Resources>(),
            Layout::new::<Option<census::Resources>>(),
            Layout::new::<Result<census::Resources, census::Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, census::Error>, census::Resources>>(),
            Layout::new::<Result<Infallible, census::Error>>(),
            Layout::new::<census::Resources>(),
            Layout::new::<Option<census::Resources>>(),
            Layout::new::<Result<census::Resources, census::Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, census::Error>, census::Resources>>(),
            Layout::new::<Result<Infallible, census::Error>>(),
            Layout::new::<census::Resources>(),
            Layout::new::<Option<census::Resources>>(),
            Layout::new::<Result<census::Resources, census::Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, census::Error>, census::Resources>>(),
            Layout::new::<Result<Infallible, census::Error>>(),
        ];
        let census_budget: usize = census_endpoints.iter().map(|cell| cell.size()).sum();
        let census_align = census_endpoints.iter().map(Layout::align).max().unwrap();
        let native = five_cells::<OwnedCharged<Vec<u8>>, NativeError>();
        let (native_mapper_type, native_mapper, native_receiver) = native_adapter_layouts(Error::Native);
        let native_error_argument = Layout::new::<(NativeError,)>();
        let native_error_cell = Layout::new::<NativeError>();

        // Report all witnesses before assertions, including a failing candidate.
        eprintln!("Stage B native adapter actual F: {native_mapper_type}; item: {native_mapper:?}; whole (Result<OwnedCharged<Vec<u8>>,NativeError>,F): {native_receiver:?}; native five cells: {native:?}");
        eprintln!("Stage B native mapper whole argument (NativeError,): {native_error_argument:?}; standalone NativeError: {native_error_cell:?}; exact compiler Error output cells4..7: {:?}", Layout::new::<Error>());
        eprintln!("Stage B actual acquire tuple: {actual:?}; reconstructed: {reconstructed:?}");
        eprintln!("Stage B FixedControl whole: {control:?}; four self endpoints: {} bytes; array whole: {array:?}",
            4 * control.pad_to_align().size());
        eprintln!("Stage B mapper five cells: {mapper:?}; padded sum: {mapper_sum}; two endpoint bytes: {mapper_two_endpoints}; max alignment: {mapper_align}");
        eprintln!("Stage B retained census Resources five cells: {census:?}; complete twenty-cell budget: {census_budget}; max alignment: {census_align}; assigned logical prefix [0,672)");
        for (name, (mapped, retained)) in ["T", "Option<T>", "Result<T,Error>",
            "ControlFlow<Result<Infallible,Error>,T>", "Result<Infallible,Error>"]
            .into_iter().zip(mapper.iter().zip(census.iter()))
        {
            eprintln!("Stage B corresponding {name}: mapper {mapped:?}; census {retained:?}; size dominance: {}; alignment divisibility: {}; independently asserted below for all four endpoints",
                mapped.size() <= retained.size(), retained.align() % mapped.align() == 0);
        }
        // Explicit one-to-one corresponding-cell witness for all twenty retained
        // cells, independently of the complete-budget sum. Cell 4 always compares
        // the WHOLE compiler residual (including Error::Native) to the WHOLE
        // census residual. This additional witness does not replace the primary
        // reviewed 672-byte logical repack below or certify a different lifetime.
        for (endpoint, retained_indices) in [
            (0usize, [0usize, 1, 2, 3, 4]),
            (1, [5, 6, 7, 8, 9]),
            (2, [10, 11, 12, 13, 14]),
            (3, [15, 16, 17, 18, 19]),
        ] {
            for (cell, retained_index) in retained_indices.into_iter().enumerate() {
                let mapped = mapper[cell];
                let retained = census_endpoints[retained_index];
                assert!(mapped.size() <= retained.size(),
                    "C{endpoint} cell {cell} -> census cell {retained_index}: whole mapper {mapped:?} exceeds whole census {retained:?}");
                assert_eq!(retained.align() % mapped.align(), 0,
                    "C{endpoint} cell {cell} -> census cell {retained_index}: whole mapper {mapped:?} alignment unsupported by whole census {retained:?}");
            }
        }
        eprintln!("Stage B retained borrowed Resources five-cell full pool: {} bytes; max alignment: {}; fallback only, no assignment",
            4 * family_size(&borrowed), family_align(&borrowed));

        assert_eq!(native_mapper.size(), 0, "actual Error::Native constructor item is zero-sized");
        for slot in ["N2 native map_err receiver actual", "N3 native map_err receiver formal"] {
            assert!(native_receiver.size() <= native[2].size(),
                "{slot}: whole receiver {native_receiver:?} exceeds native Result {:?}", native[2]);
            assert_eq!(native[2].align() % native_receiver.align(), 0,
                "{slot}: whole receiver alignment divides native Result alignment");
        }
        for slot in ["NativeError cell0 mapper actual", "NativeError cell1 mapper formal"] {
            assert!(native_error_argument.size() <= native_error_cell.size(),
                "{slot}: whole argument {native_error_argument:?} exceeds standalone {native_error_cell:?}");
            assert_eq!(native_error_cell.align() % native_error_argument.align(), 0,
                "{slot}: whole argument alignment divides standalone NativeError alignment");
        }
        // Native ControlFlow/full residual cells above remain native-family
        // witnesses, never substitutes for the separately measured compiler ones.
        assert_eq!(reconstructed, actual, "whole acquire tuple reconstruction");
        for slot in ["A0 actual acquire", "A1 formal acquire"] {
            assert!(actual.size() <= array.size(), "{slot}: whole tuple size");
            assert!(actual.align() <= array.align(), "{slot}: tuple alignment");
        }
        // BODY/BYTE use separate arrays; QUERY reuses A2 after those calls retire.
        for slot in ["A2 BODY/QUERY total_work", "A3 BYTE total_work"] {
            assert!(4 * control.size() <= array.size(), "{slot}: four whole self endpoints");
            assert!(control.align() <= array.align(), "{slot}: self alignment");
        }
        // Bounded ABI regression, not a portable numeric layout promise. Other
        // targets must still satisfy every generic partition inequality below.
        if cfg!(target_pointer_width = "64")
            && Layout::new::<usize>() == Layout::from_size_align(8, 8).unwrap()
        {
            assert_eq!((actual.size(), actual.align()), (64, 8));
            assert_eq!((control.size(), control.align()), (32, 8));
            assert_eq!((array.size(), array.align()), (232, 8));
            assert_eq!(mapper.map(|cell| cell.size()), [40, 40, 40, 40, 1]);
            assert_eq!((mapper_sum, mapper_align), (161, 8));
            assert_eq!((mapper_two_endpoints, array.size()), (322, 232));
            // Preserve the failed candidate as a counterexample, never backing.
            assert!(mapper_two_endpoints > array.size(), "failed A2/A3 candidate: 322 > 232");
            assert_eq!((census_budget, census_align), (8840, 8));
        }

        // Primary reviewed assignment: logical ledger coordinates, NOT a Rust
        // arena or [Family; 4]. All alignment gaps come from this same budget.
        // A0/A1 stay acquire tuples; A2/A3 stay total_work selves. Borrowed stays
        // spare. Native raw-factory endpoints retain their separate native pool.
        let blocks = [(0usize, 168usize), (168, 336), (336, 504), (504, 672)];
        let slots = [
            [(0usize, 40usize), (40, 40), (80, 40), (120, 40), (160, 8)],
            [(168, 40), (208, 40), (248, 40), (288, 40), (328, 8)],
            [(336, 40), (376, 40), (416, 40), (456, 40), (496, 8)],
            [(504, 40), (544, 40), (584, 40), (624, 40), (664, 8)],
        ];
        assert!(672 <= census_budget, "complete census budget funds logical prefix");
        assert_eq!(census_align % 8, 0, "retained pool supports block alignment");
        eprintln!("Stage B reviewed census repack: 672 bytes; unassigned tail [672,{census_budget}) = {} bytes", census_budget - 672);
        for (endpoint, ((start, end), cells)) in blocks.iter().zip(slots.iter()).enumerate() {
            assert_eq!(end - start, 168, "C{endpoint}: literal stride");
            assert_eq!(start % 8, 0, "C{endpoint}: block alignment");
            assert!(*end <= 672, "C{endpoint}: within assigned prefix");
            for (cell, (layout, (offset, width))) in mapper.iter().zip(cells.iter()).enumerate() {
                // Includes the WHOLE compiler residual, with every Error variant
                // (including Error::Native), never a NativeError substitute.
                assert!(layout.size() <= *width, "C{endpoint} cell {cell}: {layout:?} exceeds slot {width}");
                assert_eq!(8 % layout.align(), 0, "C{endpoint} cell {cell}: block supports alignment");
                assert_eq!(offset % layout.align(), 0, "C{endpoint} cell {cell}: aligned offset");
                assert!(*offset >= *start && offset + width <= *end,
                    "C{endpoint} cell {cell}: slot contained in block");
                for (other_offset, other_width) in &cells[cell + 1..] {
                    assert!(offset + width <= *other_offset || other_offset + other_width <= *offset,
                        "C{endpoint}: distinct whole-cell slots");
                }
            }
            for (other_start, other_end) in &blocks[endpoint + 1..] {
                assert!(*end <= *other_start || *other_end <= *start, "distinct endpoint blocks");
            }
        }
        // C T custody survives wrapper `?` until transfer into separately paid
        // JSON/preparation arguments. Only after that and adapter retirement may
        // later runtime census operations reclaim this pool; no early refund or
        // concurrent reuse of its tail as original census cells is assumed.
    }

    #[test]
    fn shared_byte_ingress_same_context_experiment_then_genuine_configuration() {
        let (budget, admission, terminal, mut phase) = fresh();
        assert_eq!(ledger(&admission), (ENTRY.total_work() + 1, false));
        let storage = working(&budget, &admission, &terminal, &phase);
        let experiment = phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).unwrap();
        assert!(std::ptr::eq(experiment.budget(), budget.budget()));
        assert_eq!(experiment.payload().raw(), b"{}");
        assert!(phase.phase.attempt.check_usable().is_ok());
        let storage = working(&budget, &admission, &terminal, &phase);
        let prepared = phase.acquire_configuration(&admission, &budget, &terminal, CONFIG, storage).unwrap();
        assert!(Arc::ptr_eq(&admission.root, &prepared.attempt.root));
        assert!(std::ptr::eq(prepared.source.budget(), budget.budget()));
        assert_eq!(prepared.source.payload().raw().as_ptr() as usize,
            RAW_COPY.with(|copy| copy.get().1));
        assert_eq!(prepared.source.payload().raw(), CONFIG);
        assert_eq!(ledger(&admission), (
            ENTRY.total_work() + 1 + 2 * QUERY.total_work() + work(2).unwrap()
                + work(CONFIG.len()).unwrap() + 2_000_000_000, false));
        // Admission is caller-owned; no observer Arc retained by this test.
        drop(prepared);
        assert!(ledger(&admission).1);
        drop(experiment);
        assert!(terminal.is_for(admission.root.budget()));
    }

    #[test]
    fn shared_byte_ingress_experiment_and_config_limits_independent() {
        for (configuration, lengths) in [
            (false, [16385, 32768, 32769]), (true, [16383, 16384, 16385]),
        ] {
            for len in lengths {
                let (budget, admission, terminal, mut phase) = fresh();
                let storage = working(&budget, &admission, &terminal, &phase);
                let raw = padded(len);
                let accepted = len <= if configuration { 16384 } else { 32768 };
                let before = ledger(&admission).0;
                let result = if configuration {
                    phase.acquire_configuration(&admission, &budget, &terminal, &raw, storage).map(drop)
                } else {
                    phase.import_experiment(&admission, &budget, &terminal, &raw, storage).map(drop)
                };
                assert_eq!(result.is_ok(), accepted);
                assert_eq!(copies(), usize::from(accepted));
                if !accepted {
                    assert!(matches!(result, Err(Error::Capacity)));
                    assert_eq!(ledger(&admission), (before, true));
                }
            }
        }
    }

    #[test]
    fn shared_byte_ingress_retains_compiler_json_semantic_limits() {
        let limits = json_limits(32768);
        assert_eq!((limits.max_source_bytes, limits.max_nodes, limits.max_depth), (32768, 65536, 16));
        assert_eq!((limits.max_string_bytes, limits.max_number_bytes), (1 << 20, 64));
        assert_eq!((limits.max_number_work, limits.max_work, limits.max_payload_bytes),
            (100_000_000, 1_000_000_000, 8 << 20));
        for raw in [b"{".as_slice(), b"[01]".as_slice(),
            b"[[[[[[[[[[[[[[[[[0]]]]]]]]]]]]]]]]]".as_slice()] {
            let (budget, admission, terminal, mut phase) = fresh();
            let storage = working(&budget, &admission, &terminal, &phase);
            let before = ledger(&admission).0;
            assert!(matches!(phase.import_experiment(&admission, &budget, &terminal, raw, storage),
                Err(Error::Quote)));
            assert_eq!(copies(), 1);
            assert_eq!(ledger(&admission), (before + work(raw.len()).unwrap() + 1_000_000_000, true));
            assert!(matches!(phase.byte_ingress_working_bytes(&admission, &terminal), Err(Error::Burned)));
        }
    }

    #[test]
    fn shared_byte_ingress_first_payment_exact_and_short_preserve_existing_attempt_semantics() {
        for short in [false, true] {
            let (budget, mut admission, terminal) = unreserved(MAX_ALLOCATION_BYTES);
            ceiling(&admission, ENTRY.total_work() + 1 - u64::from(short));
            let result = reserve(&budget, &mut admission, &terminal);
            assert_eq!(result.is_ok(), !short);
            assert_eq!(copies(), 0);
            if short {
                assert!(matches!(result, Err(Error::Work)));
                assert_eq!(ledger(&admission), (0, true));
                assert!(!admission.reserved); // flag changes only after admitted begin succeeds
            } else {
                assert!(admission.reserved);
                assert_eq!(ledger(&admission), (ENTRY.total_work() + 1, false));
                drop(result);
            }
        }
    }

    #[test]
    fn shared_byte_ingress_terminal_and_phase_capacity_exact_short_foreign_pre_attempt() {
        for which in 0..3 {
            let (budget, mut admission, terminal) = unreserved(MAX_ALLOCATION_BYTES);
            let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let terminal = match which {
                0 => budget.charge_external(TERMINAL_BYTES - 1).unwrap(),
                1 => foreign.charge_external(TERMINAL_BYTES).unwrap(),
                _ => terminal,
            };
            let floor = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
            let controller = budget.charge_external(floor - usize::from(which == 2)).unwrap();
            let result = admission.reserve_byte_ingress(controller, &terminal);
            assert!(matches!(result, Err(Error::Capacity) | Err(Error::Counter)));
            assert_eq!(ledger(&admission), (0, false));
            assert!(!admission.reserved);
            assert_eq!(copies(), 0);
            assert!(budget.budget().used_bytes() >= admission.root.charged_bytes());
        }
    }

    #[test]
    fn shared_byte_ingress_paid_query_exact_and_short_sticky() {
        let query = literal_ingress_fee(108);
        for second in [false, true] {
            for short in [false, true] {
                let (budget, admission, terminal, mut phase) = fresh();
                let first = if second {
                    let storage = working(&budget, &admission, &terminal, &phase);
                    Some(phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).unwrap())
                } else { None };
                let before = ledger(&admission).0;
                let before_copies = copies();
                ceiling(&admission, before + query - u64::from(short));
                let result = phase.byte_ingress_working_bytes(&admission, &terminal);
                assert_eq!(result.is_ok(), !short);
                if short {
                    assert_eq!(ledger(&admission), (before, true));
                    assert!(matches!(result, Err(Error::Work)));
                    assert!(matches!(phase.byte_ingress_working_bytes(&admission, &terminal), Err(Error::Burned)));
                    assert_eq!(ledger(&admission), (before, true));
                } else {
                    let bytes = result.unwrap();
                    assert_eq!(bytes, json::bootstrap_bytes().unwrap());
                    assert_eq!(ledger(&admission), (before + query, false));
                    let before_capacity = budget.budget().used_bytes();
                    let storage = budget.charge_external(bytes).unwrap();
                    assert_eq!(budget.budget().used_bytes(), before_capacity + storage.charged_bytes());
                    assert_eq!(storage.payload_bytes(), bytes);
                }
                assert_eq!(copies(), before_copies);
                if let Some(first) = first { assert_eq!(first.payload().raw(), b"{}"); }
            }
        }
    }

    #[test]
    fn shared_byte_ingress_query_identity_and_terminal_floor_precede_debit() {
        for which in 0..3 {
            let (budget, admission, terminal, phase) = fresh();
            let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let other = SourceAdmission::new(budget.charge_external(
                SourceAdmission::root_control_bytes().unwrap()).unwrap(), workload()).unwrap();
            let bad_terminal = if which == 1 {
                foreign.charge_external(TERMINAL_BYTES).unwrap()
            } else { budget.charge_external(TERMINAL_BYTES - 1).unwrap() };
            let before = ledger(&admission).0;
            let result = phase.byte_ingress_working_bytes(
                if which == 0 { &other } else { &admission },
                if which == 0 { &terminal } else { &bad_terminal });
            assert_eq!(result, Err(if which == 2 { Error::Capacity } else { Error::Counter }));
            assert_eq!(ledger(&admission), (before, true));
            assert_eq!(ledger(&other), (0, false));
            assert_eq!(copies(), 0);
        }
    }

    #[test]
    fn shared_byte_ingress_work_prefix_and_parser_fee_exact_short_each_document() {
        for configuration in [false, true] {
            for prefix_short in [false, true] {
                for short in [false, true] {
                    let (budget, admission, terminal, mut phase) = fresh();
                    let storage = working(&budget, &admission, &terminal, &phase);
                    let before = ledger(&admission).0;
                    let prefix = literal_ingress_fee(401).checked_add(161024 * 2).unwrap();
                    let fee = prefix + if prefix_short { 0 } else { 1_000_000_000 };
                    ceiling(&admission, before + fee - u64::from(short));
                    let result = if configuration {
                        phase.acquire_configuration(&admission, &budget, &terminal, b"{}", storage).map(drop)
                    } else {
                        phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).map(drop)
                    };
                    let accepted = !prefix_short && !short;
                    assert_eq!(result.is_ok(), accepted);
                    if !accepted { assert!(matches!(result, Err(Error::Work))); }
                    // Prefix exhaustion prevents copy. Fee exhaustion after a
                    // PAID raw prefix can copy, but never starts parser.
                    assert_eq!(copies(), usize::from(!(prefix_short && short)));
                    let debit = if prefix_short && short { 0 }
                        else if accepted { prefix + 1_000_000_000 } else { prefix };
                    assert_eq!(ledger(&admission).0, before + debit);
                    if !accepted { assert!(ledger(&admission).1); }
                }
            }
        }
    }

    #[test]
    fn shared_byte_ingress_working_capacity_one_short_never_copies() {
        for configuration in [false, true] {
            let (budget, admission, terminal, mut phase) = fresh();
            let bytes = phase.byte_ingress_working_bytes(&admission, &terminal).unwrap();
            let storage = budget.charge_external(bytes - 1).unwrap();
            let before = ledger(&admission).0;
            let result = if configuration {
                phase.acquire_configuration(&admission, &budget, &terminal, b"{}", storage).map(drop)
            } else {
                phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).map(drop)
            };
            assert!(matches!(result, Err(Error::Capacity)));
            assert_eq!(copies(), 0);
            assert_eq!(ledger(&admission), (before + literal_ingress_fee(401) + 161024 * 2, true));
            assert!(terminal.is_for(admission.root.budget()));
        }
    }

    #[test]
    fn shared_byte_ingress_foreign_budget_working_terminal_context_refuse_before_copy() {
        for configuration in [false, true] {
            for which in 0..4 {
                let (budget, admission, terminal, mut phase) = fresh();
                let foreign_budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
                let other = SourceAdmission::new(budget.charge_external(
                    SourceAdmission::root_control_bytes().unwrap()).unwrap(), workload()).unwrap();
                let storage = working(&budget, &admission, &terminal, &phase);
                let foreign_terminal = foreign_budget.charge_external(TERMINAL_BYTES).unwrap();
                let storage = if which == 1 {
                    foreign_budget.charge_external(json::bootstrap_bytes().unwrap()).unwrap()
                } else { storage };
                let before = ledger(&admission).0;
                let actual_admission = if which == 3 { &other } else { &admission };
                let actual_budget = if which == 0 { &foreign_budget } else { &budget };
                let actual_terminal = if which == 2 { &foreign_terminal } else { &terminal };
                let result = if configuration {
                    phase.acquire_configuration(actual_admission, actual_budget, actual_terminal, b"{}", storage).map(drop)
                } else {
                    phase.import_experiment(actual_admission, actual_budget, actual_terminal, b"{}", storage).map(drop)
                };
                assert!(matches!(result, Err(Error::Counter)));
                assert_eq!(copies(), 0);
                assert_eq!(ledger(&admission), (before, true));
                assert_eq!(ledger(&other), (0, false));
            }
        }
    }

    #[test]
    fn shared_byte_ingress_empty_length_and_ledger_overflow_refuse_before_copy() {
        for configuration in [false, true] {
            for raw in [b"".as_slice(), b"{}".as_slice()] {
                let (budget, admission, terminal, mut phase) = fresh();
                let storage = working(&budget, &admission, &terminal, &phase);
                if !raw.is_empty() {
                    let mut ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
                    ledger.used = u64::MAX;
                    ledger.limit = u64::MAX;
                }
                let before = ledger(&admission).0;
                let result = if configuration {
                    phase.acquire_configuration(&admission, &budget, &terminal, raw, storage).map(drop)
                } else {
                    phase.import_experiment(&admission, &budget, &terminal, raw, storage).map(drop)
                };
                assert_eq!(result, Err(if raw.is_empty() { Error::Capacity } else { Error::Work }));
                assert_eq!(copies(), 0);
                assert_eq!(ledger(&admission), (before, true));
            }
        }
        if usize::BITS >= 64 { assert!(matches!(work(usize::MAX), Err(Error::Overflow))); }
    }

    // Observes only borrowed real owners. It neither clones Context nor lends
    // a hidden capacity reservation to an otherwise naked error tail.
    struct Tail<'a> { admission: &'a SourceAdmission, terminal: &'a OwnedExternalCharge }
    impl Tail<'_> {
        fn observe(&self) {
            assert!(self.admission.root.payload().configured.get().is_none());
            assert!(self.terminal.is_for(self.admission.root.budget()));
            assert_eq!(self.terminal.payload_bytes(), TERMINAL_BYTES);
            assert!(self.admission.root.budget().used_bytes()
                >= self.admission.root.charged_bytes() + self.terminal.charged_bytes());
        }
    }
    impl Drop for Tail<'_> { fn drop(&mut self) { self.observe(); } }

    #[test]
    fn shared_byte_ingress_raw_factory_error_unwind_retains_actual_caller_tail() {
        for configuration in [false, true] {
            for point in [1, 2] {
                for unwind in [false, true] {
                    let (budget, admission, terminal, mut phase) = fresh();
                    let storage = working(&budget, &admission, &terminal, &phase);
                    let tail = Tail { admission: &admission, terminal: &terminal };
                    let before = ledger(&admission).0;
                    RAW_FAULT.with(|fault| fault.set(Some((point, unwind))));
                    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let during_unwind = Tail { admission: &admission, terminal: &terminal };
                        let result = if configuration {
                            phase.acquire_configuration(&admission, &budget, &terminal, b"{}", storage).map(drop)
                        } else {
                            phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).map(drop)
                        };
                        drop(during_unwind);
                        result.map_err(|error| { tail.observe(); error })
                    }));
                    assert_eq!(caught.is_err(), unwind);
                    if let Ok(result) = caught { assert!(matches!(result, Err(Error::Native(NativeError::Allocation)))); }
                    tail.observe();
                    assert_eq!(ledger(&admission), (before + work(2).unwrap(), true));
                    assert_eq!(copies(), 0);
                    drop(tail); // only then may caller retire admission/terminal
                }
            }
        }
    }

    #[test]
    fn shared_byte_ingress_raw_copy_window_exact_short_and_failed_child_tail() {
        for short in [false, true] {
            let (budget, admission, terminal, mut phase) = fresh();
            let storage = working(&budget, &admission, &terminal, &phase);
            let need = size_of::<OwnedCharged<Vec<u8>>>() + 2 * b"{}".len();
            let fill = MAX_ALLOCATION_BYTES - budget.budget().used_bytes() - need
                - size_of::<OwnedExternalCharge>() + usize::from(short);
            let sibling = budget.charge_external(fill).unwrap();
            RAW_FAULT.with(|fault| fault.set(Some((1, false))));
            let result = phase.import_experiment(&admission, &budget, &terminal, b"{}", storage);
            if short { assert!(matches!(result, Err(Error::Native(NativeError::Resource)))); }
            else {
                assert!(matches!(result, Err(Error::Native(NativeError::Allocation))));
                assert_eq!(budget.budget().admitted_peak_bytes(), MAX_ALLOCATION_BYTES);
            }
            assert_eq!(copies(), 0);
            assert!(ledger(&admission).1);
            Tail { admission: &admission, terminal: &terminal }.observe();
            drop(result);
            drop(sibling);
            RAW_FAULT.with(|fault| fault.set(None));
        }
    }

    #[test]
    fn shared_byte_ingress_complete_import_capacity_exact_and_one_short() {
        let (budget, admission, terminal, mut phase) = fresh();
        let storage = working(&budget, &admission, &terminal, &phase);
        let parent = budget.budget().used_bytes() - storage.charged_bytes();
        let copy_peak = budget.budget().used_bytes() + size_of::<OwnedCharged<Vec<u8>>>() + 4;
        let source = phase.import_experiment(&admission, &budget, &terminal, b"{}", storage).unwrap();
        let exact = copy_peak.max(parent + source.payload().resources().original_owners_peak_bytes);
        drop(source);
        drop(phase);
        drop(terminal);
        drop(admission);
        drop(budget);
        for short in [false, true] {
            let (budget, mut admission, terminal) = unreserved(exact - usize::from(short));
            let mut phase = reserve(&budget, &mut admission, &terminal).unwrap();
            let storage = working(&budget, &admission, &terminal, &phase);
            let result = phase.import_experiment(&admission, &budget, &terminal, b"{}", storage);
            assert_eq!(result.is_ok(), !short);
            if short { assert!(ledger(&admission).1); }
            drop(result);
            Tail { admission: &admission, terminal: &terminal }.observe();
        }
    }

    #[test]
    fn shared_byte_ingress_request_quote_parity_and_config_raw_pointer_installed() {
        let (budget, admission, terminal, phase) = fresh();
        let storage = working(&budget, &admission, &terminal, &phase);
        let prepared = phase.acquire_configuration(&admission, &budget, &terminal, CONFIG, storage).unwrap();
        let pointer = prepared.source.payload().raw().as_ptr();
        let before_h = ledger(&admission).0;
        let request = request();
        let bytes = admission.request_bootstrap_bytes(&prepared, limits(), request).unwrap();
        let mut storage = budget.charge_external(bytes).unwrap();
        let mut h = admission.reserve_request_cover(&prepared, &mut storage).unwrap();
        let quoted = admission.quote_prepared_request(prepared, storage, limits(), request, &mut h).unwrap();
        let shared = quoted.quote.resources();
        let actual_work = shared.prepaid_work;
        let funded = quoted.construct().unwrap();
        let Configuration::Original(configuration) = &funded.original.root().payload()
            .configured.get().unwrap().payload().configuration else {
                panic!("original root replaced by a derived configuration");
            };
        assert_eq!(configuration.payload().raw().as_ptr(), pointer);
        assert!(Arc::ptr_eq(funded.original.root(), &admission.root));

        let legacy_budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let raw = acquire_raw(&legacy_budget, CONFIG).unwrap();
        let imported = json::quote(raw, legacy_budget.charge_external(json::bootstrap_bytes().unwrap()).unwrap(),
            bootstrap_json_limits()).unwrap().construct().unwrap();
        let reported = u64::try_from(imported.payload().resources().work.total).unwrap();
        let bytes = request_bootstrap_bytes(&imported, limits(), request).unwrap();
        let legacy = quote_request(imported, legacy_budget.charge_external(bytes).unwrap(), workload(), limits(), request).unwrap();
        let other = legacy.resources();
        assert_eq!(shared.model_factory_bytes, other.model_factory_bytes);
        assert_eq!(shared.model_retained_bytes, other.model_retained_bytes);
        assert_eq!(actual_work - before_h - super::super::QUERY_WORK - COVER_RESERVE_WORK - BODY_WORK,
            other.prepaid_work - reported);
        assert_eq!(before_h, ENTRY.total_work() + 1 + QUERY.total_work()
            + work(CONFIG.len()).unwrap() + 1_000_000_000);
        // Two Rust fields: whole enclosing layout includes final alignment
        // padding, not just the sum of the two already-padded field sizes.
        // With two fields the padded total is independent of their ordering.
        let quote_layout = Layout::new::<SourceQuote>()
            .extend(Layout::new::<Resources>()).unwrap().0.pad_to_align();
        let reversed_layout = Layout::new::<Resources>()
            .extend(Layout::new::<SourceQuote>()).unwrap().0.pad_to_align();
        assert_eq!(quote_layout.size(), reversed_layout.size());
        assert_eq!(quote_layout.align(), reversed_layout.align());
        assert_eq!(size_of::<RequestSourceQuote>(), quote_layout.size());
        assert_eq!(std::mem::align_of::<RequestSourceQuote>(), quote_layout.align());
        drop(legacy);
        drop(funded);
        assert!(!ledger(&admission).1);
        drop(h);
    }

    #[test]
    fn shared_byte_ingress_request_lifecycle_preserves_original_ledger() {
        use super::super::authenticated_entry_witness::{Event, RequestQuoteFailure, Scope};
        // The first quote supplies only the model/request work oracle, never its
        // ledger total. Subsequent runs use that same small private grant fixture.
        // No claim about an ordinary caller, issuer, or maximum-size model fit.
        let mut model_work = None;
        let mut first_work = None;
        let mut base_work: Option<u64> = None;
        let mut request_work = None;
        for outcome in ["reference", "exact", "short", "foreign", "cancel", "unwind"] {
            let (budget, admission, terminal, mut phase) = fresh();
            let context = Arc::as_ptr(&admission.root);
            let original_ledger = admission.root.payload().ledger.as_ref().unwrap() as *const _;
            let storage = working(&budget, &admission, &terminal, &phase);
            let experiment = phase.import_experiment(
                &admission, &budget, &terminal, b"{}", storage).unwrap();
            let storage = working(&budget, &admission, &terminal, &phase);
            let prepared = phase.acquire_configuration(
                &admission, &budget, &terminal, CONFIG, storage).unwrap();
            assert!(Arc::ptr_eq(&admission.root, &prepared.attempt.root));
            assert_eq!(prepared.attempt.root.payload().ledger.as_ref().unwrap() as *const _,
                original_ledger);
            let config_pointer = prepared.source.payload().raw().as_ptr();
            let reported = prepared.source.payload().resources().work.total;
            assert!(reported > 0); // LegacyReported would add a detectable debit.
            // Literal ingress rows/byte tariff, not work() or an observed total.
            let ingress = literal_ingress_fee(1147) + 1 + 2 * literal_ingress_fee(108)
                + 2 * literal_ingress_fee(401) + 161024 * (2 + CONFIG.len() as u64)
                + 2_000_000_000;
            assert_eq!(ledger(&admission), (ingress, false));
            let request = request();
            let bytes = admission.request_bootstrap_bytes(&prepared, limits(), request).unwrap();
            let mut storage = budget.charge_external(bytes).unwrap();
            let mut h = admission.reserve_request_cover(&prepared, &mut storage).unwrap();
            let before_body = ingress + super::super::QUERY_WORK + COVER_RESERVE_WORK;
            assert_eq!(ledger(&admission), (before_body, false));
            let factories = FACTORIES.with(|n| n.get());
            // A different Context on the SAME native byte counter is not the
            // imported configuration's authority. Keep both real roots alive.
            let other = SourceAdmission::new(budget.charge_external(
                SourceAdmission::root_control_bytes().unwrap()).unwrap(), workload()).unwrap();
            assert!(std::ptr::eq(other.root.budget(), admission.root.budget()));
            assert!(!Arc::ptr_eq(&other.root, &admission.root));
            if outcome == "exact" || outcome == "short" {
                ceiling(&admission, before_body + BODY_WORK + model_work.unwrap()
                    - u64::from(outcome == "short"));
            }
            // Observe only the existing real one-short call, not reference
            // quotation or any other lifecycle outcome.
            let witness = (outcome == "short").then(Scope::start);
            let result = if outcome == "foreign" {
                other.quote_prepared_request(prepared, storage, limits(), request, &mut h)
            } else {
                admission.quote_prepared_request(prepared, storage, limits(), request, &mut h)
            };
            if outcome == "foreign" || outcome == "short" {
                if outcome == "foreign" {
                    assert!(matches!(result, Err(Error::Counter)));
                    assert_eq!(ledger(&admission), (before_body, true));
                } else {
                    // Shared source-work quote checks remaining work before the
                    // final debit; only its scalar preparation has been paid.
                    assert!(matches!(result, Err(Error::Quote)));
                    assert_eq!(ledger(&admission),
                        (before_body + BODY_WORK + first_work.unwrap(), true));
                    let events = witness.as_ref().unwrap().events();
                    let [
                        Event::RequestQuoteRefused {
                            before_first, after_first, first, remaining,
                            failure: RequestQuoteFailure::WorkLimit,
                        },
                        Event::FailureCleanup { snapshot: cleanup },
                    ] = events.as_slice() else {
                        panic!("expected quote refusal then cleanup only: {events:?}");
                    };
                    for snapshot in [before_first, after_first, cleanup] {
                        assert_eq!((snapshot.root, snapshot.ledger),
                            (context as usize, original_ledger as usize),
                            "refusal changed original root/ledger: {events:?}");
                    }
                    let (used, limit, burned) = before_first.balance.unwrap();
                    assert_eq!(used, before_body + BODY_WORK);
                    assert!(!burned);
                    assert_eq!(Some(*first), first_work);
                    assert_eq!(after_first.balance,
                        Some((used.checked_add(*first).unwrap(), limit, false)));
                    // input_limits receives the remainder BEFORE first is paid.
                    // Do not subtract first again from its max_total_work.
                    let actual_remaining = limit.min(limits().max_work).checked_sub(used).unwrap();
                    assert_eq!(*remaining, actual_remaining);
                    let base = base_work.unwrap();
                    let additional = request_work.unwrap();
                    assert!(base <= actual_remaining, "base quote alone must fit");
                    assert_eq!(base.checked_add(additional),
                        actual_remaining.checked_add(1), "request addition is exactly one over");
                    let (after_used, after_limit, after_burned) = after_first.balance.unwrap();
                    assert!(!after_burned);
                    assert_eq!(cleanup.balance, Some((after_used, after_limit, true)),
                        "cleanup must burn without a final debit, refund or limit change");
                    let actual = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
                    assert_eq!(cleanup.balance, Some((actual.used, actual.limit, actual.burned)));
                }
                drop(witness);
                drop(result);
                assert_eq!(FACTORIES.with(|n| n.get()), factories);
            } else {
                let quoted = result.unwrap();
                let inner = &quoted.quote.quote;
                let complete = inner.prepared.work.total_work()
                    + inner.prepared.request.unwrap().work.additional_work;
                let first = source_work::bootstrap(inner.prepared.input, limits().factory)
                    .unwrap().quote_work + source_work::REQUEST_PREP_WORK;
                if outcome == "reference" {
                    model_work = Some(complete);
                    first_work = Some(first);
                    base_work = Some(inner.prepared.work.total_work());
                    request_work = Some(inner.prepared.request.unwrap().work.additional_work);
                }
                assert_eq!(Some(complete), model_work);
                assert_eq!(Some(first), first_work);
                let expected = before_body + BODY_WORK + complete;
                assert_eq!(ledger(&admission), (expected, false));
                assert_eq!(inner.resources.prepaid_work, expected);
                assert!(Arc::ptr_eq(&inner.attempt.root, &admission.root));
                assert_eq!(inner.attempt.root.payload().ledger.as_ref().unwrap() as *const _,
                    original_ledger);
                if outcome == "cancel" {
                    drop(quoted); // Real uncommitted attempt, not a simulated burn.
                    assert_eq!(ledger(&admission), (expected, true));
                    assert_eq!(FACTORIES.with(|n| n.get()), factories);
                } else if outcome == "unwind" {
                    PANIC_FACTORY.with(|armed| armed.set(true));
                    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let tail = Tail { admission: &admission, terminal: &terminal };
                        let result = quoted.construct();
                        drop(tail);
                        result
                    }));
                    assert!(caught.is_err());
                    drop(caught);
                    assert_eq!(ledger(&admission), (expected, true));
                    assert_eq!(FACTORIES.with(|n| n.get()), factories + 1);
                } else {
                    let funded = quoted.construct().unwrap();
                    assert!(stage_s_test_same_root(&admission, &funded));
                    let installed = admission.root.payload().configured.get().unwrap();
                    let Configuration::Original(configuration) = &installed.payload().configuration else {
                        panic!("original configuration replaced");
                    };
                    assert_eq!(configuration.payload().raw().as_ptr(), config_pointer);
                    assert_eq!(FACTORIES.with(|n| n.get()), factories + 1);
                    drop(funded);
                    assert_eq!(ledger(&admission), (expected, false));
                }
            }
            assert_eq!(Arc::as_ptr(&admission.root), context);
            assert_eq!(admission.root.payload().ledger.as_ref().unwrap() as *const _, original_ledger);
            assert_eq!(ledger(&other), (0, false));
            assert_eq!(copies(), 2);
            assert_eq!(experiment.payload().raw(), b"{}");
            assert!(std::ptr::eq(experiment.budget(), admission.root.budget()));
            assert!(terminal.is_for(admission.root.budget()));
            assert!(h.charge.is_for(admission.root.budget()));
            assert!(budget.budget().used_bytes() >= admission.root.charged_bytes()
                + terminal.charged_bytes() + h.charge.charged_bytes() + experiment.charged_bytes());
            if ledger(&admission).1 {
                Tail { admission: &admission, terminal: &terminal }.observe();
            }
        }
    }

    #[test]
    fn shared_byte_ingress_original_factory_error_and_unwind_keep_external_root_and_h() {
        for unwind in [false, true] {
            let (budget, admission, terminal, phase) = fresh();
            let storage = working(&budget, &admission, &terminal, &phase);
            let raw = if unwind { CONFIG } else { BAD_EPSILON };
            let prepared = phase.acquire_configuration(&admission, &budget, &terminal, raw, storage).unwrap();
            let request = request();
            let bytes = admission.request_bootstrap_bytes(&prepared, limits(), request).unwrap();
            let mut storage = budget.charge_external(bytes).unwrap();
            let mut h = admission.reserve_request_cover(&prepared, &mut storage).unwrap();
            let quoted = admission.quote_prepared_request(prepared, storage, limits(), request, &mut h).unwrap();
            if !unwind {
                let result = quoted.construct().map_err(|error| {
                    Tail { admission: &admission, terminal: &terminal }.observe();
                    error
                });
                assert!(matches!(result, Err(Error::Factory)));
                drop(result);
            } else {
                PANIC_FACTORY.with(|armed| armed.set(true));
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let during_unwind = Tail { admission: &admission, terminal: &terminal };
                    let result = quoted.construct();
                    drop(during_unwind);
                    result
                }));
                assert!(caught.is_err());
                drop(caught);
            }
            assert!(ledger(&admission).1);
            Tail { admission: &admission, terminal: &terminal }.observe();
            assert!(h.charge.is_for(admission.root.budget()));
        }
    }

    // Literal source/helper rows, not production fee/count constants as inputs.
    fn literal_ingress_rows() -> [u128; 4] {
        fn sum(rows: &[u128]) -> u128 {
            rows.iter().copied().try_fold(0u128, u128::checked_add).unwrap()
        }
        let reserve = sum(&[16, 6, 4]);
        let charge = sum(&[10, reserve]);
        let resize = sum(&[12, reserve, 4]);
        let build = sum(&[18, resize, 4]);
        let arc = sum(&[15, 2u128.checked_mul(3).unwrap()]);
        let attempt = sum(&[30, 7, 48, arc, 4u128.checked_mul(3).unwrap()]);
        let context = sum(&[29, 26u128.checked_mul(4).unwrap(), arc, 3]);
        let getter = sum(&[1, 1, 1, 1, 1, 1, 1]);
        let validate = sum(&[5, 5, 6]);
        for (actual, expected) in [
            (RESERVE_NATIVE_LINES, reserve), (CHARGE_NATIVE_LINES, charge),
            (RESIZE_NATIVE_LINES, resize), (BUILD_NATIVE_LINES, build),
            (ARC_LINES, arc), (ATTEMPT_LINES, attempt), (CONTEXT_LINES, context),
            (VALIDATE_LINES, validate), (DEBIT_LINES, 11), (JSON_BOOTSTRAP_LINES, getter),
        ] { assert_eq!(actual as u128, expected); }
        // C1/C2 are separate total_work calls; C3/C4 are the prefix accessor
        // chains. Callback peak has its own seven-unit BODY row, not these four.
        let helper_homes = [8u128, 8, sum(&[3, 3]), sum(&[3, 7])];
        assert!(helper_homes.into_iter().all(|lanes| lanes <= 16));
        let check = sum(&[24, validate, 11, 8, 3u128.checked_mul(3).unwrap(),
            sum(&[1, 1, 1, 1]), getter]);
        let query = sum(&[14, validate, 11, getter, 16, 2u128.checked_mul(4).unwrap(), charge]);
        let body = sum(&[24, 14, check, 25, charge, build, 7, 16, 12, 3,
            2u128.checked_mul(11).unwrap(), 16, 12, 4u128.checked_mul(4).unwrap(),
            16, 13, 8, 2u128.checked_mul(9).unwrap()]);
        let entry = sum(&[16, 8, 15, attempt, 3, 14, 13, 35,
            9u128.checked_mul(2).unwrap(), reserve, 3u128.checked_mul(charge).unwrap(),
            15, 11, build, 3u128.checked_mul(sum(&[5, context, 6])).unwrap(),
            48, arc, 3, 9u128.checked_mul(4).unwrap(), 13, 13, 8, 6, 4,
            3u128.checked_mul(9).unwrap()]);
        assert_eq!((getter, query, check, body, entry), (7, 108, 79, 401, 1147));
        [entry, query, check, body]
    }

    fn literal_profile(lines: u128, nominal: usize) -> (u64, u64, u64, usize) {
        let lanes = 272u128.checked_mul(lines).unwrap();
        let product = lanes.checked_mul(nominal as u128).unwrap();
        (u64::try_from(16u128.checked_mul(lanes).unwrap()).unwrap(),
            u64::try_from(384u128.checked_mul(lanes).unwrap()).unwrap(),
            u64::try_from(192u128.checked_mul(product).unwrap()).unwrap(),
            usize::try_from(64u128.checked_mul(product).unwrap()).unwrap())
    }

    fn literal_ingress_fee(lines: u128) -> u64 {
        let (k, v, p, _) = literal_profile(lines, reconstructed_ingress_nominal());
        k.checked_add(v).unwrap().checked_add(p).unwrap()
    }

    #[test]
    fn shared_byte_ingress_profile_matches_literal_normalization_and_checked_byte_quote() {
        let [entry, query, check, body] = literal_ingress_rows();
        let nominal = reconstructed_ingress_nominal();
        for (quote, lines, nominal) in [
            (ENTRY, entry, nominal), (QUERY, query, nominal),
            (BODY, body, nominal), (BYTE, 1, 1),
        ] {
            let expected = literal_profile(lines, nominal);
            assert_eq!((quote.k, quote.v, quote.p, quote.s), expected);
            assert_eq!(quote.total_work(), expected.0.checked_add(expected.1).unwrap()
                .checked_add(expected.2).unwrap());
        }
        assert_eq!(BYTE.total_work(), 161024);
        assert_eq!((BYTE.k, BYTE.v, BYTE.p, BYTE.s), (4352, 104448, 52224, 17408));
        for bytes in [0, 1, 16384, 32768] {
            let (k, v, p, _) = literal_profile(body, nominal);
            let expected = (k as u128).checked_add(v as u128).unwrap()
                .checked_add(p as u128).unwrap()
                .checked_add(161024u128.checked_mul(bytes as u128).unwrap()).unwrap();
            assert_eq!(work(bytes).unwrap(), u64::try_from(expected).unwrap());
        }
        if usize::BITS >= 64 { assert!(matches!(work(usize::MAX), Err(Error::Overflow))); }
        assert_eq!((ENTRY_LINES as u128, QUERY_LINES as u128, CHECK_LINES as u128, BODY_LINES as u128),
            (entry, query, check, body));
        assert_eq!(JSON_BOOTSTRAP_LINES, 7);
        assert_eq!(SourceAdmission::byte_ingress_terminal_bytes(), TERMINAL_BYTES);
        // Unchanged independent H constants still have their original oracles.
        assert_eq!(super::super::EARLY_QUERY_LINES, 437);
        assert_eq!(super::super::RESERVE_LINES, 57);
        assert_eq!(super::super::EXPOSE_LINES, 24);
    }

    // Independent whole-layout reconstruction of the named propagation cells.
    // Not a claim about physical stack frames or a proof of source completeness.
    fn endpoint_layout_oracle<T, E>() -> usize {
        use std::{convert::Infallible, ops::ControlFlow};
        let cells = [
            Layout::new::<T>(), Layout::new::<Option<T>>(),
            Layout::new::<Result<T, E>>(),
            Layout::new::<ControlFlow<Result<Infallible, E>, T>>(),
            Layout::new::<Result<Infallible, E>>(),
        ];
        let mut bytes = 0usize;
        for _boundary in ["producer", "transfer", "receiver", "return"] {
            for cell in cells {
                bytes = bytes.checked_add(cell.size()).unwrap();
            }
        }
        bytes
    }

    fn pair_layout_max<T, E>() -> usize {
        use std::{convert::Infallible, ops::ControlFlow};
        [Layout::new::<Result<T, E>>(),
            Layout::new::<ControlFlow<Result<Infallible, E>, T>>(),
            Layout::new::<Result<Infallible, E>>(), Layout::new::<Option<E>>()]
            .into_iter().map(|layout| layout.size()).max().unwrap()
    }

    fn nominal_layout_oracle<T>() -> usize {
        use pllm_types::bounded_canonical::borrowed;
        [Layout::new::<T>().size(), Layout::new::<Option<T>>().size(),
            Layout::new::<&T>().size(), Layout::new::<&mut T>().size(),
            pair_layout_max::<T, Error>(), pair_layout_max::<T, source_work::SourceWorkError>(),
            pair_layout_max::<T, borrowed::Error>(), pair_layout_max::<T, census::Error>(),
            pair_layout_max::<T, json::Error>(), pair_layout_max::<T, NativeError>(),
            pair_layout_max::<T, std::num::TryFromIntError>(),
            pair_layout_max::<T, std::alloc::LayoutError>()]
            .into_iter().max().unwrap()
    }

    fn reconstructed_ingress_nominal() -> usize {
        use pllm_types::bounded_canonical::borrowed;
        // Literal inherited query union, independently measured whole forms.
        let inherited = [
            nominal_layout_oracle::<()>(), nominal_layout_oracle::<bool>(),
            nominal_layout_oracle::<usize>(), nominal_layout_oracle::<u64>(),
            nominal_layout_oracle::<u128>(), nominal_layout_oracle::<[usize; 44]>(),
            nominal_layout_oracle::<std::array::IntoIter<usize, 44>>(),
            nominal_layout_oracle::<[usize; 27]>(),
            nominal_layout_oracle::<std::array::IntoIter<usize, 27>>(),
            nominal_layout_oracle::<[usize; 22]>(),
            nominal_layout_oracle::<std::array::IntoIter<usize, 22>>(),
            nominal_layout_oracle::<[usize; 2]>(), nominal_layout_oracle::<[u64; 7]>(),
            nominal_layout_oracle::<[u64; 6]>(), nominal_layout_oracle::<&'static [usize]>(),
            nominal_layout_oracle::<&'static [u64]>(),
            nominal_layout_oracle::<std::slice::Iter<'static, usize>>(),
            nominal_layout_oracle::<std::slice::Iter<'static, u64>>(),
            nominal_layout_oracle::<(usize, usize)>(), nominal_layout_oracle::<Layout>(),
            nominal_layout_oracle::<(Layout, usize)>(), nominal_layout_oracle::<Limits>(),
            nominal_layout_oracle::<Resources>(), nominal_layout_oracle::<PrivatePreparedConfiguration>(),
            nominal_layout_oracle::<SourceAdmission>(), nominal_layout_oracle::<PrimitiveAttempt>(),
            nominal_layout_oracle::<SourceInputLimits>(), nominal_layout_oracle::<ConfigLowererLimits>(),
            nominal_layout_oracle::<source_work::SourceWorkBootstrap>(),
            nominal_layout_oracle::<ImportedValue>(), nominal_layout_oracle::<json::Resources>(),
            nominal_layout_oracle::<json::SourceCounts>(),
            nominal_layout_oracle::<Arc<OwnedCharged<Context>>>(),
            nominal_layout_oracle::<OwnedCharged<ImportedValue>>(),
            nominal_layout_oracle::<OwnedExternalCharge>(), nominal_layout_oracle::<Ledger>(),
            nominal_layout_oracle::<MutexGuard<'static, Ledger>>(),
            nominal_layout_oracle::<std::sync::PoisonError<MutexGuard<'static, Ledger>>>(),
            nominal_layout_oracle::<borrowed::Resources>(), nominal_layout_oracle::<borrowed::Phases>(),
            nominal_layout_oracle::<borrowed::Order>(), nominal_layout_oracle::<census::Resources>(),
            nominal_layout_oracle::<EarlyQueryArguments>(),
            nominal_layout_oracle::<source_work::RequestSourceLimits>(),
        ].into_iter().max().unwrap();
        assert_eq!(QUERY_NOMINAL, inherited);
        // Literal ingress additions and the explicitly repaired exceptional pairs.
        [inherited, nominal_layout_oracle::<ReserveArguments>(),
            nominal_layout_oracle::<IngressArguments>(), nominal_layout_oracle::<CheckArguments>(),
            nominal_layout_oracle::<QueryArguments>(), nominal_layout_oracle::<RawArguments>(),
            nominal_layout_oracle::<OwnedBudgetResources>(), nominal_layout_oracle::<OwnedBudget>(),
            nominal_layout_oracle::<Vec<u8>>(), nominal_layout_oracle::<OwnedCharged<Vec<u8>>>(),
            nominal_layout_oracle::<json::ValueQuote>(), nominal_layout_oracle::<Failure<'static>>(),
            nominal_layout_oracle::<[usize; 29]>(),
            nominal_layout_oracle::<std::array::IntoIter<usize, 29>>(),
            nominal_layout_oracle::<ByteIngressPhase>(), nominal_layout_oracle::<census::Resources>(),
            nominal_layout_oracle::<borrowed::Resources>(),
            nominal_layout_oracle::<std::collections::TryReserveError>(),
            nominal_layout_oracle::<(Layout, usize)>(), nominal_layout_oracle::<RootArguments>(),
            nominal_layout_oracle::<ContextArguments>(), nominal_layout_oracle::<ChargeArguments>(),
            nominal_layout_oracle::<Context>(), nominal_layout_oracle::<JsonQuoteArguments>(),
            nominal_layout_oracle::<JsonConstructCapture>(), nominal_layout_oracle::<JsonFailureArguments>(),
            nominal_layout_oracle::<Option<json::Error>>(), nominal_layout_oracle::<ReserveUpdateCapture>(),
            nominal_layout_oracle::<ReserveUpdateArguments>(),
            pair_layout_max::<usize, json::Error>(), pair_layout_max::<usize, census::Error>(),
            pair_layout_max::<usize, borrowed::Error>(),
            pair_layout_max::<OwnedCharged<ImportedValue>, NativeError>(),
            pair_layout_max::<MutexGuard<'static, Ledger>, std::sync::PoisonError<MutexGuard<'static, Ledger>>>(),
            pair_layout_max::<(), std::collections::TryReserveError>()]
            .into_iter().max().unwrap()
    }

    #[test]
    fn shared_byte_ingress_named_terminal_layouts_and_capture_maxima() {
        use pllm_types::bounded_canonical::borrowed;
        let arithmetic = [
            endpoint_layout_oracle::<usize, json::Error>(),
            endpoint_layout_oracle::<usize, census::Error>(),
            endpoint_layout_oracle::<usize, borrowed::Error>(),
        ].into_iter().try_fold(0usize, usize::checked_add).unwrap();
        assert_eq!(ARITHMETIC_TERMINAL_BYTES, arithmetic);
        let native_tail = endpoint_layout_oracle::<OwnedCharged<ImportedValue>, NativeError>();
        assert_eq!(IMPORT_NATIVE_TAIL_BYTES, native_tail);
        let boundary = [
            Layout::new::<JsonQuoteArguments>(), Layout::new::<JsonQuoteArguments>(),
            Layout::new::<JsonConstructCapture>(), Layout::new::<JsonConstructCapture>(),
            Layout::new::<JsonFailureArguments>(), Layout::new::<JsonFailureArguments>(),
            Layout::new::<&Budget>(), Layout::new::<&Budget>(),
            Layout::new::<Option<json::Error>>(), Layout::new::<Option<json::Error>>(),
            Layout::new::<Option<json::Error>>(), Layout::new::<Option<json::Error>>(),
        ].into_iter().try_fold(0usize, |sum, cell| sum.checked_add(cell.size())).unwrap();
        assert_eq!(JSON_BOUNDARY_BYTES, boundary);
        // Complete literal terminal recipe: no production endpoints/fee helpers
        // or capacity constants as oracle inputs. Each family measures all five
        // whole types at four independent logical boundaries.
        let families = [
            endpoint_layout_oracle::<SourceAdmission, Error>(),
            endpoint_layout_oracle::<ReserveBootstrapPhase, Error>(),
            endpoint_layout_oracle::<ByteIngressPhase, Error>(),
            endpoint_layout_oracle::<Arc<OwnedCharged<Context>>, Error>(),
            endpoint_layout_oracle::<OwnedCharged<Context>, NativeError>(),
            endpoint_layout_oracle::<Context, NativeError>(),
            endpoint_layout_oracle::<PrivatePreparedConfiguration, Error>(),
            endpoint_layout_oracle::<OwnedExternalCharge, NativeError>(),
            endpoint_layout_oracle::<OwnedCharged<Vec<u8>>, NativeError>(),
            endpoint_layout_oracle::<OwnedCharged<ImportedValue>, Error>(),
            endpoint_layout_oracle::<OwnedCharged<ImportedValue>, json::Error>(),
            endpoint_layout_oracle::<json::ValueQuote, json::Error>(),
            endpoint_layout_oracle::<usize, Error>(), endpoint_layout_oracle::<usize, NativeError>(),
            endpoint_layout_oracle::<u64, Error>(), endpoint_layout_oracle::<(), Error>(),
            endpoint_layout_oracle::<(), NativeError>(),
            endpoint_layout_oracle::<u64, std::num::TryFromIntError>(),
            endpoint_layout_oracle::<usize, std::num::TryFromIntError>(),
            endpoint_layout_oracle::<Vec<u8>, NativeError>(), endpoint_layout_oracle::<json::Limits, Error>(),
            endpoint_layout_oracle::<(), std::collections::TryReserveError>(),
            endpoint_layout_oracle::<MutexGuard<'static, Ledger>, std::sync::PoisonError<MutexGuard<'static, Ledger>>>(),
            endpoint_layout_oracle::<census::Resources, census::Error>(),
            endpoint_layout_oracle::<borrowed::Resources, borrowed::Error>(),
            endpoint_layout_oracle::<Layout, std::alloc::LayoutError>(),
            endpoint_layout_oracle::<(Layout, usize), std::alloc::LayoutError>(),
        ].into_iter().try_fold(0usize, usize::checked_add).unwrap();
        let other_cells = [
            (2usize, Layout::new::<ReserveArguments>()), (2, Layout::new::<IngressArguments>()),
            (2, Layout::new::<CheckArguments>()), (2, Layout::new::<QueryArguments>()),
            (2, Layout::new::<RawArguments>()), (2, Layout::new::<RootArguments>()),
            (2, Layout::new::<ContextArguments>()), (2, Layout::new::<ChargeArguments>()),
            (2, Layout::new::<(&OwnedBudget, &[u8])>()),
            (4, Layout::new::<json::Limits>()), (4, Layout::new::<(usize, borrowed::Order)>()),
            (2, Layout::new::<Failure<'static>>()), (4, Layout::new::<[usize; 29]>()),
            (2, Layout::new::<std::array::IntoIter<usize, 29>>()),
            (4, Layout::new::<[usize; 22]>()),
            (2, Layout::new::<std::array::IntoIter<usize, 22>>()),
            (2, Layout::new::<(usize, usize)>()),
            (2, Layout::new::<(&mut (usize, usize), usize)>()),
            (8, Layout::new::<usize>()), (8, Layout::new::<bool>()),
            (8, Layout::new::<Error>()), (8, Layout::new::<NativeError>()),
            (1, Layout::new::<&SourceAdmission>()), (1, Layout::new::<&OwnedExternalCharge>()),
        ].into_iter().try_fold(0usize, |sum, (copies, cell)|
            sum.checked_add(copies.checked_mul(cell.size()).unwrap())).unwrap();
        let complete = [arithmetic, native_tail, boundary, families, other_cells]
            .into_iter().try_fold(0usize, usize::checked_add).unwrap();
        assert_eq!(TERMINAL_BYTES, complete);
        assert_eq!(SourceAdmission::byte_ingress_terminal_bytes(), complete);
        let nominal = reconstructed_ingress_nominal();
        assert_eq!(NOMINAL, nominal);

        use std::{convert::Infallible, ops::ControlFlow};
        let getter = Layout::new::<Result<usize, json::Error>>();
        let receiver = Layout::new::<(Result<usize, json::Error>, ())>();
        assert_eq!(receiver, getter, "whole getter mapper receiver fits RJ slots2/3 exactly");
        let mapper_argument = Layout::new::<(json::Error,)>();
        let json_residual = Layout::new::<Result<Infallible, json::Error>>();
        for slot in ["JSON residual0 mapper actual", "JSON residual1 mapper formal"] {
            assert!(mapper_argument.size() <= json_residual.size(), "{slot}: whole input tuple");
            assert_eq!(json_residual.align() % mapper_argument.align(), 0, "{slot}: input alignment");
        }
        for cell in [
            Layout::new::<()>(), getter, receiver, mapper_argument, json_residual,
            Layout::new::<Error>(), Layout::new::<Result<usize, Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, Error>, usize>>(),
            Layout::new::<Result<Infallible, Error>>(), Layout::new::<usize>(),
            Layout::new::<OwnedCharged<Vec<u8>>>(),
            Layout::new::<Option<OwnedCharged<Vec<u8>>>>(),
            Layout::new::<Result<OwnedCharged<Vec<u8>>, Error>>(),
            Layout::new::<ControlFlow<Result<Infallible, Error>, OwnedCharged<Vec<u8>>>>(),
        ] {
            assert!(cell.size() <= nominal, "getter/mapper/Try/acquire whole cell {cell:?}");
        }
        // Exact floor is unchanged; nominal traffic is not capacity funding.
    }

    #[test]
    fn shared_byte_ingress_initial_budget_slots_resident_once_not_terminal_funded() {
        let native = OwnedBudget::resources().unwrap();
        let backing = Layout::new::<[AtomicUsize; 2]>()
            .extend(Layout::new::<Budget>()).unwrap().0.pad_to_align();
        let transitions = [
            Layout::new::<Budget>(), Layout::new::<Result<Budget, NativeError>>(),
            Layout::new::<OwnedBudgetResources>(),
            Layout::new::<Result<OwnedBudgetResources, NativeError>>(),
            Layout::new::<Result<OwnedBudget, NativeError>>(),
            Layout::new::<Arc<Budget>>(), Layout::new::<Result<(), NativeError>>(),
        ].into_iter().try_fold(0usize, |sum, cell| sum.checked_add(cell.size())).unwrap();
        assert_eq!(native.arc_backing_bytes, backing.size());
        assert_eq!(native.bootstrap_transition_bytes, transitions);
        assert_eq!(native.owner_metadata_bytes, Layout::new::<OwnedBudget>().size());
        let initial = backing.size().checked_add(transitions).unwrap()
            .checked_add(Layout::new::<OwnedBudget>().size()).unwrap();
        assert_eq!(native.initial_reserved_bytes, initial);
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        assert_eq!(budget.budget().used_bytes(), initial);
        let terminal = budget.charge_external(TERMINAL_BYTES).unwrap();
        assert_eq!(budget.budget().used_bytes(), initial.checked_add(terminal.charged_bytes()).unwrap());
        drop(terminal);
        assert_eq!(budget.budget().used_bytes(), initial);
        // Native updater is a fixed logical opaque leaf, but its concrete
        // closure/reference widths still map to the post-bootstrap typed cells.
        assert_eq!(OwnedBudgetResources::reserve_update_layout(),
            (Layout::new::<ReserveUpdateCapture>().size(), Layout::new::<&ReserveUpdateCapture>().size()));
    }

    #[test]
    fn shared_byte_ingress_native_primitive_tail_outlives_failed_working_factory() {
        let (budget, admission, terminal, phase) = fresh();
        let working = working(&budget, &admission, &terminal, &phase);
        let charged = working.charged_bytes();
        let before = budget.budget().used_bytes();
        // Isolated consuming native primitive: no fake ImportedValue or parser.
        // This tests charge retirement and retained caller coverage only; it does
        // NOT reach json::quote(...).construct(), importer failure, or phase burn.
        let native: Result<OwnedCharged<ImportedValue>, NativeError> =
            working.try_build(|_| Err(NativeError::Resource));
        assert!(matches!(native, Err(NativeError::Resource)));
        assert_eq!(budget.budget().used_bytes(), before.checked_sub(charged).unwrap());
        Tail { admission: &admission, terminal: &terminal }.observe();
        // Manually reproduced adapter types, not real importer-path execution.
        let mapped = native.map_err(|error| {
            Tail { admission: &admission, terminal: &terminal }.observe();
            json::Error::Native(error)
        });
        let final_error = mapped.map_err(|_| {
            Tail { admission: &admission, terminal: &terminal }.observe();
            Error::Factory
        });
        assert!(matches!(final_error, Err(Error::Factory)));
        assert_eq!(budget.budget().used_bytes(), before - charged);
    }

    #[test]
    fn shared_byte_ingress_bounded_aggregate_independent_symbolic_ceiling() {
        // Independent polynomial, literal reviewed L rows and actual target
        // maxima; no reuse of production fixed_cover/sum_work as the oracle.
        fn w(lines: u128, nominal: usize) -> u128 {
            108800u128.checked_mul(lines).unwrap().checked_add(
                52224u128.checked_mul(lines).unwrap().checked_mul(nominal as u128).unwrap()
            ).unwrap()
        }
        let nominal = reconstructed_ingress_nominal();
        let ingress = [w(1147, nominal), 1,
            2u128.checked_mul(w(108, nominal)).unwrap(),
            2u128.checked_mul(w(401, nominal)).unwrap(),
            161024u128.checked_mul(32768u128.checked_add(16384).unwrap()).unwrap(),
            2_000_000_000]
            .into_iter().try_fold(0u128, u128::checked_add).unwrap();
        // Existing unbounded private H only, NOT the bounded StageS complete
        // ledger; no seed, policy or additional model work hides in this sum.
        let h = [(57, RESERVE_NOMINAL), (437, QUERY_NOMINAL),
            (1367, BODY_NOMINAL), (24, BODY_NOMINAL)]
            .into_iter().try_fold(0u128, |sum, (lines, nominal)| sum.checked_add(w(lines, nominal))).unwrap();
        assert_eq!(MAX_INGRESS_WORK as u128, ingress);
        assert_eq!(PRIVATE_H_WORK as u128, h);
        let fixed = ingress.checked_add(h).unwrap();
        assert_eq!(MAX_PRIVATE_CUT_FIXED_WORK as u128, fixed);
        let residual = (BOOTSTRAP_SOURCE_WORK as u128).checked_sub(fixed).unwrap();
        assert_eq!(MAX_PRIVATE_CUT_REMAINING_WORK as u128, residual);
        assert!(residual > 0);
        assert_eq!(fixed.checked_add(residual).unwrap(), BOOTSTRAP_SOURCE_WORK as u128);
        assert!(fixed.checked_add(residual.checked_add(1).unwrap()).unwrap() > BOOTSTRAP_SOURCE_WORK as u128);
    }

    #[test]
    fn shared_byte_ingress_maximum_documents_plus_h_conditional_actual_fixture_work() {
        // One small ordinary factory, NOT a universal model/Qwen fit assertion.
        // All new ingress and H charges accumulate on the real existing root.
        let experiment_bytes = padded(32768);
        let mut config_bytes = vec![b' '; 16384];
        config_bytes[..CONFIG.len()].copy_from_slice(CONFIG);
        let (budget, admission, terminal, mut phase) = fresh();
        let storage = working(&budget, &admission, &terminal, &phase);
        let experiment = phase.import_experiment(&admission, &budget, &terminal, &experiment_bytes, storage).unwrap();
        let storage = working(&budget, &admission, &terminal, &phase);
        let prepared = phase.acquire_configuration(&admission, &budget, &terminal, &config_bytes, storage).unwrap();
        assert_eq!(ledger(&admission).0, MAX_INGRESS_WORK);
        let request = request();
        let bytes = admission.request_bootstrap_bytes(&prepared, limits(), request).unwrap();
        let mut storage = budget.charge_external(bytes).unwrap();
        let mut h = admission.reserve_request_cover(&prepared, &mut storage).unwrap();
        let mut quoted = admission.quote_prepared_request(prepared, storage, limits(), request, &mut h).unwrap();
        let resources = quoted.resources().unwrap(); // genuine paid exposure
        let total = ledger(&admission).0;
        assert_eq!(resources.source.prepaid_work, total);
        let actual_remaining_work = total.checked_sub(MAX_PRIVATE_CUT_FIXED_WORK).unwrap();
        assert!(actual_remaining_work <= MAX_PRIVATE_CUT_REMAINING_WORK);
        assert_eq!(MAX_PRIVATE_CUT_FIXED_WORK.checked_add(actual_remaining_work).unwrap(), total);
        assert!(total <= BOOTSTRAP_SOURCE_WORK);
        assert!(std::ptr::eq(experiment.budget(), admission.root.budget()));
        assert_eq!(experiment.payload().raw(), experiment_bytes.as_slice());
        let funded = quoted.construct().unwrap();
        assert!(Arc::ptr_eq(funded.original.root(), &admission.root));
        assert_eq!(ledger(&admission).0, total); // construction spends prepaid work
        // Successful install requires a configured root. Keep failure/unwind
        // Tail's unconfigured invariant unchanged; observe success separately.
        let installed = admission.root.payload().configured.get().expect("successful install");
        assert!(std::ptr::eq(installed.budget(), admission.root.budget()));
        assert!(terminal.is_for(admission.root.budget()));
        assert_eq!(terminal.payload_bytes(), TERMINAL_BYTES);
        assert!(h.charge.is_for(admission.root.budget()));
        assert_eq!(h.charge.payload_bytes(), EARLY_COVER_BYTES);
        let retained = [admission.root.charged_bytes(), terminal.charged_bytes(),
            h.charge.charged_bytes(), installed.charged_bytes(), experiment.charged_bytes()]
            .into_iter().try_fold(0usize, usize::checked_add).unwrap();
        assert!(admission.root.budget().used_bytes() >= retained);
        drop(funded);
        drop(experiment);
        drop(h);
    }
}
