//! Isolated, model-free witness after a real unconfigured source root and byte
//! ingress already exist. No cold operator debit, SQL, configured root, or
//! production caller participates. No production funding or readiness claim.

use super::*;
use pllm_garble::shared_allocation::OwnedBudget;
use std::{
    cell::Cell,
    convert::Infallible,
    fs::{self, Metadata},
    io,
    ops::ControlFlow,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr,
    sync::PoisonError,
};

const MAX_PATH_BYTES: usize = 4096;
// One positive ledger debit for the one named observation. NOT a full quote
// for the caller, quote/check prefix, filesystem, or cleanup.
const OBSERVATION_VISITS: u64 = 1;

struct EstablishedIngress<'a> {
    phase: ByteIngressPhase,
    // The exact terminal used by the real reservation, not a same-budget proxy.
    terminal: &'a OwnedExternalCharge,
}

impl<'a> EstablishedIngress<'a> {
    fn reserve(
        admission: &mut SourceAdmission,
        controller: OwnedExternalCharge,
        terminal: &'a OwnedExternalCharge,
    ) -> Result<Self, Error> {
        let phase = admission.reserve_byte_ingress(controller, terminal)?;
        Ok(Self { phase, terminal })
    }

    fn declare(self, path: PathBuf) -> Result<Permit<'a>, Error> {
        let permit = Permit { path, ingress: self };
        if !bounded_absolute(&permit.path) || permit.path.capacity() > MAX_PATH_BYTES {
            return Err(Error::Capacity);
        }
        Ok(permit)
    }
}

fn bounded_absolute(path: &Path) -> bool {
    // Check raw Unix spelling, not Path::components (which normalizes away
    // some separators/dots). No slash or dot suffix can turn the final
    // component into a traversal. No spelling rewrite or filesystem query.
    let raw = path.as_os_str().as_bytes();
    raw.len() <= MAX_PATH_BYTES
        && raw.first() == Some(&b'/')
        && !raw.contains(&0)
        && raw[1..]
            .split(|&byte| byte == b'/')
            .all(|part| !part.is_empty() && part != b"." && part != b"..")
}

struct Permit<'a> {
    path: PathBuf, // exact declared spelling and backing retire before the attempt
    ingress: EstablishedIngress<'a>,
}

#[derive(Debug, PartialEq, Eq)]
enum Provisional {
    Directory,
    FinalSymlink,
    Other,
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Source(Error),
    Metadata(io::ErrorKind),
}

impl From<Error> for Refusal {
    fn from(error: Error) -> Self {
        Self::Source(error)
    }
}

// Partial logical storage inventory for the separately charged fixture.
// Caller keeps admission, original terminal and this second cover live through
// the return/error tail. Four logical value/transfer/receive/return endpoints,
// not a physical stack claim. List whole Result/Try/residual forms, separately
// retaining the path allocation, caller/callee tuples, and lock/debit cells.
// Prefix (reservation wrapper, declaration, validation and capacity query)
// happens before the observation debit. Refusal retires the path, then the
// uncommitted attempt burns the root and retires its root/controller; success
// does the same. No claim of prepaid refusal/unwind, retirement, std path or
// I/O internals, OS traversal/locking/allocator work, or a full bound.
const fn endpoints<T, E>() -> usize {
    fixed_mul(4, fixed_sum(&[
        size_of::<T>(),
        size_of::<E>(),
        size_of::<Result<T, E>>(),
        size_of::<ControlFlow<Result<Infallible, E>, T>>(),
        size_of::<Result<Infallible, E>>(),
    ]))
}

type Cover = OwnedExternalCharge;
type ReserveArgs = (&'static mut SourceAdmission, Cover, &'static Cover);
type DeclareArgs = (EstablishedIngress<'static>, PathBuf);
type ObserveArgs = (
    Permit<'static>,
    &'static SourceAdmission,
    &'static Cover,
    &'static Cover,
    &'static Cell<Option<u64>>,
);
type Guard = MutexGuard<'static, Ledger>;

const WITNESS_BYTES: usize = fixed_sum(&[
    MAX_PATH_BYTES,
    fixed_mul(2, size_of::<ReserveArgs>()),
    fixed_mul(2, size_of::<DeclareArgs>()),
    fixed_mul(2, size_of::<ObserveArgs>()),
    fixed_mul(2, size_of::<(&Path,)>()),
    fixed_mul(2, size_of::<(&PrimitiveAttempt, u64)>()),
    fixed_mul(4, size_of::<(PathBuf, &[u8], usize, bool)>()),
    size_of::<Cell<Option<u64>>>(),
    endpoints::<EstablishedIngress<'static>, Error>(),
    endpoints::<Permit<'static>, Error>(),
    endpoints::<usize, Error>(),
    endpoints::<u64, Error>(),
    endpoints::<Guard, PoisonError<Guard>>(),
    endpoints::<Metadata, io::Error>(),
    endpoints::<Provisional, Refusal>(),
    endpoints::<Cover, NativeError>(),
]);

impl Permit<'_> {
    fn observe(
        self,
        admission: &SourceAdmission,
        terminal: &Cover,
        witness_cover: &Cover,
        observation: &Cell<Option<u64>>,
    ) -> Result<Provisional, Refusal> {
        let attempt = self.ingress.phase.first_operation_attempt();
        if !Arc::ptr_eq(&attempt.root, &admission.root)
            || !ptr::eq(terminal, self.ingress.terminal)
        {
            return Err(Error::Counter.into());
        }
        let budget = admission.root.budget();
        let controller = attempt.controller.as_ref().ok_or(Error::Burned)?;
        if !terminal.is_for(budget)
            || !controller.is_for(budget)
            || !witness_cover.is_for(budget)
            || ptr::eq(witness_cover, terminal)
            || ptr::eq(witness_cover, controller)
        {
            return Err(Error::Counter.into());
        }
        if terminal.payload_bytes() < SourceAdmission::byte_ingress_terminal_bytes()
            || controller.payload_bytes() < OriginalSourcePlan::primitive_attempt_control_bytes()?
            || witness_cover.payload_bytes() < WITNESS_BYTES
        {
            return Err(Error::Capacity.into());
        }

        // Checks sticky failure and remaining work under the actual ledger lock.
        // No lock crosses into I/O. The permit has no alternate path argument,
        // callback, metadata handle, returned phase, commit, or retry. The
        // test cell records entry at the only observation call site.
        let used = attempt.debit(OBSERVATION_VISITS)?;
        observation.set(Some(used));
        let metadata = match fs::symlink_metadata(&self.path) {
            Ok(metadata) => metadata,
            Err(error) => return Err(Refusal::Metadata(error.kind())),
        };
        let kind = metadata.file_type();
        Ok(if kind.is_symlink() {
            Provisional::FinalSymlink
        } else if kind.is_dir() {
            Provisional::Directory
        } else {
            Provisional::Other
        })
        // Provisional only: ancestors can resolve through links, the name can
        // change, and this is not directory identity or permission to open/read.
    }
}

fn admission(budget: &OwnedBudget) -> SourceAdmission {
    let control = budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
    SourceAdmission::new(
        control,
        DecoderWorkload { batch: 1, max_input_tokens: 1, max_new_tokens: 1 },
    )
    .unwrap()
}

fn reserve<'a>(
    budget: &OwnedBudget,
    admission: &mut SourceAdmission,
    terminal: &'a Cover,
) -> EstablishedIngress<'a> {
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    EstablishedIngress::reserve(admission, budget.charge_external(bytes).unwrap(), terminal).unwrap()
}

fn exact_remaining(permit: &Permit<'_>, admission: &SourceAdmission, visits: u64) -> u64 {
    let (used, limit, burned) = admission.append_ledger_for_test().unwrap();
    let exact = used.checked_add(visits).unwrap();
    assert!(!burned && exact <= limit);
    permit.ingress.phase.first_operation_attempt().restrict_limit(exact).unwrap();
    used
}

#[test]
fn exact_debit_observes_only_declared_name_and_never_follows_final_link() {
    let fixture = tempfile::tempdir().unwrap();
    let directory = fixture.path().join("directory");
    let link = fixture.path().join("link");
    fs::create_dir(&directory).unwrap();
    std::os::unix::fs::symlink(&directory, &link).unwrap();
    let cases = [
        (directory, Ok(Provisional::Directory)),
        (link, Ok(Provisional::FinalSymlink)),
        (fixture.path().join("missing"), Err(Refusal::Metadata(io::ErrorKind::NotFound))),
    ];
    for (path, expected) in cases {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let cover = budget.charge_external(WITNESS_BYTES).unwrap();
        let mut admission = admission(&budget);
        let retained = budget.budget().used_bytes();
        let permit = reserve(&budget, &mut admission, &terminal).declare(path).unwrap();
        let before = exact_remaining(&permit, &admission, OBSERVATION_VISITS);
        let observation = Cell::new(None);
        assert_eq!(permit.observe(&admission, &terminal, &cover, &observation), expected);
        assert_eq!(observation.get(), Some(before + OBSERVATION_VISITS));
        assert_eq!(admission.append_ledger_for_test().unwrap(),
            (before + OBSERVATION_VISITS, before + OBSERVATION_VISITS, true));
        assert_eq!(budget.budget().used_bytes(), retained);
        assert!(!admission.byte_ingress_configured_for_test());
    }
}

#[test]
fn refusal_never_observes_and_only_originating_root_is_burned() {
    let fixture = tempfile::tempdir().unwrap();
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let terminal_bytes = SourceAdmission::byte_ingress_terminal_bytes();
    let terminal = budget.charge_external(terminal_bytes).unwrap();
    let other_terminal = budget.charge_external(terminal_bytes).unwrap();
    let cover = budget.charge_external(WITNESS_BYTES).unwrap();
    let short_cover = budget.charge_external(WITNESS_BYTES - 1).unwrap();
    let foreign_cover = foreign.charge_external(WITNESS_BYTES).unwrap();
    let other = admission(&budget); // same Budget, distinct originating root
    let other_balance = other.append_ledger_for_test().unwrap();
    let retained = budget.budget().used_bytes();

    for (case, expected) in [
        ("short work", Error::Work),
        ("short cover", Error::Capacity),
        ("wrong root", Error::Counter),
        ("wrong terminal owner", Error::Counter),
        ("foreign cover owner", Error::Counter),
        ("sticky", Error::Burned),
    ] {
        let mut admission = admission(&budget);
        let permit = reserve(&budget, &mut admission, &terminal)
            .declare(fixture.path().to_path_buf()).unwrap();
        let visits = if case == "short work" { OBSERVATION_VISITS - 1 } else { OBSERVATION_VISITS };
        let before = exact_remaining(&permit, &admission, visits);
        if case == "sticky" {
            let attempt = permit.ingress.phase.first_operation_attempt();
            assert_eq!(attempt.debit(visits + 1), Err(Error::Work));
        }
        let selected = if case == "wrong root" { &other } else { &admission };
        let end = if case == "wrong terminal owner" { &other_terminal } else { &terminal };
        let backing = match case {
            "short cover" => &short_cover,
            "foreign cover owner" => &foreign_cover,
            _ => &cover,
        };
        let observation = Cell::new(None);
        assert_eq!(permit.observe(selected, end, backing, &observation), Err(Refusal::Source(expected)));
        assert_eq!(observation.get(), None);
        assert_eq!(admission.append_ledger_for_test().unwrap(), (before, before + visits, true));
        assert_eq!(other.append_ledger_for_test().unwrap(), other_balance);
        drop(admission);
        assert_eq!(budget.budget().used_bytes(), retained);
    }
}

#[test]
fn reservation_refuses_wrong_owner_or_short_controller_and_terminal() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let terminal_bytes = SourceAdmission::byte_ingress_terminal_bytes();
    let controller_bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let terminal = budget.charge_external(terminal_bytes).unwrap();
    let short_terminal = budget.charge_external(terminal_bytes - 1).unwrap();
    let foreign_terminal = foreign.charge_external(terminal_bytes).unwrap();
    let mut admission = admission(&budget);
    let before = admission.append_ledger_for_test().unwrap();
    let retained = budget.budget().used_bytes();
    for (owner, bytes, end, expected) in [
        (&budget, controller_bytes - 1, &terminal, Error::Capacity),
        (&budget, controller_bytes, &short_terminal, Error::Capacity),
        (&foreign, controller_bytes, &terminal, Error::Counter),
        (&budget, controller_bytes, &foreign_terminal, Error::Counter),
    ] {
        let controller = owner.charge_external(bytes).unwrap();
        let result = EstablishedIngress::reserve(&mut admission, controller, end);
        assert!(matches!(result, Err(error) if error == expected));
        // Existing ingress refuses before creating an attempt; only a later
        // consuming refusal burns. No new sticky policy for initial admission.
        assert_eq!(admission.append_ledger_for_test().unwrap(), before);
        assert_eq!(budget.budget().used_bytes(), retained);
    }
}

#[test]
fn declaration_refuses_unbounded_or_traversal_spellings() {
    for path in ["relative", "/", "//root", "/root/", "/root/.", "/root/..", "/bad\0name"] {
        assert!(!bounded_absolute(Path::new(path)), "{path:?}");
    }
    assert!(!bounded_absolute(Path::new(&format!("/{}", "x".repeat(MAX_PATH_BYTES)))));

    let fixture = tempfile::tempdir().unwrap();
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
    let mut admission = admission(&budget);
    let mut oversized = PathBuf::with_capacity(MAX_PATH_BYTES + 1);
    oversized.push(fixture.path());
    let ingress = reserve(&budget, &mut admission, &terminal);
    let before = admission.append_ledger_for_test().unwrap();
    assert!(matches!(ingress.declare(oversized), Err(Error::Capacity)));
    assert_eq!(admission.append_ledger_for_test().unwrap(), (before.0, before.1, true));
}
