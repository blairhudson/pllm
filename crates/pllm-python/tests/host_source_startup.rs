//! Normal native-package integration target: compiler is an ordinary dependency,
//! without its unit-test cfg or dev-dependency feature union. No Python/native ABI.
use pllm_compiler::replicated_decoder::{AbsentStartupSnapshot, Publisher, StartupObservationUnavailable};
use pllm_garble::shared_allocation::{Budget, OwnedBudget, OwnedBudgetResources, OwnedExternalCharge, MAX_ALLOCATION_BYTES};
use std::alloc::Layout;
use std::mem::size_of;
use std::sync::{Arc, atomic::AtomicUsize};

#[test]
fn absent_startup_retains_prepaid_persistent_controls() {
    // Read inherited environment only. Presence is a hard failure, never a skip
    // or permission to unset it. No other test shares this integration process.
    assert!(std::env::var_os("PLLM_HOST_SOURCE_CONFIG").is_none(),
        "PLLM_HOST_SOURCE_CONFIG must be absent before startup validation");
    let first = Publisher::observe_absent_host_startup().unwrap_err();
    let second = Publisher::observe_absent_host_startup().unwrap_err();
    assert_eq!(first, second);
    assert_eq!(first, StartupObservationUnavailable::Uninitialized);
    assert_eq!(second, StartupObservationUnavailable::Uninitialized);

    assert_eq!(Publisher::initialize_raw_host_from_startup(), Ok(()));
    let snapshot: AbsentStartupSnapshot = Publisher::observe_absent_host_startup().expect("successful absent startup");

    // Independently inventory real root backing, transitions and owner metadata;
    // do not merely compare one production quote with itself.
    let backing = Layout::new::<[AtomicUsize; 2]>().extend(Layout::new::<Budget>())
        .expect("root layout").0.pad_to_align().size();
    let transitions = [size_of::<Budget>(),
        size_of::<Result<Budget, pllm_garble::shared_allocation::Error>>(),
        size_of::<OwnedBudgetResources>(),
        size_of::<Result<OwnedBudgetResources, pllm_garble::shared_allocation::Error>>(),
        size_of::<Result<OwnedBudget, pllm_garble::shared_allocation::Error>>(),
        size_of::<Arc<Budget>>(),
        size_of::<Result<(), pllm_garble::shared_allocation::Error>>()]
        .into_iter().try_fold(0usize, usize::checked_add).expect("transition bounds");
    let bootstrap = backing.checked_add(transitions).and_then(|n| n.checked_add(size_of::<OwnedBudget>()))
        .expect("bootstrap bounds");
    assert_eq!(snapshot.bootstrap_reserved_bytes, bootstrap);
    assert!(backing > 0 && transitions > 0);
    assert!(snapshot.bootstrap_reserved_bytes > 0);
    assert!(snapshot.control_payload_bytes > 0);
    assert!(snapshot.external_guard_metadata_bytes > 0);
    assert_eq!(snapshot.external_guard_metadata_bytes, size_of::<OwnedExternalCharge>());
    let expected_used = bootstrap.checked_add(snapshot.control_payload_bytes)
        .and_then(|n| n.checked_add(size_of::<OwnedExternalCharge>())).expect("absent usage bounds");
    assert_eq!(snapshot.used_bytes, expected_used);
    assert!(snapshot.used_bytes > snapshot.bootstrap_reserved_bytes);
    assert!(snapshot.used_bytes < snapshot.host_limit_bytes);
    assert!(snapshot.host_limit_bytes <= snapshot.allocation_cap_bytes);
    assert_eq!(snapshot.allocation_cap_bytes, MAX_ALLOCATION_BYTES);
    assert!(snapshot.work_limit > 0);
    assert_eq!(snapshot.work_used, 0);
    assert!(!snapshot.path_present && !snapshot.config_present);

    assert_eq!(Publisher::observe_absent_host_startup(), Ok(snapshot));
    assert_eq!(Publisher::observe_absent_host_startup(), Ok(snapshot));
    assert_eq!(Publisher::initialize_raw_host_from_startup(), Ok(()));
    assert_eq!(Publisher::observe_absent_host_startup(), Ok(snapshot));
    // STARTUP owns this logical reservation for process lifetime. No per-import
    // retirement/refund claim, hard RSS claim, or raw-source qualification follows.
}
