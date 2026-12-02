use super::*;
use crate::{
    original_source::{self, raw_copy_snapshot_for_test},
    plan_input::allocation_factories_for_test,
};
use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

// Manifest-shaped JSON only; no downstream Manifest validation or Qwen fixture.
const RAW: &[u8] = br#"{"version":1,"tensors":[{"shape":[4,8],"offset":0}],"norms":{}}"#;

fn limits() -> Limits {
    original_source::byte_ingress_json_limits(1 << 20)
}

fn acquisition_work(raw: &[u8]) -> u128 {
    // Fixed path-table sum plus one read and one write per copied byte.
    292 + 2 * raw.len() as u128
}

fn bootstrap_peak(floor: usize, raw: &[u8]) -> usize {
    let raw_owner = size_of::<OwnedCharged<Vec<u8>>>() + raw.len();
    let working = size_of::<OwnedExternalCharge>() + local_bootstrap_bytes().unwrap();
    floor + raw_owner + raw.len().max(working)
}

#[test]
fn borrowed_manifest_c9_bounds_length_before_prepay() {
    use BorrowedManifestC9Error as Stage;

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let floor = root.budget().used_bytes();
    let initial_peak = root.budget().admitted_peak_bytes();
    let factories = allocation_factories_for_test();
    let copy_before = raw_copy_snapshot_for_test();
    let padded = vec![b' '; (1 << 20) + 1];
    for (raw, max_source_bytes, expected) in [
        (b"".as_slice(), usize::MAX, Stage::Length),
        (b"0".as_slice(), 0, Stage::Length),
        (b"0".as_slice(), 1, Stage::Prepay(Error::WorkLimit)),
        (&padded[..1 << 20], usize::MAX, Stage::Prepay(Error::WorkLimit)),
        (padded.as_slice(), usize::MAX, Stage::Length),
    ] {
        let caps = Limits { max_source_bytes, max_work: 0, ..limits() };
        assert_eq!(construct_borrowed_manifest_c9_for_test(&root, raw, caps).err(), Some(expected));
        assert_eq!(root.budget().used_bytes(), floor);
        assert_eq!(root.budget().admitted_peak_bytes(), initial_peak);
        assert_eq!(allocation_factories_for_test(), factories);
        assert_eq!(raw_copy_snapshot_for_test(), copy_before);
    }
}

#[test]
fn borrowed_manifest_c9_prepay_exact_and_one_short() {
    use BorrowedManifestC9Error as Stage;

    let acquisition = acquisition_work(RAW);
    for (max_work, expected) in [
        (acquisition - 1, Stage::Prepay(Error::WorkLimit)),
        (acquisition, Stage::C9(Error::WorkLimit)),
    ] {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let floor = root.budget().used_bytes();
        let initial_peak = root.budget().admitted_peak_bytes();
        let factories = allocation_factories_for_test();
        let copy_before = raw_copy_snapshot_for_test();
        let caps = Limits { max_work, ..limits() };
        assert_eq!(construct_borrowed_manifest_c9_for_test(&root, RAW, caps).err(), Some(expected));
        // Exact A reaches C9 only after raw and bootstrap; no scanner setup
        // debit or replay/build factory fits. A−1 never raises the budget peak.
        let peak = if max_work == acquisition { bootstrap_peak(floor, RAW) } else { initial_peak };
        assert_eq!(root.budget().admitted_peak_bytes(), peak);
        assert_eq!(root.budget().used_bytes(), floor);
        assert_eq!(allocation_factories_for_test(), factories);
        let copied = max_work == acquisition;
        let copy_after = raw_copy_snapshot_for_test();
        assert_eq!(copy_after.0 - copy_before.0, copied as usize);
        if !copied {
            assert_eq!(copy_after, copy_before);
        }
    }
}

#[test]
fn borrowed_manifest_c9_raw_window_refusal_precedes_working_refusal() {
    use BorrowedManifestC9Error as Stage;

    let floor = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let raw_guard = floor + RAW.len() + size_of::<OwnedExternalCharge>();
    let raw_resident = floor + RAW.len() + size_of::<OwnedCharged<Vec<u8>>>();
    let raw_copy_window = raw_resident + RAW.len();
    let working_resident = raw_resident + local_bootstrap_bytes().unwrap()
        + size_of::<OwnedExternalCharge>();
    assert!(raw_copy_window < working_resident);
    for (limit, peak, copies, expected) in [
        (raw_guard - 1, floor, 0, Stage::Raw(NativeError::Resource)),
        (raw_resident - 1, raw_guard, 0, Stage::Raw(NativeError::Resource)),
        (raw_copy_window - 1, raw_resident, 0, Stage::Raw(NativeError::Resource)),
        (working_resident - 1, raw_copy_window, 1, Stage::BootstrapCharge(NativeError::Resource)),
        (working_resident, working_resident, 1, Stage::C9(Error::WorkLimit)),
    ] {
        let root = OwnedBudget::new(limit).unwrap();
        let caps = Limits { max_work: acquisition_work(RAW), ..limits() };
        let factories = allocation_factories_for_test();
        let copy_before = raw_copy_snapshot_for_test();
        assert_eq!(construct_borrowed_manifest_c9_for_test(&root, RAW, caps).err(), Some(expected));
        assert_eq!(root.budget().admitted_peak_bytes(), peak);
        assert_eq!(root.budget().used_bytes(), floor);
        // The factory hook sees C9 only. The raw hook counts completed copies,
        // not allocations; real budget peaks distinguish pre-copy refusals.
        assert_eq!(allocation_factories_for_test(), factories);
        let copy_after = raw_copy_snapshot_for_test();
        assert_eq!(copy_after.0 - copy_before.0, copies);
        if copies == 0 {
            assert_eq!(copy_after, copy_before);
        }
    }
}

#[test]
fn borrowed_manifest_c9_whole_exact_one_short_and_owner_parity() {
    use BorrowedManifestC9Error as Stage;

    let caps = limits();
    let baseline_root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let original = original_source::acquire_raw(&baseline_root, RAW).unwrap();
    let working = baseline_root.charge_external(local_bootstrap_bytes().unwrap()).unwrap();
    let factories = allocation_factories_for_test();
    let baseline = construct_locally_metered_candidates_for_test(original, working, caps).unwrap();
    let c9_factories = allocation_factories_for_test() - factories;
    assert!(c9_factories > 0);
    let expected = baseline.payload();
    let mut resources = expected.resources();
    resources.work.quotation += acquisition_work(RAW);
    resources.work.total += acquisition_work(RAW);

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let floor = root.budget().used_bytes();
    let factories = allocation_factories_for_test();
    let copy_before = raw_copy_snapshot_for_test().0;
    let short = Limits { max_work: resources.work.total - 1, ..caps };
    assert_eq!(
        construct_borrowed_manifest_c9_for_test(&root, RAW, short).err(),
        Some(Stage::C9(Error::WorkLimit)),
    );
    assert_eq!(allocation_factories_for_test(), factories);
    assert_eq!(root.budget().admitted_peak_bytes(), bootstrap_peak(floor, RAW));
    assert_eq!(root.budget().used_bytes(), floor);
    assert_eq!(raw_copy_snapshot_for_test().0, copy_before + 1);

    let exact = Limits { max_work: resources.work.total, ..caps };
    let out = construct_borrowed_manifest_c9_for_test(&root, RAW, exact).unwrap();
    let actual = out.payload();
    assert_eq!(allocation_factories_for_test() - factories, c9_factories);
    assert_eq!(actual.counts(), expected.counts());
    assert_eq!(actual.value(), expected.value());
    assert_eq!(actual.raw(), RAW);
    assert_ne!(actual.raw().as_ptr(), RAW.as_ptr());
    assert_eq!(raw_copy_snapshot_for_test(), (copy_before + 2, actual.raw().as_ptr() as usize));
    assert_eq!(actual.raw_owner().payload().capacity(), RAW.len());
    assert_eq!(actual.resources(), resources);
    assert!(std::ptr::eq(out.budget(), root.budget()));
    assert!(std::ptr::eq(actual.budget(), root.budget()));
    assert_eq!(out.charged_bytes(), resources.working_charge_bytes);
    assert_eq!(actual.raw_owner().charged_bytes(), resources.incoming_owner_bytes);
    assert_eq!(root.budget().used_bytes(), floor + resources.original_owners_peak_bytes);
    drop(out);
    assert_eq!(root.budget().used_bytes(), floor);
}
