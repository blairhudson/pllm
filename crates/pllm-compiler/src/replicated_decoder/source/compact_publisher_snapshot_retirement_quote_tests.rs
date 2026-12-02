//! Conditional Core subtotal for the ordinary retained Snapshot pairs only.
//! Generated compiler drop glue (including Unix variant dispatch), Vec allocator
//! internals, directory final release, native calls, original/source/manifest,
//! read and zeroizing frame, sponsor, and all importer owners (nine published
//! files and one pending writer at the observed refusal) are unquoted.
//! Quote setup, arithmetic and transport also need predecessor work. This is
//! neither a phase total nor a funding or debit claim.

use super::*;
use pllm_core::public_file::{
    public_file_lifecycle_logical_quote_v1, PublicFileLifecycleLogicalQuote, PublicFileLogicalWork,
};

fn retained_snapshot_core_subtotal(
    lifecycle: &PublicFileLifecycleLogicalQuote,
    initialized_pairs: u64,
    last_backing_cap: u64,
) -> Option<PublicFileLogicalWork> {
    let handles = initialized_pairs.checked_mul(2)?;
    if last_backing_cap > handles {
        return None;
    }
    // Compose evaluated regions. The handle profile owns its Arc decrement;
    // the separate last-backing branch union owns its interior. Neither is
    // re-censused here. At most one last-backing branch per released handle.
    lifecycle
        .release_snapshot_handle
        .checked_scale(handles)?
        .checked_add(lifecycle.release_last_file_backing.checked_scale(last_backing_cap)?)
}

#[test]
fn collected_seal_retained_snapshot_core_subtotal() {
    let fixture = QFixture::SignedZero;
    with_two_offset_fixture(fixture, |publisher| {
        let state = owner(publisher).payload().unwrap();
        let snapshots: &[Snapshot] = &state.snapshots;
        let initialized = snapshots.len();
        assert_eq!(initialized, 15);
        assert_eq!((state.shapes.len(), state.cursor, state.offset), (initialized, initialized, 0));
        assert!(state.writer.is_none() && state.raw_writer.is_none());
        #[cfg(unix)]
        assert!(state.byte_raw_writer.is_none() && state.geometry_active.is_none());
        for (snapshot, (_, shape)) in snapshots.iter().zip(&state.shapes) {
            // These helpers require Legacy on Unix and borrow rather than clone.
            let raw = legacy_raw(&snapshot.raw);
            let encoded = legacy_encoded(&snapshot.encoded);
            let words = shape.iter()
                .try_fold(1u64, |n, &d| n.checked_mul(u64::try_from(d).ok()?))
                .unwrap();
            assert_eq!(Some(raw.size()), words.checked_mul(4));
            assert_eq!(Some(encoded.size()), words.checked_mul(8));
        }

        let pairs = u64::try_from(initialized).unwrap();
        let handles = pairs.checked_mul(2).unwrap();
        assert_eq!(handles, 30);
        // Conditional cap, not a claim of distinct backings or observed close.
        let lifecycle = public_file_lifecycle_logical_quote_v1().unwrap();
        let subtotal = retained_snapshot_core_subtotal(&lifecycle, pairs, handles).unwrap();
        let handle_work = lifecycle.release_snapshot_handle.total_work().unwrap();
        let backing_work = lifecycle.release_last_file_backing.total_work().unwrap();
        assert!(handle_work > 0 && backing_work > 0);
        assert_eq!(subtotal.total_work(), handle_work.checked_add(backing_work).unwrap().checked_mul(30));
        assert_eq!(
            retained_snapshot_core_subtotal(&lifecycle, pairs, 0).unwrap().total_work(),
            handle_work.checked_mul(30),
        );
        assert_eq!(retained_snapshot_core_subtotal(&lifecycle, pairs, 31), None);
        // Arithmetic-only overflow checks; neither input describes an owner.
        assert_eq!(retained_snapshot_core_subtotal(&lifecycle, u64::MAX, 0), None);
        assert_eq!(retained_snapshot_core_subtotal(&lifecycle, u64::MAX / 2, 0), None);

        // Seal consumes this same collector. Use the existing contained replay
        // and second-Q refusal; no replacement owner or test cleaner.
        let fault = ReplayFault::KeyCopyRefusal;
        let _replay = TwoOffsetScope::arm(state, fixture);
        let _installed = InstalledScope::arm(
            state, CollectedReplayRows::FixedTryProofTypedWriter, fixture, Some(fault),
        );
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        assert_eq!(publisher.seal(&[0, 1, 1, 2]), Err(Error::Binding.to_string()));
        assert_eq!(collected_header_probe::step(), Some(Step::Reached));
        assert!(!PublicSourceImport::take_unconsumed_key_copy_refusal_for_tests());
        TWO_OFFSET_REPLAY.with(|slot| {
            assert_eq!(slot.get().unwrap().next, ReplayStep::Append(CHUNK));
        });
        INSTALLED.with(|slot| {
            let witness = slot.borrow();
            let child = &witness.as_ref().unwrap().at_fault.as_ref().unwrap().child;
            assert_eq!((child.files, child.writer), (9, true), "excluded importer custody");
        });
        check_second_q_retirement(fault);
        assert!(matches!(publisher.compact.as_deref().unwrap().stage, Stage::Retired));
    });
}
