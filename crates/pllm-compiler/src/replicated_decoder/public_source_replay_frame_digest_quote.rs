//! Shadow quote for the shared importer SHA statement, after fill and before
//! writer dispatch. No debit, admission, or trained coverage.
use super::*;
use pllm_core::public_file::PublicFileLogicalWork;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct ReplayFrameDigestQuote {
    pub input_bytes: u64,
    pub work: PublicFileLogicalWork,
}

/// Quote one reached `hash.update(&encoded)` for a filled Q18 frame.
/// The generic SHA argument is `&Vec<u8>`. Its view conversion is internal to
/// the opaque call. One visit selects the SHA field. The call owns actual and
/// formal receiver/input and unit return/receipt slots. The mutable referent
/// has one full logical read and replacement, as in the collection quote.
/// No fill, writer, finalization, diagnostics, or opaque SHA internals.
pub(in crate::replicated_decoder) fn quote(encoded_len: usize) -> Option<ReplayFrameDigestQuote> {
    const WORD_BYTES: usize = size_of::<i64>();
    const MAX_ENCODED_BYTES: usize = 4096 * WORD_BYTES;
    if encoded_len == 0 || encoded_len > MAX_ENCODED_BYTES || encoded_len % WORD_BYTES != 0 {
        return None;
    }
    let input_bytes = u64::try_from(encoded_len).ok()?;
    let control_bytes = 2 * (size_of::<&mut Sha256>() + size_of::<&Vec<u8>>() + size_of::<()>())
        + 2 * size_of::<Sha256>();
    let work = PublicFileLogicalWork {
        helper_calls: 1,
        visits: 1,
        control_bytes,
        potential_bytes: u64::try_from(control_bytes)
            .ok()?
            .checked_mul(2)?
            .checked_add(input_bytes)?,
    };
    work.total_work()?;
    Some(ReplayFrameDigestQuote { input_bytes, work })
}

pub(in crate::replicated_decoder) struct Observation {
    pub cursor: usize,
    pub offset: usize,
    pub quote: ReplayFrameDigestQuote,
    pub prefix_digest: [u8; 32],
}

thread_local! {
    static OBSERVATIONS: RefCell<Option<Vec<Observation>>> = const { RefCell::new(None) };
}

pub(super) fn observe(cursor: usize, offset: usize, encoded_len: usize, hash: &Sha256) {
    OBSERVATIONS.with(|slot| {
        if let Some(events) = slot.borrow_mut().as_mut() {
            events.push(Observation {
                cursor,
                offset,
                quote: quote(encoded_len).expect("filled importer frame extent"),
                prefix_digest: hash.clone().finalize().into(),
            });
        }
    });
}

pub(in crate::replicated_decoder) fn capture<T>(run: impl FnOnce() -> T) -> (T, Vec<Observation>) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            OBSERVATIONS.with(|slot| {
                slot.take();
            });
        }
    }

    OBSERVATIONS.with(|slot| {
        let mut slot = slot.borrow_mut();
        assert!(slot.is_none());
        *slot = Some(Vec::new());
    });
    let _clear = Clear;
    let result = run();
    (result, OBSERVATIONS.with(|slot| slot.take().unwrap()))
}

#[test]
fn replay_frame_digest_quote_counts_exact_boundary_and_extent() {
    // The source pin checks the importer extent and keeps fill, the sole SHA
    // update and writer ordered. Count one K and one V separately from bytes.
    let slots = 2 * size_of::<(&mut Sha256, &Vec<u8>)>() + 2 * size_of::<Sha256>();
    for words in [1, 260, 4096] {
        let q = quote(words * 8).unwrap();
        assert_eq!(q.input_bytes, (words * 8) as u64);
        assert_eq!(q.work.control_bytes, slots);
        assert_eq!((q.work.helper_calls, q.work.visits), (1, 1));
        assert_eq!(q.work.potential_bytes, (2 * slots + words * 8) as u64);
        assert_eq!(
            q.work.total_work(),
            Some((2 + 2 * slots + words * 8) as u64)
        );
    }
    for bytes in [0, 7, 9, 32_776, usize::MAX] {
        assert_eq!(quote(bytes), None);
    }
}

#[test]
fn replay_frame_digest_quote_failed_fill_does_not_hash_partial_frame() {
    // First lane succeeds; the second fails in the real encoder or inline
    // coefficient check. No part of this validated frame reaches SHA.
    for (second, diagnostic) in [
        (f32::NAN, "replicated Q18 source range"),
        (1.0, "public source coefficient/range differs"),
    ] {
        let (mut importer, _) = ordered_frame_census_tests::fixture();
        let key = importer.0.as_ref().unwrap().tensors[0].0.clone();
        let raw = [0.0, second].map(f32::to_le_bytes).concat();
        let (result, events) = capture(|| importer.append(&key, 0, &raw));
        assert_eq!(result, Err(diagnostic.into()));
        assert!(events.is_empty());
        assert_eq!(
            importer.append(&key, 0, &raw),
            Err("public source importer is retired".into())
        );
    }
}

#[test]
fn replay_frame_digest_quote_inline_success_and_later_writer_refusal() {
    let (mut inline, mut manifest) = ordered_frame_census_tests::fixture();
    let key = inline.0.as_ref().unwrap().tensors[0].0.clone();
    let raw = [0.0, -0.0f32].map(f32::to_le_bytes).concat();
    let (result, events) = capture(|| inline.append(&key, 0, &raw));
    assert_eq!(result, Ok(()));
    assert!(inline.0.as_ref().unwrap().writer.is_none());
    let [inline_event] = events.as_slice() else {
        panic!("expected one inline SHA update");
    };
    assert_eq!(inline_event.quote.input_bytes, 16);
    assert_eq!(
        inline_event.prefix_digest,
        <[u8; 32]>::from(Sha256::digest([0; 16]))
    );

    manifest.tensors.get_mut(&key).unwrap().public_q18 = None;
    let mut file = PublicSourceImport::new(&manifest).unwrap();
    assert_eq!(file.append(&key, 0, &raw[..4]), Ok(()));
    // Retire the actual writer without changing importer SHA or offset. The
    // next importer append reaches SHA and then gets the real Closed error.
    let writer = file.0.as_mut().unwrap().writer.as_mut().unwrap();
    assert_eq!(
        writer.write(&[]),
        Err("public snapshot chunk exceeds bounds".into())
    );
    let (result, events) = capture(|| file.append(&key, 1, &raw[4..]));
    assert_eq!(result, Err("public snapshot writer is closed".into()));
    let [event] = events.as_slice() else {
        panic!("expected SHA before writer refusal");
    };
    assert_eq!(event.offset, 1);
    assert_eq!(event.quote.input_bytes, 8);
    assert_eq!(event.prefix_digest, inline_event.prefix_digest);
    assert!(file.0.is_none());
}
