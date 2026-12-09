//! Shadow quote for successful replay scratch initialization. Counts logical
//! operations and zero extent, independent of allocator traffic and later
//! lane, digest, and writer work.
use super::{PublicSourceImport, ordered_frame_census_tests};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct ReplayFrameScratchQuote {
    pub reserve_exact_calls: u64,
    pub resize_calls: u64,
    pub zero_bytes: u64,
}

/// Quote the successful scratch path for one raw F32 frame. A quote neither
/// validates frame order or policy nor predicts allocation success.
pub(in crate::replicated_decoder) fn quote(raw_len: usize) -> Option<ReplayFrameScratchQuote> {
    let encoded_len = raw_len.checked_mul(2)?;
    if raw_len == 0 || raw_len > 16_384 || raw_len % 4 != 0 {
        return None;
    }
    Some(ReplayFrameScratchQuote {
        reserve_exact_calls: 1,
        resize_calls: 1,
        zero_bytes: u64::try_from(encoded_len).ok()?,
    })
}

pub(in crate::replicated_decoder) struct Observation {
    pub cursor: usize,
    pub offset: usize,
    pub quote: ReplayFrameScratchQuote,
}

thread_local! {
    static OBSERVATIONS: RefCell<Option<Vec<Observation>>> = const { RefCell::new(None) };
}

pub(super) fn observe(cursor: usize, offset: usize, raw_len: usize, scratch: &[u8]) {
    OBSERVATIONS.with(|slot| {
        if let Some(events) = slot.borrow_mut().as_mut() {
            let quote = quote(raw_len).expect("ordered importer frame extent");
            assert_eq!(Some(quote.zero_bytes), u64::try_from(scratch.len()).ok());
            assert!(scratch.iter().all(|&byte| byte == 0));
            events.push(Observation {
                cursor,
                offset,
                quote,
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
fn replay_frame_scratch_quote_counts_successful_reserve_resize_and_extent() {
    // The post-return observer counts a successful path, so pin the two
    // logical operations inside the real helper as well as its call site.
    let source = include_str!("../replicated_decoder.rs");
    let body = source.split_once("fn vec_zero<").unwrap().1;
    let body = body.split_once("\n}").unwrap().0;
    assert_eq!(body.matches(".try_reserve_exact(").count(), 1);
    assert_eq!(body.matches(".resize(").count(), 1);
    assert!(body.ends_with(concat!(
        "    let mut value = Vec::new();\n",
        "    value.try_reserve_exact(n).map_err(|_| Error::Allocation)?;\n",
        "    if value.capacity() != n {\n",
        "        return Err(Error::Allocation);\n",
        "    }\n",
        "    value.resize(n, T::default());\n",
        "    Ok(value)",
    )));

    for (raw_len, zero_bytes) in [(4, 8), (8, 16), (1_040, 2_080), (16_384, 32_768)] {
        assert_eq!(
            quote(raw_len),
            Some(ReplayFrameScratchQuote {
                reserve_exact_calls: 1,
                resize_calls: 1,
                zero_bytes,
            })
        );
    }
    for raw_len in [0, 3, 5, 16_388, usize::MAX - 3, usize::MAX] {
        assert_eq!(quote(raw_len), None);
    }
}

#[test]
fn replay_frame_scratch_quote_inline_and_later_lane_refusal() {
    for (second, expected) in [
        (-0.0, Ok(())),
        (f32::NAN, Err("replicated Q18 source range")),
        (1.0, Err("public source coefficient/range differs")),
    ] {
        let (mut importer, _) = ordered_frame_census_tests::fixture();
        let key = importer.0.as_ref().unwrap().tensors[0].0.clone();
        let raw = [0.0, second].map(f32::to_le_bytes).concat();
        let (result, events) = capture(|| importer.append(&key, 0, &raw));
        assert_eq!(result.as_ref().map(|_| ()).map_err(String::as_str), expected);
        let [event] = events.as_slice() else {
            panic!("expected one scratch initialization before lane processing");
        };
        assert_eq!((event.cursor, event.offset), (0, 0));
        assert_eq!(event.quote, quote(8).unwrap());
    }
}

#[test]
fn replay_frame_scratch_quote_survives_later_writer_refusal() {
    let (inline, mut manifest) = ordered_frame_census_tests::fixture();
    let key = inline.0.as_ref().unwrap().tensors[0].0.clone();
    manifest.tensors.get_mut(&key).unwrap().public_q18 = None;
    let mut importer = PublicSourceImport::new(&manifest).unwrap();
    assert_eq!(importer.append(&key, 0, &[0; 4]), Ok(()));
    let writer = importer.0.as_mut().unwrap().writer.as_mut().unwrap();
    assert_eq!(
        writer.write(&[]),
        Err("public snapshot chunk exceeds bounds".into())
    );
    let (result, events) = capture(|| importer.append(&key, 1, &[0; 4]));
    assert_eq!(result, Err("public snapshot writer is closed".into()));
    let [event] = events.as_slice() else {
        panic!("expected scratch initialization before writer refusal");
    };
    assert_eq!((event.cursor, event.offset), (0, 1));
    assert_eq!(event.quote, quote(4).unwrap());
}

#[test]
fn replay_frame_scratch_quote_invalid_policy_has_no_observation() {
    let (_, mut manifest) = ordered_frame_census_tests::fixture();
    manifest.execution.max_abs_activation = 0;
    let (result, events) = capture(|| PublicSourceImport::new(&manifest));
    assert_eq!(
        result.err().as_deref(),
        Some("invalid replicated public execution policy")
    );
    assert!(events.is_empty());
}
