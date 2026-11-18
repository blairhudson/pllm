//! Test-only consumer of bounded segments. No importer route.
use super::*;
use std::{cell::Cell, panic::{catch_unwind, AssertUnwindSafe}};

#[test]
fn frame_segments_match_singletons_at_frame_block_and_tensor_edges() {
    let values = [-(1 << 40), -3, 1, 0, 5, 6, 1 << 40, 8, -9, 3, -2, 1, 11, 0, -4];
    let mut ordinary = BlockScan::new(5, 3, 2).unwrap();
    for (offset, word) in values.iter().enumerate() {
        ordinary.append(offset, std::slice::from_ref(word)).unwrap();
    }
    let mut scan = FrameBlockScan::new(5, 3, 2).unwrap();
    assert_eq!(scan.0.as_ref().unwrap().blocks.capacity(),
        ordinary.0.as_ref().unwrap().blocks.capacity());

    for (start, end, segments) in [(0, 5, &[5][..]), (5, 13, &[1, 6, 1]), (13, 15, &[2])] {
        let mut offset = start;
        for &expected in segments {
            let first_word = values[offset];
            let (count, last) = scan.with_frame_segment(offset, end, |count, window| {
                assert_eq!(count, expected);
                let mut last = first_word;
                window.push(first_word)?;
                for &word in &values[offset + 1..offset + count] {
                    window.push(word)?;
                    last = word;
                }
                Ok::<_, pllm_core::integer_bounds::Error>(last)
            }).unwrap();
            assert_eq!((count, last), (expected, values[offset + expected - 1]));
            offset += count;
            let pending = scan.0.as_ref().unwrap();
            assert_eq!(pending.offset, offset);
            assert_eq!(pending.blocks.len(), [6, 12, 15].iter().filter(|&&end| end <= offset).count());
            assert_eq!(pending.scan.is_none(), offset == values.len());
        }
        assert_eq!(offset, end);
    }
    let result = scan.finish().unwrap();
    assert_eq!(result, ordinary.finish().unwrap());
    assert_eq!(result.block(4, 1).unwrap().rows, 1);
}

#[test]
fn frame_segment_one_word_final_tail_acquires_no_successor() {
    let mut ordinary = BlockScan::new(3, 1, 2).unwrap();
    for (offset, word) in [4, -2, 9].into_iter().enumerate() {
        ordinary.append(offset, &[word]).unwrap();
    }
    let mut scan = FrameBlockScan::new(3, 1, 2).unwrap();
    assert_eq!(scan.with_frame_segment(0, 3, |count, window| {
        assert_eq!(count, 2);
        window.push(4)?;
        window.push(-2)?;
        Ok::<_, pllm_core::integer_bounds::Error>(-2)
    }).unwrap(), (2, -2));
    assert_eq!(scan.with_frame_segment_inner(2, 3, |count, window| {
        assert_eq!(count, 1);
        window.push(9)?;
        Ok::<_, pllm_core::integer_bounds::Error>(9)
    }, |_| panic!("final short block must not acquire a successor")).unwrap(), (1, 9));
    assert_eq!(scan.finish().unwrap(), ordinary.finish().unwrap());
}

fn assert_retired(mut scan: FrameBlockScan) {
    assert!(scan.0.is_none());
    assert_eq!(scan.with_frame_segment::<(), _>(0, 1, |_, _| panic!("retired callback")),
        Err(FrameSegmentError::Scan(Error::Binding)));
    assert_eq!(scan.finish(), Err(Error::Binding));
}

#[test]
fn frame_segment_incomplete_effect_refusal_and_unwind_retire_owner() {
    let mut incomplete = FrameBlockScan::new(5, 3, 2).unwrap();
    assert_eq!(incomplete.with_frame_segment(0, 2, |_, window| {
        window.push(3)?;
        Ok::<_, pllm_core::integer_bounds::Error>(3)
    }), Err(FrameSegmentError::Scan(Error::Shape)));
    assert_retired(incomplete);

    let mut effect = FrameBlockScan::new(5, 3, 2).unwrap();
    assert_eq!(effect.with_frame_segment(0, 2, |_, window| {
        window.push(3).unwrap();
        Err("caller effect")
    }), Err(FrameSegmentError::Effect("caller effect")));
    assert_retired(effect);

    let mut bounds = FrameBlockScan::new(5, 3, 2).unwrap();
    assert_eq!(bounds.with_frame_segment(0, 1, |_, window| {
        assert_eq!(window.push(i64::MIN), Err(pllm_core::integer_bounds::Error::Bounds));
        Err("sticky Core refusal wins")
    }), Err(FrameSegmentError::Scan(Error::Bounds)));
    assert_retired(bounds);

    #[derive(Debug, PartialEq, Eq)]
    struct IntendedFrameSegmentPanic;

    let mut unwind = FrameBlockScan::new(5, 3, 2).unwrap();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        unwind.with_frame_segment::<(), _>(0, 2, |_, window| {
            window.push(3).unwrap();
            std::panic::panic_any(IntendedFrameSegmentPanic);
        })
    })).expect_err("callback must reach intended panic");
    assert_eq!(panic.downcast_ref::<IntendedFrameSegmentPanic>(), Some(&IntendedFrameSegmentPanic));
    assert_retired(unwind);
}

#[test]
fn frame_segment_wrong_offset_or_invalid_end_retires_before_callback() {
    for (offset, end) in [(1, 2), (0, 0), (0, 16)] {
        let mut scan = FrameBlockScan::new(5, 3, 2).unwrap();
        assert_eq!(scan.with_frame_segment::<(), _>(offset, end, |_, _| panic!("invalid segment")),
            Err(FrameSegmentError::Scan(Error::Shape)));
        assert_retired(scan);
    }
    assert_eq!(FrameBlockScan::new(5, 3, 2).unwrap().finish(), Err(Error::Shape));
}

#[test]
fn frame_segment_successor_refusal_is_after_record_and_before_final_effect() {
    let mut scan = FrameBlockScan::new(5, 3, 2).unwrap();
    let first_word = 1;
    let nonfinal_effects = Cell::new(0);
    let final_effect = Cell::new(None);
    let result = scan.with_frame_segment_inner(0, 8, |count, window| {
        assert_eq!(count, 6);
        for word in first_word..=6 {
            window.push(word).unwrap();
            if word != 6 {
                nonfinal_effects.set(nonfinal_effects.get() + 1);
            }
        }
        Ok::<_, ()>(6)
    }, |blocks| {
        assert_eq!(nonfinal_effects.get(), 5);
        assert_eq!(final_effect.get(), None);
        assert_eq!(blocks, &[Block {
            maximum_row_l1: 15, maximum_column_l1: 9, frobenius_squared: 91,
        }]);
        Err(Error::Allocation)
    }).map(|(count, last)| {
        final_effect.set(Some(last));
        count
    });
    assert_eq!(result, Err(FrameSegmentError::Scan(Error::Allocation)));
    assert_eq!(final_effect.get(), None);
    assert_retired(scan);
}
