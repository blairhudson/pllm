use super::*;

fn assert_cannot_reopen(attempt: &mut OrderedAttempt) {
    let mut calls = 0;
    assert_eq!(attempt.run(0, 0, 1, |_| { calls += 1; Ok(()) }), Err(Error::Retired));
    assert_eq!(calls, 0);
}

#[test]
fn ordered_length_first_wrong_key_and_offset_before_geometry() {
    let mut owner = bounded_test_collector();
    owner.phase(0, 0, 1, |state, _, _| {
        // Genuine allocation; overflowing geometry must not be traversed for
        // retryable bad key/header inputs. Backed geometry failure is terminal.
        state.shapes[0].1 = vec![usize::MAX, 2];
        Ok(())
    }).unwrap();
    let mut attempt = OrderedAttempt::new(owner);
    assert_eq!(attempt.run(0, 0, 1, |cursor| {
        let key = cursor.owner.shapes[0].0.clone();
        let bytes = [0; 4];
        assert!(matches!(cursor.select(&(key.clone() + "x"), 0, &bytes), Err(Error::Binding)));
        assert_eq!(cursor.counts, Counts::default());
        let wrong = "!".repeat(key.len());
        assert_ne!(wrong, key);
        assert!(matches!(cursor.select(&wrong, 0, &bytes), Err(Error::Binding)));
        assert_eq!(cursor.counts.comparisons, 1);
        assert_eq!(cursor.counts.geometry, 0);
        assert!(matches!(cursor.select(&key, 1, &bytes), Err(Error::Binding)));
        assert_eq!(cursor.counts.comparisons, 1);
        assert!(matches!(cursor.select(&key, 0, &bytes), Err(Error::Bounds)));
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
        assert!(matches!(cursor.select(&key, 0, &bytes), Err(Error::Retired)));
        assert_eq!(cursor.finish(), Err(Error::Retired));
        Ok(())
    }), Err(Error::Binding));
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_split_replay_gap_and_checked_commit() {
    let mut attempt = OrderedAttempt::new(bounded_test_collector());
    assert_eq!(attempt.run(0, 0, 1, |cursor| {
        let key = cursor.owner.shapes[0].0.clone();
        let elements = cursor.owner.shapes[0].1.iter().product::<usize>();
        assert!(elements > 1);
        let bytes = [0; 4];
        cursor.with_selected(&key, 0, &bytes, |s| {
            assert!(s.first && !s.last);
            Ok(())
        })?;
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 1));
        let comparisons = cursor.counts.comparisons;
        assert!(matches!(cursor.select(&(key.clone() + "x"), 1, &bytes), Err(Error::Binding)));
        assert_eq!(cursor.counts.comparisons, comparisons);
        assert!(matches!(cursor.select(&"!".repeat(key.len()), 1, &bytes), Err(Error::Binding)));
        assert_eq!(cursor.counts.comparisons, comparisons + 1);
        assert_eq!(cursor.counts.geometry, 1);
        assert!(matches!(cursor.select(&key, 0, &bytes), Err(Error::Binding)));
        assert!(matches!(cursor.select(&key, 2, &bytes), Err(Error::Binding)));
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 1));
        for offset in 1..elements {
            cursor.with_selected(&key, offset, &bytes, |s| {
                assert!(!s.first);
                assert_eq!(s.last, offset + 1 == elements);
                Ok(())
            })?;
        }
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (1, 0));
        assert!(cursor.active.is_none());
        assert_eq!((cursor.counts.geometry, cursor.counts.norm, cursor.counts.gamma), (1, 1, 1));
        cursor.finish()
    }), Err(Error::Binding));
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_callback_error_and_caught_unwind_refuse_replay() {
    for panic in [false, true] {
        let mut attempt = OrderedAttempt::new(bounded_test_collector());
        assert_eq!(attempt.run(0, 0, 1, |cursor| {
            let key = cursor.owner.shapes[0].0.clone();
            let mut calls = 0;
            if panic {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    cursor.with_selected(&key, 0, &[0; 4], |_| {
                        calls += 1;
                        panic!("ordered callback partial-write unwind");
                    })
                }));
                assert!(result.is_err());
            } else {
                assert_eq!(cursor.with_selected(&key, 0, &[0; 4], |_| {
                    calls += 1;
                    Err(Error::Shape)
                }), Err(Error::Shape));
            }
            assert_eq!(calls, 1);
            assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
            assert_eq!(cursor.with_selected(&key, 0, &[0; 4], |_| {
                calls += 1;
                Ok(())
            }), Err(Error::Retired));
            assert_eq!(calls, 1);
            assert_eq!(cursor.finish(), Err(Error::Retired));
            Ok(())
        }), Err(Error::Binding));
        assert_cannot_reopen(&mut attempt);
    }
}

#[test]
fn ordered_complete_feed_once_per_tensor_same_owner_custody() {
    let mut attempt = OrderedAttempt::new(bounded_test_collector());
    // Capture after moving into the permanent wrapper; moving a Rust owner is
    // not replacement of its directory, budget, key, or shape allocations.
    let payload = attempt.owner.payload().unwrap() as *const Collection;
    let root = attempt.owner.payload().unwrap().root.budget() as *const _;
    let directory = Arc::as_ptr(&attempt.owner.payload().unwrap().directory);
    let tensor_count = attempt.owner.manifest().tensors.len();
    let norm_count = attempt.owner.manifest().norms.len();
    attempt.run(0, 0, 1, |cursor| {
        assert_eq!(cursor.owner as *const Collection, payload);
        assert_eq!(cursor.owner.root.budget() as *const _, root);
        assert!(std::ptr::addr_eq(Arc::as_ptr(&cursor.owner.directory), directory));
        let shapes = cursor.owner.shapes.as_ptr();
        let keys: Vec<_> = cursor.owner.shapes.iter().map(|(k, s)| (k.as_ptr(), s.as_ptr())).collect();
        let count = cursor.owner.shapes.len();
        let expected: Vec<_> = cursor.owner.shapes.iter().map(|(k, s)|
            (k.clone(), s.iter().product::<usize>(),
                cursor.owner.requests.get(k).copied(), cursor.owner.gamma_keys.contains(k))).collect();
        assert!(expected.iter().any(|v| v.2.is_some()));
        assert!(expected.iter().any(|v| v.3));
        let mut frames = 0;
        for (ordinal, (key, elements, norm, gamma)) in expected.iter().enumerate() {
            let mut offset = 0;
            while offset < *elements {
                let words = (elements - offset).min(CHUNK).min(3);
                let bytes = vec![0; words * 4];
                cursor.with_selected(key, offset, &bytes, |selected| {
                    assert_eq!(selected.elements, *elements);
                    assert_eq!(selected.key_bytes, key.len());
                    assert_eq!(selected.norm, *norm);
                    assert_eq!(selected.gamma, *gamma);
                    assert_eq!(selected.first, offset == 0);
                    assert_eq!(selected.last, offset + words == *elements);
                    Ok(())
                })?;
                offset += words;
                frames += 1;
                assert_eq!(cursor.counts.geometry, ordinal + 1);
                assert_eq!(cursor.counts.norm, ordinal + 1);
                assert_eq!(cursor.counts.gamma, ordinal + 1);
            }
        }
        assert_eq!(cursor.counts.comparisons, frames);
        assert_eq!(cursor.counts.geometry, count);
        assert!(matches!(cursor.select(&expected[0].0, 0, &[0; 4]), Err(Error::Binding)));
        cursor.finish()?;
        assert_eq!(cursor.finish(), Err(Error::Retired));
        assert_eq!(cursor.with_selected(&expected[0].0, 0, &[0; 4], |_| {
            panic!("finished feed must not invoke callback")
        }), Err(Error::Retired));
        assert_eq!(cursor.owner.shapes.as_ptr(), shapes);
        for ((key, shape), (key_ptr, shape_ptr)) in cursor.owner.shapes.iter().zip(keys) {
            assert_eq!((key.as_ptr(), shape.as_ptr()), (key_ptr, shape_ptr));
        }
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (count, 0));
        assert!(cursor.owner.snapshots.is_empty());
        assert!(cursor.owner.writer.is_none() && cursor.owner.raw_writer.is_none() && cursor.owner.scan.is_none());
        Ok(())
    }).unwrap();
    assert_eq!(attempt.owner.payload().unwrap() as *const Collection, payload);
    assert_eq!(attempt.owner.payload().unwrap().root.budget() as *const _, root);
    assert_eq!((attempt.owner.manifest().tensors.len(), attempt.owner.manifest().norms.len()),
        (tensor_count, norm_count));
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_drop_and_early_finish_before_progress_cannot_reopen() {
    for early_finish in [false, true] {
        let mut attempt = OrderedAttempt::new(bounded_test_collector());
        assert_eq!(attempt.run(0, 0, 1, |cursor| {
            assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
            if early_finish {
                assert_eq!(cursor.finish(), Err(Error::Binding));
                let key = cursor.owner.shapes[0].0.clone();
                assert_eq!(cursor.with_selected(&key, 0, &[0; 4], |_| {
                    panic!("early finish must not invoke callback")
                }), Err(Error::Retired));
                assert_eq!(cursor.finish(), Err(Error::Retired));
            }
            // Returning drops the cursor without ever advancing progress.
            Ok(())
        }), Err(Error::Binding));
        assert_cannot_reopen(&mut attempt);
    }
    let mut attempt = OrderedAttempt::new(bounded_test_collector());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        attempt.run(0, 0, 1, |_| panic!("drop cursor before progress"))
    })).is_err());
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_checked_geometry_and_norm_layout() {
    for (shape, norm, error) in [
        (vec![0], None, Error::Shape),
        (vec![usize::MAX, 2], None, Error::Bounds),
        (vec![2, 3], Some((2, 3, 0)), Error::Shape),
        (vec![2, 3], Some((1, 3, 1)), Error::Shape),
    ] {
        let mut owner = bounded_test_collector();
        owner.phase(0, 0, 1, |state, _, _| {
            let key = state.shapes[0].0.clone();
            state.shapes[0].1 = shape;
            state.requests.remove(&key);
            if let Some(norm) = norm { state.requests.insert(key, norm); }
            Ok(())
        }).unwrap();
        let mut attempt = OrderedAttempt::new(owner);
        assert_eq!(attempt.run(0, 0, 1, |cursor| {
            let key = cursor.owner.shapes[0].0.clone();
            assert!(matches!(cursor.select(&key, 0, &[]), Err(Error::Binding)));
            assert!(matches!(cursor.select(&key, 0, &[0; 3]), Err(Error::Binding)));
            assert!(matches!(cursor.select(&key, 0, &vec![0; CHUNK * 4 + 4]), Err(Error::Binding)));
            assert_eq!(cursor.counts.geometry, 0);
            assert_eq!(cursor.select(&key, 0, &[0; 4]).err(), Some(error));
            assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
            assert!(cursor.active.is_none());
            assert_eq!(cursor.with_selected(&key, 0, &[0; 4], |_| {
                panic!("backed layout failure must not invoke callback")
            }), Err(Error::Retired));
            Ok(())
        }), Err(Error::Binding));
        assert_cannot_reopen(&mut attempt);
    }
}

// Regeometry only inside a genuine collector's collecting phase. No alternate
// Collection, cursor factory, checkpoint binding, or publication is fabricated.
fn ordered_three_row_collector() -> SourceCollector<Collection> {
    let mut owner = bounded_test_collector();
    owner.phase(0, 0, 1, |state, _, _| {
        let key = state.shapes[0].0.clone();
        state.shapes[0].1 = vec![3, 2049];
        state.requests.insert(key, (3, 2049, 1));
        Ok(())
    }).unwrap();
    owner
}

#[test]
fn ordered_exact_frames_borrow_retry_intervals_reset_and_finish() {
    assert_eq!(CHUNK, 4096);
    let mut attempt = OrderedAttempt::new_exact(ordered_three_row_collector());
    attempt.run(0, 0, 1, |cursor| {
        let key = cursor.owner.shapes[0].0.clone();
        // Arbitrary supplied bytes: this callback contract does not validate
        // their numerical values or claim they belong to a checkpoint.
        let bytes: Vec<u8> = (0..6147u32).flat_map(|v| v.to_le_bytes()).collect();
        let mut calls = 0;
        assert_eq!(cursor.with_exact_selected(&key, 1, &bytes[..4], |_, _| {
            panic!("bad offset must precede geometry")
        }), Err(Error::Binding));
        assert_eq!(cursor.counts, Counts::default());
        assert_eq!(cursor.with_exact_selected(&key, 0, &bytes[..4], |_, _| {
            calls += 1;
            Ok(())
        }), Err(Error::Binding));
        assert_eq!(calls, 0);
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
        assert!(cursor.active.is_some());
        assert_eq!((cursor.counts.geometry, cursor.counts.norm, cursor.counts.gamma), (1, 1, 1));
        // Metadata-only entry point cannot switch an exact attempt back to
        // fragmented progress after the first header cached its geometry.
        assert_eq!(cursor.with_selected(&key, 0, &bytes[..4], |_| {
            panic!("exact discipline applies to every selection entry point")
        }), Err(Error::Binding));

        // Independent one-row/block interval oracle. Literal frame endpoints
        // and block endpoints do not use the selector's remaining/min formula.
        let blocks = [(0usize, 2049usize), (2049, 4098), (4098, 6147)];
        let mut segments = Vec::new();
        let mut rows = 0;
        let mut frame_words = Vec::new();
        for (offset, words, expected_segments) in [
            (0usize, 4096usize, vec![2049usize, 2047]),
            (4096, 2051, vec![2usize, 2049]),
        ] {
            let frame = &bytes[offset * 4..(offset + words) * 4];
            if offset != 0 {
                assert_eq!(cursor.with_exact_selected(&key, offset, &frame[..4], |_, _| {
                    panic!("short tail header must not reach callback")
                }), Err(Error::Binding));
                assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 4096));
                assert_eq!(cursor.with_exact_selected(&key, offset, &bytes[..4096 * 4], |_, _| {
                    panic!("full frame cannot overrun exact tail")
                }), Err(Error::Binding));
            }
            cursor.with_exact_selected(&key, offset, frame, |selected, supplied| {
                calls += 1;
                assert_eq!(supplied.as_ptr(), frame.as_ptr());
                assert_eq!(supplied, frame);
                assert_eq!(supplied.len(), words * 4);
                assert_eq!(selected.elements, 6147);
                assert_eq!(selected.columns, Some(2049));
                assert_eq!(selected.norm, Some((3, 2049, 1)));
                assert_eq!(selected.first, offset == 0);
                assert_eq!(selected.last, offset == 4096);
                let end = offset + supplied.len() / 4;
                let intersections: Vec<_> = blocks.iter().filter_map(|&(start, stop)| {
                    let lo = start.max(offset);
                    let hi = stop.min(end);
                    (hi > lo).then(|| hi - lo)
                }).collect();
                assert_eq!(intersections, expected_segments);
                rows += blocks.iter().filter(|&&(_, stop)| stop > offset && stop <= end).count();
                frame_words.push(supplied.len() / 4);
                segments.extend(intersections);
                Ok(())
            })?;
            assert_eq!((cursor.counts.geometry, cursor.counts.norm, cursor.counts.gamma), (1, 1, 1));
            assert_eq!((cursor.owner.cursor, cursor.owner.offset),
                if offset == 0 { (0, 4096) } else { (1, 0) });
        }
        assert_eq!(frame_words, [4096, 2051]);
        assert_eq!(segments, [2049, 2047, 2, 2049]);
        assert_eq!(segments.len(), 4);
        assert_eq!(rows, 3);
        assert_eq!(calls, 2);
        assert!(cursor.active.is_none()); // tensor completion resets cache

        // Finish the remaining genuine ordered directory. Progress authority
        // stays in Collection; this observer owns no shadow cursor or offset.
        while cursor.owner.cursor < cursor.owner.shapes.len() {
            let ordinal = cursor.owner.cursor;
            let (key, shape) = &cursor.owner.shapes[ordinal];
            let key = key.clone();
            let elements = shape.iter().product::<usize>();
            let offset = cursor.owner.offset;
            let words = CHUNK.min(elements - offset);
            let frame = vec![0; words * 4];
            cursor.with_exact_selected(&key, offset, &frame, |selected, supplied| {
                assert_eq!(selected.first, offset == 0);
                assert_eq!(selected.last, offset + words == elements);
                assert_eq!(supplied.as_ptr(), frame.as_ptr());
                assert_eq!(supplied, frame);
                Ok(())
            })?;
            assert_eq!(cursor.counts.geometry, ordinal + 1);
        }
        assert_eq!(cursor.owner.offset, 0);
        assert!(cursor.active.is_none());
        cursor.finish()?;
        assert_eq!(cursor.finish(), Err(Error::Retired));
        assert_eq!(cursor.with_exact_selected(&key, 0, &bytes[..4096 * 4], |_, _| {
            panic!("finished exact attempt must not invoke callback")
        }), Err(Error::Retired));
        assert!(cursor.owner.snapshots.is_empty());
        assert!(cursor.owner.writer.is_none() && cursor.owner.raw_writer.is_none() && cursor.owner.scan.is_none());
        Ok(())
    }).unwrap();
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_exact_separate_fragmented_attempt_accepts_one_word() {
    let mut attempt = OrderedAttempt::new(ordered_three_row_collector());
    assert_eq!(attempt.run(0, 0, 1, |cursor| {
        let key = cursor.owner.shapes[0].0.clone();
        let mut calls = 0;
        cursor.with_selected(&key, 0, &[0; 4], |selected| {
            calls += 1;
            assert_eq!(selected.elements, 6147);
            assert!(selected.first && !selected.last);
            Ok(())
        })?;
        assert_eq!(calls, 1);
        assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 1));
        assert_eq!(cursor.finish(), Err(Error::Binding));
        Ok(())
    }), Err(Error::Binding));
    assert_cannot_reopen(&mut attempt);
}

#[test]
fn ordered_exact_callback_error_and_caught_unwind_terminal_without_retry() {
    struct ExactCallbackUnwind;

    for panic in [false, true] {
        let mut attempt = OrderedAttempt::new_exact(ordered_three_row_collector());
        assert_eq!(attempt.run(0, 0, 1, |cursor| {
            let key = cursor.owner.shapes[0].0.clone();
            let frame = vec![0x5a; 4096 * 4];
            let mut calls = 0;
            if panic {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    cursor.with_exact_selected(&key, 0, &frame, |_, supplied| {
                        calls += 1;
                        assert_eq!(supplied.as_ptr(), frame.as_ptr());
                        assert_eq!(supplied, frame);
                        std::panic::panic_any(ExactCallbackUnwind);
                    })
                }));
                let payload = result.expect_err("exact callback must unwind");
                assert!(payload.downcast_ref::<ExactCallbackUnwind>().is_some(),
                    "callback assertion failures must not qualify as the intended unwind");
            } else {
                assert_eq!(cursor.with_exact_selected(&key, 0, &frame, |_, supplied| {
                    calls += 1;
                    assert_eq!(supplied.as_ptr(), frame.as_ptr());
                    assert_eq!(supplied, frame);
                    Err(Error::Shape)
                }), Err(Error::Shape));
            }
            assert_eq!(calls, 1);
            assert_eq!((cursor.owner.cursor, cursor.owner.offset), (0, 0));
            assert_eq!(cursor.with_exact_selected(&key, 0, &frame, |_, _| {
                calls += 1;
                Ok(())
            }), Err(Error::Retired));
            assert_eq!(cursor.with_selected(&key, 0, &frame, |_| {
                calls += 1;
                Ok(())
            }), Err(Error::Retired));
            assert_eq!(calls, 1);
            assert_eq!(cursor.finish(), Err(Error::Retired));
            Ok(())
        }), Err(Error::Binding));
        assert_cannot_reopen(&mut attempt);
    }
}
