//! Test-only strict macOS replay reader, not an admission or funding proof.
//!
//! Core authorizes remaining suffixes before resolving the descriptor. A global
//! two-attempt quota is insufficient: a short first half can consume both.
//! Instead each <=8192-byte piece admits exactly its initial absolute proposal.
//! No reopen, conversion, fallback, append, or direct ledger access. Caller
//! supplies debit policy and may observe successful piece completion.

use pllm_core::public_file::{FacadeError, IoAttempt, PublicFile};
use zeroize::{Zeroize, Zeroizing};

const MAX_PIECE: usize = 8_192;
const FRAME_BYTES: usize = super::CHUNK * std::mem::size_of::<f32>();

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Gate<E> {
    Bounds,
    Work(E),
    Short,
}

#[derive(Debug)]
pub(super) enum ReadError<E> {
    Bounds,
    Work(E),
    Short,
    Transport(FacadeError<Gate<E>>),
}

type Authorization<'a, E> = dyn FnMut(IoAttempt) -> Result<(), Gate<E>> + 'a;

/// Borrow reusable caller scratch and return only the complete prefix. Every
/// returned error wipes the entire array, including stale bytes outside the
/// requested prefix. No allocation or production custody claim. The caller
/// retains the Zeroizing owner (including unwind cleanup). Offset is bytes.
pub(super) fn read_frame<'a, E>(
    raw: &PublicFile,
    offset: u64,
    bytes: usize,
    frame: &'a mut Zeroizing<[u8; FRAME_BYTES]>,
    debit: &mut impl FnMut(IoAttempt) -> Result<(), E>,
    mut completed: impl FnMut(u64, usize),
) -> Result<&'a [u8], ReadError<E>> {
    read_frame_with(raw.size(), offset, bytes, frame, debit, |start, dst, authorize| {
        raw.read_authorized(start, dst, &mut |proposal| authorize(proposal))?;
        completed(start, dst.len());
        Ok(())
    })
}

fn piece_len(remaining: usize) -> usize {
    remaining.min(MAX_PIECE)
}

/// Shared by the retained-file path and deterministic callback-loop tests.
fn read_frame_with<'a, E>(
    size: u64,
    offset: u64,
    bytes: usize,
    frame: &'a mut Zeroizing<[u8; FRAME_BYTES]>,
    debit: &mut impl FnMut(IoAttempt) -> Result<(), E>,
    mut read: impl FnMut(
        u64, &mut [u8], &mut Authorization<'_, E>,
    ) -> Result<(), FacadeError<Gate<E>>>,
) -> Result<&'a [u8], ReadError<E>> {
    let result = (|| {
        let count = u64::try_from(bytes).map_err(|_| ReadError::Bounds)?;
        if bytes == 0 || bytes > FRAME_BYTES
            || offset.checked_add(count).is_none_or(|end| end > size)
        {
            return Err(ReadError::Bounds);
        }
        let mut done = 0;
        while done < bytes {
            let len = piece_len(bytes - done);
            // Whole-frame bounds above prove both additions and every piece bound.
            let start = offset + done as u64;
            fixed_piece(start, &mut frame[done..done + len], debit, &mut read)?;
            done += len;
        }
        Ok(())
    })();
    if let Err(error) = result {
        frame[..].zeroize();
        return Err(error);
    }
    Ok(&frame[..bytes])
}

fn fixed_piece<E>(
    start: u64,
    dst: &mut [u8],
    debit: &mut impl FnMut(IoAttempt) -> Result<(), E>,
    read: &mut impl FnMut(
        u64, &mut [u8], &mut Authorization<'_, E>,
    ) -> Result<(), FacadeError<Gate<E>>>,
) -> Result<(), ReadError<E>> {
    if dst.is_empty() || dst.len() > MAX_PIECE {
        return Err(ReadError::Bounds);
    }
    let expected = IoAttempt::Read { bytes: dst.len(), offset: start };
    let mut proposed = false;
    let result = read(start, dst, &mut |proposal| {
        // Check before debit, including when a short read changed offset/len.
        // Core then returns before borrowing/resolving a second descriptor.
        if proposed { return Err(Gate::Short); }
        proposed = true;
        if proposal != expected { return Err(Gate::Bounds); }
        debit(proposal).map_err(Gate::Work)
    });
    match result {
        Ok(()) if proposed => Ok(()),
        Ok(()) => Err(ReadError::Bounds),
        Err(FacadeError::Bounds | FacadeError::Authorization(Gate::Bounds)) =>
            Err(ReadError::Bounds),
        Err(FacadeError::Authorization(Gate::Work(error))) => Err(ReadError::Work(error)),
        Err(FacadeError::UnexpectedEof | FacadeError::Authorization(Gate::Short)) =>
            Err(ReadError::Short),
        Err(error) => Err(ReadError::Transport(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pllm_core::public_file::PublicFileWriter;
    use std::cell::Cell;

    /// Deterministic Core-shaped remaining-suffix loop. Simulated native-call
    /// count increments only AFTER authorization, separately from proposals.
    fn fake_read<E>(
        start: u64,
        dst: &mut [u8],
        authorize: &mut Authorization<'_, E>,
        native_calls: &Cell<usize>,
        first_transfer: usize,
    ) -> Result<(), FacadeError<Gate<E>>> {
        let mut done = 0;
        while done < dst.len() {
            authorize(IoAttempt::Read {
                bytes: dst.len() - done, offset: start + done as u64,
            }).map_err(FacadeError::Authorization)?;
            let call = native_calls.get();
            native_calls.set(call + 1);
            let n = if call == 0 { first_transfer.min(dst.len()) } else { dst.len() - done };
            if n == 0 { return Err(FacadeError::UnexpectedEof); }
            dst[done..done + n].fill(0x5a);
            done += n;
        }
        Ok(())
    }

    #[test]
    fn short_second_piece_wipes_completed_first_piece_without_extra_call() {
        let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
        let mut debits = Vec::new();
        let mut pieces = Vec::new();
        let mut proposals = Vec::new();
        let mut native_calls = 0;
        let result = read_frame_with(50_000, 123, FRAME_BYTES, &mut scratch, &mut |p| {
            debits.push(p);
            Ok::<_, ()>(())
        }, |start, dst, authorize| {
            pieces.push((start, dst.len()));
            let calls = Cell::new(0);
            let transfer = if pieces.len() == 1 { MAX_PIECE } else { 512 };
            let result = fake_read(start, dst, &mut |p| {
                proposals.push(p);
                authorize(p)
            }, &calls, transfer);
            native_calls += calls.get();
            result
        });
        assert!(matches!(result, Err(ReadError::Short)));
        assert!(scratch.iter().all(|&byte| byte == 0), "completed prefix wiped too");
        assert_eq!(pieces, [(123, MAX_PIECE), (8315, MAX_PIECE)]);
        assert_eq!(native_calls, 2, "no third simulated native call");
        assert_eq!(debits, [
            IoAttempt::Read { offset: 123, bytes: MAX_PIECE },
            IoAttempt::Read { offset: 8315, bytes: MAX_PIECE },
        ]);
        assert_eq!(proposals, [
            IoAttempt::Read { offset: 123, bytes: MAX_PIECE },
            IoAttempt::Read { offset: 8315, bytes: MAX_PIECE },
            IoAttempt::Read { offset: 8827, bytes: MAX_PIECE - 512 },
        ]);
    }

    #[test]
    fn short_first_piece_rejects_continuation_before_second_debit_or_native_call() {
        for transferred in [1, 4096, MAX_PIECE - 1] {
            let native_calls = Cell::new(0);
            let mut debits = Vec::new();
            let mut pieces = Vec::new();
            let mut proposals = Vec::new();
            let mut appended = Vec::new();
            let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
            let result = read_frame_with(50_000, 16_384, FRAME_BYTES, &mut scratch, &mut |p| {
                debits.push(p);
                Ok::<_, ()>(())
            }, |start, dst, authorize| {
                pieces.push((start, dst.len()));
                fake_read(start, dst, &mut |p| {
                    proposals.push(p);
                    authorize(p)
                }, &native_calls, transferred)
            });
            assert!(matches!(&result, Err(ReadError::Short)));
            if let Ok(frame) = result { appended.extend_from_slice(frame); }
            assert!(appended.is_empty(), "failed frame must not reach append");
            assert!(scratch.iter().all(|&byte| byte == 0), "full-frame wipe");
            assert_eq!(pieces, [(16_384, MAX_PIECE)], "no second piece");
            assert_eq!(native_calls.get(), 1, "no second simulated native call");
            assert_eq!(debits, [IoAttempt::Read { offset: 16_384, bytes: MAX_PIECE }]);
            assert_eq!(proposals, [
                IoAttempt::Read { offset: 16_384, bytes: MAX_PIECE },
                IoAttempt::Read {
                    offset: 16_384 + transferred as u64, bytes: MAX_PIECE - transferred,
                },
            ]);
        }
    }

    #[test]
    fn bounds_and_work_refusal_are_distinct_and_precede_native_call() {
        for (size, offset, bytes) in [
            (50_000, 0, 0), (50_000, 0, FRAME_BYTES + 1),
            (u64::MAX, u64::MAX, 1), (100, 99, 2),
        ] {
            let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
            let result = read_frame_with(size, offset, bytes, &mut scratch,
                &mut |_| -> Result<(), ()> { panic!("bounds reached debit") },
                |_, _, _| panic!("bounds reached piece"));
            assert!(matches!(result, Err(ReadError::Bounds)));
            assert!(scratch.iter().all(|&byte| byte == 0));
        }
        for refuse in [0, 1] {
            let native_calls = Cell::new(0);
            let mut debits = 0;
            let mut pieces = 0;
            let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
            let result = read_frame_with(50_000, 123, FRAME_BYTES, &mut scratch, &mut |_| {
                let index = debits;
                debits += 1;
                if index == refuse { Err("unfunded") } else { Ok(()) }
            }, |start, dst, authorize| {
                pieces += 1;
                fake_read(start, dst, authorize, &native_calls, MAX_PIECE)
            });
            assert!(matches!(result, Err(ReadError::Work("unfunded"))));
            assert!(scratch.iter().all(|&byte| byte == 0));
            assert_eq!(debits, refuse + 1);
            assert_eq!(pieces, refuse + 1);
            assert_eq!(native_calls.get(), refuse);
        }
    }

    #[test]
    fn mismatched_first_proposals_never_debit() {
        for proposal in [
            IoAttempt::Observe,
            IoAttempt::Read { offset: 124, bytes: 512 },
            IoAttempt::Read { offset: 123, bytes: 256 },
            IoAttempt::Write { logical_offset: 123, bytes: 512 },
        ] {
            let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
            let result = read_frame_with(1000, 123, 512, &mut scratch,
                &mut |_| -> Result<(), ()> { panic!("mismatch reached debit") },
                |_, _, authorize| authorize(proposal).map_err(FacadeError::Authorization));
            assert!(matches!(result, Err(ReadError::Bounds)));
            assert!(scratch.iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn eof_is_short_and_transport_is_not_retried() {
        let native_calls = Cell::new(0);
        let mut debits = 0;
        let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
        let result = read_frame_with(50_000, 123, FRAME_BYTES, &mut scratch, &mut |_| {
            debits += 1;
            Ok::<_, ()>(())
        }, |start, dst, authorize| fake_read(start, dst, authorize, &native_calls, 0));
        assert!(matches!(result, Err(ReadError::Short)));
        assert!(scratch.iter().all(|&byte| byte == 0));
        assert_eq!((debits, native_calls.get()), (1, 1));

        let mut pieces = 0;
        scratch.fill(0xa5);
        let result = read_frame_with(50_000, 123, FRAME_BYTES, &mut scratch,
            &mut |_| Ok::<_, ()>(()), |start, dst, authorize| {
                pieces += 1;
                authorize(IoAttempt::Read { bytes: dst.len(), offset: start })
                    .map_err(FacadeError::Authorization)?;
                Err(FacadeError::Backend)
            });
        assert!(matches!(result, Err(ReadError::Transport(FacadeError::Backend))));
        assert!(scratch.iter().all(|&byte| byte == 0));
        assert_eq!(pieces, 1);
    }

    #[test]
    fn retained_ordinary_public_file_reads_exact_absolute_bounded_pieces() {
        let content: Vec<u8> = (0..50_000).map(|i| (i % 251) as u8).collect();
        let mut writer = PublicFileWriter::new_computed(content.len() as u64).unwrap();
        for chunk in content.chunks(FRAME_BYTES) { writer.write_typed(chunk).unwrap(); }
        let raw: PublicFile = writer.finish_typed().unwrap();
        let backing = raw.backing().unwrap();
        let digest = raw.digest();
        let mut scratch = Zeroizing::new([0xa5; FRAME_BYTES]);
        for (offset, bytes, lengths) in [
            (16_384, FRAME_BYTES, vec![8192, 8192]),
            (123, 3584, vec![3584]),
            (37, 512, vec![512]),
        ] {
            let mut proposals = Vec::new();
            let frame = read_frame(&raw, offset, bytes, &mut scratch, &mut |p| {
                proposals.push(p);
                Ok::<_, ()>(())
            }, |_, _| {}).unwrap();
            assert_eq!(&frame[..], &content[offset as usize..offset as usize + bytes]);
            let mut start = offset;
            let expected: Vec<_> = lengths.into_iter().map(|bytes| {
                let p = IoAttempt::Read { offset: start, bytes };
                start += bytes as u64;
                p
            }).collect();
            assert_eq!(proposals, expected);
            assert_eq!(raw.backing().unwrap(), backing);
            assert_eq!(raw.digest(), digest);
        }
    }

    #[test]
    fn checked_geometry_projection_not_a_source_oracle_or_funding_claim() {
        // Supplied cadence only; do not re-derive or duplicate source geometry.
        let mut bytes = 0u64;
        let mut attempts = 0u64;
        let mut valid_frames = 0u64;
        for (frames, len) in [(120_596u64, FRAME_BYTES), (73, 3584), (48, 512)] {
            valid_frames = valid_frames.checked_add(frames).unwrap();
            let mut remaining = len;
            let mut per_frame = 0u64;
            while remaining != 0 {
                let piece = piece_len(remaining);
                assert!(piece > 0 && piece <= MAX_PIECE);
                remaining = remaining.checked_sub(piece).unwrap();
                per_frame = per_frame.checked_add(1).unwrap();
            }
            bytes = bytes.checked_add(frames.checked_mul(len as u64).unwrap()).unwrap();
            attempts = attempts.checked_add(frames.checked_mul(per_frame).unwrap()).unwrap();
        }
        assert_eq!(bytes, 1_976_131_072);
        assert_eq!(valid_frames, 120_717);
        assert_eq!(attempts, 241_313);
        // Hypothetical bytes+attempt arithmetic only, not an installed tariff.
        assert_eq!(bytes.checked_add(attempts), Some(1_976_372_385));
        assert_eq!(u64::MAX.checked_add(attempts), None);
    }
}
