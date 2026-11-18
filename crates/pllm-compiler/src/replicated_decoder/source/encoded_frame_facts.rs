//! Dormant, test-only observations of supplied encoded bytes, not file facts.
//! No source authentication, storage authority, funding or quote claim. The
//! caller supplies i64 little-endian words, as emitted by the existing scan;
//! this leaf neither encodes nor numerically validates them. Alignment cannot
//! prove byte order. Hash exactly the supplied slices, in append order.

use sha2::{Digest, Sha256};

const WORD_BYTES: usize = std::mem::size_of::<i64>();
// Same encoded-frame capacity as compact_publisher_scan::ENCODED_BYTES.
const FRAME_BYTES: usize = super::CHUNK * WORD_BYTES;

#[derive(Debug, PartialEq, Eq)]
enum Failure {
    Bounds,
    Closed,
    Incomplete,
}

// Neither accumulator nor finished observations can be cloned. No constructor
// accepts a claimed digest or claimed observed length.
struct EncodedFrameFacts {
    expected_bytes: usize,
    actual_bytes: usize,
    hash: Option<Sha256>,
}

struct Observed {
    byte_len: usize,
    digest: [u8; 32],
}

impl EncodedFrameFacts {
    fn new(expected_words: usize) -> Result<Self, Failure> {
        let expected_bytes = expected_words.checked_mul(WORD_BYTES).ok_or(Failure::Bounds)?;
        if expected_bytes == 0 {
            return Err(Failure::Bounds);
        }
        // SHA-256 requires fewer than 2^64 message bits. Check conversion and
        // bit length locally, without assuming usize has any particular width.
        u64::try_from(expected_bytes).ok()
            .and_then(|bytes| bytes.checked_mul(8))
            .ok_or(Failure::Bounds)?;
        Ok(Self { expected_bytes, actual_bytes: 0, hash: Some(Sha256::new()) })
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        // Taking first makes every refusal terminal, including malformed input
        // after an otherwise complete stream. Never expose a prefix digest.
        let mut hash = self.hash.take().ok_or(Failure::Closed)?;
        if bytes.is_empty() || bytes.len() % WORD_BYTES != 0 || bytes.len() > FRAME_BYTES {
            return Err(Failure::Bounds);
        }
        let actual_bytes = self.actual_bytes.checked_add(bytes.len()).ok_or(Failure::Bounds)?;
        if actual_bytes > self.expected_bytes {
            return Err(Failure::Bounds);
        }
        hash.update(bytes);
        self.actual_bytes = actual_bytes;
        self.hash = Some(hash);
        Ok(())
    }

    fn finish(self) -> Result<Observed, Failure> {
        let hash = self.hash.ok_or(Failure::Closed)?;
        if self.actual_bytes != self.expected_bytes {
            return Err(Failure::Incomplete);
        }
        Ok(Observed { byte_len: self.actual_bytes, digest: hash.finalize().into() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[i64]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn observe(frames: &[&[u8]]) -> Observed {
        let expected_bytes: usize = frames.iter().map(|frame| frame.len()).sum();
        let mut facts = EncodedFrameFacts::new(expected_bytes / WORD_BYTES).unwrap();
        for frame in frames {
            facts.append(frame).unwrap();
        }
        facts.finish().unwrap()
    }

    #[test]
    fn exact_lengths_full_frames_and_unpadded_tails_match_direct_hash() {
        assert_eq!(WORD_BYTES, 8);
        for counts in [vec![1], vec![super::super::CHUNK], vec![1, super::super::CHUNK, 5]] {
            let words: usize = counts.iter().sum();
            let encoded = bytes(&(0..words).map(|i| [i64::MIN, -7, 0, 9, i64::MAX][i % 5])
                .collect::<Vec<_>>());
            let mut backing = vec![0xa5; FRAME_BYTES];
            let mut facts = EncodedFrameFacts::new(words).unwrap();
            let mut offset = 0;
            for count in counts {
                let len = count * WORD_BYTES;
                backing[..len].copy_from_slice(&encoded[offset..offset + len]);
                facts.append(&backing[..len]).unwrap();
                offset += len;
            }
            let observed = facts.finish().unwrap();
            assert_eq!(observed.byte_len, encoded.len());
            assert_eq!(observed.digest, <[u8; 32]>::from(Sha256::digest(&encoded)));
        }
    }

    #[test]
    fn order_word_mutation_and_little_endian_bytes_are_observed_exactly() {
        let first = bytes(&[0x0102030405060708, -3]);
        let tail = bytes(&[17]);
        let forward = observe(&[&first, &tail]);
        let joined = [first.as_slice(), tail.as_slice()].concat();
        assert_eq!(forward.digest, <[u8; 32]>::from(Sha256::digest(&joined)));
        assert_eq!(forward.digest, observe(&[&joined]).digest);
        assert_ne!(forward.digest, observe(&[&tail, &first]).digest);
        let mutated = bytes(&[18]);
        assert_ne!(forward.digest, observe(&[&first, &mutated]).digest);
        let big_endian = 0x0102030405060708i64.to_be_bytes();
        assert_ne!(observe(&[&first[..WORD_BYTES]]).digest, observe(&[&big_endian]).digest);
    }

    fn assert_terminal(facts: &mut EncodedFrameFacts) {
        assert_eq!(facts.append(&[0; WORD_BYTES]), Err(Failure::Closed));
    }

    #[test]
    fn frame_cap_rejects_single_frame_that_fits_total_but_accepts_split() {
        let words = super::super::CHUNK + 1;
        let encoded = bytes(&vec![-7; words]);
        let mut oversized = EncodedFrameFacts::new(words).unwrap();
        assert_eq!(encoded.len(), FRAME_BYTES + WORD_BYTES);
        assert_eq!(oversized.append(&encoded), Err(Failure::Bounds));
        assert_terminal(&mut oversized);
        assert!(matches!(oversized.finish(), Err(Failure::Closed)));

        let observed = observe(&[&encoded[..FRAME_BYTES], &encoded[FRAME_BYTES..]]);
        assert_eq!(observed.byte_len, encoded.len());
        assert_eq!(observed.digest, <[u8; 32]>::from(Sha256::digest(&encoded)));
    }

    #[test]
    fn empty_unaligned_and_oversized_frames_close_even_after_exact_count() {
        for bad_len in [0, 1, 7, 9, FRAME_BYTES + WORD_BYTES] {
            for complete in [false, true] {
                let mut facts = EncodedFrameFacts::new(1).unwrap();
                if complete {
                    facts.append(&[0; WORD_BYTES]).unwrap();
                }
                assert_eq!(facts.append(&vec![0; bad_len]), Err(Failure::Bounds));
                assert_terminal(&mut facts);
                assert!(matches!(facts.finish(), Err(Failure::Closed)));
            }
        }
    }

    #[test]
    fn cumulative_overlong_stream_is_terminal_and_short_stream_cannot_finish() {
        let mut facts = EncodedFrameFacts::new(2).unwrap();
        facts.append(&[0; WORD_BYTES]).unwrap();
        assert_eq!(facts.append(&[0; 2 * WORD_BYTES]), Err(Failure::Bounds));
        assert_terminal(&mut facts);
        assert!(matches!(facts.finish(), Err(Failure::Closed)));
        for supplied_words in [0, 1] {
            let mut facts = EncodedFrameFacts::new(2).unwrap();
            if supplied_words != 0 {
                facts.append(&[0; WORD_BYTES]).unwrap();
            }
            assert!(matches!(facts.finish(), Err(Failure::Incomplete)));
        }
        let mut complete = EncodedFrameFacts::new(1).unwrap();
        complete.append(&[0; WORD_BYTES]).unwrap();
        assert_eq!(complete.append(&[0; WORD_BYTES]), Err(Failure::Bounds));
        assert!(matches!(complete.finish(), Err(Failure::Closed)));
    }

    #[test]
    fn expected_length_checks_native_multiplication_and_sha_bit_bounds_logically() {
        // Constructor-only arithmetic checks: no message allocation or hashing
        // at these sizes. A whole i64 word contributes 64 message bits.
        const MAX_SHA_WORDS: u64 = (1u64 << 58) - 1;
        assert!(matches!(EncodedFrameFacts::new(0), Err(Failure::Bounds)));
        assert!(matches!(EncodedFrameFacts::new(usize::MAX / WORD_BYTES + 1), Err(Failure::Bounds)));
        let native_max_words = usize::MAX / WORD_BYTES;
        assert_eq!(EncodedFrameFacts::new(native_max_words).is_ok(),
            u64::try_from(native_max_words).is_ok_and(|words| words <= MAX_SHA_WORDS));
        for words in [MAX_SHA_WORDS - 1, MAX_SHA_WORDS, MAX_SHA_WORDS + 1] {
            // Narrow targets cannot express the SHA boundary; wider targets
            // must still pass native byte multiplication before SHA checks.
            if let Ok(native_words) = usize::try_from(words) {
                assert_eq!(EncodedFrameFacts::new(native_words).is_ok(),
                    native_words.checked_mul(WORD_BYTES).is_some() && words <= MAX_SHA_WORDS);
            } else {
                assert!(u128::from(words) > u128::try_from(usize::MAX).unwrap());
            }
        }
    }
}
