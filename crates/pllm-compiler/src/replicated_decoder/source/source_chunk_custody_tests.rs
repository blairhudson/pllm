//! Inactive custody candidate. Only the native chunk and one temporary random
//! buffer are admitted here; no work, scheduling or transport claim follows.

use super::{source_chunk_with_random, SourceChunk, MAX_PROGRAM_BYTES};
use pllm_garble::shared_allocation::{
    Error as NativeError, ExternalCharge, OwnedBudget, OwnedCharged, OwnedExternalCharge,
};
use std::mem::size_of;
use zeroize::Zeroizing;

// No extraction, mutable access, replacement or independently owned shares.
struct ChargedChunk(OwnedCharged<SourceChunk>);

impl ChargedChunk {
    fn key(&self) -> &str { &self.0.payload().key }
    fn offset(&self) -> usize { self.0.payload().offset }
    fn shares(&self) -> [&[u8]; 3] {
        std::array::from_fn(|party| self.0.payload().shares[party].as_slice())
    }
}

#[derive(Debug)]
enum CustodyError {
    Bounds,
    Admission(NativeError),
    KeyAllocation,
    Build(String),
}

fn build_charged_chunk(
    root: &OwnedBudget,
    key: &str,
    offset: usize,
    values: &[i64],
    fill: impl FnOnce(&mut [u8]) -> Result<(), ()>,
) -> Result<ChargedChunk, CustodyError> {
    offset.checked_add(values.len()).ok_or(CustodyError::Bounds)?;
    let lanes = values.len().checked_mul(16).filter(|n| *n <= MAX_PROGRAM_BYTES)
        .ok_or(CustodyError::Bounds)?;
    let backing = lanes.checked_mul(3).and_then(|n| n.checked_add(key.len()))
        .ok_or(CustodyError::Bounds)?;
    let scratch_bytes = lanes.checked_add(size_of::<Zeroizing<Vec<u8>>>())
        .ok_or(CustodyError::Bounds)?;

    let output = root.charge_external(backing).map_err(CustodyError::Admission)?;
    let scratch = root.budget().charge_external(scratch_bytes).map_err(CustodyError::Admission)?;
    let mut build_error = None;
    // try_build adds the inline chunk/wrapper increment before calling this
    // factory. The guards themselves include their respective metadata.
    let result = output.try_build(|budget| {
        debug_assert!(scratch.is_for(budget));
        let build = || {
            let mut owned_key = String::new();
            owned_key.try_reserve_exact(key.len()).map_err(|_| CustodyError::KeyAllocation)?;
            if owned_key.capacity() != key.len() {
                return Err(CustodyError::KeyAllocation);
            }
            owned_key.push_str(key);
            source_chunk_with_random(owned_key, offset, values, lanes, fill).map_err(CustodyError::Build)
        };
        build().map_err(|error| {
            build_error = Some(error);
            NativeError::Resource
        })
    });
    // Helper-owned Zeroizing scratch has already retired, even on failure.
    // On unwind it drops before try_build's output guard and this scratch guard.
    drop(scratch);
    result.map(ChargedChunk).map_err(|error| build_error.unwrap_or(CustodyError::Admission(error)))
}

fn fill_pattern(bytes: &mut [u8]) -> Result<(), ()> {
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(43).wrapping_add(11);
    }
    Ok(())
}

fn assert_reconstructed(chunk: &ChargedChunk, expected: &[i64]) {
    let shares = chunk.shares();
    for share in shares {
        assert_eq!(share.len(), 16 * expected.len());
    }
    for (i, &value) in expected.iter().enumerate() {
        let words: [(u64, u64); 3] = std::array::from_fn(|party| {
            let lane = &shares[party][i * 16..][..16];
            (u64::from_le_bytes(lane[..8].try_into().unwrap()),
                u64::from_le_bytes(lane[8..].try_into().unwrap()))
        });
        for party in 0..3 {
            assert_eq!(words[party].1, words[(party + 1) % 3].0);
        }
        let sum = words.iter().fold(0_u64, |sum, &(word, _)| sum.wrapping_add(word));
        assert_eq!(sum as i64, value);
    }
}

#[test]
fn charged_source_chunk_exact_peak_and_one_short_before_random() {
    let key = "γ/weight";
    let values = [i64::MIN, -1, i64::MAX];
    let baseline = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let backing = key.len() + values.len() * 48;
    let held_output = backing + size_of::<OwnedCharged<SourceChunk>>();
    let held_scratch = values.len() * 16 + size_of::<Zeroizing<Vec<u8>>>() + size_of::<ExternalCharge<'_>>();
    let peak = baseline + held_output + held_scratch;
    let root = OwnedBudget::new(peak).unwrap();
    let chunk = build_charged_chunk(&root, key, 5, &values, |random| {
        assert_eq!(random.len(), values.len() * 16);
        assert_eq!(root.budget().used_bytes(), peak);
        fill_pattern(random)
    }).unwrap();
    assert_eq!(chunk.key(), key);
    assert_eq!(chunk.offset(), 5);
    assert_reconstructed(&chunk, &values);
    assert_eq!(chunk.0.charged_bytes(), held_output);
    assert_eq!(root.budget().used_bytes(), baseline + held_output);
    drop(chunk);
    assert_eq!(root.budget().used_bytes(), baseline);

    // First short at native inline growth, then short at scratch admission.
    let scratch_gate = baseline + backing + size_of::<OwnedExternalCharge>() + held_scratch;
    assert!(scratch_gate < peak);
    for limit in [peak - 1, scratch_gate - 1] {
        let root = OwnedBudget::new(limit).unwrap();
        let result = build_charged_chunk(&root, key, 5, &values, |_| panic!("RNG before admission"));
        assert!(matches!(result, Err(CustodyError::Admission(NativeError::Resource))));
        assert_eq!(root.budget().used_bytes(), baseline);
    }
    let result = build_charged_chunk(&root, key, usize::MAX, &values, |_| panic!("RNG before bounds"));
    assert!(matches!(result, Err(CustodyError::Bounds)));
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn charged_source_chunks_survive_input_and_root_and_retire_independently() {
    let root = OwnedBudget::new(4096).unwrap();
    let baseline = root.budget().used_bytes();
    let (first, second) = {
        let key = String::from("owned producer key");
        let input = vec![1, -2, 3];
        let first = build_charged_chunk(&root, &key, 4, &input[..1], fill_pattern).unwrap();
        assert_eq!(root.budget().used_bytes(), baseline + first.0.charged_bytes());
        let second = build_charged_chunk(&root, &key, 5, &input[1..], fill_pattern).unwrap();
        (first, second)
    };
    assert!(std::ptr::eq(first.0.budget(), second.0.budget()));
    let held = first.0.charged_bytes() + second.0.charged_bytes();
    assert_eq!(root.budget().used_bytes(), baseline + held);
    drop(root);
    let without_handle = baseline - size_of::<OwnedBudget>();
    assert_eq!(second.0.budget().used_bytes(), without_handle + held);
    assert_eq!(first.key(), "owned producer key");
    assert_reconstructed(&first, &[1]);
    drop(first);
    assert_eq!(second.0.budget().used_bytes(), without_handle + second.0.charged_bytes());
    assert_eq!(second.key(), "owned producer key");
    assert_eq!(second.offset(), 5);
    assert_reconstructed(&second, &[-2, 3]);
}

#[test]
fn charged_source_chunk_random_refusal_restores_both_guards() {
    let root = OwnedBudget::new(4096).unwrap();
    let baseline = root.budget().used_bytes();
    let key = "weight";
    let peak = baseline + key.len() + 48 + size_of::<OwnedCharged<SourceChunk>>()
        + 16 + size_of::<Zeroizing<Vec<u8>>>() + size_of::<ExternalCharge<'_>>();
    let result = build_charged_chunk(&root, key, 0, &[9], |random| {
        assert_eq!(root.budget().used_bytes(), peak);
        random.fill(0xAD); // Simulate a partial/failed draw into admitted scratch.
        Err(())
    });
    assert!(matches!(result, Err(CustodyError::Build(error)) if error == "replicated OS randomness failed"));
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn charged_source_chunk_zero_items_is_constructor_only() {
    let root = OwnedBudget::new(4096).unwrap();
    let baseline = root.budget().used_bytes();
    let key = "weight";
    let held_output = key.len() + size_of::<OwnedCharged<SourceChunk>>();
    let held_scratch = size_of::<Zeroizing<Vec<u8>>>() + size_of::<ExternalCharge<'_>>();
    let mut filled = false;
    // Empty input is accepted by the constructor; this says nothing about issuance.
    let chunk = build_charged_chunk(&root, key, 5, &[], |random| {
        assert!(random.is_empty());
        assert_eq!(root.budget().used_bytes(), baseline + held_output + held_scratch);
        filled = true;
        Ok(())
    }).unwrap();
    assert!(filled);
    assert_eq!(chunk.key(), key);
    assert_eq!(chunk.offset(), 5);
    assert!(chunk.shares().iter().all(|share| share.is_empty()));
    assert_eq!(chunk.0.charged_bytes(), held_output);
    assert_eq!(root.budget().used_bytes(), baseline + held_output);
    drop(chunk);
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn charged_source_chunk_fill_panic_after_write_restores_baseline() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let root = OwnedBudget::new(4096).unwrap();
    let baseline = root.budget().used_bytes();
    let key = "weight";
    let peak = baseline + key.len() + 48 + size_of::<OwnedCharged<SourceChunk>>()
        + 16 + size_of::<Zeroizing<Vec<u8>>>() + size_of::<ExternalCharge<'_>>();
    let result = catch_unwind(AssertUnwindSafe(|| {
        build_charged_chunk(&root, key, 0, &[9], |random| {
            assert_eq!(root.budget().used_bytes(), peak);
            random[0] = 0xAD;
            panic!("injected fill panic after write");
        })
    }));
    assert_eq!(root.budget().used_bytes(), baseline);
    let payload = result.err().expect("fill did not unwind");
    assert_eq!(payload.downcast_ref::<&str>().copied(), Some("injected fill panic after write"));
}
