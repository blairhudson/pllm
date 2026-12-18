//! Local synthetic probe. The Python binding returns only byte and timing
//! counters; the trusted dealer, holder seeds, and output shares stay native.
use crate::invalid;
use pllm_garble::{
    shared_rescale_reference::{Context, Error},
    shared_wide_product::preprocessing::{issue_batch, Mode, MAX_LANES},
};
use pyo3::prelude::*;
use serde_json::{json, Value};
use std::time::Instant;
use zeroize::Zeroizing;

fn arm(
    context: Context,
    bits: u8,
    mode: Mode,
    inputs: &[Zeroizing<Vec<[u64; 2]>>; 2],
    oracle: &[u64],
) -> Result<Value, Error> {
    let start = Instant::now();
    let packets = issue_batch(context, bits, oracle.len(), mode)?;
    let issuance_ns = start.elapsed().as_nanos() as u64;
    let holders = packets.each_ref().map(|p| {
        let encoded = p.encoded_bytes();
        let header = p.header_bytes();
        let seed = p.seed_bytes();
        let correction = p.correction_bytes();
        json!({
            "encoded_bytes": encoded,
            "header_bytes": header,
            "seed_bytes": seed,
            "correction_bytes": correction,
            "unseeded_triple_bytes": encoded - header - seed - correction,
        })
    });

    let [left, right] = packets;
    let start = Instant::now();
    let left = left.expand()?;
    let left_ns = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let right = right.expand()?;
    let right_ns = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let (left, lmsg) = left.open(&inputs[0])?;
    let (right, rmsg) = right.open(&inputs[1])?;
    let left = left.finish(&rmsg)?;
    let right = right.finish(&lmsg)?;
    let online_ns = start.elapsed().as_nanos() as u64;
    let mask = u64::MAX >> (64 - bits);
    let exact_products = left
        .iter()
        .zip(right.iter())
        .zip(oracle)
        .filter(|((l, r), expected)| (l.wrapping_add(**r) & mask) == **expected)
        .count();
    Ok(json!({
        "holders": holders,
        "dealer_issue_ns": issuance_ns,
        "holder_expand_ns": [left_ns, right_ns],
        "online_product_ns": online_ns,
        "exact_products": exact_products,
    }))
}

fn benchmark(bits: u8, lanes: usize, seeded_first: bool) -> Result<Value, Error> {
    if !(1..=64).contains(&bits) {
        return Err(Error::Domain);
    }
    if !(1..=MAX_LANES).contains(&lanes) {
        return Err(Error::Resource);
    }
    let mask = u64::MAX >> (64 - bits);
    let mut inputs = [(); 2].map(|_| Zeroizing::new(Vec::with_capacity(lanes)));
    let mut oracle = Vec::with_capacity(lanes);
    let mut wrapping_products = 0;
    for i in 0..lanes {
        let values = match i % 6 {
            0 => [mask, mask],
            1 => [0, mask],
            2 => [1u64 << (bits - 1), 2 & mask],
            3 => [1, mask],
            4 => [(i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask, mask],
            _ => [mask / 3, mask / 2],
        };
        let exact = u128::from(values[0]) * u128::from(values[1]);
        wrapping_products += usize::from(exact > u128::from(mask));
        oracle.push((exact & u128::from(mask)) as u64);

        let mut randomness = Zeroizing::new([0; 16]);
        getrandom::fill(&mut *randomness).map_err(|_| Error::Randomness)?;
        let share = [0, 8].map(|start| {
            u64::from_le_bytes(randomness[start..start + 8].try_into().unwrap()) & mask
        });
        inputs[0].push(share);
        inputs[1].push([
            values[0].wrapping_sub(share[0]) & mask,
            values[1].wrapping_sub(share[1]) & mask,
        ]);
    }
    let context = Context {
        plan: [0; 32],
        session: [0; 32],
        operation: [0; 32],
        first_tensor_index: 0,
    };
    let run = |mode| arm(context, bits, mode, &inputs, &oracle);
    let (unseeded, seeded) = if seeded_first {
        let seeded = run(Mode::Seeded)?;
        (run(Mode::Unseeded)?, seeded)
    } else {
        (run(Mode::Unseeded)?, run(Mode::Seeded)?)
    };
    Ok(json!({
        "ring_bits": bits,
        "lanes": lanes,
        "wrapping_products": wrapping_products,
        "unseeded": unseeded,
        "seeded": seeded,
    }))
}

#[pyfunction]
fn seeded_product_sample(
    py: Python<'_>,
    ring_bits: u8,
    lanes: usize,
    seeded_first: bool,
) -> PyResult<String> {
    py.detach(|| benchmark(ring_bits, lanes, seeded_first))
        .map(|record| record.to_string())
        .map_err(|err| invalid(format!("shared product preprocessing: {err:?}")))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(seeded_product_sample, module)?)
}
