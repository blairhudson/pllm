//! Ciphertext-only external product for the public pinned CGGI fixture.

use std::io::{self, Read, Write};
use std::mem::{self, size_of};

use pllm_core::coefficient_layout::CoefficientRing;
use pllm_core::coefficient_ntt::{Error as NttError, NegacyclicNtt};

mod rotation;

const DEGREE: usize = 2048;
const MODULUS: u64 = 18_014_398_509_404_161;
const ROOT: u64 = 1_825_344_359_057_201;
const COMPONENTS: usize = 2;
const ROWS: usize = 4;
const CIPHERTEXT_WORDS: usize = COMPONENTS * DEGREE;
const INPUT_WORDS: usize = (1 + ROWS) * CIPHERTEXT_WORDS;
const OUTPUT_BYTES: usize = CIPHERTEXT_WORDS * size_of::<u64>();
const GADGET_BITS: usize = 18;
const GADGET_BASE: i64 = 1 << GADGET_BITS;
const HALF_BASE: i64 = GADGET_BASE / 2;
const EXCESS: i64 = HALF_BASE * (1 + GADGET_BASE + GADGET_BASE * GADGET_BASE);

fn read_input(reader: &mut impl Read) -> io::Result<Vec<u64>> {
    let mut input = Vec::with_capacity(INPUT_WORDS);
    let mut bytes = [0; size_of::<u64>()];
    for _ in 0..INPUT_WORDS {
        reader.read_exact(&mut bytes)?;
        let word = u64::from_le_bytes(bytes);
        if word >= MODULUS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "noncanonical input coefficient",
            ));
        }
        input.push(word);
    }
    match reader.read_exact(&mut bytes[..1]) {
        Ok(()) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing input data",
        )),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(input),
        Err(error) => Err(error),
    }
}

fn decompose(poly: &[u64], high: bool, digit: &mut [u64]) {
    for (&word, slot) in poly.iter().zip(digit) {
        // Match the pinned centering predicate, including x = floor(Q/2).
        let centered = if word < MODULUS / 2 {
            word as i64
        } else {
            word as i64 - MODULUS as i64
        };
        let biased = centered + EXCESS;
        let window = if high {
            biased >> (2 * GADGET_BITS) // Keep the carry beyond the top window.
        } else {
            (biased >> GADGET_BITS) & (GADGET_BASE - 1)
        };
        let signed = window - HALF_BASE;
        *slot = if signed < 0 {
            (signed + MODULUS as i64) as u64
        } else {
            signed as u64
        };
    }
}

fn external_product(
    ntt: &NegacyclicNtt,
    input: &[u64],
) -> Result<[Vec<u64>; COMPONENTS], NttError> {
    let (accumulator, key_rows) = input.split_at(CIPHERTEXT_WORDS);
    let mut digit = vec![0; DEGREE];
    let mut digit_spectrum = vec![0; DEGREE];
    let mut row_spectrum = vec![0; DEGREE];
    let mut product = vec![0; DEGREE];
    let mut sums: [Vec<u64>; COMPONENTS] = std::array::from_fn(|_| vec![0; DEGREE]);
    for (index, row) in key_rows.chunks_exact(CIPHERTEXT_WORDS).enumerate() {
        let offset = index % COMPONENTS * DEGREE;
        decompose(
            &accumulator[offset..offset + DEGREE],
            index >= COMPONENTS,
            &mut digit,
        );
        ntt.forward_into(&digit, &mut digit_spectrum)?;
        for (key, sum) in row.chunks_exact(DEGREE).zip(&mut sums) {
            accumulate(
                ntt,
                key,
                &digit_spectrum,
                sum,
                &mut row_spectrum,
                &mut product,
            )?;
        }
    }
    // Reuse coefficient buffers for output. Both inverses must finish before
    // coefficients cross the stdout boundary.
    ntt.inverse_into(&sums[0], &mut digit)?;
    ntt.inverse_into(&sums[1], &mut product)?;
    Ok([digit, product])
}

fn accumulate(
    ntt: &NegacyclicNtt,
    key: &[u64],
    digit: &[u64],
    sum: &mut Vec<u64>,
    spectrum: &mut Vec<u64>,
    product: &mut [u64],
) -> Result<(), NttError> {
    ntt.forward_into(key, spectrum)?;
    ntt.pointwise_mul_into(digit, spectrum, product)?;
    ntt.pointwise_add_into(sum, product, spectrum)?;
    mem::swap(sum, spectrum);
    Ok(())
}

fn ntt() -> io::Result<NegacyclicNtt> {
    let ring = CoefficientRing::new(DEGREE, MODULUS)
        .map_err(|error| io::Error::other(format!("CGGI ring: {error:?}")))?;
    NegacyclicNtt::new(ring, ROOT)
        .map_err(|error| io::Error::other(format!("CGGI NTT setup: {error:?}")))
}

fn main() -> io::Result<()> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if let [flag, path] = arguments.as_slice() {
        if flag == "--rotation-test" {
            return rotation::run(path.as_ref());
        }
        if flag == "--first-floor-test" {
            return rotation::first_floor(path.as_ref(), false);
        }
        if flag == "--dense-first-floor-test" {
            return rotation::first_floor(path.as_ref(), true);
        }
        if flag == "--opaque-branch-test" {
            return rotation::opaque_branch(path.as_ref(), false, 0);
        }
        if flag == "--opaque-two-sign-test" {
            return rotation::opaque_branch(path.as_ref(), true, 0);
        }
        if flag == "--opaque-rotation-batch-test" {
            return rotation::opaque_branch(path.as_ref(), true, 32);
        }
        if flag == "--opaque-full-rotation-batch-test" {
            return rotation::opaque_branch(path.as_ref(), true, 1305);
        }
    }
    if !arguments.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unexpected arguments",
        ));
    }
    let input = read_input(&mut io::stdin().lock())?;
    let ntt = ntt()?;
    let result = external_product(&ntt, &input)
        .map_err(|error| io::Error::other(format!("CGGI external product: {error:?}")))?;
    drop(input);
    let mut encoded = Vec::with_capacity(OUTPUT_BYTES);
    for &word in result.iter().flatten() {
        encoded.extend_from_slice(&word.to_le_bytes());
    }
    let mut output = io::stdout().lock();
    output.write_all(&encoded)?;
    output.flush()
}
