//! Fixed geometry, public fixture only; stdout is a private test transcript.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::{accumulate, decompose, ntt, COMPONENTS, DEGREE, MODULUS, OUTPUT_BYTES, ROWS};

const GRID: usize = 2 * DEGREE;
const SHIFTS: [usize; 2] = [1, DEGREE + 3];
const BODY: usize = 7;
const ROW_COUNT: usize = SHIFTS.len() * 2 * ROWS;
const DOMAIN: &[u8] = b"pllm/cggi-public-rotation/v1\0";

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn decode(bytes: &[u8], words: &mut [u64]) -> io::Result<()> {
    for (chunk, word) in bytes.chunks_exact(8).zip(words) {
        *word = u64::from_le_bytes(chunk.try_into().unwrap());
        if *word >= MODULUS {
            return Err(invalid("noncanonical rotation coefficient"));
        }
    }
    Ok(())
}

struct Rows {
    file: File,
    tags: [[u8; 32]; ROW_COUNT],
    bytes: Vec<u8>,
    count: usize,
}

impl Rows {
    fn open(path: &Path, tags: [[u8; 32]; ROW_COUNT], bytes: Vec<u8>) -> io::Result<Self> {
        let file = File::open(path)?;
        let info = file.metadata()?;
        if !info.is_file() || info.len() != (ROW_COUNT * OUTPUT_BYTES) as u64 {
            return Err(invalid("wrong rotation backing geometry"));
        }
        Ok(Self {
            file,
            tags,
            bytes,
            count: 0,
        })
    }

    fn next(&mut self) -> io::Result<&[u8]> {
        let ordinal = self.count;
        let tag = self
            .tags
            .get(ordinal)
            .ok_or_else(|| invalid("rotation row overrun"))?;
        self.file
            .read_exact_at(&mut self.bytes, (ordinal * OUTPUT_BYTES) as u64)?;
        let mut digest = Sha256::new();
        digest.update(DOMAIN);
        // Version fixes ring, epoch, key and the step/polarity/power/lane order.
        digest.update((ordinal as u64).to_le_bytes());
        digest.update(&self.bytes);
        if &digest.finalize()[..] != tag.as_slice() {
            return Err(invalid(&format!("rotation row {ordinal} digest mismatch")));
        }
        self.count += 1;
        Ok(&self.bytes)
    }
}

fn add_rotated(target: &mut [u64], source: &[u64], shift: usize) {
    for (index, &word) in source.iter().enumerate() {
        let position = (index + shift) % GRID;
        let slot = &mut target[position % DEGREE];
        let added = if position < DEGREE {
            word
        } else {
            MODULUS - word
        };
        *slot = (*slot + added) % MODULUS;
    }
}

fn write_words(out: &mut impl Write, words: impl IntoIterator<Item = u64>) -> io::Result<()> {
    for word in words {
        out.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

pub fn run(path: &Path) -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut bytes = vec![0; OUTPUT_BYTES];
    input.read_exact(&mut bytes)?;
    let mut tags = [[0; 32]; ROW_COUNT];
    for tag in &mut tags {
        input.read_exact(tag)?;
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing rotation request"));
    }
    drop(input);

    let mut accumulator: [Vec<u64>; COMPONENTS] = std::array::from_fn(|_| vec![0; DEGREE]);
    let mut decoded = vec![0; DEGREE];
    for (lane, polynomial) in accumulator.iter_mut().enumerate() {
        decode(
            &bytes[lane * OUTPUT_BYTES / 2..(lane + 1) * OUTPUT_BYTES / 2],
            &mut decoded,
        )?;
        add_rotated(polynomial, &decoded, BODY);
    }
    let mut rows = Rows::open(path, tags, bytes)?;
    let ntt = ntt()?;
    let ntt_error = |error| io::Error::other(format!("rotation NTT: {error:?}"));
    let mut digits: [Vec<u64>; ROWS] = std::array::from_fn(|_| vec![0; DEGREE]);
    let mut spectrum = vec![0; DEGREE];
    let mut product = vec![0; DEGREE];
    let mut sums: [Vec<u64>; COMPONENTS] = std::array::from_fn(|_| vec![0; DEGREE]);
    let mut first_step = None;
    for (step, shift) in SHIFTS.into_iter().enumerate() {
        for (index, digit) in digits.iter_mut().enumerate() {
            decompose(
                &accumulator[index % COMPONENTS],
                index >= COMPONENTS,
                &mut decoded,
            );
            ntt.forward_into(&decoded, digit).map_err(ntt_error)?;
        }
        for branch_shift in [shift, GRID - shift] {
            for sum in &mut sums {
                sum.fill(0);
            }
            for digit in &digits {
                let row = rows.next()?;
                for (lane, sum) in sums.iter_mut().enumerate() {
                    decode(
                        &row[lane * OUTPUT_BYTES / 2..(lane + 1) * OUTPUT_BYTES / 2],
                        &mut decoded,
                    )?;
                    accumulate(&ntt, &decoded, digit, sum, &mut spectrum, &mut product)
                        .map_err(ntt_error)?;
                }
            }
            for (poly, sum) in accumulator.iter_mut().zip(&sums) {
                ntt.inverse_into(sum, &mut decoded).map_err(ntt_error)?;
                for (word, &difference) in poly.iter_mut().zip(&decoded) {
                    *word = (*word + MODULUS - difference) % MODULUS;
                }
                add_rotated(poly, &decoded, branch_shift);
            }
        }
        if step == 0 {
            first_step = Some(accumulator.clone());
        }
    }
    if rows.count != ROW_COUNT {
        return Err(invalid("incomplete rotation row traversal"));
    }
    let count = rows.count as u64;
    drop((rows, digits, decoded, spectrum, product, sums));

    // No bytes published until both updates and all sixteen row checks pass.
    let first_step = first_step.ok_or_else(|| invalid("missing first rotation step"))?;
    let [mask, body] = &accumulator;
    let extracted = std::iter::once(mask[0])
        .chain(
            mask[1..]
                .iter()
                .rev()
                .map(|&word| (MODULUS - word) % MODULUS),
        )
        .chain(std::iter::once(body[0]));
    let mut out = io::BufWriter::new(io::stdout().lock());
    write_words(&mut out, [count, count * OUTPUT_BYTES as u64])?;
    write_words(&mut out, first_step.iter().flatten().copied())?;
    write_words(&mut out, accumulator.iter().flatten().copied())?;
    write_words(&mut out, extracted)?;
    out.flush()
}
