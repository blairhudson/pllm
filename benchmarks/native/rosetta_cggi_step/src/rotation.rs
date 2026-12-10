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
const FLOOR_DOMAIN: &[u8] = b"pllm/cggi-public-first-floor/v1\0";
const INGRESS_MODULUS: u64 = 1 << 25;
const INGRESS_DIMENSION: usize = 1305;
const FLOOR_EPOCH: u64 = 2;
const FLOOR_KEY: &[u8; 32] = b"public CGGI first floor LWE key!";
const BETA: u64 = 128;
const ACTIVE: [usize; 2] = [0, INGRESS_DIMENSION - 1];
type PolynomialPair = [Vec<u64>; COMPONENTS];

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
    domain: &'static [u8],
}

impl Rows {
    fn open(
        path: &Path,
        tags: [[u8; 32]; ROW_COUNT],
        bytes: Vec<u8>,
        domain: &'static [u8],
    ) -> io::Result<Self> {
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
            domain,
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
        digest.update(self.domain);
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

fn read_tags(input: &mut impl Read) -> io::Result<[[u8; 32]; ROW_COUNT]> {
    let mut tags = [[0; 32]; ROW_COUNT];
    for tag in &mut tags {
        input.read_exact(tag)?;
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing rotation request"));
    }
    Ok(tags)
}

fn read_word(input: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

pub fn run(path: &Path) -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut bytes = vec![0; OUTPUT_BYTES];
    input.read_exact(&mut bytes)?;
    let tags = read_tags(&mut input)?;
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
    drop(decoded);
    let rows = Rows::open(path, tags, bytes, DOMAIN)?;
    let (accumulator, count, first_step) = rotate(accumulator, rows, SHIFTS, true)?;
    let first_step = first_step.ok_or_else(|| invalid("missing first rotation step"))?;
    write_transcript(count, Some(&first_step), &accumulator)
}

pub fn first_floor(path: &Path) -> io::Result<()> {
    let mut input = io::stdin().lock();
    if read_word(&mut input)? != FLOOR_EPOCH {
        return Err(invalid("wrong first-floor epoch"));
    }
    if read_word(&mut input)? != INGRESS_MODULUS {
        return Err(invalid("wrong first-floor modulus"));
    }
    let mut key = [0; 32];
    input.read_exact(&mut key)?;
    if &key != FLOOR_KEY {
        return Err(invalid("wrong first-floor key identity"));
    }
    let mut shifts = [0; ACTIVE.len()];
    for i in 0..INGRESS_DIMENSION {
        let word = read_word(&mut input)?;
        if word >= INGRESS_MODULUS {
            return Err(invalid("noncanonical first-floor mask"));
        }
        let residue = word as usize % GRID;
        match ACTIVE.iter().position(|&index| index == i) {
            Some(lane) if residue != 0 => shifts[lane] = GRID - residue,
            None if residue == 0 => (),
            _ => return Err(invalid("outside sparse first-floor geometry")),
        }
    }
    let body = read_word(&mut input)?;
    if body >= INGRESS_MODULUS {
        return Err(invalid("noncanonical first-floor body"));
    }
    let tags = read_tags(&mut input)?;
    drop(input);

    let body = ((body + BETA) % GRID as u64) as usize;
    let lift = MODULUS / INGRESS_MODULUS;
    let accumulator = [
        vec![0; DEGREE],
        (0..DEGREE)
            .map(|j| {
                let phase = (GRID + body - j) % GRID;
                let value = if phase < DEGREE {
                    INGRESS_MODULUS - (GRID / 4) as u64
                } else {
                    (GRID / 4) as u64
                };
                lift * value
            })
            .collect(),
    ];
    let rows = Rows::open(path, tags, vec![0; OUTPUT_BYTES], FLOOR_DOMAIN)?;
    let (accumulator, count, _) = rotate(accumulator, rows, shifts, false)?;
    write_transcript(count, None, &accumulator)
}

fn rotate(
    mut accumulator: PolynomialPair,
    mut rows: Rows,
    shifts: [usize; 2],
    retain_first: bool,
) -> io::Result<(PolynomialPair, u64, Option<PolynomialPair>)> {
    let ntt = ntt()?;
    let ntt_error = |error| io::Error::other(format!("rotation NTT: {error:?}"));
    let mut digits: [Vec<u64>; ROWS] = std::array::from_fn(|_| vec![0; DEGREE]);
    let mut spectrum = vec![0; DEGREE];
    let mut product = vec![0; DEGREE];
    let mut sums: [Vec<u64>; COMPONENTS] = std::array::from_fn(|_| vec![0; DEGREE]);
    let mut first_step = None;
    let mut decoded = vec![0; DEGREE];
    for (step, shift) in shifts.into_iter().enumerate() {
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
        if retain_first && step == 0 {
            first_step = Some(accumulator.clone());
        }
    }
    if rows.count != ROW_COUNT {
        return Err(invalid("incomplete rotation row traversal"));
    }
    Ok((accumulator, rows.count as u64, first_step))
}

fn write_transcript(
    count: u64,
    first_step: Option<&PolynomialPair>,
    accumulator: &PolynomialPair,
) -> io::Result<()> {
    // No private transcript until both updates and all sixteen row checks pass.
    let [mask, body] = accumulator;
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
    if let Some(first) = first_step {
        write_words(&mut out, first.iter().flatten().copied())?;
    }
    write_words(&mut out, accumulator.iter().flatten().copied())?;
    write_words(&mut out, extracted)?;
    out.flush()
}
