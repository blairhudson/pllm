//! Test-dealer compact arithmetic DCF, compatible with Python's packed HMAC
//! keys. The AES DCF in pllm-garble uses the same correction equations but a
//! different PRG, leaf conversion, and encoding. One-use ownership and party
//! binding stay with the Python inventory and authenticated runtime.

use crate::{
    shared_fss_prg::{HmacSha256, SEED_BYTES},
    Executor,
};
use zeroize::Zeroizing;

const DOMAIN: &[u8] = b"pllm.shared_compact_fss.dcf.v1";
const MAX_BITS: usize = 10;
const VALUE_BYTES: usize = 8;
const FLAGS_OFFSET: usize = SEED_BYTES + VALUE_BYTES;
const WORD_BYTES: usize = FLAGS_OFFSET + 1;
pub const MAX_BATCH_KEYS: usize = 256;
const MAX_THREADS: usize = 8;

fn key_bytes(bits: usize) -> usize {
    SEED_BYTES + bits * WORD_BYTES + VALUE_BYTES
}

fn read_word(input: &[u8]) -> u64 {
    u64::from_le_bytes(input.try_into().unwrap())
}

fn index_at(input: &[u8], lane: usize) -> u16 {
    u16::from_le_bytes(input[2 * lane..2 * lane + 2].try_into().unwrap())
}

fn geometry(indexes: &[u8], bits: usize) -> Result<usize, &'static str> {
    if !(1..=MAX_BITS).contains(&bits)
        || indexes.len() % 2 != 0
        || !(1..=MAX_BATCH_KEYS).contains(&(indexes.len() / 2))
    {
        return Err("invalid compact arithmetic batch geometry");
    }
    let lanes = indexes.len() / 2;
    if (0..lanes).any(|lane| index_at(indexes, lane) >= 1 << bits) {
        return Err("compact arithmetic index is outside its domain");
    }
    Ok(lanes)
}

type Branch = ([u8; SEED_BYTES], u8, u64);

fn branch(prg: &HmacSha256, direction: u8) -> Branch {
    let digest = Zeroizing::new(prg.direction(direction));
    (
        digest[..SEED_BYTES].try_into().unwrap(),
        digest[SEED_BYTES] & 1,
        read_word(&digest[SEED_BYTES + 1..SEED_BYTES + 1 + VALUE_BYTES]),
    )
}

fn leaf(seed: &[u8; SEED_BYTES]) -> u64 {
    let digest = Zeroizing::new(HmacSha256::new(seed, DOMAIN).direction(2));
    read_word(&digest[..VALUE_BYTES])
}

fn signed(value: u64, control: u8) -> u64 {
    value.wrapping_mul(1u64.wrapping_sub(2 * u64::from(control)))
}

fn correct(seed: &mut [u8; SEED_BYTES], word: &[u8], control: u8) {
    let mask = 0u8.wrapping_sub(control);
    for (byte, delta) in seed.iter_mut().zip(word) {
        *byte ^= delta & mask;
    }
}

fn issue_lane(point: u16, bits: usize, roots: &[u8], left: &mut [u8], right: &mut [u8]) {
    let mut seeds: Zeroizing<[[u8; SEED_BYTES]; 2]> = Zeroizing::new([
        roots[..SEED_BYTES].try_into().unwrap(),
        roots[SEED_BYTES..].try_into().unwrap(),
    ]);
    left[..SEED_BYTES].copy_from_slice(&seeds[0]);
    right[..SEED_BYTES].copy_from_slice(&seeds[1]);
    let mut controls = Zeroizing::new([0u8, 1]);
    let mut path = Zeroizing::new(0u64);
    for (level, word) in left[SEED_BYTES..].chunks_exact_mut(WORD_BYTES).enumerate() {
        let keep = usize::from((point >> (bits - level - 1)) & 1);
        let lose = 1 - keep;
        let children = Zeroizing::new(seeds.each_ref().map(|seed| {
            let prg = HmacSha256::new(seed, DOMAIN);
            [branch(&prg, 0), branch(&prg, 1)]
        }));
        let [a, b] = &*children;
        let flags = (a[0].1 ^ b[0].1 ^ (lose as u8)) | ((a[1].1 ^ b[1].1 ^ keep as u8) << 1);
        for (i, byte) in word[..SEED_BYTES].iter_mut().enumerate() {
            *byte = a[lose].0[i] ^ b[lose].0[i];
        }
        // Correct the losing branch to 1 on the left, 0 on the right.
        let delta = Zeroizing::new(
            b[lose]
                .2
                .wrapping_sub(a[lose].2)
                .wrapping_sub(*path)
                .wrapping_add(keep as u64),
        );
        word[SEED_BYTES..FLAGS_OFFSET].copy_from_slice(&signed(*delta, controls[1]).to_le_bytes());
        word[FLAGS_OFFSET] = flags;
        *path = path
            .wrapping_add(a[keep].2)
            .wrapping_sub(b[keep].2)
            .wrapping_add(*delta);
        for party in 0..2 {
            seeds[party] = children[party][keep].0;
            correct(&mut seeds[party], &word[..SEED_BYTES], controls[party]);
            controls[party] = children[party][keep].1 ^ (controls[party] & (flags >> keep) & 1);
        }
    }
    // Equality follows the keep path all the way down; cancel its sum.
    let final_word = signed(
        leaf(&seeds[1])
            .wrapping_sub(leaf(&seeds[0]))
            .wrapping_sub(*path),
        controls[1],
    );
    let final_offset = left.len() - VALUE_BYTES;
    left[final_offset..].copy_from_slice(&final_word.to_le_bytes());
    right[SEED_BYTES..].copy_from_slice(&left[SEED_BYTES..]);
}

fn eval_lane(body: &[u8], party: u8, bits: usize, query: u16) -> u64 {
    let mut seed: Zeroizing<[u8; SEED_BYTES]> =
        Zeroizing::new(body[..SEED_BYTES].try_into().unwrap());
    let mut control = Zeroizing::new(party);
    let mut total = Zeroizing::new(0u64);
    for (level, word) in body[SEED_BYTES..].chunks_exact(WORD_BYTES).enumerate() {
        let direction = ((query >> (bits - level - 1)) & 1) as u8;
        let child = Zeroizing::new(branch(&HmacSha256::new(&seed, DOMAIN), direction));
        let value = read_word(&word[SEED_BYTES..FLAGS_OFFSET]);
        *total = total
            .wrapping_add(child.2)
            .wrapping_add(value.wrapping_mul(u64::from(*control)));
        *seed = child.0;
        correct(&mut seed, &word[..SEED_BYTES], *control);
        *control = child.1 ^ (*control & (word[FLAGS_OFFSET] >> direction) & 1);
    }
    let final_word = read_word(&body[body.len() - VALUE_BYTES..]);
    signed(
        total
            .wrapping_add(leaf(&seed))
            .wrapping_add(final_word.wrapping_mul(u64::from(*control))),
        party,
    )
}

pub struct ArithmeticExecutor(Executor);

impl ArithmeticExecutor {
    pub fn new(threads: usize) -> Result<Self, String> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err("compact arithmetic threads must be in 1..=8".into());
        }
        Ok(Self(Executor::new(threads, false)?))
    }

    /// Dealer-only: issue fresh keys for both parties for packed LE u16 points.
    pub fn issue(
        &self,
        points: &[u8],
        bits: usize,
    ) -> Result<[Zeroizing<Vec<u8>>; 2], &'static str> {
        let lanes = geometry(points, bits)?;
        let width = key_bytes(bits);
        let mut left = Zeroizing::new(vec![0; lanes * width]);
        let mut right = Zeroizing::new(vec![0; lanes * width]);
        let mut pairs: Vec<_> = left
            .chunks_exact_mut(width)
            .zip(right.chunks_exact_mut(width))
            .collect();
        let root_width = 2 * SEED_BYTES;
        let mut roots = Zeroizing::new(vec![0; lanes * root_width]);
        getrandom::fill(&mut roots).map_err(|_| "could not sample compact arithmetic roots")?;
        self.0.rows(&mut pairs, 1, |lane, row| {
            let (left, right) = &mut row[0];
            issue_lane(
                index_at(points, lane),
                bits,
                &roots[lane * root_width..(lane + 1) * root_width],
                left,
                right,
            );
        });
        Ok([left, right])
    }

    /// Evaluate only one party's packed body, returning packed LE u64 shares.
    pub fn evaluate(
        &self,
        body: &[u8],
        party: u8,
        bits: usize,
        queries: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, &'static str> {
        let lanes = geometry(queries, bits)?;
        let width = key_bytes(bits);
        if party > 1 || body.len() != lanes * width {
            return Err("invalid compact arithmetic party or key body length");
        }
        if body.chunks_exact(width).any(|lane| {
            lane[SEED_BYTES..]
                .chunks_exact(WORD_BYTES)
                .any(|word| word[FLAGS_OFFSET] > 3)
        }) {
            return Err("invalid compact arithmetic control word");
        }
        let mut output = Zeroizing::new(vec![0; lanes * VALUE_BYTES]);
        self.0.rows(&mut output, VALUE_BYTES, |lane, row| {
            let value = eval_lane(
                &body[lane * width..(lane + 1) * width],
                party,
                bits,
                index_at(queries, lane),
            );
            row.copy_from_slice(&value.to_le_bytes());
        });
        Ok(output)
    }
}
