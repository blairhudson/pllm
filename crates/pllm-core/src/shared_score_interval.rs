//! Native dispatch for the existing Python score interval key format.
//! Admission, one-use ownership and authenticated openings stay in Python.

use crate::{
    shared_dpf::MAX_THREADS,
    shared_fss_prg::{HmacSha256, SEED_BYTES},
    Executor,
};
use zeroize::Zeroizing;

pub use crate::shared_dpf::MAX_BATCH_KEYS as MAX_SCORE_BATCH_KEYS;

// Match shared_dpf._stretch (0, 1) and shared_dpf._ring_leaf (3).
const DOMAIN: &[u8] = b"pllm.two_party_point_fss.v1";
const MAX_BITS: usize = 16;
const MAX_EVALUATE_HMACS: usize = 8_000_000;
const INDEX_BYTES: usize = 2;
const RING_BYTES: usize = 8;
const CONTROL_OFFSET: usize = SEED_BYTES + RING_BYTES;
const WORD_BYTES: usize = CONTROL_OFFSET + 1;
const CHANGE_BYTES: usize = INDEX_BYTES + RING_BYTES;

type State = ([u8; SEED_BYTES], u8);
type WeightedIndex = (u16, u64);

fn key_bytes(bits: usize) -> usize {
    SEED_BYTES + bits * WORD_BYTES
}

fn read_index(bytes: &[u8]) -> u16 {
    u16::from_le_bytes(bytes.try_into().unwrap())
}

fn read_ring(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().unwrap())
}

fn index_at(bytes: &[u8], lane: usize) -> u16 {
    read_index(&bytes[lane * INDEX_BYTES..(lane + 1) * INDEX_BYTES])
}

fn geometry(indexes: &[u8], bits: usize) -> Result<usize, &'static str> {
    let lanes = indexes.len() / INDEX_BYTES;
    if !(1..=MAX_BITS).contains(&bits)
        || indexes.len() % INDEX_BYTES != 0
        || !(1..=MAX_SCORE_BATCH_KEYS).contains(&lanes)
    {
        return Err("invalid score interval batch geometry");
    }
    if (0..lanes).any(|lane| u32::from(index_at(indexes, lane)) >= 1 << bits) {
        return Err("score interval index is outside its domain");
    }
    Ok(lanes)
}

fn branch(prg: &HmacSha256, direction: u8) -> State {
    let digest = Zeroizing::new(prg.direction(direction));
    (
        digest[..SEED_BYTES].try_into().unwrap(),
        digest[SEED_BYTES] & 1,
    )
}

fn leaf(seed: &[u8; SEED_BYTES]) -> u64 {
    let digest = Zeroizing::new(HmacSha256::new(seed, DOMAIN).direction(3));
    read_ring(&digest[..RING_BYTES])
}

fn correct(child: &mut State, control: u8, word: &[u8], correction: u8) {
    let mask = 0u8.wrapping_sub(control);
    for (byte, delta) in child.0.iter_mut().zip(word) {
        *byte ^= delta & mask;
    }
    child.1 ^= control & correction & 1;
}

fn signed(value: u64, party: u8) -> u64 {
    value.wrapping_mul(1u64.wrapping_sub(2 * u64::from(party)))
}

fn issue_lane(point: u16, bits: usize, roots: &[u8], left: &mut [u8], right: &mut [u8]) {
    left[..SEED_BYTES].copy_from_slice(&roots[..SEED_BYTES]);
    right[..SEED_BYTES].copy_from_slice(&roots[SEED_BYTES..]);
    let mut states = Zeroizing::new([
        (roots[..SEED_BYTES].try_into().unwrap(), 0),
        (roots[SEED_BYTES..].try_into().unwrap(), 1),
    ]);
    for (level, word) in left[SEED_BYTES..].chunks_exact_mut(WORD_BYTES).enumerate() {
        let keep = usize::from((point >> (bits - level - 1)) & 1);
        let lose = 1 - keep;
        let children = Zeroizing::new(states.each_ref().map(|(seed, _)| {
            let prg = HmacSha256::new(seed, DOMAIN);
            [branch(&prg, 0), branch(&prg, 1)]
        }));
        let [a, b] = &*children;
        let flags = (a[0].1 ^ b[0].1 ^ lose as u8) | ((a[1].1 ^ b[1].1 ^ keep as u8) << 1);
        for (i, byte) in word[..SEED_BYTES].iter_mut().enumerate() {
            *byte = a[lose].0[i] ^ b[lose].0[i];
        }
        for (state, children) in states.iter_mut().zip(children.iter()) {
            let mut child = Zeroizing::new(children[keep]);
            correct(&mut child, state.1, &word[..SEED_BYTES], flags >> keep);
            *state = *child;
        }
        // The on-point controls differ. Set this prefix's combined weight to one.
        let value = signed(
            1u64.wrapping_sub(leaf(&states[0].0))
                .wrapping_add(leaf(&states[1].0)),
            1 - states[0].1,
        );
        word[SEED_BYTES..CONTROL_OFFSET].copy_from_slice(&value.to_le_bytes());
        word[CONTROL_OFFSET] = flags;
    }
    right[SEED_BYTES..].copy_from_slice(&left[SEED_BYTES..]);
}

fn weighted_suffix(state: &State, level_words: &[u8], bit: u16, queries: &[WeightedIndex]) -> u64 {
    // The ordered queries reaching a node agree on all earlier bits.
    let (zero, one) = queries.split_at(queries.partition_point(|(query, _)| query & bit == 0));
    let (word, remaining) = level_words.split_at(WORD_BYTES);
    let flags = word[CONTROL_OFFSET];
    let prg = HmacSha256::new(&state.0, DOMAIN);
    let weight = zero
        .iter()
        .fold(0u64, |sum, &(_, weight)| sum.wrapping_add(weight));
    let mut total = 0u64;
    if weight != 0 || (bit > 1 && !one.is_empty()) {
        let mut right = Zeroizing::new(branch(&prg, 1));
        correct(&mut right, state.1, &word[..SEED_BYTES], flags >> 1);
        if weight != 0 {
            let correction = read_ring(&word[SEED_BYTES..CONTROL_OFFSET]);
            let prefix = leaf(&right.0).wrapping_add(correction.wrapping_mul(u64::from(right.1)));
            total = weight.wrapping_mul(prefix);
        }
        if bit > 1 && !one.is_empty() {
            total = total.wrapping_add(weighted_suffix(&right, remaining, bit >> 1, one));
        }
    }
    if bit > 1 && !zero.is_empty() {
        let mut left = Zeroizing::new(branch(&prg, 0));
        correct(&mut left, state.1, &word[..SEED_BYTES], flags);
        total = total.wrapping_add(weighted_suffix(&left, remaining, bit >> 1, zero));
    }
    total
}

fn evaluate_lane(
    key: &[u8],
    party: u8,
    bits: usize,
    opened: u16,
    changes: &[WeightedIndex],
    last: u64,
    total_change: u64,
) -> u64 {
    let mask = u16::MAX >> (MAX_BITS - bits);
    let mut public = last;
    let mut queries = Vec::with_capacity(changes.len() + 1);
    queries.push((opened, total_change));
    for &(threshold, delta) in changes {
        queries.push((opened.wrapping_sub(threshold) & mask, delta.wrapping_neg()));
        if opened < threshold {
            public = public.wrapping_sub(delta);
        }
    }
    queries.sort_unstable_by_key(|(query, _)| *query);
    let root = Zeroizing::new((key[..SEED_BYTES].try_into().unwrap(), party));
    let value = weighted_suffix(&root, &key[SEED_BYTES..], 1 << (bits - 1), &queries);
    signed(value, party).wrapping_add(if party == 0 { public } else { 0 })
}

fn parse_changes(
    packed: &[u8],
    bits: usize,
    lanes: usize,
) -> Result<Vec<WeightedIndex>, &'static str> {
    let count = packed.len() / CHANGE_BYTES;
    if packed.len() % CHANGE_BYTES != 0 || count >= 1 << bits {
        return Err("invalid score interval change table length");
    }
    // Match the schedule's per-role evaluation bound. No unchecked work
    // multiplier is supplied by callers, including those bypassing Python.
    if 3 * bits * (count + 1) * lanes > MAX_EVALUATE_HMACS {
        return Err("score interval batch exceeds evaluation work limit");
    }
    let mut changes = Vec::with_capacity(count);
    let mut previous = 0;
    for entry in packed.chunks_exact(CHANGE_BYTES) {
        let threshold = read_index(&entry[..INDEX_BYTES]);
        let delta = read_ring(&entry[INDEX_BYTES..]);
        if threshold <= previous || u32::from(threshold) >= 1 << bits || delta == 0 {
            return Err("invalid score interval change table entry");
        }
        changes.push((threshold, delta));
        previous = threshold;
    }
    Ok(changes)
}

pub struct ScoreIntervalExecutor(Executor);

impl ScoreIntervalExecutor {
    pub fn new(threads: usize) -> Result<Self, String> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err("score interval threads must be in 1..=8".into());
        }
        Ok(Self(Executor::new(threads, false)?))
    }

    /// Dealer only: issue two bodies for packed LE u16 hidden points.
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
        // Two independent full-size roots for every lane, no seed expansion
        // or deterministic issuance surface.
        let root_width = 2 * SEED_BYTES;
        let mut roots = Zeroizing::new(vec![0; lanes * root_width]);
        getrandom::fill(&mut roots).map_err(|_| "could not sample score interval roots")?;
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

    /// Evaluate a party-local body at packed LE u16 openings. The public
    /// schedule packs ordered (LE u16 threshold, LE u64 delta) records.
    pub fn evaluate(
        &self,
        body: &[u8],
        party: u8,
        bits: usize,
        opened: &[u8],
        changes: &[u8],
        last: u64,
    ) -> Result<Zeroizing<Vec<u8>>, &'static str> {
        let lanes = geometry(opened, bits)?;
        let width = key_bytes(bits);
        if party > 1 || body.len() != lanes * width {
            return Err("invalid score interval party or key body length");
        }
        let changes = parse_changes(changes, bits, lanes)?;
        if body.chunks_exact(width).any(|key| {
            key[SEED_BYTES..]
                .chunks_exact(WORD_BYTES)
                .any(|word| word[CONTROL_OFFSET] > 3)
        }) {
            return Err("invalid score interval control word");
        }
        let total_change = changes
            .iter()
            .fold(0u64, |sum, &(_, delta)| sum.wrapping_add(delta));
        let mut output = Zeroizing::new(vec![0; lanes * RING_BYTES]);
        self.0.rows(&mut output, RING_BYTES, |lane, row| {
            let value = evaluate_lane(
                &body[lane * width..(lane + 1) * width],
                party,
                bits,
                index_at(opened, lane),
                &changes,
                last,
                total_change,
            );
            row.copy_from_slice(&value.to_le_bytes());
        });
        Ok(output)
    }
}
