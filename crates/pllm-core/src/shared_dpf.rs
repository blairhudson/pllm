//! Offline Boolean prefix expansion matching the Python PointKeyShare reference.
//! Key ownership, one-use state and transport stay with the caller.
use crate::{
    shared_fss_prg::{HmacSha256, SEED_BYTES},
    Executor,
};
use zeroize::{Zeroize, Zeroizing};

const DOMAIN: &[u8] = b"pllm.two_party_point_fss.v1";
const MAX_BITS: usize = 10;
const HEADER_BYTES: usize = 3 + SEED_BYTES;
const WORD_BYTES: usize = SEED_BYTES + 1;
pub const MAX_BATCH_KEYS: usize = 256;
pub const MAX_THREADS: usize = 8;

pub struct PrefixKey(Zeroizing<[u8; HEADER_BYTES + WORD_BYTES * MAX_BITS]>);

impl PrefixKey {
    /// Private binding format: role, width, final bit, root, then (seed, flags).
    /// Correction flag bits 0 and 1 are the left and right control corrections.
    pub fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        let &[role, bits, final_bit, ..] = bytes else {
            return Err("missing Boolean point-key header");
        };
        let bits = usize::from(bits);
        if role > 1
            || final_bit > 1
            || !(1..=MAX_BITS).contains(&bits)
            || bytes.len() != HEADER_BYTES + WORD_BYTES * bits
            || bytes[HEADER_BYTES..]
                .chunks_exact(WORD_BYTES)
                .any(|word| word[SEED_BYTES] > 3)
        {
            return Err("invalid Boolean point-key record");
        }
        let mut record = Zeroizing::new([0; HEADER_BYTES + WORD_BYTES * MAX_BITS]);
        record[..bytes.len()].copy_from_slice(bytes);
        Ok(Self(record))
    }

    fn prefix_bytes(&self) -> usize {
        (1usize << self.0[1]).div_ceil(8)
    }

    fn expand(&self, prefix: &mut [u8]) {
        let root = self.0[3..HEADER_BYTES].try_into().unwrap();
        let bits = usize::from(self.0[1]);
        let mut running = 0;
        self.visit(root, self.0[0], bits, 0, &mut running, prefix);
    }

    fn visit(
        &self,
        seed: &[u8; SEED_BYTES],
        control: u8,
        remaining: usize,
        first: usize,
        running: &mut u8,
        prefix: &mut [u8],
    ) {
        let prg = HmacSha256::new(seed, DOMAIN);
        if remaining == 0 {
            let mut digest = prg.direction(2);
            *running ^= (digest[0] & 1) ^ (control & self.0[2]);
            prefix[first / 8] |= *running << (first % 8);
            digest.zeroize();
            return;
        }
        let offset = HEADER_BYTES + (usize::from(self.0[1]) - remaining) * WORD_BYTES;
        let word = &self.0[offset..offset + WORD_BYTES];
        let mask = 0u8.wrapping_sub(control);
        // Descending leaves produce inclusive XOR suffixes at matching bit offsets.
        for direction in [1, 0] {
            let mut digest = prg.direction(direction);
            let mut child = Zeroizing::new([0; SEED_BYTES]);
            for i in 0..SEED_BYTES {
                child[i] = digest[i] ^ (word[i] & mask);
            }
            let child_control = (digest[SEED_BYTES] ^ ((word[SEED_BYTES] >> direction) & mask)) & 1;
            digest.zeroize();
            let child_first = first + (usize::from(direction) << (remaining - 1));
            self.visit(
                &child,
                child_control,
                remaining - 1,
                child_first,
                running,
                prefix,
            );
        }
    }
}

pub struct PrefixExecutor(Executor);

impl PrefixExecutor {
    pub fn new(threads: usize) -> Result<Self, String> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err("Boolean point-key threads must be in 1..=8".into());
        }
        Ok(Self(Executor::new(threads, false)?))
    }

    /// Return one packed party-local prefix per input, in input order.
    pub fn expand(&self, keys: &[PrefixKey]) -> Result<Vec<Zeroizing<Vec<u8>>>, &'static str> {
        if keys.is_empty() || keys.len() > MAX_BATCH_KEYS {
            return Err("Boolean point-key batch requires 1..=256 keys");
        }
        if keys.iter().any(|key| key.0[0] != keys[0].0[0]) {
            return Err("Boolean point-key batch must contain one party's shares");
        }
        let mut prefixes: Vec<_> = keys
            .iter()
            .map(|key| Zeroizing::new(vec![0; key.prefix_bytes()]))
            .collect();
        self.0.rows(&mut prefixes, 1, |index, row| {
            keys[index].expand(&mut row[0]);
        });
        Ok(prefixes)
    }
}
