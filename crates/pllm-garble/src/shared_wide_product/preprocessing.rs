//! Experimental dealer-assisted batches for the shared ring product. Each holder
//! gets one opaque, consuming packet. There is no raw import/export or production
//! routing. The dealer sees both seeds and must not participate in online openings.
use super::{issue, mask, TripleShare, TRIPLE_BYTES};
use crate::shared_rescale_reference::{Context, Error};
use aes::{
    cipher::{BlockEncrypt, KeyInit},
    Aes256,
};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

pub const MAX_LANES: usize = 4096;
const SEED_BYTES: usize = 32;
const WORD_BYTES: usize = 8;
// Binding digest, format version, mode, width, holder, lane count.
const HEADER_BYTES: usize = 40;

#[derive(Clone, Copy)]
#[repr(u8)]
pub enum Mode {
    Unseeded = 0,
    Seeded = 1,
}

/// Separately deliver one packet to each independent holder. This owner cannot
/// be cloned, inspected, or re-imported; dropping it burns its unused material.
pub struct Packet(Zeroizing<Vec<u8>>);

#[derive(Clone, Copy)]
struct Identity {
    binding: [u8; 32],
    holder: u8,
}

pub struct Party {
    id: Identity,
    triples: Vec<TripleShare>,
}

pub struct Opening {
    id: Identity,
    words: Zeroizing<Vec<[u64; 2]>>,
}

pub struct Waiting {
    party: Party,
    own: Zeroizing<Vec<[u64; 2]>>,
}

/// Issue exactly one paired batch in a newly randomized domain. Neither mode
/// accepts caller seeds. The unseeded control uses the existing OS-random dealer.
pub fn issue_batch(
    context: Context,
    bits: u8,
    lanes: usize,
    mode: Mode,
) -> Result<[Packet; 2], Error> {
    let ring = mask(bits)?;
    if !(1..=MAX_LANES).contains(&lanes) {
        return Err(Error::Resource);
    }
    let mut nonce = [0; 32];
    getrandom::fill(&mut nonce).map_err(|_| Error::Randomness)?;
    let lanes_le = (lanes as u32).to_le_bytes();
    let mut hash = Sha256::new();
    hash.update(b"pllm/shared-ring-product/preprocessing/v1\0");
    hash.update(context.plan);
    hash.update(context.session);
    hash.update(context.operation);
    hash.update(context.first_tensor_index.to_le_bytes());
    hash.update(nonce);
    hash.update([mode as u8, bits]);
    hash.update(lanes_le);
    let binding: [u8; 32] = hash.finalize().into();
    let mut packets = [0u8, 1].map(|holder| {
        let length = HEADER_BYTES
            + match mode {
                Mode::Unseeded => lanes * TRIPLE_BYTES,
                Mode::Seeded => SEED_BYTES + usize::from(holder) * lanes * WORD_BYTES,
            };
        let mut bytes = Zeroizing::new(Vec::with_capacity(length));
        bytes.extend_from_slice(&binding);
        bytes.extend_from_slice(&[1, mode as u8, bits, holder]);
        bytes.extend_from_slice(&lanes_le);
        Packet(bytes)
    });
    match mode {
        Mode::Unseeded => {
            for _ in 0..lanes {
                for (packet, share) in packets.iter_mut().zip(issue(bits)?) {
                    share.write_material(&mut packet.0);
                }
            }
        }
        Mode::Seeded => {
            let mut seeds = Zeroizing::new([[0; SEED_BYTES]; 2]);
            for seed in seeds.iter_mut() {
                getrandom::fill(seed).map_err(|_| Error::Randomness)?;
            }
            let [left, right] = [0u8, 1].map(|holder| {
                packets[usize::from(holder)]
                    .0
                    .extend_from_slice(&seeds[usize::from(holder)]);
                stream(&seeds[usize::from(holder)], &binding, holder)
            });
            for lane in 0..lanes {
                let l = words(&left, ring, lane);
                let r = words(&right, ring, lane);
                let correction = Zeroizing::new(
                    l[0].wrapping_add(r[0])
                        .wrapping_mul(l[1].wrapping_add(r[1]))
                        .wrapping_sub(l[2])
                        .wrapping_sub(r[2])
                        & ring,
                );
                packets[1].0.extend_from_slice(&correction.to_le_bytes());
            }
        }
    }
    Ok(packets)
}

fn stream(seed: &[u8; SEED_BYTES], binding: &[u8; 32], holder: u8) -> Aes256 {
    let mut hash = Sha256::new();
    hash.update(b"pllm/shared-ring-product/triple-prg/aes256/v1\0");
    hash.update(binding);
    hash.update([holder]);
    hash.update(seed);
    let key = Zeroizing::new(<[u8; SEED_BYTES]>::from(hash.finalize()));
    Aes256::new_from_slice(key.as_ref()).expect("fixed AES-256 key")
}

fn words(stream: &Aes256, mask: u64, lane: usize) -> Zeroizing<[u64; 3]> {
    // Consecutive counters never overlap across lanes under this holder key.
    let mut blocks = [0, 1]
        .map(|part| aes::cipher::Block::<Aes256>::from((2 * lane as u128 + part).to_le_bytes()));
    stream.encrypt_blocks(&mut blocks);
    let mut result = Zeroizing::new([0; 3]);
    for (dst, bytes) in result
        .iter_mut()
        .zip(blocks.iter().flat_map(|b| b.chunks_exact(8)))
    {
        *dst = u64::from_le_bytes(bytes.try_into().unwrap()) & mask;
    }
    for block in &mut blocks {
        block.as_mut_slice().zeroize();
    }
    result
}

impl Packet {
    pub fn encoded_bytes(&self) -> usize {
        self.0.len()
    }

    pub fn header_bytes(&self) -> usize {
        HEADER_BYTES
    }

    pub fn seed_bytes(&self) -> usize {
        if self.0[33] == Mode::Seeded as u8 {
            SEED_BYTES
        } else {
            0
        }
    }

    pub fn correction_bytes(&self) -> usize {
        if self.seed_bytes() == 0 {
            0
        } else {
            self.encoded_bytes() - self.header_bytes() - self.seed_bytes()
        }
    }

    /// Consume this holder's packet. No backing packet or seed remains in Party.
    pub fn expand(self) -> Result<Party, Error> {
        let id = Identity {
            binding: self.0[..32].try_into().unwrap(),
            holder: self.0[35],
        };
        let bits = self.0[34];
        let ring = mask(bits)?;
        let lanes = u32::from_le_bytes(self.0[36..HEADER_BYTES].try_into().unwrap()) as usize;
        let payload = &self.0[HEADER_BYTES..];
        let mut triples = Vec::with_capacity(lanes);
        if self.seed_bytes() == 0 {
            for bytes in payload.chunks_exact(TRIPLE_BYTES) {
                // Only internally issued packets can reach this path. The
                // FuseFSS wire decoder has a narrower maximum ring width.
                let mut words = Zeroizing::new([0; 3]);
                for (word, encoded) in words.iter_mut().zip(bytes.chunks_exact(WORD_BYTES)) {
                    *word = u64::from_le_bytes(encoded.try_into().unwrap());
                }
                triples.push(TripleShare { words, mask: ring });
            }
        } else {
            let (seed, corrections) = payload.split_at(SEED_BYTES);
            let stream = stream(seed.try_into().unwrap(), &id.binding, id.holder);
            for lane in 0..lanes {
                let mut words = words(&stream, ring, lane);
                if id.holder == 1 {
                    let start = lane * WORD_BYTES;
                    let correction = u64::from_le_bytes(
                        corrections[start..start + WORD_BYTES].try_into().unwrap(),
                    );
                    words[2] = words[2].wrapping_add(correction) & ring;
                }
                triples.push(TripleShare { words, mask: ring });
            }
        }
        Ok(Party { id, triples })
    }
}

impl Party {
    /// Consume the ready batch, even on invalid input. Only masked differences
    /// leave the holder; the returned waiting owner can finish exactly once.
    pub fn open(self, input: &[[u64; 2]]) -> Result<(Waiting, Opening), Error> {
        if input.len() != self.triples.len() {
            return Err(Error::Domain);
        }
        let mut own = Zeroizing::new(Vec::with_capacity(input.len()));
        for (share, [x, y]) in self.triples.iter().zip(input.iter().copied()) {
            own.push(*share.open(x, y)?);
        }
        let message = Opening {
            id: self.id,
            words: Zeroizing::new(own.to_vec()),
        };
        Ok((Waiting { party: self, own }, message))
    }
}

impl Waiting {
    pub fn finish(self, peer: &Opening) -> Result<Zeroizing<Vec<u64>>, Error> {
        if peer.id.binding != self.party.id.binding
            || peer.id.holder != 1 - self.party.id.holder
            || peer.words.len() != self.own.len()
        {
            return Err(Error::Context);
        }
        let mut output = Zeroizing::new(Vec::with_capacity(self.own.len()));
        for ((share, own), peer) in self
            .party
            .triples
            .into_iter()
            .zip(self.own.iter())
            .zip(peer.words.iter())
        {
            output.push(share.finish(self.party.id.holder, own, peer)?);
        }
        Ok(output)
    }
}

#[cfg(test)]
#[path = "preprocessing_tests.rs"]
mod tests;
