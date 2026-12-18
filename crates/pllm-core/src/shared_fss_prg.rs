//! Domain-separated HMAC-SHA256 for the 16-byte seeds in the shared FSS codecs.

use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

pub(crate) const SEED_BYTES: usize = 16;

pub(crate) struct HmacSha256 {
    inner: Sha256,
    outer: Sha256,
}

impl HmacSha256 {
    pub(crate) fn new(seed: &[u8; SEED_BYTES], domain: &[u8]) -> Self {
        let mut pad = Zeroizing::new([0x36; 64]);
        for (byte, key) in pad.iter_mut().zip(seed) {
            *byte ^= key;
        }
        let mut inner = Sha256::new_with_prefix(pad.as_slice());
        inner.update(domain);
        for byte in pad.iter_mut() {
            *byte ^= 0x36 ^ 0x5c;
        }
        let outer = Sha256::new_with_prefix(pad.as_slice());
        Self { inner, outer }
    }

    pub(crate) fn direction(&self, direction: u8) -> [u8; 32] {
        let mut inner = self.inner.clone().chain_update([direction]).finalize();
        let digest = self.outer.clone().chain_update(&inner[..]).finalize();
        inner.as_mut_slice().zeroize();
        digest.into()
    }
}
