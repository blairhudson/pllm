//! Distinct checkpoint-free profile. The original acknowledgement profile is frozen.
use super::*;

pub(super) const LIMITS: [u64; 2] = [48, 128];
pub(super) const GAMMA: [u8; 32] = *b"\x7d\x58\x69\x3a\xa3\xea\x0f\x1a\x30\x57\xd8\x2f\xf1\x8c\x4b\x32\xef\x64\xb3\x0d\x77\x61\x55\x1f\xa4\xd3\x11\xf1\xf5\x86\x50\x65";
pub(super) const CERTIFICATE: [u8; 32] = *b"\xe3\x06\xbf\x09\x7f\xb8\x60\x13\xfb\xc2\x60\x77\xe3\x61\x0e\x36\x77\x6e\x34\x4a\x25\x3f\x98\x74\x3b\x8e\xb3\x6a\x6a\xb4\x5c\x39";
pub(super) const O_Q12: [u8; 32] = *b"\x08\x9d\x0b\xce\x46\x64\x46\x0a\x6d\x0e\x10\x02\x7d\x16\xa7\xf4\xd5\x09\x66\xc0\x3f\xe8\x39\x93\xd2\x77\x5c\xad\x61\xa4\x38\x24";
pub(super) const DOWN_Q12: [u8; 32] = *b"\x21\x8f\x45\xc4\xbe\xb5\xc7\x68\xb9\x26\xf3\x6a\xce\x90\xa3\x51\x46\x46\x1a\xf1\xf4\x06\x22\x3d\xec\x74\xdd\xc1\x03\x84\x34\x54";

pub(super) fn decode_bf16(raw: [u16; WIDTH], expected: [u8; 32]) -> [i16; WIDTH] {
    let mut hash = Sha256::new();
    for word in raw {
        hash.update(word.to_le_bytes());
    }
    assert_eq!(<[u8; 32]>::from(hash.finalize()), expected);
    raw.map(|word| {
        let value = f32::from_bits(u32::from(word) << 16);
        i16::try_from((value * 4096.0).floor() as i64).unwrap()
    })
}

pub(super) fn digest(codes: &[i16; WIDTH]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for code in codes {
        hash.update(code.to_le_bytes());
    }
    hash.finalize().into()
}

/// Independently recompute the signed box bounds on the actual pair inputs.
/// Hash the exact statements so a different in-range coefficient row also fails.
pub(super) fn certify(
    guard: u64,
    gamma: &[i16; WIDTH],
    rows: [&[i16; WIDTH]; 2],
) -> Result<[[i64; 2]; 2], Error> {
    if guard != GENERATED_ENERGY_GUARD || digest(gamma) != GAMMA {
        return Err(Error::Context);
    }
    // x_i² < E; the inverse-table bucket ratio is <129/128.
    let q12 = 1i64 << 12;
    let positive = (((WIDTH as u64 * (q12 * q12) as u64 * 129) - 1) / 128).isqrt() as i64;
    let row_digests = rows.map(digest);
    let mut statement = Sha256::new()
        .chain_update(
            b"pllm.sigma.generated.gate-up-envelope.v1\0recsqrt-floor-floor|q12*q12->q24|gate,up\0",
        )
        .chain_update((WIDTH as u32).to_le_bytes())
        .chain_update(guard.to_le_bytes())
        .chain_update(GAMMA);
    let mut bounds = [[0i64; 2]; 2];
    for (lane, &code) in gamma.iter().enumerate() {
        let a = ((-positive - 1) * i64::from(code)).div_euclid(q12);
        let b = (positive * i64::from(code)).div_euclid(q12);
        let (lower, upper) = (a.min(b), a.max(b));
        statement.update(lower.to_le_bytes());
        statement.update(upper.to_le_bytes());
        for (range, row) in bounds.iter_mut().zip(rows) {
            let code = i64::from(row[lane]);
            let (a, b) = (lower * code, upper * code);
            range[0] += a.min(b);
            range[1] += a.max(b);
        }
    }
    for ((digest, [lo, hi]), units) in row_digests.into_iter().zip(bounds).zip(LIMITS) {
        let limit = (units << 24) as i64;
        if lo < -limit || hi > limit {
            return Err(Error::Domain);
        }
        statement.update(digest);
        statement.update(lo.to_le_bytes());
        statement.update(hi.to_le_bytes());
        statement.update(limit.to_le_bytes());
    }
    if <[u8; 32]>::from(statement.finalize()) != CERTIFICATE {
        return Err(Error::Context);
    }
    Ok(bounds)
}
