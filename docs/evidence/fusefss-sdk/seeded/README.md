# Seeded offline Beaver product batches

This experiment compares two local dealer delivery formats for the same
protected element-wise ring product. It covers Beaver triples usable by
FuseFSS's ring backend (including ring50). It does not change FuseFSS's
composition or production routing, compress FSS keys, or reroute online work.

## Owners and trust

The existing `shared_wide_product::ring` owns OS-random unseeded issuance and
the exact `TripleShare::open` and `TripleShare::finish` arithmetic. The new
`shared_wide_product::preprocessing` module owns dealer records, expansion,
and consuming batch transitions. The existing prepared-stage `MaskRows` and
offset-input `seeded_share` are for input masks (their supported packed widths
end at 32); neither supplies the correlated product share required here. The
new component uses the repository's AES-256 counter-expansion pattern with a
separate namespace.

An honest trusted offline dealer samples two independent 32-byte seeds, one
per holder per batch, and a fresh issuance nonce. The PRG key binds the holder
role, plan, session, operation, first tensor index, issuance nonce, mode, ring
width and batch size; lane counters are disjoint. Each seed expands to three
provisional ring words per lane. The dealer sends only Holder 1 the correction
`(a0+a1)*(b0+b1) - c0 - c1 mod 2^k`. Holder 1 adds it to its provisional `c1`.
Neither holder receives the other seed, and each must keep its material and
output shares separate. The dealer must not retain material or participate in
online openings. The two holders must not collude.

The current API hands off opaque, move-only owners in process. It has no
public raw import/export, remote delivery, durable replay ledger, authenticated
transport, or malicious-party checks. Material cannot be re-expanded or
opened with a second input through the API: each stage consumes its owner,
including failure, and finishing rejects foreign-issuance and same-holder
openings. Dropping an owner retires unused material. Secret packet, triple,
opening, and output vectors use zeroizing storage. The local synthetic probe
owns both parties to check reconstruction against a clear `u128` oracle;
the SDK report contains only counters and timings.

## Reproduce

From the repository root, with the wheel built and installed using the standard
Maturin workflow in `CONTRIBUTING.md`:

```sh
python -m pytest -o pythonpath= tests/test_seeded_product.py
python examples/benchmarks/client_light_seeded.py --samples 11
```

Both arms use the same fresh input shares within each sample, identical online
product code, and independently issued dealer material. Alternating arm order
reduces order bias. The benchmark reports median issue cost (including entropy
and record construction), per-holder expand cost (ordinary decode in the
unseeded arm), combined expand cost, and local online product cost. Synthetic
input sharing and the oracle are outside those intervals. Timings do not
represent WAN, authenticated delivery, process isolation, or a full model.

Each encoded holder record includes a 40-byte header. Unseeded records contain
three little-endian `u64` shares per lane per holder; seeded records carry two
32-byte seeds across the holders and one little-endian `u64` correction per lane
on Holder 1. These widths stay fixed for both tested rings. Total offline
encoded bytes are therefore `80 + 48*n` unseeded and `144 + 8*n` seeded.
The seeded singleton is 24 bytes larger; aggregate savings begin at two lanes.
These are actual encoded record lengths without transport overhead.

## Local results

Eleven matched samples per arm on macOS ARM64, using the installed release
wheel (Rust 1.85.1, Python 3.13). Each column compares unseeded → seeded.
Full results, including each holder's bytes and expansion time, are in
[`local.json`](local.json).

| Ring bits | Lanes | Encoded bytes | Dealer issue (µs) | Both holders expand (µs) | Online product (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1 | 128 → 152 | 1.88 → 3.42 | 0.13 → 0.83 | 0.17 → 0.17 |
| 50 | 2 | 176 → 160 | 2.63 → 3.46 | 0.17 → 0.83 | 0.13 → 0.13 |
| 50 | 16 | 848 → 272 | 12.38 → 3.54 | 0.54 → 1.08 | 0.50 → 0.50 |
| 50 | 256 | 12,368 → 2,192 | 181.00 → 6.21 | 6.63 → 5.08 | 6.75 → 6.50 |
| 50 | 4,096 | 196,688 → 32,912 | 2,878.33 → 48.67 | 103.08 → 68.79 | 103.92 → 104.42 |
| 64 | 1 | 128 → 152 | 1.88 → 3.38 | 0.08 → 0.83 | 0.08 → 0.13 |
| 64 | 2 | 176 → 160 | 2.58 → 3.46 | 0.17 → 0.83 | 0.13 → 0.13 |
| 64 | 16 | 848 → 272 | 12.38 → 3.54 | 0.54 → 1.08 | 0.50 → 0.50 |
| 64 | 256 | 12,368 → 2,192 | 180.67 → 6.25 | 6.63 → 5.04 | 6.50 → 6.58 |
| 64 | 4,096 | 196,688 → 32,912 | 2,892.79 → 48.71 | 103.21 → 68.75 | 102.67 → 103.58 |

Both arms matched the exact oracle for 96,162 products per arm, including
64,064 wraparound cases. At 4,096 lanes seeded delivery saves 83.3% of encoded
bytes. The current unseeded comparator uses the ring owner's per-triple
OS-random issuance, so the dealer timing also reflects the reduction in
entropy calls.
