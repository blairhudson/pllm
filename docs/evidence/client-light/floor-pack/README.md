# Lossless arithmetic floor key packing

This experiment runs the generated two-layer, width-four, binary-feedback SDK
fixture with prefix attention reuse, compact lookups, the fused norm tail,
native arithmetic and score execution, and two response → retire → refill
cycles per arm. Dealer delivery and peer exchanges both use paced TCP over
100 Mbps download and 40 Mbps upload per party, shared across flows in each
direction, with 30 ms RTT.

The matched arms are `global_wide_fused` and `global_wide_floor_pack`, both
with a 1,600,000-byte soft allocation target. `global_full_wide_fused` is the
2 MiB control. The SDK checks every token and every KV prefix against its exact
integer oracle, plus actual exchanges, network bytes, material consumption and
session retirement.

## Exactness and accounting

Each short arithmetic comparison lane already has one control byte per level,
whose value is in `[0, 3]`. Packing copies every other byte verbatim in lane
order and appends the controls, four per byte, in lane-major then level order.
Decoding extracts each two-bit digit at its original offset and rejects bad
lengths or nonzero unused digits in the last byte. Therefore decoding is an
exact inverse for every valid body, including all short shifts 1–10, arbitrary
seeds, and all 64-bit correction and final words. Python and native evaluators
receive the original bytes, so the existing exact signed-floor behavior holds
over its full admitted domain. This is a representation change; masks and roots
are issued by the existing dealer for each lane and slot, and the affected slots'
codec is bound to the session schedule digest.

For `L` lanes at shift `b`, the control-byte part drops from `L*b` bytes to
`ceil(L*b/4)`. The allocator charges the packed size before issuing material
and can spend the savings on more single-opening floors. The packed body stays
packed on delivery and in READY inventory; it is detached and expanded into a
temporary canonical body at its single local evaluation. READY key and prefix
bytes count dense tables, lookup keys and retained DCF bodies, plus the expanded
prefixes that replace short point keys. Record headers, checksums, TCP framing,
array bytes, and key bytes are accounted separately.

The aggregate caps remain 16,384 floor/lookup elements, 2 MiB key bytes, and
8 MiB material body bytes per holder.

## Results

At 32 decisions, packing met the 1,600,000-byte target with 1,028 B to spare
and saved six exchanges per response. The allocator spent the encoding
savings on more single-opening floors, so issued key bytes rose by 64 B
while the total delivered body fell by 800 B per holder. Full-cycle throughput
was effectively unchanged in this run.

| Arm | Issued = delivered keys / holder (B) | READY keys + prefixes / holder (B) | Dealer TCP / holder (B) | READY body / holder (B) | Duplex exchanges / response | Full-cycle decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_wide_fused` | 1,598,908 | 1,486,996 | 2,431,706 | 2,319,716 | 1,122 | 1.522 |
| `global_wide_floor_pack` | 1,598,972 | 1,488,644 | 2,430,906 | 2,320,500 | 1,116 | 1.523 |
| `global_full_wide_fused` | 2,091,388 | 2,000,308 | 2,893,082 | 2,801,924 | 980 | 1.754 |

All arms used 13,892 floor/lookup elements. Each row's bytes matched on both
holders and across the initial fill and two replacements. Both responses per
arm committed all 32 decisions with exact token and KV-prefix parity, emptied
both inventories, and closed both peers. Each refill used a fresh session.

At two decisions, packed keys used 125,550 B per holder across issuance,
delivery, and READY stock, down from 127,707 B for both controls. All three
arms executed 56 exchanges per response. At 48 decisions, all three refused
before issuance: the fixture needs 24,292 floor/lookup elements.

Raw SDK reports: [2 decisions](rtt30-2.json), [32 decisions](rtt30-32.json),
[48 decisions](rtt30-48.json). The focused suite passed 96 tests, including
native and Python signed-floor execution after packet delivery, canonical
round-trips, malformed records, pre-issuance caps, and one-use retirement.

## Cycle hooks

`global_wide_floor_pack` uses the same settings as `global_wide_fused` with
`pack_short_controls=True` passed to `prepare_wide_steps`. The admission
manifest identifies the packed slots with `_COMPACT_PACKED_CONTROLS`.
Delivery encodes them with the existing direct-arithmetic writer and decodes
them via `ArithmeticComparisons.read_delivery(..., packed_controls=True)`.
`global_wide_floor_pack` leaves 16-bit arithmetic floors on the default
encoding.

## Mixed scores at 48 decisions

On the [mixed48 graph](../cycle/mixed48.json), the new exact allocation targets
48 exchanges per prompt or feedback pair. It starts at the cheapest encoding
for each floor and buys only the cheapest single-exchange upgrades needed at
each step. Both new arms pack the existing 16-bit DCF control bytes as well as
short DCF controls. This saves 6,912 B per party across 576 wide lanes at the
same exchange bound; seeds, correction words and final words round-trip
unchanged.

| Arm | Key target (B/party) | Keys (B/party) | Peak exchanges/pair | Exchanges/response | Decisions/s, replenished |
| --- | ---: | ---: | ---: | ---: | ---: |
| [`global_wide_floor_pack`](mixed48-soft.json) | 1,600,000 | 1,599,710 | 55 | 1,300 | 1.952 |
| [`global_floor_target`](mixed48-exchange-target.json) | 1,600,000 | refused; minimum 1,865,704 | — | — | — |
| [`global_full_floor_target`](mixed48-exchange-target.json) | 2,097,152 | 1,865,704 | 48 | 1,152 | 2.186 |

The 48-exchange arm was **265,704 B per party over the 1,600,000 B target**.
The lower cap refused before issuance. The full-cap arm charged 1,127,099 B
of lookup keys per party and used 11,245 floor/lookup elements. It delivered
2,968,908 TCP stream bytes per holder for each fill, including the 2,968,830 B
material body. Every measured response matched all 48 reference tokens and
KV prefixes, emptied both inventories, and closed both peers. Both benchmark
invocations used 30 ms RTT and the same enforced 100/40 Mbps profile.

Reproduce these two invocations with the native-enabled SDK:

```sh
mixed48_floor() {
  uv run --no-sync python -m examples.benchmarks.client_light_cycle \
    --cycles 2 --decisions 48 --rtt-ms 30 --native-threads 4 \
    --native-arithmetic --native-score --reuse-attention --compact-lookups \
    --fuse-norm-tail --precompute-embeddings --aggregate-equal-scores \
    --prune-certified-qk --indexed-probability --score-encoding packed_feedback \
    --norm-lookup square_inverse_interval --gate-fusion projection_vector "$@"
}
mixed48_floor --method global_wide_floor_pack
mixed48_floor --method global_floor_target --method global_full_floor_target
```

## Reproduce the earlier short-floor comparison

With an installed native extension supporting the existing 16-bit arithmetic
DCF and score bindings:

```sh
uv run --no-sync python examples/benchmarks/client_light_floor_pack.py --decisions 2
uv run --no-sync python examples/benchmarks/client_light_floor_pack.py --decisions 32
uv run --no-sync python examples/benchmarks/client_light_floor_pack.py --decisions 48
uv run --no-sync pytest -q tests/test_shared_floor_pack.py tests/test_shared_compact_fss.py \
  tests/test_shared_global.py tests/test_shared_wide_truncation.py tests/test_shared_native_arithmetic.py
```
