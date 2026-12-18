# Compact offline preparation

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_compact_prep --repeats 3
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_compact_prep.py tests/test_shared_dpf.py tests/test_shared_fss_truncation.py tests/test_shared_exact_truncation.py
```

The experiment uses the existing generated width-four layer prefill and decode
and two-layer binary feedback schedules (serial and lookahead), with exact
hybrid-tree truncation. It measures local packet and inventory bodies and offline
wall time, using fresh deals for each arm. No online model or network ran.

## Local results

[Three matched repeats](local.json). Bytes total both holders. Times are medians
from dealer creation through READY, with correctness checks outside the timer.

| Workload | Dense packet | Packed controls | Seeded + packed | READY body, all arms | Dense to READY | Seeded eager to READY | Seeded staged to READY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer prefill + decode | 255,192 B | 248,260 B | 195,466 B | 299,044 B | 1.294 s | 1.266 s | 1.282 s |
| Serial feedback | 241,940 B | 235,268 B | 188,034 B | 282,672 B | 1.205 s | 1.205 s | 1.197 s |
| Lookahead feedback | 506,484 B | 492,644 B | 390,800 B | 591,168 B | 2.262 s | 2.283 s | 2.293 s |

Packing alone cut encoded bytes 2.7–2.8%; seeding plus packing cut 22.3–23.4%.
Staging kept retained bodies about one-third smaller before the offline barrier
than eager READY inventories. After the barrier, body sizes matched. Lookahead
still used 2.08× the encoded bytes of serial feedback and took about 2.22 s for
holder expansion alone. The small timing differences across formats do not show
a consistent speedup. The baseline and compressed arms build the same full
comparison tables; seeded mask issuance still uses the existing reference dealer
before resharing.

**Estimates:** At 40 Mbps upload shared by the dealer's two flows and 100 Mbps
download per holder, ideal delivery serialization for lookahead drops from
101.3 to 78.2 ms, excluding transport framing, propagation, and contention.
The preparation format does not change lookahead's 181 scheduled duplex
exchanges or estimated 64,396 peer opening-body bytes. At 30 ms RTT, the same
schedule's propagation floor remains 2.715 s for two decisions, before
serialization or compute. Compression helps dealer delivery and offline staging
storage; it does not clear either the online propagation or local expansion
budget for sustained 1 token/s on this schedule.

## Format and trust

- Existing reference shares are uint64 arrays: three words per Beaver triple;
  mask/shifted/sign plus low bits for exact Beaver floors; mask/shifted/sign,
  high bits, an arithmetic/Boolean bit pair and one Boolean DPF key per lane for
  FSS floors. A dense key body has a 16-byte root, one 16-byte seed and one
  control byte per level, and one terminal control byte. Packing changes the
  control bytes to `ceil((2b+1)/8)` for a `b`-bit key. It leaves the DPF tree and
  evaluator unchanged. Probabilistic masks use value and shifted shares with
  separate session error accounting and are outside this experiment. Ring DPF
  terminal keys are also outside this experiment.
- Seeding follows the [native seeded Beaver reference](../../../../crates/pllm-garble/src/shared_wide_product/preprocessing.rs)
  in sending one triple-product correction per lane and separate holder seeds.
  This Python schedule-level experiment uses a different, non-interoperable PRG
  and packet. For exact masks it preserves the dealer's clear correlations and
  DPF keys, replaces holder zero's array shares with seed-expanded shares, and
  sends holder one the resulting dense additive/XOR shares. Counts include both
  holder seeds, all corrections, DPF roots, and packet envelopes.
- The trusted in-process dealer sees both shares, has no online role, and must
  deliver a separate packet to each non-colluding holder. The record checksum
  detects corruption under trusted custody; it is not transport authentication.
  Seed expansion assumes the domain-separated PRG is pseudorandom. These
  reference contracts do not imply an OT/VOLE, production-admission, restart
  custody, or secure erasure claim. The test harness alone checks both holders'
  reconstructed triple products, bit/shift correlations, and comparison outputs.
- Staging holds encoded packets until an explicit offline barrier. Eager receipt
  prepares immediately. Both fully expand every comparison table before READY;
  the online inventory API transfers only READY material, once. Storage counts
  logical bodies at these points; Python objects, allocator overhead, transient
  buffers, and peak RSS are outside measurement.
