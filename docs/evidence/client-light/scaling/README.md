# Generated private-feedback scaling

Five two-decision requests passed exact token and committed KV parity.
At depth 2, width 16 produced 1.89 decisions/s online and came within
1,649 bytes per party of the 2 MiB key cap. At width 4,
depth 8 required 283 exchanges and produced 0.44 decisions/s online.
The first refused width was 32, where the RMSNorm staircase sum exceeded its
numeric domain. With 16 decisions, every larger shape that passed numeric
scheduling hit the aggregate floor-element cap during stock preflight.

## Measured pairs

[Raw benchmark output](rtt30.json), one run per case, 30 ms RTT, native TCP
pacer enforcing shared 100 Mbps download / 40 Mbps upload per party, four
native point-preparation threads. Every arm uses zero-square scores, the exact
reciprocal lookup and budgeted exact floors; each issues one-use material
before opening its single peer session.

| Width × depth | Floors (elements) | Exchanges | TCP bytes each way | Key bytes/party | Material bytes/party | Prep (s) | Online (s) | Decisions/s online | Decisions/s prep + online |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 2 | 806 | 62 | 26,339 | 1,059,552 | 1,088,616 | 0.022 | 1.058 | 1.89 | 1.85 |
| 8 × 2 | 1,282 | 62 | 35,578 | 1,914,816 | 1,964,232 | 0.058 | 1.042 | 1.92 | 1.82 |
| 16 × 2 | 2,174 | 65 | 53,995 | 2,095,503 | 2,185,884 | 0.228 | 1.060 | 1.89 | 1.55 |
| 4 × 4 | 1,945 | 126 | 55,621 | 2,026,734 | 2,097,393 | 0.255 | 2.042 | 0.98 | 0.87 |
| 4 × 8 | 4,301 | 283 | 119,408 | 2,088,363 | 2,249,889 | 0.939 | 4.583 | 0.44 | 0.36 |

On the width sweep, larger comparison tables raise key costs before online
time visibly diverges. Width 16 has only 1,649 key bytes per party left and
uses 34 direct floor slots versus 37 at widths 4 and 8. Greater depth adds
sequential exchanges and consumes the key allowance across more layers.
Times exclude schedule construction, verification, input sharing, dealer
delivery and the separately measured handshake. These are generated inference
measurements with one in-process test dealer; only peer TCP is shaped.

The 4 × 2 arm preserves the [sustained pair baseline](../sustained/shared-budgeted-pair-rtt30.json):
both tokens, both KV digests, floor count, exchanges and material bytes
match. The measuring SDK independently recomputes each greedy prefix and
checks every decision and every committed K/V word, as well as material
consumption and WAN accounting. The five arms committed 16, 32, 64, 32 and
64 K/V words respectively. Depth 8 returned `[1, 0]`; the other measured arms
returned `[0, 1]`.

## Admission and first binding constraint

| Width × depth | Two decisions | 16-decision stock quote |
| --- | --- | --- |
| 4 × 2 | Measured | Pass: 14,064 floor elements, 1,874,624 stock key bytes/party |
| 8 × 2 | Measured | Refused: 20,112 floor elements |
| 16 × 2 | Measured | Refused: 29,484 floor elements |
| 32 × 2 | Refused: layer 2 post-attention RMSNorm | Same numeric refusal |
| 64 × 2 | Refused: layer 1 pre-attention RMSNorm | Same numeric refusal |
| 128 × 2 | Refused: layer 1 pre-attention RMSNorm | Same numeric refusal |
| 4 × 4 | Measured | Refused: 30,344 floor elements |
| 4 × 8 | Measured | Refused: 64,424 floor elements |

The staircase enumerates the public sum of squared-coordinate floors.
Its existing maximum is 1,023 (10 bits). At width 32, layer 2's
post-attention bound is 92 at scale 256: `32 * floor(92² / 256) = 1,056`.
Widths 64 and 128 exceed the same guard before layer 1 attention at bound
80 (1,600 and 3,200). This precedes session-material sizing.

Stock quotes build the real schedule and call the same exact-session
admission used before mixed preprocessing. They enforce the 16,384
aggregate floor-element, 2 MiB key and 8 MiB stock body caps without issuing
masks, keys or triples. The first SDK resource refusal for the four
numerically valid larger 16-decision plans is the aggregate opening
budget; quoted floor demand counts the whole request. A stock pass is one
required check: mixed admission also charges core triples and table
replacements before issuing correlations. The sweep does not issue 16-decision
material; the [existing 4 × 2 run](../sustained/shared-budgeted-16-rtt30.json)
measured full budgeted admission at that horizon.

## Fixture limits

- At depth 2, wider projections mix alternating input coordinates from
  adjacent four-channel groups, preserving the original per-row L1 weight
  bounds. Prompts and embeddings vary by group. Hidden width, MLP intermediate
  size (1.5× hidden width) and per-head dimension (half hidden width) grow
  together. Query-head count stays at two and KV-head count at one, matching
  the independent scalar oracle's one-KV-head limit. This tests KV widening
  within a head and bounded sparse mixing.
- At width 4, deeper stacks preserve the first two layers and append
  fixed-point residual layers with rotated attention projections, attenuated
  residual updates and a quarter-strength post-attention norm weight. The
  calibration interval and numeric guards are unchanged. The public
  layer output bound grows from 168 at layer 2 to 180 at layer 8. In the
  generated fixture, every added layer produces nonzero integer attention
  and MLP residuals and distinguishes candidate KV.
- Vocabulary is binary, the decision head compares two output coordinates,
  and the initial prompt is one row. These generated stacks do not benchmark
  dense trained projections, multi-KV-head geometry, or large-vocabulary
  feedback.

## Reproduce

Reuse the [native install](../native-prep/README.md#reproduce) with checkout Python:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_scaling", run_name="__main__")
' --native-threads 4 --rtt-ms 30
```

Add `--quotes-only` to skip material issuance and transport. SDK callers
can use `pllm.metrics.shared_scaling_probe.run_shared_scaling_probe()` or
`scaling_fixture(width=..., depth=..., decisions=...)` with
`pllm.metrics.shared_sustained_probe.measure_sustained_arm()`.

Validation: `tests/test_shared_scaling.py` and `tests/test_shared_sustained.py`
passed (16 tests) using checkout Python and the same installed native module.
