# Compact exact RMSNorm in generated private feedback

Compact RMSNorm passed two private decisions at widths **32, 64 and 128**,
where the original staircase refused the raw sum domain. Every measured run
matched both tokens and every committed K/V word at both prefix lengths
against the existing greedy integer oracle. Width 128 used 14,302 floor
elements and came within 3,623 key bytes per party of the 2 MiB cap. All three
wider 16-decision quotes still refused at the aggregate floor-element cap.

## Contract and API

For width `w`, fixed-point scale `S`, and a declared input bound `B`, the
original statistic is `epsilon + floor(U*c/D)`, where
`U = sum(floor(x_i*x_i/S))`, `D = S * 2**ceil(log2(w))` and `c = round(D/w)`
(ties to even). Thus `0 <= U <= M = w * floor(B*B/S)` for every admitted row.
The [original width sweep](../scaling/README.md) hit the raw staircase's
`M <= 1023` limit at width 32 (`B=92`, `M=1056`) and at the first norm at
widths 64 and 128 (`B=80`, `M=1600` and `3200`).

The compact schedule reduces the already-rounded ratio `c/D` by its common
power of two to `a/2**k`. It computes the same exact floor in one scalar
operation per row, then indexes the inverse staircase on that secret-shared
mean. For power-of-two widths, `a=1` and `k=log2(w)`; other widths retain the
original rounded coefficient. The SDK checks the raw sum and reduced product
against the strict signed gap and caps the certified mean index
`L = floor(M*a/2**k)` at 1023. In the wider fixtures, the four norms have
`B = 80, 82, 90, 92` and index maxima `25, 26, 31, 33` at every width.

The SDK enumerates `0..L`, replaying the original integer tangent and Newton
floors at `epsilon + index`. Only changes in the inverse are evaluated online.
With `s = bit_length(L)`, each signed floor `floor((index-threshold)/2**s)`
is `-1` below its threshold and `0` at or above it, so weighting by consecutive
inverse differences and adding the last value recovers the original inverse
exactly. Constant tables skip both scalar mean and staircase floors. The
normalization and gamma floors, weight-factor cancellation, calibration
interval, signed-gap checks, FSS shift limit, opening cap and material caps
stay in force. Bounds are public contracts on admitted inputs, as before.

- Layer plans opt in with `SharedLayerPlan(..., staircase_norm=True,
  compact_norm_staircase=True)`.
- Standalone callers pass `refine_inverse=True, staircase=True,
  compact_staircase=True` to both `RMSNormApproximation.exact_truncation_schedule`
  and `NetworkSharedRMSNorm`. `RMSNormApproximation.staircase_output_bound`
  accepts the same `compact_staircase` option.
- SDK benchmark: `pllm.metrics.shared_norm_scale_probe.run_shared_norm_scale_probe()`.

## Two-decision measurements

[Raw JSON](rtt30.json), one run per arm, generated two-layer fixture, binary
feedback, 30 ms RTT, native shared TCP pacer enforcing 100 Mbps download /
40 Mbps upload per party, four native point-preparation threads. Both arms
use the same weights, prompt, zero-square attention scores, exact reciprocal
lookup and budgeted exact floors. One-use material is issued offline by the
test dealer. Timings separate local material preparation from the peer
online path; handshake, oracle checks and dealer delivery are outside those
timings.

| Width | Staircase index | Floors (elements) | Exchanges | Peer TCP bytes each way | Key bytes/party | Material bytes/party | Prep (s) | Online (s) | Decisions/s online |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Raw sum | 806 | 62 | 26,339 | 1,059,552 | 1,088,616 | 0.035 | 1.044 | 1.91 |
| 4 | Compact mean | 818 | 66 | 27,411 | 903,264 | 932,616 | 0.035 | 1.101 | 1.82 |
| 8 | Raw sum | 1,282 | 62 | 35,578 | 1,914,816 | 1,964,232 | 0.067 | 1.066 | 1.88 |
| 8 | Compact mean | 1,294 | 66 | 36,650 | 1,550,016 | 1,599,720 | 0.055 | 1.114 | 1.79 |
| 16 | Raw sum | 2,174 | 65 | 53,995 | 2,095,503 | 2,185,884 | 0.287 | 1.104 | 1.81 |
| 16 | Compact mean | 2,186 | 68 | 54,912 | 1,673,904 | 1,764,168 | 0.253 | 1.145 | 1.75 |
| 32 | Compact mean | 3,958 | 73 | 91,461 | 2,010,528 | 2,185,512 | 0.643 | 1.233 | 1.62 |
| 64 | Compact mean | 7,430 | 78 | 163,311 | 1,910,016 | 2,256,168 | 1.545 | 1.351 | 1.48 |
| 128 | Compact mean | 14,302 | 101 | 309,176 | 2,093,529 | 2,838,879 | 3.738 | 1.813 | 1.10 |

Raw-sum arms at 32, 64 and 128 refused at numeric scheduling or fixture
construction before material issuance. At common widths the compact arm
used less key material and took 3–4 more exchanges. Wide compact arms all
returned `[0, 1]` and verified 128, 256 and 512 committed K/V words,
respectively. At width 128 the combined local-prep plus online throughput
was 0.36 decisions/s.

## Unissued 16-decision quotes

Stock preflight uses the real SDK schedule and the original caps of 16,384
floor elements, 2 MiB of keys and 8 MiB of stock body per party. A stock
admission is a quote, not full mixed-material admission. No 16-decision
correlations were issued.

| Width | Raw sum | Compact mean |
| ---: | --- | --- |
| 4 | Stock admitted: 14,064 floors | Stock admitted: 14,160 floors |
| 8 | Opening cap: 20,112 floors | Opening cap: 20,208 floors |
| 16 | Opening cap: 29,484 floors | Opening cap: 29,580 floors |
| 32 | Raw sum domain | Opening cap: 47,772 floors |
| 64 | Raw sum domain | Opening cap: 80,900 floors |
| 128 | Raw sum domain | Opening cap: 143,884 floors |

## Reproduce

Use checkout Python with the installed extension per
[native point preparation](../native-prep/README.md#reproduce):

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_norm_scale", run_name="__main__")
' --native-threads 4 --rtt-ms 30
```

Add `--quotes-only` for admission without issuance or transport.

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_norm_scale.py tests/test_shared_norm_staircase.py \
  tests/test_shared_norm_probe.py tests/test_shared_layer_probe.py \
  tests/test_shared_feedback_probe.py tests/test_shared_scaling.py tests/test_shared_sustained.py
```

71 tests passed. New coverage includes arithmetic endpoints and change-point
neighbors, non-power-of-two coefficient rounding, signed gamma, calibration,
signed-gap and table/peer caps, and exact private token and KV parity at all
three target widths.
