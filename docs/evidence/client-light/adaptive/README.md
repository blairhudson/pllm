# Adaptive exact-floor allocation

`prepare_shared_steps(..., truncation="adaptive")` opts in. Dealers can call
`prepare_wide_steps(..., adaptive_comparisons=True, for_delivery=True)` and
pass the result to `packetize_wide_preparation()` like the compact arm.
An `adaptive_comparison_policy(AdaptiveComparisonPolicy(...))` scope can
tune the public key target, duplex opening time, dealer rate, and comparison
CPU profile. The default uses a 2 MiB target, a 16 ms duplex opening, and a
5 MB/s dealer upload shared across both holder deliveries.

## Selector

The existing `_compact_short_floors` starts with packed Boolean comparisons
and buys one saved exchange per upgraded short slot, cheapest additional
key bytes first. It stops at half the stock key quote or the hard key cap,
whichever is lower. It always chooses the smaller direct encoding, even
when a slightly larger table would avoid compact DCF evaluation. At 16
decisions with attention reuse this leaves 1,320,094 B of the 2 MiB cap unused.

Adaptive reserves core products, wide floors, and unmodified tree floors,
then starts each short slot with its least expensive key body. It ranks
upgrades by estimated time saved relative to their demand on the remaining
key and issued material budgets. The estimate includes the saved duplex
exchange, both roles' CPU cost, and the additional encoded bytes through
the dealer's shared upload. It distinguishes packed keys' wire bodies from
their expanded READY prefixes and uses retained body size to break equal
scores. The planner can leave spare budget when a direct slot's extra CPU
and transfer would cost more than the exchange it saves. Choice is at
whole-slot granularity; the heuristic does not claim a global optimum.

The 2 MiB key, 8 MiB issued material, and 16,384 floor element caps still
apply before issuing material. Stage, identifier, shape and commitment
checks still apply. All three encodings and their one-use retirement reuse
the existing reference runtime and dealer codec.

[Local CPU calibration](local-cpu.json): medians over nine 128-lane batches
at each shift (1–10). Rates include fresh dealer issuance and evaluation
by both roles; packed rates also include both dealer-local and holder
expansion. Dense/DCF holder processing and all network transfer are
outside this calibration. The default profile rounds an initial run of this
calibration; no private inputs or live timing enter the allocation.

## Shaped sustained measurements

Each arm uses `measure_sustained_arm` on the same generated two-layer
width-four binary decoder, with zero-square scores, reciprocal lookup,
shared-prefix attention reuse, and four native point-preparation threads.
Peer TCP runs at 30 ms RTT and 100 Mbps down / 40 Mbps up per party. Each
arm matches every token and every KV prefix against the independent
integer oracle; the compact and adaptive arms also agree with each other.

[16 decisions, three adaptive key targets](rtt30-16.json):

| Arm | Duplex exchanges | Direct floors | Keys B/party | Issued B/party | READY B/party | Local prep s | Online s | Prep + online TPS | Dealer payload est. s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 633 | 159 | 777,058 | 1,291,504 | 1,172,322 | 0.369 | 10.871 | 1.423 | 0.517 |
| Adaptive 1 MiB | 569 | 223 | 1,047,764 | 1,546,802 | 1,437,858 | 0.408 | 9.813 | 1.565 | 0.619 |
| Adaptive 1.5 MiB | 513 | 279 | 1,571,750 | 2,043,338 | 1,985,546 | 0.438 | 8.857 | 1.721 | 0.817 |
| Adaptive 2 MiB | 507 | 285 | 1,768,216 | 2,233,630 | 2,187,198 | 0.433 | 8.765 | 1.739 | 0.893 |

At 16 decisions, the 2 MiB target removes 126 successive exchanges, with
the same 11,728 floor elements. Charging the estimated dealer payload
alone alongside local preparation and online execution gives 1.585 vs
1.361 TPS for compact. At 1.5 MiB that estimate is 1.582 TPS with
196,466 B fewer keys per party.

[Two decisions](rtt30-2.json) and [20 decisions](rtt30-20.json) compare
compact with the default adaptive policy. Tokens and KV digests also agree
across these and the 16-decision response over every shared prefix.

| Decisions | Arm | Duplex exchanges | Floor elements | Keys B/party | Prep + online TPS | TPS incl. dealer payload est. |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Compact | 91 | 752 | 45,108 | 1.253 | 1.229 |
| 2 | Adaptive | 62 | 752 | 149,197 | 1.714 | 1.616 |
| 20 | Compact | 778 | 16,064 | 1,076,820 | 1.420 | 1.351 |
| 20 | Adaptive | 643 | 16,064 | 2,096,008 | 1.723 | 1.574 |

The local prep column includes issuance and local expansion. The online
column excludes handshake and oracle checks. The dealer payload column is
an estimate (`2 * admitted_body_bytes / 5_000_000`); it does not account for
codec-specific fixed control/framing bytes, relay setup, or holder
expansion. READY and issued bytes are payload counts, not RSS. These runs
measure peer transport; the full replenished cycle requires separate
measurement.

## Reproduce

Use checkout Python and the [existing native install](../native-prep/README.md#reproduce).
Run the 16-decision comparison as shown; at `--decisions 2` or
`--decisions 20`, add `--key-target-kib 2048` to compare the default with compact.

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
assert "target/native-prep-installed/pllm" in pllm._native.__file__
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_adaptive", run_name="__main__")
' --decisions 16 --rtt-ms 30 --native-threads 4

PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_adaptive --calibrate
```

89 regressions passed, including cost-sensitive selection, hard-cap
rejection before any issuance, all four encodings through the dealer codec,
material replay refusal, and sustained token/KV prefix parity:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
assert "target/native-prep-installed/pllm" in pllm._native.__file__
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_adaptive.py tests/test_shared_wide_truncation.py \
  tests/test_shared_compact_fss.py tests/test_shared_arithmetic_fss.py \
  tests/test_shared_sustained.py tests/test_shared_cycle.py
```
