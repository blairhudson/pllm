# Shared context scaling

**Compact keys plus common-row attention reuse reached 20 consecutive decisions
at 1.426 decisions/s including local preparation. No 32- or 64-decision request
passed whole-response admission.** The [original 30 ms
RTT sweep](rtt30.json) used the SDK native shared TCP pacer, 100 Mbps download
and 40 Mbps upload per party, and four native prefix-preparation threads.

All four arms use the same generated two-layer, width-four binary decoder,
exact zero-square attention, and four-step reciprocal lookup. Lookahead appends
the common row and the privately selected candidate's KV; serial appends one
row. Both reuse the selected KV in one peer session and issue all required
one-use material before opening the connection.

## Integrated sweep

[Matched 30 ms RTT results](rtt30-integrated.json), same 100/40 Mbps profile.
All 11 admitted responses matched every token and KV prefix. Rates include
local preparation and online steps; see [replenished cycles](../cycle/) for
dealer transfer, inventory replacement and cold-start timing.

| Decisions | Method | Reuse | Floor elements | Key bytes/party | Exchanges | Prep + online decisions/s |
|---:|---|---|---:|---:|---:|---:|
| 2 | Budgeted | No | 806 | 1,059,552 | 62 | 1.834 |
| 2 | Budgeted | Yes | 752 | 1,003,912 | 62 | 1.807 |
| 2 | Compact | No | 806 | 48,804 | 92 | 1.216 |
| 2 | Compact | Yes | 752 | 45,108 | 91 | 1.254 |
| 16 | Budgeted | No | 14,064 | 2,086,796 | 701 | 1.118 |
| 16 | Budgeted | Yes | 11,728 | 2,089,258 | 678 | 1.187 |
| 16 | Compact | No | 14,064 | 936,250 | 619 | 1.422 |
| 16 | Compact | Yes | 11,728 | 777,058 | 633 | 1.406 |
| 18 | Budgeted | Yes | 13,910 | 2,093,409 | 787 | 1.145 |
| 18 | Compact | Yes | 13,910 | 928,350 | 705 | 1.421 |
| 20 | Compact | Yes | 16,064 | 1,076,820 | 778 | 1.426 |

At 16 decisions, compact plus reuse cut keys by 62.8% versus budgeted
lookahead. Reuse reduces the stock quote and thus the compact scheduler's
half-quote spending target; the smaller schedule can still need more exchanges.
At 20, budgeted reuse exceeded the stock key limit. Compact admission prices
the chosen encoding before issuance, retaining 2 MiB keys and 8 MiB body per
party. At 22, 32 and 64, even reuse requires 18,216, 29,210 and 72,370 floor
elements respectively against the 16,384 limit. No shorter fallback was timed.

```sh
python -m examples.benchmarks.client_light_context --decisions 2 16 18 20 22 32 64 \
  --rtt-ms 30 --native-threads 4 --truncation budgeted --truncation compact \
  --compare-attention-reuse
```

## Original 16-decision responses

| Arm | Duplex exchanges | TCP bytes each way | Key bytes/party | Body bytes/party | Prep (s) | Online (s) | Online decisions/s | Prep + online decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Budgeted lookahead | 701 | 376,983 | 2,086,796 | 2,717,900 | 2.090 | 12.171 | 1.315 | **1.122** |
| Split-byte lookahead | 792 | 390,657 | 1,952,960 | 2,600,048 | 2.235 | 13.456 | 1.189 | 1.020 |
| Carry-tree lookahead | 840 | 436,209 | 1,874,624 | 2,582,640 | 2.663 | 13.613 | 1.175 | 0.983 |
| Budgeted serial | 1,241 | 384,936 | 2,091,250 | 2,419,942 | 1.296 | 20.783 | 0.770 | 0.725 |

All arms matched fresh integer greedy replay on `[0, 1]` repeated eight times
and every word of all 16 selected KV prefixes. Final history has 128 words and
SHA-256 `7dc41a010303d9d89e3d04a57c636a7fb6ef495635732600fc968bf1093ef943`.
The timed path excludes separate handshake, oracle, scheduling and admission,
input sharing, and dealer delivery. Counting the 0.017 s handshake gives
1.121 decisions/s for budgeted lookahead. Figures are single runs; only party
TCP traffic is shaped.

## Public schedule and first refusal

| Decisions | Schedule | Floor slots | Floor elements | Of which lookup comparisons | Core triples/party | Result |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 16 | Lookahead | 312 | 14,064 | 5,984 | 7,176 | Measured, all three methods |
| 16 | Serial | 624 | 7,664 | 2,992 | 3,616 | Measured, budgeted |
| 32 | Lookahead | 624 | 35,972 | 13,668 | 24,592 | Refused, all three methods |
| 32 | Serial | 1,248 | 19,250 | 6,834 | 12,352 | Refused, budgeted |
| 64 | Lookahead | 1,248 | 90,628 | 21,444 | 90,144 | Refused, all three methods |
| 64 | Serial | 2,496 | 47,842 | 10,722 | 45,184 | Refused, budgeted |

The public plans schedule all six length/mode shapes. The bounded-probability
capacity limit is `P/8 = 8,192` (`P = 65,536`); layer output bounds stay at
90 and 168. Score-square bounds are 9 and 16, both below `2*S = 512`. Lookup
planning accepts every step, with maximum lookup shifts of 7, 8 and 9 bits
at 16, 32 and 64 decisions. Across the sweep, largest logical floor and core
product slots have 744 and 1,024 lanes, respectively.

Each refused row records the same first SDK error:
`exact session aggregate opening budget exceeded`. The stock admission in
`ReferenceDealer.admit_exact_session()` checks cumulative floor lanes before
issuing material. Both wide methods start with this admission in
`prepare_wide_steps()`; the tree arm calls it directly. The floor limit is
16,384; the 2 MiB key and 8 MiB material body budgets remain in force. No budget
was increased and no request was split. The rejected rows show whole-plan
demand before carry expansion; no issued bytes, online exchanges, TPS, or KV
are attributed to those rows. At 32 decisions, lookahead needs to remove at
least 19,588 floor lanes to reach the opening cap. Removing all 13,668 lookup
comparisons alone would still leave 22,304 lanes.

## Reproduce

Use the [prepared native install](../native-prep/README.md#reproduce) with
checkout Python:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_context", run_name="__main__")
' --decisions 16 32 64 --rtt-ms 30 --native-threads 4 \
  > docs/evidence/client-light/context/rtt30.json

PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_context.py tests/test_shared_sustained.py tests/test_shared_wide_truncation.py
```

Tests: 25 passed. The context regressions verify pre-issuance refusal, actual
schedule demand, and token/KV parity for a transformed admitted plan.

For SDK comparisons, each `ContextArm` can select a truncation backend and
transform its own fresh `SustainedFeedbackPlan` before scheduling. The transform
must preserve decision count and lookahead mode. For example, compare
lookahead key tiling against an unchanged control:

```python
from dataclasses import replace

from pllm.metrics.shared_context_probe import ContextArm, run_shared_context_sweep


def retile(plan):
    layers = tuple(
        replace(layer, attention=replace(layer.attention, key_tile_size=16))
        for layer in plan.feedback.layers
    )
    return replace(plan, feedback=replace(plan.feedback, layers=layers))


report = await run_shared_context_sweep(
    decisions=(16, 32, 64),
    arms=(ContextArm("control"), ContextArm("retiled", truncation="budgeted", transform=retile)),
)
```
