# Global allocation for client-light shared inference

## Results

Global allocation matched greedy exchange counts at the same key target.
At 32 decisions it saved 432 key bytes per holder at 1.8 MiB; that did not
improve throughput in this sample. Default greedy bought fewer exchanges
with the larger 2 MiB allowance. The 55-exchange target is impossible for
these split-byte schedules: fixed exchanges alone total 60 per pair.

| Decisions | Allocation | Key bytes/holder | Body bytes/holder | Peak/pair | Total exchanges | Dealer TCP s | Online s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Greedy default | 1,452,232 | 1,732,296 | 60 | 480 | 0.771 | 8.474 |
| 16 | Greedy 1.8 MiB | 1,452,232 | 1,732,296 | 60 | 480 | 0.733 | 8.487 |
| 16 | Global 1.8 MiB | 1,452,232 | 1,732,296 | 60 | 480 | 0.726 | 8.470 |
| 16 | Global 1,600,000 B | 1,452,232 | 1,732,296 | 60 | 480 | 0.727 | 8.687 |
| 32 | Greedy default | 2,095,892 | 2,969,592 | 82 | 1,271 | 1.277 | 22.867 |
| 32 | Greedy 1.8 MiB | 1,887,392 | 2,773,944 | 87 | 1,390 | 1.138 | 25.273 |
| 32 | Global 1.8 MiB | 1,886,960 | 2,773,512 | 87 | 1,390 | 1.140 | 25.252 |
| 32 | Global 1,600,000 B (infeasible; used minimum) | 1,832,048 | 2,724,432 | 91 | 1,456 | 1.117 | 26.107 |

Every measured token and committed KV prefix matched the independent
integer oracle. Each arm used a fresh one-use inventory and one peer
session. The generated two-layer width-four fixture used fused scores,
indexed reciprocals, common attention reuse, and split-byte wide floors
in each arm. The SDK paced dealer delivery and peer traffic at 30 ms RTT
and shared 100 Mbps download / 40 Mbps upload per party. One sample per
row; online time excludes handshake, preprocessing, and oracle checks.
The JSON field `estimated_dealer_payload_seconds` is a bandwidth estimate;
the table uses measured SDK paced TCP times.

The 32-decision quote has 15,776 floor elements and its minimum key material
exceeds the 1,600,000 B target by 232,048 B. The 48-decision request was
refused before issuance in every arm: 28,272 floor elements and a 3,688,744 B
minimum key quote per holder, exceeding the hard caps by 11,888 elements
and 1,591,592 B. Lookup keys alone are 2,599,456 B at 48 decisions. Those
numbers are public schedule lower bounds; there is no 48-decision WAN sample.

SDK outputs: [16 decisions](rtt30-16.json), [32 decisions](rtt30-32.json),
[48 decisions](admission-48.json). Regression command below: **73 passed**.

## API

Use the existing adaptive path with its normal residual admission limits. Pass
the same public stages and bound lookup schedule to the policy scope:

```python
from pllm.runtime.shared_adaptive import AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_global import GlobalFloorSchedule

geometry = GlobalFloorSchedule.from_wide_steps(wide_steps, lookups=lookups)
policy = AdaptiveComparisonPolicy(key_target_bytes=1_600_000)
with adaptive_comparison_policy(policy, global_schedule=geometry):
    # Call the existing SDK adaptive dealer with the same wide steps and
    # CycleLookups residual opening, key and material-body budgets.
    ...
```

In global mode, `key_target_bytes` includes reserved lookup material. Use
`GLOBAL_KEY_TARGET_BYTES` for 1,887,436 bytes per holder (1.8 MiB rounded down),
or explicitly choose up to the 2 MiB hard cap. If the quote cannot fit even
the minimum-key encoding within the target, the allocator
uses that minimum key allowance, provided it still fits the hard caps.
Pass `wide_arithmetic=True` to the geometry builder when the existing wide
preparer selects one-opening arithmetic for 16-bit slots. Default adaptive
allocation stays greedy.

## Objective and bounds

Public stage geometry counts fixed products, lookup, wide and carry-tree
openings, and the first opening for each short floor. A packed short floor
adds one exchange; dense and compact short floors each save it. Selection
minimizes peak exchanges per pair, then total exchanges, then the existing
estimated cost (dealer and holder CPU, openings, and delivery over one
shared dealer upload bucket). Key and material-body bytes break further ties.
All decisions select a whole slot and feed the original admission and
one-use issuance. Opening, key and body caps remain 16,384 elements,
2 MiB and 8 MiB, respectively.

For the current short encodings the minimum-key choice also minimizes body
bytes. This certifies feasibility at a given cap; hard-cap refusals cannot
be bypassed by searching. If even `short_key_limit + 33 * short_lanes` fits
the short body residual, body cannot bind. In that case, sort each stage's
minimum-key promotions and find the smallest peak whose required
promotions fit. Spending the remaining key allowance on the cheapest
optional promotions gives the maximum possible total savings at that
peak. This seed guarantees both exchange objectives independent of the
cost search. With a binding body cap, the minimum-material choice is a
feasible seed and the dynamic program searches improvements.

The deterministic dynamic program retains at most 128 states per short
floor, generating at most 384 candidates at each step. It deduplicates
prefixes with identical bytes and exchange counters, preserving the cheaper
one; when the frontier exceeds its limit, it keeps best-ranked and low-resource
prefixes. It is exact if no frontier is trimmed. A trimmed frontier gives
no proof of optimal estimated cost, and no exchange optimality proof when
body binds. The search uses `O(N · B log B + S · B)` state operations with
`N ≤ 4096` short floors, `S ≤ 4096` stages and `B = 128`. Packed choice
integers use up to `2N` bits each and are copied on extension. The seed
sorts at most `N` promotions and uses `O(S log R)` prefix-sum lookups,
where `R` is the maximum rounds per stage.
Tests compare the full objective with small exhaustive searches, exercise
frontier truncation, and verify admission refuses overcap requests before
issuing any material.

## Reproduce

Use checkout Python with an already installed native extension exposing
`_ArithmeticDcfExecutor` and `_PointPrefixExecutor`. This run used
`target/next-six.iknhKu4H/native-installed/pllm`; the install directory named
in [native arithmetic](../native-arithmetic/README.md) was absent.

```sh
export PLLM_NATIVE_INSTALL=target/next-six.iknhKu4H/native-installed/pllm
for decisions in 16 32 48; do
  PYTHONPATH=python .venv/bin/python -c '
import os, pathlib, pllm, runpy
root = pathlib.Path(os.environ["PLLM_NATIVE_INSTALL"]).resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_global", run_name="__main__")
' --decisions "$decisions" --rtt-ms 30 --threads 4
done
```

```sh
PYTHONPATH=python .venv/bin/python -c '
import os, pathlib, pllm, sys
root = pathlib.Path(os.environ["PLLM_NATIVE_INSTALL"]).resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_global.py tests/test_shared_adaptive.py \
  tests/test_shared_wide_truncation.py tests/test_shared_native_arithmetic.py \
  tests/test_shared_cycle.py
```
