# Reuse common-row speculative attention

`SharedLayerPlan(reuse_attention=True)` opts into a three-query batch for
shared-prefix lookahead. The default retains the two-branch attention batch;
serial execution uses its existing schedule. Set the option with
`dataclasses.replace(layer, reuse_attention=True)` and use the same layer plan
for preprocessing admission and execution.

## Matched WAN results

[Two decisions](pair-rtt30.json) and [16 decisions](rtt30.json), generated
two-layer width-four binary decoder. All arms use zero-square scores, exact
reciprocal lookup, budgeted exact floors, and four native preparation threads.
Each request uses one peer session over the native TCP pacer: 15 ms delay
per direction (30 ms RTT), shared 100 Mbps download and 40 Mbps upload per
party. Each row is one measurement.

| Decisions | Attention | Duplex exchanges | TCP bytes each way | Floor elements/party | Material body bytes/party | Prep (s) | Online (s) | Decisions/s incl. prep |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Control | 62 | 26,339 | 806 | 1,088,616 | 0.023 | 1.039 | 1.883 |
| 2 | Reuse | 62 | 25,129 | 752 | 1,030,312 | 0.035 | 1.043 | 1.856 |
| 16 | Control | 701 | 376,983 | 14,064 | 2,717,900 | 2.118 | 11.958 | 1.137 |
| 16 | Reuse | 678 | 330,589 | 11,728 | 2,602,426 | 1.718 | 11.617 | 1.200 |

For 16 decisions, reuse saves 23 exchanges, 12.3% of peer TCP bytes,
and 4.2% of material body bytes per party. Core Beaver elements fall from
7,176 to 5,736; reciprocal comparisons fall from 5,984 to 4,576. Batching
preserves the dependency graph. The smaller shapes let the unchanged budget
planner fit 114 direct floors instead of 91, saving one exchange each.
Key bytes per party rise from 2,086,796 to 2,089,258 as the planner spends
part of the savings on direct tables. The two-decision request fits all 37
direct floors in both arms; it saves material and TCP bytes, with no round
savings and slightly slower measured throughput.

Every token and every committed K/V word at each prefix matched independent
integer greedy replay. The 16-decision request returned `[0, 1]` eight times
with the same 128 final K/V words in both arms. Preparation timers cover
local issuance and expansion. Online timers exclude the initial peer
handshake and correctness verification. Only peer traffic is shaped; the
dealer is local and material delivery is outside the timing.

## Why the rows agree

Let `K` be the resident history length plus two. The common query reads
history and the common K/V row, with `K - 1` visible keys; each candidate reads
the same history and common row plus its own K/V row, with `K` visible keys.
Both control common queries have identical visible inputs. The new batch
contains that query once and the two distinct candidate queries. Its one
padded score position has zero contribution, including the polynomial's
constant term. It keeps the existing tiled multiplication and floor order.

The original score, signed-gap and reciprocal certificates apply to the same
visible row domains. The zero-square test is unchanged. Newton initialization
uses the same `K - 1` and `K` counts; lookup retains the two-lane certificate
and evaluates the short row's thresholds once and the long row's twice.
The candidate with the winning token still determines which K/V shares commit.
No preprocessing slots are replayed; the runner burns in-flight and remaining
inventory and invalidates resident state on cancellation.

## Reproduce

Use checkout Python and the [existing native install](../native-prep/README.md#reproduce).
Run once for each `--decisions` value (`2`, `16`):

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
assert "target/native-prep-installed/pllm" in pllm._native.__file__
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_attention_reuse", run_name="__main__")
' --decisions 16 --rtt-ms 30 --native-threads 4
```

Run the regressions against that same extension:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
assert "target/native-prep-installed/pllm" in pllm._native.__file__
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared*.py tests/test_wan*.py
```
