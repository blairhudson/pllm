# Exact attention aggregation for compact feedback

Enable with `dataclasses.replace(plan, compact_lookups=True, aggregate_equal_scores=True)`
on a sustained lookahead plan using reused prefix attention, fused scores, and
indexed reciprocals. The default is off.

## Matched measurements

[Benchmark output](local-wan.json), one run with four native threads in both
arms. Dealer issuance and holder expansion are local. Online measurements
use the same SDK-paced links in every arm: 100 Mbps download and 40 Mbps
upload per party, shared by direction, with 30 ms RTT. Online bytes below are
per direction and exclude the separately reported session handshake.

| Decisions | Arm | Probability floor lanes | Total floor + lookup lanes | Lookup lanes | Core triples |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Compact | 3,264 | 14,276 | 1,892 | 19,152 |
| 32 | Grouped | 1,824 | 12,836 | 1,892 | 14,832 |
| 48 | Compact | 7,200 | 24,868 | 3,988 | 40,248 |
| 48 | Grouped | 3,888 | 21,556 | 3,988 | 30,312 |

Both 48-decision requests exceed the 16,384-lane cap before issuing any
material. Their final attention component is small enough to run separately.

| Online scope | Compact → grouped peer bytes/direction | Compact → grouped exchanges | Compact → grouped online time |
| --- | ---: | ---: | ---: |
| 32 decisions, full request | 663,212 → 578,783 | 1,056 → 1,034 | 18.179 → 17.492 s |
| 32 decisions, final first-layer attention | 19,652 → 9,385 | 10 → 9 | 166 → 144 ms |
| 48 decisions, final first-layer attention | 28,112 → 12,457 | 10 → 9 | 189 → 153 ms |

At 32 decisions, admitted material bodies shrink from 2,931,092 to 2,775,260
bytes per holder and encoded records from 2,924,254 to 2,768,422. The adaptive
floor allocator continues to spend near the key cap: total admitted keys and
tables are 2,096,788 and 2,096,152 bytes per holder, respectively. The final
attention probability floor shrinks from 192 to 12 lanes at 32 decisions
and from 288 to 12 at 48. Lookup work does not decrease in either arm.
Local 32-decision dealer issue and encode took 0.424 s compact and
0.632 s grouped in this run; these single-run timings do not establish a
preparation speedup.

Each admitted full request matches the independent integer oracle for all
32 decisions and every committed KV prefix, closes both peer sessions, and
depletes both READY inventories. Both isolated attention shapes also match
the signed integer oracle. Focused tests additionally exercise tiled products,
divergent scores, public embedding precomputation, denominator multiplicity,
and cancellation after claiming grouped multiplication material.

## Exactness and scope

At layer zero after the prompt pair, the compact score certificate checks the
same exact row-local QKV projection used by public embedding precomputation.
For each head it exhausts the four public binary Q/K pairs and requires equal
exponentials after the original signed score floors. A divergent head keeps the
original compact path. The initial prompt pair and later layers run unchanged.

The private prompt column stays separate. Let `m` be the count of visible
nonprompt keys, `e` their common exponential, and `r` the reciprocal selected
using the original denominator. The grouped denominator is `e_prompt + m*e`
with `m = K-2` for the common row and `K-1` for each candidate row. The unchanged
probability floor gives `p = floor(e*r/scale)`. Since every member has exactly
that integer `p`, its combined contribution is `p * sum(V)` in the ring, with
the padded candidate column omitted from the common-row sum. The final signed
value floor runs once on the unchanged numerator. This rearrangement uses only
local share operations and the existing one-use masked products and floors.

Prompt-score processing, QK products, reciprocal lookup descriptors and
full-domain bounds, and committed KV layout are unchanged. Admission binds the
changed probability and value-product shapes under the same 16,384 floor/lookup,
2 MiB key, and 8 MiB material body limits per holder.

The certificate is for one public group in binary lookahead. A larger public
candidate set needs a proof over every reachable Q/K pair (quadratic in the
set size if exhaustive) and public, fixed membership for each grouped lane.
Particular token histories and secret-dependent membership cannot serve as the
certificate. No larger-candidate plan is supported by this experiment.

## Reproduce

```sh
PYTHONPATH=python .venv/bin/python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-score-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_attention_group", run_name="__main__")
' --threads 4
```
