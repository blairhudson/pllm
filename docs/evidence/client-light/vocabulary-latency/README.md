# Full-head vocabulary latency: 256 candidates × 16 decisions

The [native interval run](native-four.json) committed **64 tokens in 80.403 s**
including four replacement fills: **0.796 tokens/s**, up from the
[previous 0.665](../vocabulary-full-scale/batched-three256.json). Each of
the four cycles cleared 0.75 tokens/s (0.793–0.802). Peak continuation
cost was **60 exchanges** and **2,096,859 key bytes per party**, 293 bytes
below 2 MiB. The first decision took 63 exchanges.

## Measured cycles

All runs used the generated two-layer width-16 decoder and the complete
256-row head. Paced TCP enforced 100 Mbps down and 40 Mbps up per party,
shared across concurrent flows, with 30 ms RTT. The trusted dealer ran
locally. Client shares stayed in process. The original integer decoder
supplied the oracle. Every decision matched its token, embedding and
resident KV; the five runs below also agree across all 14 responses.

| Schedule | Responses | Peak continuation: decoder + selector | Keys / party (B) | Stocked TPS | Replenished TPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous binary, three splits](../vocabulary-full-scale/batched-three256.json) | 2 | 48 + 22 | 2,095,285 | 0.732 | 0.665 |
| [Mixed, four splits](../vocabulary-arity/split4-late8-wan.json) | 2 | 48 + 16 | 2,094,627 | 0.778 | 0.700 |
| [Parallel winner moves, five splits](parallel5.json) | 2 | 43 + 17 | 2,093,867 | 0.819 | 0.746 |
| [Mixed, five splits](mixed5-four.json) | 4 | 43 + 17 | 2,096,859 | 0.779 | 0.727 |
| [Mixed, five splits, native intervals](native-four.json) | 4 | 43 + 17 | 2,096,859 | 0.859 | **0.796** |

Stocked timing covers responses only. Replenished timing starts with one
ready inventory and includes fresh issue, delivery and expansion after
every response, including the last. Cold timing adds the initial fill
(0.782 TPS for the native run). Public compilation and scheduling are
reported separately. The final two runs share a graph fingerprint,
944 exchanges per response and 32,774,944 total TCP bytes across four
cycles (26,316,424 dealer and 6,458,520 peer). Both use four native
arithmetic threads; `--native-score` also enables native interval
issuance and evaluation.

## Where the exchanges went

- The parallel winner path replaces the final five binary levels with
  groups of four and eight and an indexed winner lookup. Delivered local
  tests at the original split cost measured 20 → 16 and 22 → 18 selector
  exchanges for two and three splits respectively.
- The alternative [mixed tournament](../vocabulary-arity/) uses short
  rank floors. A late eight-way group saves three selector exchanges at
  a fixed split prefix. The winning arities were `2 2 2 4 8`.
- Two-exchange split comparisons save one exchange per split level
  (22 → 19 for three binary splits). Per lane, material falls from
  222 to 206 B with 147 B of keys in either encoding.
- Fusing score floors and using exact interval reciprocals reduced peak
  continuation decoder exchanges from 48 to 43 at three splits. With
  five splits the winning allocation used 1,371,803 decoder and 725,056
  selector key bytes per party. The selector alternatives do not stack.

## Idle refill

Each comparison used five fresh fills per mode on one graph, alternating
which mode ran first. Streaming overlaps issuance, transfer and holder
expansion inside refill. Both holders must finish before stock becomes
ready. The two transfers share the dealer's 40 Mbps upload budget.

| Graph | Median dense | Median streamed | Reduction |
| --- | ---: | ---: | ---: |
| [Previous three-split binary](refill-ab-5-final.json) | 2.169 s | 1.560 s | 28.1% |
| [Winning mixed interval](refill-mixed.json) | 2.075 s | 1.438 s | 30.7% |

Streaming missed the 30% target on the original graph and cleared it on
the winning graph. The refill-only medians are separate from cycle timing.
The winning graph used 3,288,227 material bytes and 838 ready entries per
party in both delivery modes.

## Reproduce

Use the current SDK with the native arithmetic and score extension installed.
For the earlier arms see [full scale](../vocabulary-full-scale/) and
[mixed arity](../vocabulary-arity/).

```sh
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
refill=examples/benchmarks/client_light_vocabulary_refill.py
set -- --width 16 --candidates 256 --decisions 16 --rtt-ms 30 --native-threads 4 \
  --single-opening --fused-decoder --fold-gates --batch-folded-gates \
  --interval-decoder --split-selector-levels 5 --packed-split-two-exchange \
  --stream-refill --transformed-only
.venv/bin/python "$cycle" "$@" --cycles 2 --parallel-winner-moves
.venv/bin/python "$cycle" "$@" --cycles 4 --selector-arities 2 2 2 4 8
.venv/bin/python "$cycle" "$@" --cycles 4 --selector-arities 2 2 2 4 8 --native-score
.venv/bin/python "$refill" --repeats 5 --split-levels 3
.venv/bin/python "$refill" --repeats 5 --mixed-interval
```
