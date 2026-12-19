# Full 256-row head: 64 decisions from one inventory

[Two 64-decision responses](long64.json) passed exact token, embedding and
resident KV checks at **0.4064 replenished tokens/s**. The prior executed
limit was [44 decisions](../vocabulary-cycle-scale/README.md). The fastest
16-decision run was the [Dense46 control](control46.json) at **1.1642 TPS**.
Neither speed arm reached 1.20 TPS or reduced stocked latency by 15%.

## Capacity and material

The baseline is the [refused 64-decision SDK quote](../../../../tests/test_shared_vocabulary_staircase_fusion.py)
with eight Boolean selector levels. The [combined schedule](../../../../tests/test_shared_vocabulary_seeded_capacity.py)
uses four. Each response uses one fresh inventory per party, with no mid-response refill.

| Per response, per party | Baseline quote | Delivered | Reduction | Limit |
| --- | ---: | ---: | ---: | ---: |
| Decoder floor elements | 24,057 | 14,297 | 40.6% | — |
| Total floor elements | 24,057 | 15,257 | 36.6% | 16,384 |
| Key bytes | 3,137,612 | 2,022,596 | 35.5% | 2,097,152 |
| Expanded material bytes, including keys | 10,674,164 | 5,523,124 | 48.3% | 8,388,608 |

Exact Boolean carries replace short decoder shifts and the layer-0 post-attention
RMSNorm weight shift. The last four selector levels add back 960 floor elements.
Seeded score carries and packed indexed lookups reduce key storage. Matrix
triples open masked operands once while retaining the full scalar work charge.
[Contractions alone](../../../../tests/test_shared_attention_contraction.py)
save 3,805,552 expanded bytes on the refused baseline.

The combined quote matches issuance: 301,009 ring words and 8,576 duplex
exchanges per response. Each decision needs 93 decoder and 41 selector
exchanges. The longer schedule spends 156.350 seconds on average executing
and 1.140 seconds replacing stock.

## Paced WAN measurements

Generated two-layer width-16 decoder, four native threads, trusted local dealer,
in-process client shares. TCP shaping enforced 100 Mbps down and 40 Mbps up
per party across concurrent flows, 30 ms RTT. Stocked time covers execution.
Replenished time includes every replacement, including the last; cold time
adds initial stock. Public scheduling and the integer oracle are separate.

| Run | Responses × decisions | Mean stocked seconds | Stocked TPS | Replenished TPS | Cold TPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Dense46 control](control46.json) | 4 × 16 | 12.861 | 1.2441 | 1.1642 | 1.1435 |
| [Native interval columns](native46.json) | 4 × 16 | 14.477 | 1.1052 | 1.0385 | 1.0230 |
| [Native + contractions](matrix46.json) | 4 × 16 | 13.879 | 1.1528 | 1.0837 | 1.0677 |
| [Combined capacity](long64.json) | 2 × 64 | 156.350 | 0.4093 | 0.4064 | 0.4049 |

All 16-decision runs use 32 decoder + 14 selector exchanges per decision.
Control and native share a graph fingerprint and identical traffic. Contractions
cut peer TCP bytes by 18.8% (5,794,024 to 4,705,144 over four responses).
These sequential runs show no WAN speedup over control. At control refill
cost (0.883 s), 1.20 TPS requires stocked time at most 12.450 s per response;
the 15% reduction target requires 10.932 s.

All 320 decisions matched the original integer oracle. Both parties exhausted
each stock, closed their sessions, then received fresh stock. The 14 executed
sessions and four retired final replacements had distinct IDs.

## Reproduce

Use the installed SDK with native arithmetic and score support. For the
control, run the first 16-decision command on `3898ed4d` (before native
column batching). Rebuild and install `1f41e3f3` for `native46`, then run
all three commands on that build, one at a time.

```sh
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
set -- --width 16 --candidates 256 --rtt-ms 30 --native-threads 4 --native-score \
  --single-opening --fused-decoder --fold-gates --batch-folded-gates \
  --interval-decoder --packed-split-two-exchange --stream-refill --seeded-refill \
  --transformed-only --compact-splits --indexed-probability \
  --dense-split-tables --dense-short-tables
(
  set -- "$@" --cycles 4 --decisions 16 --selector-arities 2 2 4 16 \
    --split-selector-levels 4 --ranked-norm-tails --step-exchange-target 46 --affine-moves
  .venv/bin/python "$cycle" "$@"
  .venv/bin/python "$cycle" "$@" --contracted-products
)
.venv/bin/python "$cycle" "$@" --cycles 2 --decisions 64 --compressed-moves \
  --split-selector-levels 8 --packed-values --boolean-selector-levels 4 \
  --boolean-layers 0 1 --seeded-carry-scores --step-exchange-target 134 \
  --contracted-products --packed-indexed-keys --boolean-short-floors \
  --boolean-norm-weight-site 0 post
```
