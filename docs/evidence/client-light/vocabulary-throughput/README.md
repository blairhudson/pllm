# One replenished token per second on the width-16 fixture

[Affine46](affine46.json) committed **64 tokens in 63.239 seconds**, including
four fresh replacement fills. Throughput rose from [0.917](wan-fast50.json)
to **1.012 tokens/s** (+10.3%). Each 16-token response including refill
finished in 15.69–15.92 seconds (1.005–1.020 TPS). Cold throughput, which
also charges the first fill, was **0.995 TPS**. The [next comparison](../vocabulary-cycle-scale/README.md)
reached 1.10 TPS with both a fresh control and smaller keys.

These are generated two-layer decoder measurements with a complete head,
four native threads and in-process client shares. Paced TCP enforced shared
100 Mbps download and 40 Mbps upload per party, with 15 ms propagation each
way for dealer delivery and peer execution. Stocked timing covers response
execution. Replenished timing adds local dealer issuance, delivery and
expansion after **every** response, including the last. Public compilation
and scheduling are separate.

| Head × decisions | Schedule | Responses | Decoder + selector exchanges per decision | Keys / party (B) | Floor elements | Stocked TPS | Replenished TPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 16 | [Fresh fast50 control](wan-fast50.json) | 4 | 36 + 14 | 2,093,044 | 13,997 | 1.003 | 0.917 |
| 256 × 16 | [Early indexed ranks](fast46.json) | 4 | 32 + 14 | 2,073,207 | 13,741 | 1.021 | 0.947 |
| 256 × 16 | [Grouped lookups](group46.json) | 4 | 32 + 14 | 2,071,527 | 13,741 | 1.074 | 1.003 |
| 256 × 16 | [Grouped + affine winner moves](affine46.json) | 4 | 32 + 14 | 2,071,527 | 13,741 | 1.084 | **1.012** |
| 256 × 16 | [Sparse splits](sparse12.json) | 2 | 39–41 + 12 | 2,096,615 | 14,317 | 0.946 | 0.888 |
| 1,024 × 16 | [Boolean first level](head1024.json) | 2 | 40–46 + 34 | 2,091,366 | 14,773 | 0.675 | 0.638 |
| 256 × 32 | [Two Boolean levels and paired scores](long32.json) | 2 | 45–55 + 32 | 2,095,257 | 16,181 | 0.643 | 0.625 |

All 384 decisions matched the original integer oracle on token, embedding
and resident KV. Step totals matched delivered keys, material bodies, floor
elements and entry counts. Each response emptied stock and closed both
peers. The last replacement was retired unused. All runs fit 2 MiB of keys,
8 MiB of material bodies per party and 16,384 floor elements. The largest
body was 7,035,710 bytes (1,024 rows). The 32-decision schedule left 1,895
key bytes and 203 floor elements spare. The two capacity results use
separate schedules.

## What changed

- Both layers return a rank alongside each square lookup. Inputs share a
  rank only when their tail corrections agree for every admitted inverse.
  This fits both joint normalization tails in both layers, saving four
  exchanges. Grouping identical public tables batches evaluation across
  rows while retaining independent keys and masked openings.
- Affine winner moves reduced replenished peer traffic from 6,207,080 to
  5,780,968 bytes across four grouped responses. The 12-exchange selector
  used 1,211,648 key bytes per party versus 680,304 for affine46. With less
  room for decoder keys, the complete cycle took more exchanges.
- The [matched refill comparison](refill5.json) used the same fast50 graph
  and streamed delivery on both arms. Across five fresh fills each, seeded
  delivery cut median time from 1.458 to 1.102 seconds (**24.4%**) and
  dealer TCP bytes from 6,769,588 to 4,985,156 (**26.4%**). These are wire
  savings; admission still charges expanded material.
- The control, early indexed-rank and capacity runs preceded public
  schedule caching and grouped lookup execution. Their timings measure
  those earlier implementations. Only the refill comparison isolates the
  delivery change. All 29 cycle fills and ten comparison fills used
  distinct sessions.

## Reproduce

Use the installed SDK with native arithmetic and score support. Commands
follow the table order; the current runtime groups identical public tables
automatically.

```sh
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
set -- --width 16 --rtt-ms 30 --native-threads 4 --native-score \
  --single-opening --fused-decoder --fold-gates --batch-folded-gates \
  --interval-decoder --packed-split-two-exchange --stream-refill --transformed-only \
  --compact-splits --indexed-probability
.venv/bin/python "$cycle" "$@" --cycles 4 --candidates 256 --decisions 16 \
  --selector-arities 2 2 4 16 --split-selector-levels 4 --norm-tail-sites both none
set -- "$@" --seeded-refill
(
  set -- "$@" --cycles 4 --candidates 256 --decisions 16 --selector-arities 2 2 4 16 \
    --split-selector-levels 4 --ranked-norm-tails --step-exchange-target 46
  .venv/bin/python "$cycle" "$@" --affine-moves --indexed-ranks
  .venv/bin/python "$cycle" "$@"
  .venv/bin/python "$cycle" "$@" --affine-moves
)
set -- "$@" --cycles 2 --packed-values
.venv/bin/python "$cycle" "$@" --candidates 256 --decisions 16 \
  --selector-arities 2 2 8 8 --split-selector-levels 2 --split-level-indices 0 2 \
  --affine-moves --indexed-ranks --ranked-norm-tails
.venv/bin/python "$cycle" "$@" --candidates 1024 --decisions 16 \
  --split-selector-levels 10 --boolean-selector-levels 1 --boolean-layers 0
.venv/bin/python "$cycle" "$@" --candidates 256 --decisions 32 \
  --split-selector-levels 8 --boolean-selector-levels 2 --boolean-layers 0 1 --paired-scores
.venv/bin/python examples/benchmarks/client_light_vocabulary_refill.py --fast50-seeded --repeats 5
```
