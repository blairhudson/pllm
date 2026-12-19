# Width-16 vocabulary cycles: smaller keys, larger heads and longer responses

[Dense46](dense46.json) reached **1.1001 replenished tokens/s** over four
16-token responses. The [fresh control](control46.json) reached **1.1007**.
Both met 1.10 in aggregate, neither on every response (dense: 1.093–1.109,
control: 1.093–1.105). The [earlier 1.012 measurement](../vocabulary-throughput/affine46.json)
used the control schedule. The fresh comparison supports a material saving,
not a throughput gain. No arm reached 1.20.

All runs used the generated two-layer decoder, complete heads, four native
threads, a trusted local dealer and in-process client shares. Paced TCP
enforced shared 100 Mbps down / 40 Mbps up per party with 30 ms RTT. Stocked
timing covers execution. Replenished timing charges fresh issuance, streamed
delivery and expansion after every response, including the last. Cold timing
also charges initial stock. Public compilation and scheduling are separate.

## 256 rows × 16 decisions

Each row covers 64 tokens. Keys are expanded bytes per party per response.

| Schedule | Decoder + selector exchanges | Keys | Floor elements | Stocked TPS | Replenished TPS | Cold TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Control](control46.json) | 32 + 14 | 2,071,527 | 13,741 | 1.1871 | 1.1007 | 1.0802 |
| [Dense comparisons](dense46.json) | 32 + 14 | 1,549,287 | 13,741 | 1.1718 | 1.1001 | 1.0821 |
| [Staircase normalization](staircase43.json) | 29 + 14 | 1,627,326 | 13,692 | 1.1300 | 1.0593 | 1.0419 |
| [Folded gate product](folded42.json) | 28 + 14 | 1,664,958 | 13,692 | 1.1273 | 1.0563 | 1.0376 |
| [Scheduled selector](mixed44.json) | 32 + 12 | 1,991,127 | 16,381 | 1.1415 | 1.0523 | 1.0322 |
| [Scheduled + staircase](mixed41.json) | 29 + 12 | 2,069,166 | 16,332 | 1.1227 | 1.0328 | 1.0138 |
| [Scheduled + folded](mixed40.json) | 40 total | 2,033,874 | 16,344 | 1.0741 | 0.9930 | 0.9747 |

Dense one-use Boolean tables cut selector keys from 680,304 to 158,064
bytes, saving **25.2%** of combined keys. Decoder keys stayed at 1,391,223.
Dealer TCP traffic across four replacements fell **14.7%** (19,604,648 to
16,732,328 bytes). Mean refill fell from 1.059 to 0.891 seconds, offset by
slower stocked execution.

Mixed40 used 27 + 13 exchanges on the first decision, 29 + 11 on the next
six and 28 + 12 on the last nine. Despite six fewer exchanges than dense46,
stocked execution was slower and each refill averaged 1.217 seconds. The
fixed 28-exchange decoder and 12-exchange selector results are separate.

## Capacity

Each row covers two full responses with its own schedule.

| Head × decisions | Schedule | Keys / party | Body / party | Floor elements | Replenished TPS |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 × 16 | [Two Boolean levels, compressed moves](head2048.json) | 2,096,362 | 6,285,546 | 14,773 | 0.5544 |
| 256 × 43 | [Carry scores](long43.json) | 2,095,568 | 7,239,416 | 16,182 | 0.4809 |
| 256 × 44 | [Compressed moves and layer-0 ranked tail](long44.json) | 2,096,296 | 6,101,792 | 16,197 | 0.4778 |

The 44-decision schedule left 856 key bytes per party. Extending it to 45
requires 16,564 floors, above 16,384. At 64, even the compressed carry
schedule before selective normalization requires 24,057 floors, 3,137,612
key bytes and 10,674,164 body bytes. Excluding selector costs still leaves
2,766,092 key bytes and 9,024,692 body bytes, above the 2 MiB and 8 MiB
limits. These are [SDK quotes](../../../../tests/test_shared_vocabulary_staircase_fusion.py),
not executed responses or bounds on all possible schedules.
The [follow-up 64-decision run](../vocabulary-cycle-64/README.md) fits
the same limits with a different schedule.

Across ten runs, **654 decisions** matched the original integer oracle on
token, embedding and resident KV. Step inventories matched delivered
material. The 34 responses and ten retired final replacements used 44
distinct sessions.

## Reproduce

Use the installed SDK with native arithmetic and score support. Run each
command separately on an idle host. Commands follow table order.

```sh
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
set -- --width 16 --rtt-ms 30 --native-threads 4 --native-score \
  --single-opening --fused-decoder --fold-gates --batch-folded-gates \
  --interval-decoder --packed-split-two-exchange --stream-refill --seeded-refill \
  --transformed-only --compact-splits --indexed-probability
(
  set -- "$@" --cycles 4 --candidates 256 --decisions 16 --affine-moves
  (
    set -- "$@" --selector-arities 2 2 4 16 --split-selector-levels 4
    .venv/bin/python "$cycle" "$@" --ranked-norm-tails --step-exchange-target 46
    set -- "$@" --dense-split-tables --dense-short-tables
    .venv/bin/python "$cycle" "$@" --ranked-norm-tails --step-exchange-target 46
    .venv/bin/python "$cycle" "$@" --staircase-norm-tails --step-exchange-target 43
    .venv/bin/python "$cycle" "$@" --staircase-norm-tails --folded-product --step-exchange-target 42
  )
  set -- "$@" --dense-split-tables --dense-short-tables --indexed-ranks \
    --selector-arities 2 2 8 8 --split-selector-levels 2 --split-level-indices 0 2
  (
    set -- "$@" --selector-layout 4 4,4,16 0,1,2 --selector-layout 3 2,8,2,8 0,1
    .venv/bin/python "$cycle" "$@" --ranked-norm-tails --step-exchange-target 44
    .venv/bin/python "$cycle" "$@" --staircase-norm-tails --step-exchange-target 41
  )
  .venv/bin/python "$cycle" "$@" --staircase-norm-tails --folded-product \
    --selector-layout 1 2,4,16,2 0,1,2 --selector-layout 6 2,8,16 0,1,2 --step-exchange-target 40
)
set -- "$@" --cycles 2 --packed-values
.venv/bin/python "$cycle" "$@" --candidates 2048 --decisions 16 --compressed-moves \
  --split-selector-levels 11 --boolean-selector-levels 2 --boolean-layers 0
set -- "$@" --candidates 256 --split-selector-levels 8 --boolean-selector-levels 8 \
  --boolean-layers 0 1 --carry-scores --dense-split-tables --dense-short-tables
.venv/bin/python "$cycle" "$@" --decisions 43
.venv/bin/python "$cycle" "$@" --decisions 44 --compressed-moves --ranked-norm-tails --norm-layers 0
```
