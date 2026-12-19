# Full-head vocabulary capacity and latency

At 256 candidates × 16 decisions, [fast50](fast50.json) committed 64 tokens in
70.173 seconds including four replacement fills: **0.912 tokens/s**, up from
[0.796](../vocabulary-latency/native-four.json). Each decision used 36 decoder
and 14 selector exchanges, including the first. Individual cycles ranged from
0.895 to 0.932 TPS. Cold throughput was 0.893 TPS; the 1 TPS stretch remains open.

[compact60](compact60.json) instead minimized key bytes with a 60-exchange
limit on **every** decision. It saved 679,116 bytes per party at essentially
the previous throughput. The fast schedule spends most of that headroom on
fewer exchanges. The two results use different schedules.

## Measured tradeoffs

| Full head × decisions | Schedule | Responses | Peak decoder + selector | Keys / party (B) | Floor elements | Stocked TPS | Replenished TPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 16 | [Previous native](../vocabulary-latency/native-four.json) | 4 | 43 + 17 | 2,096,859 | 12,457 | 0.859 | 0.796 |
| 256 × 16 | [Indexed probabilities and packed values](budget60.json) | 2 | 43 + 17 | 1,509,543 | 11,893 | 0.853 | 0.802 |
| 256 × 16 | [Compact: add joint RMSNorm tails](compact60.json) | 2 | 43 + 17 | 1,417,743 | 11,757 | 0.844 | 0.797 |
| 256 × 16 | [Fast: four selector levels](fast50.json) | 4 | 36 + 14 | 2,093,044 | 13,997 | 0.998 | **0.912** |
| 512 × 16 | [Binary](binary512.json) | 2 | 54 + 27 | 2,097,123 | 15,337 | 0.660 | 0.609 |
| 512 × 16 | [Mixed](mixed512.json) | 2 | 39 + 20 | 2,096,943 | 15,853 | 0.850 | **0.772** |
| 256 × 24 | [Long: Boolean scores in layer zero](long24.json) | 2 | 49 + 24 | 2,094,834 | 16,373 | 0.734 | **0.690** |

Peaks cover continuations. The previous native prompt used 63 exchanges;
the new 256 × 16 schedules use 60, 60 and 50 respectively. Each run used
the generated two-layer width-16 decoder with a complete head and four
native threads. All 240 new decisions matched the original integer oracle
on token, embedding and resident KV. The 24-decision output also matched
the previous 16-decision prefix. These are fixture measurements.

Paced TCP enforced 100 Mbps download and 40 Mbps upload per party, shared
across concurrent flows, with 30 ms RTT. The trusted dealer ran locally;
client shares stayed in process. Stocked timing covers response execution.
Replenished timing charges fresh issuance, delivery and expansion after
every response, including the final replacement. Cold timing adds the
initial fill. Public compilation and scheduling are reported separately.

## Capacity accounting

| 256 × 16 schedule | Selector keys / party (B) | Decoder keys / party (B) | Material body / party (B) |
| --- | ---: | ---: | ---: |
| Previous native | 725,056 | 1,371,803 | 3,288,227 |
| Indexed probabilities and packed values | 480,256 | 1,029,287 | 2,831,871 |
| Compact | 480,256 | 937,487 | 2,733,271 |
| Fast | 680,829 | 1,412,215 | 3,383,468 |

- Compact retains the previous `2 2 2 4 8` tournament. The public full-head
  difference bound of 15,288 permits 14-bit packed split floors. Selector
  keys fall **33.8%**. The 512-row mixed head has a bound of 14,448.
- Indexed probability vectors preserve the original integer reciprocal
  and floors. Packed attention value floors and the 60-exchange allocation
  bring decoder savings to 24.97%. Joint input/inverse lookups for both
  RMSNorm tails in layer zero bring savings to **31.7%**.
- Fast uses `2 2 4 16`, indexed probabilities and the same joint tails,
  with ordinary value floors and the default exchange-minimizing allocation.
  Replenished traffic totaled 33,484,904 TCP bytes across four cycles.
- The 512-row mixed schedule leaves 209 bytes under the 2 MiB key cap.
  The 24-decision schedule leaves 11 of 16,384 floor elements and 2,318
  key bytes. All material bodies fit the existing 8 MiB cap per party.

## Reproduce

Use the SDK with native arithmetic and score support installed. Commands
below follow the six new rows in table order.

```sh
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
set -- --width 16 --rtt-ms 30 --native-threads 4 --native-score \
  --single-opening --fused-decoder --fold-gates --batch-folded-gates \
  --interval-decoder --packed-split-two-exchange --stream-refill --transformed-only
.venv/bin/python "$cycle" "$@" --cycles 2 --candidates 256 --decisions 16 \
  --selector-arities 2 2 2 4 8 --split-selector-levels 5 --compact-splits \
  --indexed-probability --packed-values --step-exchange-target 60
.venv/bin/python "$cycle" "$@" --cycles 2 --candidates 256 --decisions 16 \
  --selector-arities 2 2 2 4 8 --split-selector-levels 5 --compact-splits \
  --indexed-probability --packed-values --step-exchange-target 60 --norm-tail-sites both none
.venv/bin/python "$cycle" "$@" --cycles 4 --candidates 256 --decisions 16 \
  --selector-arities 2 2 4 16 --split-selector-levels 4 --compact-splits \
  --indexed-probability --norm-tail-sites both none
.venv/bin/python "$cycle" "$@" --cycles 2 --candidates 512 --decisions 16 \
  --split-selector-levels 9
.venv/bin/python "$cycle" "$@" --cycles 2 --candidates 512 --decisions 16 \
  --selector-arities 2 2 2 2 4 8 --split-selector-levels 6 --compact-splits \
  --indexed-probability --norm-tail-sites both none
.venv/bin/python "$cycle" "$@" --cycles 2 --candidates 256 --decisions 24 \
  --split-selector-levels 8 --compact-splits --indexed-probability --packed-values --boolean-layers 0
```
