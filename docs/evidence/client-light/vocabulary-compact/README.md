# Replenished private vocabulary with certified head compaction

**256 candidates × 16 decisions reached 0.902 replenished tokens/s.**
Each continuation used 43 decoder exchanges and 14 selector exchanges.
The first decision used 49 + 14. Each holder received 1,565,431 key bytes
per response, below the 2 MiB cap. Both decoder layers remained active.

## Measured WAN cycles

Each row used two responses on a generated width-four, two-layer decoder.
Both dealer and peer TCP links enforced 30 ms RTT and shared 100 Mbps download /
40 Mbps upload per party. The test dealer was local, with role-bound delivery
to the holders. Client shares stayed in process. All rows used four native
threads; the new path also uses native arithmetic for wide comparisons.

| Original candidates × decisions | Retained / tournament slots | Stocked TPS | Replenished TPS | Cold TPS | Keys B / party / response | Dealer + peer TCP B, two cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [256 × 11, prior radix + precompute](../vocabulary-radix/cycle-rtt30-native4-11.json) | 256 / 256 | 0.449 | 0.411 | 0.394 | 1,883,753 | 13,830,012 |
| [256 × 11](cycle-256-11.json) | 86 / 128 | 0.960 | 0.904 | 0.876 | 997,040 | 6,799,316 |
| [256 × 16](cycle-256-16.json) | 86 / 128 | 0.961 | 0.902 | 0.874 | 1,565,431 | 10,575,200 |
| [512 × 16](cycle-512-16.json) | 86 / 128 | 0.959 | 0.901 | 0.873 | 1,565,431 | 10,575,200 |
| [1,024 × 16](cycle-1024-16.json) | 91 / 128 | 0.959 | 0.899 | 0.872 | 1,565,431 | 10,575,200 |

At 11 decisions the combined changes yielded **2.20×** replenished throughput
and **50.8% less TCP traffic**. The exchange count fell from 1,332 to 633 per
response. The earlier radix schedule exceeded the key cap at 16 decisions.
The `refusals` in each report refer to those fixed historical controls.

Stocked time covers peer setup, execution, verification and retirement.
Replenished time and traffic include both idle replacement fills through
the final READY boundary. Cold time also includes the initial fill. Public
compilation, scheduling and original-head oracle generation precede timing.
Every response emptied both inventories and closed both peers before refill.
The last unused replacement was retired on shutdown.

All **118 new decisions** matched original-head integer replay for token ID,
selected embedding and every resident KV prefix. The 256-candidate outputs
also matched the earlier 11-decision sequences. Per 16-decision response,
selector keys used 837,184 B and decoder keys 728,247 B per holder. Total
material was 2,109,199 B per holder; 5,267 floor and indexed lookup elements
counted against the 16,384 limit.

## What made it fit

- **Selection:** A single exact 16-bit floor covers the signed comparison
  domain. One comparison opening and one record move per level take 16
  exchanges for 256 slots, down from 24. Packed keys cost 105,060 B per
  decision per holder, down from 120,360 B.
- **Compaction:** Each omitted output row has an exact positive integer
  convex-combination certificate including an earlier row. If the omitted
  row tied for maximum, that earlier row would tie too. This preserves
  first-index argmax for unrounded integer dot products. The compiler keeps
  original IDs in order and repeats the last retained row for padding.
  At 128 slots selection takes 14 exchanges and 52,324 B per decision.
- **Decoder:** Indexed reciprocal and norm lookups, certified score and QKV
  simplifications, and fused norm and gate operations reduced continuation
  work from 96 to 43 exchanges with the compact head. Without compaction
  the budgeted 256 × 16 decoder used 44–50, missing the standalone target
  of 48. [Exact counterexamples](../vocabulary-reuse/) rule out replacing
  the first layer with a history-independent table on this domain.

The three original heads have similar throughput because they all reduce
to **128 slots**. The [local quotes](quotes.json) retained all 256 rows at
width 16. With uncompacted heads, [isolated selector measurements](../vocabulary-scale/)
admitted nine decisions at 512 candidates and four at 1,024 under the same
key cap, before adding a decoder.

## Reproduce

From a native-enabled PLLM development environment:

```sh
uv run --no-sync python examples/benchmarks/client_light_vocabulary_compaction.py
for pair in 256:11 256:16 512:16 1024:16
do
  uv run --no-sync python examples/benchmarks/client_light_vocabulary_cycle.py \
    --single-opening --fused-decoder --compact-head --native-threads 4 \
    --candidates "${pair%:*}" --decisions "${pair#*:}"
done
```
