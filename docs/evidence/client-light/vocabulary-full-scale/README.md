# Full-head fused vocabulary: width 16

Follow-up: [mixed selectors, interval decoding and streamed refill](../vocabulary-latency/)
reached 0.796 replenished TPS and 60 peak continuation exchanges at 256 × 16.

## Replenished WAN cycles

All five runs retained every candidate and both decoder layers. Each ran two
responses with fresh inventory, including replacement after the last response.
All 144 decisions matched the original integer oracle for token, embedding and
resident KV. The simulator enforced 100 Mbps down and 40 Mbps up per party
with 30 ms RTT. The dealer was trusted and local, delivery and peer traffic
used paced TCP, and client shares stayed in process. The original, unfused
graph supplied the oracle only.

| Candidates × decisions | First split levels | Keys / party | Peak continuation decoder + selector | Stocked TPS | Replenished TPS | Dealer + peer TCP bytes, two responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [256 × 16](split256.json) | 2 | 2,096,425 | 51 + 20 = 71 | 0.680 | 0.621 | 18,653,216 |
| [256 × 16, compressed moves + gate folding](combined256.json) | 2 | 2,096,151 | 50 + 21 = 71 | 0.664 | 0.613 | 15,578,076 |
| [256 × 16, batched folded gate](batched256.json) | 2 | 2,095,875 | 49 + 20 = 69 | 0.717 | 0.654 | 18,650,688 |
| [256 × 16, batched folded gate](batched-three256.json) | 3 | 2,095,285 | 48 + 22 = 70 | 0.732 | 0.665 | 18,757,616 |
| [512 × 8](split512.json) | 1 | 1,919,121 | 43 + 20 = 63 | 0.752 | 0.644 | 16,019,088 |

At 256 × 16, [narrowing comparison domains](../vocabulary-domains/) alone
saved no keys. Splitting the first two levels reduced selector keys from
1,680,960 to 866,880 B per party (48.4%), at four additional exchanges per
decision. This admitted the full response under 2 MiB but missed the
48-exchange decoder and 64-exchange continuation targets.

The [isolated selector](moves.json) reduced move material from 49,104 to
19,968 B per party per 256-way decision (59.3%) with one extra exchange.
That experiment measures shaped peer traffic only, excluding handshake and
delivery. In the integrated run, folding the second layer's gate and
compressing moves together cut TCP bytes 16.5% but left the peak unchanged.
No 256-way arm reached 0.75 TPS even with stock ready. At 512 × 8 the
round and key targets passed, but refill brought throughput below target.

Batching the second layer's folded gate with its up projection uses one
signed floor for both sets of rows. Doubling the up numerator preserves
its original floor under the folded gate's doubled denominator. These two
runs used ordinary record moves. With two split levels the peak fell from
71 to 69 exchanges. A third split level freed 135,680 selector key bytes
per party for decoder scheduling, meeting the 48-exchange decoder target.
It added two selector exchanges per decision, raising the peak to 70 even
as total exchanges per response fell from 1,083 to 1,080.

With the native arithmetic extension installed, run:

```sh
export PYTHONPATH=python
.venv/bin/python examples/benchmarks/client_light_vocabulary_moves.py
cycle=examples/benchmarks/client_light_vocabulary_cycle.py
.venv/bin/python "$cycle" --width 16 --single-opening --fused-decoder --transformed-only \
  --native-threads 4 --candidates 256 --decisions 16 --split-selector-levels 2
.venv/bin/python "$cycle" --width 16 --single-opening --fused-decoder --transformed-only \
  --native-threads 4 --candidates 256 --decisions 16 --split-selector-levels 2 --compressed-moves --fold-gates
for levels in 2 3; do
  .venv/bin/python "$cycle" --width 16 --single-opening --fused-decoder --transformed-only \
    --native-threads 4 --candidates 256 --decisions 16 --split-selector-levels "$levels" \
    --fold-gates --batch-folded-gates
done
.venv/bin/python "$cycle" --width 16 --single-opening --fused-decoder --transformed-only \
  --native-threads 4 --candidates 512 --decisions 8 --split-selector-levels 1
```

## Direct selector admission

[Preissue benchmark output](admission.json) quotes two resident decoder layers
with precomputed first-layer embedding QKV, fused decoder lookups, and all
candidate rows retained. Width four uses the vocabulary fixture; width sixteen
uses the graph-scale fixture. These quotes exclude material issuance and WAN
timing.

| Width | Candidates × decisions | Minimum keys / party | Allocated keys / party | Peak continuation exchanges |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 256 × 16 | 1,977,911 B | 2,096,821 B | 66 |
| 4 | 512 × 8 | 1,805,927 B | 1,957,567 B | 61 |
| 4 | 1,024 × 4 | 1,740,703 B | 1,801,187 B | 63 |
| 16 | 256 × 16 | 2,525,233 B | Refused | — |
| 16 | 512 × 8 | 2,074,305 B | 2,096,821 B | 78 |
| 16 | 1,024 × 4 | 1,875,241 B | 2,056,337 B | 63 |

Width 16, 512 × 8 fits the 2,097,152 B key cap and uses 7,593 floor/lookup
elements and 3,246,453 B of allocated material per party. Meeting 64
continuation exchanges with the direct selector needs at least 2,288,267
key bytes per party, 191,115 B over cap. Width 16, 256 × 16 exceeds the
key cap by 428,081 B even at minimum keys.

| Width | Candidates | Max material admission | Max at 64 exchanges, default allocation | Max at 64 exchanges, minimum-key allocation |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 256 | 16 | 14 | 15 |
| 4 | 512 | 9 | 8 | 8 |
| 4 | 1,024 | 4 | 4 | 4 |
| 16 | 256 | 13 | 10 | 11 |
| 16 | 512 | 8 | 7 | 7 |
| 16 | 1,024 | 4 | 4 | 4 |

The first horizon above each material ceiling is key-bound. The default
allocator minimizes peak and total exchanges across prefill and continuation.
The separate 64-exchange price leaves prefill unconstrained and buys the
cheapest one-exchange upgrades within each continuation. The latter is a
feasibility quote.

## Packed split-byte selector sensitivity

These quotes use the fused decoder without gate folding or batching.
Each selected tournament level replaces a single arithmetic opening per
comparison with three split-byte exchanges. This model charges 147 key bytes
and 75 array/triple bytes per comparison lane; the remaining levels keep
packed arithmetic floors.

| First split levels | Width 16, 256 × 16 peak | Width 16, 512 × 8 peak |
| ---: | ---: | ---: |
| 1 | 75 | 63 |
| 2 | 71 | 65 |
| 3 | 71 | 67 |
| 4 | 73 | 69 |

For 512 × 8, splitting level zero gives 63 peak continuation exchanges with
1,919,121 allocated key bytes per party. At 256 × 16, splitting the first two
levels gives 71 peak continuation exchanges; reaching 64 needs at least
2,398,223 key bytes per party. With three or four split levels the fixed
continuation cost already exceeds 64. When prefill is unconstrained, the
best feasible continuation-only peaks for one to four split levels at
256 × 16 are 75, 70, 69, and 70, respectively. The 69-exchange case needs
2,086,355 key bytes per party.

```sh
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_vocabulary_full_scale.py
PYTHONPATH=python .venv/bin/python -m pytest -q \
  tests/test_shared_graph_scale.py tests/test_shared_vocabulary_full_scale.py
```
