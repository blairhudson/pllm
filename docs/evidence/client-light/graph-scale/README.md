# Shared decoder graph scale

Generated depth-two exact fixed-point decoders. Binary feedback runs two
decisions per step. Larger vocabularies use the existing serial runtime
and a separate private selection component. All reported WAN runs enforce
30 ms RTT and 100/40 Mbps download/upload per party. Four native threads
were used; binary runs include native arithmetic and score evaluation.

## Admission sweep

48 shapes: widths 4/8/16/32 × decisions 16/32/48 × candidates 2/8/32/256.
Hard limits: 16,384 floor/lookup elements, 2,097,152 key bytes, and 8,388,608
material body bytes per holder. The quote groups operations across decisions
by layer and operation name. Each ledger has exact floor/lookup elements,
key and body bytes, exchanges, and ring words (both Beaver differences,
excluding XOR bits). The minimum-key ledger also covers over-budget shapes.

- **Control:** prefix attention reuse, dense indexed reciprocal, score-floor
  fusion, compact norm staircase, adaptive short floors and split-byte wide floors.
- **Combined:** compact lookup tables and norm tail fusion, plus one-opening wide
  arithmetic and global allocation to the full key budget.
- **Integrated:** combined plus public binary embedding/QKV precompute, equal
  score aggregation when certified, and inverse/gate interval lookups in both layers.

Binary floor/lookup elements per response. Parentheses mark refusals; `domain`
means schedule construction stopped before a material quote was available.

| Width × decisions | Control | Combined | Integrated |
|---|---:|---:|---:|
| 4 × 16 | 6,448 | 5,892 | 3,885 |
| 4 × 32 | 15,968 | 14,084 | 9,245 |
| 4 × 48 | (28,560) | (24,580) | 16,141 |
| 8 × 16 | 9,712 | 8,964 | 6,579 |
| 8 × 32 | (22,496) | (20,228) | 14,579 |
| 8 × 48 | (38,352) | (33,796) | (24,115) |
| 16 × 16 | 16,240 | 15,472 | 12,667 |
| 16 × 32 | (35,552) | (34,016) | (28,187) |
| 16 × 48 | (57,936) | (55,632) | (46,779) |
| 32 × 16 | (29,296) | (27,760) | domain |
| 32 × 32 | (61,664) | (58,592) | domain |
| 32 × 48 | (97,104) | (92,496) | domain |

**Width 32 × 16:** combined exceeds the opening cap by 11,376 elements.
Gate/up quantization contributes 2,304 per layer; QKV truncation contributes
1,536 per layer. Key cost is led by value truncation (325,632 B per layer).
All-layer interval RMSNorm refuses: the second layer's post-attention raw
squared sum can reach 1,056, above the supported 1,023.
Embedding/QKV precompute and requested score grouping with the original norm
schedule still need 24,463 elements (8,079 over). Both heads have two distinct
scores, so the grouping proof does not apply. With interval gates the partial
arm needs 2,077,940 minimum-key bytes and 630 exchanges; with original gates it
needs 1,800,308 bytes and 662 exchanges. Both refuse before issuance.

**Width 4 × 48:** integrated fits with 243 opening elements and 20 allocated
key bytes to spare. Layer 1 probability truncation (3,600 elements) and
score fusion (3,552 elements) account for 44% of openings. Layer 1 score
fusion alone needs 1,122,432 key bytes per holder.

## Replenished binary WAN

Two independent execute → retire → refill cycles per admitted arm. Rates use
all timed decisions; replenished includes dealer issue/encode, shaped delivery
to both holders, holder expansion, peer execution, and teardown. Cold also
charges initial stock. Both holders deplete their inventory on every response.
The synthetic oracle checks each token and committed KV prefix.

| Width × decisions | Arm | Exchanges/response | Key B/holder | READY TPS | Replenished TPS | Cold TPS |
|---|---|---:|---:|---:|---:|---:|
| 16 × 16 | Control | 616 | 2,095,540 | 1.494 | 1.193 | 1.089 |
| 16 × 16 | Combined | 559 | 2,089,308 | 1.678 | 1.421 | 1.321 |
| 16 × 16 | Integrated | 416 | 2,095,935 | 2.219 | 1.862 | 1.723 |
| 32 × 8 | Control | 287 | 2,097,082 | 1.614 | 1.088 | 0.942 |
| 32 × 8 | Combined | 259 | 2,080,898 | 1.778 | 1.343 | 1.198 |
| 8 × 32 | Integrated | 896 | 2,096,246 | 2.087 | 1.883 | 1.793 |
| 4 × 48 | Integrated | 1,630 | 2,097,132 | 1.724 | 1.619 | 1.571 |

Each combined replacement at width 16 × 16 sent 2,992,682 TCP stream bytes
per holder, plus 572,905 peer bytes per direction per response including
handshake. At width 32 × 8 those totals were 2,759,520 and 383,539 B.
At width 4 × 48 integrated, those totals were 3,168,101 and 930,467 B.
Width 16 × 16 rows share one run; width 32 × 8 was measured separately.

## Private selection and serial feedback

Measured at width 32 with 8/32/256 candidates. Selection alone verifies the
token and embedding for boundary logits with a tied maximum. The two-decision
request verifies the greedy output, selected embedding and committed KV. The
online times below sum peer steps; both paths also have separately timed
local dealer preparation and a shaped handshake. No dealer delivery or refill
in either vocabulary measurement.

| Candidates | Algorithm | Selection exchanges | Selection online (s) | Serial exchanges (2 decisions) | Serial online (s) |
|---:|---|---:|---:|---:|---:|
| 8 | Tree | 18 | 0.306 | 256 | 4.489 |
| 8 | Radix FSS | 9 | 0.168 | 238 | 4.218 |
| 32 | Tree | 30 | 0.517 | 280 | 4.906 |
| 32 | Radix FSS | 15 | 0.259 | 250 | 4.442 |
| 256 | Tree | 48 | 0.838 | 316 | 5.487 |
| 256 | Radix FSS | 24 | 0.411 | 268 | 4.590 |

At 256, both selectors compare 255 elements. Radix FSS cuts selection TCP
bytes per direction from 116,141 to 44,094, while its two-decision serial
request needs 596,088 key bytes per holder versus the tree's 382,398.
Selection preparation took 77 ms (tree) and 30 ms (radix FSS) locally;
the corresponding two-decision local preparation totals were 505 and 510 ms.
At width 8 × 16 with 256 candidates, the tree fits (2,080,766 key B/holder);
radix FSS refuses on keys alone (3,586,286 B). No serial width-32, 16-decision
arm quotes at any tested candidate count.

## Public precompute eligibility

Local timing only. The binary probe runs the existing first-layer embedding
precompute. For larger sets it enumerates the same public map using the exact
norm oracle. It then counts distinct exponentials over every ordered candidate
pair, per head. Binary widths 4 and 8 each allow the equal-score shortcut;
widths 16 and 32 have distinct values in at least one head. Every larger
candidate set has distinct values. A width-32, 256-candidate public table
has 1,048,576 bytes at int64 across the two heads; projection took 7.1 ms
and enumeration 39.5 ms locally. Public table construction does not implement
private indexing of selected scores. The initial prompt and later layers
are outside this public-row precompute.

## Reproduce

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_graph_scale \
  --integrated > target/graph-scale-sweep.json
```

From the checkout, use the existing installed native module for WAN runs:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-score-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_graph_scale", run_name="__main__")
' --integrated --binary 16 16 --binary 32 8 --binary 8 32 --binary 4 48 \
  --vocabulary 32 2 --no-sweep --no-public-precompute \
  > target/graph-scale-wan.json
```

Raw outputs: [admission and public tables](graph-scale-sweep.json),
[binary controls](graph-scale-binary-wan.json),
[integrated binary cycles](graph-scale-integrated-wan.json), and
[vocabulary comparisons](graph-scale-vocabulary-wan.json). See also the
[width-four cycle comparisons](../cycle/) for separate gate and norm choices.

Use `graph_scale_sweep(transform=...)` or
`await run_shared_graph_scale(transform=..., binary_profiles=((32, 16),))`
from `pllm.metrics.shared_graph_scale_probe`. The callback receives the combined
plan and adds a separate `transformed` arm. For example, the width-32 partial
quote with original norm and gates uses:

```python
from dataclasses import replace

def public_rows(plan):
    return replace(plan, precompute_embeddings=True, aggregate_equal_scores=True)
```
