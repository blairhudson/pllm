# Replenished binary feedback

Each measured arm starts with one READY response, runs two or three independent
**execute → retire → refill** cycles, and finishes with a fresh READY replacement.
The last replacement is checked and burned offline when the harness closes.
The initial fill is also measured. `full_tokens_per_second` divides committed
decisions by wall time from the initial READY boundary through the final READY
boundary. `cold_tokens_per_second` also charges the initial fill.

Each cycle starts pre-stocked, so the same runs give two matched comparison
rates: `pre_stocked_tokens_per_second` charges peer setup, handshake, execution,
verification and cleanup; `peer_step_tokens_per_second` charges only timed
peer steps. Neither rate includes refill. The full rate charges dealer issuance
and encoding, complete dealer delivery to both holders, holder expansion, prompt
sharing, peer execution and teardown. Fixture construction and generation of
the independent oracle precede timing; each execution checks the oracle inline.

## Certified first-layer outputs

**64 binary decisions reached 3.762 replenished TPS, 48 peak exchanges per
pair and 1,546,187 key bytes per party.** This is a generated width-four,
two-layer fixture. The speedup depends on a property of its quantized
weights and public bounds. The separate [256-candidate private vocabulary
benchmark](../vocabulary-radix/#replenished-256-candidate-responses) reached
0.411 replenished TPS at 11 decisions.

`--precompute-layer` checks each pair independently. It bounds the prompt
projection, both possible feedback values and all prior token histories,
including the original signed floors. For the pair ending at decision 10
the two candidate outputs are fixed, but the shorter common row is still
unresolved. Starting with the pair ending at 12, both visible lengths give
the same singleton output for each possible input token. Only then can the
parties use their resident token shares to select the first-layer output
and second-layer QKV locally. They still stage and commit full first-layer
KV. Uncertified pairs run the ordinary shared layer.

| Decisions | Feedback | Allocation | Floor/lookup elements | Key B/party | Prompt | Feedback | Exchanges/response | Pre-stocked TPS | Replenished TPS |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 48 | [Packed](layer48.json) | Strict 48 | 7,657 | 1,169,342 | 48 | 27–48 | 753 | 3.247 | 3.009 |
| 48 | Packed | Soft 1.6 MB | 7,657 | 1,504,516 | 48 | 20–43 | 600 | 4.169 | **3.754** |
| 48 | [Boolean](layer-boolean48.json) | Strict 48 | 7,657 | 899,940 | 48 | 31–48 | 838 | 3.295 | 3.106 |
| 48 | Boolean | Soft 1.6 MB | 7,657 | 1,197,702 | 48 | 24–47 | 701 | 3.930 | 3.624 |
| 64 | [Packed](layer64.json) | Strict 48, 2 MiB | 11,433 | 1,748,970 | 48 | 27–48 | 969 | 3.433 | 3.132 |
| 64 | [Boolean](layer-boolean64.json) | Strict 48 | 11,433 | 1,243,952 | 48 | 31–48 | 1,096 | 3.301 | 3.078 |
| 64 | Boolean | Soft 1.6 MB | 11,433 | 1,546,187 | 48 | 24–47 | 903 | 4.120 | **3.762** |

Each arm ran two full cycles on the same shared 100/40 Mbps links with
30 ms simulated RTT. All token and KV prefixes matched. The strict allocator
minimizes keys subject to a per-pair exchange limit. The soft allocator
spends available key bytes to save exchanges. At 48 decisions, Boolean
feedback saved 306,814 B per party at the soft target but needed 101 more
exchanges than packed feedback. At 64 decisions the strict
packed arm exceeded 1,600,000 B by 148,970 B. Switching to Boolean feedback
saved 505,018 B at the same strict peak. Reinvesting part of that saving in
faster floors removed 193 exchanges per response and left 53,813 B to spare.

Reproduce with the mixed command below, adding `--compact-qkv
--precompute-layer`. Replace the methods with `--method global_floor_target
--method global_wide_floor_pack` at 48 decisions. For 64 packed decisions use
`--decisions 64 --method global_floor_target --method global_full_floor_target`.
For Boolean feedback at either length use `--score-encoding boolean_feedback`
with `--method global_floor_target --method global_wide_floor_pack`.

## Compact QKV and strict exchange budgets

**64 decisions fit the original admission caps.** Compact QKV reduced the
floor/lookup count from 16,509 to 16,023 (limit 16,384). At that length
[packed feedback](qkv64.json) still exceeded the 2 MiB key limit. Using
[Boolean selectors](../score-compression/) on feedback instead reduced
lookup keys to 1,217,185 B per party and allowed two complete cycles. The
longest Boolean comparisons alone pushed the fixed stage cost to 50
exchanges, so the strict 48-exchange arm refused before issuance.

At 48 decisions, compact QKV reduced the minimum key allocation for 48
exchanges from [1,865,704 B](../floor-pack/) to 1,832,598 B with packed
feedback. The soft allocator fits 1,600,000 B at 54 exchanges. A soft target
can be exceeded when even the least expensive allocation costs more; the
hard admission limits always apply.

| Decisions | Feedback | Allocation | Key B/party | Prompt | Peak feedback | Exchanges/response | Pre-stocked TPS | Replenished TPS |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 48 | [Packed](qkv48.json) | Strict 48, 2 MiB | 1,832,598 | 48 | 48 | 1,152 | 2.334 | **2.173** |
| 48 | Packed | Soft 1.6 MB | 1,599,620 | 54 | 54 | 1,293 | 2.153 | **2.017** |
| 48 | [Boolean](boolean48.json) | Strict 48, 2 MiB | 1,768,281 | 48 | 48 | 1,152 | 2.503 | **2.343** |
| 48 | Boolean | Soft 1.6 MB | 1,599,176 | 51 | 51 | 1,219 | 2.210 | **2.071** |
| 64 | [Boolean](boolean64.json) | Soft 1.6 MB | 1,743,133 | 67 | 66 | 2,039 | 1.872 | **1.778** |

Each row used two fresh responses on the generated width-four, two-layer
binary fixture with 30 ms simulated RTT, enforced 100/40 Mbps download/upload
shared per party, dealer delivery and idle refill. All token and KV prefixes
matched. Each execution closed both peers with empty stock and refilled under
a fresh session ID.

Reproduce with the mixed command below, adding `--compact-qkv` and replacing
the methods with `--method global_floor_target --method global_full_floor_target
--method global_wide_floor_pack`. Use `--score-encoding boolean_feedback`
for the Boolean comparison. For the 64-decision packed refusal use `--decisions
64 --native-threads 0` without either native executor flag. For the 64-decision
measurement use the native executors, `--decisions 64 --score-encoding
boolean_feedback` and omit `global_floor_target`.

## Second-layer attention at 48 decisions

**Mixed scores reached 2.057 replenished TPS with 48 prompt exchanges and
44–45 per feedback pair.** This used 2,094,455 key bytes per party. The
fastest run below 1,600,000 B reached 1.896 TPS and needed 55 exchanges
at peak. No arm in that earlier comparison met all three targets together.

Each new arm ran two fresh responses on the same generated width-four,
two-layer binary decoder. Peer and dealer TCP used 30 ms simulated RTT and
enforced 100 Mbps download / 40 Mbps upload shared per party. All 768 new
decisions matched the reference tokens and committed KV prefixes. Every
response depleted both inventories and closed both peers.

| Change | Allocation | Floor/lookup elements | Key B/party | Prompt | Feedback | Exchanges/response | Replenished TPS |
|---|---|---:|---:|---:|---:|---:|---:|
| [Previous inverse-only baseline](rtt30-graph-inverse-48.json) | Full | 16,141 | 2,096,595 | 67 | 66–67 | 1,588 | 1.649 |
| [Prune certified QK](prune48.json) | Full | 16,141 | 2,096,595 | 67 | 66–67 | 1,588 | 1.613 |
| [Add indexed probabilities](vector48.json) | Full | 12,541 | 2,095,677 | 61 | 59–61 | 1,449 | 1.733 |
| [Packed scores, square + inverse norm, projection interval](combo48.json) | Packed | 11,677 | 1,599,732 | 56 | 55–56 | 1,340 | 1.883 |
| [Same graph](full48.json) | Full | 11,677 | 2,097,021 | 50 | 45–46 | 1,102 | 2.095 |
| [Projection vector](project48.json) | Packed | 11,245 | 1,599,618 | 55 | 54–55 | 1,301 | **1.896** |
| Projection vector | Full | 11,245 | 2,096,103 | 49 | 44–45 | 1,067 | **2.177** |
| [Mixed scores, projection vector](mixed48.json) | Packed | 11,245 | 1,599,710 | 55 | 54–55 | 1,300 | 1.775 |
| Mixed scores, projection vector | Full | 11,245 | 2,094,455 | **48** | **44–45** | 1,067 | **2.057** |

[QK pruning](../branch-reuse/) saved 6,900 products without removing a
duplex. [Indexed probabilities](../probability-fusion/) removed 3,600
floors. [Packed score selectors](../score-compression/) reduced second-layer
score keys from 1,122,432 to 588,756 B per party, at the cost of one
conversion exchange per pair. Mixed scores use interval keys on the prompt
and packed keys on feedback. At full allocation this saved one prompt
exchange but left the total unchanged. Cold throughput was 1.985 TPS for
that arm. [Independent tile batching](../round-schedule/) was measured
separately; these graphs already use a single QK tile per layer.

At [64 decisions](mixed64.json) both mixed allocations refused before issue:
16,509 elements exceed the 16,384 cap by 125. Lookup keys alone cost
1,759,615 B per party. See [width admission](../width-admission/) and
[private vocabulary feedback](../vocabulary-radix/) for separate scaling runs.

Reproduce the mixed comparison with a native-enabled SDK:

```sh
python -m examples.benchmarks.client_light_cycle \
  --cycles 2 --decisions 48 --rtt-ms 30 --native-threads 4 \
  --native-arithmetic --native-score --reuse-attention --compact-lookups \
  --fuse-norm-tail --precompute-embeddings --aggregate-equal-scores \
  --prune-certified-qk --indexed-probability --score-encoding packed_feedback \
  --norm-lookup square_inverse_interval --gate-fusion projection_vector \
  --method global_wide_floor_pack --method global_full_wide_fused
```

Use `--decisions 64` for refusal. Earlier outputs record `packed_scores`:
`true` maps to `--score-encoding packed_point`, `false` to `interval`.
Use `projection_interval` for the first packed comparison. For the first
two ablations use `inverse_interval`, omit `--gate-fusion`, and omit
`--indexed-probability` for pruning alone.

## Earlier graph changes at 32 and 48 decisions

**32 decisions reached 2.255 replenished TPS with 1,597,609 key bytes per
holder.** Feedback pairs used 47–48 exchanges, but the private prompt pair
needed 50. **48 decisions now fit** at 16,141 of 16,384 floor/lookup elements.
The fastest measured 48-decision arm reached 1.649 TPS, with 66–67 exchanges
per feedback pair and 2,096,595 key bytes per holder. No arm met every target.

Each arm used the same generated width-four, depth-two binary decoder, two
cycles, 30 ms RTT and shared 100/40 Mbps download/upload per party. All 640
decisions across the 16 executed responses matched the integer oracle for
tokens and committed KV prefixes. Both peers closed with depleted inventory
on every response. Refusals below issued no material.

| Decisions | Norm / gate | Allocation | Key B/holder | Prompt pair | Feedback pairs | Total exchanges | Replenished TPS |
|---:|---|---|---:|---:|---:|---:|---:|
| 32 | [Square + inverse / fused](rtt30-graph-full-32.json) | Packed | 1,597,316 | 50 | 47–48 | 759 | 2.218 |
| 32 | Square + inverse / fused | Standard | 1,597,609 | 50 | 47–48 | 763 | **2.255** |
| 32 | [Inverse / fused](rtt30-graph-gate-32.json) | Packed | 1,598,492 | 54 | 50–51 | 808 | 2.141 |
| 32 | Inverse / fused | Full | 2,043,937 | 54 | 47 | 759 | 2.233 |
| 48 | [Square + inverse / fused](rtt30-graph-full-48.json) | Packed, Full | refused | — | — | — | — |
| 48 | [Inverse / fused](rtt30-graph-gate-48.json) | Packed | 2,086,023 | 79 | 68 | 1,643 | 1.573 |
| 48 | Inverse / fused | Full | 2,097,132 | 69 | 67–68 | 1,630 | 1.561 |
| 48 | [Inverse / original](rtt30-graph-inverse-48.json) | Packed | 1,981,911 | 83 | 72 | 1,739 | 1.514 |
| 48 | Inverse / original | Full | 2,096,595 | 67 | 66–67 | 1,588 | **1.649** |

[Precomputed public projections](../embedding-precompute/) save seven
exchanges per feedback pair in isolation. [Equal-score grouping](../attention-group/)
reduces first-layer probability floors where every candidate score is certified
equal. At 48 decisions, [square + inverse RMSNorm](../norm-fusion/) with
[fused gates](../gate-fusion/) needed 1,630,419 B for lookups alone, leaving
too little space for floors. Switching to inverse-only saved 189,216 B.
Keeping the original gates saved another 175,824 B, enough for the full-budget
allocator to buy faster floors and remove 42 exchanges per response. See the
[width and vocabulary sweep](../graph-scale/) for the remaining limits.

Reproduce with a native-enabled SDK. For the table, use `global_wide_floor_pack`
([Packed](../floor-pack/)), `global_wide_fused` (Standard), or
`global_full_wide_fused` (Full). Packed and Standard target 1,600,000 B and
fall back to minimum key cost when infeasible. All enforce the 2 MiB cap.
Set `--decisions 48` for longer runs, `--norm-lookup inverse_interval` for
inverse-only and omit `--gate-fusion interval` for original gates.

```sh
python -m examples.benchmarks.client_light_cycle \
  --cycles 2 --decisions 32 --rtt-ms 30 --native-threads 4 \
  --native-arithmetic --native-score --reuse-attention --compact-lookups \
  --fuse-norm-tail --precompute-embeddings --aggregate-equal-scores \
  --norm-lookup square_inverse_interval --gate-fusion interval \
  --method global_wide_floor_pack --method global_wide_fused
```

## 32 decisions with compact lookups

**Two arms cleared 1.5 replenished TPS in both cycles.** The fastest measured
arm used 2,091,388 key bytes per holder. Limiting the allocator to a target
of 1,600,000 bytes cost 142 additional exchanges per response and missed
1.5 TPS in both cycles.

The [allocation comparison](rtt30-allocation-32.json) and [combined
comparison](rtt30-compact-32.json) used the same generated width-four
decoder, two cycles per arm, 30 ms RTT, enforced 100/40 Mbps per party,
attention reuse and four native threads for point preparation, arithmetic
and [score intervals](../native-score/). All 448 decisions across 14
responses matched the independent token and KV-prefix oracle.

| Lookups / norm tail | Method | Key B/holder | Exchanges/response (per pair) | READY TPS | Replenished TPS | Cold TPS |
|---|---|---:|---:|---:|---:|---:|
| Original | fused | 2,095,892 | 1,271 (77–82) | 1.465 | 1.332 | 1.270 |
| Original | wide_fused | 2,097,152 | 1,200 (73–78) | 1.482 | 1.377 | 1.329 |
| Original | global_wide_fused | 1,818,608 | 1,392 (87) | 1.271 | 1.194 | 1.159 |
| Original | global_full_wide_fused | 2,096,180 | 1,199 (74–75) | 1.475 | 1.364 | 1.315 |
| Compact / fused | wide_fused | 2,096,140 | 981 (60–62) | 1.780 | **1.642** | 1.581 |
| Compact / fused | global_wide_fused | 1,598,908 | 1,122 (68–71) | 1.572 | 1.464 | 1.416 |
| Compact / fused | global_full_wide_fused | 2,091,388 | 980 (60–62) | 1.828 | **1.676** | 1.609 |

`wide_fused` uses [one-opening 16-bit floors](../wide-arithmetic/) instead
of split-byte floors. This removes four exchanges per pair before short-floor
reallocation. The [global allocator](../global/) targets 1,600,000 B or the
full 2 MiB (`global_full_`); it uses the cheapest admissible encoding if the
soft target is infeasible, as in the original 1,818,608 B row.

[Compact lookup keys](../lookup-compact/) fell from 1,181,120 to 569,764 B
per holder. This freed space for faster short floors. Compact lookups saved
1,500 opened elements and [RMSNorm tail fusion](../width/) saved 384 more,
leaving 13,892. The fastest arm took 19.613 and 18.566 s, including 1.620
and 1.557 s of idle refill. Each replacement sent 2,893,082 TCP bytes per
holder. The full-budget allocators differed by one exchange per response;
two cycles are insufficient to establish a consistent winner between them.

The [dependency audit](../batch/) found 56 serial operations per pair.
The combined schedule still has 56, above the 48-exchange target even
before extra rounds for packed floors. At [48 decisions](rtt30-compact-48.json)
all three arms refused before issuance: 24,292 opened elements exceed
16,384 by 7,908. Lookup keys alone fit at 1,221,750 B per holder. There is
no 48-decision throughput measurement.

## Compact keys with shared attention

[Three 16-decision cycles per method](rtt30-integrated.json), both using
common-row attention reuse, four native preparation threads and the same
30 ms RTT, 100/40 Mbps profile. Compact keys cleared 1 TPS in every
replenished cycle (11.453–11.499 s each). The matched budgeted control
took 16.090–16.325 s. All six responses matched every token and KV prefix,
ending with the same 128 KV words as the original 16-decision run.

| Method | Exchanges/response | Pre-stocked TPS | Replenished wall (s) | Replenished TPS | Cold TPS |
|---|---:|---:|---:|---:|---:|
| Budgeted | 678 | 1.356 | 48.619 | 0.987 | 0.906 |
| Compact | 633 | 1.546 | 34.431 | **1.394** | **1.350** |

Per replacement, byte counts are per holder; times are medians for both
holders combined. Each method issued four distinct sessions, depleted both
inventories on every response and retired the last unused replacement.

| Method | Keys and tables (B) | Dealer TCP (B) | READY body (B) | Issue + encode (s) | Delivery (s) | Expansion (s) |
|---|---:|---:|---:|---:|---:|---:|
| Budgeted | 2,089,258 | 2,544,350 | 2,850,226 | 1.869 | 1.058 | 1.437 |
| Compact | 777,058 | 1,288,126 | 1,172,322 | 0.373 | 0.544 | 0.200 |

The compact dealer sends arithmetic comparison keys, small direct tables
and packed point keys. Each holder replaces 344,746 B of packed point keys
with prepared prefixes. READY body = 1,291,504 B admitted material − 344,746 B
discarded bodies + 225,564 B total prefixes. Admission and delivery still
charge the packed keys. These are material bytes, not process memory.

## Original measurements

[Three cycles per arm at 2 decisions](rtt30-2-decisions.json) and
[at 16 decisions](rtt30-16-decisions.json), 30 ms RTT, native point preparation
with four workers:

| Response | Method | Peer steps TPS | Pre-stocked TPS | Replenished wall (s) | Replenished TPS | Cold TPS |
|---|---|---:|---:|---:|---:|---:|
| 2 decisions | Budgeted | 1.981 | 1.940 | 4.630 | **1.296** | 1.155 |
| 2 decisions | Hybrid tree | 1.173 | 1.161 | 5.860 | **1.024** | 0.987 |
| 16 decisions | Budgeted | 1.405 | 1.402 | 54.747 | 0.877 | 0.789 |
| 16 decisions | Hybrid tree | 1.150 | 1.148 | 54.541 | 0.880 | 0.813 |

Two-decision budgeted feedback hit 1 TPS in every complete cycle (1.532–1.558 s
per pair). Hybrid tree crossed 1 TPS from READY stock but missed when charging
the initial fill and the final replacement. Both produced `[0, 1]` each
response, with final KV digest
`5fad31511a626fece15c8a2225623c15f154deb1b21bfdfe17ebf366d46046ac`.
Both 16-decision arms exceeded 1 TPS pre-stocked but missed in every
replenished cycle (budgeted 18.191–18.298 s, hybrid tree 17.908–18.624 s).
All 16-decision responses produced eight `[0, 1]` pairs with final KV digest
`7dc41a010303d9d89e3d04a57c636a7fb6ef495635732600fc968bf1093ef943`.

Per-response dealer stream bytes and median transfer time across the three
replacement fills; peer bytes include the handshake:

| Response | Method | Dealer → party 0 | Dealer → party 1 | Dealer total delivery (s) | Peer bytes/direction | Peer exchanges |
|---|---|---:|---:|---:|---:|---:|
| 2 decisions | Budgeted | 1,088,118 B / 0.232 s | 1,088,118 B / 0.230 s | 0.464 | 26,670 | 62 |
| 2 decisions | Hybrid tree | 96,374 B / 0.034 s | 130,020 B / 0.038 s | 0.073 | 37,896 | 105 |
| 16 decisions | Budgeted | 2,643,854 B / 0.544 s | 2,643,854 B / 0.542 s | 1.088 | 377,316 | 701 |
| 16 decisions | Hybrid tree | 1,797,934 B / 0.374 s | 2,354,270 B / 0.484 s | 0.860 | 436,542 | 840 |

Median issue/encode and holder expansion took 0.026/0.020 s (budgeted) and
0.035/0.120 s (hybrid tree) for the two-decision response; at 16 decisions
they took 3.203/2.557 s (budgeted) and 0.718/2.657 s (hybrid tree).
Each delivery total includes TCP relay setup and teardown.

## Indexed reciprocals and fused scores

Before native score evaluation and compact lookups, indexed reciprocals
were fastest at 16 decisions and score fusion was needed to fit 32.
The [16-decision run](rtt30-lookup-16.json) and
[32-decision run](rtt30-lookup-32.json) each use three replenished cycles
per admitted arm, 30 ms RTT, 100/40 Mbps per party, prefix attention reuse
and four native threads for Boolean preparation and compact arithmetic.
Each response starts from its own prompt. All 18 responses matched the
greedy integer oracle for every token and KV prefix. Each consumed a distinct
session, closed both peers and refilled from empty before the next response.

| Decisions | Method | Opened elements | Key B/party | Material B/party | Exchanges total (per pair) | READY TPS | Replenished TPS | Cold TPS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | compact | 11,728 | 777,058 | 1,291,504 | 633 (74–80) | 1.414 | 1.287 | 1.249 |
| 16 | adaptive | 11,728 | 1,768,216 | 2,233,630 | 507 (62–64) | 1.744 | 1.525 | 1.465 |
| 16 | indexed | 7,248 | 1,586,792 | 1,906,664 | 496 (62) | 1.807 | **1.607** | 1.550 |
| 16 | fused | 6,352 | 1,452,232 | 1,732,296 | 480 (60) | 1.772 | 1.574 | 1.518 |
| 32 | fused | 15,776 | 2,095,892 | 2,969,592 | 1,271 (77–82) | 1.306 | **1.185** | 1.149 |
| 32 | compact_fused | 15,776 | 2,015,120 | 2,892,816 | 1,308 (78–82) | 1.279 | 1.163 | 1.129 |

`adaptive` changes the [short-floor allocator](../adaptive/). `indexed` adds
[private reciprocal tables](../indexed/). `fused` adds [exact score fusion](../score-fusion/)
to `indexed`; `compact_fused` uses both lookups with the compact allocator.
`CycleLookups` binds the lookup schedules to the graph and reserves their
costs before allocation. Both records carry the holder's own lookup shares
through the same one-use delivery and retirement path as the wide floors.

At 16 decisions, indexed took 9.935–9.973 s per replenished cycle. Fusing
saved two exchanges per pair but increased mean READY response time from
8.856 to 9.030 s. No arm reached 48 exchanges per pair.

At 32 decisions, adaptive and indexed refused before delivery: 29,210 and
19,104 elements respectively exceed 16,384. Fusion saved another 3,328,
leaving 608 elements and only 1,260 key bytes per party for the adaptive
allocator. The fastest run took 80.980 s for 96 decisions. Mean READY
response alone took 24.494 s, above the 21.333 s budget for 1.5 TPS.
Idle refill added 2.499 s on average, including actual dealer delivery
(2,962,758 TCP stream bytes per holder). Eliminating refill alone cannot
meet the target.

## Protocol and limits

- All arms use the generated two-layer width-four lookahead binary decoder
  with zero-square scores, reciprocal lookup, and secret-shared feedback and
  KV. The harness checks each decision and every committed KV word against
  independent greedy integer prefix replay.
- The budgeted arm uses `prepare_wide_steps(..., direct_comparisons=True)`
  at the existing aggregate limits. Its wire packet carries dense ring shares
  and direct arithmetic table shares, plus packed Boolean DPF bodies. The
  existing wide dealer expands its temporary stock before encoding; that
  expansion is charged. The dealer burns that stock after encoding, and the
  holders independently expand the received records. No bandwidth estimate or
  seed-compression credit is used for the direct tables.
- The hybrid-tree control sends the existing seeded/packed compact format
  through the same delivery path. The arms deliberately use their respective
  available codecs; the comparison measures the complete methods.
- Real length-framed binary records travel over SDK-paced loopback TCP. Both
  serial dealer flows charge the same dealer upload bucket (`anchor` in the
  delivery relay's ledger). Each link enforces 15 ms one-way delay, 100 Mbps
  down and 40 Mbps up per party. The separate peer relay runs only after
  delivery and preparation complete. Stream counters include application
  framing and exclude TCP/IP headers and retransmissions.
- `SharedCycleStock` admits one offline refill only when empty and idle.
  Responses claim their row before the first await, consume every scheduled
  entry, and retire both peers before refill. Failed delivery burns both
  records; a failed or cancelled response burns remaining inventory. No
  asynchronous preparation overlaps a response.
- This is an in-process trusted dealer experiment. The harness supplies prompt
  shares and reconstructs verification outputs locally. There is no client WAN
  transport, trained-model claim, or production activation.

## Reproduce

Use the [installed native module](../native-prep/README.md#reproduce) with
checkout Python. Use `--decisions 16` for the longer response and append
`--method budgeted --method compact --reuse-attention` for the integrated run:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_cycle", run_name="__main__")
' --cycles 3 --decisions 2 --rtt-ms 30 --native-threads 4
```

For the lookup runs, use a [native arithmetic build](../native-arithmetic/README.md#reproduce)
in the import path above. Replace the arguments after the Python snippet
with one of these two lines:

```text
--cycles 3 --decisions 16 --rtt-ms 30 --native-arithmetic --reuse-attention --method compact --method adaptive --method indexed --method fused
--cycles 3 --decisions 32 --rtt-ms 30 --native-arithmetic --reuse-attention --method adaptive --method indexed --method fused --method compact_fused
```

For the allocation and compact comparisons, use a current release wheel
with native score and wide arithmetic support. Use the same snippet above
with the installed wheel directory and these arguments, respectively.
Repeat the second line with `--decisions 48` for the admission result.

```text
--cycles 2 --decisions 32 --rtt-ms 30 --native-arithmetic --native-score --reuse-attention --method fused --method wide_fused --method global_wide_fused --method global_full_wide_fused
--cycles 2 --decisions 32 --rtt-ms 30 --native-arithmetic --native-score --reuse-attention --compact-lookups --fuse-norm-tail --method wide_fused --method global_wide_fused --method global_full_wide_fused
```

SDK entry points: `CompactPrepPacket.deliver()` stages only a verified
received record. Use `prepare_wide_steps(..., compact_comparisons=True,
for_delivery=True)` to retain packed keys until `packetize_wide_preparation()`
consumes the dealer inventory and produces two delivery records.
`SharedCycleStock.refill()` and
`respond()` own the one-row lifecycle, and `run_shared_cycle_probe()` runs
the matched measurement.

Focused regressions cover late peer failure, delivery failure, no active
refill, compact READY byte accounting and exact token/KV parity with
matched network ledgers.

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_cycle.py tests/test_shared_compact_prep.py \
 tests/test_shared_sustained.py tests/test_shared_native_prep.py \
 tests/test_shared_wide_truncation.py tests/test_shared_compact_fss.py \
 tests/test_wan_exchange.py
```
