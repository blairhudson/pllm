# Exact protected score-floor fusion

Experimental SDK operation for causal attention whose public bound proves
`floor(score² / (2*S)) == 0`. For each visible raw QK integer `x`, it returns
additive shares of `S + floor(floor(x/S) * c/S)`. Future positions are zero in
each party's output. For width-two heads at `S=256`, `c=181`; replacing both
floors by `floor(181*x/65536)` disagrees at `x=-257` and `x=363` even though
both values are inside the certified envelope.

## Construction and bounds

`shared_score_lookup.ScoreLookup` already lowers the exact polynomial to public
change points. Its raw lookup opens a protected comparison lane for **each**
change at each visible score; its after-first-floor lookup adds a separate
floor. Score fusion instead uses the same signed grid boundaries and one
independent uniform cyclic shift per visible score. It does not construct
comparison tensors or expand the cyclic table.

For public input contract `x ∈ [-B,B]`, set `z=x+B`, choose `N=2^b > 2B`, and
open `y=(z+r) mod N` once. With `t` a public table threshold, and
`J(q)=[q<r]`, the exact identity is

```
[z >= t] = 1 - [y < t] + J(y) - J((y-t) mod N).
```

The dealer extends the existing HMAC-SHA256 SDK DPF tree with one ring
correction per depth. At each depth, the two corrected streams agree off the
hidden point's prefix and have different control bits on the prefix; the
ring correction makes their signed sum exactly one on that prefix. A
strict suffix partitions into disjoint public sibling prefixes, so the
evaluator can compute an additive share of each `J` and directly accumulate
the public weighted differences. The evaluator visits only public query paths
and combines common prefixes. The two parties' local openings are residues
in `Z/NZ`; the output shares are in `Z/2^64Z`.

For `m` visible scores and `k` public changes in a slot:

- Per party key body: `m * (16 + 25*b)` bytes; ready material body:
  `m * (18 + 25*b)` bytes, including the two-byte local shift share. No expanded
  secret tables or suffix vectors. These are encoded body sizes, excluding
  Python object overhead and transport framing.
- Dealer: at most `10*b*m` HMAC calls across both roles. Evaluator:
  at most `3*b*(k+1)*m` per role. Evaluation streams one key per lane; workspace
  includes the public query trie for that lane and the slot's opening/output
  arrays. Issuance holds both roles' bodies, including temporary copies of
  the current slot during sealing.
- The issuer is trusted and offline. The two compute roles are assumed
  non-colluding and semi-honest. Independent uniform `r` makes `y` uniform;
  hiding `r` from a role holding one interval key relies on the domain-separated
  PRF tree construction. This experiment has no independent security review
  and does not provide malicious-party correctness. The caller must enforce
  the signed input bound through the public graph; there is no online range
  proof. Never give either role the test dealer or both inventories.

`projected_score_raw_bound` tightens the public Q/K box by using
`ceil(hidden_bound * row_L1 * row_multiplier / projection_scale)` per output
coordinate, then sums products of the matching coordinate bounds for each
Q/K head and takes their maximum. This holds for every integer hidden vector
inside the public bounds, including different bounds for current queries
and cached keys, with no assumptions about correlations between coordinates.
For this fixture, the previous raw bounds `882, 1058` tighten to `800, 1058`.
Generated public projection box corners attain both absolute bounds. In layer
two, legal hidden input coordinates in `[-90,90]` give raw values `-1012` and
`1058` for the same head, so even an asymmetric contiguous raw interval needs
more than 2,048 codes under the current box contract. The two layers therefore
use `b=11,12`, respectively. An independent bound on normalized-row
correlations could change this conclusion only if it excludes one or both
witnesses.

## Integration

1. Build a `ScoreFloorFusion` per layer/step, with the full score-sum shape,
   width-derived coefficient, certified raw bound, and reuse layout flag.
   Existing `zero_square` plus `reuse_attention` uses `(1, heads, 3, keys)` and
   `reuse_rows=True`. Keep the QK products, then replace `.score_truncate` and
   `.scale_truncate` with just `.score_fusion`. The result already includes
   the constant term and causal padding.
2. Build `ScoreFusionSchedule(base_graph_digest, stages)`. Reserve one floor
   opening per visible lane and the exact body costs with `residual_budget()`.
   For composition with reciprocal lookup, use the fusion graph digest as
   the base for `IndexedLookupSchedule`, subtract its costs as well, and use
   **its** graph digest for the remaining stock admission. Retain operation
   IDs and require that they do not collide with other parent opening IDs,
   including product/carry IDs. Count one duplex exchange per fusion slot.
3. Issue `ScoreFusionDealer(schedule, session_id, parent_admission=admission,
   indexed_schedule=indexed_schedule).issue()`. The SDK checks identity,
   composition and residual budgets before issuing material. Each
   `ScoreFusionParty(runtime, peer, own_inventory, max_opening_elements=...)`
   preflights its slot with `check(slot)`, then uses `await
   evaluate(slot, raw_scores)`. Route output to the existing weighted sum.
   Include the fusion sidecar in the parent's cancellation/close and
   include fusion slots in the parent burn-ledger capacity. The evaluator
   burns its operation before the exchange; on cancellation, malformed
   opening, or replay it aborts the local peer and clears unused material.
   Material has no transport/export codec in this standalone operation.

## Local benchmark and admission

Unshaped in-process peers, Python score kernel only. Both arms use identical
generated raw tensors and check every output against the signed integer oracle,
including zero padding. The kernel baseline is the SDK's two exact
Boolean-FSS floors. The offline full-response admission
uses the ordinary wide/compact SDK, plus indexed reciprocal where indicated.
No model-forward, WAN or production performance is claimed here.

| Decisions | Score floor lanes, old → fused | Saved | Kernel exchanges, old → fused | Fused key/body bytes per party | Fused issuer/evaluator HMAC bounds |
|---|---:|---:|---:|---:|---:|
| 16 | 1,728 → 832 | 896 | 64 → 16 | 252,512 / 254,176 | 95,680 / 187,200 |
| 32 | 6,528 → 3,200 | **3,328** | 128 → 32 | 971,200 / 977,600 | 368,000 / 720,000 |

The 32-decision saving includes 3,200 removed second-floor lanes and 128
padding lanes removed from the two old floors. Measured ring lanes match the
schedule on both roles. At 32 decisions, measured score-kernel peer frames
total 77,636 → 33,242 bytes per direction (handshake excluded).

| Local run | Kernel preparation, old → fused | Kernel online, old → fused |
|---|---:|---:|
| [16 decisions](local-16.json) | 2.773 s → 0.102 s | 9 ms → 325 ms |
| [32 decisions](local-32.json) | 11.351 s → 0.468 s | 24 ms → 1,355 ms |

| Offline full-response arm | 16-decision floor lanes | 32-decision floor lanes | 32-decision outcome |
|---|---:|---:|---|
| Unmodified | 11,728 | 29,210 | Opening cap rejected |
| Indexed reciprocal | 7,248 | 19,104 | Opening cap rejected |
| Fused score | 10,832 | 25,882 | Opening cap rejected |
| Fused score + indexed reciprocal | 6,352 | **15,776** | Admitted |

All four arms admitted at 16 decisions. The composed plan used
664,372 key bytes and 985,368 body bytes per party at 16 decisions. At 32 it
used 2,015,120 key bytes and 2,892,816 body bytes per party. The 32-decision
headroom is 608 floor lanes, 82,032 bytes under the 2 MiB key cap, and
5,495,792 bytes under the 8 MiB body cap.

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_score_fusion --decisions 16
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_score_fusion --decisions 32
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_score_fusion.py \
  tests/test_shared_score_lookup.py tests/test_shared_indexed.py tests/test_shared_dpf.py \
  tests/test_shared_attention_bounds.py tests/test_shared_attention_reuse.py \
  tests/test_shared_attention_zero.py
```

The suite passed 81 tests. The new tests check all integers in both raw
envelopes, all shifts and query boundaries for small interval domains,
negative rounding, both causal layouts, replay and cancellation, and
composed admission binding.
