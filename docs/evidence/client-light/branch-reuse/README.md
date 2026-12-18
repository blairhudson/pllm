# Certified prompt-column QK reuse

Enable `prune_certified_qk=True` on a sustained binary lookahead plan with
compact lookups. It composes with existing prefix-row reuse, equal-score
aggregation, and public embedding precomputation.

The equal-feedback certificate exhausts all four public Q/K embedding pairs.
For continuing steps at layer zero, the fused score slot consumes only the
private prompt column. The other raw QK products have no consumer, so admission
issues one prompt-column triple tile with a distinct operation ID. Runtime
uses fresh material for those retained products. Prompt and selected token
shares, the full-context reciprocal, floor order, and KV commits are unchanged.
The initial prompt step, later layers, and divergent public scores keep their
original QK schedule. No secret-derived branch or material reuse is involved.

## Matched results

[Benchmark output](local-wan.json). Both arms use the same generated fixture,
four native threads, and enforced 100 Mbps down / 40 Mbps up per party with
30 ms RTT. Dealer issuance and holder expansion are local. Online stream bytes
are per direction, excluding the separately recorded handshake.

| Scope | QK triples | Attention core triples | Material bytes / holder | Online bytes / direction | Exchanges |
|---|---:|---:|---:|---:|---:|
| 32 decisions, full request | 6,528 → 3,468 | 12,000 → 8,940 | 2,718,428 → 2,644,988 | 531,590 → 482,750 | 888 → 888 |
| 32 decisions, final layer-zero attention | 384 → 12 | 420 → 48 | 22,566 → 13,638 | 9,385 → 3,441 | 9 → 9 |
| 48 decisions, final layer-zero attention | 576 → 12 | 612 → 48 | 27,174 → 13,638 | 12,457 → 3,441 | 9 → 9 |

Final layer-zero attention uses **92.2% fewer core triples** at 48 decisions.
Across the measured 32-decision request, attention uses **25.5% fewer core
triples**, below the 30% whole-attention target. Request traffic fell 9.2%,
with no demonstrated latency gain (15.642 → 15.791 s peer execution).
The default 64-key tiles already cover these contexts in one QK exchange.
Focused tests also exercise shorter tiles, where pruning removes extra QK
exchanges.

Both 32-decision requests matched the independent token and committed-KV oracle,
depleted both inventories, and closed both peer sessions. All final-attention
arms matched the independent signed attention oracle. At 48 decisions the
full-request schedules quote 26,064 → 19,164 attention core triples (26.5%
fewer), but both exceed the existing opening cap: 19,348 floor/lookup lanes
versus 16,384. The retained optimization removes Beaver products, so it does
not change that cap or admit the full 48-decision request on its own.

## Reproduce

```sh
PYTHONPATH=target/native-score-installed uv run --no-sync python -c '
import pathlib, pllm, pllm._native, runpy
assert pathlib.Path(pllm._native.__file__).parent == pathlib.Path("target/native-score-installed/pllm").resolve()
pllm.__path__.insert(0, "python/pllm")
runpy.run_module("examples.benchmarks.client_light_branch_reuse", run_name="__main__")
' --threads 4
```
