# Exact reciprocal convergence

[Offline results](offline.json) certify minimum common Newton step counts for
the declared public intervals. The target is the existing **four-step integer
reciprocal**, with its rounded public initializer and both floors per step.

**No savings for the generated layer, binary feedback or KV fixtures.** All
require four steps, including both feedback lookahead branches and resident
versus replay KV. The alternate initializers remove no additional floor in
these fixtures. The checks cover 262 generated head rows against the existing
clear attention oracle; greedy feedback still gives `[0, 1]`.

| Geometry | Minimum steps | Projected dependent duplex exchanges saved |
| --- | ---: | ---: |
| Layer: prefill / resident decode | 4 / 4 | 0 (90 / 88 full-layer exchanges) |
| Feedback: serial / lookahead | 4 / 4 | 0 (348 / 181 full-stack exchanges) |
| Layer bound: decode at 8, 64 or 256 keys | 3 | 10 |
| Layer bound: 1 or 4 queries at 1,024 keys | 2 | 20 |
| Layer bound: decode at 4,096 keys | 1 | 30 |
| Feedback layer 2 or KV bound: decode at 4,096 keys | 3 | 10 |

Long-context rows are public geometry projections using the same producer
bounds, not executions of a larger decoder. At 15 ms one-way propagation,
10/20/30 exchanges project to 150/300/450 ms of propagation saved. Round
estimates expand exact floors with the SDK's existing backend schedule and
retain the reduced public first-product and first-update rules. The
lost-elision control replaces seed `12` with `13`: three discarded iterations
remove 18 exchanges, but restoring its first product floor costs two, for
16 net. No transport was exercised.

## Certificate

`pllm.runtime.shared_convergence.certify_reciprocal_convergence` takes only
public attention scales, causal geometry and admitted Q/K producer bounds
after projection. It applies both existing score floors to the signed dot
bound, bounds `E(s) = S + s + floor(s²/(2S))` at the two score endpoints,
and enumerates **every integer** between `count × E(low)` and
`count × E(high)` inclusive. Interval derivation never uses generated score
observations. The Q/K code bounds are 65 for the layer and feedback layer 1,
122 for feedback layer 2, and 133 for KV.

The search tests positive, signed-gap-admitted integer initializers with
nonnegative first residual, including the default and the public midpoint
candidate. It rejects mismatches early but accepts only after full coverage.
It checks each possible step count separately, then intersects them across
causal rows; matching at one step does not guarantee matching after another
step. At equal step count it prefers seeds that preserve the most exact
public floor elisions. The certificate includes the geometry, chosen seeds
and floor flags, and per-row default counterexamples. Bounds above one
million denominator codes or eight million charged visits raise
`ConvergenceRefusal`; the 1,024-row prefills refuse by interval size, while
two four-query cases at 1,024 keys refuse by work budget.

This is an offline choice for later exact protected scheduling. Integration
must bind the same geometry, bounds, seeds and floor flags in preparation and
execution; zero-step choices also need an explicit executor path. Current
protected execution does not consume this certificate.

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_convergence
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_convergence.py
```
