# Exact projection-product lookup

`projection_product` removes the separate Beaver product and product floor
when the actual gate and up rows for each lane are publicly proportional.
Both stock mixed-score layers instead use a one-lane cyclic permutation:
**0 of 12 lanes** are eligible for single-index product fusion. Their
`projection_vector` fallback preserves the original lane order and the
complete mixed48/mixed64 schedules.

## Exact signed floors

For signed hidden bound `H`, write the same-lane public rows as signed
integer multiples of one primitive row `w`. The raw index `z = w · hidden`
has bounds `[-H‖w‖₁, H‖w‖₁]` and is available by local linear evaluation
of the existing activation shares. The table evaluates both original
projection floors `g = floor(z c_g / D_g)` and `u = floor(z c_u / D_u)`,
then stores `floor(floor(g(g + 2S)/(4S)) u / S)`. Coefficients `c_g` and
`c_u` include the row multipliers. Negative values, negative nonmultiples
and opposite-signed proportional rows preserve the signed floors.

If the entire layer cannot use the raw domains, a finer same-lane up code
can also serve as the index when its public projection ratio to gate is a
positive integer `d`: `floor(floor(d x)/d) = floor(x)` for signed `x`.
If a layer cannot take either path, it takes the existing activation
lookup when eligible, then multiplies by the actual up lane. The exact
unfused MLP handles layers ineligible for that lookup. The existing table
domain, signed projection and product bounds, and one-use indexed lookup
admission apply.

## Evidence

[Local output](local16.json) uses generated MLP rows, staged dealer packets
and unshaped in-process peers. Both matched arms in each cohort exactly
match the signed integer oracle. The positive control changes the public
up rows (`4 × gate` instead of `4 × roll(gate, 1)`) in both arms and
tests all 36 candidate elements per pair.

| Cohort | Arm | Exchanges/pair | Floor + lookup elements / 16 decisions | Opened ring words/party | Keys/party |
|---|---|---:|---:|---:|---:|
| Stock cross-lane | Vector or product request | 9 | 912 | 1,488 | 191,760 B |
| Rewired same-lane | Vector | 9 | 912 | 1,488 | 191,760 B |
| Rewired same-lane | Product | 5 | 624 | 624 | 127,248 B |

The original mixed48 and mixed64 graphs have identical schedules with
either flag (including lookup fingerprints). Half the fallback slots
return activation and up together from a raw index; half use the separate
up floor and activation lookup. Mixed48 still quotes 11,245 floor and
lookup elements. Mixed64 still quotes **16,509 / 16,384** and misses
admission by 125 elements. The same-lane win does not apply to those
weights.

A rectangular bivariate table could index the pair of different raw
projections by a single public radix packing, but the certified rectangles
span **162,197–1,221,025** entries per lane; all exceed the existing
1,024-entry row cap. A rectangular table over the two separately floored
codes still needs **5,004–15,314** entries per lane and keeps the projection
floor exchange. Even omitting the other graph costs, the dense quantized
rectangles cost **3,538,944 bytes per party per pair** against the 2 MiB
session key cap. These are estimates for rectangular packing, not lower
bounds for arbitrary compressed bivariate protocols.

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_projection_product
uv run --no-sync pytest -q tests/test_shared_projection_product.py tests/test_shared_gate_fusion.py
```
