# Exact multiplication/rescale: local operator comparison

```sh
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_fusion.py
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_fusion.py
```

[`local.json`](local.json) records one run over public 4×4 encoded inputs,
including negative and positive nonmultiples, broadcast inverse shares, a test
dealer and local queues. Both parties use the shared SDK transport and exact
kernels. Timings are local single samples; the peer byte counters measure
serialized SDK frames, excluding the separately reported handshake. No WAN or
whole-layer timing was measured.

| Coefficients and backend | Rewrite | Dependent exchanges | Online bytes per party | Material body bytes per party |
|---|---|---:|---:|---:|
| `[256, 128, 64, 0]`, Beaver carry | Fuse floors | 17 → 11 | 9,596 → 6,216 | 8,576 → 5,504 |
| `[256, 128, 64, 0]`, hybrid-tree profile (short FSS slots) | Fuse floors | 5 → 3 | 1,817 → 1,188 | 6,336 → 3,904 |
| `[256, 240, 224, 256]`, Beaver carry | Cancel factor 16 | 17 → 13 | 9,596 → 7,272 | 8,576 → 6,528 |
| `[256, 240, 224, 256]`, hybrid-tree profile (short FSS slots) | Cancel factor 16 | 5 → 5 | 1,817 → 1,817 | 6,336 → 5,248 |

All arms matched 16/16 signed integer outputs against independent Python
floors. Each retains one core triple per lane. The fused short-FSS arm also
had slower local issuance in this sample despite lower material bytes.

## Arithmetic and round limit

For secret product `p`, public scale `S = 2**b`, and public lane coefficient
`c`, preserve `((p // S) * c) // S`. With `c = 2**k`, `0 <= k <= b`,
`floor(floor(p / 2**b) / 2**(b-k)) = floor(p / 2**(2*b-k))`. This identity
holds for negative integers too, by Euclidean division. With `c = 0` the
lane stays zero. Cross-lane shift alignment uses a local public multiplication
by `c / g`, where `g` is the largest common power of two dividing `S` and
every nonzero coefficient. For arbitrary signed coefficients, cancelling `g`
only at the second floor is exact, since `(z*c) // S = (z*(c/g)) // (S/g)` for
integer `z = p // S`. Moving the first floor through a non-dyadic coefficient
can change the answer: `p=274`, `c=240`, `S=256` gives `0` with two floors and
`1` with a naive single floor. Bounds cover the original and rewritten
intermediates; all exact floor inputs keep the existing strict `2**62` gap.

A general secret×secret product followed by one exact floor still takes
`1+b` dependent exchanges for a `b`-bit Beaver-carry floor, or `1+2` for
short FSS. The Beaver opening provides both masked differences needed to fix
the product share. The next masked opening cannot be formed from that share
before receiving them with the current independent correlations. The rewrite
saves floors or carry work after this dependency; it does not fuse the
underlying two protocols. Batching independent work (as in the existing
gate/up, projection and carry-tree paths) addresses a different dependency.
Peers receive only the existing masked openings and masked comparison bits.
No product or activation is reconstructed by an online party. The probe
reconstructs only the final shares as a client-side oracle check.

## Integration

`pllm.runtime.shared_fusion.ExactProductRescale` takes the fixed shape, scale,
two declared bounds, lane coefficients, explicit rewrite and optional
last-axis scalar broadcast. Give each occurrence a distinct `prefix`.
`schedule()` returns the ordered exact floor slots plus the core Beaver
operation shapes for the enclosing graph's session admission; `run(party,
left_share, right_share)` returns that party's result share at the input scale.
The operation IDs bind the numeric plan to the admitted schedule. The runtime
refuses unsupported rewrites, mismatched admission, and probabilistic kernels;
failure aborts the session and retires unused inventory. No layer defaults or
production routing change.

The shared layer and binary feedback fixtures both use `[256, 240, 224, 256]`
for gamma. In both pre- and post-RMSNorm tails, substitute the multiply and
two floors with the `cancel` plan (`8,8` → `8,4`); full `fuse` must refuse.
For their current short-FSS tail this predicts offline key savings only:
`68` fewer bytes per party per lane, with unchanged critical exchanges and
online bytes in the isolated control. The same arithmetic applies to either
serial or batched feedback rows. Existing staircase inverse and attention
square/half-floor rewrites act on different boundaries and keep their own
schedule contracts.
