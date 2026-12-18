# Shared normalization tail + public projection

Width 896, one generated row with projection widths 896/128/128, signed
Q12 scales. Exact batching cuts the projection from **36 to 12 dependent
full-duplex exchanges** per holder. Including the normalization tail,
the count drops from **61 to 37**; fresh material stays at **2,304,000 bytes**
across holders. The result is local and does not estimate decoder throughput.

## Reproduce

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_projection --width 896 --repetitions 3
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_norm_projection.py tests/test_shared_exact_truncation.py tests/test_shared_party.py
```

## SDK audit and experiment boundary

- `runtime/shared_norm.py` implements square, mean and a calibrated inverse
  approximation before the normalization tail. Inside the tail it floors
  activation times inverse, then separately floors multiplication by public
  gamma. This experiment starts at the shared inverse to isolate scheduling
  and avoid conflating it with statistic range, inverse error or checkpoint
  precision. It uses a generated non-unit inverse and mixed-sign gamma.
- `runtime/shared_mpc.py` provides one-share `PartyRuntime`, modular public
  int8 matrix application and exact signed shifts inside a strict signed gap.
  `runtime/shared_party.py` scales each matrix output row and truncates at the
  matrix's declared dyadic scale. The unfused arm applies this same numeric
  path separately to each projection.
- `runtime/shared_session.py` exchanges masked openings using full-duplex
  frames, a bound handshake and ordered frame counters. Both arms exercise
  two `SharedComputeParty` instances with separate one-use inventories and
  real Beaver products and exact floor carries. A test-only dealer issues
  fresh material per arm/sample, and the test harness alone splits generated
  inputs and reconstructs results for the independent integer oracle.
- `runtime/shared_norm_projection.py` stacks public matrices along output
  rows when their shifts match, then batches that floor and splits the local
  output shares back into declared order. Different shifts stay separate;
  unit-scale projections need no protected rescale. Both arms use the same
  kernel, bounds, fixed-point schedule and floor positions. An unfused
  implementation that concurrently pipelines independent carry chains could
  reduce dependency depth too; the comparison here uses serial unfused calls.

## Numeric contract

For input and inverse encoded at scale `S`, each lane is
`n[i] = floor(x[i] * inv / S)` and `g[i] = floor(n[i] * gamma[i] / S)`.
Each projection produces `floor(m[j] * sum_i(W[j,i] * g[i]) / T)`
where `W` is signed int8, `m` is the public row multiplier and `T` is the
projection's dyadic scale. Stacking rows neither changes any sum nor moves
any floor. Bounds account for negative values by rounding the absolute
product bound up after each shift. Exact floors require a strict signed
gap below `2^62`; the public admission checks shapes, bit widths and
scheduled material before execution. It assumes a trusted upstream
range certificate for the shared inputs.

Moving gamma or the inverse floor through the projection is **not exact**.
With `S=4`, encoded input `[-1,-1]`, and a projection row `[1,1]`, either
`inv=2, gamma=[4,4]` or `inv=4, gamma=[2,2]` gives `-2`. Moving that half
scale across the dot gives `floor(-2/2) = -1`. Both counterexamples ran
through the two-holder path.

## Local measurements

All 1,152 signed integer outputs matched the independent Python oracle
in each of six width-896 samples. 56 focused and adjacent SDK tests passed.
Figures below cover both holder directions except where noted.

| Arm | Dependent exchanges per holder (tail + projection) | Online peer frame bytes | Fresh material array bytes | Handshake bytes |
| --- | ---: | ---: | ---: | ---: |
| Unfused | 25 + 36 | 1,153,488 | 2,304,000 | 662 |
| Batched | 25 + 12 | 1,137,212 | 2,304,000 | 662 |

Online bytes dropped by 16,276 (1.4%), all framing. Masked ring word traffic
is identical: the tail includes one Beaver activation–inverse product and two
12-bit floors; each projection floor lane still uses one opened word and
eleven subsequent two-word carry openings. Fresh material sums actual
dealer arrays for each holder (1,152,000 bytes per holder), including
the initial product triple and all floor masks and carry triples; it excludes
dealer delivery framing. The 896-wide results are measured directly.

In the [three-repetition run](local.json), median local issuance was
5.98 → 5.71 ms and median local online time including the handshake was
8.04 → 5.78 ms. Online
timing starts after test input sharing and ends before oracle reconstruction.
Frames passed through in-process bounded mailboxes with simulated endpoint
identities. No traffic shaping, physical wire, dealer delivery, peak memory
or full decoder was measured.

## Integration

Reuse `SharedNormProjection` where projections share a ready normalized
input and have compatible shifts. Bind the generated operation IDs and
correlations into the containing layer's graph and exact session admission.
Do not batch a projection if it depends on results from another projection.
The layout and timing expose public shape and schedule. A non-colluding
preparation service, independent providers, real authenticated transport, and
review of the exact truncation and failure lifecycle remain prerequisites for
deployment. Layer qualification still needs the upstream statistic/inverse
contract, the scale adapters and learned-model parity; the measurements here
do not replace the FuseFSS whole-layer quotes.
