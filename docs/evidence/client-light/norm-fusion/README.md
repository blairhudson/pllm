# Exact shared RMSNorm lookups

At the 32-decision fixture shape, replacing the inverse staircase fan-out and
the square product with existing masked indexed lookups saves **one dependent
exchange per norm** (384 → 320), **53% of floor/lookup elements** (4,464 → 2,112),
and **52% of all ring openings** (7,536 → 3,648). Encoded stock falls from
1,061,546 to 478,778 bytes per holder. The interval square arm takes longer on
local peers: 121 ms vs 75 ms. The dense inverse arm has the lowest online time
in both samples and leaves the staircase exchange count unchanged.

## Local measurements

One matched run per configuration on Apple M5, with four native threads in
every arm. Each norm operates on `(1, 3, 4)` at scale 256; the four layer norm
bounds are 80, 82, 90 and 92. The probe uses the real initial prompt and both
candidate embeddings at the first norm, and deterministic signed bounded rows
at the remaining positions. It verifies every output against the independent
integer oracle outside the timer, checks every exchange and opening against
the issued schedule, and confirms both inventories are depleted.

| Fixture | Norm arm | Exchanges | Floor + lookup elements | All ring openings / holder | Keys / holder (B) | Encoded / holder (B) | Issue + encode (ms) | Online (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Staircase | 192 | 2,424 | 3,960 | 483,312 | 559,994 | 19.4 | 39.0 |
| 16 | Compact staircase | 224 | 2,520 | 4,056 | 520,368 | 599,354 | 13.9 | 33.0 |
| 16 | Dense inverse | 192 | 1,248 | 2,784 | 344,064 | 390,986 | 11.5 | 29.5 |
| 16 | Interval inverse | 192 | 1,248 | 2,784 | 240,120 | 287,042 | 13.0 | 43.3 |
| 16 | Interval square + inverse | 160 | 1,248 | 2,016 | 237,048 | 268,610 | 14.9 | 82.1 |
| 32 + exact tail fusion | Staircase | 384 | 4,464 | 7,536 | 917,472 | 1,061,546 | 34.5 | 75.0 |
| 32 + exact tail fusion | Compact staircase | 448 | 4,656 | 7,728 | 991,584 | 1,140,266 | 27.3 | 67.8 |
| 32 + exact tail fusion | Dense inverse | 384 | 2,112 | 5,184 | 638,976 | 723,530 | 21.8 | 62.5 |
| 32 + exact tail fusion | Interval inverse | 384 | 2,112 | 5,184 | 431,088 | 515,642 | 23.6 | 75.4 |
| 32 + exact tail fusion | Interval square + inverse | 320 | 2,112 | 3,648 | 424,944 | 478,778 | 24.7 | 121.2 |

Sources: [16 decisions](local-16.json), [32 decisions with tail fusion](local-32-tail.json).
The atomic packet format, holder expansion, and online kernels ran locally.
These are norm-subset measurements on unshaped peers; they do not measure
decoder throughput or dealer transfer time. The admission ledger charges
floor/lookup elements separately from masked Beaver openings. All arms use
the existing caps (16,384 floor/lookup elements, 2 MiB of keys, and 8 MiB of
material body per holder), the same adaptive floor allocator, and fresh stock.

## Exactness

- For each integer lane `x ∈ [-B, B]`, the square row at signed origin `-B`
  stores `x² // S`. It replaces one Beaver multiplication and one floor with
  one masked index per lane. Sum those quantized values before evaluating the
  inverse. For `[42, -41, -57, -63]` at `S=256`, the original sum is 39;
  flooring after summing the squares gives 41. These give different inverse
  values (252 and 251), and different signed normalized outputs after weights.
- The inverse row covers **every** integer `T ∈ [0, width · (B² // S)]`,
  including sums that may be unreachable. If the staircase has changes
  `Δj` at thresholds `tj`, its row at `T` starts at `last − ΣΔj` and adds each
  `Δj` with `tj ≤ T`. This is exactly the signed-floor staircase, which
  already compiles the original rounded mean and Newton floors. A constant
  inverse requires no lookup.
- Both encodings use the existing cyclic table contract. Including padding,
  interval differences telescope to the dense value at every masked index:
  `v[D−1] − Σt (v[t] − v[t−1]) · 1[((y−r) mod D) < t]`.
  Each lane/row has its own fresh shift and bound key; the peer opens the
  masked index through the existing one-use evaluator. The signed input bound
  is the caller's existing arithmetic contract. The normalization and weight
  floors still use their original signed semantics, with or without the
  separate exact tail option.

## SDK integration

1. Thread a default-`None` `RMSNormLookupMethod` through the layer plan.
   Supported opt-ins are `inverse_dense`, `inverse_interval`, and
   `square_inverse_interval`; each requires `staircase=True` and
   `refine_inverse=True`.
2. In `SharedLayerPlan.schedule`'s norm helper, pass
   `lookup_method=...` and `lookups=lookups` to
   `RMSNormApproximation.exact_truncation_schedule` for both `pre` and `post`.
   Use the returned floors and always schedule `<prefix>.normalize`. Schedule
   `<prefix>.square` only when the returned floors contain
   `<prefix>.square_truncate`. Leave any existing preprojected-QKV skip intact.
3. Pass the same `lookup_method` to both `NetworkSharedRMSNorm` constructors.
   `compact_staircase` is compatible; the indexed inverse folds the mean into
   its own table. Keep `fuse_tail` and the original bounds unchanged.
4. Pass the stage lists to the existing `CycleLookups` binding and delivered
   packet path alongside attention and score lookups. Norm slots are ordinary
   `IndexedLookup` or `IntervalIndexedLookup` instances. Keep the layer option
   in the graph digest and qualify combined openings, keys, body bytes, and
   interval work under the existing aggregate caps before issue.

## Reproduce

With checkout Python and the installed native score wheel, run this command
once with `--decisions 16` and once with `--decisions 32 --fuse-tail`:

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-score-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_norm_fusion", run_name="__main__")
' --threads 4 --decisions 16
```
