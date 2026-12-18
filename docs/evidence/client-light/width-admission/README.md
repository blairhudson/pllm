# Exact width-32 admission

The existing width-32, two-layer binary fixture still exceeds the 16,384
floor/lookup-element cap at 16 decisions. Exact mean indexing and projection
reuse extend the useful range without changing weights, prompt, arithmetic,
or admission limits.

## Exact operations

- `inverse_mean_interval` keeps each signed square floor. Before indexing the
  inverse table, it computes the existing rounded mean with the common
  dyadic factor canceled. The exact signed mean floor is included in the
  schedule. The index domain is the post-mean statistic offset, rather than
  the wider raw sum.
- `projection_interval` certifies from public coefficients, row multipliers
  and scales that a gate row is a public up row divided by an exact positive
  dyadic factor. For integer `D > 0`, `floor(floor(D*x)/D) == floor(x)`,
  including negative `x`. The delivered activation table takes the already
  quantized up row as its private input. The public lane map and both matrices
  are bound into the lookup fingerprint.
- `projection_vector` evaluates activation and up projection from the same
  bounding-certified raw dot product in one vector lookup. It falls back to
  the single-output version when the row map is not bijective or the raw
  domain does not fit the existing 1,024-value per-row limit. The width-32
  fixture uses the vector lookup in layer 0 and falls back in layer 1.

Each online lookup uses fresh, independently masked material even when public
row maps reuse an up projection.

## Width 32 × 16: admission estimates

All arms use mean-indexed normalization. Key and body counts are per party
at the minimum-key allocation.

| Gate method | Floor/lookup elements | Key bytes | Body bytes | Interval evaluation HMAC bound |
|---|---:|---:|---:|---:|
| Existing interval | 23,518 | 2,067,275 | 3,609,142 | 4,505,154 |
| Projection interval | 21,214 | 2,052,299 | 3,518,134 | 1,723,074 |
| Projection vector | 20,062 | 2,079,563 | 3,507,382 | 10,192,578 |

The opening cap binds first in all three arms. The vector arm also exceeds
the independent 8,000,000 interval evaluation HMAC cap. Its leading remaining
costs are layer 1 QKV (1,536 elements); both layers' activation and product
floors and layer 1's up floor (1,152 each); and several 768-element
normalization, projection and attention floors.

## Admitted WAN runs

Both admitted horizons executed two fresh cycles per arm, including dealer
delivery and refill. Every arm matched the independent token and per-decision
KV oracle, including recurrent feedback at eight decisions. Actual issued
and consumed material matched the allocated quote. Simulated WAN: 100 Mbps
download, 40 Mbps upload per party, 30 ms RTT, four native threads.

| Decisions | Gate method | Floor/lookup elements | Issued key bytes / party | Exchanges per response | Pre-stocked tok/s | With refill tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Existing interval | 3,155 | 652,482 | 58 | 1.88 | 1.41 |
| 2 | Projection interval | 2,867 | 600,786 | 58 | 1.86 | 1.40 |
| 2 | Projection vector | 2,723 | 588,354 | 57 | 1.70 | 1.32 |
| 8 | Existing interval | 11,594 | 2,080,412 | 213 | 2.10 | 1.60 |
| 8 | Projection interval | 10,442 | 2,091,086 | 209 | 2.14 | 1.62 |
| 8 | Projection vector | 9,866 | 2,076,446 | 204 | 1.91 | 1.49 |

The single-output arm lowers opening count and evaluation work. The vector
arm lowers openings further and is slower on both horizons.

```sh
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_width_admission.py
PYTHONPATH=target/native-score-installed uv run --no-sync python -c \
  'import pllm._native, runpy; pllm.__path__.insert(0, "python/pllm"); runpy.run_path("examples/benchmarks/client_light_width_admission.py", run_name="__main__")' \
  --measure --threads 4
```
