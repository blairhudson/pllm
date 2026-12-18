# Local Boolean DPF preparation

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_dpf_expansion
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_dpf.py tests/test_shared_dpf_expansion.py
```

[Seven matched local repetitions](local.json) use the comparison widths and
counts for one hybrid decode row in the generated shared layer. Both arms
prepare both party keys for the same synthetic points, issuing fresh keys
before each timed batch and alternating arm order. The scalar arm expands and
packs every suffix using the previous per-leaf path evaluation. The tree arm
packs the same suffixes using the SDK's `PointKeyShare.prepare()`. Timings exclude
key issuance, online comparison, correctness checks, transport, and other layer
preprocessing.

| Bits | Comparisons per repeat | Scalar median (ms) | Tree median (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 0.149 | 0.084 | 1.78× |
| 4 | 20 | 5.182 | 1.821 | 2.85× |
| 5 | 4 | 2.499 | 0.738 | 3.39× |
| 8 | 96 | 753.938 | 147.111 | 5.12× |
| 9 | 2 | 35.921 | 6.144 | 5.85× |
| 10 | 8 | 314.667 | 49.681 | 6.33× |

For width `b`, tree preparation makes `2**b - 1` internal stretches instead of
`b * 2**b`, with the same `2**b` leaf evaluations. The depth-first stack holds
at most `b + 1` pending nodes; key bodies, PRG inputs, packed suffix bytes and
prepared online lookup stay the same. Tests compare the full packed suffix
against scalar evaluation for each party, count PRG calls, and verify one-use
retirement on partial failure, cancellation, and invalid queries.
