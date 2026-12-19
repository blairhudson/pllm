# Public comparison domains for the full vocabulary

**Achievable selector key savings: 0%.** The width-16, depth-two
`vocabulary_graph_scale_fixture` with 256 original candidates and 16 decisions
still uses 105,060 packed selector key bytes per party per decision. This quote
uses single-opening radix selection, public embedding precomputation, and
`fused_vocabulary_plan`.

| Floor geometry | Packed key B / party / decision | B / party / response | Comparison slots / decision | Savings |
| --- | ---: | ---: | ---: | ---: |
| Current packed 16-bit floors | 105,060 | 1,680,960 | 8 | 0% |
| Grouped, existing arithmetic widths only | 105,060 | 1,680,960 | 8 | 0% |
| Theoretical, one width per level | 92,693 | 1,483,088 | 8 | 11.77% |
| Theoretical, group by width within level | 90,657 | 1,450,512 | 11 | 13.71% |

The installed arithmetic DCF and packing contracts support widths 1–10 and
16. Short single-opening DCF depends on the existing floor allocator. All
255 comparison lanes on this fixture require 12–14 bits under the public
certificates, so each rounds up to 16. The theoretical rows extrapolate
the packed key layout to unsupported widths; neither reaches the 30% target
of 73,542 B per decision. These are selector-key estimates; comparison slot
counts exclude record moves, and the quotes do not measure WAN traffic,
decoder work, material issuance, or whole-response admission.

## Public certificate

The integer head computes unrounded scores `w[i] @ x` and the final layer
commits to `abs(x[k]) <= 168` on this fixture. For each tournament lane, the
certificate takes the maximum of `168 * sum(abs(w[i] - w[j]))` over every
original left/right subtree row pair. This bounds the difference regardless
of which two rows win their subtrees. The floor divisor must strictly
exceed the positive endpoint to return `-1` only on negative differences.
The original ID order is unchanged, so choosing right only on `-1` preserves
the lowest-ID tie rule. The verifier recomputes the certificate from the
complete ordered head and the public hidden bound. It uses no prompts, scores,
token outcomes, or oracle samples.

## Reproduce

```sh
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_vocabulary_domains.py
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_vocabulary_domains.py
```

See the [ordinary quote output](quote.json) for the per-level domains.
