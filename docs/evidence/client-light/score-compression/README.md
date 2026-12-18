# Second-layer score compression

The generated two-layer, width-4, binary, 48-decision schedule uses prefix reuse,
compact lookups, equal-score aggregation, and embedding precomputation. Its
second layer admits 3,552 active score lanes across 24 slots. The projection
certificate gives the raw input envelope `[-1058, 1058]`, so the cyclic domain
still needs 12 bits.

| Second-layer arm | Key bytes/party, issued and consumed | Material body bytes/party | Ring openings/party | Masked XOR bits/party | Duplex exchanges |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interval, with or without selectors | 1,122,432 | 1,129,536 | 3,552 | 0 | 24 |
| Packed point | 502,176 | 509,280 | 3,552 | 10,656 | 48 |
| Packed point with selectors | 588,756 | 595,860 | 3,552 | 21,312 | 48 |

The body includes each two-byte shift share. The key charge includes the packed
point key and all bit-conversion material. Each conversion coordinate has an
independent XOR mask share and a full-width additive share. Padding of packed
bit shares is accounted for per slot.

For the admitted signed raw score `x`, put `z = x + 1058`. The first exchange
opens `y = z + r (mod 4096)` for a fresh uniform `r`. For a score threshold
`t`, `[z < t]` is membership of `r` in the cyclic interval `(y - t, y]`.
Each evaluator uses its packed point key to obtain the interval parity from
two strict suffix queries and a public wrap term. XOR changes in the score
code are combined before opening three freshly masked bits. Selector mode
converts six threshold indicators instead and computes the score from their
weighted sum. The score lookup retains the exact two floors
`256 + ((x // 256) * 181) // 256`.

All four arms matched the score oracle on the scheduled lanes and all 2,117
admitted raw values. Both selector arms also matched all six threshold
indicators. This is a local authenticated SDK kernel measurement using the
actual score geometry and freshly generated in-envelope raw values. It
includes a four-thread native interval comparison; packed point runs in
Python. The JSON reports local timings and actual peer frame bytes. It does
not measure WAN performance or full-cycle admission.

Run with the checked-out SDK:

```sh
PYTHONPATH=python uv run --no-sync python \
  examples/benchmarks/client_light_score_compression.py --decisions 48
```

To reproduce [local-48-native.json](local-48-native.json) against the existing
native score build:

```sh
PYTHONPATH=target/native-score-installed uv run --no-sync python -c \
  'import pllm._native, runpy, sys; pllm.__path__.insert(0, "python/pllm"); sys.argv=["client_light_score_compression.py", "--decisions", "48", "--native-score-threads", "4"]; runpy.run_path("examples/benchmarks/client_light_score_compression.py", run_name="__main__")'
```
