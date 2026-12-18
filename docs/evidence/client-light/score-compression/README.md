# Second-layer score compression

## Boolean selector encoding

`ScoreFloorFusion(encoding="boolean_selectors", selector_outputs=True)` keeps the
same score and additive threshold outputs used by `IndexedProbability`. The
reciprocal vector lookup and selector multiplication are unchanged. The mixed
feedback arm uses interval score fusion at the initial pair and the selected
encoding for later pairs.

Narrowing the cyclic input to 11 bits is unsafe on the public hidden-state box.
At the second query head, four allowed hidden rows produce:

| Query hidden | Key hidden | Projected Q | Projected K | Raw QK | Score |
| --- | --- | --- | --- | ---: | ---: |
| `[90, -90, -90, 90]` | `[-90, 90, -90, 0]` | `[-23, -23]` | `[-23, -23]` | 1058 | 258 |
| `[90, -90, -90, 82]` | `[90, -90, 90, 0]` | `[-23, -22]` | `[22, 22]` | -990 | 253 |

They collide modulo 2048. Both follow the public head projection and its
floor, without any assumptions about a particular selected token or prompt.

The new encoding retains the uniform 12-bit arithmetic shift. It issues an
independent XOR sharing of the same shift's bits, one Boolean Beaver triple per
AND, and the existing full-width daBits. After opening the shifted score, the
parties evaluate strict suffix comparisons using balanced Boolean comparisons
against public queries. The six shifted queries have the same low eight bits,
since all score thresholds are congruent modulo 256. Their comparator shares
that lower group; a separate lower group handles the unshifted query. The
original wrap rule gives six Boolean `>=` indicators. The original daBit
injection yields full-ring indicator shares, whose public weighted sum yields
the exact score. Each material body is bound, taken once, and burned on
failure using the existing score inventory.

The 48-decision full Boolean second layer issues and consumes **281,076
B/party**, 52.3% below packed point selectors (588,756 B/party). At 64 decisions
it uses **496,304 B/party**, 52.3% below packed point selectors (1,039,600
B/party). These charges include packed XOR mask bits, every Boolean triple,
independent daBit XOR shares, and their full 64-bit additive shares. Add two
bytes per lane for the arithmetic shift share.

| Decisions | All-slot selector encoding | Key B/party | Body B/party | Ring openings/party | Masked XOR bits/party | Duplex exchanges | Peer frame B/party |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | Packed point | 588,756 | 595,860 | 3,552 | 21,312 | 48 | 40,480 |
| 48 | Boolean | 281,076 | 288,180 | 3,552 | 568,320 | 153 | 125,006 |
| 64 | Packed point | 1,039,600 | 1,052,144 | 6,272 | 37,632 | 64 | 67,432 |
| 64 | Boolean | 496,304 | 508,848 | 6,272 | 1,003,520 | 211 | 210,846 |

Masked XOR counts include both Beaver openings and conversion. Packed
comparison key evaluation is replaced by Boolean ANDs; frame authentication is
still used. Boolean rounds split without raising the 16,384-bit per-frame
limit. Scores and all selectors matched across all 2,117 admitted raw inputs
and both second-layer schedules. These are local kernel measurements with
authenticated SDK peers. More online traffic and dependent rounds are costs
even when local compute drops.

| Decisions | Mixed second-layer arm | Key B/party | Duplex exchanges | Peer frame B/party | Local issue / online |
| ---: | --- | ---: | ---: | ---: | ---: |
| 48 | Interval then packed | 590,258 | 47 | 40,321 | 0.116 s / 0.991 s |
| 48 | Interval then Boolean | 283,444 | 148 | 124,041 | 0.005 s / 0.039 s |
| 64 | Interval then packed | 1,041,102 | 63 | 67,273 | 0.228 s / 1.522 s |
| 64 | Interval then Boolean | 498,672 | 206 | 209,881 | 0.007 s / 0.047 s |

[48-decision output](local-48-boolean.json) and
[64-decision output](local-64-boolean.json) include each arm's score and selector
digests, per-party issued and consumed totals, material and wire accounting,
and local timings. Reproduce with:

```sh
for horizon in 48 64; do
  PYTHONPATH=python uv run --no-sync python \
    examples/benchmarks/client_light_score_compression.py --decisions "$horizon"
done
```

## Packed point baseline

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
