# Sustained private binary feedback

[30 ms RTT standard result](rtt30.json) and
[certified zero-square follow-up](zero-square-rtt30.json), native pacing at
100 Mbps download and 40 Mbps upload shared per party. Each arm uses one peer
session and issues all material for 16 consecutive decisions before opening
the peer connection.

| Schedule | Decisions | Duplex exchanges | TCP bytes each way | Fresh body bytes/party | Local prep (s) | Online (s) | Decisions/s online | Decisions/s prep + online |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 × 2 lookahead | 16 | 888 | 473,889 | 2,844,144 | 2.672 | 14.718 | 1.087 | 0.920 |
| 16 × 1 serial | 16 | 1,760 | 508,227 | 1,512,292 | 1.609 | 28.559 | 0.560 | 0.530 |
| 8 × 2 lookahead, zero square | 16 | 840 | 436,209 | 2,582,640 | 2.429 | 14.286 | 1.120 | 0.957 |
| 16 × 1 serial, zero square | 16 | 1,664 | 475,429 | 1,388,804 | 1.801 | 28.096 | 0.569 | 0.535 |

All arms returned `[0, 1]` repeated eight times. The harness compares each
decision and every committed K/V word to fresh integer greedy prefix replay
outside the timer. Final history has 128 words, including the initial
prompt and the first 15 generated tokens. The final output token has yet to
be fed back. The final KV SHA-256 is
`7dc41a010303d9d89e3d04a57c636a7fb6ef495635732600fc968bf1093ef943`.

Lookahead computes one common row plus the two candidate embeddings per layer
and pair. Both causal attention lanes read the same committed historical
shares; they evaluate common-row attention separately. Row-local operations
on the common row run once. One batched multiplication selects the second
decision and eight branch-dependent KV words. Each pair appends its common
and selected rows; later pairs reuse the committed cache with no replay or
reprojection. Serial uses the same weights and exact floors and appends one
row per decision. Ties select token zero. Tests exercise both choice values
and retirement after a failure, cancellation, or unexpected replacement
input following an earlier commit.

The two-decision fixture's weights, embeddings and fixed-point arithmetic
carry over unchanged. The capacity proof bounds the sum of the floored
attention probabilities by `P + 3` (`P = 65,536`) for every causal row,
independent of the actual attention scores within their enforced range.
This replaces a linear-in-capacity bound on layer output only. The default
probe's 16,384 aggregate floor elements, 2 MiB FSS key and 8 MiB material
caps, as well as per-opening, peer frame and signed-gap checks, still apply.
Standard lookahead uses 15,216 floor elements and 2,070,464 bytes of FSS
keys per party. The exact zero-square path uses 14,064 and 1,874,624,
respectively, and matches all standard KV digests. `raw` and
`after_first_floor` score lookahead schedules exceed the unchanged aggregate
floor budget with this fixture; neither enters online execution.

The table excludes the separate 666-byte handshake, verification, input
sharing, dealer delivery and expanded-key storage. Rates include no overlap
or refill. With tree carries, the eight-pair request clears one decision
per second online but misses it including local preparation. This generated
fixture uses an in-process test dealer and two party-local endpoints. Only peer TCP is
shaped; no trained-model or production inference path is exercised.

## Budgeted exact floors

**1.116 decisions/s over 16 decisions**, including local material issuance
and expansion. The [pair](shared-budgeted-pair-rtt30.json) and
[16-decision request](shared-budgeted-16-rtt30.json) each compare three
lookahead arms on the same 30 ms RTT, shared 100/40 Mbps profile with four
native preparation threads. All use zero-square attention. Every decision
and every selected KV prefix matched the standard integer reference.

| Decisions | Floors | Exchanges | TCP bytes each way | Key bytes/party | Body bytes/party | Prep (s) | Online (s) | Online TPS | Prep + online TPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Tree | 105 | 37,565 | 100,215 | 143,861 | 0.133 | 1.816 | 1.101 | 1.026 |
| 2 | Split-byte | 99 | 31,889 | 110,007 | 146,037 | 0.162 | 1.690 | 1.183 | 1.080 |
| 2 | Budgeted | 62 | 26,339 | 1,059,552 | 1,088,616 | 0.054 | 1.078 | 1.855 | 1.767 |
| 16 | Tree | 840 | 436,209 | 1,874,624 | 2,582,640 | 2.169 | 14.443 | 1.108 | 0.963 |
| 16 | Split-byte | 792 | 390,657 | 1,952,960 | 2,600,048 | 2.406 | 13.623 | 1.174 | 0.998 |
| 16 | Budgeted | 701 | 376,983 | 2,086,796 | 2,717,900 | 2.242 | 12.090 | 1.323 | 1.116 |

`prepare_wide_steps` reserves [split-byte](../wide/README.md) 16-bit
floors and core triples across the whole response. With `direct_comparisons=True`
it replaces short Boolean comparisons with [direct arithmetic tables](../arithmetic-fss/README.md)
in ascending order of added key bytes, subject to both key and body caps.
Each replacement saves one exchange. The schedule binds the selected
operations before issuance. Body bytes include keys and direct tables.

One pair fits 37 direct floors (1,044,864 table bytes per party); eight
pairs together fit 91 (290,304 bytes). The longer request leaves only
10,356 key bytes per party. Its 14,064 floor elements remain unchanged.
The extra 135,260 body bytes per party versus tree bought 139 fewer
exchanges and reduced preparation plus online time from 16.612 to 14.332 s.
Counting the separate handshake gives 1.115 TPS. These are single runs;
timers exclude scheduling, admission and the other exclusions above.

### Attention comparison

The public score bound proves the squared score strictly below twice
the fixed-point scale in both layers. Its floored half-square is zero,
saving six exchanges per pair versus standard attention. On the same
two-decision tree schedule, [raw lookup](shared-score-raw-rtt30.json)
took 106 exchanges, 171,485 body bytes per party and 1.813 s online;
[lookup after the first floor](shared-score-staged-rtt30.json) took
105, 150,977 and 1.797 s. Neither beat zero-square on exchanges or
material. Both matched the two tokens and all 16 selected KV words.

## Reproduce

After the [native install](../native-prep/README.md#reproduce):

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_sustained", run_name="__main__")
' --native-threads 4 --rtt-ms 30

PYTHONPATH=python uv run --no-sync python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared*.py tests/test_wan*.py
```

Repeat the benchmark with `--score-method zero_square` for the follow-up, or
`--score-method raw --lookahead-only` and
`--score-method after_first_floor --lookahead-only` for the admission errors.
For the integrated runs, append these flags to the base benchmark command:

```text
--lookahead-only --score-method zero_square --compare-truncation --decisions 2
--lookahead-only --score-method zero_square --compare-truncation --decisions 16
--lookahead-only --score-method raw --decisions 2
--lookahead-only --score-method after_first_floor --decisions 2
```

For SDK reuse, `SustainedFeedbackPlan.schedule()` supplies the whole ordered
schedule, `NetworkSustainedFeedback.run()` consumes one stage, and
`cache_tensors()` returns copies of selected KV shares at completed boundaries.
`measure_sustained_arm()` admits a caller-specified plan and measures it on the
same paced peer transport.
