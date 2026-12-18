# Private radix vocabulary feedback

The opt-in `VocabularyFeedbackPlan(..., precompute_embeddings=True)` uses the
existing radix selector to carry the selected public embedding and first-layer
QKV projection as shares. The initial prompt uses normal RMSNorm and QKV. The
next two decisions reuse the selected projection with the resident residual and
KV shares. The final selection returns no unused QKV. The tree and binary
prefix routes keep their prior schedules.

## Matched WAN measurement

One measured run per arm, three decisions on the same generated two-layer,
width-four decoder. Every peer TCP flow used the SDK pacer at 30 ms RTT and
100 Mbps download / 40 Mbps upload shared per party.

| Candidates | Arm | Stocked online (s) | Online + local setup (s) | Duplex rounds | Peer TCP bytes | Material body bytes / party |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Tree | 6.516 | 6.681 | 378 | 189,438 | 147,676 |
| 8 | Radix | 5.951 | 6.154 | 351 | 175,956 | 150,952 |
| 8 | Radix + precompute | 5.545 | 5.715 | 327 | 165,296 | 140,752 |
| 32 | Tree | 7.032 | 7.237 | 414 | 226,428 | 179,308 |
| 32 | Radix | 6.289 | 6.475 | 369 | 195,372 | 195,490 |
| 32 | Radix + precompute | 5.897 | 6.076 | 345 | 188,072 | 187,786 |
| 256 | Tree | 8.157 | 8.632 | 468 | 443,664 | 468,268 |
| 256 | Radix | 7.088 | 7.355 | 396 | 314,856 | 601,378 |
| 256 | Radix + precompute | 6.684 | 6.927 | 372 | 369,172 | 639,898 |

Precomputation removed 24 peer rounds versus stock radix at each size. At 256
candidates the extra QKV record fields increased peer traffic by 54,316 bytes and
one-use material by 38,520 bytes per party versus stock radix. The additional
public table used 512 / 2,048 / 16,384 value bytes and took approximately
0.24 / 0.34 / 1.94 ms to compile.

Stocked online includes the authenticated peer handshake and prompt through last
decision. The local setup column adds public precompute, graph and schedule
construction, and fresh local test-dealer material issue. Client shares were
injected and collected in process; the JSON includes client payload sizes.
Dealer delivery and replenishment transport were outside this measurement.
The local setup column is therefore not replenished WAN throughput.

All arms matched independent integer prefix replay for each token, selected
embedding and both layers' resident KV. Tokens were `[7, 6, 1]`, `[21, 15, 14]`
and `[179, 93, 91]` at 8, 32 and 256 candidates, respectively. The regressions
also exercise earliest-index ties in both record layouts and verify retirement
when a continued projection share has an invalid scale.

## Larger schedules

Measured locally at admission only, without issuing material. At 256 candidates
and 16 decisions, the 2,097,152-byte per-party aggregate key cap rejected both
radix arms after stock floors: 3,028,788 bytes for radix and 2,970,648 bytes with
precompute. At 24 decisions, both radix arms exceeded this cap with comparison
keys alone (2,888,640 bytes per party). The 24-decision tree required 20,692
openings per party against the 16,384 cap.

## Reproduce

Run from a standard native-enabled PLLM development environment:

```sh
uv run --no-sync python examples/benchmarks/client_light_vocabulary_radix.py --native-threads 4
uv run --no-sync python examples/benchmarks/client_light_vocabulary_radix.py --admission-only
```
