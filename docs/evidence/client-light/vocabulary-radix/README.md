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

## Replenished 256-candidate responses

Each arm started with one READY response and ran two fresh **execute → retire
→ refill** cycles. The trusted local dealer serialized both role-bound records
before paced TCP delivery. Holders expanded their own records offline.
Authenticated loopback peers then consumed every entry, closed, and retired
before refill. Both dealer and peer links enforced 30 ms RTT and shared
100 Mbps download / 40 Mbps upload per party. The final replacement was burned
when the harness closed.

| Decisions / response | Arm | Stocked TPS | Replenished TPS | Cold TPS | Duplex rounds / response | Dealer TCP B | Peer TCP B | Combined TCP B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | Radix | 0.444 | 0.363 | 0.333 | 396 | 2,405,824 | 629,732 | 3,035,556 |
| 3 | Radix + precompute | 0.475 | 0.386 | 0.353 | 372 | 2,559,904 | 738,364 | 3,298,268 |
| 11 | Radix | 0.441 | 0.330 | 0.291 | 1,452 | 10,082,952 | 2,433,684 | 12,516,636 |
| 11 | Radix + precompute | 0.482 | 0.353 | 0.310 | 1,332 | 10,853,352 | 2,976,660 | 13,830,012 |
| 11 | Radix, native ×4 | 0.421 | 0.387 | 0.368 | 1,452 | 10,082,952 | 2,433,684 | 12,516,636 |
| 11 | Radix + precompute, native ×4 | 0.449 | **0.411** | 0.394 | 1,332 | 10,853,352 | 2,976,660 | 13,830,012 |

Stocked TPS includes peer setup, handshake, execution, inline oracle checks
and teardown. Replenished TPS also charges two complete replacement fills:
dealer issuance, encoding, delivery and holder expansion. Cold TPS additionally
charges the initial fill. TCP columns total both cycles and their replacement
fills, excluding the initial fill. Client shares stayed in process and are
counted separately as payload bytes. Public fixture, plan construction and
oracle generation precede the cycle timers. Rows without a native thread count
used Python point-key expansion (`--native-threads 0`).

All decisions matched the independent integer oracle exactly for token,
embedding and both layers' resident KV. The [three-decision run](cycle-rtt30-3.json)
saved 12 duplex rounds per continuation and used 38,520 additional material
bytes per party with precomputation. The [11-decision run](cycle-rtt30-11.json)
saved 120 rounds per response and increased replenished throughput by 6.7%,
with 10.5% more combined TCP bytes. Both 11-decision arms fit the 2 MiB key
cap: 1,922,513 B per party for radix and 1,883,753 B with precomputation.
At 12 decisions, local admission rejected the matched radix baseline
(2,131,120 B per party) but admitted precomputation (2,088,484 B).

[Four native expansion threads](cycle-rtt30-native4-11.json) cut holder
expansion across the two precomputed replacement fills from 13.25 s to
1.33 s. Peer execution, including setup and teardown, took 48.97 of 53.57 s
in the native run, up from 45.66 s in the Python run. Both used 120 exchanges
per continuation and identical TCP byte counts. The comparison keys alone
accounted for 1,323,960 of 1,883,753 B per party. All eight 11-decision
responses produced identical token, embedding and KV sequences.

Packet replay, wrong-holder delivery, partial delivery failure and interrupted
responses are covered by `tests/test_shared_vocabulary_cycle.py`.

## Larger schedules

The [single-opening, compact-head follow-up](../vocabulary-compact/) fits 16
decisions under the same limits and compares both paths at 11 decisions.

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
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_vocabulary_cycle.py
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_vocabulary_cycle.py --decisions 11
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_vocabulary_cycle.py --decisions 11 --native-threads 4
```
