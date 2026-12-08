# GKM full/seeded sharing: bounded Qwen response screen

Status: **six fresh clients complete; initial short-workload screen**. This is
not the frozen ten-method comparison, an independent confirmation or broad
source-model quality qualification.

## Experiment and evidence

[`examples/benchmarks/gkm_sharing.py`](../../examples/benchmarks/gkm_sharing.py)
uses ordinary `BenchmarkTarget.response` and `benchmark_suite`, with three fresh
clients per sharing choice in one balanced private cohort. The installed streamed
single-window implementation preserves the original Q11 numeric contract.

- Pinned Qwen2.5-0.5B-Instruct, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`.
- Four actual input tokens, two fixed-count greedy outputs; compiled input bound
  eight. There is no sampler RNG or streaming decode-throughput measurement.
- Two source-present local worker processes; authenticated loopback is not
  independent operators or a secure remote deployment.
- Shared native 100/40 Mbps access caps, no added RTT. Stream counters include
  relay framing but exclude kernel headers, ACKs, retransmissions and checkpoint
  distribution.
- SDK, supervisor, dashboard, relay and state audit belong to each measured
  client worker. Source loading, publication, final verification and cleanup
  remain charged in their respective windows.
- The default 25% memory safety margin remains enforced. The 16 GiB suite
  memory budget is whole-topology admission, not a client tier.

The [complete ordinary report](../evidence/gkm-sharing-qwen-streamed-v1.json)
retains all six cases, metric windows, source/build identities and exact replay
configuration. The [prior partial report](../evidence/gkm-sharing-qwen-streamed-partial-v1.json)
retains one initial full-share host-pressure rejection and five completed cells.
Its cells are not pooled with this fresh cohort. The earlier
[six blocked cells](../evidence/gkm-sharing-qwen-blocked.json) remain separate.

## Correctness and resources

All six requests pass final native verification and ordinary target checks.
Accepted-only per-selection commitments agree across full/seeded execution for
complete logits, active KV, history, positions/cache lengths and selected/pending
tokens. They cover **2,155,008 logit/KV values** across twelve selections; this
counts overlapping values across selections, not distinct source elements.
Cryptographic randomness stays fresh. Every monitored request observes zero
host swap growth and no pressure-guard trip.

The separate [checkpoint oracle](gkm-sdk-reference.md#measurement-and-remaining-gates)
compares full and seeded accepted state independently. These benchmark commitments
establish within-cohort agreement, not a new FP32 quality comparison.

## Results

Medians of three fresh processes per choice; MB are decimal, MiB binary.
Percent changes are seeded relative to full. This explicit ablation changes the
privacy assumption: seeded sharing adds the AES PRG assumption. It is not a
same-privacy global ranking.

| Metric and window | Full | Seeded | Change |
| --- | ---: | ---: | ---: |
| All-link TCP streams, covered lifecycle | 87.729 MB | 80.369 MB | −8.39% |
| Covered application bodies, setup through response | 87.228 MB | 79.869 MB | −8.44% |
| Complete request | 88.240 s | 87.398 s | −0.95% |
| Target startup through cleanup | 100.765 s | 99.958 s | −0.80% |
| Client CPU, startup through first response | 51.818 s | 51.706 s | −0.22% |
| Sum of client/worker cold CPU | 86.122 s | 85.962 s | −0.19% |
| Complete-client lifetime peak RSS | 1,832.94 MiB | 1,832.47 MiB | −0.03% |

The exact application-body reduction is 7,359,180 bytes per request; these are
covered bodies, not physical wire. Request times range 88.238–89.354 seconds for
full and 87.126–87.425 for seeded. CPU ranges overlap. Paired RSS changes have
mixed signs; the tiny median difference establishes no client-memory improvement.
Largest client peaks are 1,853.56/1,833.55 MiB for full/seeded. They fit observed
Medium, not Low, and do not certify conservative admission under an explicit
`max_client_memory="medium"` policy or whole-device memory.

## Replay and remaining gates

```sh
uv run --no-sync python -m examples.benchmarks.gkm_sharing \
  --output target/gkm-sharing-qwen.json
```

The exact invocation completed all six cells in the retained fresh cohort.
Source-present short-request traffic savings do not establish longer-output,
Internet-RTT or source-missing performance. Broader held-out and original-model
quality, source-style batched prefill, independent confirmation and the frozen
publication comparison remain open. Final-only release cannot supply model
decode throughput. No claim of thin-client memory savings or independent
cryptographic review follows.

## Exact-width transport screen

The [width audit](../../examples/benchmarks/gkm_width_audit.py) prices an
exact-width wire format against seeded GKM on the same pinned checkpoint.
It uses the enforced integer input bound `B` and each public Q11 row `w` to
compute `1 + bit_length(B × sum(abs(w)))`. The result fits that signed width,
so the client can add the low bits of both worker replies modulo that width
and pass the identical signed integer to the existing final verifier. Of
456,064 rows, 370,302 require 47 bits; the range is 44–52.

The joint estimate also packs the client's explicit input share at each
matrix's largest output width. Changing that share by a multiple of this
modulus cannot change any packed dot product after reconstruction. Both
widths depend only on public weights and bounds. The estimates retain
fresh seeds, the full vocabulary head, lookup traffic, request-scoped
publication to both workers, and final verification.

| Qwen input + output | Client source | Seeded batched baseline | Reply-only saving | Joint saving |
| --- | --- | ---: | ---: | ---: |
| 4 + 2 | Cached | 79.83 MB | 9.6% | 11.5% |
| 4 + 2 | Empty | 1,079.42 MB | 0.7% | 0.9% |
| 150 + 8 | Cached | 1,061.47 MB | 19.2% | 23.9% |
| 150 + 8 | Empty | 2,061.06 MB | 9.9% | 12.3% |

Estimates, not request measurements. Both workers already have the source.
The empty-client ledger charges 999.59 MB for the raw pinned checkpoint and
admitted metadata: the current SDK reads every source tensor on the client
to construct its verification publication. The cached-source estimate still
charges for publication construction's traffic (42.67 MB to both workers).
The cached-source scalar estimate for 4+2 is 80.50 MB, within 0.2% of the
historical seeded 80.37 MB TCP-stream measurement above. The audit models
HTTP framing with an allowance and does not measure latency.

Neither variant meets the 20% empty-client gate at 150+8. The
23.9% cached-source joint estimate answers a different question. To clear
20% with the same 253.63 MB joint reduction, client source delivery would
need to fall below about 207 MB. GKM already describes authenticated verifier
publication by an honest model owner; a slim client based on that path
belongs in the comparator, not in an exact-packing novelty claim.

```sh
uv run --no-sync python -m examples.benchmarks.gkm_width_audit \
  "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
```

### Matched cached-source benchmark

[`gkm_packed_transport.py`](../../examples/benchmarks/gkm_packed_transport.py)
compares ring64 and exact-width seeded batches in fresh SDK processes.
Both arms start with the same reusable public checkpoint cached at the
client and both workers. The simulated access links enforce 100 Mbps
download and 40 Mbps upload per party, with 30 ms RTT. The timed request
still charges source reads, fresh verification publication and seeds,
lookup, all linear stages, and final verification. Traffic is all-link TCP
stream payload during the request; checkpoint delivery is outside that
window. The comparison requires identical accepted state commitments for
logits, active KV, history, and token selections.

| Qwen input + output | Ring64 request bytes | Packed request bytes | Traffic reduction | Ring64 full request | Packed full request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 + 2 | 79,779,101 | 70,568,672 | 11.5% | 104.29 s | 102.36 s |
| 150 + 8 | 1,061,262,630 | 807,628,947 | 23.9% | 250.39 s | 221.33 s |

Both arms passed the final verifier in each matched pair. The state
commitments matched across 359,168 audited logit and KV values at 4+2 and
8,760,320 at 150+8, as did the history and token selections. The 150+8 pair
used the same matrix kernel and overlapping worker exchanges in both arms.
Packing saved 253.63 MB (decimal), clearing the 20% traffic target with the
reusable checkpoint cached. Sampled client peak RSS was 1,880 MiB for ring64
and 1,839 MiB for packed at 150+8. Each row is one pair on one Apple M5;
the observed timing difference needs replication. This comparison measures
an improvement over seeded ring64 GKM, without establishing a ranking
against other verified inference methods.

```sh
HF_HUB_OFFLINE=1 uv run --no-sync python -m examples.benchmarks.gkm_packed_transport \
  4+2 --output target/gkm-packed-4x2.json
HF_HUB_OFFLINE=1 uv run --no-sync python -m examples.benchmarks.gkm_packed_transport \
  150+8 --output target/gkm-packed-150x8.json
```
