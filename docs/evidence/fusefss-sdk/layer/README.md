# Full-width FuseFSS layer: replay vs resident KV

**Comparison keys dominate preparation.** On the parallel RMS schedule,
avoiding row replay would save 568,317,472 fresh bytes for two selections.
The remaining 901,950,832 bytes still include 866,334,672 bytes of encoded
distributed comparison function (DCF) keys.

## Reproduce

From the repository root with the release wheel installed:

```sh
env -u PYTHONPATH .venv/bin/python -m examples.benchmarks.client_light_layer \
  --output target/client-light-layer.json
```

[SDK output](quotes.json) covers six complete native joined-ARS walks and
two projections. The generated decoder includes one 896-wide layer, a 4,864-wide
MLP, 14 query heads, two KV heads, final normalization and a three-token tied
head. Zero weights, unit RMS gains and generated rotary coefficients exercise
the checked-energy importer. No trained checkpoint, key issuance, protected
execution or network measurement is involved.

## What replay costs

Four input tokens and two selections run two padded five-row passes. The
[SDK comparison](../../../research/fusefss-sdk-reference.md#fresh-material-and-prefix-replay)
checks each row-local operator against a separate five-row control, then
substitutes the one-row control for the second pass's row-local work. This
preserves batching boundaries and both head calls. Both complete attention
passes, argmax and request checks remain charged. Cache storage, updates and
authentication are unpriced. The projection does not establish a KV runtime.

| Schedule | State | Fresh bytes | Peer bytes | Sends/holder | Dealer s | Duplex peer s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tensor-v1` | Replay | 1,470,338,864 | 254,817,256 | 7,623 | 294.07 | 25.48 |
| `tensor-v1` | Resident estimate | 901,993,168 | 161,751,296 | 4,778 | 180.40 | 16.18 |
| `tensor-rms-v1` | Replay | 1,470,268,304 | 254,453,896 | 6,183 | 294.05 | 25.45 |
| `tensor-rms-v1` | Resident estimate | 901,950,832 | 161,533,280 | 3,914 | 180.39 | 16.15 |

Bytes sum both holders. Seconds are independent `WanTimeline` serialization
estimates at 100 Mbps down and 40 Mbps up per party. Two equal deliveries
share one dealer uplink; equal peer flows use opposite directions concurrently.
The estimates exclude packet overhead, propagation, synchronization, compute
and client traffic. They do not predict response time or sustained token rate.

## Where to optimize

| Parallel RMS material | Replay bytes | Resident estimate bytes |
| --- | ---: | ---: |
| Encoded DCF keys | 1,414,215,152 | 866,334,672 |
| Triple shares | 36,715,008 | 23,803,968 |
| Masks and auxiliary shares | 19,338,144 | 11,812,192 |

RMSNorm and linear operations consume 619,117,920 and 420,730,320 DCF bytes
respectively under replay. RMSNorm and activation account for 4,864 of 6,183
sends per holder. Reducing key delivery alone cannot address those exchanges.
Even eliminating all DCF bytes in the resident estimate leaves 35,616,160
fresh bytes, or 7.12 s at 40 Mbps, before generation and framing.
