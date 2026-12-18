# Resident private KV versus private prefix replay

Both arms ran the SDK's party-local arithmetic sharing on generated input:
non-unit quantized Q/K/V projection, two query heads, one KV head, width two
per head, causal polynomial attention and exact signed truncation using
Beaver carry products. `4+2` means four prefill rows followed by two
single-row appends; `16+4` also crosses the eight-key tile boundary. Replay
reprojects and attends all prefix rows per decode step, then uses the last
output row. Resident execution projects and attends only the new query row
against the full cached prefix, including its own new K/V.

| Rows | Arm | Decode projected rows per party | Decode dependent duplex rounds | Decode peer bytes each way | Decode fresh projection bytes | Decode fresh attention bytes | Local prepare / prefill / decode ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [4+2](local-4-2.json) | Resident | 2 | 332 | 112,658 | 2,048 | 96,960 | 9.33 / 14.16 / 29.11 |
| [4+2](local-4-2.json) | Replay | 11 | 332 | 222,125 | 11,264 | 536,128 | 10.09 / 13.95 / 28.87 |
| [16+4](local-16-4.json) | Resident | 4 | 680 | 303,000 | 4,096 | 490,112 | 19.95 / 15.99 / 57.63 |
| [16+4](local-16-4.json) | Replay | 74 | 680 | 2,420,924 | 75,776 | 9,095,552 | 39.80 / 15.42 / 62.98 |

Resident decode reduced fresh body bytes by 81.9% and 94.6%, and encoded
peer bytes by 49.3% and 87.5%, respectively. Removing old query rows shrank
the payload and material at each barrier; both arms still evaluated the
same dependency chain at a given context length. Prefill costs matched in
counts: 166/168 rounds, 83,957/471,755 encoded peer bytes each way, and
163,840/1,748,992 fresh body bytes across both parties (short/long).
Handshake added 330 bytes per direction per arm. KV grew to 192/640 bytes
per party (short/long), excluding allocation overhead and scratch arrays.

Peer bytes count actual SDK-serialized messages delivered over in-process
queues. Fresh bytes sum generated mask arrays and Beaver triple arrays
across both inventories, including the carry material; they exclude dealer
wire encoding and delivery. Timings are single local observations, excluding
oracle work and handshake from the prefill/decode columns. No WAN, token
selection, client traffic or distributed dealer was measured. The trusted
test dealer and verifier see both shares. This executes the arithmetic-sharing
reference; the [FuseFSS full-width layer quote](../../fusefss-sdk/layer/README.md)
has different arithmetic, material, dimensions and scope.

## Validation and integration

- A separate scalar fixed-point oracle matched every attention output and
  reconstructed K/V position exactly after every step. Decode distinguished
  polynomial attention from an equal-score control and its last-value-only
  alternative. Both arms returned identical selected rows, and each resident
  party retained its old K/V share words unchanged.
- Regression tests reject stale/skipped positions and wrong-party/session
  shares before consuming fresh material. They verify old triples cannot
  be retaken. Cancelling both tasks during the first decode attention opening,
  after projection and append, suppresses output, invalidates both caches and
  burns remaining inventory including the untouched following step.
- Use one `NetworkSharedKVAttention` per party, layer and session, with a
  distinct layer prefix and pre-issued slots from `SharedKVAttentionPlan`.
  It returns shares for newly supplied positions. Caller must bind the full
  layer plan, supply admitted signed bounds, coordinate request-wide
  cancellation/publication and retire the other layers on failure. Cache
  append copies old share arrays locally; geometric allocation, model-specific
  Q/K positional transforms and a cross-party commit/rollback protocol remain
  integration work.

Reproduce from the repo root:

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_kv --prefill 4 --decode 2
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_kv --prefill 16 --decode 4
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_kv_probe.py tests/test_shared_party.py tests/test_shared_attention_bounds.py
```
