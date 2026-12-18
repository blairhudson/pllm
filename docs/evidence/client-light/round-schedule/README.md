# Independent peer opening schedule

**Measured: 5 → 2 peer exchanges at context 32; 7 → 2 at context 48.**
Independent QK tiles share one physical duplex exchange. The exact floor of
the joined score tensor needs its own exchange. Both arms reconstruct identical
signed QK sums and floors against the integer reference, consume the same
number of unopened one-use triples and masks, and account for every logical
peer frame.

[WAN sample](wan-rtt30.json): three fresh sessions per arm, 30 ms simulated RTT,
100 Mbps down and 40 Mbps up per party, shared per direction. Times start after
the separately measured handshake. TCP stream bytes include framing and matched
in both directions across the three runs.

| Context | Arm | Logical frames per party | Physical exchanges | Opened words per party | Online bytes per direction | Median online |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Sequential | 5 | 5 | 960 | 8,604 | 86.87 ms |
| 32 | Batched | 5 | 2 | 960 | 8,605 | 33.97 ms |
| 48 | Sequential | 7 | 7 | 1,440 | 12,808 | 120.30 ms |
| 48 | Batched | 7 | 2 | 1,440 | 12,807 | 34.92 ms |

This is a two-party QK/floor benchmark. Stock generation uses a local reference
dealer; its times and material sizes are recorded separately. It does not
measure decoder throughput or dealer delivery.

## Integrated decoder dependency bounds

The SDK audit reconstructs the packed binary feedback schedules and checks that
the dependency chain names every admitted opening for each pair. Counts assume
one exchange per logical operation, even where a protocol needs more. These are
lower bounds for the listed graphs, excluding handshake.

| Decisions | Norm / gate | Prompt pair | Subsequent pairs | Prompt exchanges over 48 |
|---:|---|---:|---:|---:|
| 32 | Square + inverse / fused | 50 | 44 | 2 |
| 48 | Inverse / fused | 54 | 47 | 6 |
| 48 | Inverse / original | 56 | 49 | 8 |

These fixtures have one QK tile and one V tile per layer. The first private head
result selects both token and KV in the existing packed commit; that commit
depends on the head. Prompt QKV depends on pre-norm, weighted V depends on the
probability floor, and post-norm depends on the attention residual. These
dependencies leave no independent multiplication openings to batch in the
audited graphs. The isolated tile savings cannot be subtracted from the prompt
bounds.

## Reproduce

```sh
uv run --no-sync pytest -q tests/test_shared_round_schedule.py tests/test_shared_session.py tests/test_shared_batch.py tests/test_shared_mpc.py
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_round_schedule --repetitions 3
```
