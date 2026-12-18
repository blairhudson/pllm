# Exact indexed attention reciprocal

`reciprocal_method="indexed"` replaces the threshold floors with a private
table index for each batch, head, and query row. In shared-prefix attention,
the common row is evaluated once and the two candidate rows use independent
masks. Both endpoints of each certified denominator interval enter the table.
The values use the same ties-to-even initializer and all four integer Newton
updates as the threshold arm.

For an interval starting at `lo`, the dealer pads its table to a power-of-two
domain of size `M`. It chooses a fresh uniform `r` modulo `M` for each index,
splits `r` additively modulo `M`, and splits every entry of the table rotated by
`r` into fresh additive shares in the 64-bit ring. Peers exchange only shares
of `(denominator - lo + r) mod M`. The opened index is uniform even given one
holder's shift and table shares: each table share is independently uniform
for every possible rotation, and the unheld shift share is uniform. Each peer
reads only its local output share. This uses the existing trusted reference
dealer and honest-but-curious parties; the denominator interval is certified
by the attention plan, not checked by opening the denominator.

The typed schedule binds the operation IDs, shapes, scales, table domains,
origins and values into the peer graph digest. Shares are consumed atomically
before exchange; cancellation and exchange failure retire unused material.
Each table word costs eight bytes against **both** key and issued material
caps per party. Each mask share costs eight more issued bytes per index.

## Composing with an existing backend

1. Collect `SharedAttentionOperation.indexed` from
   `SharedKVAttentionPlan.operations(...)`. It is a table operation, so
   exclude its operation ID from Beaver products and truncation floors. The
   probe removes and checks the placeholder emitted by the two-part legacy
   layer schedule.
2. Construct `IndexedLookupSchedule(base_graph_digest, stages)` and reserve
   `residual_budget(...)` before issuing any material. Pass the resulting caps
   and `schedule.graph_digest` to `prepare_wide_steps(...)`. Commit one
   additional duplex round and inventory entry per table operation.
3. Create one `IndexedPartyInventory` for each role using the resulting
   `ExactSessionAdmission`. Issue via `issue_indexed_slot`, seal both
   inventories, then bind each to its corresponding existing party inventory
   with `_bind_indexed`. Use the derived graph and schedule digests in the
   peer commitment. Cancel both roles' unconsumed material on failure.

This uses the existing SDK peer and generated sustained decoder runners.
Indexed material is issued locally in the reference probe; dealer delivery,
the packet codec, and production activation are outside this experiment.

## Shaped measurements

[Two decisions](rtt30-2.json) and [16 decisions](rtt30-16.json) use the
same generated two-layer decoder with zero-square scores and shared-prefix
attention reuse for all arms. All arms match the independent integer oracle
on every token and KV cache prefix. The peer link uses 30 ms RTT and
enforced shared 100 Mbps down / 40 Mbps up per party. Native Boolean point
preparation uses four threads. Online time excludes handshake and oracle
checks; local preparation excludes dealer delivery. Peer TCP bytes are per
direction, excluding the handshake.

| Decisions | Arm | Floors + indices | Key B/party | Issued B/party | Duplex exchanges | Peer TCP B/direction | Local prep s | Online s | Prep + online TPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Lookup / budgeted | 752 + 0 | 1,003,912 | 1,030,312 | 62 | 25,129 | 0.018 | 1.105 | 1.781 |
| 2 | Lookup / compact | 752 + 0 | 45,108 | 77,277 | 91 | 29,532 | 0.045 | 1.622 | 1.200 |
| 2 | Indexed / compact | 642 + 12 | 42,860 | 71,603 | 90 | 28,578 | 0.069 | 1.611 | 1.190 |
| 16 | Lookup / budgeted | 11,728 + 0 | 2,089,258 | 2,602,426 | 678 | 330,589 | 1.781 | 11.738 | 1.183 |
| 16 | Lookup / compact | 11,728 + 0 | 777,058 | 1,291,504 | 633 | 323,972 | 0.368 | 10.946 | 1.414 |
| 16 | Indexed / compact | 7,152 + 96 | 543,512 | 917,384 | 690 | 296,085 | 0.446 | 11.769 | 1.310 |

At 16 decisions, indexing replaces 4,576 threshold floors with 96 indices
and reduces issued material by 29% and directed peer traffic by 8.6% against
compact lookup. Throughput falls by 7.4%: the unchanged compact allocator
sets its soft key target from the remaining stock quote and chooses fewer
direct floors (86 vs 159), leaving 57 extra dependent exchanges.

At 32 decisions, indexing replaces 10,298 threshold floors with 192 indices,
charged 209,920 key bytes and 211,456 issued bytes per party. The remaining
18,912 floors bring the combined count to 19,104, above the unchanged 16,384
cap. Preflight refuses before material issuance. This variant needs at least
another 2,720 opening elements removed to reach the limit.

## Reproduce

Use checkout Python with the [installed native extension](../native-prep/README.md#reproduce):

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
assert "target/native-prep-installed/pllm" in pllm._native.__file__
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_indexed", run_name="__main__")
' --decisions 16 --rtt-ms 30 --native-threads 4

PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_indexed --decisions 32
```

Use `--decisions 2` for the shorter measured case. The 32-decision command
quotes the schedule without issuing correlations or starting peer transport.

The regression run passed 76 tests in 61.75 s with the same installed extension:
`tests/test_shared_indexed.py`, `tests/test_shared_reciprocal.py`,
`tests/test_shared_attention_reuse.py`, `tests/test_shared_party.py`, and
`tests/test_shared_sustained.py`. The tests exhaust every certified generated
row interval through 32 decisions, execute protected indexing across every
denominator in an independent test geometry, reject table/geometry binding
changes and replay, burn later slots on cancellation, and verify refusal
before issuing anything for the 32-decision case.
