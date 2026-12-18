# Direct arithmetic FSS for short signed floors

Opt-in, in-process SDK reference. An honest test dealer issues independent
full-ring masks and gives each non-colluding online holder only its own
material. This is a semi-honest reference design, with no production security,
distributed preparation, decoded-model, or WAN claim.

## Construction and source audit

`shared_dpf.py` already has Boolean point keys with prepared suffix parity and
ring point keys with two additive payload coordinates. The ring-point SDK
expands a point function over a public prefix; it has no prepared arithmetic
comparison lookup. The existing exact-floor path in `shared_party.py` first
exchanges shares of a full-ring masked word, then exchanges a masked Boolean
comparison so both parties can convert it to arithmetic shares. Its
`hybrid_tree` path uses that conversion before a tree of high-bit carries.

For a short floor by `2^b`, `1 <= b <= 10`, let `c = (x + 2^62 + r) mod 2^64`
with fresh, uniform `r` in the full ring. The short borrow is
`[c mod 2^b < r mod 2^b]`. The dealer creates a pseudorandom table `A` using a
fresh SHAKE256 seed per operation, domain-separated by the session schedule
digest and operation ID. It gives one holder `A` and the other holder the
entrywise correction `[j < r mod 2^b] - A[j] mod 2^64` for each lane. One lookup
into each local table at `c mod 2^b` yields an additive borrow share. Neither
the borrow nor the input is opened. The same SDK exact-floor runtime applies
the signed gap, modular-wrap correction and output scale. The signed bound is
a trusted public precondition, `0 < signed_bound < 2^62`; it is not proved
from the secret shares.

Only the two holder-local tables enter the online runtime. There are no seeds,
dealer calls, or table expansion in the online path. SHAKE expansion and table
correction are test-dealer work. The encoded accounting models sending
one 32-byte seed per operation to holder 0 and a full correction table to
holder 1; this experiment does not implement or measure that delivery.
Each ready short table costs `8 * lanes * 2^b` bytes per holder, with a
whole-session cap of 64 MiB per holder (configurable downward). This avoids
the Boolean exchange at the expense of larger resident and encoded
preprocessing, especially at the highest short widths.

## Integration

1. Generate the existing `exact_probe_schedule(floors, "hybrid_tree")` slots.
   Pass all slots and **core multiplication triples only** to
   `ArithmeticFssDealer(session_id, graph_digest, slots, core_triples)`.
   The dealer derives and admits the long carry triples itself. Use a fresh
   session ID on each response. For an independent input-sharing fixture,
   use an ordinary `ReferenceDealer` with the same session ID. The admission's
   `per_party_material_body_bytes` includes core triples and uses the larger
   holder's body; use `dealer.footprint` for separate holder byte counts.
2. Call `issue()` once offline. Give each holder only `inventories[party]`.
   Bind `SharedSessionCommitment.schedule_digest` to
   `dealer.admission.schedule_digest`, and use `dealer.maximum_operations`
   for its operation budget. This digest must differ from the Boolean
   baseline even when graph, session and floor schedules match.
3. Construct `ArithmeticFssComputeParty(runtime, peer, inventory,
   max_opening_elements=...)` for each role. Keep the normal SDK `.truncate()`
   and `.multiply()` calls. All committed short `fss` slots use direct
   arithmetic lookup; long `hybrid_tree` slots retain the existing Boolean
   low-bit conversion and tree. Use normal peer payload/element limits
   covering carry openings, and a burn-ledger capacity covering
   floor slots, core products, and long carry-tree products.
4. Close both holders with `await party.close()` in the response's cleanup
   path, including early completion and external aborts. A failed online
   operation aborts its local session and retires its local inventory.
   Retire both holders from the coordinating harness if either fails.

The adapter keeps the legacy tree selector for SDK callers checking exact
mode; selection of direct floors is bound to the new schedule digest and
holder inventory. Existing SDK modules and benchmark arms need no global
route change.

## Local matched operator measurement

[Ordinary benchmark output](local.json), medians of seven fresh deals per arm.
Both arms use the same generated width-four reduced-round decode floor
schedule, clear test inputs and local peer-queue transport. They execute the
actual exact-floor operators and check every output against signed integer
floor. The mixed case also executes the existing long carry-tree products.
No model request or WAN link ran. Prep timings use the default Python
Boolean key expansion; they do not compare against native expansion or
include delivery. Online excludes the handshake and the oracle.

| Decode floor workload | Elements | Duplex exchanges, Boolean → direct | Online peer-frame bytes, both directions | Online median, local |
| --- | ---: | ---: | ---: | ---: |
| Short only | 143 | 42 → 21 | 18,040 → 11,922 | 4.90 → 3.03 ms |
| Mixed (21 short, 5 long slots) | 155 | 72 → 51 | 37,416 → 31,298 | 7.77 → 6.00 ms |

Both workloads saved one exchange per short slot and 6,118 serialized online
peer-frame bytes, of which 52 bytes were Boolean inner payload. Each direct
holder retained 339,584 bytes of short comparison tables. In the mixed workload
the combined encoded material body increased from 61,694 to 358,304 bytes;
the direct delivery estimate is asymmetric (9,696 bytes to holder 0 and
348,608 to holder 1).

```sh
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_arithmetic_fss.py --repeats 7
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_arithmetic_fss.py tests/test_shared_fss_truncation.py tests/test_shared_exact_truncation.py tests/test_shared_dpf.py
```
