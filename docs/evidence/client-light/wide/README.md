# Split-byte exact floor

This reference arm replaces 16-bit floors in a `hybrid_tree` schedule. Other
widths and core Beaver products retain their existing kernels. The caller must
certify the same signed gap as stock exact truncation: `0 < signed_bound < 2**62`,
with the true private input in `[-signed_bound, signed_bound]` and the scale
divisible by `2**16`. The output is signed floor, including for negative inputs.

The runtime opens `z = x + 2**62 + r (mod 2**64)` for a fresh uniform `r`. Let
`L = [z_low < r_low]`, `H = [z_high < r_high]`, and `E = [z_high = r_high]`, for
the two bytes of the low 16 bits. The 16-bit borrow is `H + E*L`. Each lane uses
three independently issued 8-bit point keys: `L`, `H`, and
`[z_high - 1 < r_high]`. XOR of the last comparison and `H` gives `E`; at
`z_high == 0`, the predecessor comparison is public true. Only independently
masked comparison bits are exchanged, in one packed frame. Then a Beaver
multiplication composes the borrow in one exchange, and the existing exact
ring-wrap and signed-offset corrections finish locally. Neither private
comparisons nor unmasked input values are opened.

## SDK integration

1. Build stock `ExactSessionSlot`s and core product shapes, for example via
   `exact_probe_schedule(floors, "hybrid_tree")` and a feedback plan's core map.
2. Call `pllm.runtime.shared_wide.prepare_wide_session(session, graph_digest,
   slots, core, ...)` offline. Its result exposes the combined `admission`,
   two role-local `inventories`, an input-sharing `dealer`, material counts,
   and `dependent_duplex_rounds`. The admission digest pins the actual split-byte
   kernel, stock schedule, core products, and opening budget. Quote limits are
   checked before issuance.
3. Use the combined digest for `SharedSessionCommitment.schedule_digest` and
   `dependent_duplex_rounds` for its operation budget. Construct a
   `WideComputeParty(runtime, peer, inventories[role], max_opening_elements=...)`
   per role. Existing `party.truncate(...)` and `party.multiply(...)` call sites
   work unchanged for that schedule. Keep each role's inventory separate during
   execution and cancel it at teardown. The ordinary exact-inventory admission
   exposed by the party contains the stock slots; the preparation's `admission`
   and the role's `wide_admission` include all slots with their actual methods.

## Reproduce

```sh
PYTHONPATH=python .venv/bin/python -m pytest -q \
  tests/test_shared_wide_truncation.py tests/test_shared_fss_truncation.py \
  tests/test_shared_exact_truncation.py tests/test_shared_carry_tree.py \
  tests/test_shared_party.py tests/test_shared_session.py
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_wide.py \
  --elements 64 --repetitions 5
```

`local.json` is ordinary benchmark output for matched inputs and the same
unshaped in-process peer transport, with Python key preparation. The online
timer excludes handshake, preparation, and oracle checking. Directed peer
bytes include peer frame encoding; there is no TCP, bandwidth shaping or
preprocessing delivery. Logical material bodies count compact key bytes and
ring/bit arrays, while prepared-prefix bytes report offline point expansion
separately. This is a trusted local dealer reference, without production
admission, production security review or a compact packet format for split-byte
material.

At 64 lanes over five repetitions:

| Method | Duplex exchanges | Online bytes per direction | Material bytes per party | Median local online | Median offline prep |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hybrid_tree` | 6 | 10,840 | 29,824 | 0.923 ms | 126.3 ms |
| `fss_split_8x8` | 3 | 2,063 | 34,176 | 0.729 ms | 369.3 ms |
