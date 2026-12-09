# Generated Qwen2 O tile with encrypted residual

The [projected attention slice](qwen-ckks-projected-attention.md) now has
an opt-in residual arm for each of THOR, NEXUS, and CacheMir. Each arm uses
the same generated Qwen2 fixture: one 64-wide query head and its KV head,
four prefill rows, and one decode row. For each output row, the client
encrypts channels `[64, 128)` of the original 128-wide layer input, the
same block targeted by the public 64×64 O tile. The evaluator adds it to
the projected context; the client decrypts once, after the addition.

## Operand and depth contract

- The residual has its own fixed role and layout version, phase ordinal,
  active rows, and channel offset. The evaluator checks exact length, a
  digest covering those fields plus session, request binding, full
  attention request and residual ciphertext bytes, and zero serialized
  frame padding before importing any request ciphertext. The client packs
  valid rows at diagonal zero and zeros all other lanes. The digest is
  local lifecycle binding; it does not authenticate a malicious sender
  or prove what a ciphertext encodes.
- The evaluator keeps a view of the serialized residual during the
  attention and public projection. It imports the residual at level 14
  after projection and after releasing local K/V references. Shared CKKS
  arithmetic switches the residual to the projection's exact level-zero
  `parms_id`, checks matching `2^40` scale, and adds. This costs one
  modulus switch and one ciphertext addition, with no extra rescale,
  multiplication, rotation, or reply ciphertext. The evaluator never
  opens a plaintext intermediate.
- CacheMir keeps the same provider-owned level-14 K/V and first-key
  anchor. Only the new K/V row is sent at decode. The residual belongs
  to its request and does not become cache state.
- Per phase, admission charges 31,473,872 B for incremental serialized
  overlap and 8,925,184 B of live ciphertext capacity: one top-level
  imported operand, one aligned addend, and one level-zero sum. This
  adds 40,399,056 B to the attention allocation estimate, from
  2,089,693,184 B to 2,130,092,240 B within the existing 2 GiB *estimate*
  limit. This accounting is not a cap on RSS or SEAL allocator pools.

## Local installed-SEAL results

The [benchmark output](qwen-ckks-projected-residual.json) covers six serial
arms. Each phase compares against an independent dense recipe: causal
context, dense O, then a direct slice of the bound input. Projected
controls use a zero addend. All 1,920 decoded values (960 with the
residual) met the unchanged
`5e-5` fixture tolerance, and all six sessions refused a third request
before sending bytes.

| Recipe | Control max absolute error, prefill / decode | Residual max absolute error, prefill / decode | Residual request bytes, prefill / decode |
|---|---:|---:|---:|
| THOR | `1.75e-5 / 1.10e-5` | `1.75e-5 / 1.11e-5` | `31,473,833 / 31,473,833` |
| NEXUS | `1.33e-5 / 8.72e-6` | `1.75e-5 / 7.22e-6` | `31,473,833 / 31,473,833` |
| CacheMir | `1.76e-5 / 1.11e-5` | `1.76e-5 / 1.11e-5` | `39,342,249 / 31,473,833` |

Request delta was +7,868,468 B in every phase (one padded ciphertext
plus 52 B). Reply delta was zero: 528,756 B each for THOR and NEXUS,
528,782 B for CacheMir including cache metadata. Setup delta was −1 B
per recipe from the session operator label. The output stayed at level
zero and `2^40` scale in every arm. These are framed local socket bytes,
not WAN wire measurements.

From the repository root with workspace Python visible under `python -I`
and an existing native extension and `_sealapi_cpp`:

```sh
python -m pytest -o pythonpath= -q tests/test_ckks_residual.py tests/test_ckks_packed_reduction.py tests/test_ckks_scale_state.py tests/test_rosetta_denominator.py
python -m examples.benchmarks.qwen_ckks_projected_attention --residual --output target/qwen-ckks-projected-residual.json
```

69 tests passed, including missing and foreign residuals, wrong layout,
bad padding, capacity and depth rejection, and ROSETTA fixture
compatibility. The benchmark used existing binaries. This is one head's
contribution to one generated O block; full multi-head O, subsequent
normalization and refresh are outside the slice.
