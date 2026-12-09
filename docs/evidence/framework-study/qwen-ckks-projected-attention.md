# Generated Qwen2 encrypted attention → O tile

The local evaluator composes the existing encrypted score-to-context recipes
with one public output-projection tile. The generated fixture uses one 64-wide
query head and its KV head, 128-wide layer inputs, Q/K RoPE and causal prefill
of four rows followed by one decode row. The tile is a sparse 64×64 block of
an O projection, with two distinct nonzero diagonals. It gives one head's
contribution to one output block. It does not include a residual or another
decoder operator. No model checkpoint, wheel, or WAN link was used.

## Composition and limits

- Both recipes use the existing packed Q·K, causal weights and encrypted
  reciprocal. The weighted V contraction reuses `Arithmetic.sum_products`;
  it rotates and reduces after relinearizing and before rescaling. The output
  tile adds a feature-stride rotation of 32 slots, already covered by the
  admitted keys. Its two plaintext diagonals incorporate the final validity
  mask. This preserves rows and wraps features within the periodic tile.
- The normalized context arrives at the final mask with one available level.
  A separate projection after that mask would require another level. Fusing
  mask and diagonals uses two parallel ciphertext–plaintext products and one
  addition; both products rescale to the same output level. Admission stays
  at 14 levels, 3 rotation keys, 32 declared live ciphertexts and 2 requests.
  The public evaluator imports no decryption key. The client checks frame,
  ciphertext size, level and `2^40` scale before its one decryption per phase.
- CacheMir's diagonal resident path appends the new encrypted K/V at decode
  without resending old rows; the provider retains K and V at level 14 and
  uses an encrypted first-key anchor. This differs from the separate
  interleaved GQA path, which still opens scores for client normalization.
- `PublicCiphertextCapability` records physical state, error assumptions,
  transitions and allocation ownership; it cannot supply a missing kernel or
  certify observed error. The SEAL reference can switch down, rotate and
  rescale, but has no upward refresh. Extending past this level-zero output
  needs an admitted schedule that saves depth or a refresh capability with
  explicit level, scale, layout, numerical error and cost. No compiler
  capability or trained launch policy changed.

## Measured result

Local six-arm [benchmark output](qwen-ckks-projected-attention.json); each
projected phase checks final decoded values against a clear dense computation
of its own exponential, closed-form reciprocal and O block.

| Recipe | Prefill / decode max absolute O error | Prefill / decode wall delta |
|---|---:|---:|
| THOR-inspired half-exponential polynomial | `1.76e-5 / 1.11e-5` | `+1 / +84 ms` |
| NEXUS-inspired repeated square | `1.37e-5 / 1.15e-5` | `+20 / +50 ms` |
| CacheMir resident diagonal KV + polynomial | `1.75e-5 / 1.11e-5` | `+22 / +32 ms` |

Each phase adds one rotation, plaintext multiply, ciphertext add, rescale
and scale normalization. Remaining levels and output scale are unchanged:
`0`, `2^40`. No request-byte change; reply increases by 47 bytes of output
state and count metadata, with the same ciphertext capacity. Setup changes
by 0 or 1 byte due to the operator label. Times are single local observations
with encryption, framing, evaluation and final decoding.

The original fixture at input standard deviation 0.5 failed the existing
`5e-5` oracle tolerance in an unprojected arm (`6.50e-5`). The recorded fixture
uses standard deviation 0.25 and retains the tolerance. It qualifies this
fixture only. Fifty-two regressions passed, including a real level-zero
ciphertext refusing projection before rotation or multiplication. All six
arms rejected a third request before sending bytes and retired the evaluator
cleanly.

Run from the repository root with the workspace Python package and existing
native extension visible even under `python -I` (used by the evaluator).

```sh
python -m pytest -o pythonpath= -q tests/test_ckks_packed_reduction.py tests/test_ckks_scale_state.py
python -m examples.benchmarks.qwen_ckks_projected_attention --output target/projected-attention.json
```

## Source-specific remaining gaps

- **THOR:** This is a half-exponential polynomial/reciprocal adaptation.
  Original encoder multi-block packing, complex attention/residual merges,
  refresh gains and LayerNorm/FFN transitions still need encrypted
  conformance. See the [THOR indexing audit](../../research/thor-multiblock-indexing-audit.md).
- **NEXUS:** The repeated square uses first-key-relative scores and PLLM's
  reciprocal and scale schedule. Original slot/column/coefficient
  transitions, scale/prime ledger and calibrated bootstrap remain open.
  See the [NEXUS numeric audit](../../research/nexus-numeric-contract-audit.md).
- **CacheMir:** This keeps a diagonal encrypted cache at full level for one
  append. It leaves the source interleaved GQA K/V transitions, multi-token
  cache capacity and refresh horizon, and selected standard-Goldschmidt
  numeric/custody contract open. See the
  [CacheMir source join](../../plans/cachemir-source-capability-join.md).
