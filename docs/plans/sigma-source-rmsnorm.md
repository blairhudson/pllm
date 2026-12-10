# Pinned public RMSNorm site: source reference

Candidate: `Qwen/Qwen2.5-0.5B-Instruct` at
`7ae557604adf67be50417f59c2c2f167def9a775`, `layer.1.input_norm`,
`model.layers.1.input_layernorm.weight`, shape `[896]`. This is the norm after
layer 0's MLP down projection and residual add, `layer.0.mlp_residual`. The
repository pins that revision and records a full checkpoint inventory digest in
`tests/test_checkpoint_pin.py`; that digest is not a pin for the individual
gamma tensor. The source-only comparison experiment
`benchmarks/research/sigma_source_rmsnorm.py` pins the config and the ordered
1,792 original BF16 gamma bytes separately. The local tensor bytes have SHA-256
`4e108f6b8790ef9cfcec937bad3e8d318c4f90b2ea82a842ddaa0fe72451791c`;
the local config matches the config hash in the repository inventory.

`rms_norm_source_reference.admit_rms_norm_source` lowers exact, locally
supplied config bytes through the ordinary semantic adapter and checks the
same weighted, zero-offset site in prefill and decode. The trusted caller's
reference pin binds source and revision, config hash, semantic site, exact
tensor key, shape, source dtype, SHA-256 of ordered source bytes, public custody
(dealer and both evaluators), quantizer and epsilon rounding. The Safetensors
reader checks the exact key and declared shape and dtype before reading and
preserves original float encodings, including BF16 signed zero. The resulting
coefficient bytes are signed little-endian i16 `floor(gamma * 4096)`. Private,
nonfinite, out-of-range, wrong-width and differently encoded weights refuse.
The reader verifies bytes against the supplied pin; it does not establish the
caller's trust, attest Hub provenance or authorize any runtime role.

The optional `NormHandoffPin` checks the expected residual producer in both
semantic phases before reading gamma. Its commitment binds the source pin,
producer ID, actual rounded energy and quantized gamma digest. It identifies
two distinct arithmetic schedules: FP32 RMS with BF16 casts before and after
gamma for the checkpoint reference, and signed Q12 floors before and after
gamma for the protected approximation. This is an independently pinned public
expectation. It does not authenticate a live producer or certify its range.

Tests use a distinct generated source ID, two layers of Qwen-shaped metadata,
and a single generated vector saved as Safetensors, with no checkpoint pin
pretended or inferred. For explicit epsilon `1e-6`, the exact conversion is
`896 * 2^24 * epsilon = 234881024/15625 = 15032.385536` sum-energy codes.
Nearest, ties-to-even gives `15032`. Missing, unrepresentable or nonpositive
rounded epsilon refuses; the semantic epsilon must also match the exact
parsed source decimal. Legacy native admission keeps `GUARD = 1`, a separate
paper-derived integer code. The generated-only native retained producer has a
distinct local pin for `15032`, bound to the generated source ID, norm site and
public projection. It does not import the Python source reference or select a
profile from transport bytes.

## Conditional numeric result

For signed Q12 codes `|x_i| <= 2^19`, put `S = sum(x_i^2)` and `E = S + 15032`.
This assumption is a numeric contract, not a claim about activations at the
pinned checkpoint site. All candidate energies are positive and below `2^50`.
With `e = floor(log2 E)`, `m = floor(128 E / 2^e)` and `D = m * 2^e`, the
existing inverse table returns `T = floor(sqrt(896 * 2^55 / D))`. Thus its
scale is Q12: the ideal unrounded inverse code is `I = sqrt(896 * 2^48 / E)`.
Across the full energy interval, `D <= 128 E < (129/128) D`, so
`-1 < T - I < I / 256`. Tests independently check all 8,192 adjacent-square
inequalities, the published table digest and all intersecting energy buckets.

The largest reachable `T` with the candidate guard is `4,103,703`, giving
`|x_i T| <= 2,151,522,238,464` and
`|floor(x_i T / 4096)| <= 525,273,984`. Multiplying by any admitted gamma code
gives a magnitude at most `17,212,177,907,712`, strictly below `2^48`; the
first product also stays below `2^48`. These are whole-range results
conditional on the input contract and candidate guard. The legacy native gamma
binding uses the whole-table maximum `502,196,753` and can admit only
`|gamma_code| <= 4378`. The guarded binding instead derives a conservative
inverse bound from `128 E < (129/128) D` and the producer's public guard.
Both dealer and evaluator require a match against the retained producer's
guard, source and semantic site before gamma material I/O. Its commitment
also binds the ordered codes and inverse table digest.

For an ideal real RMSNorm of the **same quantized inputs and gamma**, first-stage
normalized error from the table and floor is bounded by
`max(2^19 / 4096, 4096 * sqrt(896) / 256) + 1` Q12 codes, since
`|x_i| <= sqrt(E)`. Changing the rounded epsilon energy back to the exact
source epsilon contributes less than `4096 * sqrt(896) / (4 * 15031)` codes:
the energy perturbation is at most half a code, and the derivative is bounded
by `4096 * sqrt(896) / (2 * 15031)` throughout that interval. Gamma gain is at
most 8, and the final signed floor costs less than one code. Combined bound:
less than 3,857 output Q12 codes per coordinate, conditional on that contract.
Zero, signed near-epsilon and larger generated rows also match that envelope
against an independent high-precision mean-square RMSNorm formula. This bound
does not compare against original floating activations or checkpoint outputs.

## Local checkpoint comparison

The source-only experiment loads the pinned trained gamma and compares the two
cast orders on generated rows. Run from the repository root with
`python -m benchmarks.research.sigma_source_rmsnorm <snapshot>`.
The largest trained gamma magnitude is `3.25` (`13312` in Q12).

| Generated row | Different lanes out of 896 | Max absolute error (Q12 codes) |
| --- | ---: | ---: |
| Zero | 0 | 0 |
| Near epsilon | 639 | 32 |
| Signed | 770 | 112 |
| Endpoints | 0 | 0 |

## Blocker

Managed fixed-link routing still uses the legacy one-code producer. There is no
authenticated runtime handoff for the source pin, rounded checkpoint epsilon
or a proof that the protected predecessor at this Qwen site fits the signed
Q12 input envelope. The generated process adapter takes clear gate, up and
residual operands in `Dealer::prepare`; replacing fixture weights there would
still give the dealer trained prompt-derived operands. The live path needs
consuming, role-local producer backing, with no reconstruction at admission.
Its range proof must cover the complete dot products, residual and first
floor, or use a protected range check with an explicitly approved release
contract. Observed clear row extrema cannot serve as the proof. The source-only
comparison and native generated fixture do not certify trained request parity
or enable activation.
