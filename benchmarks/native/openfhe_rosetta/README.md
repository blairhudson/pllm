# Experimental CKKS/CGGI selector probe

This leaf probes one local four-entry causal softmax row. It begins with
maximum-shifted weights encrypted by the test key owner. The evaluator
reduces the live ciphertext to a denominator, switches three threshold
differences (plus a padding lane) from CKKS to large-modulus LWE, runs CGGI
sign, and switches the resulting bipolar encodings back to CKKS as bits. It
uses those encrypted bits to assemble a continuous reciprocal seed, refines
in CKKS, and multiplies the original encrypted weights by the result.

This is a selector adaptation. It does not implement ROSETTA's
HomComp/phase-floor protocol, encrypted RGSW accumulator lookup, or native
affine-output conversion. OpenFHE's `EvalFunc` bootstraps a public LUT, which
does not fill that gap. This leaf does not replace the SEAL conversion
refusal or qualify a trained request.

The probe uses the pinned serial, static, 64-bit OpenFHE 1.6.1 profile. In
the native source, `EvalSchemeSwitchingKeyGen` generates CGGI evaluation
material internally; a second `BTKeyGen` call is unnecessary. The switch
uses HYBRID CKKS key switching at nominal classical 128-bit parameters and
STD128 BinFHE. The reverse switch homomorphically decrypts LWE using a CKKS
encryption of the LWE secret. The in-process test gate exercises only an
evaluator function without a secret-key argument; role isolation, key
serialization, joint-key assumptions, and circuit privacy remain
unqualified. One client opens five diagnostic ciphertexts after evaluation
returns. Those openings are unsuitable for live deployment.

The clear oracle in `pllm.runtime.rosetta_segmented_reciprocal` separates
the exact secant/Newton approximation budget (`1/24^4` absolute error)
from selector ambiguity. A wrong selector at a threshold contributes zero
to the seed because the two secants meet there. The adjacent-sign
ambiguity function takes a caller-supplied phase radius in denominator
units; it does not establish a phase radius or model PBS and CKKS errors.
The bounded differences fit inside the signed LWE message interval with
gain 32 and `p = 2^25 / (2 * 128)`. That check excludes nominal modular
wrap only.

## Admission blocker

Do not execute key generation from this source-only probe without a
reviewed memory quote and an exclusive native slot. With dynamic gadget
bases disabled, the pinned 64-bit BinFHE path still creates one
`N * (baseKS - 1) * digitsKS` table of LWE key-switch samples. At
`N=2048`, `baseKS=32`, `digitsKS=7`, each sample holding `n+1=1306`
native words, those words alone occupy **4,643,258,368 bytes** (4.32 GiB).
That excludes table metadata, the blind-rotation key, monomials, CKKS
rotation and relinearization keys, transform matrices, and transient
working sets. It is a lower bound, not an admissible peak estimate.
Enabling three dynamic bases would exceed the 8 GiB cap in those words
alone. The installed fixed-base profile needs a full quote plus ordinary
RSS/headroom/zero-swap supervision before execution.

After admission, validate synthetic endpoint/interior and near-threshold
cases first. Compare the terminal denominator with an independent sum,
returned selector slots with the expected bits outside the phase margin,
the seed and refined reciprocal with an exact clear circuit, and normalized
weights with the direct clear softmax. Report each error separately with
remaining RNS towers, scale, conversion timings, and resource readings.
Only then bind the primitive to checkpoint-backed encrypted attention;
the current client inputs are weights, not trained tokens or encrypted
scores, and the probe has no KV state or token feedback.
