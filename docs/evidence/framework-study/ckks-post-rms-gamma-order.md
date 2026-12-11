# Generated CKKS RMSNorm: move gamma off the critical path

Moving the packed public gamma mask before the final ciphertext product
saves one planned multiplication level in the shared RMSNorm following
the THOR, NEXUS and CacheMir attention paths. A generated 42-bit slot
replay passes the unchanged bounds. The move removes the mask after the
last ciphertext product, so the replay does not qualify native padding.

## Schedule and admission

- The original 4-prefill/1-decode SEAL head finishes the projected
  residual at level zero and scale `2^40`. Its residual charge is
  2,130,092,240 B under the 2 GiB allocation estimate cap. The fixed SEAL
  schedule admits 14 levels and has no refresh capability. The RMSNorm
  experiment below starts from the separate, retained generated residual
  fixture for the 42-bit OpenFHE continuation; it does not change the
  SEAL attention schedule or any of the three softmax recipes.
- In the OpenFHE fixture, `x` is the publicly scaled residual, `p` is
  the packed inverse RMS, and `g` is gamma including the padding mask.
  Change only `(x * p) * g` to `(x * g) * p`. The rounded energy reduction,
  coordinate and blocked Chebyshev inverse are identical. The gamma
  multiplication now starts at 20 towers; its 19-tower result aligns to
  the 12-tower inverse before multiplying. OpenFHE's existing packed
  evaluator prices each multiply at one tower and checks the nominal
  per-level `FLEXIBLEAUTO` scale and noise-scale degree one.
- Both schedules use 114 records (16 ciphertext products, 29 plaintext
  products, 44 ciphertext adds, 15 plaintext adds, nine rotations, one
  negate), 983,838 plan bytes per phase, and peak at 193/195 live
  towers before held outputs. Rotation order and key kinds are unchanged.
  The three-key registry, bounded ingress and phase-bound byte-exact
  skip replay are untouched. The retained baseline aggregate estimate
  is 5,286,486,325 B with margin; equal packed live-tower peaks do not
  establish the complete candidate resource quote.
- On the 54-tower basis the entry is level 34. Static output moves from
  10 towers (level 44) to 11 towers (level 43); appending a square brings
  it back to 10 with 115 records at the same packed live-tower peak.
  The frozen native `PostMlp42` admission requires **both** exactly
  114 RMS records and 10 output towers, so neither candidate schedule
  fits that entry point. This is a source-level refusal, with no native
  dispatch or change to release rules.

## Same-input discriminator

```sh
PYTHONPATH="$PWD/python:$PWD" PYTHONDONTWRITEBYTECODE=1 \
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m examples.benchmarks.openfhe_post_rms_gamma_order
```

Both phases match the frozen fixture and baseline plan hashes in the
[native README](../../../benchmarks/native/openfhe_refresh/README.md).
Values below are maxima per phase against the independent dense RMS
oracle on the same inputs.

| Measure | Endpoint phase | Extrema phase |
|---|---:|---:|
| Baseline RMS relative row L2 | `1.8744e-8` | `1.7109e-8` |
| Candidate RMS relative row L2 | `1.8744e-8` | `1.7109e-8` |
| RMS max absolute padding, both arms | `0` | `0` |
| Shared inverse max relative error | `1.8747e-8` | `1.7111e-8` |
| Candidate tail max absolute rounding, inverse held fixed | `2.631e-11` | `2.292e-11` |
| Max slot difference due to reordering | `1.365e-12` | `1.365e-12` |
| Candidate square max absolute error, all slots | `1.047e-7` | `9.548e-8` |

RMS uses the existing `1e-7` relative row L2 and absolute padding bounds.
The square uses the existing `5e-5` absolute context bound for this
sentinel only. Slot rounding attributes the observed active-row error
mostly to the shared inverse. It omits native encoding, key switching
and rescale noise. Under an additive slot-error model, the baseline
suppresses padding error injected at the final ciphertext product
before the gamma mask (gain zero); moving the mask upstream leaves that
error unmasked (gain one). This sensitivity is not a
prediction of native RLWE error.

The retained native terminal diagnostic refused at RMS (`8.4572e-7`
maximum relative row L2 and `6.5947e-7` maximum absolute padding);
the retained binary64 replay passed RMS with zero padding. Keep the
baseline pinned for matched-precision identity qualification. The
candidate remains a depth option, with native active-row/padding accuracy,
client-only encrypted continuation, and late-failure retirement still
unqualified.
