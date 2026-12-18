# Protected arithmetic RMSNorm: local probe

```sh
PYTHONPATH=python uv run --no-sync python examples/benchmarks/client_light_norm.py
```

[Ordinary JSON output](local.json) covers three arms on the same two generated
signed rows and nonuniform public gamma at widths 8, 64, 256 and 896. Each
arm ran two separate `SharedComputeParty` instances over the SDK's peer
commitment and opening protocol, carried all intermediates as shares, and
reconstructed only the final result in the harness. A fresh test dealer issued
material before each run. The runner checked issuance against admission, all
inventory consumed, actual opening/round counts, and bilateral byte parity.
The transport was an unshaped in-process queue pair with test fingerprints.

## Numerics

The existing tangent arm and one-step Newton arm use Q8 with the same per-lane
square floor, rounded public mean coefficient, mean floor, epsilon and
public gamma. Newton starts from the same tangent seed. In encoded integers
with `S = 256`, statistic `d`, and tangent `y`, the added step is:

```
a = floor(y*y/S)
b = floor(d*a/S)
y = floor(y*(3*S-b)/(2*S))
```

Each arm matched every lane of its own Python-integer oracle. Newton/Beaver
and Newton/hybrid have the same numeric contract: each fixed-point shift is
the same exact signed floor under the strict `|word| < 2^62` guard. Only the
carry implementation changes. Their equality follows by composition of the
same floors and arithmetic, and observed outputs matched the same oracle.
Tangent and Newton use different polynomials. None implements FuseFSS's
checked-energy Q12 table, validity mask or normalization index.

Errors below are against real RMSNorm on the same encoded inputs and gamma,
using `epsilon = 0.5`. This public epsilon makes the calibrated statistic
lower bound unconditional for in-range inputs. It is much larger than model
RMSNorm epsilon, so these figures do not show trained-model accuracy. The
benchmark uses integer inputs bounded by 256 and calibrated statistic
interval `[128, 400]` in Q8 units. It exercises rows near the low and high
ends of the interval.

## Observed counts

Material is the per-party sum of issued array bodies and encoded FSS keys,
without Python objects, expanded-key state, serialization framing or client
shares. Peer bytes are measured SDK frame bytes in both directions summed,
excluding the separate 638-byte handshake. Every online exchange in these
schedules is sequential; rounds count one duplex exchange once. Timings are
local single observations and include the handshake in the online time.
No WAN traffic or model execution was measured.

| Width | Arm | RMSE | Max abs error | Rounds | Peer bytes (both) | Material bytes/party |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Tangent / Beaver | 0.031349 | 0.063985 | 45 | 33,322 | 14,272 |
| 8 | Newton / Beaver | 0.004647 | 0.010183 | 73 | 48,030 | 16,016 |
| 8 | Newton / hybrid | 0.004647 | 0.010183 | 24 | 11,164 | 11,926 |
| 64 | Tangent / Beaver | 0.034478 | 0.071376 | 48 | 122,734 | 105,856 |
| 64 | Newton / Beaver | 0.004947 | 0.014349 | 76 | 137,442 | 107,600 |
| 64 | Newton / hybrid | 0.004947 | 0.014349 | 27 | 25,312 | 79,990 |
| 256 | Tangent / Beaver | 0.033588 | 0.070841 | 50 | 424,894 | 419,328 |
| 256 | Newton / Beaver | 0.004752 | 0.014459 | 78 | 439,602 | 421,072 |
| 256 | Newton / hybrid | 0.004752 | 0.014459 | 29 | 69,628 | 312,822 |
| 896 | Tangent / Beaver | 0.033139 | 0.070532 | 52 | 1,429,414 | 1,463,936 |
| 896 | Newton / Beaver | 0.005433 | 0.016875 | 80 | 1,444,122 | 1,465,680 |
| 896 | Newton / hybrid | 0.005433 | 0.016875 | 31 | 214,948 | 1,088,630 |

Per party at width 896:

| Arm | Core triple shares | Carry triple shares | Truncation mask shares | FSS comparison keys | Encoded key bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tangent / Beaver | 3,584 | 37,680 | 5,380 | 0 | 0 |
| Newton / Beaver | 3,590 | 37,724 | 5,386 | 0 | 0 |
| Newton / hybrid | 3,590 | 20 | 5,386 | 5,386 | 824,092 |

Newton/hybrid cut exchanges from 80 to 31 and peer frame bytes by 85.1%
against Newton/Beaver at width 896. The reference FSS preparation expanded
point keys before the online run: **43.12 s local** versus **7.73 ms** for
Beaver preparation in this observation. This is a substantial offline cost
despite the smaller encoded body.

## Admission and integration

- Pure FSS admits shifts at most 10 bits; width 896 needs an 18-bit mean
  shift. The hybrid arm uses FSS for short shifts and FSS for the bottom
  eight bits plus Beaver carry for the remaining ten bits of that mean.
- The local runner admits at most four rows of width 896, at most 16,384
  truncation openings, 2 MiB of encoded keys and 8 MiB of material body per
  party. These are experiment limits, not memory estimates or full-layer
  qualification. Focused tests exercise the signed gap, public calibration,
  pure FSS shift-width and material-byte refusals.
- Future layer work can reuse `RMSNormApproximation.exact_truncation_schedule`
  and `NetworkSharedRMSNorm(..., refine_inverse=True)`. It must bind
  ranges, coefficients and gamma to the layer schedule, establish the
  signed bound on secret shares, and account for whole-session preparation
  and peer transport. The probe validates clear fixture bounds; this
  arithmetic does not check arbitrary remote shares or produce a validity
  mask. Distributed issuance, trained numeric parity and the FuseFSS/WAN
  comparison remain open. No production routing was enabled.
