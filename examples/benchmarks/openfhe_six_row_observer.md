# Six-row Q54 CPU observer

This is a deterministic clear-slot discriminator for the fixed Q54/P20/42-bit
candidate. Its row bounds compare exact serialized binary64 plaintext
semantics with the independent mathematical enclosure. Positive remaining
slack is a budget left over after deterministic error; no encrypted CKKS
error, authenticated execution, or protected residual proof is inferred.

## Generated qualification command

From the repository root with PLLM installed in the active environment:

```sh
python -m examples.benchmarks.openfhe_six_row_observer --binding-only
python -m examples.benchmarks.openfhe_six_row_observer --generated
```

Use `--binding-only` in a separate fresh invocation for the import/Darwin
control. It has no operands. `--generated` has no snapshot path; under the
same resource scope as the trained route it exercises seed 642 (all six
energy refusals), then seed 643 (six `deterministic-slack` rows). It returns a
bounded result on stdout and, only on this generated route, a private
`generated worker peak RSS bytes` line on stderr. Retain the latter only after
successful exit. It is Darwin worker `ru_maxrss`, covering inter-sample peaks
and startup in that process. The resource scope separately enforces sampled
aggregate RSS. Keep stderr private. A policy refusal on the approved host
leaves the peak unqualified. Both worker and parent check the measured peak
against the margin-adjusted trained quote before release. With these limits,
6,838,393,241 bytes fits the 8 GiB estimate cap; one byte more exceeds it.

## Trained authorization and release

Each trained checkpoint invocation requires generated qualification and
a separate parent grant. The parent owns exclusivity and spends a fresh grant
on one exact invocation, binding the checkout,
interpreter, approved measured peak and absolute local snapshot. In that
invocation only, replace `--generated` with
`--generated-peak-bytes "$APPROVED_PEAK" --checkpoint "$APPROVED_SNAPSHOT"`.
The peak argument is parent-supplied admission evidence. A failed or cancelled
invocation spends the grant. The launcher keeps no durable grant store.

The shared reader checks the snapshot directory name, config geometry,
shard layout, tensor types and shapes, and file identity through bounded
reads and descriptor closure. The caller supplies the intended local
revision; the reader does not authenticate its contents. The measuring worker
rechecks launch availability before issuance, binds the single descriptor
tuple to independent copies and freezes the exact candidate wire. For this
six-row CPU geometry only, use the larger of the shared 632,799,232-byte
plan RSS basis and the approved generated peak. Add 32 MiB for bounded
reads, metadata and BF16 conversion, then 25% margin. At the base estimate
launch requires 832,942,080 bytes for the worker, 988,114,208 bytes for
the full shard and config cache, and 1 GiB host reserve (2,894,798,112
bytes total). The reserve stays available for the small launcher and host
activity throughout: one worker owns the plan, with no concurrent provider,
key generation or scratch spool. Recheck availability before issuing inputs.
Keep the 8 GiB sampled aggregate RSS cap, normal pressure, zero swap growth
and 100 ms Darwin observations. The worker uses a 285-second cooperative deadline. The launcher
stops collecting at 290 seconds, leaving time to retire the worker before
the external timeout.

The existing supervisor retires owned resources, privately projects the
report, performs fresh publication and finish observations, joins its monitor,
and checks successful handoff and deadline. The outer launcher holds at most
one private 4096-byte frame and releases it only after EOF, zero exit status,
absence of the worker process group, schema validation and deadline check.
The launcher adopts the PID directly from POSIX spawn with the session and
child descriptors already configured, before closing its copy of the pipe's
write end or registering the read end. SIGINT and SIGTERM record cancellation
without unwinding spawn or retirement. On failure, signal and wait retries
share a five-second budget. The launcher retries group signals only while it
owns the unreaped leader. It separately bounds group absence checks and
retries to five seconds and never sends a signal after reaping. The original
failure prevents release even if retirement succeeds. If retirement cannot
be confirmed, the launcher reports `worker retirement unresolved` on stderr.
On any failure the parent treats custody/output as failed and does not retry
the invocation.

The public result is one strict JSON line. An early or late domain or known
coefficient refusal is a fixed status only. Completed runs include six
scaled input-energy intervals, three phase RMS-coordinate intervals, two
centered and three-denominator interval sets per phase, and six L2 intervals
and slack lower bounds, in implicit fixed order. The threshold is per row:
a lower bound at or above `1/1000` is a deterministic deficit; positive
conservative slack in every row yields deterministic slack; the remaining
case is unresolved. Each `slack_lower` entry is a signed numeric lower bound
on remaining slack, at most the exact rational `1/1000` minus the published
binary64 L2 upper endpoint. A nonpositive bound gives no positive-slack
certificate and does not by itself establish a deterministic deficit.
An upward-rounded L2 endpoint can reduce published slack below zero.
Keep raw diagnostics, paths, bindings and operands private.

### Trained layer-0 CPU result

On 2026-12-14, launcher `a95d8343` with the frozen `70261dc4` root passed
the binding and generated controls above. One supervised local invocation
then returned `deterministic-slack` for the pinned Qwen2.5-0.5B-Instruct
layer-0 slice (two query heads, one KV head, 128 residual coordinates).
The launcher exited zero with empty stderr after worker retirement.

| Prefix | Positions | Largest residual L2 upper | Smallest slack lower |
| --- | --- | ---: | ---: |
| 4 | 0–3 | 2.861e-7 | 0.0009997139 |
| 5 | 4 | 3.240e-7 | 0.0009996760 |
| 6 | 5 | 1.484e-7 | 0.0009998516 |

Upper bounds round up and slack bounds round down. All six rows met the
strict `0.001` radius for the serialized clear baseline. This measures the
attention residual before post-attention RMS and MLP. The delayed Mode 8
arithmetic and encrypted trained comparison still require separate checks.

### Mode 8 coefficient fit

Append `--fourfold-fit` to the generated and trained commands for a separate
CPU diagnostic. Run the binding control without the flag. Qualify this
route with its own generated peak before issuing the trained request.
It serializes the continuation tail and checks the same binary64 tables
as the generated Mode 8 evaluator, including the last decode skip.

| Field | Maximum absolute value checked |
| --- | ---: |
| `o` | 4 × output projection ≤ 2⁻¹² |
| `skip` | 4 × packed skip ≤ 1/16 |
| `up` | 4 × up projection ≤ 1/8 |
| `folded-down` | serialized down projection (already doubled) ≤ 1/16 |

Seed 643 must refuse only `o`; the generated composition with its smaller
output projection must pass. The only public field is `status`:
`fourfold-coefficients-fit` or `fourfold-refusal:` followed by the failed
fields in table order, comma-separated. No coefficient magnitudes or row
locations are released. A fit checks these four limits only; it does not
evaluate delayed arithmetic, encrypted accuracy or native memory admission.

On 2026-12-14, launcher `281cc703` with the frozen `70261dc4` root passed
binding and both generated controls. One supervised run on the same trained
Qwen layer-0 slice returned `fourfold-refusal:o,skip,up,folded-down`. The
launcher exited zero with empty stderr after worker retirement. Each of the
four serialized tables exceeded its respective limit. The current native
Mode 8 profile therefore rejects this input before encrypted evaluation.
The baseline residual result above still holds; this check measures no
error from delayed arithmetic.

### Delayed ×4 clear comparison

Append `--delayed-clear` to the generated and trained commands instead of
`--fourfold-fit`. Use a separate `--binding-only` invocation and this route's
own generated peak. Seed 643 must return `delayed-clear:rms-output-refusal`
despite passing the baseline residual check. The generated composition
must then return `delayed-clear-pass`.

Both replay orders use one bound input. The comparison checks residual
enclosure parity, the strict `1/1000` radius on all six rows, and the
delayed RMS and MLP+skip outputs against independent dense references.
A pass reports row and terminal slot counts (6 and 24,576) and maxima
for residual L2 upper bounds, RMS row relative L2 (≤ `1e-7`) and MLP
absolute error across all slots (≤ `5e-5`). A recognized numerical
refusal releases only its status. A replay mismatch aborts publication,
including a delayed-only domain refusal or loss of residual slack.
This CPU diagnostic can test inputs outside the generated coefficient
limits. Those limits still apply to native Mode 8.

On 2026-12-14, launcher `431efb63` with root `a79e793e` returned
`delayed-clear:rms-output-refusal` on the trained layer-0 slice. The
status identifies the failed output check, not the source of the error.

### Refined attention control

Use `--delayed-clear --refined-attention` for both generated qualification
and its separately authorized trained run. Start with `--binding-only` as
above. The generated control must reproduce the original RMS refusal on
seed 643, then pass on the **same input** with refined attention. Use only
this invocation's generated peak for trained admission.

The refined clear profile evaluates a degree-14 approximation to `exp(4x)`
as seven quadratic factors and takes a fifth step in the final reciprocal.
It folds the last pair of public offsets in each reciprocal. The delayed
schedule uses 143 of 144 operations and peaks at 313 of 430 logical live
towers, including retained inputs and caller tiles. These counts do not
measure native allocation or encrypted error.

On 2026-12-14, launcher `1e5b0174` with frozen root `7f4efd4f` reproduced
the seed-643 refusal and then passed the refined comparison on all six
rows and 24,576 terminal slots. Rounded up, the maxima were `6.39e-9`
residual L2 upper, `3.90e-8` RMS row relative L2 and `3.42e-8` MLP
absolute error. One supervised refined run on the trained layer-0 slice
still returned `delayed-clear:rms-output-refusal` after worker retirement
(exit zero, empty stderr). The refusal gives neither the error magnitude
nor a separate MLP verdict. It compares the packed RMS output with the
dense reference on the ideal residual, so it includes upstream error.

### Refined input RMSNorm control

Use `--delayed-clear --refined-attention --refined-input-rms` on both
routes after `--binding-only`. The generated run repeats the seed-643
baseline refusal and attention-only pass. On that same input, refining
input RMSNorm must then reduce both the maximum residual L2 upper bound
and the maximum RMS row relative L2 while meeting all output limits.
Use this run's own generated peak for trained admission. The trained
invocation issues the checkpoint once and evaluates only the combined
profile against the original limits.

The degree-24 blocked Chebyshev inverse root uses the original input
energy domain and 54 → 45 tower path. Input RMSNorm uses 101 of 128
operations and peaks at 505 of 671 logical live towers. The post-attention
RMSNorm check still includes upstream error.

On 2026-12-14, launcher `d7baf938` with frozen root `6d0f2ed4` passed
binding and the same-input generated controls. One supervised run with
both refinements on the trained Qwen layer-0 slice returned
`delayed-clear-pass` (exit zero, empty stderr, worker retired). Both runs
checked six residual rows and 24,576 terminal slots. Maxima rounded up:

| Clear input | Residual L2 upper | RMS row relative L2 | MLP all-slot absolute error |
| --- | ---: | ---: | ---: |
| Generated seed 643 | 2.20e-10 | 1.70e-8 | 3.40e-8 |
| Trained layer 0 | 8.14e-8 | 3.57e-8 | 2.32e-8 |
| Limit | < 0.001 | ≤ 1e-7 | ≤ 5e-5 |

On 2026-12-14, launcher `75d3fbc9` with frozen root `4e94be0e` passed
binding, the same-input generated controls and one supervised trained
layer-0 replay with the additional semantic and coefficient checks. Both
combined runs returned `delayed-clear-pass` with the counts and rounded
maxima above. The trained run exited zero with empty stderr after worker
retirement.

The new checks derive activation bounds from the replay, including padding,
and use them to screen the delayed ×4 coefficients. This result covers
the 101-operation input RMSNorm in clear arithmetic. The four generated
Mode 8 limits still reject the trained tables. Encrypted execution requires
separate error bounds and native admission.

### K4 input RMSNorm and conditional error bounds

After `--binding-only`, append `--delayed-clear --refined-attention
--refined-input-rms --rms-rescale 4 --rms-envelope` to both commands.
Use the measured peak from this exact generated invocation for trained
admission. K4 divides the direct input by four and multiplies the inverse
root by four, preserving the energy path and gamma. The finite-error
calculation uses the same packed program, embeddings and gamma as the
clear replay. It checks 224 wrap bounds per phase across three phases.

Launcher `0e2ba0e2` with frozen root `fba01712` passed binding, the
same-input generated controls and one supervised trained Qwen layer-0
replay. Both K4 runs returned `delayed-clear-pass` for six residual rows
and 24,576 terminal slots. The trained worker retired before publication;
the launcher exited zero with empty stderr.

| Input | Clear residual L2 upper | Clear RMS row relative L2 | Clear MLP all-slot absolute error |
| --- | ---: | ---: | ---: |
| Generated seed 643 | 2.20e-10 | 1.70e-8 | 3.40e-8 |
| Trained layer 0 | 8.14e-8 | 3.57e-8 | 2.32e-8 |

Clear maxima above round up. The following conditional error bounds are
the reported integers in units of `1e-15` per slot, rounded upward.

| Input | Pre-gamma (SSA101) | Raw gamma | After baby resets |
| --- | ---: | ---: | ---: |
| Generated seed 643 | 6117423768 | 6884018483 | 7364576777 |
| Trained layer 0 | 18267370575 | 10872486918 | 11353045213 |

The trained pre-gamma bound (`1.827e-5` rounded up) exceeds the legacy
`9.26e-6` pilot. The trained raw gamma bound stays below its `1.2e-5`
pilot. These comparisons are diagnostic: the clear pass does not depend
on either pilot. The bounds assume the physical error caps in
`openfhe_q54_execution_error_rms_residual.py`; they neither establish
encrypted accuracy nor bound the downstream value projection.

### K4 value projection diagnostic

Append `--qkv-envelope` to the K4 commands above. Use a fresh generated
peak with this flag for trained admission. The diagnostic projects the
raw gamma error at each root through the bound phase table. It assumes
baby rotations at Q46/2 followed by eight drops. The current provider
rotates after the Q45 reset. Both tiles must have every diagonal present.

The five additional maxima use the same upward-rounded `1e-15` units:
`conditional_v_floor_e15` sets incoming gamma error to zero,
`conditional_v_error_e15` includes it, and `conditional_kv_error_e15`
covers all KV roots. `clear_v_extent_e15` and `clear_kv_extent_e15`
bound the corresponding clear magnitudes. If the zero-input-error bound
already exceeds the `8.4e-6` V pilot, tightening the RMS error alone cannot
certify that pilot with this calculation. A pilot miss does not change
the clear replay status or demonstrate a measured encrypted failure.

Launcher `04a28b40` with frozen root `86377032` passed binding and both
supervised K4 replays with `--qkv-envelope`. Each returned
`delayed-clear-pass` for six rows and 24,576 terminal slots, reproducing
the clear and RMS bounds above. The trained invocation exited zero with
empty stderr after worker retirement. The five maxima below are integers
in units of `1e-15`.

| Input | V with zero incoming error | V with RMS error | Global KV error | Clear V extent | Clear KV extent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated seed 643 | 5832650863 | 51791699659 | 101716971178 | 758471128127670 | 2081442103762326 |
| Trained layer 0 | 5094942237 | 9194944652 | 110506747584 | 304634720141883 | 130393770696242882 |

For trained inputs, the zero-incoming-error bound is below the V pilot
but the bound with RMS error is 9.46% above it. The maxima need not occur
at the same slot. The generated repack calculation assumes a clear KV
extent of at most `2.1`; the trained upper bound is `130.394` rounded up.
Mask errors can leak K into V even at nominally zero mask entries, so
the trained repack calculation needs the full KV extent.

### Conditional V cache replay

Replay the trained maxima above without reopening the checkpoint. For the
zero-incoming-error comparison, replace `9.194944652e-6` with `5.094942237e-6`,
retaining the same conservative global KV error.

```sh
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m examples.benchmarks.openfhe_q54_execution_error_repack \
  --source-radius 9.194944652e-6 --global-radius 0.000110506747584 \
  --clear-v-extent 0.304634720141883 --clear-kv-extent 130.393770696242882
```

The source-side mask schedule at `f75c4b81` gives these upward-rounded
SSA2 error bounds in units of `1e-15`. The suffix requires at most
`10000000000` in those units at **each** prefix.

| Incoming RMS error | Prefix 4 | Prefix 5 | Prefix 6 |
| --- | ---: | ---: | ---: |
| Zero | 8975745165 | 11399293219 | 13822841271 |
| Included | 13075747580 | 15499295634 | 17922843686 |

All 91/66/64 centered checks pass with at least 984 bits of headroom.
At prefix 6, the uniform bound charges `7.287e-6` for mask leakage and
`1.442e-6` for three C500 drops (rounded up). Even setting leakage to
zero leaves `1.064e-5` with RMS error included. Neither arm certifies
all prefixes. This is a conditional error budget for a proposed schedule,
not an observed encrypted error.

At `720503ba`, append `--raw-prefix` to the command above to retain V at
Q25/2 and divide an independent copy of each prefix once for SSA2. Add
`--structured-masks` to count leakage by physical source slot, including
all replicas, both repeat legs and global error even at clear zeros.
With incoming RMS error included, the same `1e-15` units give:

| Raw V prefix | Prefix 4 | Prefix 5 | Prefix 6 |
| --- | ---: | ---: | ---: |
| Uniform masks | 13075747580 | 15018754083 | 16961760585 |
| Physical support, mask error ≤ `4096/A25` | 9918642393 | 9918926939 | 9918927777 |

All 90/66/64 centered checks retain at least 984 bits of headroom.
The second row fits by just 0.81% at prefix 6. At `9ab155e8`, the
[key-free stock OpenFHE check](../../benchmarks/native/openfhe_refresh/q54_custody_test.md)
verified the routes and the `4096/A25` error limit for all 15 source masks
at all 8,192 subring roots, covering replicas and conjugates. It checked
the encoded polynomials directly, without assuming nearest rounding.

The bound still depends on post-bias clear KV support, the input error
disks, key-switch noise and each C500 drop bound. The CPU custody model
at `326fd69f` adds 2 MiB of KV storage and keeps the 274/430 tower peak.
Strict scratch still exceeds its limit (502.75/416 MiB). These results
do not qualify native prefix ownership, encrypted accuracy or the suffix.

## Six-row comparison fixture on main

`openfhe_six_row_comparison.py` takes one already-issued descriptor tuple,
its fixed source binding and the independent skip. It does not open a
checkpoint. `generated_comparison()` uses the existing full benchmark's
operand, clear-plan and client fixture pins. These operands differ from the
observer launcher's seed-643 control: the benchmark also divides O by 32.
The fixture preserves source/skip packing in phase order `(4,4), (5,1), (6,1)`
as `(prefix, rows)`, with absolute positions 0–5.

The CPU checks exercise generated fixture packing, generated clear replay,
and synthetic client reply frames. Run with:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_openfhe_six_row_comparison.py
```

`assess` consumes its comparison state on the first attempt. It expects the
24,576 finite little-endian binary64 slots in client order (post-attention
RMS and MLP+skip per phase, after any client gain reversal) and applies the
existing terminal RMS, padding and MLP limits. If a future client supplies
three decoded Q20 residual tiles in semantic units, the comparison applies
the existing outward residual enclosure and requires each of the six upper
bounds to be **strictly below** the exact `1/1000` radius. A terminal-only
result cannot pass the full comparison. The clear observer's L2 intervals
and slack concern baseline serialized plaintext arithmetic; they are
separate from the measured-vs-ideal intervals for decoded residuals. The
clear-plan digest identifies that baseline, while the supervisor must bind
the actual arm's arithmetic and session. A frame's numeric assessment does
not establish its origin or authorize publication.

### Supervised offline K4 replay

Preview the layer-0 PRE64 4/1/1 check from the checkout, without opening a
snapshot or building a plan:

```sh
PYTHONPATH=python .venv/bin/python -m pllm benchmark check \
  examples.benchmarks.openfhe_trained_comparison:local_clear_checks \
  --factory --trust-python --dry-run --format json
```

The supervised check needs `PLLM_K4_SNAPSHOT` (absolute revision directory)
and `PLLM_K4_SOURCE_SHA256` (independently authenticated
`descriptor_operand_digest` for the 13 ordered FP32 arrays and fixed metadata).
The [source lock](../../docs/evidence/orthogonal-frontier-qwen25-source-lock.json)
pins the config and shard for independent preparation. Neither file hash is
the operand digest. The check cannot establish its own expected digest.

With `PLLM_K4_SNAPSHOT` set, prepare the pin in a separate supervised
process before replay:

```sh
PLLM_K4_SOURCE_SHA256=$(python -m examples.benchmarks.openfhe_trained_comparison) || exit 1
export PLLM_K4_SOURCE_SHA256
```

This reads the config and shard in chunks of at most 2 MiB, checking
the retained checkpoint pins on the same descriptors used for BF16
extraction. Only the operand pin goes to stdout after successful cleanup.
Run the preview command without `--dry-run` to replay with that pin.

K4 uses the OpenFHE host budget for each command: estimated peak process
RSS plus 25%, possible full file-cache residency, then 1 GiB reserved for
the host. The 1 GiB reserve is also the ongoing availability floor. The
shared FuseFSS defaults (24 GiB launch, 16 GiB ongoing) were fixed floors
independent of K4 geometry.

| Local operation | RSS with margin (bytes) | Cache (bytes) | Launch availability | Measured peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint verification | 824,564,480 | 988,114,208 | 2.69 GiB | 65 MiB |
| Offline clear replay | 1,450,834,250 | 988,114,208 | 3.27 GiB | 648 MiB |
| Serial encrypted comparison | 7,618,593,785 | 4,276,784,775 | 12.08 GiB | 4.99 GiB sampled aggregate |

The first two local Darwin measurements used `/usr/bin/time -l` in separate processes
with `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `OMP_NUM_THREADS`
set to 1. The pinned Qwen2.5-0.5B-Instruct layer-0 replay passed all six
rows and 24,576 slots, with maximum residual L2 upper bound `8.131e-8`
(rounded up), sampled peak RSS 679,034,880 bytes and zero swap or swapout
growth. Peak RSS excludes filesystem cache.

After six residual rows and 24,576 terminal slots pass clear replay, the
split verifies the exact clear wire against the replay digest and rechecks
the operand and independent skip. The offline check drops the 107,290,887-byte
provider plan, keeps the 196,608-byte client fixture with private references,
then consumes the comparison before publishing aggregates. The dry-run
estimate includes the split and 25% margin. No native role runs in this check.

### Serial trained K4 handoff

The serial supervisor prices the fixed geometry before constructing the
generated candidate. It rejects any difference from the sealed estimate
or a planning-only quote before scratch or checkpoint access. For one
parent-released qualification, supply `generated_control` from the supervised
local K4 run on the same serial probe. The parent owns provenance; the runner
checks profile pins, serial execution, six residuals, all terminal phases,
resource policy and clean retirement. The sampled peak must fit the
5,624,561,664-byte RSS basis. Keep the full trained estimate and a single
2,700-second deadline through publication. This does not grant general
admission. The handoff test substitutes a control report and both roles
for a sparse BF16 fixture. It exercises the real checkpoint reader, clear
replay, unlinked provider plan, separate one-use launch pipes, result
assessment and cleanup, including a failed client launch. Measure the
test process's peak RSS on Darwin with:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -l .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  'tests/test_openfhe_trained_comparison.py::test_supervised_k4_serial_handoff[success]'
```

The current serial estimate includes 1 MiB for both launch pipes and
1,024 bytes for the private post-attention gamma at handoff and assessment.
With 25% margin it totals 7,618,595,065 bytes of process RSS. Scratch payload peaks at an
estimated 3,196,592,447 bytes; require 3 GiB free after staging. Neither
the estimate nor the test process peak measures encrypted role high-water.

### Local serial PRE64 result: trained numerical failure

One generated control and one pinned Qwen2.5-0.5B-Instruct layer-0
comparison used the same serial OpenFHE probe, 4/1/1 rows, one evaluator
thread and local transport. The supervisor at `19b36a9e` accepted the
generated control's sampled peak. Both runs checked six residual rows and
24,576 terminal slots. Role times exclude preparation (3.58 s trained);
the 2,700 s deadline covers the full comparison.

| Measurement | Generated | Trained | Limit |
| --- | ---: | ---: | ---: |
| Role elapsed (s) | 1,287.19 | 1,283.10 | — |
| Sampled aggregate RSS (bytes) | 5,617,041,408 | 5,356,634,112 | 8 GiB |
| Maximum residual L2 upper bound | 8.270e-9 | 1.875e-6 | < 0.001 |
| Maximum RMS row relative L2 | 4.122e-8 | **1.372e-5** | ≤ 1e-7 |
| Maximum absolute RMS padding | 3.997e-8 | **5.835e-7** | ≤ 1e-7 |
| Maximum absolute MLP error, all slots | 1.742e-7 | 7.575e-7 | ≤ 5e-5 |

Error maxima rounded up. Both resource monitors reported zero swap and
swapout growth and no cleanup errors. Trained launch had 17,081,466,880
bytes available; sampled availability stayed at or above 12,510,543,872
bytes. Sampled RSS fit even the 6,094,875,028-byte pre-margin estimate.
The 100 ms samples exclude filesystem cache and can miss short peaks.

The trained clear replay passed (maximum RMS row relative L2 `3.567e-8`,
rounded up). Encrypted RMS failed on **all six rows**, with the largest
errors at positions 0, 4 and 5, the first packed column of each phase.
Against clear replay, over 97% of the squared RMS error at each of those
positions was orthogonal to the reference. A scalar gain correction alone
cannot close that gap. RMS padding failed in every phase; MLP padding
passed. Padding RMS in columns 4–31 was 0.95–1.32 times the estimated
injected real-slot decode noise. This comparison does not isolate the
source of active-row error. The trained comparison returned
`comparison_pass=false`; the scoped invocation is spent.

### How much residual error can RMSNorm tolerate?

With the snapshot and independent pin from **Supervised offline K4 replay**:

```sh
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pllm benchmark check \
  examples.benchmarks.openfhe_k4_rms_sensitivity:local_checks \
  --factory --trust-python --format json
```

At each ideal residual midpoint, use the historical decoded residual L2
upper bound `r` as a perturbation size. Evaluate both signs along the row
and along the leading right singular vector of the RMSNorm Jacobian `J`
divided by the baseline output norm. Report the larger relative L2 in each
pair. For an isotropic direction the linearized root mean square response
is `r * ||J||_F / sqrt(width)`, with `J` normalized as above.

| Position | Radial | Leading | Isotropic RMS | Observed encrypted RMSNorm | Linearized L2 budget |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.921e-8 | 3.050e-5 | 1.267e-5 | 1.351e-5 | 6.145e-9 |
| 1 | 7.254e-9 | 1.947e-6 | 8.074e-7 | 8.248e-7 | 6.142e-9 |
| 2 | 1.760e-9 | 8.829e-7 | 3.667e-7 | 4.146e-7 | 6.462e-9 |
| 3 | 4.217e-9 | 1.779e-6 | 7.409e-7 | 8.201e-7 | 6.303e-9 |
| 4 | 4.769e-8 | 2.666e-5 | 1.108e-5 | 1.177e-5 | 6.981e-9 |
| 5 | 1.004e-7 | 3.284e-5 | 1.368e-5 | 1.371e-5 | 5.668e-9 |

Observed error was 1.002–1.131 times the isotropic estimate across all
six rows. The spike at positions 0, 4 and 5 is consistent with their much
larger residual errors. Sensitivity varies little: allocating the full
`1e-7` target to the leading direction gives `1e-7 / ||J||₂` between
`5.67e-9` and `6.98e-9`. This local estimate leaves no allowance for
approximation or terminal noise. The `0.001` residual domain check alone
cannot establish terminal accuracy. The experiment does not recover the
actual error directions, explain padding, or identify which operation
introduced the error.

### Could one bad cached value explain the first-column spikes?

The same offline check reports `cached_first_value`. Assume a fixed error
in token 0's value vector, reused at every position with ideal attention
and output projection. Allow arbitrary projected error vectors `A,B` for
the two heads, including cancellation. At position 0 both weights are one.
If token 0's weights are `(p,q)` at position 1 and `(r,s)` at position `i`,
the resulting errors satisfy

```
E0 = A + B
E1 = p A + q B
Ei = ((p s - q r) E0 + (r - s) E1) / (p - q)
```

The fixed-tail softmax intervals separate `p` and `q` on the pinned
checkpoint. Bound both absolute coefficients over the weight intervals
by `a,b` respectively. With observed L2 bounds `L,U`, the value-only
prediction is at most `P = a U0 + b U1`. Even allowing other errors on
both anchor rows, their maximum norm across rows `0,1,i` must be at
least `max(0, (Li - P) / (1 + a + b))`.

| Position | Value-only upper | Observed lower | Other error lower, max over three rows |
| ---: | ---: | ---: | ---: |
| 2 | 1.057e-7 | 5.690e-8 | 0 |
| 3 | 5.735e-8 | 1.118e-7 | 3.682e-8 |
| 4 | 4.513e-8 | 1.861e-6 | 1.318e-6 |
| 5 | 1.469e-8 | 1.861e-6 | 1.644e-6 |

Positions 4 and 5 exceed the prediction by over 41× and 126×. A single
logical cached-value error cannot explain the spikes. This still allows
errors tied to physical slots, changes during cache updates, attention
arithmetic, and residual decoding. The check uses historical aggregate
norms and does not identify the failing operation.

### Private residual replay

On a new trained serial comparison with all six residuals inside the
radius, `rms_residual_replay` uses the bound post-attention gamma and
the exact RMS oracle on the active decoded Q20 rows. For each position
it reports two L2 distances divided by the ideal RMS row norm:

- `replay_vs_ideal_relative_l2`: error reproduced from the decoded residual.
- `decoded_vs_replay_relative_l2`: discrepancy between the decoded RMS
  terminal and that replay.

The two magnitudes do not add: the error vectors can cancel. The residual
decode introduces noise of its own, so the second distance does not isolate
encrypted RMS arithmetic. `first_column_residual_error_cosines` compares
decoded-minus-ideal residual directions for positions (0,4), (0,5), (4,5)
in that order; a zero vector gives `null`. Similar directions suggest a
shared error across phases. No slots leave assessment. The original RMS,
MLP, padding and residual checks determine `comparison_pass`. Historical
aggregate reports lack the vectors needed to reconstruct this diagnostic.

### Local serial PRE64: rescale order and residual replay

Two further generated/trained pairs used the same geometry and limits as
the serial comparison above. The first rotated the raw attention output
before rescaling each projection input. The second also kept the value sum
at product scale through SSA143: rescaling at SSA136 multiplies the rounding
error by 128 over the next seven doublings.

| Schedule | Input | Role seconds | Sampled RSS (bytes) | Max residual L2 upper | Max RMS relative L2 | Max RMS padding | Max MLP error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rotate first | Generated | 1304.28 | 5,329,141,760 | 8.272e-9 | 3.774e-8 | 3.373e-8 | 1.289e-7 |
| Rotate first | Trained | 1300.38 | 5,404,344,320 | 1.284e-7 | **8.338e-7** | **6.854e-7** | 1.192e-7 |
| Both delays | Generated | 1315.92 | 5,524,717,568 | 7.671e-9 | 3.475e-8 | 4.504e-8 | 7.535e-8 |
| Both delays | Trained | 1319.56 | 5,474,516,992 | 1.042e-7 | **5.591e-7** | **2.333e-7** | 9.177e-8 |

Error maxima rounded up. Both generated controls passed. Both trained
comparisons failed all six RMS rows and padding in all three phases.
All four monitors reported zero swap and swapout growth and clean retirement.
These are single observations with fresh key material, not paired noise draws.

With both delays, decoded residual replay reproduced the direction of
the RMS errors at positions 4 and 5 (cosines 0.991 and 0.993, from the
three relative distances by the cosine rule). The unexplained distances
were 7.44e-8 and 6.70e-8 there, but 1.08e-7 to 1.24e-7 on prefill.
Improving the input to RMSNorm alone therefore gives no evidence of
passing prefill or padding. The replay covers active rows only.

#### How much error reduction would suffice?

Run `replay_budget(report, replay_divisor=8, remainder_divisor=4)` from
`examples.benchmarks.openfhe_k4_rms_sensitivity` on the trained comparison
JSON. It needs only the reported distances and padding maxima.

Let A be replay minus ideal and B be decoded minus replay, both divided
by the ideal row norm. The three reported distances give their dot product
via `2 A·B = ||A+B||² - ||A||² - ||B||²`. Holding B fixed and choosing
the best `0 ≤ s ≤ 1` separately for each row, the minimum `||sA+B||`
on the both-delays run was **1.131, 1.220, 1.038, 1.043, 0.740, 0.670**
times tolerance, in token order (nearest 0.001). All four prefill rows
still miss. This rules out simply shrinking A along its observed direction
with B fixed; a new schedule can change both vectors.

Without relying on cancellation, shrinking A eightfold and B fourfold
would give `max_rows(||A||/8 + ||B||/4) < 8.876e-8` on that run. RMS
padding independently needs a 2.333× reduction (rounded up). For the
rotate-first run the same active-row estimate is 1.836e-7; divisors 16
and 8 give <9.179e-8, with padding needing 6.854×. These are hypothetical
targets, not measured improvements or a change to the comparison gates.

### Local generated projection and post-RMS precision screen

With static 64-bit, serial, unreduced-noise OpenFHE 1.6.1 on macOS:

```sh
cmake -S benchmarks/native/openfhe_refresh -B target/k4-precision-local \
  -DOpenFHE_DIR="$PWD/target/openfhe-v1.6.1/install/lib/OpenFHE" \
  -DCMAKE_BUILD_TYPE=Release -DPLLM_OPENFHE_Q54_CHECKS=ON
cmake --build target/k4-precision-local --target q54-precision --parallel 1
PYTHONPATH=python:. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pllm benchmark check \
  examples.benchmarks.openfhe_q54_precision:checks --trust-python \
  --bin-dir target/k4-precision-local --format json
```

Each arm generates independent keys for the same public 4/1/1 fixture.
Two encrypted 64-feature heads multiplied by one stand in for raw Q22
attention outputs. The shared K4 projection rotates before rescaling,
accumulates both heads, then adds the encrypted fourfold skip at Q20.
The screen covers projection and post-RMS, excluding upstream attention
noise, trained weights, MLP and role transport. Check `rms_screen_pass`
in each result: successful command execution alone says nothing about
accuracy. Each of six RMS relative L2 errors and all three inactive-slot
absolute maxima must be at most `1e-7`.

`direct42` uses the original tail rotations. `composed42` replaces each
64 and 512 shift with two 32 and 256 shifts respectively. `composed48`
uses the same rotations with 48-bit scaling and three HYBRID digits.
`compact48` also replaces 2048 with eight 256 shifts. All arms keep
the same 121 logical RMS records and expand rotations during execution.
All use 54 Q towers, ring dimension 131072 and `HEStd_128_classic`.
The 48-bit basis has 69 QP limbs versus 74 at 42 bits. Evaluation key
coefficient payload is `2 × digits × QP limbs × 131072 × 8` bytes per key:
414 versus 296 MiB. This screen uses three keys for the compact tail,
four composed and six direct. Extending `composed48` to every stage would reduce
peak resident key count from seven to five (2,070 versus 2,072 MiB),
but increase the full key spool from 9 × 296 to 7 × 414 MiB. These are
payload estimates only; full-route memory and scratch admission remain open.

Local measurements, maxima over six active rows and three padding regions:

| Arm | RMS relative L2 | Padding max abs | Screen |
| --- | ---: | ---: | --- |
| `direct42` | 8.68e-7 | 7.53e-7 | fail |
| `composed42` | 8.86e-7 | 7.38e-7 | fail |
| `composed48` | 2.39e-8 | 1.24e-8 | pass |
| `composed48` fresh keys (`--only composed48`) | 2.47e-8 | 1.19e-8 | pass |
| `compact48` (`--only compact48`) | 2.35e-8 | 9.96e-9 | pass |

Across both `composed48` runs, worst replay-versus-ideal and decoded-versus-replay
relative L2 were 2.12e-8 and 2.34e-8 respectively. The three-arm run peaked
at 3.07 GiB sampled aggregate RSS and the repeat at 2.92 GiB. Both recorded
zero swap-used and swapout growth.

### Local compact48 full-path estimate

`examples.benchmarks.openfhe_fixed_upstream.compact48_k4_estimate()`
prices the pinned generated K4 plan with rotation keys −32, 1, 4, 32,
256 and one relinearization key. Norm, QKV, repack, attention and MLP
need 4/2/4/4/3 resident keys. Retaining shared keys between stages and
phases gives 9/6/6 imports. Repacking must also compose its 2048 shift.
The estimate charges an extra ciphertext during rotation chains in
input RMS, repack, attention and post-RMS.

| Estimated resource | Bytes |
| --- | ---: |
| Key spool (6 × 414 MiB) | 2,604,662,784 |
| Conservative scratch including plan, fixture and live ciphertexts | 3,007,947,069 |
| Peak memory including margin | 7,809,959,020 |
| Available memory required at launch | 9,385,903,339 |

A seventh key would exceed 3 GiB scratch. The six-key estimate leaves
213,278,403 bytes for disk overhead. It does not qualify native key-switch
scratch, allocator peaks, 48-bit rounding or full encrypted accuracy.

### Local generated compact48 comparison

Follow the [serial generated K4 recipe](../../benchmarks/native/openfhe_refresh/q54_value_bound.md#generated-k4-pre64-local-comparison)
with the same `PLLM_OPENFHE_Q54_K4_PRE64` adapter and `generated-q54-k4-pre64`
probe feature. Select compact48 at both steps:

1. Write `generated_k4_sealed_continuation(compact48=True)[0]` to a fresh
   read-only provider plan. The client fixture is shared with PRE64, but
   the sealed context and ordered rotation basis change the provider digest.
2. Call `_run_generated_q54_delayed_comparison(probe, plan, scratch,
   timeout=2700, k4=True, compact48=True)` with one evaluator thread and
   empty private scratch. Both roles use `--generated-q54-k4-compact48-v1`.

Check `admission_estimate.compact48`, `comparison_pass` and `resource_policy`
in the supervised report. Inspect all three prefixes (4/5/6), covering six
residual rows and 24,576 terminal slots. The compact48 control uses the
original numerical gates and is distinct from the trained PRE64 prerequisite.

One local serial run passed all six residuals, RMS, MLP and padding checks.
The largest residual L2 upper bound was `1.571e-10` (rounded up), below
`0.001`. Maxima by prefix:

| Prefix | Rows | RMS relative L2 | MLP absolute error, all slots | Inactive magnitude |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 9.003e-9 | 3.321e-8 | 6.135e-10 |
| 5 | 1 | 3.743e-9 | 2.558e-8 | 3.942e-10 |
| 6 | 1 | 5.473e-9 | 3.553e-8 | 3.986e-10 |

Preparation took 2.519 s; roles and assessment took 1,424.185 s.
At 100 ms sampling, aggregate RSS peaked at 4,823,875,584 bytes (4.49 GiB)
against the 8 GiB limit. Minimum available memory was 10.59 GiB. Swap use
and swapout counters showed zero growth. Both roles exited successfully,
scratch was empty and the supervisor recorded no cleanup errors. The
sampled peak does not bound inter-sample allocations or measure disk usage.

### Remaining integration and release gates

- Bind the delayed RMS route and the comparator to the same frozen source,
  phase and arithmetic identities, with one request per arm and fresh
  session/key material. Qualify the trained native entry with both roles:
  each receives a private record binding the verified operand digest, provider
  plan, client fixture and fresh launch nonce. Do not substitute generated
  bytes or clear midpoints for native residuals.
- Generated Mode 8 now decodes six terminal records and three private
  Q20 residuals. A trained route must preserve the nine-frame reply's
  phase, tower, scale and semantic-unit checks. Price
  any added ciphertext owner, scratch/spool, transport and assessment
  workspace; never publish raw slots. Reuse plan pin checks, bounded pipe
  EOF, zero exit from both roles, group/FD/scratch retirement and final
  resource publication and finish barriers before releasing a report.
- Validate the encrypted trained estimate, including one evaluator thread, actual route
  overlap, comparison buffers, 32 MiB staging, 25% margin, the 988,114,208 B
  checkpoint/cache charge, staged provider plan, ciphertext spools and
  full key-spool cache. The existing 3 GiB scratch floor is a minimum.
   Enforce the exact 12,969,121,664-byte local launch estimate, 1 GiB
  ongoing availability, 8 GiB sampled aggregate RSS, normal pressure
  and zero swap growth at 100 ms on Darwin. Keep one absolute deadline for
  work, with bounded retirement and publication. Verify actual capacity and
  successful custody on the exact generated route before proposing trained
  execution.
- CPU checks do not spend or satisfy either encrypted execution gate. Trained HE access
  stays held until the exact generated route passes supervised qualification
  and the parent separately releases one scoped trained invocation.
