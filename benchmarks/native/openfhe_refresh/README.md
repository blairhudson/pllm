# OpenFHE CKKS qualification probe

Standalone Rust experiment with a private C++ adapter for OpenFHE v1.6.1.
Run from the PLLM repository root. This build is outside the normal Cargo
workspace and Python wheel.

## Install serial OpenFHE once

```sh
set -e
work="$PWD/target/openfhe-v1.6.1"
mkdir -p "$work"
git clone --depth 1 --branch v1.6.1 --single-branch \
  https://github.com/openfheorg/openfhe-development.git "$work/source"
test "$(git -C "$work/source" rev-parse HEAD)" = b59e1f291965f14fbee5172cd83a20f5b856204f
git -C "$work/source" submodule update --init third-party/cereal

uv tool run --from cmake==3.31.10 cmake -S "$work/source" -B "$work/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/install" \
  -DBUILD_STATIC=ON -DBUILD_SHARED=OFF -DBUILD_UNITTESTS=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=OFF \
  -DWITH_NUMA_INTERLEAVE=OFF
uv tool run --from cmake==3.31.10 cmake --build "$work/build" --parallel 1
uv tool run --from cmake==3.31.10 cmake --install "$work/build"
```

## Build the serial probe

Reuse the OpenFHE install. For a reproducible experiment, build from a clean
checkout at the intended commit and keep the sources unchanged during the
build. Run one native build at a time with visible output. The offline
commands assume CMake and Cargo dependencies are already cached.

```sh
set -e
install="${OPENFHE_INSTALL:-$PWD/target/openfhe-v1.6.1/install}"
src="$PWD/benchmarks/native/openfhe_refresh"
mkdir -p target
run="$(mktemp -d "$PWD/target/openfhe-probe.XXXXXXXX")"
unset PLLM_OPENFHE_OPENMP_LIBRARY CXXFLAGS RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

uv tool run --offline --from cmake==3.31.10 cmake -S "$src" -B "$run/adapter" \
  -DCMAKE_BUILD_TYPE=Release -DOpenFHE_DIR="$install/lib/OpenFHE"
uv tool run --offline --from cmake==3.31.10 cmake --build "$run/adapter" --parallel 1
PLLM_OPENFHE_PROBE_LIBDIR="$run/adapter" PLLM_OPENFHE_LIBDIR="$install/lib" \
  CARGO_TARGET_DIR="$run/cargo" rustup run 1.85.1 cargo build --offline --locked \
  --release -j 1 --manifest-path "$src/Cargo.toml"
probe="$run/cargo/release/pllm-openfhe-refresh-probe"
```

Use the runner's normal build timeout (600 seconds per stage for local
validation). A failed command stops the build; fix the error and rerun with
a fresh output directory. For a benchmark, record the source commit,
OpenFHE version/profile, and probe path; apply that experiment's identity,
resource, and result checks when running it. Keep build outputs under
`target/`. When done with the probe, clean its Cargo output with
`cargo clean --target-dir "$run/cargo"`.

## Run probe commands

Run the checks relevant to your change using the binary built above:

```sh
"$probe" ingress
"$probe" profile
/usr/bin/time -l "$probe" refresh-plan
/usr/bin/time -l "$probe" refresh-public-setup
/usr/bin/time -l "$probe" refresh-keygen-setup
"$probe" profile --precision
"$probe" refresh-plan --precision
"$probe" refresh-smoke --precision
```

For a thread-count comparison, build a separate OpenFHE Release profile
with `-DWITH_OPENMP=ON` and configure the C++ adapter against that install
using the same OpenMP-capable compiler. Link the matching runtime by passing
its absolute library path as `PLLM_OPENFHE_OPENMP_LIBRARY` to Cargo. Keep
the adapter build, OpenFHE install, and Cargo output directories separate
from the serial build. Run the same probe binary with `OMP_NUM_THREADS=1`
and `OMP_NUM_THREADS=4`, `OMP_DYNAMIC=FALSE`, and `OMP_WAIT_POLICY=PASSIVE`.
The evaluator prints its OpenFHE thread limit to stderr. The checkpoint,
oracle, and resource policy are independent of this setting.

### Generated Q54 delayed attention (private Mode 8)

The generated six-row encrypted comparison passed
[locally](q54_value_bound.md#generated-mode-8-local-encrypted-comparison)
on `b3699a94` and [under simulated WAN limits](q54_value_bound.md#generated-mode-8-simulated-wan)
on `a9b474ab`. Both require the two build opt-ins and supervised Python
entry point. The default probe does not enable this experiment.

### Q54 evaluator-local custody seam

`Q54CiphertextCustody` reuses the evaluation-key spool's unlinked scratch
opener, digest machinery, and canonical RNS codec. It takes the fixed Q54
R20 residual before its sole owner moves into tail RMS, or K43 and V24 in
that order before both owners retire after attention. Restore requires all
tracked original owners to expire. Exact record digests stay in evaluator
memory, bound to the admitted plan, key epoch, phase, active rows, group,
source and target prefixes, role, basis, exact scale, and length. A take
burns the slot, verifies every record and file EOF, then rehashes during
decode; a pair stays private until both records validate and the file closes.

See the [generated custody checks](q54_custody_test.md) for the original
schedule. Mode 8 accumulates raw degree-two K44 and V25 across appends.
For each prefix it checks and rounds independent copies once, K then V,
giving attention K43 and V24. Only nonfinal prefixes seal the raw pair
(138 MiB + 16 bytes); both originals retire before attention. Each reply
includes the residual. The 430-tower attention limit applies to the packed-plan
parser's inventory only.

### Generated 4/1/1 private reply control (native validation pending)

`examples.benchmarks.openfhe_post_mlp_gain --arm mixed-pre` is a separate
42-bit, 16× generated tail arm. It binds a distinct fixture and three-phase
plan to a fresh admission and one key epoch. The `(prefix, active rows)`
schedule is `(4, 4), (5, 1), (6, 1)`. The prefix labels describe the fixture;
this tail has no KV state or attention continuity.

`--arm mixed-pre64` uses the same fixture and private-reply schedule with a
separately bound 64× plan (selector 5, 120 RMS records per phase). Run the CPU
oracle with `--mixed-clear --arm mixed-pre64`; `--mixed-clear` defaults to 16×.
The 64× plan models 193 live towers per phase against a 195-tower phase cap,
with zero prior reply ciphertext towers. The 207-tower comparison cap assumes
one retained 12-tower reply pair. The modeled payload, peak memory and launch
floor for 64× are 16,951,728, 5,362,394,200 and 9,219,061,234 bytes.

Mixed terminal refusals emit a fixed `mixed_terminal_refused` line on stderr
and no result on stdout. Supervisors may match a complete line against
`MIXED_REFUSAL_ALLOWLIST` only after a nonzero exit, verified child retirement
and scratch cleanup. The line identifies the clear/encrypted check, phase,
and first failed criterion.

The evaluator writes each 10/2-tower pair to an unlinked scratch file and
releases both ciphertexts before the next phase. It checks request EOF,
retires keys, verifies the spool, streams the records, checks spool close,
and then sends one count/root commit. The client sends its entire request
before reading replies. It verifies all six records, commit, and clean pipe EOF
before decrypting. A trailing byte or final read error after a valid commit
prevents all decoding. The inherited local pipe provides peer custody; the
transcript digest binds records and detects corruption.

Run the offline private-reply faults via `check_generated_q54_reply_retirement`
in the [standalone parser](q54_custody_test.md#standalone-parser-fixtureq54-parser).
For the local role check, use the serial probe from the same reviewed commit:

```sh
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = "$REVIEWED_PROBE_SHA256"
TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  /usr/bin/timeout 300 "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_mlp_gain \
  --openfhe-probe "$probe" --arm mixed-pre
TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PLLM_OPENFHE_COMPOSED_GAIN_PROBE="$probe" "$PYTHON_BIN" -m pytest -q \
  'tests/test_openfhe_post_mlp_gain.py::test_composed_native_refuses_reencrypted_skip[mixed-pre]'
```

Qualify `mixed-pre64` separately with a fresh pinned build, the linked
private-reply control, the exact replay node ending in `[mixed-pre64]`, and
four predeclared independent draws without replacement. Each draw checks all
24,576 slots: RMS row relative L2 and both padding maxima ≤ 1e-7, and MLP
all-slot maximum error ≤ 5e-5.

Record three terminal-pair retirements, key retirement before commit, role
exits, phase times, sampled aggregate RSS, available memory, pressure and
swap growth through final publication. The 24,576-slot oracle checks active
RMS rows, inactive RMS/MLP padding, and maximum MLP error. The modeled
evaluator peak is 193 live towers in each phase with no carried reply
ciphertexts. Prior and final reply spool sizes are 48 MiB + 32 B and
72 MiB + 48 B, alongside six 296 MiB key records. These sizes and the
5,362,394,020-byte memory quote are estimates, not RSS measurements.

### Generated 42-bit post-RMSNorm and MLP control (native run pending)

Use the [standard serial build](#build-the-serial-probe) at the intended
commit. Set `PYTHON_BIN` to the absolute path to the existing
`.venv/bin/python`. Keep the experiment checkout first on the Python import
path and exclude ignored binaries in its import roots.

Pre-build pins observed on Darwin arm64 (SHA-256):

| Input | Pin |
| --- | --- |
| CPython 3.13.15 resolved executable (`~/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/bin/python3.13`) | `7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d` |
| `.venv/pyvenv.cfg` | `7679d7a918c6bd2fa0996c5356807a39aab3a41f81fdb8c91b91f549130c7545` |
| Frozen `python/pllm/runtime/host_swap.py` | `9126fa048ebace61bf1816eae57a9da083c9dcf7e0b1fce74eb28d4ca38804ce` |
| Frozen `python/pllm/runtime/benchmark_resources.py` | `e3b598a406d81430273b3a7e0793671379e824874c193faa338e1f067a07b82e` |
| Installed `psutil/_psutil_osx.abi3.so` (psutil 7.2.2) | `ff4568b9187ca7b37c5134aaf614ffb061e7fedccebd84158343afb05991b8e2` |
| `lib/OpenFHE/OpenFHEConfig.cmake` (static, 64-bit, OpenMP off) | `c60612856acd2a1192e9ca7da69fc39564213024e774109529b84f4dab44482e` |
| `lib/libOPENFHEpke_static.a` | `2b2907f3353b574e3ee34f3bb6345dcd05be23100919fbf0745a4201b0a1f75d` |
| `lib/libOPENFHEcore_static.a` | `fa03ad534192711b791ecb8d850354c95782b6797d585f87f3e133fae3fc15ce` |
| `lib/libOPENFHEbinfhe_static.a` | `f721d786aec236cffbf7bf1a6f1954c86ac95d2e5c36eca8bd306d9fb27d30f3` |

The serial install's checkout identifies tag `v1.6.1`, commit
`b59e1f291965f14fbee5172cd83a20f5b856204f`, tree
`d377bab0e2062ff8eba59967b2e7e17a1d3441c1`. Before executing the control,
compare the hashes above with `shasum -a 256`, and verify actual module paths
with the same environment as the control. `host_swap` and
`benchmark_resources` must resolve to the frozen checkout; `psutil` and
`psutil._psutil_osx` to the pinned interpreter's venv. This control imports no
PLLM native extension. The freshly linked probe and adapter have no reviewed
hash yet. Record those after the authorized build, confirm only expected
system dylibs with `otool -L`, and bind the exact executable digest before
launch; an older linked probe cannot substitute.

After artifact binding, run:

```sh
unset PLLM_OPENFHE_TEST_SUBSTITUTE_POST_MLP_REPLAY
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = "$REVIEWED_PROBE_SHA256"
TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  /usr/bin/timeout 300 "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_mlp_42 \
  --openfhe-probe "$probe"
```

For the separately authorized negative native checks, use the same environment
and pinned executable with `PLLM_OPENFHE_POST_MLP_PROBE="$probe"`:
`"$PYTHON_BIN" -m pytest -q tests/test_openfhe_post_mlp_42.py -k native`.
The replay fault injects a new encryption of the same phase-two plaintext
using the same key and level. The test requires the specific replay mismatch
after phase one completes, and empty process stdout.

The two roles run under a 285-second operation deadline. The 8 GiB sampled
RSS cap, zero swap growth, normal pressure, 9,219,061,234 B launch headroom,
and 1 GiB ongoing reserve apply. Retire both roles before releasing the slot,
including on faults. The command emits success JSON only after resource
and output checks and role retirement.

Inputs are generated residuals at 20 towers. No checkpoint, earlier layer,
or bootstrap runs. Four rows approach the `[1/128, 5/32]` endpoints from the
inside (within `1e-15` at the closest rows); four cover retained repeated-token
extrema and the assumed upstream margin. The client encloses each real row
energy by outward-rounded squares and pairwise sums, refusing if the full
interval is not inside the domain, before context setup or key generation.
The evaluator sees
ciphertexts and public fixture weights; only the local client decrypts the RMS
and MLP terminal outputs. All slots are checked, including padding:
RMS relative row L2 and absolute padding error ≤ `1e-7`, MLP absolute
error ≤ `5e-5`. Native validation also checks the CKKS levels and scales.
Darwin arm64, NumPy 2.5.3, single-thread generated input SHA-256:
`5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f`.
Packed plan SHA-256:
`b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb`.
Both match the pre-binding control byte-for-byte; the oracle arrays and
20→10→9→4→3→2 tower schedule also match.

The original custody path failed the same 195-tower ceiling: retaining the
skip operand while RMS runs yields 213 towers, or 225 including phase one's
12 held towers. The corrected path sends the exact 20-tower ciphertext twice
from the same client object through the existing bounded private pipe. The
first deserialization has a single evaluator owner and retires after its
last RMS use; the second is read only for the unchanged terminal
`EvalAdd(delta, skip)`. The wire writes the same nominal scale and canonical
RNS coefficients and restores the same level, tag, and noise degree on both
reads. The evaluator hashes every wire byte as it decodes the exact frame
length. The BLAKE2b-256 digest binds phase index, key epoch, ring/basis and
frame length; the first digest stays immutable until the second canonical
frame matches, before `EvalAdd`. This is equality binding within the
inherited pipe's custody, which authenticates the sending role. No frame
bodies or second evaluator ciphertext owner are retained by the binding.
No CKKS operation, encryption, rescale or plaintext computation was added
to recover the skip. This adds 83,886,096 local wire bytes across two
phases and reserves 40 MiB for the client-held ciphertext during evaluation.

The corrected static RMS path prices 114/128 records and 193/195 live
towers; held phase-one outputs bring phase two to 205/207 towers. The
isolated aggregate estimate is 5,286,486,325 B (4.92 GiB) with margin,
including a 16 KiB pre-margin allowance for the streaming binding;
6.96 GiB is the earlier provisional **composed** comparison. Neither is
measured RSS for this control. The opt-in native row-boundary regression in
`tests/test_openfhe_post_mlp_42.py` still needs the exact linked probe.
Mixed-token energy, native upstream error, and the composed 42-bit profile
remain uncertified.

### Generated 42-bit CKKS identity floors

Use the [standard serial build](#build-the-serial-probe) at the intended
commit. Set `PYTHON_BIN` to the absolute `.venv/bin/python` entry point.
On Darwin, compile and run the header-only pipe watchdog to check nominal
handoff and a post-ACK stall. It does not need OpenFHE or Cargo.

```sh
set -e
timeout 30 xcrun clang++ -std=c++17 -Wall -Wextra -Werror \
  "$src/pipe_admission_test.cpp" -o "$run/pipe-admission-test"
timeout 10 "$run/pipe-admission-test"
```

For the encrypted diagnostic, check `otool -L "$probe"` for system
dylibs only and record its SHA-256. Keep that executable fixed for the run.

```sh
TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  "$PYTHON_BIN" -Bs -m examples.benchmarks.openfhe_identity_floor_42 \
  --openfhe-probe "$probe"
```

The benchmark supervises both roles through retirement with its existing
285-second workload budget, 9,219,061,234-byte launch floor, 1 GiB ongoing
reserve, 8 GiB sampled aggregate cap, normal pressure, and zero swap growth.
The retained `044f1d80` composed diagnostic is a separate result.

Each of two replicates runs both generated fixture phases in separate local
client/evaluator process pairs with fresh keys. The evaluator echoes exact
ciphertexts on inherited pipes. The client encrypts the residual at 20
towers and an independently computed clear RMS result at 10 towers using
the composed profile's degree-one scale at each level. Only the client uses
OpenFHE's standard REAL decode. Native stderr records exact state, role
timing, and role peak RSS. The JSON report keeps per-row errors and padding
statistics for each arm and replicate and records the shared resource
measurements under the 8 GiB aggregate cap and zero-swap policy.

The residual arm estimates the entry encode/encrypt/decode floor; the RMS
arm estimates the corresponding terminal-level floor for a fresh encryption.
The clear RMS sensitivity check projects the decoded residual error through
the clear formula. Compare these scales with the composed-run errors to see
whether identity noise alone is comparable. Fresh encryption does not
reproduce the composed ciphertext's accumulated noise, so these floors
cannot be subtracted from the composed error or used to qualify it. The
identity command runs no packed operations and has no checkpoint input.

### Other probe commands

- `ingress` runs a small, same-process HYBRID rotate/square control. The
  imported keys reproduce the ciphertext coefficients, level and scale of
  the original keys; Rust checks all eight terminal plaintext slots. The
  same one-index generation path produces a conjugation key that matches
  direct conjugation on all eight complex slots after import. The codec
  reads locally sized coefficient records in 4 KiB blocks and rejects
  short, trailing and out-of-range records. The caller owns authenticated
  context and record-role binding; this smoke test does not exercise separate
  processes or provide a whole-import memory bound.
- `profile` generates the public Qwen-size context, checks the
  cyclotomic order of each returned root, and prints the ordered Q/P basis.
  It does not generate keys, precompute bootstrap transforms, or encrypt
  anything. See the [qualification notes](../../../paper/methods/rust-he-backend-qualification.md)
  for the lifetime admission and oracle requirements before refresh.
- `refresh-plan` uses the public bootstrap planner with precompute disabled.
  It checks that no evaluation keys were generated, matches all 18 planned
  automorphism indices to the Rust rotation schedule, and reports a
  coefficient floor for the keys, transforms, and NTT arrays, plus the
  retained transform slots and complex FFT cache for public setup.
- `refresh-public-setup` builds the pinned public context and the actual
  4096-slot bootstrap transform tables, with both evaluation-key registries
  empty before and after precomputation. Run separately to measure setup RSS;
  it uses about 2.30 GiB on the recorded Apple Silicon host. It does not
  allocate keys, encrypt, or run refresh.
- `refresh-keygen-setup` generates the same 18 automorphism keys and one
  relinearization key and serializes each to `/dev/null` before generating
  the next. It keeps the client registry empty and builds no bootstrap
  transform tables. It measures client-side setup, without evaluator import
  or refresh.
- `refresh-key-stream-v1` and `refresh-key-import-v1` measure setup on two
  local processes. The client sends one record at a time over a trusted pipe.
  The evaluator builds the public tables, then retains the complete key set
  in memory until it has validated the end of the stream. It has no secret
  key and runs no encrypted operations. The pipe's fixed order binds the
  records for this setup measurement only.
- `refresh-smoke` is an arithmetic control at ring degree 4096, without a
  security claim. It starts with two towers, refreshes, squares and rescales,
  then decrypts once. Rust checks all 256 real slots, including 32 zeros.
  The baseline 40-bit profile failed this control. `--precision` selects
  the 57-bit `FLEXIBLEAUTO` profile, which passed and left four towers.
  At Qwen size `profile --precision` passes OpenFHE's standard parameter
  check; setup commands with `--precision` measure this profile's separate
  memory cost without running refresh.
- `residual-add-v1` is used by the shared SEAL/OpenFHE experiment. Both
  adapters encrypt an independently computed dense projection fixture and
  the original residual. They consume one projection level, downswitch the
  residual, add at the matched scale, and decrypt only the sum. One session
  per adapter handles both generated phases with its own keys. OpenFHE's
  adapter is in-process inside its local Rust probe; this command does not
  exercise remote key custody, full attention, or refresh.

Run the two-process setup measurement with pipeline failure reporting enabled
(`set -o pipefail` in Bash or Zsh):

```sh
probe="$work/cargo/release/pllm-openfhe-refresh-probe"
/usr/bin/time -l "$probe" refresh-key-stream-v1 2> "$work/client-time.txt" |
  /usr/bin/time -l "$probe" refresh-key-import-v1 2> "$work/evaluator-time.txt"
```

For the precision arm, append `--precision` to both commands and use
separate timing files. The arms have different key bases.

### Encrypted refresh conformance

The local two-role probe streams evaluation keys and fixed-size ciphertexts
over private inherited pipes. It adds each packed projection and residual
at the two-tower entry level, refreshes, squares and rescales. The client
owns the secret key and decrypts only the two terminal ciphertexts.
Reduced-ring arithmetic covers this process path:

```sh
PLLM_OPENFHE_PROBE="$probe" uv run pytest -q tests/test_ckks_backend.py
```

Run the full-size probe natively on macOS or Linux. On macOS the driver
requires 9 GiB estimated available at launch for the residual-only probe.
Packed attention instead quotes 6 GiB (rounded up from measured role-tree
RSS), three fixture copies and two plan copies, adds a 25% margin and then
1 GiB of host headroom. Both paths sample the driver and both roles every
50 ms and reject aggregate RSS above 8 GiB, less than 1 GiB ongoing
headroom, memory pressure, or swap growth. This is a sampled guard,
not a hard allocator cap. On Linux the driver uses 9 GiB of available RAM
and hard `RLIMIT_AS` limits (1 GiB client, 7 GiB evaluator), checks finite
cgroup v2 headroom, and rejects swapout growth. Both paths require both
roles to exit successfully. Run the shared Qwen prefill/decode oracle:

```sh
uv run python -m examples.benchmarks.qwen_ckks_backend_residual \
  --backend openfhe-refresh --openfhe-probe "$probe"
```

This explicitly selects the conformance candidate; shallow comparisons and
the shared CKKS schedule do not select it. Full-size runs use two bootstrap
iterations with six correction bits. They enter with two towers and return
three after the encrypted square and rescale. The reduced-ring control uses
one bootstrap iteration and returns four towers.

Select `--backend openfhe-projected-refresh` to encrypt the unprojected
generated context and execute the public O tile in the evaluator before the
same residual and refresh path. Both CKKS adapters use the shared projection
rotation and masked diagonals. OpenFHE rotates and multiplies at three
towers, then rescales the sum to two towers. Nonzero unused context lanes
check that the O tile clears both inactive rows and off-diagonal slots.
The feature-stride rotation already has a key in the admitted refresh
plan. The evaluator reports setup (tables and streamed key import) and
prefill/decode arithmetic times on stderr; the benchmark reports the
same all-slot oracle and RSS checks.

Select `--backend openfhe-attention-refresh` to start with encrypted packed
Q, K, V, and residual inputs. The benchmark records the same public attention
and O-tile recipe executed by SEAL. The standalone OpenFHE evaluator checks
the plan's operation count, live ciphertext count, levels, and rotations
before acknowledging it and importing any evaluation keys. The existing
refresh key set supplies all required rotations. Each prefill/decode phase
adds its encrypted residual at two towers, refreshes, and squares/rescales;
only the client decrypts the final ciphertexts. `--backend openfhe-nexus-refresh`
uses the shared NEXUS repeated-squaring recipe instead of the THOR polynomial.
Both send the complete packed prefix on decode.

`--backend openfhe-resident-refresh` uses the CacheMir-style resident variant
of the polynomial recipe. Prefill also sends an encrypted anchor. The evaluator
retains the encrypted K/V and negated anchor in the original OpenFHE context
across the prefill refresh. Decode sends only the new logical K/V row, padded
into fixed-size ciphertexts, and merges it with the retained state. This
reduces neither the number nor the byte size of decode ciphertexts. The
evaluator logs phase ciphertext bytes separately from setup and public plans.
Add `--compare-full-prefix` to run both polynomial arms with fresh keys, check
each against the dense oracle, and compare the decrypted outputs slot by slot.
Add `--two-decodes` to evaluate four prefill tokens and two successive decode
rows in one evaluator session. Both prior rows and the newly appended row
contribute to the second decode. With `--compare-full-prefix`, a third arm
zeroes the first append's K/V and must differ from the full-prefix oracle on
the second decode. The client receives terminal results only after all
three steps; this fixture supplies decode inputs in advance.

To stage a trained Qwen2.5-0.5B layer-0 head from a local single-file
Safetensors snapshot, add `--checkpoint "$snapshot"` to the resident
command without `--compare-full-prefix`. Checkpoint staging is admitted
separately before tensor reads: charge the full backing file plus 128 MiB
for the driver and staging work, add the same 25% margin, then 1 GiB host
headroom. Read only the embedding rows, RMSNorm weight, one Q/K/V head,
and one O tile needed by the fixture. Staging ends before key setup.
The probe uses float32 Q/K/V and RoPE and two trained O diagonals; it is
a preplanned head slice with client-only terminal decryption.

To run the full layer-0 attention block on the same checkpoint:

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.qwen_ckks_attention_block \
  --openfhe-probe "$probe" --checkpoint "$snapshot"
```

One session runs 14 query heads and two resident K/V heads across four prefill
tokens and two decode steps. A bounded baby-step/giant-step diagonal projection
mixes all heads into seven encrypted tiles covering 896 output channels. Each
tile adds its encrypted residual, refreshes, and branches into the signed
output and a square/rescale control. The client opens only terminal outputs.
The driver checks them only after both roles exit successfully. The oracle
uses exact causal softmax and dense matrix multiplication and compares both
outputs, including padding. `--two-head-control` runs a 128-channel submatrix.

Add `--evaluator-centered` to derive each active row's mean under encryption
and use staged normalization to limit the exponential range. This profile
uses 25 Q/K towers and six V towers; the packed plan admits at most 144
operations and 240 live RNS towers before key setup. It sends no score
shifts or K anchors. The default comparison uses client-computed encrypted
row-max shifts and a prefill K anchor.

Both profiles stage float32 Q/K/V and RoPE on the client. The evaluator
receives the public projection diagonals and packed arithmetic plan in
clear. The benchmark independently checks the numeric range of its fixed
fixture; the evaluator does not prove that arbitrary inputs stay in range.
Inputs and both decode tokens are fixed in advance. The experiment does not
run QKV projection or RMSNorm under encryption, evaluate the MLP, or
generate tokens.

Qualify encrypted input RMSNorm, dense QKV, and RoPE separately:

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.qwen_ckks_qkv \
  --openfhe-probe "$probe" --checkpoint "$snapshot"
```

The probe encrypts six checkpoint embedding rows in three phases (4+1+1).
It folds public RoPE into Q/K projection diagonals and bias, leaving
encrypted Q and K/V in two terminal tiles per phase. Only the client
decrypts. The benchmark compares every slot against dense projection
followed by RoPE. No bootstrap tables are allocated in this mode.

Add `--composed-attention` to `qwen_ckks_attention_block` to run
encrypted input RMSNorm → dense QKV/RoPE → resident GQA → dense O →
residual in one evaluator. The client sends encrypted embeddings and
the same embeddings packed as encrypted residual tiles. The evaluator
derives Q/K/V and the score shifts, and appends its own encrypted K/V
across the two decode steps. Public projection coefficients place heads
in separate lanes; an encrypted one-level layout transform feeds the
existing attention schedule. The 131072 ring starts with 36 Q towers
and uses two HYBRID digits under OpenFHE's 128-bit parameter check. It
allocates no bootstrap tables and returns the signed two-tower residual
without a square control. The same host-pressure, RSS and swap checks
apply. Use `--two-head-control` for a faster control that keeps the
full embedding width and truncates the attention output.

Run the shared residual experiment:

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.qwen_ckks_backend_residual \
  --openfhe-probe "$work/cargo/release/pllm-openfhe-refresh-probe"
```

Use `--backend seal` to run without OpenFHE. `--require-refresh` currently
refuses either shallow profile before session setup.
## Three-key schedule and epoch ingress under review (no native qualification)

The `--post-mlp-42-bound-v2` spelling, FFI mode 6 and admission byte 127 separate
the local bound-epoch protocol from the frozen v1 packet above. The other
modes retain their formats. Both v2 roles must be the trusted locally launched
probe. After validating the packed plan, the evaluator sends a fresh 32-byte
OS challenge on its reply pipe. The client receives it before generating its
secret and writes the echo and the 32-byte secret-key tag before the key
stream. The two anonymous pipes and the launcher's exclusive handoff of their
endpoints establish the local role boundary. An echo or unkeyed record digest
does not authenticate a sender on an untrusted transport. This contract does
not cover hostile local processes or remote roles.

`KeyCallCursor` records bounded `(phase, operator, record, substep, key ID)`
tuples from admitted packed steps, physical rotations and actual nonzero
projection groups. Its consume operation takes the existing registry
replacement as a callback; it evicts the farthest next use at capacity three
and poisons the cursor on failure. Bound-v2 moves the admitted cursor into
`ContinuationKeys`. Both phases consume it before each physical keyed call.
Cursor exhaustion, registry retirement and spool closure precede the first
terminal write. Other profiles retain their existing key policies. Generated
controls pin 100 calls per phase, 11 installs and 5 reloads in total. A native
test checks these counts on the existing supervised positive; native execution
and a measured 42-bit authenticated read/hash/decode/install remain pending.

Run `python -m pytest -q tests/test_openfhe_key_call_contract.py` for
generated controls. Native fault controls are defined
in `check_stage_key_faults` for a separately authorized build. No change to
workload arguments, resource limits, deadlines or publication gates is
authorized by this source packet. Historical frozen commands above refer to
their own commits.

### Serial native handoff: bound-v2 (queued, checkpoint-free)

Execution checkout: `044f1d8099dff18f49dd5ea6f5707c954d190f6a`,
tree `f1d12c7f03b3695b9323c8abe0494bca04e210b1`, execution README blob
`fc0a3b544949461362bca37fab89b60a0a450260`. Use the pre-build pins and
serial adapter/Cargo block above from that clean detached checkout, setting
`REVIEWED_COMMIT` and `REVIEWED_TREE` to these values. Use the pinned main
venv and serial install. Check module origins and input hashes, including
the generated plan and fixture, before native execution. Do not use cached
Python bytecode from another tree; use a fresh `PYTHONPYCACHEPREFIX` under
the disposable target. Hash the resulting archive and executable and inspect
`otool -L` before binding `REVIEWED_PROBE_SHA256`.

Wait for explicit exclusive handoff from FuseFSS. Before each build or run,
confirm ownership, no competing native work, at least 3 GiB scratch and
9,219,061,234 B available, normal pressure and stable swap. Stop on failed
checks or unclear ownership. Run these stages serially in the same shell as
the documented build (`set -e`); recheck binary identity before each run.

```sh
export TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="$run/pycache" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = "$REVIEWED_PROBE_SHA256"
/usr/bin/timeout 300 "$PYTHON_BIN" - "$probe" <<'PY'
import hashlib
import subprocess
import sys
from examples.benchmarks import openfhe_post_mlp_42 as control

data, plan, _, schedule = control.fixture()
assert hashlib.sha256(data).hexdigest() == "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
assert hashlib.sha256(plan).hexdigest() == "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"
quote = control.resource_quote(data, plan, schedule)
assert quote["launch_available_bytes"] == 9219061234

def ingress(scope):
    deadline = scope.operation_deadline(control.TIMEOUT)
    child = scope.launch(subprocess.Popen, [sys.argv[1], "ingress"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    out, _ = scope.communicate(child, timeout=scope.remaining(deadline))
    if child.returncode or not out.startswith(b"ingress: 8 slots matched,"):
        raise RuntimeError(f"linked ingress controls failed: exit {child.returncode}")
    return {"ingress": out.decode().strip()}

print(control.supervise_ckks_control(ingress, quote, stage_report=control._encode_report), end="")
PY
```

Require exit zero and the supervised ingress report. The linked probe checks
the cursor faults, mixed/whole stale epochs, held owner before read, partial
replacement after read, empty registry and publication refusal, as well as
its eight-slot oracle. Its small keys cannot measure 42-bit performance.
After retirement and another live preflight, run exactly one positive:

```sh
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = "$REVIEWED_PROBE_SHA256"
/usr/bin/timeout 300 "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_mlp_42 \
  --openfhe-probe "$probe" >"$run/positive.json" 2>"$run/positive.log"
```

Check this run's output (do not rerun it through pytest). Require exit zero,
matching plan/fixture hashes and all 16,384 finite terminal slots checked:
two phases, four RMS rows per phase with relative L2 ≤ `1e-7`, RMS padding
absolute error ≤ `1e-7`, and full MLP-plus-skip absolute error ≤ `5e-5`.
Keep actual error arrays and resource summary. Require the stderr call totals
`(0,100),(1,200)`, 11 transitions reading 310,378,496 bytes each, peak three
installed keys, five reloads, and evaluator key retirement. Confirm both
roles waited successfully and no owned child survives before scratch cleanup
or slot release. Preserve stdout/stderr on failure; stop at first failure,
without retry. Neither stage changes the 285 s operation budget, 8 GiB
sampled controller-plus-owned-process RSS, 1 GiB ongoing reserve, normal
pressure or zero swap growth. The 300 s outer timeout is a watchdog.

`ContinuationKeys::replace_registry` times from just before retirement through
`KeySpool::load` (seek, bounded read, decode, digest verification), registry
insertion and validation. `transition_seconds` includes retirement and its
memory diagnostic. Imports/reloads count logical record bytes. Evaluator
RSS high-water and Darwin point RSS bracket retirement/import; the 100 ms
supervisor samples independently and reports whole-run aggregate extrema.
There are no transition-aligned aggregate peaks, separate read/hash/decode
timings, physical I/O counts, or instantaneous peak guarantees. Spool-write
time is not import time. A failed transition may have no completion marker.

### Generated 42-bit RMS precision discriminator

`python -m examples.benchmarks.openfhe_post_mlp_clear_replay` replays the two
114-record RMS plans from the hash-pinned `044f1d80` fixture in binary64.
Across all eight active rows, relative L2 error against the same-input ideal
oracle was `3.665e-9` to `1.875e-8`; the component orthogonal to the ideal
row was below `8e-17`. Both phase padding maxima were exactly zero.
Clear plan arithmetic does not reproduce the encrypted failure or identify
its stage. The native positive remains failed; no trained claim follows.

For this generated input only, a finite terminal precision rejection includes
signed parallel and orthogonal relative RMS-row errors versus clear replay,
padding RMS and maximum absolute error, and the all-slot MLP maximum absolute
error for each phase. These exception metrics use existing decoded outputs.
They require no extra encrypted operation or decryption and do not change
admission, deadlines, thresholds, or the final stdout publication barrier.

### Staged single generated terminal diagnostic (no execution grant)

Use two clean detached checkouts: build the native workload at the exact
`044f1d80` commit/tree in **Serial native handoff**; run Python from
`45c211d3a08de9501bcc7ee55c5231684d77e471`, tree
`529f9ee1edd25e541239176cfb4af851ae88fe7e`. Do not run the old positive
command. The original disposable adapter and probe were removed. Under a
new explicit quiet-window handoff, use the standard serial CMake/Cargo
block above with the same frozen inputs and verify the nine pre-build pins.
Do not set the expected digest from the new build. Historical linked identities:

| Artifact | Required SHA-256 |
| --- | --- |
| `libpllm_openfhe_probe.a` | `305a86e34439ecc500693f4268ff4dfd54bcc825d92eb1c69ebe70dc9388a720` |
| `pllm-openfhe-refresh-probe` | `6196975c1c0e7217bb0cd74880c537a6d71731cd4e838ea219a24b9aac7f2000` |

Record separately whether each SHA reproduced. Require `otool -L` to list
only `/usr/lib/libc++.1.dylib` (2200.32.0) and `/usr/lib/libSystem.B.dylib`
(1359.40.3), as previously linked. A byte-identical probe with its bound
dependencies can reuse the prior supervised `ingress`: eight-slot and
conjugation oracles, malformed records, cursor faults, stale epochs,
held-owner and partial-load failures, registry/spool retirement and
publication refusal. Historical report:
`target/openfhe-v1.6.1/044f1d80-bce600/ingress.stdout`, SHA-256
`621ca2156a5a3bb3c64ceedfc54ca61f55c34b6c9da6bc39df92ab9c818e3156`.
If any identity differs, stop and report the actual hashes. A newly bound
probe needs independent review and the full supervised ingress block before
any terminal diagnostic; matching source is not linked qualification.

Fresh checks are mandatory even on an exact match. Coordinate quiet ownership
through retirement, including process-spawning tests; inventory before each
build stage and launch, refusing unknown or inaccessible plausible contenders.
Check the current swap baseline, normal pressure, ≥3 GiB scratch and
≥9,219,061,234 B launch headroom. Preserve the 100 ms supervisor, 8 GiB
aggregate RSS, 1 GiB ongoing available reserve, zero swap-used/swapout growth,
285 s operation budget and 300 s external watchdog. Never reuse historical
process IDs, headroom, samples or retirement as live evidence.

At each ownership/resource check, run this **single** inventory from this
runbook checkout (`$HANDOFF` absolute), with the serial handoff environment
and current workload working directory. Supply both integer counters from
the **start of this quiet window**, unchanged across stages:

```sh
"$PYTHON_BIN" -B "$HANDOFF/benchmarks/native/openfhe_refresh/slot_inventory.py" \
  "$baseline_swapout_pages" "$baseline_swap_used_bytes" || exit 1
```

This replaces the retained `slot-inspect-9f4.py` and the additional inline
argv filter. It accepts `[-zsh]` and `[-/bin/zsh, -l]` only with the local
UID, resolved `/bin/zsh`, a controlling tty shared with the observed root
`/usr/bin/login` parent and its Orca login wrapper. A separate Terminal.app
case accepts only `[-zsh]`: the login must resolve to `/usr/bin/login`
with the local owner's real UID and effective UID 0. Compare `ps uid=` with
the effective UID; recheck both credentials on the reverse identity read.
The shell, Terminal and optional leaf must have both UIDs equal to the owner.
The login's parent must
resolve to `/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal`,
have no tty and have parent PID 1. Recheck all three identities, including
birth times and parent links, against the inventory; ambiguous or inaccessible
required identity refuses. Run from outside the target Terminal ancestry.
In the full inventory the shell must be the login's sole direct child, and
the shell must have no children except an optional sole `/usr/bin/caffeinate`
leaf with exact argv `["caffeinate", "-d"]`, the shell's UID and tty, and
stable identity and parent link. The leaf cannot have children. `caffeinate(8)`
documents `-d` as a display-sleep assertion; no utility operand is accepted.
These checks apply even to otherwise exempt processes. The ordinary-user
preflight at `9e356f21` failed to read the root login's argv before resource
admission. This census does not require or attest those argument boundaries.
The retained inspection identified this Terminal.app chain after the subsequent
refusal; no historical shell, login or Terminal PID grants admission. The
retained Orca wrapper, loopback HTTP server and watcher are already covered;
the observed BumbleBee pytest launcher remains a contender. Independently examine
descendants; an unfamiliar descendant, a contender or unavailable identity
refuses. The stopped preflight retained `[-zsh]` but did not bind that PID's
parent, executable or tty; its historical identity remains unknown.

Before disposing of any future build with a SHA mismatch, retain ordinary
`shasum -a 256` for the adapter, probe and CMake object files, `ar -tv` for
archive member order/sizes/metadata, CMake `link.txt` and `otool -L` for the
probe. Archive metadata or indexing can change archive bytes without a source
change; the digest alone does not identify the cause. Either mismatch stops
this packet even if the other SHA matches. No rebinding, rebuild or ingress
in that attempt: independent review and a freshly dispatched full linked
ingress on the new artifact are prerequisites to considering a diagnostic.

After build and before diagnostic, change working directory to the clean
Python checkout; keep `$probe`, `$run`, `$PYTHON_BIN` absolute. Repeat the
serial handoff environment exports with this checkout's `$PWD`, a fresh empty
pycache prefix and replay fault injection unset. Repeat the interpreter,
resource-module and installed psutil origin/pin checks above. Check the
reviewed diagnostic modules and input quote without launching a role:

```sh
test "$(git rev-parse HEAD)" = 45c211d3a08de9501bcc7ee55c5231684d77e471
test "$(git rev-parse HEAD^{tree})" = 529f9ee1edd25e541239176cfb4af851ae88fe7e
test -z "$(git status --porcelain)"
test -z "$(git ls-files --others --ignored --exclude-standard -- python examples)"
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
from hashlib import sha256
from examples.benchmarks import openfhe_post_mlp_42 as c, openfhe_post_mlp_clear_replay as r, openfhe_packed_schedule as p
for module in (c, r, p):
    assert Path(module.__file__).resolve() == Path.cwd() / (module.__name__.replace(".", "/") + ".py")
data, plan, _, schedule = c.fixture()
assert sha256(data).hexdigest() == "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
assert sha256(plan).hexdigest() == "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"
assert c.resource_quote(data, plan, schedule)["launch_available_bytes"] == 9219061234
assert (c.RELATIVE_TARGET, c.CONTEXT_CKKS_ATOL, c.TIMEOUT) == (1e-7, 5e-5, 285)
PY
```

After fresh admission and ownership checks, run once. `$MAIN` is the main
checkout; create a **new** output directory (existing path refuses). Keep
stdout and stderr separate, outside disposable build scratch:

```sh
test "$(shasum -a 256 "$run/ingress/libpllm_openfhe_probe.a" | cut -d ' ' -f 1)" = 305a86e34439ecc500693f4268ff4dfd54bcc825d92eb1c69ebe70dc9388a720
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = 6196975c1c0e7217bb0cd74880c537a6d71731cd4e838ea219a24b9aac7f2000
logs="$MAIN/target/openfhe-v1.6.1/45c211d3-terminal-diagnostic"
mkdir "$logs"
rc=0
/usr/bin/timeout 300 "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_mlp_42 \
  --openfhe-probe "$probe" >"$logs/terminal.stdout" 2>"$logs/terminal.stderr" || rc=$?
```

Expected observation: exit 1, zero bytes stdout, final `ValueError: encrypted
RMS exceeds output bounds:` in stderr with finite `relative`,
`generated_clear_signed_parallel`, `generated_clear_orthogonal_l2` (each
2×4), `padding_rms`, `padding_max`, `mlp_max` (each length 2). Inspect
both MLP all-slot maxima against `5e-5`; original active relative L2 and
absolute padding limits both remain `1e-7`. These are the two existing RMS
and MLP-plus-skip terminal outputs per phase only. Confirm both phases,
cumulative 100/200 calls, 11 imports, five reloads, ≤3 installed keys and
evaluator key retirement. On every exit verify both roles waited, no owned
controller/child/build process survives, and scratch cleanup before release.
Report any other outcome as observed (including unexpected exit zero);
no retry, positive qualification, intermediate decryption or trained access.
