# OpenFHE CKKS qualification probe

Standalone Rust experiment with a private C++ adapter for OpenFHE v1.6.1.
Run from the PLLM repository root. This build is outside the normal Cargo
workspace and Python wheel.

```sh
work="$PWD/target/openfhe-v1.6.1"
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

uv tool run --from cmake==3.31.10 cmake -S benchmarks/native/openfhe_refresh \
  -B "$work/ingress" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$work/install"
uv tool run --from cmake==3.31.10 cmake --build "$work/ingress" --parallel 1
PLLM_OPENFHE_PROBE_LIBDIR="$work/ingress" PLLM_OPENFHE_LIBDIR="$work/install/lib" \
  CARGO_TARGET_DIR="$work/cargo" cargo +1.85.1 build --offline --locked --release -j1 \
  --manifest-path benchmarks/native/openfhe_refresh/Cargo.toml

"$work/cargo/release/pllm-openfhe-refresh-probe" ingress
"$work/cargo/release/pllm-openfhe-refresh-probe" profile
/usr/bin/time -l "$work/cargo/release/pllm-openfhe-refresh-probe" refresh-plan
/usr/bin/time -l "$work/cargo/release/pllm-openfhe-refresh-probe" refresh-public-setup
/usr/bin/time -l "$work/cargo/release/pllm-openfhe-refresh-probe" refresh-keygen-setup
"$work/cargo/release/pllm-openfhe-refresh-probe" profile --precision
"$work/cargo/release/pllm-openfhe-refresh-probe" refresh-plan --precision
"$work/cargo/release/pllm-openfhe-refresh-probe" refresh-smoke --precision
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

With a fresh probe built from the reviewed mixed commit in an authorized
native slot using the serial recipe below, run the offline native faults
from scratch and the local role check with the same pinned probe:

```sh
test "$(shasum -a 256 "$probe" | cut -d ' ' -f 1)" = "$REVIEWED_PROBE_SHA256"
(cd "$run" && TMPDIR="$run" "$probe" private-reply-check-v1)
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

Review the frozen commit and tree below the dispatch before taking the native
slot. Use a clean detached checkout at that SHA, a fresh serial adapter build,
and a disposable standalone Cargo directory. Bind `OPENFHE_INSTALL` to the
serial `target/openfhe-v1.6.1/install` and `PYTHON_BIN` to the existing
`.venv/bin/python`, both absolute paths from the main checkout. Keep the
isolated source first and exclude ignored binaries in its import roots.

Pre-build pins observed on Darwin arm64 (SHA-256):

| Input | Pin |
| --- | --- |
| CPython 3.13.15 resolved executable (`~/.local/share/uv/python/cpython-3.13.15-macos-aarch64-none/bin/python3.13`) | `7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d` |
| `.venv/pyvenv.cfg` | `7679d7a918c6bd2fa0996c5356807a39aab3a41f81fdb8c91b91f549130c7545` |
| Frozen `python/pllm/runtime/host_swap.py` | `9126fa048ebace61bf1816eae57a9da083c9dcf7e0b1fce74eb28d4ca38804ce` |
| Frozen `python/pllm/runtime/benchmark_resources.py` | `a3c600b1ca2e3c2cf9b538b2279b08ef051bf60393532c592bc71debfb4393d1` |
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

```sh
set -e
unset PLLM_OPENFHE_OPENMP_LIBRARY CXXFLAGS RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset PLLM_OPENFHE_TEST_SUBSTITUTE_POST_MLP_REPLAY
test "$(git rev-parse HEAD)" = "$REVIEWED_COMMIT"
test "$(git rev-parse HEAD^{tree})" = "$REVIEWED_TREE"
test -z "$(git status --porcelain)"
test -z "$(git ls-files --others --ignored --exclude-standard -- python examples benchmarks/native/openfhe_refresh)"
mkdir -p "$PWD/target"
run="$(mktemp -d "$PWD/target/post-mlp-42.XXXXXXXX")"
uv tool run --offline --from cmake==3.31.10 cmake -S benchmarks/native/openfhe_refresh \
  -B "$run/ingress" -DCMAKE_BUILD_TYPE=Release -DOpenFHE_DIR="$OPENFHE_INSTALL/lib/OpenFHE"
uv tool run --offline --from cmake==3.31.10 cmake --build "$run/ingress" --parallel 1
PLLM_OPENFHE_PROBE_LIBDIR="$run/ingress" PLLM_OPENFHE_LIBDIR="$OPENFHE_INSTALL/lib" \
  CARGO_TARGET_DIR="$run/cargo" cargo +1.85.1 build --offline --locked --release -j1 \
  --manifest-path benchmarks/native/openfhe_refresh/Cargo.toml
probe="$run/cargo/release/pllm-openfhe-refresh-probe"
shasum -a 256 "$run/ingress/libpllm_openfhe_probe.a" "$probe" >&2
otool -L "$probe" >&2
```

After artifact binding, run:

```sh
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

After independent review and serial-slot assignment, use the reviewed SHA in a
clean detached checkout (`REVIEWED_SOURCE`). Use the pinned serial OpenFHE
install above (`OPENFHE_INSTALL`). Set `PYTHON_BIN` to the existing venv
entry point as an absolute path ending in `/.venv/bin/python`; keep the symlink
path so Python selects the venv.

```sh
set -e
cd "$REVIEWED_SOURCE"
test -z "$(git branch --show-current)"
test "$(git rev-parse HEAD)" = "$REVIEWED_COMMIT"
test "$(git rev-parse HEAD^{tree})" = "$REVIEWED_TREE"
test -z "$(git status --porcelain)"
test -z "$(git ls-files --others --ignored --exclude-standard -- python examples benchmarks/native/openfhe_refresh)"
case "$PYTHON_BIN" in /*/.venv/bin/python) ;; *) exit 1 ;; esac
case "$OPENFHE_INSTALL" in /*) ;; *) exit 1 ;; esac
test -x "$PYTHON_BIN"
unset PLLM_OPENFHE_OPENMP_LIBRARY CXX CXXFLAGS RUSTFLAGS CARGO_ENCODED_RUSTFLAGS PYTHONHOME PYTHONOPTIMIZE
unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
mkdir -p "$PWD/target"
run="$(mktemp -d "$PWD/target/identity-floor-42.XXXXXXXX")"
export TMPDIR="$run" PYTHONPATH="$PWD/python:$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$PYTHON_BIN" - "$PYTHON_BIN" "$run" "$OPENFHE_INSTALL" <<'PY'
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy
import psutil
from psutil import _psutil_osx
from examples.benchmarks import (
    openfhe_ckks_continuation, openfhe_identity_floor_42, openfhe_post_mlp_42, openfhe_refresh_roles,
)
from pllm.runtime import benchmark_resources, host_swap

checkout = Path.cwd()
venv = Path(sys.argv[1]).parents[1]
assert Path(sys.executable) == Path(sys.argv[1])
assert Path(sys.prefix).resolve() == venv.resolve()
for module, root in (
    (openfhe_ckks_continuation, checkout / "examples/benchmarks"),
    (openfhe_identity_floor_42, checkout / "examples/benchmarks"),
    (openfhe_post_mlp_42, checkout / "examples/benchmarks"),
    (openfhe_refresh_roles, checkout / "examples/benchmarks"),
    (benchmark_resources, checkout / "python/pllm/runtime"),
    (host_swap, checkout / "python/pllm/runtime"),
    (numpy, venv),
    (psutil, venv),
    (_psutil_osx, venv),
):
    origin = Path(module.__file__).resolve()
    assert origin.is_relative_to(root.resolve()), (module.__name__, origin)

identity = openfhe_identity_floor_42
run, install = map(Path, sys.argv[2:])
source = checkout / "benchmarks/native/openfhe_refresh"
watchdog = run / "pipe-admission-test"
adapter = run / "ingress"
cargo = run / "cargo"
probe = cargo / "release/pllm-openfhe-refresh-probe"
archive = adapter / "libpllm_openfhe_probe.a"
cmake = ["uv", "tool", "run", "--offline", "--from", "cmake==3.31.10", "cmake"]
gamma, operands = identity.fixture()
quote = identity.resource_quote(sum(phase.nbytes for phase in operands))

def campaign(resources):
    def stage(name, seconds, argv, *, env=None, capture=False):
        print(f"CKKS identity stage: {name}", file=sys.stderr, flush=True)
        deadline = resources.operation_deadline(seconds)
        # launch checks the phase's fresh headroom, pressure, and swap readings.
        child = resources.launch(
            subprocess.Popen, list(map(str, argv)), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else sys.stderr,
        )
        output, _ = resources.communicate(child, timeout=resources.remaining(deadline))
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, argv)
        resources.retire()
        return output

    # Header-only: neither OpenFHE nor Cargo needed to compile this watchdog.
    stage("watchdog compile", 30, [
        "/usr/bin/clang++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
        source / "pipe_admission_test.cpp", "-o", watchdog,
    ])
    stage("watchdog nominal and post-ACK stall", 10, [watchdog])
    stage("CMake configure", 60, [
        *cmake, "-S", source, "-B", adapter, "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_COMPILER=/usr/bin/clang++", f"-DOpenFHE_DIR={install / 'lib/OpenFHE'}",
    ])
    stage("CMake adapter build", 600, [
        *cmake, "--build", adapter, "--parallel", "1", "--target", "pllm_openfhe_probe",
    ])
    stage("Cargo link", 600, [
        "cargo", "+1.85.1", "build", "--offline", "--locked", "--release", "-j1",
        "--manifest-path", source / "Cargo.toml",
    ], env={**os.environ, "PLLM_OPENFHE_PROBE_LIBDIR": str(adapter),
            "PLLM_OPENFHE_LIBDIR": str(install / "lib"), "CARGO_TARGET_DIR": str(cargo)})

    linkage = stage("linked dylibs", 10, ["/usr/bin/otool", "-L", probe], capture=True).decode()
    print(linkage, file=sys.stderr, end="")
    dylibs = [line.split()[0] for line in linkage.splitlines()[1:] if line.strip()]
    if not dylibs or any(not lib.startswith(("/usr/lib/", "/System/Library/"))
                         or "openfhe" in lib.lower() or "libomp" in lib.lower() for lib in dylibs):
        raise RuntimeError("unexpected identity probe linkage")
    stage("fresh artifact hashes", 10, ["/usr/bin/shasum", "-a", "256", archive, probe])
    with probe.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()

    print("CKKS identity stage: linked generated run", file=sys.stderr, flush=True)
    resources.observe(launch=True)
    report = identity.measure_identity(probe, resources, gamma, operands)
    with probe.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != digest:
            raise RuntimeError("identity probe changed during run")
    report["probe_sha256"] = digest
    return report

print(openfhe_ckks_continuation.supervise_ckks_control(
    campaign, quote, stage_report=openfhe_ckks_continuation._encode_report,
), end="")
PY
```

The watchdog compiles independently with the standard Darwin C++ compiler.
It must pass before CMake configuration or the Rust link. Use one shared
`ExecutionResourceScope` from watchdog compile through final monitor join.
Each tool launch requires fresh normal-pressure and launch-headroom admission
under the unchanged identity floor (9,219,061,234 bytes); the same 1 GiB
ongoing reserve, 8 GiB sampled aggregate cap and zero-swap baseline cover
all stages, including retirement. The observer samples registered tools and
their observed descendants; it cannot prove every short-lived fork was seen.
The linked generated stage additionally keeps its 285-second workload budget.
Failed admission, tool status, deadline, or unresolved process retirement
blocks later stages and report publication. No output from this invocation
replaces the retained `044f1d80` composed diagnostic.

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
