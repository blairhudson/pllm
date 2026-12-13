# Generated Q54 custody check

The standalone test is absent from CMake/Cargo targets and from the probe's
role selector. Its build alone enables `PLLM_OPENFHE_Q54_CUSTODY_TEST`,
including the instrumentation around
the real restore path. No checkpoint, model, keys, bootstrap, or encryption.
The public context matches `provider_probe.cpp`'s Q54 continuation:
N131072, 4096 slots, depth 53, `FLEXIBLEAUTO` 60/42, `HYBRID` two digits,
Q54/QP74, `HEStd_128_classic`, uniform ternary; epoch
`0123456789abcdef0123456789abcdef`.

The fixture checks all words of both components in R20, K43 and V24, including
nonzero upper 32 bits, plus raw little-endian samples from every limb. It
exercises spent slots, original owners surviving retirement (R, K alone, V
alone), wrong bindings/geometry/form, short/trailing/read-error scratch,
and an otherwise canonical word changed between verification and decode.
Focused real `fwrite` and `fflush` failures use a descriptor switched to
read-only, with unbuffered and buffered streams respectively. The close fault
invalidates the descriptor immediately before the actual checked `fclose`.
For each malformed V24 (scale and coefficient equal to the modulus), both
records pass digest preflight. The test observes sole K43 ownership inside
quarantine and weak-owner expiry on unwind, with neither member returned.

## Linked result

The separately reviewed exclusive Darwin arm64 run at `c69b2efd` exited zero
and returned exactly `PASS check_q54_ciphertext_custody`. Sampled peak RSS was
531,316,736 bytes; minimum available memory was 14,613,430,272 bytes. Both
swap counters were unchanged. The terminal report had no failures or cleanup
errors; `waitpid` reaped the leader, the group was absent (`killpg` returned
`ESRCH`), and private scratch was empty. This qualifies the linked
standalone custody fixture for the pinned inputs below. Continuation ingress,
full encrypted parity and full-run resource fit are separate.

## Dormant generated continuation plan

`generated_sealed_continuation()` in
`examples/benchmarks/openfhe_fixed_upstream.py` checks the full seed-643 operand
and legacy `CONTINUATION_PRE64` wire before removing each 32,768-byte skip
block. The new provider bytes contain the phase headers, packed programs and
dense tables. The separate client fixture contains `(source, skip)` pairs in
prefix order `4, 5, 6`; both arrays in each pair are 4,096 little-endian
binary64 slots. No role invokes either native reader.

| Input | Bytes | SHA-256 |
| --- | ---: | --- |
| Full operand descriptor | — | `98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41` |
| Clear `CONTINUATION_PRE64` | 107,682,786 | `b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0` |
| Provider plan | 107,584,483 | `836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd` |
| Client fixture | 196,608 | `98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745` |

The native exact-byte gates reuse BLAKE2b-256:
`0b079e8b008ff3a3289c922c165916d94560c9c18ce4a927d5e26e9f288aac9e`
for the plan and
`ca44d0ca9cafeda3534c892b443357d6c311cab241dd7d460958f3e89e56d53c`
for the client fixture. Cuts are 54→45→44→43 with K43/V24, then
21→20→10→9→4→3→2. RMS, attention, tail RMS and SiLU use 72/136/123/26
operations and peak at 634/402/193/57 local towers. The parser caps stay
671/430/195 towers and 24 values. Held K/V and the other head raise
attention's owner quote to 488 towers; they do not raise its parser cap.

Conditional admission (bytes unless noted):

- The MLP dense transient holds `8×10 + 9 + 3×10 = 119` ciphertext
  towers before ModReduce: input plus seven baby rotations, the gate,
  and the old sum, term and new sum. This is three towers (6 MiB) above
  the prior estimate. The concurrent encoded Q10 plaintext adds 10 MiB
  for one polynomial. The resulting 248 MiB remains below tail RMS
  (406 MiB, including one Q20 plaintext) and input RMS (1,268 MiB); neither the global peak nor disk
  quote changes.
- Nine 296 MiB keys on disk; install 7/2/4/6/6 keys per phase for
  Norm/QKV/Repack/Attention/MLP, retire before import, 36 reads across three
  phases. The residency quote allows seven installed plus one key of scratch.
- The evaluation peak subtotal is `768 + 8×296 + 416 + 432 + 2×(634+54) + 4`
  MiB for contexts/driver, keys, evaluator scratch, client encryption,
  evaluator and streamed ciphertext coefficients, and pipe/slot buffers.
  OpenFHE 1.6.1 `PKERNS::Encrypt` takes the encoded plaintext by value.
  At `a*s + ns*e`, count eight Q54 polynomials: secret, original and
  by-value plaintexts, `a`, `e`, two products, and the sum (432 MiB).
  Q20 skip costs 214 MiB: full secret and eight Q20 polynomials, including
  the cloned short secret. Source and skip encrypt serially; charge the
  source maximum against the full evaluator peak and an extra Q54 frame.
  No cross-phase send/drain exclusion is assumed. Initial key ingress
  charges two 296 MiB keys plus 512 MiB client keygen scratch.
- Add four full clear-plan copies (parent payload, native read buffer,
  native stream, decoded tables), 1 MiB decoded-plan metadata, three
  client fixture copies, 16,384 binding bytes and the full `246 MiB + 72`
  KV/residual/reply cache: 6,314,897,360 bytes before the 25% margin,
  7,893,621,700 bytes after it, 696,312,892 bytes below the cap.
  Client replay/decode now charges 75,497,520 raw bytes, 54 MiB for the
  secret, 20 MiB for one decoded Q10 ciphertext, 40 MiB for the four
  Q10 `DecryptCore` polynomials, 128 MiB for CRT interpolation, FFT and
  allocator scratch, and four 196,608-byte slot sets. This nonpeak
  stage is 330,039,344 B after evaluation-key retirement.
- Key, sanitized plan and ciphertext scratch total 3,158,940,715 bytes;
  reserving the larger clear size gives 3,159,039,018, under the 3 GiB floor.
  Launch remains 9,219,061,234 bytes available, 1 GiB ongoing reserve,
  8 GiB aggregate sampled RSS, 100 ms cadence and zero swap growth.
- The estimate requires prior KV to retire before input RMS, sole R20
  ownership during tail RMS, and private reply spooling before the next
  phase. Resident prior KV, retained R20, unspooled prior replies, changed
  key cadence or other unpriced overlap require a stop and re-quote.

## Build only, after independent review and exclusive slot assignment

Set `REVIEWED_SOURCE` to an absolute path to the clean detached checkout,
and `REVIEWED_COMMIT` and `REVIEWED_TREE` to the reviewed commit and tree.
Set `PYTHON_BIN` to the reviewed existing absolute `/.venv/bin/python` entry
point, keeping the symlink so Python selects that venv. Freeze the checkout,
venv, serial OpenFHE source/install and Xcode inputs through build, review,
test and shutdown. Use a fresh exclusive native slot on the pinned Darwin
arm64 host, with no concurrent builds or native runs. Run preflight and build
in the same shell; proceed only after comparing every pin. Set `fixture=q54-parser`
for the new generated parser check or `fixture=q54-custody` for a separately
authorized repetition of the custody check.

```sh
set -e -o pipefail
umask 077
case "$fixture" in q54-parser|q54-custody) ;; *) exit 1 ;; esac
case "$REVIEWED_SOURCE" in /*) ;; *) exit 1 ;; esac
cd "$REVIEWED_SOURCE"
branch="$(git branch --show-current)"
test -z "$branch"
test "$(git rev-parse HEAD)" = "$REVIEWED_COMMIT"
test "$(git rev-parse 'HEAD^{tree}')" = "$REVIEWED_TREE"
dirty="$(git status --porcelain --untracked-files=all)"
test -z "$dirty"
src="$REVIEWED_SOURCE/benchmarks/native/openfhe_refresh"
ignored="$(git ls-files --others --ignored --exclude-standard -- python examples benchmarks/native/openfhe_refresh)"
test -z "$ignored"
case "$PYTHON_BIN" in /*/.venv/bin/python) ;; *) exit 1 ;; esac
test -x "$PYTHON_BIN"
work=/Users/blairhudson/workspace/pllm/target/openfhe-v1.6.1
install="$work/install"
inc="$install/include/openfhe"
xcode=/Applications/Xcode.app/Contents/Developer
tools="$xcode/Toolchains/XcodeDefault.xctoolchain/usr/bin"
resource="$tools/../lib/clang/21"
sdk="$xcode/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk"
test "$(uname -m)" = arm64
test "$(git -C "$work/source" rev-parse HEAD)" = b59e1f291965f14fbee5172cd83a20f5b856204f
test "$(git -C "$work/source" rev-parse 'HEAD^{tree}')" = d377bab0e2062ff8eba59967b2e7e17a1d3441c1
test "$(git -C "$work/source/third-party/cereal" rev-parse HEAD)" = 984e3f194862b17916536b5fade40cba6e47a6fe
(cd "$src" && /usr/bin/shasum -a 256 -c <<'PINS'
cadbf7192ee7ea71b2f8b11794691f899e3acafafab6fe9603208f65057c6d1b  eval_key_ingress.cpp
459855ac140887de9160f1f2139bd638afd857f62cc31fbf9928d9d6cf44d1a0  eval_key_ingress.h
2e2be154acd1b0f685f111e4287f9df2300e6fb630210d896643c9a598848036  pipe_admission.h
0370d633f0e80e08e4ca7f473bc2a445a3a39628c76f0b21928c87ae4aa41fbe  q54_custody_test.cpp
PINS
)
if test "$fixture" = q54-parser; then
  (cd "$src" && /usr/bin/shasum -a 256 -c <<'PINS'
c9360a00ba7b18371d496dffd2d3045d36679ee7b88edcbae5ac04ba3581d933  provider_probe.cpp
2900c3cfa8c07d340b4a8f16f5ea23c3e9b402ee20f471ab7cdccd15a1fbd8b9  q54_parser_test.cpp
PINS
  )
fi
/usr/bin/shasum -a 256 "$install/lib/OpenFHE/OpenFHEConfig.cmake" \
  "$install/lib/libOPENFHEpke_static.a" "$install/lib/libOPENFHEbinfhe_static.a" \
  "$install/lib/libOPENFHEcore_static.a" "$tools/c++" "$tools/ld" \
  "$tools/../lib/libLTO.dylib" /usr/bin/timeout
test -z "$(find "$install/include" -type l -print)"
(cd "$install" && LC_ALL=C find include -type f -print0 | LC_ALL=C sort -z | xargs -0 /usr/bin/shasum -a 256 | /usr/bin/shasum -a 256)
for dir in "$sdk" "$resource" "$tools/../include"; do
  (cd "$dir" && LC_ALL=C find . -type f -print0 | LC_ALL=C sort -z | xargs -0 /usr/bin/shasum -a 256 | /usr/bin/shasum -a 256)
done
```

Compare the OpenFHE config and archives with the
[serial pins](README.md#generated-42-bit-post-rmsnorm-and-mlp-control-native-run-pending).
Check the remaining pins below, in the printed order. Stop at any mismatch.

| Input | SHA-256 |
| --- | --- |
| Xcode `c++` | `fc5e3cbba6ad54059295cad716aacb05ace8235f5f7a6031f1d8c15d24bd6d66` |
| Xcode `ld` | `7f7041b1bb30e5e6a815a55edf374065d5c82e1ab93f84d5b6ed5656ded24bcf` |
| Xcode `libLTO.dylib` | `153d65d2954c9b4275f8973f9bf056a9ac47f2cbe84ef99d9913b72e3ec7ed1f` |
| `/usr/bin/timeout` | `9369876b0b70afdb01ebbe54a83c787d9be1575bd6df806ea61febaf3f801c8d` |
| 348 installed OpenFHE header files | `3b460a1c1c33344f42ed6dbdae1caddfa63cf37b3756307777c01b3315c0aeb3` |
| MacOSX27.2.sdk regular files | `b079f1c00239e044a3ad2ce5aad003c39843783eaea7435afba35d0ae1dd072b` |
| Clang 21 resource regular files | `97f2dbafc1e03369d591a11d01533ee9c52e77f197d8a815d9d54f9807acd774` |
| Xcode toolchain `usr/include` regular files | `ceac8bcf49998cd3c0f4b575d4987bc72c5af4afe3b92da7afacc928b4255490` |

Use the same `supervise_ckks_control` and `ExecutionResourceScope` launch,
communicate and retire sequence as the [OpenFHE identity build](README.md#generated-42-bit-ckks-identity-floors).
The unchanged policy requires 9,219,061,234 B launch availability, 1 GiB
ongoing headroom, normal pressure, 8 GiB sampled aggregate RSS and zero growth
in both Mach swapouts and swap used. Measure free space on the actual output
and compiler temporary volume (the same private directory); reuse the
existing CKKS 3 GiB scratch floor as build admission, and recheck after
inspection. The parser build compiles `q54_parser_test.cpp` and
`eval_key_ingress.cpp` together with `-DPLLM_OPENFHE_Q54_REPLY_TEST`.
The custody build uses `q54_custody_test.cpp` and
`-DPLLM_OPENFHE_Q54_CUSTODY_TEST` for both translation units. Ordinary
builds set neither define. All other serial compiler options and linked
objects are unchanged: 600-second timeout plus
10-second kill grace, with a 610-second supervised stage budget and the
existing bounded retirement. Stdout and stderr stay visible. This invocation
compiles, links and inspects the output; it never launches the fixture.

```sh
mkdir -p "$REVIEWED_SOURCE/target"
test ! -L "$REVIEWED_SOURCE/target"
run="$(mktemp -d "$REVIEWED_SOURCE/target/$fixture.XXXXXXXX")"
mkdir -m 700 "$run/scratch"
bin="$run/$fixture"
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run" \
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  "$PYTHON_BIN" -Bs - "$PYTHON_BIN" "$run" "$bin" "$src" "$inc" \
  "$install" "$xcode" "$tools" "$sdk" "$resource" "$fixture" <<'PY'
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy
import psutil
from psutil import _psutil_osx
from examples.benchmarks import openfhe_ckks_continuation as ckks, openfhe_refresh_roles
from pllm.runtime import benchmark_resources, host_swap

python, run, binary, src, inc, install, xcode, tools, sdk, resource, fixture = sys.argv[1:]
source, defines = {
    "q54-custody": ("q54_custody_test.cpp", ["-DPLLM_OPENFHE_Q54_CUSTODY_TEST"]),
    "q54-parser": ("q54_parser_test.cpp", ["-DPLLM_OPENFHE_Q54_REPLY_TEST"]),
}[fixture]
checkout = Path.cwd()
venv = Path(python).parents[1]
assert sys.executable == python and Path(sys.prefix).resolve() == venv.resolve()
for module, root in (
    (ckks, checkout / "examples/benchmarks"),
    (openfhe_refresh_roles, checkout / "examples/benchmarks"),
    (benchmark_resources, checkout / "python/pllm/runtime"),
    (host_swap, checkout / "python/pllm/runtime"),
    (numpy, venv), (psutil, venv), (_psutil_osx, venv),
):
    assert Path(module.__file__).resolve().is_relative_to(root.resolve()), module.__name__

quote = {
    "launch_available_bytes": ckks.CONTINUATION_LAUNCH_FLOOR,
    "host_reserve_bytes": ckks.REFRESH_HOST_RESERVE,
    "minimum_scratch_disk_bytes": ckks.TRAINED_LIVE_SCRATCH_FLOOR,
}
link_map = f"{run}/link.map"

def build(resources):
    def stage(seconds, argv):
        deadline = resources.operation_deadline(seconds)
        child = resources.launch(subprocess.Popen, argv, stdin=subprocess.DEVNULL,
                                 isolated_group=True)
        resources.communicate(child, timeout=resources.remaining(deadline))
        resources.remaining(deadline)
        resources.retire()
        resources.remaining(deadline)

    def disk_free():
        free = shutil.disk_usage(run).free
        if free < quote["minimum_scratch_disk_bytes"]:
            raise RuntimeError(f"Q54 build scratch disk below floor: {free} B free")
        return free

    before = disk_free()
    resources.observe(launch=True)
    preflight = resources.diagnostics()
    print(json.dumps({"q54_build_preflight": {
        "disk_free_bytes": before,
        "host": preflight["last_observation"],
        "sampled_peak_aggregate_rss_bytes": preflight["sampled_peak_aggregate_rss_bytes"],
    }}), file=sys.stderr, flush=True)
    stage(610, [
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "LC_ALL=C",
        f"TMPDIR={run}", f"DEVELOPER_DIR={xcode}",
        "/usr/bin/timeout", "-k", "10", "600", f"{tools}/c++",
        "-arch", "arm64", "-isysroot", sdk, "-resource-dir", resource,
        f"-fuse-ld={tools}/ld", "-mmacosx-version-min=27.2",
        "-O3", "-DNDEBUG", "-std=gnu++17", *defines,
        "-isystem", inc, "-isystem", f"{inc}/core", "-isystem", f"{inc}/pke",
        "-isystem", f"{inc}/binfhe", f"{src}/{source}",
        f"{src}/eval_key_ingress.cpp", f"{install}/lib/libOPENFHEpke_static.a",
        f"{install}/lib/libOPENFHEbinfhe_static.a", f"{install}/lib/libOPENFHEcore_static.a",
        f"-Wl,-map,{link_map}", "-o", binary,
    ])
    stage(10, ["/usr/bin/file", binary])
    stage(10, ["/usr/bin/otool", "-L", binary])
    stage(10, ["/usr/bin/sed", "-n", "/^# Object files:/,/^# Sections:/p", link_map])
    stage(10, ["/usr/bin/shasum", "-a", "256", binary])
    return {"binary_pending_review": binary, "disk_free_bytes_before": before,
            "disk_free_bytes_after": disk_free()}

print(ckks.supervise_ckks_control(build, quote, stage_report=ckks._encode_report), end="")
PY
```

Require exit 0 and the terminal resource report. Use the isolated group option
only for these trusted tools, whose descendants stay in the original group.
The direct `env` → `timeout` command is the session leader; the supervisor is
the sole reaper. A timeout or nonzero status permits group cancellation only
while that leader is still waitable, before any reap attempt. Success and
failure both require an acknowledged reap and `killpg(pgid, 0)` returning
`ESRCH`, including for children reparented between RSS samples. No group signal
is sent after a possible reap. The check does not cover tools that detach or
change process groups.

Keep the monitor active through the bounded cleanup and late inspections.
Only acknowledged retirement, fresh observations, monitor join and custody
handoff release the terminal report. An error or missing report leaves the
artifact unaccepted; keep the slot and frozen inputs until custody is resolved.
Do not retry or infer retirement from the timeout wrapper's exit.

On failure after an isolated launch attempt, the supervisor makes one
best-effort stderr write (`pllm.ckks_failure_custody.v1`, followed by a JSON
object; at most 4 KiB). `state` reflects recorded `RELEASED` or `QUARANTINED`;
interrupted cleanup or unavailable projection yields `UNKNOWN`.
`cleanup_returned` distinguishes a return from an interruption. The evidence
contains fixed started/ack/error bits for retire, monitor stop/join and release
preparation, history flags, and the recorded controller PID. Monitor retirement
requires both physical join and recorded exit; a join-call acknowledgement alone
is insufficient.

Launches are latest first, capped at five with explicit overflow and unknown
flags. Check attribution by PGID and matching `(pid, birth time)`, acknowledged
wait with recorded exit status, and acknowledged group absence (`ESRCH`).
`group_kill.ack` records only a return, which can include a no-op; it is not
proof of signal delivery. The line contains no command arguments, paths,
payloads or exception text. It cannot release custody or publish a report.
Missing evidence (including a failed write), overflow, or an unresolved
retirement check requires independent disposition before reuse.

The failed `PrATnMiW` snapshot and logs remain frozen and the slot remains
held. The recorded `WNOWAIT` exit 1 has no surviving attributable PID/PGID
and does not prove reap, `ESRCH` or monitor retirement. Require contemporaneous
retirement evidence or explicit owner-authorized independent recovery and
disposition; a future run, diagnostic or process scan cannot certify that
past launch.

Review the resulting Mach-O arm64 type, link map (OpenFHE objects only from
the three exact static archives) and `otool -L` output (only `/usr/lib/` or
`/System/Library/` dylibs; no OpenFHE or OpenMP). Bind the fresh executable
digest during that review. A failed status, unresolved process or wrong
identity blocks the test.

## Test separately after fresh executable binding and exclusive authorization

### Standalone custody (`fixture=q54-custody`)

Keep `run`, `bin` and frozen inputs from that build; set `REVIEWED_BINARY_SHA256`
to its reviewed hash. Keep the slot until timeout/process retirement, scratch
and executable identity are checked. This is a single process with no worker
children. Require exit 0 and exact success line
`PASS check_q54_ciphertext_custody`.

```sh
set -e
test "$(/usr/bin/shasum -a 256 "$bin" | cut -d ' ' -f 1)" = "$REVIEWED_BINARY_SHA256"
cd "$run/scratch"
test -z "$(ls -A)"
test_rc=0
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$PWD" \
  /usr/bin/timeout -k 10 600 "$bin" check_q54_ciphertext_custody </dev/null || test_rc=$?
retired=0
/usr/bin/pgrep -x q54-custody || retired=$?
test "$retired" = 1
test -z "$(ls -A)"
test "$(/usr/bin/shasum -a 256 "$bin" | cut -d ' ' -f 1)" = "$REVIEWED_BINARY_SHA256"
test "$test_rc" = 0
```

This check does not qualify the consuming schedule, encrypted arithmetic
parity, or peak allocation and does not enable a route.

### Standalone parser (`fixture=q54-parser`)

The frozen `872e519fa574a22a36ba932822adf75e00010b3e` parser check returned
exact `PASS check_q54_generated_parser` (Orca `msg_0c4f61563935`).
Sampled aggregate peak RSS was 813,367,296 B, with zero swap growth and
clean isolated-group retirement. Post-run scratch, input pins and executable
identity passed. This qualifies the no-key parser fixture at that source pin.

Orca `msg_15b170493a5d` reports exact `PASS check_q54_generated_parser`
followed by LF and EOF, exit zero, at frozen
`f71889e39b9c365ec2f9aac16f118c4b1521d677`. Peak sampled aggregate RSS
was 813,826,048 B, pressure was normal, and swap-used and swapout counters
stayed flat. Anchored reap, process-group absence (`ESRCH`), monitor join
and terminal acceptance passed. Private scratch, source, binary and map
pins and both generated input digests, modes and sizes passed before and
after execution. This qualifies only the no-key parser and handshake
fixture at that pin.

For any selector, use only the freshly inspected parser artifact above. Keep `run`, `bin`,
the source and environment frozen; bind `REVIEWED_BINARY_SHA256` during
artifact review. Run this preflight for each selector:

```sh
set -e -o pipefail
umask 077
cd "$REVIEWED_SOURCE"
branch="$(git branch --show-current)"
test -z "$branch"
test "$(git rev-parse HEAD)" = "$REVIEWED_COMMIT"
test "$(git rev-parse 'HEAD^{tree}')" = "$REVIEWED_TREE"
dirty="$(git status --porcelain --untracked-files=all)"
test -z "$dirty"
test "$bin" = "$run/q54-parser"
test "$(/usr/bin/shasum -a 256 "$bin" | cut -d ' ' -f 1)" = "$REVIEWED_BINARY_SHA256"
```

For the parser selector only, prepare the two generated inputs in the
private build directory using the frozen Python writer.

```sh
selector=check_q54_generated_parser
mkdir -m 700 "$run/inputs"
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run" \
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  "$PYTHON_BIN" -Bs - "$run/inputs" <<'PY'
from pathlib import Path
import sys
from examples.benchmarks.openfhe_fixed_upstream import generated_sealed_continuation

provider, client, _ = generated_sealed_continuation()
for name, payload in (("provider.plan", provider), ("client.fixture", client)):
    with (Path(sys.argv[1]) / name).open("xb") as stream:
        stream.write(payload)
PY
chmod 400 "$run/inputs/provider.plan" "$run/inputs/client.fixture"
```

The prefix, tail and reply retirement checks create synthetic RNS operands in
the fixture and take no positional inputs. Set only the separately
granted selector:

```sh
selector=check_generated_q54_prefix_boundaries
```

```sh
selector=check_generated_q54_tail_boundaries
```

```sh
selector=check_generated_q54_reply_retirement
```

Run only the selected check under the same isolated-group observer.
The executable and any input files are verified before launch and after
retirement, while the observer is still active. Native stdout stays
private until retirement and terminal acceptance; require exactly
`PASS <selector>` with one terminating LF and the resource report.
Stop on pin, preflight, status, retirement or scratch mismatch.

```sh
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run" \
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  "$PYTHON_BIN" -Bs - "$run" "$bin" "$REVIEWED_BINARY_SHA256" "$selector" <<'PY'
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys

from examples.benchmarks import openfhe_ckks_continuation as ckks

run, binary = map(Path, sys.argv[1:3])
scratch = run / "scratch"
selector = sys.argv[4]
if selector == "check_q54_generated_parser":
    inputs = (
        (run / "inputs/provider.plan", "836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd"),
        (run / "inputs/client.fixture", "98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745"),
    )
elif selector in ("check_generated_q54_prefix_boundaries", "check_generated_q54_tail_boundaries",
                   "check_generated_q54_reply_retirement"):
    inputs = ()
else:
    raise ValueError("unknown Q54 fixture selector")
quote = {
    "launch_available_bytes": ckks.CONTINUATION_LAUNCH_FLOOR,
    "host_reserve_bytes": ckks.REFRESH_HOST_RESERVE,
    "minimum_scratch_disk_bytes": ckks.TRAINED_LIVE_SCRATCH_FLOOR,
}

def check_inputs():
    for path, digest in ((binary, sys.argv[3]), *inputs):
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Q54 parser input pin differs: {path}")
    if any(scratch.iterdir()) or shutil.disk_usage(scratch).free < quote["minimum_scratch_disk_bytes"]:
        raise RuntimeError("Q54 parser scratch not empty or below disk floor")

def check(resources):
    check_inputs()
    deadline = resources.operation_deadline(610)
    with (run / f"{selector}.stdout").open("x+b") as output:
        # The existing isolated-group supervisor requires inherited stdio.
        sys.stdout.flush()
        saved_stdout = os.dup(1)
        try:
            os.dup2(output.fileno(), 1)
            child = resources.launch(
                subprocess.Popen, [
                    "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "LC_ALL=C", f"TMPDIR={scratch}",
                    "/usr/bin/timeout", "-k", "10", "600", str(binary), selector,
                    *(str(path) for path, _ in inputs),
                ], cwd=scratch, stdin=subprocess.DEVNULL, isolated_group=True,
            )
        finally:
            os.dup2(saved_stdout, 1)
            os.close(saved_stdout)
        resources.communicate(child, timeout=resources.remaining(deadline))
        resources.remaining(deadline)
        resources.retire()
        resources.remaining(deadline)
        output.seek(0)
        expected = f"PASS {selector}\n".encode()
        if output.read(len(expected) + 1) != expected:
            raise RuntimeError("Q54 parser success output differs")
    check_inputs()
    return {"result": expected.decode().strip()}

print(ckks.supervise_ckks_control(check, quote, stage_report=ckks._encode_report), end="")
PY
```

The check tests both pins and exact EOF, the real Q54 context and Q53
refusal, phase and append refusal, parsed tower cuts and rotation sets.
At the refreshed source pins the same selector also tests the golden Q54
admission and Q53 confirmation bytes, fixture consumption, exact pipe
boundaries and handshake refusals. A prebound spool rejects a changed
epoch after 40 header bytes, leaving the payload unread. These additions
await linked fixture validation.
Only leveled operations for public rotation-index lookup are enabled;
PKE is disabled and evaluation-key registries must stay empty. No
encrypted source, skip, KV or tail stage executes in this check.

### Frozen b32bf1cd generated-only results

At `b32bf1cd7a683d51fbfc4a22a153a950d8c1f2d1` (tree
`5e4b141b57494654cacd48400670d751234cdbcc`), Orca `msg_75d200771aac`
recorded both checks passing serially under the isolated supervisor above.
With `run=target/q54-parser-build.DU3v8pwr/source/target/q54-parser.kh2JGJo5`
resolved to an absolute path from the custody worktree, the supervised commands
used `/dev/null` stdin and `cwd=$run/scratch`:

```sh
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run/scratch" \
  /usr/bin/timeout -k 10 600 "$run/q54-parser" check_q54_generated_parser \
  "$run/inputs/provider.plan" "$run/inputs/client.fixture"
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run/scratch" \
  /usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_reply_retirement
```

| Selector | Sampled aggregate RSS peak (B) | Minimum available (B) |
| --- | ---: | ---: |
| `check_q54_generated_parser` | 813,809,664 | 16,013,590,528 |
| `check_generated_q54_reply_retirement` | 595,623,936 | 16,201,809,920 |

Both exited zero with exactly `PASS <selector>` + LF + EOF, normal pressure,
and zero growth in both swap used and Mach swapouts. Both had acknowledged
reap, process-group `ESRCH`, monitor join, and terminal acceptance. Scratch
was clean; frozen source, binary and map pins held, and parser input modes,
sizes and digests matched before and after. Private `<selector>.stdout` and
`<selector>.report.json` remain in `run`. This qualifies the two no-key
selectors (including stale-session reply refusal) at this pin; standalone
Rust role-shape and encrypted parity remain pending.

### Dormant generated evaluator

The frozen `a0844a3bef008aeec6f05e525f384487cb962167`
fixture returned exact `PASS check_generated_q54_prefix_boundaries` with
one terminating LF (Orca `msg_c4a27981a162`). Sampled peak aggregate RSS
was 1,085,259,776 B, swap used and swapouts stayed flat, and pressure was
normal. The terminal report was accepted; exit zero, clean reap/group
retirement, monitor join, and postflight scratch and hash checks passed.
This evidence covers only the synthetic no-key boundary cases at that
source pin.

The dormant Q54 v1 admission uses markers 121 and 120. Selector 1
precedes the two lowercase hex BLAKE2b-256 pins (plan then client fixture),
the CKKS profile words (ring exponent, slots, first and scale modulus
bits, HYBRID digits, QP limbs, security bits), the three ordinal/rows/
prefix/append/position records, and the ordered tower cuts. Control words
are little-endian u16. The evaluator appends a fresh 32-byte challenge;
the client echoes the binding and challenge with its 32-byte lowercase
key tag. The ACK remains 64 lowercase hex characters after its marker;
both roles use the underlying domain-separated 32-byte digest as the
reply session. Key records may follow only after the client verifies the
ACK. The existing Q53 wire and confirmation domains are unchanged.

The client verifies the 196,608-byte fixture against its own pin and EOF
before admission. Consumption moves a single verified native buffer and
borrows it for decoding; the slot vector is 32,768 B and reused, and the
three request input commitments total 96 B. Both roles' handshake records
fit the existing 16 KiB binding allowance, and the three-copy fixture,
1 MiB slot, 3 MiB pipe and four-copy plan allowances stay unchanged. This
slice adds no fixture or result files to the modeled role path; peak RSS
and conservative scratch estimates remain 7,893,621,700 B and
3,159,039,018 B.

The client encrypts one fixture operand at a time: Q54 source then Q20
skip in each of the three phases. The request stream carries a role/phase
byte and binds each ciphertext's role, phase, epoch and basis with a
32-byte digest. The client binds the two digests actually written in each
phase into the corresponding reply-transcript input commitment.
The evaluator reads source into the input RMS and reads skip only after
attention, KV retirement and output projection. The provider now checks
request EOF at the reply barrier after all three pairs are private.

The evaluator restores Q43/Q24 immediately before append, after
dropping the K/V projection tile. Both heads borrow the resident
pair. After their temporary owners expire, phases 0 and 1 seal one
pair (4→5 and 5→6); phase 2 discards it. The Q20 tail token seals
the computed residual. The evaluator enters the existing MLP key stage
and consumes the token by moving the original into packed RMS with
one coefficient owner. The original and token retire before the sealed
slot is taken. RMS yields Q10; gate/up are Q9, SiLU Q4, gated product
Q3 and down projection Q2. Only after the delta succeeds does custody
verify and reload the exact sealed Q20 once for the Q2 skip add.
The internal pair is ordered Q10 RMS, Q2 final output. Neither member
is returned on refusal, and both must expire before the next Norm.
A failed phase burns the sealed slots and the evaluator cannot advance.

Additional modeled peaks (ciphertext towers) are 539 at QKV dense,
264 at restore/append, 462 at repack, 341 at output dense, and 60 at
residual add/seal. QKV dense, repack and output dense also charge one
Q45, Q44 and Q21 plaintext, respectively. Repack charges its 36
clear masks. These remain below input RMS, leaving the modeled
aggregate at 7,893,621,700 B and conservative scratch at 3,159,039,018 B.
In the tail, the 193-tower RMS graph has no additional Q20 or prior
reply owner; adding either would exceed 195 towers. The separate
ciphertext/encoded plaintext allowances are 386/20 MiB for RMS,
238/10 MiB for dense, 152/9 MiB for SiLU with retained RMS and up,
112/0 MiB for final skip add (including alignment clone/temporaries),
and 24/0 MiB for the completed pair. Shared arithmetic and codec
scratch remain in the existing allowances. The peak ciphertext
spool/cache charge is a 134 MiB + 16 B KV pair, 40 MiB + 8 B residual,
and 72 MiB + 48 B for three reply pairs. No resource measurements were
taken for the encrypted evaluator.

`check_generated_q54_prefix_boundaries` in `q54_parser_test.cpp`
runs synthetic no-key regressions for both Q54 and Q20 request roles,
phase and epoch mismatches, coefficient mutation, payload/digest truncation,
trailing bytes, occupied and stale KV restoration, alias rejection, abort
and final discard with zero KV release, independent live token/original
gates, and one-use Q20 ownership transfer.
`check_generated_q54_tail_boundaries` exercises the actual ownership and
custody path with arithmetic stand-ins: exact original transfer and
coefficient restoration, live-owner and pair-retirement gates, wrong
phase/epoch/plan/cuts, failures during RMS/MLP/final add, destruction of
pending results, and replay refusal. Linked execution of this selector
at frozen `435c9c8719769d2987de820c26373b5e627059db` returned exact
`PASS check_generated_q54_tail_boundaries` (Orca `msg_a8be140035cf`).
Sampled peak aggregate RSS was 459,653,120 B, pressure was normal, both
swap deltas were zero, and retirement was clean. This qualifies only
synthetic no-key tail/custody cases at that source pin.

### Dormant provider reply retirement

The evaluator reuses the Q53 4/1/1 ordered transcript and terminal commit
from `415a9e41`, and the no-decode-until-commit-and-clean-EOF rule from
`8a0b5611`. Q54 adds a domain-separated transcript request binding over
the pinned provider-plan digest and the role-supplied session binding;
the existing transcript includes the key epoch. Each phase binds the
verified Q54 source and Q20 skip digests in that order. A verified frame
determines its exact role/phase header, canonical coefficient and scale
bytes, and digest trailer. No ciphertext is re-encoded to derive the
request transcript.

Each Q10/Q2 pair advances the spool only after both writes and the
position/cache checks succeed. Failure burns the private file. Both
original owners expire before the next Norm. The evaluator checks clean
request EOF through `PipeInputBuffer`, all three phases, retired KV and
residual custody, and key retirement before spool preverification.
Replay rechecks the root, then flushes provisional transport bytes,
closes the spool, and writes the terminal commit. Replay bytes can reach
the reader before a close failure; those bytes are provisional. The
internal endpoints now bind the fresh admission session to the transcript.
The evaluator's scoped key owner also retires keys on abort. The client
verifies all frames, the terminal commit and strict pipe EOF before
decoding into a private staged vector. A late close or decode fault
returns no staged result. Future role integration must keep that vector
private until both exits and the bound terminal supervisor report pass.

The private reply file is unlinked and unbuffered (`F_NOCACHE` on
Darwin, cache-release hints after append/replay on Linux). Append has
24 MiB of live replies and one 4 KiB codec block; preverify and replay
reuse one 4 KiB block after keys and ciphertext owners retire. Transcript
and stream metadata use the existing 16 KiB binding allowance. The
receiver holds 72 MiB + 48 B of raw frames plus one native decode as
priced above; there is no provider-side full-frame staging.
The maximum same-time live ciphertext files are 198 MiB + 40 B
(phase 1 tail: prior reply pair, next KV pair, and sealed residual).
Keep the conservative full-file disk/cache sum of 246 MiB + 72 B and
the 7,893,621,700 B RSS / 3,159,039,018 B scratch estimates.

The separate `check_generated_q54_reply_retirement` fixture covers
actual frame digest and pair ownership, changed ciphertext with the same
coordinates, swapped replies, plan/session and epoch mismatch, wrong
phase, early EOF, request/read faults, spool write/corruption faults and
late retirement/close refusal.

Orca `msg_aaa9ee53717f` reports one linked no-key run at frozen
`d1c7d1b7f85339cb1c5586ce55597bc4e86c5ba8`, with no positional inputs
or competing native job. Exit was zero and stdout was exactly
`PASS check_generated_q54_reply_retirement` followed by LF and EOF.
Peak sampled aggregate RSS was 595,263,488 B, pressure was normal, and
swap-used and swapout counters stayed flat. The anchored process group
was reaped and verified absent (`ESRCH`), the monitor joined, and the
terminal resource report was accepted. Source, executable and link-map
pins, empty private scratch and the 3 GiB disk floor were verified
before and after the run. This qualifies only the synthetic no-key
reply boundaries at that source pin.

## Dormant generated endpoint slice

The endpoints assume distinct role processes. Each reuses the existing
extra-tower Q54 context (scale 42, one thread), inside the shared
768 MiB allowance for the two contexts and driver. Client verifies the
fixture before `KeyGen`, discards the public key before key streaming
and only writes keys after the fresh 121/120 confirmation. Evaluator
prechecks the pinned plan and scratch before issuing the challenge.
The same exact-read request stream spans the handshake, nine staged
keys, all three source/skip pairs and EOF. Each request pair is sent
from one encrypted operand at a time; the request is 444 MiB + 246 B
after key ingress. The owned key records stream directly through the
hash/4 KiB coefficient codec; 1,104 MiB covers ingress. If the final
key object still exists when the evaluator starts Norm, that 296 MiB
object fits the 432 MiB + 108 MiB client evaluation charge, and the
client cannot encrypt the next frame until the key writer returns.

The endpoint transport writer has one 8 KiB buffer per role; `PipeInputBuffer`
has one-byte lookahead and no full-record copy. Kernel pipe queues and
native stream/codec buffers fit the existing 3 MiB transport allowance.
The verified 196,608-byte fixture moves without another heap copy, and
the one reused 32 KiB operand vector fits the 1 MiB slot allowance.
The existing three full fixture copies and four plan copies stay charged.
Evaluator retires parsed tables before replay after strict request EOF
and key finish. Current endpoints create no fixture/result files. Later
role wiring must drop candidate/tables before role launch and keep one
pinned plan `TemporaryFile`; any new full fixture or result file costs
another 196,608 B. Modeled peak and conservative scratch remain
7,893,621,700 B and 3,159,039,018 B; native allocator residency and actual
encrypted-phase behavior still require separate observation.

### Dormant Python role transport

The offline lifecycle opens the one existing plan and scratch directory once.
It verifies both plan digests in a single 64 KiB streaming buffer, charged to
the already-priced parent plan copy, then rewinds that same descriptor. No
fixture or result files are created. The evaluator inherits only its plan,
scratch, request read and reply write descriptors. The client inherits its
request write and reply read descriptors and receives separate fixture/result
stdio. The parent closes each child-facing duplicate immediately after launch.

Charge four Darwin pipe queues at a conservative 512 KiB each (XNU
`BIG_PIPE_SIZE` is 64 KiB), plus 64 KiB for native transport/codec buffers
and 8 KiB for client stdout: 2,170,880 B within the existing 3 MiB transport
estimate. The parent's
nonblocking writes borrow fixture slices; reads go directly into one
196,609-byte private buffer. Conservatively overlap that buffer, the
196,608-byte immutable handoff, the 196,608-byte native staged slots, and
one 32,768-byte native operand/decoded slot vector: 622,593 B within the
existing 1 MiB slot workspace. Stdout does not allocate a whole wire copy.
The three fixture copies
and four plan copies stay charged. Peak and scratch estimates stay unchanged.

Q54 reserves the scope's existing 30 seconds inside the supervisor's absolute
deadline. Plan verification, launch, duplex I/O through EOF, and exit
observation use the earlier work cutoff. Once the one-use wait is claimed,
the reap uses the bounded cleanup deadline, as do retirement and monitor
stop/join; the work cutoff is checked again after acknowledgement. A window
with no work time refuses before launch. These are cooperative deadlines;
they do not preempt a blocking OS call.

SIGCHLD must stay at `SIG_DFL`, and the resource scope must be the sole reaper.
The direct-child mode reuses the scope's wait lock and non-reaping `waitid`
probe, checks the adopted birth identity, and records a matching `waitpid`
result on the existing launch wait record. The direct child's RSS member
defers reaping to that launch owner. A cached `Popen.returncode`, lost status
(`ECHILD`), or mismatched PID/status cannot acknowledge an exit. Cleanup
retains its own deadline and can still reap an unacknowledged direct child
when custody permits. Both roles must acknowledge exit zero and the
supervisor must accept terminal handoff before any slots are exposed. Mock
validation covers this lifecycle; actual role dispatch, kernel/native
residency and encrypted execution remain unqualified.

The existing no-key parser selector now tests handshake-to-key-header
handoff on one stream. The existing no-key reply selector now also tests
pipe closure, abort on an unpinned fixture, clean EOF before decode,
close refusal, and last-output slot-count/nonfinite failures with no
staged result. Neither selector generates keys or exercises encrypted
endpoint execution.

### Standalone probe role ownership (source only)

Darwin's standalone Rust probe checks the exact generated role argv before
legacy flag stripping. The two private C ABI calls return zero on success
and one on any exception. C++ adopts distinct owned descriptors before
fallible work and borrows stdio. Client fixture/result and role transports
must be blocking pipes with the expected directions; Darwin pipe and peer
handles reject duplicate endpoints and self-connected transports. Unused
stdio must be the launcher’s `/dev/null`. The evaluator reads the verified
regular plan from offset zero through EOF and selects scratch with `fchdir`
on the inherited directory. Neither is reopened by path.

Client verifies fixture EOF before admission and sends keys only after the
bound ACK. It flushes and closes its request writer before reading the
terminal reply. Evaluator closes the request reader after strict request EOF
and key retirement, before replay. It checks reply flush and writer close.
Client closes the reply reader before decoding. After all six outputs stage,
it writes exactly 24,576 finite little-endian binary64 values through one
8 KiB buffer and checks stdout flush. Process exit closes borrowed stdio;
even complete stdout remains private until the parent accepts both exact
zero exits, clean EOF, and supervisor handoff.

For a **future separately authorized build-only stage**, use the same frozen
Darwin arm64 source/toolchain/serial installation preflight above, with
fresh private `run` storage. Check the ordinary bin inputs in addition to
the fixture source pins. Run the ordinary adapter and Rust link commands in
order, with exclusive supervision and no fixture defines:

```sh
(cd "$src" && /usr/bin/shasum -a 256 -c <<'PINS'
6a3dcc84a8d543275e8c7b866feb0ee3859cc24049f23f74cf33c29b5702e3eb  src/main.rs
460f0fdf85c91082798dc2a0051c89fdbf7f689a3e2fb387d0f0e1cd10449542  build.rs
b6ce16cb94b50a7e4a8e0529375d86e5703e2aeb63a4cc0f11827da65a4de8f2  CMakeLists.txt
b5bc846fa0b041c91359191117df5417085a81d7186ec8cd1a0361ef34f91617  Cargo.toml
6c7bd6e692ee41823807a59739a3bc21bd84c9cdd6b465347cafa22844ba221a  Cargo.lock
PINS
)
unset PLLM_OPENFHE_OPENMP_LIBRARY CXXFLAGS RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
uv tool run --offline --from cmake==3.31.10 cmake -S "$src" -B "$run/ingress" \
  -DCMAKE_BUILD_TYPE=Release -DOpenFHE_DIR="$install/lib/OpenFHE" \
  -DCMAKE_CXX_COMPILER="$tools/c++" -DCMAKE_OSX_SYSROOT="$sdk"
uv tool run --offline --from cmake==3.31.10 cmake --build "$run/ingress" --parallel 1
PLLM_OPENFHE_PROBE_LIBDIR="$run/ingress" PLLM_OPENFHE_LIBDIR="$install/lib" \
  CARGO_TARGET_DIR="$run/cargo" cargo +1.85.1 build --offline --locked --release -j1 \
  --manifest-path "$src/Cargo.toml"
PLLM_OPENFHE_PROBE_LIBDIR="$run/ingress" PLLM_OPENFHE_LIBDIR="$install/lib" \
  CARGO_TARGET_DIR="$run/cargo" cargo +1.85.1 test --offline --locked --release -j1 \
  --manifest-path "$src/Cargo.toml" --bin pllm-openfhe-refresh-probe --no-run
```

Review the adapter, normal bin, Rust test artifact and fixture binary pins
before any launch. Separately authorize the Rust test artifact with
`--exact generated_q54_role_tests::only_exact_role_shapes_are_accepted`
and the existing supervised `fixture=q54-parser` selectors
`check_q54_generated_parser` and `check_generated_q54_reply_retirement`.
The reply selector adds descriptor mode/type and pair-alias refusals,
borrowed descriptor retention, EPIPE flush refusal, and exact LE output
from staged synthetic slots. These tests require no keys and do not execute
either encrypted role.

### Generated 4/1/1 benchmark driver

`examples.benchmarks.openfhe_fixed_upstream` has an explicit
`--generated-q54-probe` mode. It requires the ordinary standalone probe
artifact, the two separately pinned files from the generated input packet,
and an existing private scratch directory. The parent pins the immutable
client fixture and hashes the evaluator's plan descriptor before inheritance.
There is no checkpoint argument. After both roles reach exact zero exit and
strict EOF, the supervisor still owns the result and staged JSON until its
terminal handoff. Isolation refusal, role/transcript failure and terminal veto
emit no report. A finite numerical miss emits a completed measurement with
`numeric_pass: false`, as in the composed-gain benchmark.

The independent dense reference uses the same bound seed-643 operands and
the existing exact-softmax CPU residual enclosure centres, followed by dense
RMS and SiLU/MLP. It never reads decoded slots or packed weights to construct
the reference. Compare exactly 24,576 finite little-endian doubles in phase
order `(prefix, active rows) = (4,4), (5,1), (6,1)`, RMS then MLP for each
phase. Check every active RMS row against the existing `1e-7` relative L2
target, inactive lanes against zero with the existing `1e-7` allowance,
and MLP against `5e-5` absolute error over all slots. Clear replay still
requires exactly zero padding. The no-key reply selector now also reuses a
complete old reply against a different session binding and requires commit
refusal before close acceptance, decode, or any staged slot publication.

CPU preparation prices the checked clear candidate without making a
sanitized plan copy. The three serialized QKV tables total about 96 MiB;
the largest individual projection matrix, diagonal array, or serialized
table is about 64 MiB. Serial projection construction and joining the
103 MiB clear wire fit within the existing four-plan-copy allowance.
The candidate and its tables expire before the dense reference is built;
operand snapshots, float64 weights and residual boxes expire before launch.
Only the 196,608 B reference and at most 196,608 B of comparison/report
workspace are added to the existing 622,593 B slot budget, for a
conservative 1,015,809 B within 1 MiB. There is no new full result copy in
the benchmark path. IPC stays at 2,170,880 B within 3 MiB; modeled aggregate
peak stays 7,893,621,700 B. Charge the staged client fixture once on disk
in addition to the existing plan charge: conservative disk becomes
3,159,235,626 B within the unchanged 3 GiB free-space floor on the scratch
device. These are estimates, not observed allocator residency or RSS.

For a future build grant, use the frozen `fixture=q54-parser` build-only
packet and the CMake / locked Cargo build-only packet above; review their
artifacts separately. Under a separate no-key grant run
`check_q54_generated_parser` with both pinned inputs and
`check_generated_q54_reply_retirement` with no inputs, using the existing
isolated selector packet and exact PASS/LF/EOF checks. Run the exact Rust
role-shape test from its reviewed `--no-run` artifact. None exercises
encrypted parity. A later, separate encrypted grant would use the following
entry with frozen artifacts, the same offline/single-thread environment, and
fresh private scratch; this is a local benchmark:

```sh
"$PYTHON_BIN" -Bs -m examples.benchmarks.openfhe_fixed_upstream \
  --generated-q54-probe "$REVIEWED_PROBE" \
  --provider-plan "$run/inputs/provider.plan" \
  --client-fixture "$run/inputs/client.fixture" --scratch "$PRIVATE_SCRATCH"
```

#### First uninterrupted encrypted request

One local generated seed-643 request ran with the probe and generated inputs
from `b32bf1cd` and Python supervision from `dadd45ab`. The normal CLI above
used `--timeout 2700` with one scope covering preparation and both roles.
The launcher exited zero with empty stderr. Both roles exited zero, result
EOF and process retirement were verified, the monitor joined, and post-run
source, artifact and input checks held. The private scratch directory was
empty after the run.

All 24,576 slots were finite and checked. The accepted result was a numeric
miss (`numeric_pass: false`):

| Phase (prefix, rows) | Worst active RMS relative L2 (limit `1e-7`) | Max MLP absolute (limit `5e-5`) | RMS padding (limit `1e-7`) | MLP padding (limit `1e-7`) |
| --- | ---: | ---: | ---: | ---: |
| (4, 4) | 1.27226e-7 | 6.86223e-7 | 1.77659e-7 | 1.03514e-7 |
| (5, 1) | 1.44767e-7 | 6.31150e-7 | 9.61008e-8 | 1.23975e-7 |
| (6, 1) | 1.47965e-7 | 6.52850e-7 | 9.20486e-8 | 9.97556e-8 |

Every active RMS row exceeded `1e-7`; full MLP passed in all three phases.
Preparation took 0.379 s and work plus assessment took 1,298.0 s. Pre-final
100 ms samples measured peak aggregate RSS of 5,850,202,112 B against the
8 GiB cap, minimum available memory of 13,766,836,224 B, normal memory
pressure and zero swap-used or Mach swapout growth. This is one sampled
generated run, without trained inputs or fresh-key replication.

### Matched generated Q54 fresh-tail control

The fresh-tail selector runs the same sealed tail on three fresh symmetric
Q20 encryptions (one each for prefill 4, decode 5, and decode 6). The clear
inputs are the midpoint of each residual interval from the pinned `b61ff17a…`
candidate replay. The provider parses the exact `376f8dc4…` continuation tail
after a separate generated-only manifest and the two full provenance digests.
The 3,640,120-byte plan and the separate 98,304-byte client fixture have
independent SHA-256 and BLAKE2b-256 pins. This control exports no residual
from a live encrypted prefix.

The context remains Q54/P20, ring 131,072, 4,096 REAL slots, 60-bit first prime,
42-bit nominal scale, FLEXIBLEAUTO, and two-digit HYBRID; ingress uses the
same canonical Q20 basis, level 34 and scale degree 1. The 4/1/1 rows,
packing, pre64 coefficients, gamma, MLP diagonals and masks, Q10 RMS, Q2 MLP,
same-ciphertext skip seal/restore and terminal reply quarantine are shared.
The evaluator takes one fresh residual directly into `GeneratedQ54TailInput`.
It generates no KV state and evaluates no prefix. The separate selector,
epoch and private-reply domains bind the three phase-ordered Q20 frame
digests and forbid reuse of the original arm's operands or transcript.
Both roles must retire with verified EOF before the supervisor publishes.

Besides eliminating the upstream ciphertext history, this changes the
clear input to a point inside the replay enclosure, independently samples
the secret, evaluation keys and encryption noise, and changes the depth of
ingress encryption and key/operand transport cadence. The same five MLP
rotations (32, 64, 256, 512, 2048) plus relin stay resident across the three
MLP stages, with no reloads. The full arm had nine spooled keys and 36
imports; the control spools and imports six, retains the same tail
inventory (193 RMS and 119 MLP live towers), and drops all KV spool and
prefix arithmetic. The Q20 request transfers 120 MiB of coefficients
instead of 444 MiB and uses the same 72 MiB + 48-byte reply-pair spool.
These changes alter noise history and allocation/timing; the estimates
give no bound on individual encrypted error sources or random draws.

CPU replay bounds the input displacement from ideal by `2.857e-9` L2 per
active row and the maximum enclosure width by `7.772e-14` per slot. The
matched clear tail passes all 24,576 terminal slots against the unchanged
independent oracle: RMS relative L2 at most `1.701e-8`, MLP absolute error at
most `3.580e-8`, and exact zero padding. The encrypted arms use the same
gates: `1e-7` active-row RMS relative L2, `1e-7` absolute padding, and
`5e-5` all-slot MLP absolute error. The fresh-tail report additionally
compares each terminal with ideal and clear replay: per active row, signed
parallel and unsigned orthogonal error RMS divided by reference RMS; and
RMS/max absolute error for inactive neighbors within columns 0–3 and for
columns 4–31. No per-slot values are published.

A pass would establish a passing fresh-ingress Q54 tail for this fixture
and draw, supporting investigation of upstream history or its interaction
with the tail. A complete miss would show that live encrypted upstream
history is unnecessary to reproduce a terminal failure on the matched
fixture; the error components can guide follow-up without identifying a
single mechanism. A refusal or incomplete transaction provides no numeric
verdict. Neither outcome establishes population-level reliability, exact
causal attribution, trained coverage, or production readiness.

#### Review and reproduce

Use a reviewed checkout, the ordinary serial OpenFHE v1.6.1 adapter and
standalone Cargo build in [README.md](README.md), ending at `cargo build`.
Use fresh ignored adapter/Cargo output directories and run only the fresh
selector below. The commands describe a future reviewed native run; this
change was validated with checkpoint-free CPU/mock tests and C++ syntax.

```sh
run="$(mktemp -d "$PWD/target/q54-fresh-tail.XXXXXXXX")"
mkdir -m 700 "$run/scratch"
PYTHONPATH="$PWD/python:$PWD" "$PYTHON_BIN" -Bs - "$run" <<'PY'
from pathlib import Path
import sys
from examples.benchmarks.openfhe_fixed_upstream import generated_fresh_tail

root = Path(sys.argv[1])
plan, fixture = generated_fresh_tail()
(root / "provider.plan").write_bytes(plan)
(root / "client.fixture").write_bytes(fixture)
PY
PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$PYTHON_BIN" -Bs -m examples.benchmarks.openfhe_fixed_upstream \
  --generated-q54-fresh-tail-probe "$PROBE" \
  --provider-plan "$run/provider.plan" --client-fixture "$run/client.fixture" \
  --scratch "$run/scratch" --timeout 2700
```

`PROBE` is the freshly built `pllm-openfhe-refresh-probe`, and `PYTHON_BIN`
is the existing absolute venv interpreter. This is a local, Darwin-only
control with one evaluator thread. The command's 2,700 s scope includes
CPU preparation, role execution and retirement and reserves 30 s for
cleanup. It retains the full-arm resource envelope, with 256 KiB extra
workspace plus 25% margin: 7,893,949,380 B estimated peak, 9,219,388,914 B
launch availability, 1 GiB ongoing availability, 8 GiB sampled aggregate
RSS, normal pressure, no swap growth, and a 3 GiB scratch floor. The
fresh-tail key, residual/reply spool and artifact estimate is 1,983,449,968 B
before small binding/metadata overhead; the retained conservative floor
charges 3,159,137,322 B including the separate client fixture. No native
allocation or duration for this control has been measured.
