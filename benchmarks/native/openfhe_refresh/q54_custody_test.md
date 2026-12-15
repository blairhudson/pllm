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

Mode 8 also exercises the raw degree-two K44/V25 pair in its own v2
digest domain. The records occupy 92,274,696 and 52,428,808 bytes in order.
The fixture checks round trips, rejects a reduced V24, swapped or aliased
owners, and checks quarantine on malformed V25 and between-pass mutation.
The linked run at `ddb30561` covers these controls (see “Raw-prefix
linked results” below). The original result predates the raw pair.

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

## Build the probe or linked fixtures

Build the runnable Q54 probe with the [standard serial build](README.md#build-the-serial-probe).
The no-key C++ fixtures are separate executables. To build one on Darwin arm64,
run this from the same checkout with `OPENFHE_INSTALL` pointing to the serial
OpenFHE 1.6.1 install:

```sh
set -e
umask 077
fixture=q54-parser # or q54-custody
case "$fixture" in
  q54-parser) fixture_source=q54_parser_test.cpp; define=PLLM_OPENFHE_Q54_REPLY_TEST ;;
  q54-custody) fixture_source=q54_custody_test.cpp; define=PLLM_OPENFHE_Q54_CUSTODY_TEST ;;
  *) exit 1 ;;
esac
src="$PWD/benchmarks/native/openfhe_refresh"
install="${OPENFHE_INSTALL:?set OPENFHE_INSTALL to the serial install}"
inc="$install/include/openfhe"
mkdir -p target
run="$(mktemp -d "$PWD/target/$fixture.XXXXXXXX")"
mkdir "$run/scratch"
bin="$run/$fixture"
timeout -k 10 600 xcrun clang++ -arch arm64 -O3 -DNDEBUG -std=c++17 \
  "-D$define" -isystem "$inc" -isystem "$inc/core" -isystem "$inc/pke" \
  -isystem "$inc/binfhe" "$src/$fixture_source" "$src/eval_key_ingress.cpp" \
  "$install/lib/libOPENFHEpke_static.a" "$install/lib/libOPENFHEbinfhe_static.a" \
  "$install/lib/libOPENFHEcore_static.a" -o "$bin"
```

Both translation units use the fixture's define. A normal probe build uses
neither. Before linked fixture execution, record the commit, inspect the
executable with `file` and `otool -L` (arm64 and only system dylibs), and
bind its digest as `REVIEWED_BINARY_SHA256`. Use the checkout and its commit
and tree for the run's `REVIEWED_SOURCE`, `REVIEWED_COMMIT`, and `REVIEWED_TREE`.
Set `PYTHON_BIN` to the existing absolute venv interpreter path.

For `check_generated_q54_value_masks`, use `fixture=q54-parser` with
`PLLM_OPENFHE_Q54_REPLY_TEST` only; the allocation fixture will refuse this
selector. Freeze and review a single source commit and tree that contain both
the selector in `q54_parser_test.cpp` and its new `q54_mask_bound.h`; an
older parser artifact cannot run it. The two compiled translation units are
`q54_parser_test.cpp` and
`eval_key_ingress.cpp`. Their ordinary repository include closure includes
`provider_probe.cpp`, `eval_key_ingress.h`, `pipe_admission.h`,
`key_call_cursor.h`, `q54_projection.h`, `q54_rms_rounding.h`,
`odd_root_bound.h`, `q54_mask_bound.h`, `q54_parser_delayed_reply.inc` and
`q54_parser_refined.inc`, all in this directory. Review the masks against
`examples/benchmarks/openfhe_q54_repack_support.py` at that same pin; it is a
geometry reference, not a build or runtime input.

For fresh linked validation, bind the selected Xcode toolchain/SDK and the
actual serial native64 OpenFHE 1.6.1 install (headers and all three static
archives, upstream commit `b59e1f291965f14fbee5172cd83a20f5b856204f`).
Retain a private link map (`-Wl,-map,"$run/$fixture.map"`) and bind it with
the fresh arm64 executable. The supervised run also depends on the frozen
checkout's `examples/benchmarks/openfhe_ckks_continuation.py` and
`python/pllm/runtime/benchmark_resources.py`, their transitive imports
(including `host_swap.py`), and the reviewed venv with NumPy and psutil.
Verify import origins with the run environment; the full commit/tree pins
cover repository imports, so exclude shadowing files in the import roots.
Keep the source, toolchain, install, venv, executable and link map frozen;
recheck their identity after retirement before releasing the exclusive slot.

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

For the parser and RMS rounding selectors, prepare the generated inputs in the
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

For the original eight alignment sites, set `selector=check_generated_q54_rms_alignment`.
For the public rounding check, set `selector=check_generated_q54_rms_rounding`.
Both read only the pinned provider plan. In the rounding check each of the 102 input RMS
sites uses a synthetic two-component operand with constant coefficients on
opposite sides of the centered rounding boundary. The evaluator's in-place
stock drop must preserve retained backing and agree with the observer's Q0
quotients. A changed second-component word must fail. This checks linkage
and scale metadata, not the distribution of live encrypted errors.

For the refined schedules, generate the two plans in a **fresh** pytest
directory (pytest clears its base directory):

```sh
test ! -e "$run/refined"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  "$PYTHON_BIN" -m pytest -q tests/test_openfhe_q54_refined_parser.py --basetemp "$run/refined"
```

The two refined parser selectors validate all three phases. The corresponding
`rms_alignment` selectors also require the same ordered alignment schedule in
each phase before replaying its 23 sites once against stock OpenFHE. They
compare the explicit clone path in operand order, including SSA45's right
operand, using synthetic RNS values without keys. This does not measure
encrypted error or the live evaluator's peak memory.

The prefix, tail and reply retirement checks create synthetic RNS operands in
the fixture. These and the value-mask check take no positional inputs. Set
only the separately granted selector:

```sh
selector=check_generated_q54_prefix_boundaries
```

```sh
selector=check_generated_q54_tail_boundaries
```

```sh
selector=check_generated_q54_reply_retirement
```

```sh
selector=check_generated_q54_value_masks
```

For the value-mask selector, pass only the selector (`argc == 2`); skip both
input-generation recipes. It needs no provider plan, client fixture, refined
plan, checkpoint, model, or keys. It is intended to check the stock
`MakeCKKSPackedPlaintext` encoding of all 15 public V source masks in the
generated 4/1/1 geometry, at source coordinates before rotation. The Q25
plaintext uses `A25 = 0x1.00013cce3fb06p+42` and the binary64 correction
`A25 / A44 = 0x1.000076c62d99ap+0` for the Q44 source scale
`A44 = 0x1.0000c607b635ep+42`.

Require a routing oracle independent of `q54_projection.h`. For each
destination `32*f + d` in the first half, compute
`token = (d / 4 + d % 4) % 8` with integer division and
`append = prefix - rows`. Keep exactly the destinations with
`append <= token < prefix`. Their source is `32*f + 4 + token - append`
and their mask offset is `32 + token - append - d`. Require these exact
offset sets for the three phases, and check each destination's assignment
to its offset:

| Phase `(rows, prefix)` | Expected offsets |
| --- | --- |
| `(4, 4)` | `{3, 6, 9, 23, 26, 29, 32}` |
| `(1, 5)` | `{16, 19, 22, 25}` |
| `(1, 6)` | `{12, 15, 18, 21}` |

All eight single-row masks have identical source support. Check exact
destination/source pairs and offset assignments separately from encoding the
mask, and require a corrupted assignment or support to be refused. Require
all 25 canonical basis limbs to agree coefficient by coefficient after
centering; test the `4096 / A25` slot-error bound with off-subring and
over-cap corruption controls. This is a key-free encoding and routing
check; encrypted accuracy, prefix execution and evaluator resource fit
remain separate.

At detached `9ab155e8`, the supervised arm64 build against serial OpenFHE
1.6.1 exited zero with exactly `PASS check_generated_q54_value_masks`.
All 15 masks passed the route, limb and root checks, including the rejection
controls. Peak sampled aggregate RSS was 414,629,888 bytes; minimum available
memory was 15,371,829,248 bytes. Pressure stayed normal, with zero swap-used
and Mach swapout growth. Retirement, empty scratch and post-run pins passed.

Run only the selected check under the same isolated-group observer.
The executable and any input files are verified before launch and after
retirement, while the observer is still active. Native stdout stays
private until retirement and terminal acceptance; require exactly
`PASS <selector>` with one terminating LF and the resource report.
Stop on pin, preflight, status, retirement or scratch mismatch.

The value-mask check keeps the same `/usr/bin/timeout -k 10 600` watchdog,
100 ms resource sampling, 9,219,061,234 B launch floor, 1 GiB ongoing
reserve, 8 GiB aggregate sampled RSS cap, normal pressure, zero swap-used
and Mach swapout growth, and 3 GiB scratch disk floor. Require exit zero,
anchored reap, process-group absence (`ESRCH`), empty private scratch and
monitor join before terminal acceptance. Require native stdout to be exactly
`PASS check_generated_q54_value_masks` followed by LF and EOF.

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
if selector in ("check_q54_generated_parser", "check_generated_q54_rms_rounding",
                "check_generated_q54_rms_alignment"):
    inputs = (
        (run / "inputs/provider.plan", "836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd"),
        (run / "inputs/client.fixture", "98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745"),
    )
    if selector != "check_q54_generated_parser":
        inputs = inputs[:1]
elif selector in ("check_generated_q54_refined_parser", "check_generated_q54_refined_k1_rms_alignment"):
    inputs = ((run / "refined/refined.plan", "defe6d23385dcea82a950f83b6ec422387a8deb6f239caeff9f84a1e2a5adf69"),)
elif selector in ("check_generated_q54_refined_k4_parser", "check_generated_q54_refined_k4_rms_alignment"):
    inputs = ((run / "refined/refined_k4.plan", "845d2755b0de13c06073515a7dd25978a6ef4f283687a9fd949be0ed73ca4bec"),)
elif selector in ("check_generated_q54_prefix_boundaries", "check_generated_q54_tail_boundaries",
                   "check_generated_q54_reply_retirement", "check_generated_q54_value_masks"):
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

### Refined generated parser and alignment results

At `118f0ca8`, both refined plans passed all three parser phases and
matched stock OpenFHE at all 23 alignment sites per profile, including
the right operand at SSA45. The original eight-site control also passed.
The five key-free selectors ran serially under the supervisor above.

| Selector | Sampled aggregate RSS peak (B) | Minimum available (B) |
| --- | ---: | ---: |
| `check_generated_q54_refined_parser` | 366,804,992 | 13,720,977,408 |
| `check_generated_q54_refined_k4_parser` | 391,004,160 | 13,807,386,624 |
| `check_generated_q54_rms_alignment` | 1,295,777,792 | 13,568,458,752 |
| `check_generated_q54_refined_k1_rms_alignment` | 1,035,321,344 | 13,500,186,624 |
| `check_generated_q54_refined_k4_rms_alignment` | 1,056,768,000 | 13,358,137,344 |

Each returned the exact `PASS` line and exited zero. Swap used and
swapouts showed no growth. All children retired and scratch was empty.
These synthetic operands test alignment arithmetic, not trained encrypted
accuracy or live evaluator memory.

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

### Raw-prefix linked results

At `ddb30561c08a2a9897cc16b96db9c3d941d43a27` the following Darwin arm64
fixtures linked against stock OpenFHE 1.6.1. Each exited zero with its
exact terminal PASS line, clean supervised retirement, empty private
scratch and no increase in swap used or Mach swapouts.

| Selector | Peak sampled RSS (B) | Minimum available (B) |
| --- | ---: | ---: |
| `check_q54_ciphertext_custody` | 582,352,896 | 10,849,648,640 |
| `check_generated_q54_prefix_boundaries` | 1,100,775,424 | 12,320,735,232 |
| `check_generated_q54_value_masks` | 414,318,592 | 12,943,081,472 |
| `check_generated_q54_raw_prefix_allocations` | 1,170,079,744 | 11,470,241,792 |

The last selector used public synthetic operands. Its 6/9/8 windows
covered three K44/V25 prefixes. The two seals allocated no coefficient
limbs; each restore allocated 138. The raw adds allocated none. Each
phase cloned and dropped K and V once, then retired the raw pair before
import with 306 ciphertext limbs held. The largest arithmetic upper
bound was 150,056,612 B at restore (416 MiB cap). Stock calls used no
HYBRID limbs; their largest HYBRID metadata bound was 80,864 B at seal.

Each isolated import occupied exactly the 296 MiB shared coefficient
slot. Arithmetic covered another 3,226,676 / 3,226,676 / 3,226,308 B
respectively. Peak aggregate scratch was 313,605,172 B. In all phases
the last stock call finished before repack key retirement, then import
started and finished, and the imported key expired before phase release.
This covers one key read per phase, not registry replacement, full
evaluator residency or encrypted accuracy.

The initial external check omitted the persistent audit charge on raw
adds. Independent review of the same stdout verified all 23 windows,
phase ordering, terminal PASS and post-run pins. For example, the K add
charged 88 MiB of limbs + 3,163,572 B fixed + 2,113,536 B persistent
audit + 75,792 B metadata = 97,627,588 B. Seal and isolated import omit
the extra audit charge. No native rerun was needed.

### Linked stage-key replacement

At `8dd01251dd96c659182d7b906b5aa824f614b336`, the allocation parser
linked against stock OpenFHE 1.6.1 on Darwin arm64. The no-operand
`check_generated_q54_registry_allocations` selector passed all 15
`ContinuationKeys` stage transitions using nine synthetic marked records
of 296 MiB each. Retained keys kept their owners and limb generations;
discarded keys retired before the first replacement allocation. The
fixture checked held ciphertext backing, serial imports, owner and order
controls, final registry removal and destruction. It exercised the
generated stage handoffs, not encrypted arithmetic or K4 residency.

| Phase | Record reads | Of which reloads |
| --- | ---: | ---: |
| Prefill | 16 | 7 |
| Decode 1 | 10 | 10 |
| Decode 2 | 10 | 10 |

The import slot peaked at 310,378,496 B. QKV entered with seven keys
and 92 held limbs in every phase, giving the largest coefficient charge
(2,269,118,464 B) and measured ledger peak (2,272,482,692 B). Its joint
arithmetic upper bound was 3,164,892 B fixed + 200,656 B metadata +
2,113,536 B persistent RMS audit = 5,479,084 B under the 416 MiB cap.

The native supervisor accepted exit zero, full retirement and empty
scratch. Sampled aggregate RSS peaked at 2,734,981,120 B; minimum
available memory was 11,162,025,984 B. Swap used and Mach swapouts
did not increase. A separate post-run check failed by using the full
139-entry reservation for the 73-entry RMS ledger. Ingress measured
3,163,572 B fixed + 1,024 B metadata = 3,164,596 B. Independent review
of the same output verified all 19 sites, three phase totals, summary
and exact terminal PASS with LF and EOF. No native rerun was needed.

### Linked sealed K4 parser, RMS rounding and allocations

At `037e6c26c57dc24192ddb22b3f09b193019fc355`, all three selectors
passed serially with stock OpenFHE 1.6.1 on Darwin arm64. Each read the
same 107,290,886-byte generated K4 PRE64 provider plan (SHA-256
`3081d61d21e1a61e657fb7646b489f9f95eb3c4031f668ec5c1505846174efea`).
Each exited zero with exact terminal PASS, normal pressure, no growth
in swap used or Mach swapouts, clean retirement and empty scratch.

| Selector | Peak sampled aggregate RSS (B) | Minimum available (B) |
| --- | ---: | ---: |
| `check_generated_q54_k4_sealed_parser` | 759,300,096 | 11,441,864,704 |
| `check_generated_q54_k4_rms_rounding` | 727,973,888 | 11,401,494,528 |
| `check_generated_q54_k4_rms_allocations` | 2,322,251,776 | 11,088,625,664 |

The key-free parser checked the whole wire but retained only RMS programs
and QKV diagonals. Rounding replay checked 55 drops per phase (165 total)
on public synthetic operands, including the right operand at SSA45.
The allocation fixture measured 7/6/7 windows at SSA43 (widest aligned
product), SSA45 (right alignment) and SSA73 (most live limbs), respectively.
All 5,270 journal rows retired.

Both independent scratch bounds peaked at SSA43 in stock in-place
relinearization. Arithmetic charged 363,855,872 B of limbs + 3,164,172 B
fixed + 2,113,536 B persistent audit + 144,432 B metadata = 369,278,012 B
under 416 MiB. HYBRID charged 223,346,688 B of limbs + 144,432 B metadata
= 223,491,120 B under 296 MiB. These synthetic windows do not establish
full evaluator residency or encrypted K4 accuracy.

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

For the optional Rust role-shape check, build the test executable using the
adapter and variables from the [standard serial build](README.md#build-the-serial-probe):

```sh
PLLM_OPENFHE_PROBE_LIBDIR="$run/adapter" PLLM_OPENFHE_LIBDIR="$install/lib" \
  CARGO_TARGET_DIR="$run/cargo" rustup run 1.85.1 cargo test --offline --locked \
  --release -j 1 --manifest-path "$src/Cargo.toml" --bin pllm-openfhe-refresh-probe --no-run
```

Bind the Rust test artifact before running it with
`--exact generated_q54_role_tests::only_exact_role_shapes_are_accepted`
and use the supervised `fixture=q54-parser` selectors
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

Build the probe with the standard serial recipe and build a `q54-parser`
fixture for the no-key controls. Bind each executable for its run. Run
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

Use a reviewed checkout and the [standard serial build](README.md#build-the-serial-probe).
Use the resulting probe for the fresh-tail selector below. The build and
encrypted run are separate; bind the exact probe executable and run with
the resource policy below.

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
charges 3,159,137,322 B including the separate client fixture.

#### First encrypted fresh-tail attempt

One local generated 4/1/1 attempt used frozen source `35fa1632` and probe
SHA-256 `39f8f399a7016035dcb48256959f5edbdfd30d3f57bb3338352e8b030d887c80`.
The pinned inputs and executable matched before and after the run. The
supervisor finished with exit status 1 and empty stdout: it observed a
nonzero child exit during duplex transfer and raised `generated Q54 role
exit failed`. The launcher discards role stderr and did not identify the
failed role or its exit status. Scratch was empty and no probe process
remained after supervisor exit; successful role retirement and result EOF
were not established. Host swap used was unchanged at the two endpoint
checks (2,003.81 MiB); no sampled RSS, continuous pressure or Mach swapout
verdict was published.

No 24,576-slot assessment, RMS/MLP/padding verdict or phase error
components were published. The complete numeric miss in `ea425dec` remains
the full-arm baseline; this refusal cannot distinguish upstream history
from tail error. The failed run was retained without retry.

Static follow-up on `35fa1632`: Python pins and rewinds the 3,640,120-byte
fresh-tail plan, and Rust passes the fresh-tail selector into the C++
evaluator. The evaluator's descriptor check nevertheless requires the
107,584,483-byte full-arm plan before reading either plan or sending
admission. This deterministically refuses the pinned fresh-tail input;
the retained supervisor output cannot identify which child's nonzero exit
it observed. The descriptor and payload checks now use the same
selector-specific length. Read-only regular file, zero offset, payload pin,
and EOF checks remain required.

The supervisor now reports the role and signed status of an exactly reaped
nonzero exit. That status identifies the observed exit; a peer can fail
because its counterpart closed a pipe. Pipe and EOF failures do not imply a
role exit. Role stderr remains discarded.

#### First complete encrypted fresh-tail control

One local generated 4/1/1 run used frozen source `93d0a268` and the serial
probe SHA-256 `c34eb5fd4f614f37d90b9ab68fc9971cc6b42b4b5bd3039ecab36ebc19e8c365`.
The no-key reply-retirement selector first passed the two plan descriptor
lengths and refusal checks. The encrypted control exited zero with empty
stderr. Both roles exited zero, result EOF and retirement were verified,
and scratch was empty with no probe processes remaining. Source, probe and
both input pins matched before and after.

All 24,576 terminal slots were finite and checked (8,192 per phase). Every
active RMS row and every all-slot MLP gate passed. MLP padding exceeded
`1e-7` in all three phases, so the accepted report is a numeric miss
(`numeric_pass: false`).

| Phase (prefix, rows) | Active RMS relative L2, row order (limit `1e-7`) | Max MLP absolute, all slots (limit `5e-5`) | RMS padding max (limit `1e-7`) | MLP padding max (limit `1e-7`) |
| --- | --- | ---: | ---: | ---: |
| (4, 4) | 1.85702e-8, 1.86075e-8, 1.17622e-8, 9.50183e-9 | 1.61626e-7 | 1.03078e-8 | 1.55855e-7 |
| (5, 1) | 1.04317e-8 | 1.65625e-7 | 8.99142e-9 | 1.45344e-7 |
| (6, 1) | 1.22985e-8 | 1.46773e-7 | 8.29158e-9 | 1.46773e-7 |

Against both ideal and clear replay, the MLP padding maximum occurred in
columns 4–31 in every phase. Inactive neighbors also exceeded the gate in
prefixes 5 and 6 (maxima `1.11402e-7` and `1.44347e-7`). Across active rows,
the largest RMS orthogonal relative error fell from `1.78917e-8` against
ideal to `7.15536e-9` against clear replay; MLP orthogonal relative error
peaked at `3.45721e-6` against ideal and `3.32740e-6` against clear replay.

The full arm in `ea425dec` missed RMS on every active row (phase maxima
`1.27226e-7`, `1.44767e-7`, `1.47965e-7`), RMS padding at prefix 4, and MLP
padding at prefixes 4 and 5. Both arms passed the all-slot MLP gate. Fresh
ingress removed the observed RMS misses in this draw but reproduced a
terminal failure through MLP padding without any live upstream ciphertext
history. One draw per arm cannot attribute the RMS difference or padding
failure to a single mechanism.

Preparation took 0.827 s and work plus assessment 95.36 s (full arm:
0.379 s and 1,298.0 s). Pre-final 100 ms samples measured 4,257,218,560 B
peak aggregate RSS (full arm: 5,850,202,112 B), minimum available memory
13,693,501,440 B, normal memory pressure, and zero growth in swap used or
Mach swapouts (92,303,285 pages at both endpoints). The accepted aggregate
report is retained under `target/q54-fresh-tail-93d0a268.DtXQzJHP/stdout.json`.

#### Clear lane-support discriminator

`test_generated_tail_lane_support` in `tests/test_openfhe_q54_fresh_tail.py`
replays the pinned pre64 RMS records and serialized BSGS/SiLU suffix
with clean inputs and signed dyadic poison in every inactive column.
It covers four active rows at prefill and one at each decode. It also
injects poison directly at the MLP input so the projection masks are
tested independently of RMS. The independent dense oracle projects
every input lane, including poison, then applies the schedule's output
masks; the unmasked gate has nonzero output in the poisoned lanes.

RMS rotations (`32`, `64`, `256`, `512`, `2048`, with logical `1024`
implemented as two `512`s) and BSGS baby/giant rotations (`32`, `256`)
can move poison between features within a column, never across columns.
RMS pointwise operations may retain or create values within inactive
columns internally; the affine and terminal gamma masks remove inactive
support at their outputs. Active RMS values are bit-identical with and
without poison at every record. Gate/up projection masks remove MLP
input poison; SiLU is slotwise and maps zero to zero, the gated product
is slotwise, and the down projection masks its output. The clear MLP
delta has exact zero padding in both cases. The separately checked
pre-add skip keeps its original support: the clean skip has zero
padding, and the deliberately poisoned skip passes through the unmasked
final add unchanged. No cross-column clear support leak was observed.
This replay omits CKKS encoding, ciphertext arithmetic error and decode
noise.

#### Next generated-only decode discriminator

On an authorized encrypted fresh-tail run, keep the existing single
normal REAL decrypt per RMS/MLP reply and the same 24,576-slot gates.
Capture the terminal ciphertext's actual `GetScalingFactor()` before
`Decrypt`; after a successful call read `plaintext->GetLogError()` and
use the same `GetRealPackedValue()` already used for assessment. Stage
only aggregate values per phase and terminal: actual scale, log-error,
and padding RMS separately for inactive neighbors and columns 4–31.
Release these with the accepted report after the existing transcript,
EOF, retirement and resource checks. No additional decrypt, execution-mode
change, raw slot logging, or key logging.

OpenFHE v1.6.1's `CryptoContextImpl::Decrypt` copies the actual scale,
level, degree and slot count and calls `Decode` before returning the
plaintext. The multi-tower Q10 and Q2 replies use the `Poly` decode path:
FLEXIBLEAUTO rescales coefficient values by `2^p / actual_scale`
before estimating the imaginary-component deviation, where `p` is the
configured encoding plaintext modulus (42 here). Normal REAL decode
floors that deviation, multiplies it by `sqrt(CKKS_M_FACTOR + 1)`, adds
Gaussian noise, and stores `L = round(log2(stddev * sqrt(2 * slots)))`
as `GetLogError()`. Compare the rounded complex slot proxy `2^(L - 42)`
and its estimated injected real-only RMS `2^(L - 42) / sqrt(2)` with the
measured padding RMS against the clear tail. `2^L` is already measured
on the `2^42` scale, so dividing it by the actual scale would be incorrect.
Agreement in magnitude would be consistent with REAL decode noise; excess padding
would motivate checking pre-decode error. The rounded aggregate is
neither a per-lane bound nor a separation of error sources.

The dormant host opt-in `--generated-q54-fresh-tail-diagnostics` requires
`--generated-q54-fresh-tail-probe`. Both roles use
`--generated-q54-fresh-tail-diagnostics-v1`, which binds a distinct selector
byte to the existing fresh-tail session. The private client result appends
96 bytes after the existing 196,608 slot bytes: six little-endian
`<diBBBB>` records carrying actual scale, signed integral `L`, version 1,
zero-based phase, terminal (0 RMS, 1 MLP), and level (44 RMS/Q10, 52 MLP/Q2).
Records must arrive in phase-major RMS/MLP order, followed by EOF.
The supervisor charges the trailer and report workspace and checks scratch
emptiness, role exits and retirement before publication. Only aggregate
comparisons reach JSON. Default full and fresh-tail result frames are
unchanged.

#### First staged native diagnostic attempt

At frozen source `d9c9cda74621529a71454ae3eb21686503948d1f`, the serial
OpenFHE 1.6.1 adapter and locked, offline Cargo 1.85.1 Release probe and
Rust test executable built successfully. The launch script stopped with
exit 1 before running the Rust role-shape test: its executable glob
matched both the Cargo probe and the test executable, failing the
single-match assertion. Cargo had printed the exact test artifact
`release/deps/pllm_openfhe_refresh_probe-8ea0e990a95942d7`.

No native test or encrypted control ran. The post-stop process check
found no matching native build or Q54 processes. The two parser checks,
all six decode comparisons, resource acceptance and the 24,576-slot
numeric verdict remain unmeasured for this diagnostic attempt.

#### Completed native diagnostic draw

The renewed local slot reused the Release probe from the same clean detached
`d9c9cda74621529a71454ae3eb21686503948d1f` source (probe SHA-256
`affb8dc21e278c41b746a439a52574315a5c4009db5cefa7df29197a64faa4aa`).
A setup-only inode check initially stopped continuation: Cargo's two probe
copies had distinct inodes and identical bytes. Continuation used the retained
paths and SHA-256 hashes. The exact Rust role-shape filter passed one test.
The supervised parser and reply retirement checks each returned their exact
PASS and EOF, with sampled peak RSS of 813,449,216 B and 595,804,160 B,
respectively, and zero swap growth.

One generated fresh-tail run with `--generated-q54-fresh-tail-diagnostics`
exited 0 after 102.13 s of measured execution. Both roles retired cleanly,
result EOF was accepted, scratch was empty, and the probe and input hashes
matched before and after. The unchanged 2,700 s deadline, 9,219,399,514 B
launch floor, 1 GiB ongoing floor, 8 GiB sampled RSS cap, normal pressure,
flat swap and 3 GiB scratch floor passed. Peak sampled RSS was 3,984,506,880 B;
minimum sampled availability was 13,701,267,456 B. Swap use and Mach swapouts
showed zero growth.

Padding RMS below is measured against the clear tail. In all phases the RMS
terminal was level 44 with actual scale `4398263727885.797` and `L=14`; the
MLP terminal was level 52 with actual scale `4398312280927.176` and `L=18`.

| Prefix | Terminal | Estimated REAL RMS | Inactive neighbors | Columns 4–31 |
| --- | --- | ---: | ---: | ---: |
| 4 | RMS | 2.634e-9 | — | 3.162e-9 |
| 4 | MLP | 4.215e-8 | — | 5.221e-8 |
| 5 | RMS | 2.634e-9 | 2.504e-9 | 2.449e-9 |
| 5 | MLP | 4.215e-8 | 4.705e-8 | 5.004e-8 |
| 6 | RMS | 2.634e-9 | 2.472e-9 | 2.435e-9 |
| 6 | MLP | 4.215e-8 | 5.140e-8 | 4.967e-8 |

Prefix 4 has no inactive neighbors. Observed RMS was 0.92–1.24× the
estimated REAL RMS across populated groups, consistent with decode noise at
this scale in this draw. This agreement does not attribute padding error to
decode noise or separate it from pre-decode error.

**Numeric verdict: fail.** All 24,576 terminal slots were checked. All six
active RMS rows and all three all-slot MLP gates passed unchanged thresholds
(`1e-7` relative L2 and `5e-5` max absolute error, respectively). RMS padding
passed in every phase; MLP padding max absolute values were `2.087e-7`,
`1.818e-7`, and `1.917e-7` against the unchanged `1e-7` limit.

#### Balanced MLP diagnostic: generated CPU evidence

`--generated-q54-fresh-tail-balanced-mlp` requires
`--generated-q54-fresh-tail-probe` and is exclusive with the baseline
diagnostics flag. Both roles use `--generated-q54-fresh-tail-balanced-mlp-v1`.
Admission byte 4 enters the epoch confirmation and private reply transcript.
The evaluator authenticates and parses the original 3,640,120 B provider
plan through exact EOF, then applies checked, reversible `ldexp(+2)` to up
and `ldexp(-2)` to the already-folded down table in place once. Gate/3 and
SiLU/2 are unchanged. The 98,304 B fixture, keys, masks, operations, levels,
resource caps and gates are unchanged. The client still performs six private
REAL decrypts and uses the existing 196,608 B result plus 96 B trailer;
the supervisor publishes aggregate diagnostics only after EOF, successful
exits, retirement and cleanup.

The 42-bit rounded CPU replay checked all 24,576 slots against the unchanged
dense ideal. RMS was bit-for-bit unchanged; the largest MLP change from
baseline was one `2^-42` quantum (`2.274e-13`) and the largest MLP ideal
error was `3.580e-8`. Normal padding was exactly zero. Poisoned-input BSGS
replay agreed with the independent dense projection and preserved active
lanes; injected skip poison survived only the unmasked residual add.
Maximum absolute gate, up and folded down coefficients after the transform
were `0.010416667`, `0.125` and `0.015625`, within the existing magnitude-2
envelope.

The OpenFHE v1.6.1 native64 prime-generation schedule gives Q3 limb bit
lengths **60, 43, 43**; the selector checks them on the native context
before scaling the tables. The CPU estimate uses a 143-bit Q3 modulus floor
(sum of limb lengths minus one per limb), scale below `2^43`, a full
`2^17` inverse-embedding factor and one rounding bit. Minima over all
three phases were 320.77 bits of signed coefficient margin at the Q10 up
accumulation, 79.33 at the Q4 gated product, 38.63 at the Q3 down
accumulation (including partial BSGS sums), and 43.98 at the Q2 skip add.
These are ideal-coefficient headroom estimates, not ciphertext-noise bounds.

If error already present in the gated product dominates after down
projection and does not itself grow with the up gain, the quarter-sized
down coefficients should lower the MLP `GetLogError` from `L=18` to `L≤16`.
Down encoding error, downstream giant-rotation/key-switch error, final
rescale error and skip error are not attenuated by this change. Neither
the `L` prediction nor the encrypted padding gate has been tested for this
selector. Horner is deferred.

#### Balanced MLP native qualification stopped in parser setup

Frozen `3a91c735864d2249ae0ffa752ae67836b3f489cb` built with serial
Release CMake, the pinned static OpenFHE v1.6.1 install, and locked offline
Cargo 1.85.1 Release `-j 1`. The exact Cargo-reported
`pllm_openfhe_refresh_probe-96fb83a4801b0535` test executable ran
`generated_q54_role_tests::only_exact_role_shapes_are_accepted`: 1 passed,
0 failed. The linked arm64 `q54-parser` fixture also built successfully
(SHA-256 `e1fb0c0ed78b4772e58f9113b79ce3009bcd6e5de82035d2aae6272c7725e47b`).

Parser input preparation wrote both generated files with matching pinned
digests, then exited 1: the command piping the documented Python snippet
included its closing `PY` delimiter, which Python treated as an undefined
name. The command stopped before making the inputs read-only or launching
either parser selector. Scratch was empty and the native process scan was
clear. The encrypted command did not run; numeric and resource verdicts
are unavailable. The stopped attempt was not retried.

#### Balanced MLP: completed generated native qualification

Under a new local grant, the retained Release binaries from `3a91c735`
were reused without rebuilding or repeating the Rust test. Both supervised
no-key selectors exited zero with exact `PASS` lines, LF and EOF:
`check_q54_generated_parser` with both pinned, read-only fixtures and
`check_generated_q54_reply_retirement` with no inputs. Sampled RSS peaked
at 805,240,832 B and 591,118,336 B respectively, with clean retirement.

One local `--generated-q54-fresh-tail-balanced-mlp` draw exited zero in
101.32 s measured execution. Both roles retired, result EOF was accepted,
scratch was empty, and probe/input hashes matched before and after.
**Resource verdict: pass.** Under the unchanged 2,700 s deadline,
9,219,399,514 B launch floor, 1 GiB ongoing floor, 8 GiB sampled RSS cap,
and 3 GiB scratch floor, peak sampled RSS was 4,213,555,200 B and minimum
sampled availability was 13,221,658,624 B. Pressure stayed normal, with
zero growth in both swap use and Mach swapouts.

**Numeric verdict: pass.** All 24,576 slots were checked. Every active RMS
row passed `1e-7` relative L2; both padding gates passed `1e-7` absolute;
every all-slot MLP gate passed `5e-5` absolute.

| Prefix | Max active RMS relative L2 | RMS padding max | MLP padding max | All-slot MLP max error |
| --- | ---: | ---: | ---: | ---: |
| 4 | 1.876e-8 | 1.009e-8 | 4.401e-8 | 1.408e-7 |
| 5 | 1.135e-8 | 1.082e-8 | 4.103e-8 | 1.430e-7 |
| 6 | 1.336e-8 | 1.095e-8 | 4.527e-8 | 1.391e-7 |

At the same level (52) and actual MLP scale (`4398312280927.176`), all
three MLP terminals reported `L=16` versus baseline `L=18`; estimated REAL
slot RMS was `1.054e-8` versus `4.215e-8`. Observed MLP padding RMS against
the clear replay:

| Prefix | Inactive neighbors, balanced / baseline | Columns 4–31, balanced / baseline |
| --- | ---: | ---: |
| 4 | — | 1.107e-8 / 5.221e-8 |
| 5 | 1.150e-8 / 4.705e-8 | 1.117e-8 / 5.004e-8 |
| 6 | 1.174e-8 / 5.140e-8 | 1.126e-8 / 4.967e-8 |

RMS terminals stayed at `L=14`. These are separate draws on the same
generated fixture; the comparison does not establish causation or
repeatability.

#### Balanced MLP: three additional generated draws

Three of three additional serial draws were attempted and passed, for four
passing balanced draws on this fixture including the qualification above.
The same frozen `3a91c735` Release probe and pinned 4/1/1 inputs were used
with a fresh private workspace each time. Each invocation launched new
client and evaluator processes on new pipes. The client calls
`context->KeyGen()` after admission, generates evaluation keys from the new
secret, and binds the request and private reply to that session. Freshness
was verified from this execution path without collecting keys, key tags,
or session identifiers.

Each draw checked all 24,576 slots and passed the same active RMS, two
padding, and all-slot MLP gates. Both roles and the supervisor exited zero,
result EOF was accepted, and retirement and empty scratch were verified
before the next draw. Probe and input hashes matched before and after.
All resource gates above passed, including normal pressure and zero
growth in both swap use and Mach swapouts.

| Additional draw | Active RMS relative L2 range | All-slot MLP max error range by phase | Execution (s) | Peak sampled RSS (B) | Min. sampled available (B) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.251e-9–1.829e-8 | 1.892e-7–2.070e-7 | 103.82 | 4,225,040,384 | 13,130,301,440 |
| 2 | 8.044e-9–1.919e-8 | 1.455e-7–1.555e-7 | 105.65 | 4,000,825,344 | 12,284,755,968 |
| 3 | 9.726e-9–1.875e-8 | 1.734e-7–1.892e-7 | 101.10 | 3,835,740,160 | 13,691,764,736 |

All nine MLP terminals met `L≤16` (`L=14–15`, versus baseline `L=18`
and estimated REAL RMS `4.215e-8`). Observed MLP padding RMS is against
the clear tail. Prefix 4 has no inactive neighbors.

| Draw | Prefix | MLP L | Est. MLP REAL RMS | Observed MLP neighbors RMS | Observed MLP cols. 4–31 RMS | RMS padding max | MLP padding max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 15 | 5.268e-9 | — | 5.256e-9 | 1.340e-8 | 2.164e-8 |
| 1 | 5 | 14 | 2.634e-9 | 2.891e-9 | 2.834e-9 | 7.616e-9 | 1.182e-8 |
| 1 | 6 | 14 | 2.634e-9 | 2.926e-9 | 2.858e-9 | 8.353e-9 | 1.086e-8 |
| 2 | 4 | 15 | 5.268e-9 | — | 4.985e-9 | 1.082e-8 | 2.050e-8 |
| 2 | 5 | 14 | 2.634e-9 | 3.563e-9 | 3.489e-9 | 8.489e-9 | 1.282e-8 |
| 2 | 6 | 14 | 2.634e-9 | 3.585e-9 | 3.669e-9 | 7.095e-9 | 1.515e-8 |
| 3 | 4 | 14 | 2.634e-9 | — | 3.597e-9 | 1.158e-8 | 1.511e-8 |
| 3 | 5 | 14 | 2.634e-9 | 3.286e-9 | 3.399e-9 | 1.017e-8 | 1.266e-8 |
| 3 | 6 | 14 | 2.634e-9 | 3.403e-9 | 3.496e-9 | 6.859e-9 | 1.252e-8 |

These draws establish repeated passes on this generated fixture under
the stated limits. They do not attribute error to a mechanism or
establish reliability beyond this sample.
