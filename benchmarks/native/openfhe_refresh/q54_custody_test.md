# Generated Q54 custody check

Source definitions only; linked result pending. The standalone test is absent
from CMake/Cargo targets and from the probe's role selector. Its build alone
enables `PLLM_OPENFHE_Q54_CUSTODY_TEST`, including the instrumentation around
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

## Build only, after independent review and exclusive slot assignment

Set `REVIEWED_SOURCE` to an absolute path to the clean detached checkout,
and `REVIEWED_COMMIT` and `REVIEWED_TREE` to the reviewed commit and tree.
Freeze the checkout, serial OpenFHE source/install and Xcode inputs through
build, review, test and shutdown. Use a private run directory. The commands
below are for the pinned Darwin arm64 host and serial install.

```sh
set -e -o pipefail
umask 077
cd "$REVIEWED_SOURCE"
test -z "$(git branch --show-current)"
test "$(git rev-parse HEAD)" = "$REVIEWED_COMMIT"
test "$(git rev-parse 'HEAD^{tree}')" = "$REVIEWED_TREE"
test -z "$(git status --porcelain)"
src="$REVIEWED_SOURCE/benchmarks/native/openfhe_refresh"
test -z "$(git ls-files --others --ignored --exclude-standard -- benchmarks/native/openfhe_refresh)"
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
/usr/bin/shasum -a 256 "$src/eval_key_ingress.cpp" "$src/eval_key_ingress.h" "$src/q54_custody_test.cpp"
/usr/bin/shasum -a 256 "$install/lib/OpenFHE/OpenFHEConfig.cmake" \
  "$install/lib/libOPENFHEpke_static.a" "$install/lib/libOPENFHEbinfhe_static.a" \
  "$install/lib/libOPENFHEcore_static.a" "$tools/c++" "$tools/ld" \
  "$tools/../lib/libLTO.dylib" /usr/bin/timeout
test -z "$(find "$install/include" -type l -print)"
(cd "$install" && LC_ALL=C find include -type f -print0 | LC_ALL=C sort -z | xargs -0 /usr/bin/shasum -a 256 | /usr/bin/shasum -a 256)
for dir in "$sdk" "$resource"; do
  (cd "$dir" && LC_ALL=C find . -type f -print0 | LC_ALL=C sort -z | xargs -0 /usr/bin/shasum -a 256 | /usr/bin/shasum -a 256)
done
```

Compare the three source digests with the reviewed caller pins, and the
OpenFHE config and archives with the [serial pins](README.md#generated-42-bit-post-rmsnorm-and-mlp-control-native-run-pending).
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

Use one ordinary serial C++ invocation with a 600-second timeout and 10-second
kill grace. Stdout and stderr stay visible. This command only compiles and
links.

```sh
mkdir -p "$REVIEWED_SOURCE/target"
run="$(mktemp -d "$REVIEWED_SOURCE/target/q54-custody.XXXXXXXX")"
mkdir -m 700 "$run/scratch"
bin="$run/q54-custody"
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run" DEVELOPER_DIR="$xcode" \
  /usr/bin/timeout -k 10 600 "$tools/c++" -arch arm64 -isysroot "$sdk" \
  -resource-dir "$resource" -fuse-ld="$tools/ld" -mmacosx-version-min=27.2 \
  -O3 -DNDEBUG -std=gnu++17 -DPLLM_OPENFHE_Q54_CUSTODY_TEST \
  -isystem "$inc" -isystem "$inc/core" -isystem "$inc/pke" -isystem "$inc/binfhe" \
  "$src/q54_custody_test.cpp" "$src/eval_key_ingress.cpp" \
  "$install/lib/libOPENFHEpke_static.a" "$install/lib/libOPENFHEbinfhe_static.a" \
  "$install/lib/libOPENFHEcore_static.a" -Wl,-map,"$run/link.map" -o "$bin"
/usr/bin/file "$bin"
/usr/bin/otool -L "$bin"
/usr/bin/sed -n '/^# Object files:/,/^# Sections:/p' "$run/link.map"
/usr/bin/shasum -a 256 "$bin"
```

Before leaving the build stage, verify the compiler and linker exited, the
binary is Mach-O arm64, the link map resolves OpenFHE objects only from the
three exact installed static archive paths, and `otool -L` shows only system
dylibs (`/usr/lib/` or `/System/Library/`; no OpenFHE or OpenMP dylib).
Record the fresh executable digest for review. A failed status, unresolved
process or wrong identity blocks the test.

## Test separately after fresh executable binding and exclusive authorization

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
status=0
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$PWD" \
  /usr/bin/timeout -k 10 600 "$bin" check_q54_ciphertext_custody </dev/null || status=$?
retired=0
/usr/bin/pgrep -x q54-custody || retired=$?
test "$retired" = 1
test -z "$(ls -A)"
test "$(/usr/bin/shasum -a 256 "$bin" | cut -d ' ' -f 1)" = "$REVIEWED_BINARY_SHA256"
test "$status" = 0
```

This check does not qualify the consuming schedule, encrypted arithmetic
parity, or peak allocation and does not enable a route.
