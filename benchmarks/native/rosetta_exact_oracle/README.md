# ROSETTA exact CRT comparator spike

Generated dense 32-coordinate fixture and opt-in full-width calibration.
The C++17 executable has no
evaluator includes, libraries, or state. It independently decomposes the
pre-update accumulator, performs linear DIF/DIT convolution under three
auxiliary primes, folds the high half with a minus sign, then lifts via
centered CRT before reducing modulo the pinned odd ring modulus. Both signed
updates use the same pre-update digit spectra.

Every folded coefficient sums at most `4*2048` signed products. Each digit
has magnitude at most `2^17`, and row coefficients are canonical `<Q`.
Twice the resulting bound is `38685626227501007823175680`, strictly below
CRT modulus `471064322751194440790966273`. Prime products fit in `uint64_t`;
the lift uses `unsigned __int128` and checks the centered bound.

The little-endian 32-coordinate input declares a version, fixed geometry, pinned ring
modulus, 32 canonical shifts, and the initial accumulator. Each of 256
fixed-size rows carries an ordinal and CRC-32 over the ordinal and
coefficients. CRC-32 detects fixture corruption; it is not authentication.
There are 8,424,736 request bytes and 1,064,968 transcript bytes. The
comparator stages all output until every row passes validation and exact
EOF is observed. It streams one branch's rows at a time.

## Python control

```sh
.venv/bin/python -m benchmarks.research.rosetta_crt_oracle_fixture
```

This constructs signed digit and midpoint carry cases, dense maximum rows
at the first coordinate, and shifts that exercise negacyclic wrap. The
existing Python NTT computes every state; unchanged schoolbook checks
coordinates 0 and 31. The expected SHA-256 of the full transcript is
`580123e45ccc7a601b215de0d7bfe8641ba038f0983e97fe1eb9e8379c564a7f`.

## Future native packet

From repository root, once native work is authorized:

```sh
(
set -e
build=$(mktemp -d "$PWD/target/rosetta-crt-build.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
cmake -S benchmarks/native/rosetta_exact_oracle -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target pllm_rosetta_exact_oracle --parallel 1
/usr/bin/time -l .venv/bin/python -m benchmarks.research.rosetta_crt_oracle_fixture \
    --oracle "$build/pllm_rosetta_exact_oracle"
for fault in late-crc short trailing geometry noncanonical; do
    .venv/bin/python -m benchmarks.research.rosetta_crt_oracle_fixture \
        --oracle "$build/pllm_rosetta_exact_oracle" --fault "$fault"
done
)
```

Use the installed absolute CMake path if `cmake` is not on `PATH`. The positive
arm compares every one of 131,072 accumulator state words and all 2,049
extraction words. Fault arms require exit 1 and empty comparator stdout;
the late integrity fault targets row 255, and the noncanonical fault
recomputes the CRC so the coefficient-range check must reject it. The
driver times the isolated comparator invocation separately from Python and
schoolbook checks; the outer `time` covers the full driver.

With 25% planning margin, the unchanged 180 s cap allows a 144 s raw
estimate. Reserving two measured 30.335 s non-oracle portions and 5 s
integration overhead leaves 39.165 s per full oracle. With an 8.1 s
schoolbook allowance per oracle, the 32-coordinate scalable component
needs to measure at most 0.761 s before pricing a full-width test. Passing
that threshold alone does not establish full-width timing, RSS, or
two-PBS admission.

## Native 32-coordinate result

Exact detached `f9c53f417812bfeb4a0cfbb0be46b601f6b1bdb5`, CMake
3.31.10 and AppleClang 21.0.0: configure took 0.228 s and serial
Release build 0.729 s. The positive arm matched all 131,072 state
and 2,049 extraction words and the documented SHA-256. Both Python
schoolbook checkpoints passed.

| Arm | Comparator wall, including I/O | Driver wall | Peak sampled group RSS | Peak sampled comparator RSS |
| --- | ---: | ---: | ---: | ---: |
| Positive | 0.436 s | 10.082 s | 41,598,976 B | 3,112,960 B |
| Last CRC | 0.196 s | 0.429 s | 31,899,648 B | 3,145,728 B |
| Short | 0.183 s | 0.407 s | 31,817,728 B | 3,145,728 B |
| Trailing | 0.198 s | 0.436 s | 31,801,344 B | 3,211,264 B |
| Geometry | 0.004 s | 0.237 s | 28,557,312 B | Too brief to sample |
| Noncanonical | 0.195 s | 0.410 s | 31,997,952 B | 3,178,496 B |

Python oracle time was 9.418 s, including 7.518 s schoolbook.
Darwin RSS samples cover the driver process group and, separately, the
comparator subprocess. The positive fixture was 8,424,736 B logical /
8,425,472 B peak sampled allocation and emitted 1,064,968 B to the harness.
All five faults exited 1 with zero comparator stdout, including row
255 CRC corruption and a noncanonical last-row coefficient with valid CRC.

The 0.436 s comparator wall is 0.325 s under the 0.761 s dense screening
threshold. Full-width timing, RSS and two-PBS admission remain unmeasured.
Free plus inactive memory before the arms was 12,151,865,344 B and free
disk was 36,217,421,824 B. Pressure stayed normal and swapouts unchanged
at 92,303,281. All processes and fixtures retired; detached source and
build removal took 0.243 s. Logs: `target/rosetta-crt-native.j32_ozc9/`.

## Future full-width calibration packet

`--full` uses separate `RCRTFW` magic and exactly 1,305 coordinate
records / 10,440 rows. The comparator reads every row once and stages
only the first output and the last input/output states, plus the final
extraction. Python rereads the two endpoint row batches for the unchanged
schoolbook checkpoints. A separate full Python NTT pass over the same
file checks every emitted state word and all extraction words; it runs
only for validation.

With separate native authorization, run once per arm from a clean
detached commit using CMake 3.31.10 (use its installed absolute path if
needed), under the existing 180 s / 3 GiB per-arm limits:

```sh
(
set -e
build=$(mktemp -d "$PWD/target/rosetta-crt-full-build.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
cmake -S benchmarks/native/rosetta_exact_oracle -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target pllm_rosetta_exact_oracle --parallel 1
/usr/bin/time -l .venv/bin/python -m benchmarks.research.rosetta_crt_oracle_fixture \
    --oracle "$build/pllm_rosetta_exact_oracle" --full
for fault in late-crc trailing; do
    /usr/bin/time -l .venv/bin/python -m benchmarks.research.rosetta_crt_oracle_fixture \
        --oracle "$build/pllm_rosetta_exact_oracle" --full --fault "$fault"
done
)
```

The positive arm prints fixture generation, serialized handoff
(encode, CRC, buffered write/flush), comparator wall including launch and
I/O, endpoint schoolbook including reads, validation-only full NTT,
cleanup, and whole-arm wall separately. Compare **handoff + comparator +
endpoint schoolbook** against **39.165 s**. That target leaves 5 s of other
integration overhead within the existing 25% planning margin. No random
fixture generation or full Python NTT belongs in the standalone oracle
score. Both still count against the live calibration deadline. The
32-coordinate measurements scale to approximately 112 s for the whole
positive arm; this is a calibration planning estimate, not an admission
gate or a full-width timing result.

The positive request is 342,266,440 B: one file write and one complete
comparator read. Schoolbook reads 524,480 B across two positioned batches,
and full NTT rereads at most one request's worth. Comparator stdout is
114,696 B; the fault arms read through the final row and emit no stdout
(the trailing arm adds one input byte). CRC-32 is fixture corruption
detection. Faults require exit 1 and row 10,439 for CRC or exact-EOF
diagnostics for trailing input. No arm holds a second backing file.

Allow 512 MiB for simultaneous fixture/cache residency, separate from the
3 GiB aggregate RSS cap, and at least 1 GiB free disk for the fixture and
disposable build. Before launch and before each arm, check normal pressure,
at least 3.5 GiB free plus inactive memory, and free disk. During each arm
sample group and comparator RSS, pressure, swapouts and fixture allocation;
abort on a cap breach, nonnormal pressure, or swapout growth. Check exact
role, backing, build and checkout retirement before release. Do not retry
an unchanged unexpected failure.

### Native full-width result

Exact detached `8c9f9852316d00771bcdac43cd51bc8ad4695c35`, CMake
3.31.10 and AppleClang 21.0.0: configure took 0.219 s and serial
Release build 0.700 s. The positive arm verified all 10,440 rows,
matched the first output and last input/output checkpoint states against
full Python NTT, and passed unchanged schoolbook at both endpoints.
All 4,096 final accumulator and 2,049 extraction words matched.
Transcript SHA-256: `0b5e12780ad19a234a3b31450f00d1a6643d5dfde5cfd67c1c1825c3ab4b729a`.

| Measurement | Positive | Late CRC | Trailing byte |
| --- | ---: | ---: | ---: |
| Fixture generation (includes handoff) | 5.828 s | 6.284 s | 6.238 s |
| Handoff encode/CRC/write | 0.536 s | 0.538 s | 0.540 s |
| Comparator including I/O | 7.339 s | 7.212 s | 7.270 s |
| Endpoint schoolbook including reads | 7.946 s | — | — |
| Validation-only full Python NTT | 78.886 s | — | — |
| Fixture cleanup | 0.007 s | 0.005 s | 0.005 s |
| Driver wall including startup | 100.092 s | 13.601 s | 13.603 s |
| Peak sampled process-group RSS | 36,323,328 B | 32,489,472 B | 32,374,784 B |
| Peak sampled comparator RSS | 2,359,296 B | 2,359,296 B | 2,359,296 B |
| Request logical bytes | 342,266,440 | 342,266,440 | 342,266,441 |
| Peak sampled fixture allocation | 353,042,432 B | 352,845,824 B | 352,813,056 B |
| Comparator stdout bytes | 114,696 | 0 | 0 |

The measured standalone oracle score was **15.822 s** against **39.165 s**,
including handoff, comparator and both endpoint checks. This is generated
standalone evidence only; evaluator integration and two-PBS timing remain
unmeasured. The late CRC arm rejected row 10,439; the trailing arm rejected
the extra byte at EOF. Both comparator invocations exited 1. CRC is
fixture corruption detection.

Pre-arm free plus inactive memory stayed above 12.0 GB and pre-arm free
disk above 35.8 GB. Pressure remained normal, swapouts stayed at
92,303,281 and all processes and fixtures retired. The detached source
and disposable build were removed in 0.666 s.
Logs: `target/rosetta-crt-full-native.nnt1p6jx/`.
