# Pinned CGGI external-product benchmark

This standalone Rust adapter evaluates one four-row encrypted indicator
external product at degree 2048 and modulus 18014398509404161. It reuses
PLLM's `NegacyclicNtt`; the adapter takes only ciphertext and evaluation
rows. The Python fixture owns the independent schoolbook comparison and
terminal minus-phase check. This qualifies one arithmetic step, not
CGGI or STD128.

Run from the repository root with the Cargo dependency cache available:

```sh
mkdir -p target/rosetta-cggi-step
export CARGO_TARGET_DIR="$(mktemp -d "$PWD/target/rosetta-cggi-cargo.XXXXXX")"
cargo +1.85.1 build --offline --locked --release -j1 \
  --manifest-path benchmarks/native/rosetta_cggi_step/Cargo.toml &&
  .venv/bin/python -m benchmarks.research.cggi_external_product_fixture --emit-input \
    > target/rosetta-cggi-step/input.bin &&
  "$CARGO_TARGET_DIR/release/pllm-rosetta-cggi-step" \
    < target/rosetta-cggi-step/input.bin > target/rosetta-cggi-step/output.bin &&
  .venv/bin/python -m benchmarks.research.cggi_external_product_fixture \
    --check-output target/rosetta-cggi-step/output.bin
```

The adapter reads exactly 163,840 bytes through EOF, with no
peer-controlled dimensions. It rejects short, trailing, or noncanonical
input before decomposition or NTT. It stages all 32,768 output bytes
after both inverses complete; a stdout write/flush error fails the
process. The oracle requires exact output length and all 4,096
coefficients to match before its terminal check.

Peak counted vector payload is **256 KiB**: 160 KiB validated input,
32 KiB running spectra, and 64 KiB for one digit and three working
polynomials. Both inverse results reuse working buffers. After retiring
input and transform scratch, publication holds 32 KiB of results plus
32 KiB encoded bytes. Counts exclude stdio buffers, descriptors,
allocator overhead, runtime RSS, and Python. One product uses fourteen
NTTs (twelve forward, two inverse), eight pointwise products and eight
pointwise additions.

Local macOS ARM64 validation of adapter source `b1a7152d` passed all
4,096 coefficient comparisons and the terminal minus-phase check.
Short, trailing, and noncanonical final-word inputs each exited 1 with
empty stdout. Darwin `time -l` reported 48.64 s and 820.80 MiB maximum
RSS for the locked build, 0.25 s and 5.86 MiB for one native product,
and 2.28 s and 25.59 MiB for the independent Python check. These are
command-level measurements, not aggregate host RSS. Command swap counts
were zero.

## Generated two-coordinate control

After a separate native slot, use the same locked build above. Set
`BIN="$CARGO_TARGET_DIR/release/pllm-rosetta-cggi-step"` and run:

```sh
.venv/bin/python -m benchmarks.research.cggi_rotation_fixture --native "$BIN"
.venv/bin/python -m benchmarks.research.cggi_rotation_fixture --native "$BIN" \
  --corrupt-late-row > target/rosetta-cggi-step/refusal.stdout \
  2> target/rosetta-cggi-step/refusal.stderr
negative_rc=$?
test "$negative_rc" -eq 1 && test ! -s target/rosetta-cggi-step/refusal.stdout &&
  grep -Fx 'verified late rotation-row refusal: exit 1, empty native stdout' \
    target/rosetta-cggi-step/refusal.stderr
```

The second command must also print `verified late rotation-row refusal`
on stderr. The wrapper verifies the row-15 digest failure and empty native
stdout; a wrapper assertion traceback does not count as a pass.

The native control shares the single-product decomposition and NTT row
kernel. It uses a pinned read-only positional file handle and one 32 KiB
row buffer; authenticated ordinals fix step, polarity, power and lane in
this public versioned fixture. Both signed updates use the same pre-update
digits. The private test transcript is emitted only after 16 reads
(524,288 B), and includes both coefficient snapshots and the extracted
sample. The Python wrapper checks 8,192 coefficients and 2,049 extracted
words before the packed switch, compares all three switched words, then
opens one terminal phase. No intermediate ciphertext is sent to wrapper
stdout.

Counted native vector peak is **240 KiB**: the planned 208 KiB working
set plus one retained 32 KiB first-step snapshot. There are also 512 B
of row tags, fixed metadata and stdio; these are source counts, not
measured native RSS. The Python wrapper bounds the private transcript
read to 81,945 bytes, releases it before opening the packed switch
backing, and streams the switch image one row at a time. Fixture
generation consumes separate tag allocations as described in the plan.

Without native execution:

```sh
.venv/bin/python -m benchmarks.research.cggi_rotation_fixture --reference-only
```

The local Python reference and packed switch passed in 8.39 s with
34.16 MiB command max RSS. The selected mask addressed **35,964 rows /
503,496 B** of packed data.

Native validation of exact `9e3aecc3` inputs (2026-12-11), one run
per arm:

| Command | Wall time | Command max RSS |
|---|---:|---:|
| Rust 1.85.1 offline locked release build, `-j1` | 45.73 s | 867,074,048 B |
| Positive Python/native control | 9.43 s | 34,799,616 B |
| Late-row refusal | 0.07 s | 28,016,640 B |

Positive: both signed branches, 8,192 schoolbook coefficients, 2,049
extracted words, three packed-switch words and terminal minus-phase
passed. Actual reads: 16 positioned rotation rows (524,288 B) and
35,964 packed switch rows (503,496 B). Negative: final row (ordinal 15,
second coordinate) failed its digest; exit 1, native and wrapper stdout
both empty. Darwin `time -l` reports command max RSS, not simultaneous
role RSS. Pressure stayed normal (level 1), host swapouts unchanged,
36 GiB disk free. Inputs unchanged, disposable Cargo target removed and
exclusive slot released. Local build/refusal logs:
`target/rosetta-cggi-two-step.NGueMR/`. See the
[pinned stream estimate](../../../docs/plans/lwe-row-storage.md#pinned-full-stream-cost-and-bridge)
for the distinct full geometry.
