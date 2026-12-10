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

## Generated first-floor PBS splice

`cggi_first_floor_fixture` uses full-width canonical ingress and return
(`1305 + 1` words at `2^25`), the pinned `N=2048` ring and a radix-32
packed switch through `2^35`. Both keys are fixed public test keys. Only
mask coordinates 0 and 1304 are nonzero after grid projection; all
coordinates carry high bits. The native adapter validates epoch, modulus
and key before reading rows, adds 128 to the body, reduces words modulo
4096 and builds the pinned first LUT. The two active coordinates exercise
both selector signs and a negacyclic wrap. Both branches at each coordinate
share the pre-update digits. Omitted coordinates have zero rotations and
no row material; this arm reads 16 rotation rows, not 10,440.

The native evaluator retires rotation owners before emitting a bounded
private coefficient/extraction transcript. The Python harness compares
4,096 coefficients to schoolbook and 2,049 extracted words to the
constant diagonal. Then it stages a full-layout **sparse** packed
backing: 444,416 addressable slots, 13,907 materialized selected rows,
no valid tags for the holes. It independently enumerates serial ordinals
and compares all 1,306 returned words at `2^25` before the public
key owner's terminal subtraction check. The packed reader takes a
read-only descriptor, retires it before the opening, and rejects the
last selected row if corrupted (ordinal 444,261 after 13,906 successful
reads). A late packed fault may follow a successful **private** native
transcript; public stdout must still be empty. This is generated
arithmetic and ownership coverage, not CKKS export or sampler/noise
parity.

Lightweight oracle:

```sh
.venv/bin/python -m benchmarks.research.cggi_first_floor_fixture --reference-only
```

After a separately authorized native slot, use the locked build above:

```sh
BIN="$CARGO_TARGET_DIR/release/pllm-rosetta-cggi-step"
/usr/bin/time -l .venv/bin/python -m benchmarks.research.cggi_first_floor_fixture --native "$BIN"
for fault in modulus epoch late-row; do
  negative_rc=0
  /usr/bin/time -l .venv/bin/python -m benchmarks.research.cggi_first_floor_fixture \
    --native "$BIN" --fault "$fault" > "target/first-floor-$fault.stdout" \
    2> "target/first-floor-$fault.stderr" || negative_rc=$?
  test "$negative_rc" -eq 1 && test ! -s "target/first-floor-$fault.stdout" || exit 1
  case "$fault" in
    late-row) expected='verified late packed refusal: ordinal 444261, 13906 successful reads' ;;
    *) expected="verified first-floor $fault refusal: exit 1, empty native stdout" ;;
  esac
  grep -Fx "$expected" "target/first-floor-$fault.stderr" || exit 1
done
```

### Native evidence at `003f7caa`

Rust 1.85.1, locked offline release build, `-j1`; one run per arm.
Darwin `/usr/bin/time -l` reports command maximum RSS.

| Command | Wall time | Max RSS |
| --- | ---: | ---: |
| Disposable release build | 44.71 s | 833.72 MiB |
| Positive | 18.38 s | 56.59 MiB |
| Wrong modulus | 0.07 s | 26.91 MiB |
| Wrong epoch | 0.06 s | 26.91 MiB |
| Late packed-row corruption | 17.44 s | 56.69 MiB |

The positive arm verified all 4,096 accumulator, 2,049 extraction,
and 1,306 return words before the terminal subtraction (zero `2^25`
phase error). It read 16 rotation rows (524,288 B) and 13,907 packed
rows (79,464,598 B). The 1,305 physical mask lanes had two nonzero
projected coordinates. Wrong modulus and epoch each gave native exit
1 with empty native and wrapper stdout. Late corruption gave wrapper
exit 1 with empty stdout at ordinal 444,261 after 13,906 authenticated
packed reads.

The rotation backing was 524,288 B logical and allocated. The sparse
switch backing was 2,539,393,136 B logical and 382,492,672 B allocated
in both substantive arms (`st_blocks * 512` before unlink). Allocated
bytes are filesystem use, not application I/O or measured cache
residency. All four fixture directories and the disposable Cargo
target were removed; no native process remained and host swapouts
were unchanged.

### Next generated gate: one dense first-floor PBS

Keep the same public-key `2^25` ingress/return and one subtraction.
Use independent deterministic uniform low words across all 1,305
lanes, a full public ternary target secret with both signs and zeros,
and choose the body for a known phase near a signed LUT transition.
Assert the active count and retain high bits as a projection witness.
Generate and authenticate all 10,440 rotation rows in ordinary
coordinate/polarity order, including rows for zero-valued secret lanes;
do not prune based on the secret. Use the positioned readers and one
pre-update decomposition per coordinate. Stage selected packed rows
at normal full-layout ordinals as in the existing fixture; unselected
slots remain unqualified for other inputs. Keep the producer and
evaluator lifetimes disjoint.

Compare every final coefficient with the independent Python transform
oracle and spot-check the transform arithmetic against schoolbook at
fixed early and late coordinates. Check diagonal extraction, every
packed return word, and terminal subtraction. Corrupt the final
selected packed row and require the observed authenticated read count
and empty public stdout.

Full rotation is 342,097,920 B of logical reads and at most 31,320
native NTTs; the packed switch adds up to 81,915,904 B of logical reads.
Allow the whole 2.697 GiB extent of both images and manifests for disk
and cache planning, plus the disposable build and host reserve. The
[streaming plan](../../../docs/plans/lwe-row-storage.md#pinned-full-stream-cost-and-bridge)
counts 29 MiB of staged owners, excluding interpreter, oracle, and
runtime overhead. Local Python spot measurements (no disk) were
0.210 s for 256 generated rotation rows and 0.096 s for 33 transforms.
Linear estimates give roughly 9 s of rotation row generation and
91 s of Python transforms per full arm, before oracle arithmetic,
serialization, disk, native evaluation, or packed switching. The
two-minute splice slot is not a dense-run budget. Price the dense
slot after measuring a representative streamed batch.

Dense generated parity would qualify traversal, owners, and first
subtraction at the expected CKKS-export **shape**. Actual CKKS export
must bind a slots-to-coefficients/key-switched sample at `2^25` to
the same LWE key, epoch, slot, scale and phase convention, and verify
its conversion margin without opening live denominators. Generated
public masks and noiseless indicator rows give no evidence for pinned
secret sampling, uniform/Gaussian row generation, composed noise
tails, or role-separated key custody. The second floor LUT and
remaining sign stages, ciphertext-only return to CKKS, and aggregate
memory with trained Qwen still need separate evidence. The streaming
plan's 4.86 GiB process and 7.56 GiB host-pressure estimates exclude
Qwen, extra split-role baselines, and oracle; they do not qualify the
trained envelope or the paper's odd-prime HomComp path.
