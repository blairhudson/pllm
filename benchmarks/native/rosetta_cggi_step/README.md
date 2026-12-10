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
