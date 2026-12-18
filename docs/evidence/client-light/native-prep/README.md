# Local native Boolean DPF preparation

`pllm.runtime.shared_dpf_native.prepare_point_keys(keys)` prepares a single
party's `PointKeyShare` tuple. It uses Python by default. Wrap the offline
inventory-fill call in `native_point_preparation(threads=4)` to opt in for that
context. Each native call handles at most 256 keys; the scoped executor reuses
up to eight workers. The native call drops the GIL during hashing. A failure
after the batch is admitted burns the supplied keys, including earlier chunks;
cancellation still prevents a key from installing a prefix.

The native path uses the same HMAC-SHA256 domain, correction words and packed
suffix bits as Python. It leaves dealer key generation, transport and online
lookup on their existing paths. The existing native AES prefix-DPF is a
different construction, so this path reuses the shared Rust worker executor
and SHA-256 dependency instead.

## Local results

[Nine repetitions on Apple M5 (arm64)](local.json), using a locked Rust 1.85.1
release wheel and Python 3.13.15:

| Preparation | Median | Speedup over Python |
| --- | ---: | ---: |
| Python tree | 237.86 ms | 1.00× |
| Native, 1 worker | 92.85 ms | 2.56× |
| Native, 4 workers | 30.54 ms | 7.79× |

The benchmark uses one generated hybrid decode row: 134 comparisons, with a
fresh key per role and comparison each repetition. Timings cover offline
prefix preparation for both parties, timed in separate role batches, including
native packing and installation. They exclude key issuance, executor creation,
correctness checks, online lookup, and network.

The native and existing party/DPF/truncation regression suites passed 88 tests
against checkout Python and the installed extension. Coverage includes
byte-for-byte prefixes for the same keys at all widths (1–10), malformed
records, chunking, and cancellation during preparation.

## Reproduce

Build and install the optimized wheel before cleaning its disposable Cargo
directory. The separate installation keeps the checkout and its `.venv` intact:

```sh
build_dir=$(mktemp -d "$PWD/target/native-prep-build.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" uv run --no-sync maturin build --release --locked -j 1 --out "$build_dir/wheels" &&
  uv pip install --target "$PWD/target/native-prep-installed" --reinstall --no-deps "$build_dir"/wheels/*.whl
cargo clean --target-dir "$build_dir"
```

Use checkout Python with only the native module loaded from the fresh install:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_native_prep", run_name="__main__")
' --repeats 9 --threads 4

PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_native_prep.py tests/test_shared_dpf.py \
  tests/test_shared_dpf_expansion.py tests/test_shared_party.py \
  tests/test_shared_fss_truncation.py tests/test_shared_carry_tree.py
```
