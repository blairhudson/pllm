# Native compact arithmetic FSS

Four native workers reduced local issuance and evaluation wall time by
**12.4× and 9.0×** against Python. On the shaped 16-decision fixture, local
preparation fell **14.9%**; online time moved by **0.11%** in one matched run.

## Measurements

[Local run](local.json) on an Apple M5: median of 11 samples per arm after
warm-up, rotating the arm order. Each sample issued fresh keys for 16 8-bit,
256 9-bit, and 1,024 10-bit lanes, then evaluated each role's keys separately.
The timers cover packing, calls and one-use ownership. Process CPU includes
worker threads; executor startup and correctness checks are outside the timers.

| Executor | Issuance wall (ms) | Issuance CPU (ms) | Evaluation wall (ms) | Evaluation CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| Python | 71.86 | 71.83 | 34.60 | 34.58 |
| Native, 1 thread | 20.10 | 20.10 | 13.36 | 13.35 |
| Native, 4 threads | 5.79 | 21.32 | 3.84 | 14.95 |

[WAN run](wan-16-rtt30.json): generated two-layer, width-four binary decoder
with common attention reuse, compact floors, zero-square scores, reciprocal
lookup, and four Boolean-prefix preparation threads in both arms. Peer TCP
enforced 30 ms RTT and shared 100 Mbps download / 40 Mbps upload per party.
Preparation was local; the online timer excludes handshake and oracle checks.

| Arithmetic executor | Preparation (s) | Online (s) | Prep + online decisions/s |
| --- | ---: | ---: | ---: |
| Python | 0.341 | 11.214 | 1.385 |
| Native, 4 threads | 0.290 | 11.201 | 1.392 |

All 16 tokens and every committed KV prefix matched the integer oracle. Both
arms used 633 exchanges, 323,972 online TCP bytes each direction excluding
handshake, and 341,112 arithmetic key bytes per party. The single WAN run
does not establish a measurable online speedup.

## Runtime

The compact runtime keeps the original Python path by default. In the test
dealer or one holder process, opt in explicitly:

```python
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor

executor = NativeArithmeticExecutor(threads=4)
with executor.activate():
    # Run compact issuance at the dealer, or compact evaluation at the holder.
    ...
```

Create one executor per role and reuse it across requests. Activation is local
to the current context and inherited by new asyncio tasks. The dealer samples
fresh roots; each holder passes only its own packed body and the opened indexes
to native evaluation. The Python inventory claims the key once before either
implementation evaluates it. Both implementations use the same `24 + 25*b`
bytes per lane and wrapping 64-bit correction; neither the schedule nor the
encoded material changes. The native extension processes at most 256 lanes per
call, releases the GIL, and uses a worker pool bounded to 1–8 threads.

The implementation shares the domain-separated HMAC routine with the native
Boolean prefix expander. The AES scalar DCF in `pllm-garble` uses a different
encoding, PRG and output width; the arithmetic kernel follows the Python
compact DCF wire format. This is a test-dealer reference without independent
cryptographic or side-channel review.

The regression command below passed 125 tests. It covers identical-root
encoding and same-key, per-party evaluation at every width (1–10), malformed
inputs and control words, concurrent use, packet delivery, exact signed floors,
and replay retirement.

## Reproduce

Build an ordinary wheel using a disposable Cargo directory and install it
before cleanup:

```sh
build_dir=$(mktemp -d "$PWD/target/native-arithmetic-build.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" uv run --no-sync maturin build --release --locked -j 1 --out "$build_dir/wheels" &&
  uv pip install --target "$PWD/target/native-arithmetic-installed" --reinstall --no-deps "$build_dir"/wheels/*.whl
cargo clean --target-dir "$build_dir"
```

Load the installed native module with checkout Python. Run once with
`--repeats 11 --threads 4` for local timings and once with
`--wan --decisions 16 --rtt-ms 30 --threads 4` for paced peer TCP:

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-arithmetic-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_native_arithmetic", run_name="__main__")
' --repeats 11 --threads 4

PYTHONPATH=python uv run --no-sync python -c '
import pathlib, pllm, sys
root = pathlib.Path("target/native-arithmetic-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_native_arithmetic.py tests/test_shared_native_prep.py \
  tests/test_shared_dpf_expansion.py tests/test_shared_compact_fss.py \
  tests/test_shared_wide_truncation.py tests/test_shared_arithmetic_fss.py \
  tests/test_shared_sustained.py tests/test_shared_cycle.py
```
