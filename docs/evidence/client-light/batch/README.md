# Shared-opening batching: two-decision dependency bound

The generated two-layer binary feedback graph requires **at least 56 dependent
exchanges per token pair**, even if every exact floor costs only one exchange.
The 48-exchange target cannot be met by batching independent openings on this
graph. The SDK probe measures the existing fused/indexed path as the control.

## Measurement

Local paced TCP simulation: configured 30 ms RTT, shared 100 Mbps download /
40 Mbps upload per party, 16 decisions per response, four native arithmetic
workers. All **24 token pairs used 60 exchanges each**. Backend expansion of
the two 16-bit attention value floors explains the four exchanges above the
dependency bound. Peer TCP carried 254,948 bytes in each direction per response,
excluding handshake; preparation used 1,452,232 key/table bytes and 1,732,296
material-body bytes per party.

| Cycle | Peer steps (s) | Response plus replenishment (s) |
| ---: | ---: | ---: |
| 1 | 8.442 | 9.581 |
| 2 | 8.387 | 9.525 |
| 3 | 8.397 | 9.550 |

All tokens and committed KV prefixes matched the integer oracle. The batch,
cycle, sustained and session regression suites passed: `73 passed in 47.39s`.

## Where the dependency comes from

| On the critical path | Openings per pair |
| --- | ---: |
| Two input RMSNorms: square, square floor, inverse lookup, normalize, normalization floor, weight floor | 12 |
| Two attention blocks: QKV projection floor, QK, score, reciprocal, probability product and floor, weighted V and floor, output projection floor | 18 |
| Two post-attention RMSNorms | 12 |
| Two MLPs: packed gate/up floor, gate square, activation floor, gate product, product floor, down projection floor | 12 |
| Binary head, then packed decision/KV selection | 2 |
| **Total before expanding floor protocols** | **56** |

Each operation on the path needs output from the previous operation, possibly
after local arithmetic. A layer's post-attention normalization needs its
attention residual; the next layer needs the preceding MLP residual. The
staircase inverse needs the squared sum, and the MLP's gate product needs the
activation floor. The head must produce the first decision before that
decision selects the second token and both layers' KV.

- The gate and up projections already share one stacked floor. Q, K, and V
  share one projection floor. The fixture uses one attention tile, so there
  are no independent QK or weighted-value tiles to group.
- Lookahead already packs one common prompt row and two candidate rows into
  each layer's operations. The head packs all three comparisons, and one
  Beaver opening selects the second token and every candidate KV lane.
- The bound uses the existing arithmetic, packing, and exact graph. A tiled
  attention plan, a different nonlinear kernel, or an arithmetic rewrite needs
  its own dependency audit.

`shared_batch_dependency_paths(plan)` checks the witness against the SDK floor,
product, and lookup schedule and rejects graph changes outside its assumptions.
`run_shared_batch_probe()` uses the cycle SDK's protected execution,
including independent integer checks of each token and all committed KV
prefixes, one-use stock retirement, frame accounting, and paced dealer and
peer TCP. The witness counts one exchange per operator before follow-on
exchanges required internally by the selected floor backend.

## Reproduce

Use the [installed native arithmetic module](../native-arithmetic/README.md#reproduce)
with checkout Python. Point `PLLM_NATIVE_PACKAGE` at the installed `pllm`
directory containing `_native.abi3.so`:

```sh
PYTHONPATH=python uv run --no-sync python -c '
from pathlib import Path
import os, pllm, runpy
root = Path(os.environ["PLLM_NATIVE_PACKAGE"]).resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_batch", run_name="__main__")
' --decisions 16 --cycles 3 --native-threads 4 --native-arithmetic

PYTHONPATH=python uv run --no-sync pytest -q tests/test_shared_batch.py
```

For the broader regression run, load the native module as above, replace the
`runpy.run_module(...)` call with `import pytest, sys; sys.exit(pytest.main(sys.argv[1:]))`,
and pass `-q tests/test_shared_batch.py tests/test_shared_cycle.py
tests/test_shared_sustained.py tests/test_shared_session.py`.
