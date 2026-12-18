# Native fused-score intervals

Four native threads reduced median dealer issuance from 436 to 32 ms
and evaluation by both holders from 1,323 to 102 ms. These are **local**
[measurements](local.json) of 3,200 active scores in the 32-decision
generated fixture. See the [replenished WAN comparison](../cycle/) for
whole responses with dealer delivery.

| Implementation | Issue (ms) | Speedup | Evaluate (ms) | Speedup |
|---|---:|---:|---:|---:|
| Python | 436.2 | 1× | 1,323.4 | 1× |
| Native, serial | 97.6 | 4.47× | 326.2 | 4.06× |
| Native, four threads | 31.9 | 13.65× | 101.7 | 13.02× |

The SDK warms each arm once and rotates execution order across 11 repeats.
Each run issues fresh material (971,200 key bytes and 977,600 body bytes
per holder), consumes the one-use inventories, and checks every reconstructed
score against the integer formula. Timings exclude executor startup, the
simulated public opening, causal scatter and verification. The probe uses
the original score schedule, before compact lookup specialization.

## Reproduce

Install a current release wheel following the [native build instructions](../native-arithmetic/README.md#reproduce),
using `target/native-score-installed` as the install directory. Run from the
repository root:

```sh
PYTHONPATH="$PWD/target/native-score-installed" uv run --no-sync python \
  examples/benchmarks/client_light_native_score.py --decisions 32 --threads 4 --repeats 11
PYTHONPATH="$PWD/target/native-score-installed" uv run --no-sync python -m pytest \
  -o pythonpath= -q tests/test_shared_native_score.py tests/test_shared_score_fusion.py
```
