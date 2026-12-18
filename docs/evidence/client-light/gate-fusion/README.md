# Exact MLP gate fusion

The opt-in kernel saved **two dependent duplex exchanges per decision pair** on
the generated two-layer fixture: 12 → 10. Both lookup formats returned the
same outputs as the packed gate/up control and a Python integer oracle.

## Signed-domain contract

Let `H` bound each hidden coordinate, `w_j` be a public gate weight row, `m_j`
its positive integer multiplier, `D` the projection divisor and `S` the
activation scale. The raw gate dot product satisfies
`|r_j| ≤ B = H × max_j(m_j × sum_i(abs(w_ji)))`. The SDK checks the projection's
strict signed gap before taking the floor. Monotonicity of floor bounds every
quantized gate code `g = floor(r_j / D)` by
`[floor(-B / D), floor(B / D)]`, including negative nonmultiples of `D`.

| Layer | H | B | D | Reachable-code envelope | Cyclic domain |
| --- | ---: | ---: | ---: | --- | ---: |
| 0 | 263 | 1,578 | 16 | −99…98 | 256 |
| 1 | 308 | 1,848 | 32 | −58…57 | 128 |

Both fixture endpoints are attained at signed hidden-box corners. On this
entire inclusive envelope the table holds
`floor((g² + 2Sg) / (4S))` at offset `g - floor(-B/D)`. At `S = 256` this
preserves the calibrated signed range and the legacy square-then-floor value
exactly. Every admitted offset is unique modulo the power-of-two cyclic
domain. Padding is unreachable on bound-valid input. The packed gate/up
projection, activation × up, product floor and down projection are unchanged.
Both lookup formats use the existing per-lane independent one-use masks;
the online kernel opens only masked indices and keeps the output shared.

## Local measurements

Generated width-four fixture, three MLP rows per layer and decision pair.
This is a local staged dealer-packet and in-process peer benchmark. Times
exclude network transport and other decoder operators. Bytes and opened ring
elements are per holder; reference Python timings are totals over all pairs.

| Decisions | Arm | Exchanges / pair | Opened ring elements | Peer frame bytes | Key bytes | Body bytes | Issue + encode ms | Expand ms | Online ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Packed | 12 | 2,496 | 41,920 | 276,192 | 322,272 | 39.09 | 0.95 | 31.86 |
| 16 | Dense | 10 | 1,920 | 33,760 | 639,648 | 674,208 | 24.11 | 1.15 | 23.92 |
| 16 | Interval | 10 | 1,920 | 33,760 | 255,888 | 290,448 | 47.63 | 0.94 | 378.45 |
| 32 | Packed | 12 | 4,992 | 84,000 | 552,384 | 644,544 | 82.44 | 1.89 | 65.96 |
| 32 | Dense | 10 | 3,840 | 67,632 | 1,279,296 | 1,348,416 | 48.46 | 2.14 | 47.15 |
| 32 | Interval | 10 | 3,840 | 67,632 | 511,776 | 580,896 | 97.43 | 1.69 | 754.91 |

All arms used 1,344 / 2,688 floor-plus-lookup elements at 16 / 32 decisions.
All MLP-only schedules fit the unchanged 16,384-element, 2 MiB key and 8 MiB
body caps. The dense arm traded about 2.3× the keys for lower local online time.
The interval arm reduced key and body size but lost on local wall time. Its
evaluation budget was 65,502 HMACs per holder and pair.

With four native threads, material counts and output digests were identical.
At 32 decisions the packed, dense and interval arms took 41.20 / 36.03 /
94.21 ms online, 16.68 / 16.15 / 15.87 ms to issue and encode, and 1.87 /
2.19 / 1.66 ms to expand. The interval arm also lost online with native
evaluation. These measurements cover MLP kernels only; whole-decoder
admission and WAN throughput are unmeasured.

```sh
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_gate_fusion.py --decisions 16
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_gate_fusion.py --decisions 32
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_gate_fusion.py \
  tests/test_shared_indexed.py tests/test_shared_party.py tests/test_shared_layer_probe.py \
  tests/test_shared_mpc.py tests/test_shared_lookup_compact.py
```

Use `--threads 4` with an installed native extension that provides point
prefix, arithmetic DCF and score interval executors. The native measurements
used `target/native-score-installed/pllm/_native.abi3.so` with the checkout's
Python sources.

## Decoder integration

- In `SharedLayerPlan.schedule`, use `network_mlp_schedule` for the MLP tail.
  Pass `shape`, `hidden_bound=self.bounds[-1]`, `scale=self.attention.scale`,
  `prefix=f"{base}.mlp"`, `batch_gate_up=self.batch_gate_up` and
  `gate_fusion="dense"` or `"interval"`. Extend floors/products and append
  the optional slot to the step's typed `lookups` list. Require that list
  whenever fusion is enabled.
- In `NetworkSharedLayer`, pass the same `gate_fusion` option into
  `NetworkSharedMLP.run`. Keep `None` as the default.
- No new packet or inventory type is needed. Bind the complete step lists
  through `CycleLookups.bind` before allocating exact floors. Check whole
  graph admission and rerun token/KV oracle and shaped 100/40 Mbps benchmarks
  before selecting a default.
