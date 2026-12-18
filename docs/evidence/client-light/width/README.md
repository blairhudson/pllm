# Client-light WAN width sweep

Width 16 completed 16 decisions at **1.119–1.146 baseline / 1.134–1.151
fused-tail replenished TPS** across two runs. Width 32 completed 8 decisions at
**1.032 / 1.019–1.065 TPS**. Width 32 × 16 and width 16 × 32 exceeded the
floor-element limit in both arms.

## Matched fixture and admission

The sweep reuses the two-layer generated scaling fixture and compact RMSNorm
mean staircase. Both arms use the same weights, prompt, certified bounds,
two-token lookahead, attention prefix reuse, indexed reciprocal, fused scores,
adaptive floor allocation and split-byte 16-bit floors. The alternate arm sets
`SharedLayerPlan.fuse_norm_tail=True` on both layers. It keeps the normalizing
floor for integral weights, combines nested floors for reciprocal dyadic
weights, retains both floors for general weights, and emits zero locally for
zero weights. Fractional weights of either sign preserve signed floor semantics.
The flag defaults to `False`.

Caps: **16,384 floor elements, 2,097,152 key bytes and 8,388,608 material-body
bytes per party**. Floor elements include the indexed and fused-score lookups.
Byte counts below are estimates using the allocator's minimum-key starting
choice, including lookup material and Beaver products. Admitted shapes can use
more bytes after allocation. Refusals are ordered by the opening gate followed
by the key and body gates; the quote does not issue dealer material. Paired
lookahead admits only even decision counts. Shorter horizons use the same
weights and numeric bounds.

| Width × decisions | Floor elements, base / fused | Key bytes, base / fused | Body bytes, base / fused | First limit | Largest even length ≤ target, both |
| --- | ---: | ---: | ---: | --- | ---: |
| 4 × 16 | 6,448 / 6,256 | 576,304 / 572,848 | 906,624 / 896,832 | — | 16 |
| 4 × 32 | 15,968 / 15,584 | 1,795,424 / 1,788,512 | 2,694,144 / 2,674,560 | — | 32 |
| 8 × 16 | 9,712 / 9,328 | 814,544 / 807,632 | 1,377,376 / 1,357,792 | — | 16 |
| 8 × 32 | 22,496 / 21,728 | 2,349,344 / 2,335,520 | 3,860,544 / 3,821,376 | Floor elements | 24 |
| 16 × 16 | 16,240 / 15,472 | 1,256,368 / 1,242,544 | 2,284,224 / 2,245,056 | — | 16 |
| 16 × 32 | 35,552 / 34,016 | 3,320,416 / 3,292,768 | 6,056,576 / 5,978,240 | Floor elements | 16 |
| 32 × 16 | 29,296 / 27,760 | 2,109,488 / 2,081,840 | 4,067,392 / 3,989,056 | Floor elements | 8 |
| 32 × 32 | 61,664 / 58,592 | 5,131,872 / 5,076,576 | 10,317,952 / 10,161,280 | Floor elements | 8 |

The next larger even lengths, 8 × 26, 16 × 18 and 32 × 10, all exceed
16,384 openings even with fusion: 16,718, 17,622 and 16,990 respectively.
At 32 × 16, fusion removes 1,536 openings and brings the minimum key demand
under 2 MiB, but still leaves 11,376 openings above the cap. The MLP gate/up
quantization and QKV projection alone account for 4,608 and 3,072 openings.

## Measured cycles

[Run 1](rtt30-width.json), [run 2](rtt30-width-repeat.json). Two cycles per arm
per run, with
30 ms RTT and enforced 100 Mbps download / 40 Mbps upload per party, shared
across each party's concurrent flows. Dealer issue/encode and holder expansion
run locally; dealer delivery and peer execution use paced TCP. Replenished time
covers response, retirement, and replacement back to READY after every response.
Cold time also includes the initial fill. Online peer rows below exclude the
handshake. Allocated material figures matched every issued fill.

| Width × decisions | Arm | Replenished TPS (runs 1 / 2) | Cold TPS (runs 1 / 2) | Online rounds / response | Online TCP B / direction / response | Key B / party | Body B / party |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 | Baseline | 1.146 / 1.119 | 1.040 / 0.999 | 616 | 602,130 | 2,095,540 | 3,067,236 |
| 16 × 16 | Fused tail | 1.151 / 1.134 | 1.050 / 1.030 | 604 | 594,082 | 2,094,184 | 3,042,264 |
| 32 × 8 | Baseline | 1.032 / 1.032 | 0.883 / 0.892 | 287 | 407,277 | 2,097,082 | 2,842,298 |
| 32 × 8 | Fused tail | 1.019 / 1.065 | 0.864 / 0.918 | 281 | 400,167 | 2,097,010 | 2,818,610 |

All 192 token decisions and their complete K/V prefixes matched independent
integer recomputation across both runs. Every response consumed its row, closed
the peers, and refilled using a fresh session. Fusion reduced exchanges and
bytes at both widths. Replenished throughput varied between runs, and width 32's
faster arm switched. These results cover generated two-layer binary feedback
with a trusted test dealer.

## Reproduce

Run the quote-only sweep with
`PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_width_cycle`.
For the measured run, load the installed native module as in
[native arithmetic](../native-arithmetic/README.md). The reported run used the
existing install in `target/next-six.iknhKu4H/native-installed`:

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/next-six.iknhKu4H/native-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_width_cycle", run_name="__main__")
' --profile 16x16 --profile 32x8 --cycles 2 --rtt-ms 30 --threads 4 --native-arithmetic

PYTHONPATH=python uv run --no-sync python -m pytest -q \
  tests/test_shared_width.py tests/test_shared_norm_staircase.py \
  tests/test_shared_norm_projection.py tests/test_shared_norm_probe.py \
  tests/test_shared_norm_scale.py
```
