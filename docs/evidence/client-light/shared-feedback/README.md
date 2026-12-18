# Two resident layers and private binary lookahead

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_shared_feedback --rtt-ms 30
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_shared_feedback --compare-rounds --rtt-ms 30
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_feedback_probe.py tests/test_shared_layer_probe.py
```

## Result

[One matched run](rtt30.json) at 30 ms RTT with 100 Mbps down and 40 Mbps
up shared per party. Times exclude a separate 666-byte handshake (17–18 ms).

| Two decisions | Rows/layer | Duplex exchanges | TCP bytes each way | Fresh bytes/party | Local prep (s) | Online (s) | Prep + online (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 2 | 554 | 141,162 | 94,900 | 3.821 | 9.951 | 13.772 |
| Lookahead | 4 | 278 | 93,182 | 198,800 | 7.911 | 4.990 | 12.901 |

Lookahead nearly halved online time but used 2.09× as much one-use
material. Including local issuance, elapsed time fell just 6.3%. Fresh
bytes count encoded keys, masks and triples, excluding expanded keys and
delivery. The online gain comes from evaluating both positions in one
pass. Keeping shares resident avoids boundary transfers but leaves both
layers' internal waits: `2 × 136 + 5` for the head `+ 1` for selection.

At 15 ms one-way propagation, 278 sequential duplex exchanges alone cost
4.17 s. For two decisions in two seconds, even free compute and serialization
allow at most 133 exchanges. Preparation also has to keep up: this local
dealer took 7.91 s for the pair. Neither budget supports sustained 1 TPS.

## Reduced-round follow-up

[Matched follow-up](rounds-rtt30.json) repeats both schedules on the same
30 ms RTT, enforced 100/40 Mbps profile. All four arms use
[faster local key expansion](../dpf-expansion/README.md). Reduced arms add
[attention simplification, tree carries and staircase RMSNorm](../shared-layer/README.md#reducing-dependent-exchanges).
All returned `[0, 1]` and the same 16 KV words. Times exclude the handshake.

| Two decisions | Exchanges | TCP bytes each way | Fresh bytes/party | Local prep (s) | Online (s) | Prep + online (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 554 | 141,162 | 94,900 | 0.889 | 9.423 | 10.313 |
| Lookahead | 278 | 93,182 | 198,800 | 1.548 | 4.767 | 6.314 |
| Reduced serial | 348 | 92,706 | 120,896 | 1.092 | 5.992 | 7.084 |
| Reduced lookahead | 181 | 72,915 | 253,168 | 2.172 | 3.116 | 5.288 |

Compared with matched lookahead, reduced lookahead saved 34.6% online
and 16.3% including preparation, while requiring 27.3% more fresh bytes.
The pair achieved 0.64 decisions/s online or 0.38 including local issuance.
These are single-pair rates. Even with perfect overlap, both the **2.715 s**
propagation floor and the measured 2.172 s of local preparation exceed the
two-second budget. At least 48 more exchanges must go before 1 TPS is
possible at this RTT, even ignoring computation and serialization.

## Integrated lookup and shared prefix

[Nine matched arms](lookup-rtt30.json), 30 ms RTT, 100 Mbps down / 40 Mbps
up per party. Run after the [native install](../native-prep/README.md#reproduce):

```sh
PYTHONPATH=target/native-prep-installed uv run --no-sync python -c 'import pllm,pllm._native,runpy; pllm.__path__.insert(0,"python/pllm"); runpy.run_path("examples/benchmarks/client_light_shared_feedback.py",run_name="__main__")' --compare-lookup --native-threads 4 --rtt-ms 30
```

Each row covers one pair of decisions. All use four native expansion workers
except the Python control. Timing excludes handshake, input sharing, dealer
delivery and verification. All nine matched `[0, 1]` and all 16 selected KV words.

| Schedule | Exchanges | TCP bytes each way | Fresh bytes/party | Local prep (s) | Online (s) | Sum (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reduced Newton lookahead | 181 | 72,915 | 253,168 | 0.345 | 3.088 | 3.433 |
| Lookup | 113 | 63,939 | 711,396 | 1.058 | 1.950 | 3.008 |
| + tight bound | 111 | 42,399 | 195,156 | 0.253 | 1.870 | 2.123 |
| + shared prefix | 111 | 39,813 | 161,139 | 0.170 | 1.898 | 2.068 |
| Tight lookup, serial control | 220 | 53,517 | 93,380 | 0.146 | 3.735 | 3.881 |
| Shared prefix + cancellation, Python | 111 | 39,813 | 157,875 | 1.096 | 1.878 | 2.974 |
| Shared prefix + cancellation, native | 111 | 39,813 | 157,875 | 0.189 | 1.927 | 2.116 |
| Same, dense packets | 111 | 39,813 | 157,875 | 0.192 | 1.913 | 2.105 |
| Same, seeded + packed | 111 | 39,813 | 157,875 | 0.300 | 1.900 | 2.200 |

- [Exact lookup](../shared-layer/README.md#exact-reciprocal-lookup) saved
  34 exchanges per layer. Propagating public normalization bounds reduced
  comparisons from 576 + 1,980 to 60 + 72. Layer two now admits inputs up
  to 99 and outputs up to 238. The head needs 9 rather than 11 sign bits,
  saving two more exchanges across the pair.
- Shared prefix projects and normalizes three rows rather than four. Causal
  attention still runs two complete branches with fresh correlations.
  Prompt KV is common, so only nine words need secret selection. Fresh
  material dropped 17.4%; dependencies stayed identical.
- [Factor cancellation](../fusion/README.md) removed four shift bits at
  every RMSNorm weight floor, saving 3,264 bytes per party but no exchanges.
  On this same schedule [native expansion](../native-prep/README.md) reduced
  total local issuance time by 5.79× versus Python.
- [Compression](../compact-prep/README.md) reduced the two encoded packets
  from 315,898 to 250,145 bytes, saving an estimated 13.2 ms of serialization
  at 40 Mbps aggregate dealer upload. Local preparation took 108 ms longer.
  Both formats reached the same 178,911 bytes per party at READY, including
  expanded tables excluded from the fresh-material column.

Fastest observed sum: **2.068 s**, or **0.967 decisions/s** including local
preparation (1.054 online). The 111 exchanges impose a 1.665 s propagation
floor. Single samples do not resolve small timing differences or demonstrate
sustained throughput. The 100-exchange, 1.75 s online and 1 TPS combined
targets remain open; the 0.25 s local preparation target was met.

## What was verified

Both original arms use the [shared layer](../shared-layer/README.md) with batched
gate/up and hybrid exact signed floors. Two width-four layers share a single
peer session and one-use inventory per party. The output share of each first
layer feeds the second locally, with no conversion or boundary message. The
layers themselves still run in sequence. Capacity is two; MLP scales differ
from the single-layer fixture to keep the second layer in range. The hidden
input bounds are 80 and 124, and the last output bound is 957. The binary
head compares coordinates 2 and 0: negating the exact 11-bit floor of their
difference gives a secret bit, with ties going to token zero.

- **Serial:** run one prompt row, form the next shared input as public
  embedding zero plus the secret bit times the public embedding difference,
  then append one row to both layers' caches.
- **Lookahead:** batch both possible two-row sequences, duplicating the
  prompt. Causal attention prevents candidate leakage into the first
  decision. One final batched multiplication selects the next decision and
  all 16 KV words using the shared first bit. Only selected shares return.
  KV covers the prompt and first generated token; the second token has not
  yet been fed back.

The harness reconstructs after timing and checks both decisions `[0, 1]`
and all selected keys and values against integer greedy prefix replay.
Tests also force branch one and a first-position tie, and inject failure
before selection to check session abort, cache retirement and inventory burn.
Frame counts, openings, consumed material and directional TCP bytes are
checked against the schedule and pacer.

This is exhaustive lookahead over two public alternatives, not a learned
draft model. Both branches run even when one is discarded. Exhaustion does
not scale to a large vocabulary. These generated approximations use a local
trusted dealer, test peer identities and two party-local runtimes in one
process. Only peer TCP is shaped. No client or dealer delivery, trained
weights, general vocabulary head, continued generation or sustained refill
was measured.
