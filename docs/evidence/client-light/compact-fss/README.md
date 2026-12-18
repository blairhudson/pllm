# Compact arithmetic FSS for exact short floors

The [16-decision run](shared-compact-16-rtt30.json) used the same zero-square
attention, reciprocal lookup, 30 ms RTT, shared 100 Mbps download / 40 Mbps
upload per party, and four native point-preparation threads in all three arms.
All 16 tokens and every selected KV prefix matched the integer oracle.

| Floors | Exchanges | TCP bytes each way | Key bytes/party | Ready comparison bytes/party | Body bytes/party | Local prep (s) | Online (s) | Prep + online decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split-byte | 792 | 390,657 | 1,952,960 | 2,261,896 | 2,600,048 | 2.184 | 13.486 | 1.021 |
| Budgeted dense tables | 701 | 376,983 | 2,086,796 | 2,391,148 | 2,717,900 | 2.158 | 11.944 | 1.135 |
| Compact | 619 | 364,900 | 936,250 | 790,688 | 1,562,548 | 0.426 | 10.769 | 1.429 |

Compact saved **55.1% of key bytes and 82 exchanges** against budgeted dense
tables, and **52.1% of key bytes** against split-byte. The 173 single-opening
floors used 402,936 bytes of arithmetic DCF keys and 3,072 bytes of small dense
tables per party. Packed Boolean DPF used 412,738 issued bytes per party; wide
keys accounted for the remaining 117,504. The compact arm had 267,176 expanded
Boolean prefix bytes per party, including wide prefixes. It ran at 1.486
decisions/s online and took 11.253 s for the entire measured arm.

`key_bytes` counts issued comparison payloads, including dense tables. Ready
comparison bytes count live keys and lookup payloads after expansion. Compact
packed Boolean keys discard their encoded body when the prefix is ready;
stock wide/Boolean keys keep both. Body bytes follow the SDK material ledger
(issued keys, mask shares and triples; expansion reported separately). None of
these counts include Python/allocator overhead or serve as RSS measurements.
Local prep includes dealer issuance and prefix expansion, excluding scheduling
and admission. Online excludes the separate handshake and oracle checks. The
JSON includes per-step ledgers, the handshake and the whole-arm time.

## Runtime

Select `truncation="compact"` in `prepare_shared_steps` or pass it to
`measure_sustained_arm`. The SDK prices packed Boolean floor keys, then upgrades
whole short floor slots in ascending added key bytes, up to half the stock
tree key quote when feasible. An upgraded floor uses the smaller of a dense
ring table and a compact DCF key. Wide floors keep their split-byte schedule.
The ordinary opening, key, material, shape, and stage limits still apply
before issuance.

The scalar DCF uses the constraint/correction algebra of [Boyle et al.,
Figure 1](https://eprint.iacr.org/2020/1392) and the existing Rust
`compact_dcf.rs`, with separate HMAC domains and output ring `2**64`. The Rust
scalar DCF is private and limited to 50 output bits; the Python carry needs
full 64-bit additive shares. For a `b`-bit short floor the arithmetic body is
`24 + 25*b` bytes per lane, with no expanded table. Each party evaluates its
share of `opened_low < mask_low` after the same masked opening used by dense
arithmetic FSS. The SDK applies the exact signed-floor wrap correction.
The fallback reuses the point-key tree and Boolean-to-arithmetic path, packing
up to 128 point values into each terminal leaf to reduce the key body.

This is a test-dealer reference over a generated two-layer decoder. Only peer
TCP is shaped. The Python DCF and packed DPF have correctness regressions;
they have no independent cryptographic or side-channel review.

The regression command below passed 71 tests, including comparison boundaries,
signed floor/wrap cases, replay, cancellation, malformed openings and rejection
before issuance.

## Reproduce

Use the existing [native-prep install](../native-prep/README.md#reproduce):

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_compact_fss", run_name="__main__")
' --native-threads 4 --rtt-ms 30 --decisions 16

PYTHONPATH=python uv run --no-sync python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_compact_fss.py tests/test_shared_wide_truncation.py \
  tests/test_shared_arithmetic_fss.py tests/test_shared_sustained.py
```
