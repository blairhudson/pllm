# Radix FSS private vocabulary feedback

`PrivateVocabularyPlan(..., algorithm="radix_fss")` opts into the faster
tournament. The default `"tree"` retains the existing path. For standalone
selection, pass `plan.schedule(operation)` and `plan.comparison_slots(operation)`
as one stage to `prepare_fast_vocabulary_steps`. For a resident plan, pass
`VocabularyFeedbackPlan.schedule()` and `.comparison_schedule()`. Use the
returned schedule digest and sum of prepared rounds for the peer commitment,
and give each `SharedComputeParty` only its own inventory. Use
`truncation="fss_lowbits_tree_highbits"` for the unchanged decoder floors.
The selector still returns a token share and embedding share; resident
`NetworkVocabularyFeedback.run()` still returns only the token share.

Each tournament level opens a difference masked uniformly in the 64-bit
ring. The parties batch one-use arithmetic FSS comparisons across lanes in
limbs of at most 10 bits. Each limb generates an incoming borrow when its
mask digit exceeds the opened digit, or passes it through when the digits
are equal. The equality share is the difference of two independently keyed
strict comparisons, with a public correction at digit zero. A packed
Beaver carry tree combines adjacent limbs. For 62-bit comparisons this
uses one masked opening, three carry exchanges, and one record move per
level. The signed-gap floor and strict right-win rule are unchanged.

For wide embeddings, each private move carries a shared one-hot over its
subtree instead of the embedding. Each party maps its final one-hot share
to the public embedding table and token IDs locally. Narrow embeddings
retain the packed record. No score, winner, or branch is opened. The
aggregate admission keeps the existing 16,384 opened-mask-element, 2 MiB
key, and 8 MiB material limits, plus the existing peer frame limits.

## Measurement

[Ordinary benchmark output](rtt30.json) uses generated inputs, shaped peer
TCP at 30 ms RTT, 100 Mbps down and 40 Mbps up per party. Both arms use the
same four-worker native Boolean prefix preparation. The installed extension
exposes that kernel; the radix arithmetic DCF uses the existing Python
implementation. Prep includes local issuance and key preparation. Online
excludes prep, handshake, and fixture reconstruction. Reported peer bytes
sum both TCP streams; offline material is encoded bytes per party. Client
traffic and remote delivery of correlations are outside this benchmark.

| Candidates | Width | Workload | Online, tree → radix | Duplex rounds, tree → radix | Peer bytes, tree → radix | Material bytes / party, tree → radix | Prep ms, tree → radix |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | Selection | 0.312 → 0.184 s | 18 → 10 | 15,602 → 5,532 | 7,494 → 10,350 | 2.2 → 10.1 |
| 16 | 4 | Selection | 0.639 → 0.372 s | 36 → 20 | 54,386 → 15,000 | 37,806 → 52,206 | 14.5 → 35.9 |
| 256 | 4 | Selection | 1.321 → 0.781 s | 72 → 40 | 685,060 → 123,816 | 644,046 → 888,846 | 94.3 → 205.3 |
| 4 | 4 | Resident, 3 decisions | 6.422 → 6.160 s | 360 → 342 | 177,942 → 169,338 | 142,900 → 144,232 | 178.7 → 174.7 |
| 16 | 4 | Resident, 3 decisions | 7.093 → 6.397 s | 396 → 360 | 204,126 → 183,066 | 158,668 → 166,498 | 196.4 → 190.6 |
| 256 | 4 | Resident, 3 decisions | 8.405 → 7.198 s | 468 → 396 | 442,998 → 314,190 | 468,268 → 601,378 | 348.8 → 259.2 |
| 256 | 896 | Selection | refused → 0.791 s | — → 40 | — → 160,860 | — → 916,614 | — → 186.8 |

At 256 candidates, width-four selection was 1.69× faster online and used 82%
fewer TCP bytes; the preparation bodies grew 38%. The width-896 control
exceeded the per-opening payload limit before any peer operation. The
radix arm ran within that limit.

The benchmark verifies exact token and embedding for each arm and every KV
prefix of the two-layer, three-decision resident fixture with an independent
integer oracle. The 62-bit selection fixtures include ties at signed
extremes. Resident comparison widths are 12–13 bits. This remains a test-local
dealer experiment with honest, non-colluding holders and a declared signed
logit bound. It does not qualify trained checkpoints, production routing, or
malicious-party security.

The regression command below passed 129 tests, including both selection
paths, signed extremes and ties, exact embeddings and resident KV prefixes,
replay, cancellation with in-flight keys, and whole-session budget refusal.

## Reproduce

Use the existing extension install from [native preparation](../native-prep/README.md).

```sh
PYTHONPATH=python .venv/bin/python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-prep-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).resolve().parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_vocabulary", run_name="__main__")
' --compare-fast --rtt-ms 30 --native-threads 4 > target/shared-vocabulary-fast-rtt30.json

PYTHONPATH=python .venv/bin/python -c '
import pathlib, pllm, sys
root = pathlib.Path("target/native-prep-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).resolve().parent == root
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_vocabulary.py tests/test_shared_party.py \
  tests/test_shared_carry_tree.py tests/test_shared_fss_truncation.py \
  tests/test_shared_output.py tests/test_shared_feedback_probe.py \
  tests/test_shared_layer_probe.py tests/test_shared_compact_fss.py \
  tests/test_shared_native_prep.py
```
