# Private greedy vocabulary feedback

`PrivateVocabularyPlan.schedule()` declares the exact floors and Beaver
products for a public, power-of-two shortlist of 4–256 candidates.
`PrivateVocabularyPlan.select()` takes one party's `(1, N)` logit share and
returns a session/channel-bound `TokenShare` plus that party's `(1, 1, width)`
embedding share. The candidate token IDs are the public row indices.

Each tournament level compares adjacent records in one batch using
`-floor((left - right) / 2**bits)`. The model or input contract must guarantee
`abs(logit) <= B` and `0 < 2*B < 2**62`; `bits = (2*B).bit_length()`.
The right record wins only on a strict increase, so ties keep the lowest
index even when tied candidates are in different subtrees. In the first
level the public ID and embedding moves are local affine operations. Each
later level packs the private record into one Beaver move, omitting the
score on the last level. All level sizes and operation IDs are public and
fixed; the peer channel carries masked openings and no clear scores,
indices, or branch decisions.

`VocabularyFeedbackPlan.graph()` binds the public weights, embeddings,
numeric bounds, and decode schedule to the peer commitment.
`NetworkVocabularyFeedback.run(prompt_share)` processes one prompt row;
subsequent `run()` calls use the resident selected embedding share and
resident KV. Only a token share returns to the caller. The fixture client
reconstructs the decision with `reconstruct_token`; benchmark-only checks
also reconstruct separate embedding and KV share copies outside the online
timer. A standalone selector caller supplies the graph commitment containing
its public plan and uses distinct admitted operation IDs.

## Evidence

The generated fixture covers a signed-extreme tournament with tied winners
and a width-four two-layer decoder with one prompt followed by two
consecutive resident decode steps. Each step's token, selected embedding,
and every resident KV word match independent integer prefix recomputation.
The transport uses shaped TCP, 30 ms RTT, 100 Mbps download and 40 Mbps
upload per party. Test-local issuance and expansion take place before the
single peer session in each arm. Preparation times cover local material
issuance and expansion; online times exclude handshake and fixture
verification. The material ledger counts correlated bodies and encoded keys,
and the TCP ledger measures peer streams, including framing; neither includes
a network path for preprocessing or client traffic.

[Measured output](rtt30.json), one run with four native preparation threads:

| Candidates | Arm | Decisions | Duplex rounds | Material bytes per party | Peer TCP bytes | Local prep | Online |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Signed-extreme selection | 1 | 18 | 7,494 | 15,602 | 2.2 ms | 0.294 s |
| 16 | Signed-extreme selection | 1 | 36 | 37,806 | 54,386 | 17.1 ms | 0.612 s |
| 256 | Signed-extreme selection | 1 | 72 | 644,046 | 685,060 | 67.1 ms | 1.234 s |
| 4 | Resident feedback | 3 | 360 | 142,900 | 177,942 | 170.4 ms | 6.156 s |
| 16 | Resident feedback | 3 | 396 | 158,668 | 204,126 | 166.1 ms | 6.714 s |
| 256 | Resident feedback | 3 | 468 | 468,268 | 442,998 | 319.4 ms | 8.006 s |

The selection arm uses 62-bit comparisons to exercise signed extremes; the
resident fixture's head permits 12–13-bit comparisons. Rows sum their
respective measured steps and exclude handshake bytes.

The regression command below passed 82 tests, including signed extremes,
cross-subtree ties, replay, graph mismatch, cancellation, and exact resident
KV and feedback parity.

Existing caps reject the 256 × 896 embedding move: level 1 needs 57,472
elements and 919,638 payload bytes versus 16,384 elements and 131,072 bytes.
At width four, a 64-decision, 256-candidate selection-only request at a
10-bit comparison width hits the existing 2 MiB per-party FSS key cap before
issuance. Neither refused arm runs online.

This is a generated fixture using honest, non-colluding party-local
computation and a test-only local dealer. It does not qualify a trained
checkpoint, malicious-party security, a distributed issuer, or production
compiler placement.

## Reproduce

Use checkout Python with the four-thread-capable native module already
installed as in [native preparation](../native-prep/README.md).

```sh
PYTHONPATH=python .venv/bin/python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-prep-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).resolve().parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_vocabulary", run_name="__main__")
' --rtt-ms 30 --native-threads 4 > target/shared-vocabulary-wan-30ms.json
```

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_vocabulary.py tests/test_shared_party.py \
  tests/test_shared_carry_tree.py tests/test_shared_fss_truncation.py \
  tests/test_shared_output.py tests/test_shared_feedback_probe.py tests/test_shared_layer_probe.py
```
