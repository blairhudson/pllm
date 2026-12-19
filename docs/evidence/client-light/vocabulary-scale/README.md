# Exact private vocabulary scale

[Measured run](rtt30.json): both holders executed every admitted selection
for 512 and 1,024 candidates. Each decision matched the clear integer
`argmax` and reconstructed the exact selected embedding. The width-four
seeded table and signed logits exercise an all-minimum tie (index 0), a
unique maximum at the last index, a maximum tied across root subtrees, and
a maximum tied within the right subtree. Logits span −32,767 to +32,767.

`PrivateVocabularyPlan(algorithm="radix_fss", single_opening=True)` uses
stock 16-bit exact arithmetic floors with packed controls. Two measured
duplex exchanges per level cover one comparison opening and one Beaver
record move; no supplemental comparison inventory or carry triples.

| Candidates | Exchanges per decision | Move products per decision | Max move payload | Key bytes per decision per holder | Admitted decisions | First refusal / requested key bytes per holder |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 18 | 4,606 | 10,321 B | 210,532 | 9 | 10 / 2,105,320 |
| 1,024 | 20 | 10,238 | 20,562 B | 421,476 | 4 | 5 / 2,107,380 |

The aggregate 2 MiB key cap binds each first refusal, before correlated
material issuance. Both admitted sessions fit the 16,384 floor-element,
8 MiB per-holder material, and 128 KiB peer-payload caps. Plan construction
also rejects 2,048 candidates, 1,023 non-power-of-two candidates, 512
candidates on the legacy radix path, and a logit bound of 32,768.

The run uses enforced simulated 30 ms RTT and shared 100 Mbps download /
40 Mbps upload per party. Median peer selection took 340 ms at 512
candidates and 378 ms at 1,024, excluding the handshake. Each decision has
independent input shares and one-use material; its tournament runs in
the same admitted session as the other decisions of that arm. The fixture
client and test dealer are local. No decoder, networked preprocessing
delivery, or inventory refill is measured.

```sh
mkdir -p target/vocabulary-scale
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_vocabulary_scale.py \
  > target/vocabulary-scale/rtt30.json
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_vocabulary_scale.py
```
