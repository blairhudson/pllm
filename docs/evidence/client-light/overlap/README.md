# Overlap preparation across independent feedback pairs

[One matched run](rtt30.json): four independent two-decision responses per arm,
30 ms simulated RTT, 100 Mbps download and 40 Mbps upload enforced per party.
Both arms used the generated two-layer, width-four [shared-prefix fixture](../shared-feedback/README.md#integrated-lookup-and-shared-prefix)
with staircase RMSNorm, tight reciprocal lookup, normalization factor
cancellation and hybrid-tree truncation. Both used four native expansion
threads and one local preparation worker.

| Arm | Wall (s) | Cold (s) | First pair done (s) | Drain (s) | Inter-pair inventory stall (s) | Prep overlapping prior online (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial preparation | 8.570 | 0.194 | 2.131 | 2.199 | 0.671 | 0.000 |
| One-ahead preparation | 7.884 | 0.250 | 2.166 | 1.907 | 0.000 | 0.603 |

One-ahead saved **0.686 s (8.0%)** across four responses in this run. All
three later inventories were ready before their response needed them.
The first response did not get faster. Native prep wall per pair ranged
from 0.194–0.278 s serial and 0.200–0.255 s one-ahead; measured online
execution ranged from 1.881–1.905 s and 1.882–1.895 s, respectively.
The SDK separately timed a 662-byte handshake (15–18 ms).

The serial arm finishes a response before submitting the next preparation.
The overlap arm starts preparation of only the next response while the
previous one runs. Each response has fresh input shares, an independently
admitted session, one inventory per party and its own shaped peer
connection. Only one response executes at a time. The local preparation
phase issues and expands real material. It has no WAN delivery traffic.

Across all eight sessions the integer oracle matched `[0, 1]` and all
16 selected KV words. Each pair consumed 157,875 fresh material bytes
per party across 111 dependent duplex exchanges and used 39,813 online
TCP stream bytes in each direction. The enforced WAN ledger includes the
separate handshake, for 40,144 stream bytes each way per response.

Wall includes preparation, peer setup and handshakes, execution,
verification and cleanup. Cold is time through the first execution's
launch; drain runs from penultimate completion through the end of the arm.
Inter-pair inventory stall counts time spent waiting for material after
the first response. The overlap column is the intersection of measured
preparation windows with the previous response's online execution window;
it excludes overlap with peer setup and handshakes. JSON records all
phase timings and WAN ledgers per response.

This finite, serial-then-overlap run covers independent generated responses.
It does not measure sustained tokens, continued generation, dealer
delivery, or production inventory refill.

## Reproduce

Use the installed native extension at `target/native-prep-installed`
([installation](../native-prep/README.md#reproduce)) and checkout Python:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pllm, runpy
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_overlap", run_name="__main__")
' --pairs 4 --rtt-ms 30 --native-threads 4 > docs/evidence/client-light/overlap/rtt30.json

PYTHONPATH=python .venv/bin/python -c '
import pllm, sys
pllm.__path__.insert(0, "target/native-prep-installed/pllm")
import pllm._native
pllm.__path__.pop(0)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -q tests/test_shared_overlap_probe.py tests/test_shared_feedback_probe.py tests/test_shared_layer_probe.py
```

14 tests passed. They cover matched output and ledger parity, one-ahead
ordering, input preparation failure, online failure and caller
cancellation. Failure tests verify both the active and ahead inventories
retire, active peers close, and no third response is prepared.
