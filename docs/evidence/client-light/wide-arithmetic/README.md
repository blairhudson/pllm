# Single-opening 16-bit floors

The [matched WAN run](rtt30-python.json) took **56 exchanges per decision
pair** with single-opening arithmetic floors, down from **60** with split-byte
floors. Both met the 64-exchange target in all three cycles. Every response
returned `[0, 1]` and matched the independent integer oracle for every
committed KV prefix.

Both arms used the same generated two-layer lookahead decoder, prefix attention
reuse, adaptive short floors, indexed reciprocals and fused scores. Dealer and
peer TCP used the same simulated 30 ms RTT and shared 100 Mbps download /
40 Mbps upload per party. This run used the Python comparison and preparation
paths.

| 16-bit floor | Exchanges/pair | Dealer TCP B/holder | Peer TCP B/direction | READY TPS | Replenished TPS |
|---|---:|---:|---:|---:|---:|
| Split-byte (`fused`) | 60 | 154,105 | 23,982 | 1.897 | 1.396 |
| Arithmetic (`wide_fused`) | 56 | 152,473 | 22,740 | 2.010 | 1.797 |

Peer bytes include the handshake. Replenished TPS charges each response and
its replacement inventory, including issuance, delivery and holder preparation.
The arithmetic arm reduced logical material from 154,459 to 152,395 bytes
per party and removed 24 carry triples. Each comparison key is 424 bytes per
lane per party, plus 24 bytes of exact-floor mask shares. Both arms charged
626 opened elements to admission.

`prepare_wide_steps(..., wide_arithmetic=True)` binds 16-bit slots into the
existing compact dealer record and one-use arithmetic runtime. It preserves
the 16,384 opened-element, 2 MiB key and 8 MiB material-body limits. Native
bindings expose separate wide entry points; the default arithmetic interface
still accepts shifts 1–10.

```sh
PYTHONPATH=python .venv/bin/python examples/benchmarks/client_light_wide_arithmetic.py
```
