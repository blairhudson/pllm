# Comparison-key delivery: one dealer copy, one holder relay

**Result:** forwarding losslessly cuts dealer upload by 45.0% in a local
50-bit protected comparison probe. Each holder still receives one complete key;
total delivery traffic increases by the relay envelope bytes. Full-width layer
estimates remain at tens to hundreds of seconds per quoted request. Keep this
as a dealer-uplink experiment, with no runtime routing change.

## Reproduce

```sh
RUST_MIN_STACK=8388608 cargo test --offline --locked -j1 -p pllm-garble --lib \
  fusefss_backend::dcf:: -- --nocapture --test-threads=1
PYTHONPATH=python uv run --no-sync pytest -q tests/test_comparison_delivery.py
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_delivery \
  docs/evidence/fusefss-sdk/layer/quotes.json \
  --output docs/evidence/client-light/delivery/layer-estimates.json
```

## What changed on the wire

[`compact_dcf`](../../../../crates/pllm-garble/src/compact_dcf.rs) samples two
independent 128-bit roots and gives both parties identical per-level corrections
and final group words. The existing scalar codec writes `root || final || path`
with `24 + 26k` bytes at input width `k`; the older vector adapter uses
`32 + 34k`. The relay sends only `final || path`, including the shared
control bytes. It sends neither root, either mask share, either party's
auxiliary shares, nor any generator seed. Additional seed traffic is zero;
the existing 16-byte private roots are charged separately and still sent fresh.

The local experiment uses the FuseFSS typed comparison's native material
packet (`120 B` envelope, `8 B` party-specific mask, `1,324 B` scalar key).
The relay holder gets its original packet from the dealer. The other gets its
own header, mask, root and checksum directly (`144 B`); it receives `1,308 B`
of corrections in a `120 B` relay envelope. The receiver reconstructs its
original packet byte for byte and uses the native one-use importer, masked
opening and evaluation. A separate check splices in corrections from fresh
foreign material, observes import refusal and verifies the claim burned.
The vector probe also checks exact imported bytes and both-coordinate
evaluation with fresh keys across all 50 input widths.

## Local protected result

Each arm runs 1,024 ring-50 comparisons and matches an independent clear
predicate on signed and unsigned boundary inputs. Each comparison uses freshly
issued material, and a second online start is refused. Both arms are local
in-process debug runs with no network or bandwidth shaping.

| Arm | Dealer → A / B (B) | Relay upload A / B (B) | Holder delivery download A / B (B) | All-link delivery (B) |
| --- | ---: | ---: | ---: | ---: |
| Direct | 1,486,848 / 1,486,848 | 0 / 0 | 1,486,848 / 1,486,848 | 2,973,696 |
| Alternating relay | 817,152 / 817,152 | 731,136 / 731,136 | 1,548,288 / 1,548,288 | 3,096,576 |

Relay framing adds `122,880 B` (+4.13%) to total delivery. Both arms also
exchange `90,112 B` of online peer frames per direction, for all-link totals
of `3,153,920 B` and `3,276,800 B` including those frames. No packets reach
a client. The local process observes both roles for assertions only. One debug
run took 0.960 s direct and 1.031 s relayed; material issuance, transfer copies
and import accounted for 0.463 s and 0.534 s respectively. These timings are
local diagnostics; the control ran first.

## Full-width layer estimates

See [SDK output](layer-estimates.json) for dealer, relay and per-holder
counters. The input is the existing generated width-896, MLP-width-4,864,
four-input/two-selection quote on `tensor-rms-v1`; there was no layer execution
or WAN measurement in this experiment. Comparison bytes are 96.2% of logical
material under prefix replay. The quote does not give a per-width DCF
inventory. The estimator bounds how many 16-byte roots to retain using the
valid 50–1,324 byte scalar key sizes and the `24 + 26k` encoding equation. The
result is a size bound, not evidence that either endpoint's key mix occurs.

Every arm has the same 100 Mbps download and 40 Mbps upload per party, shared
by concurrent flows, and 30 ms RTT. `WanTimeline` releases the relay after its
dealer group arrives. Estimates use 64 ordered delivery groups, price a
120-byte application envelope per up-to-64-KiB relay payload, and omit TCP/TLS,
acknowledgements, authentication manifests, CPU, storage, burns and compute.
The overlap screen puts the quoted independent peer traffic on the same links
at time zero to expose contention; it does not schedule online protocol rounds
or propose foreground refill.

| Scope | Direct offline (s) | Alternating offline (s) | Single relay with peer overlap (s) | Alternating with peer overlap (s) |
| --- | ---: | ---: | ---: | ---: |
| Prefix replay, logical material | 294.069 | 156.558–199.422 | 165.429–199.422 | 156.558–199.422 |
| Prefix replay, existing native packet bound | 356.239 | 218.728–261.593 | 218.728–261.593 | 218.728–261.593 |
| Resident KV projection, logical material | 180.405 | 96.173–122.432 | 101.913–122.432 | 96.173–122.432 |

At the most favorable replay endpoint, dealer upload shifts from
1,470,268,304 to 771,705,944 bytes. With alternating relay each holder still
downloads about 736 MB, uploads about 350 MB of relay data, and has another
127 MB of quoted peer upload. All-link delivery rises by 1,282,560 bytes.
A fixed relay's uplink can become the limiting direction when online traffic
contends; alternating keeps the dealer limiting in these estimates. The
favorable resident estimate still needs 474 MB of dealer upload for two
selections on this one-layer quote, about 94.8 s of upload alone. Current
online comparison work, round trips and holder-local inventory do not shrink.
The resident quote is a projection without qualified private cache execution.

## Trust and integration boundary

Under the existing trusted independent dealer and non-colluding,
honest-but-curious holder assumptions, each relay message is a deterministic
projection of bytes both holders already receive. It adds no new key data to
either holder's view; this reasoning applies only when relay choice, schedule,
sizes, and retries or abort notifications expose no secret-dependent metadata.
Corrections remain protected material; keep links confidential and never
expose both roots, private shares or dealer mask state to a holder or relay.
The experiment does not establish malicious-provider security.

Before live integration, authenticate both dealer links and the relay link;
bind each correction digest to dealer-authenticated model/plan, session,
issuance, operator/step, lane or chunk, geometry, sender and recipient.
Validate this binding before accepting fragments. SHA-256 checksums in the
probe detect corruption; they do not authenticate a courier. Admit and bound
staging and storage independently for native packets, both fragments and
relay queues; enforce expiry, authenticated readiness at both holders, and
burn on mismatch, loss, cancellation, replay or partial delivery. Keep
production guard, restart protections and idle-only refill intact. The
native probe covers one scalar gate and the vector codec, not a composition
exporter, all operand layouts or a full-layer custody ledger.
