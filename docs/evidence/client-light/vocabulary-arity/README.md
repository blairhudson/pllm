# Mixed-arity private vocabulary selection

For the full 256-row head, a final eight-way group saves **three selector
exchanges** at the same split prefix. At response scale, its additional keys
leave fewer available for the decoder. With two-exchange split comparisons,
the `(2, 2, 2, 4, 8)` tournament and four split levels achieve **48 decoder +
16 selector = 64 peak continuation exchanges**. The shaped run reached
0.778 stocked and 0.700 replenished tokens/s.

## Exact selector

Each group batches signed differences for all pairs. A tie is a loss for
the later row. Each non-last row subtracts one from its shared loss count
and uses an exact short floor to select zero losses. The last indicator is
one minus the sum of the others. A binary group uses its comparison
directly. The first record is a public-affine projection of the selector
shares; later moves use the existing Beaver products on shared score
differences and either shared record differences or disjoint one-hot
supports. The final group needs no selected score.

The SDK graph binds the arity sequence, selector schedule and public
records. All exact masks and products are preflighted before selection;
openings and material reuse are checked by the existing party/session
runtime. Records retain the token ID, embedding and precomputed QKV when
the response has another step. Neither party reconstructs any of those
fields or the losses, selectors or scores.

## Full-response admission estimates

All rows use the width-16, two-layer fused decoder, precomputed QKV and
batched folded gates, with 16 decisions at 256 candidates. `2^n` denotes
`n` consecutive binary levels. "3 / 2" compares three- and two-exchange
split encodings with the same geometry. Estimates below use the SDK's
default whole-response allocation; short rank floors share its key budget
with decoder floors.

| Arities | First split levels | Selector exchanges (3 / 2) | Peak continuation (3 / 2) | Allocated keys / party |
| --- | ---: | ---: | ---: | ---: |
| `2^8` (binary) | 2 | 20 / 18 | 69 / 67 | 2,095,875 B |
| `2^8` (binary) | 3 | 22 / 19 | 70 / 67 | 2,095,285 B |
| `2^6,4` | 3 | 21 / 18 | 69 / 66 | 2,096,317 B |
| `2^4,4,4` | 3 | 20 / 17 | 68 / 65 | 2,096,723 B |
| `2^5,8` | 2 | 17 / 15 | 68 / 66 | 2,094,803 B |
| `2^5,8` | 3 | 19 / 16 | 68 / 65 | 2,094,979 B |
| `2^3,4,8` | 4 | 20 / 16 | 68 / 64 | 2,094,627 B |
| `2^3,8,4` | 4 | 20 / 16 | 68 / 64 | 2,094,659 B |

With a three-level split prefix, a late eight-way group adds 145,600
selector key bytes per party over 16 decisions. It cuts selector depth
by three but peak response depth by only two after default reallocation.
Moving the eight-way group to level three admits with three split levels
but raises the peak to 72 / 69; splitting just two levels leaves it
key-bound at 2,761,649 B. A final 16-way group with three split levels
needs at least 2,199,761 B, over the 2 MiB cap. A four-way first level
needs 17,929 floor/lookup elements against 16,384. A final 32-way group
after three binary levels exceeds both caps.

At 63 continuation exchanges with prefill unconstrained, the
minimum-key quote admits `2^3,4,8` with four two-exchange split levels
(2,083,074 B), `2^5,8` with six (2,070,052 B) and `2^4,4,4` with five
(2,081,996 B). The binary three-split comparison needs 2,145,261 B.
These figures price an allocation objective separate from the default
one; 63 was not measured.

## Measured execution

[Local output](admission-and-local.json) includes the quotes and one
actual isolated selection per arm using two peer sessions on in-process
queues. Every arm matched the signed integer oracle for row 131, the
first of two tied maxima. The peer frame counts matched issuance and
both inventories were depleted. At three split levels the late-eight
arm took 19 / 16 exchanges versus 22 / 19, and used 54,800 B of keys per
party versus 45,700 B. The isolated result excludes the decoder and WAN.

[Shaped output](split4-late8-wan.json) is the `2^3,4,8` arm with four
two-exchange split levels. Both 16-decision responses matched the
unfused integer oracle for every token, embedding and resident KV.
Each response exhausted its stock and was followed by fresh refill.
The simulated link enforced 100 Mbps down / 40 Mbps up per party with
30 ms RTT. The trusted dealer was local and client shares stayed in
process. Per party the issued response used 2,094,627 B of keys,
3,307,993 B of material and 13,001 floor/lookup elements. The two cycles
used 16,534,108 dealer-plus-peer TCP bytes. The 0.75 tokens/s threshold
was met with ready stock; the replenished rate was 0.700 tokens/s.

With the native arithmetic extension installed:

```sh
export PYTHONPATH=python
.venv/bin/python -m pytest -q tests/test_shared_vocabulary_arity.py
.venv/bin/python examples/benchmarks/client_light_vocabulary_arity.py
.venv/bin/python examples/benchmarks/client_light_vocabulary_cycle.py \
  --width 16 --single-opening --fused-decoder --transformed-only \
  --native-threads 4 --candidates 256 --decisions 16 --rtt-ms 30 \
  --split-selector-levels 4 --packed-split-two-exchange \
  --fold-gates --batch-folded-gates --selector-arities 2 2 2 4 8
```
