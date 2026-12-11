# BumbleBee resident K/V → QK

One in-process session runs `K0,V0,…,K4,V4,Q4` and forms 14 grouped
query-head scores over five committed keys. The two role-local owners
retain the independently scaled projected V shares; the score operator
reads K only. Only the 70 terminal signed scores are reconstructed, after
the owners and peers retire.

Generated checkpoint-free tests exercise exact-score/FP64 parity, late V
refusal (four committed pairs preserved; V floor, Q floor and score
triple canceled), late Q refusal (five pairs preserved; Q floor and
score triple canceled), and early Q refusal while the final K is staged.
The pinned reader uses one publisher-authenticated shard descriptor and
verifies both original ordered selection transcripts: common ranges go
to both digests; Q and V ranges go only to their own digest. The composed
plan binds both reviewed pins, the publisher pins, model geometry, and
the staged public projection sources. Sparse fixtures exercise pin and
payload substitutions without opening the trained checkpoint.

Complete-arm estimates: 56 BFV replies, 38,563,680 framed BFV bytes,
8,704 lift pairs, and 15,937,024 inner lift bytes. Eleven exact floors
use 2,176 mask elements and 52,224 carry products; the grouped score
uses one 4,480-element triple. `resource_quote()` gives launch floors of
3,363,475,168 B generated and 4,598,597,448 B pinned, including a 25%
margin and 2 GiB reserve; the pinned quote charges the checkpoint backing
once. These are estimates; inner lift bytes exclude peer envelopes and
preprocessing delivery. Results do not qualify a WAN or separate-process
deployment.

With the reviewed isolated interpreter and bindings, run
`test_live_generated_resident_qk[late-v]`, `[late-q]`, and `[score]` in
`tests/test_qwen_bumblebee_resident_qk.py`, with
`PLLM_TEST_BUMBLEBEE_RESIDENT_QK=1`. Use fresh owned scratch and JUnit
(`-o junit_family=legacy`), the existing monitored resource policy,
offline/thread limits, and the 600 s outer deadline. The pinned selectors
use `PLLM_TEST_BUMBLEBEE_PINNED_RESIDENT_QK=1` and an absolute local
`PLLM_BUMBLEBEE_PINNED_RESIDENT_QK_CACHE`. Run pinned cases only after
generated native qualification and a reviewed publisher/installation
binding. Stage the monitored score report and JUnit together; confirm
process retirement and swap counters at handoff.

## Trained Qwen layer-0 joined score: one-shot PASS

The reviewed pinned run `run.cbxVnlol` used source
`005b814e02162c44646bcbf5d404c0dade2ac05c`, launcher `6fe8c346…` and
publication helper `65f0515a…`. Exact installed origins, both publisher
pins, both selection pins, and the generated prerequisite passed
binding. The single local run passed all three ordered arms in 209.31 s
of pytest time (210.25 s launcher wall time):

| Measured gate | Late V | Late Q | Score |
| --- | ---: | ---: | ---: |
| Test time (s) | 47.069 | 77.763 | 84.231 |
| Retained byte-identical K/V rows per role | 4 | 5 | — |
| Terminal openings | 0 | 0 | 1 |
| Floors consumed / canceled | 9 / 2 | 10 / 1 | 11 / 0 |
| Lift pairs spent and retired | 5,120 | 8,704 | 8,704 |
| Unissued lift addresses canceled | 3,584 | 0 | 0 |
| Sampled aggregate peak RSS (B) | 217,890,816 | 233,029,632 | 244,973,568 |
| Minimum sampled availability (B) | 9,463,693,312 | 9,780,133,888 | 9,299,197,952 |

Each injected final-lane fault preserved both roles' prior KV state,
canceled the unused score triple, and retired material and peers before
the next arm. Neither fault opened or published a result. The complete
arm matched all **70 signed codes** against the independent integer
oracle. The FP64 comparison gave **0.01656% NRMSE** and **0.05889%**
maximum error/reference RMS (limits 1% and 5%).

Launch availability was 11,156,209,664 B against the 4,598,597,448 B
estimated floor. Pressure stayed normal; swap used stayed at
2,143,027,200 B and Mach Swapouts at 92,303,281 pages through final
retirement. After verdict consistency, scratch cleanup and final
telemetry, one exclusive directory rename published the score JSON and
PASS JUnit under `accepted/`; the JSON matches the JUnit score property.
No owned process group or staging remained.

Ordinary output is retained locally at
`target/bumblebee-pinned-joined-packet/run.cbxVnlol/`: `native.log`,
`accepted/native.xml` (`f39af836…`),
`accepted/bumblebee-resident-qk-score.json` (`e4d930c4…`), and host/process
samples. This pass covers one trained layer-0 score join. Trained softmax,
context, and full generation remain unqualified.

## Generated five-row decode context: one-shot PASS

Source `7c1c766bbffb10cdec2e2b3133aa9d16a27c81a3` and launcher SHA-256
`5afe3eb0cf97a8bb342b5494ba8287a8e5a4744d3857fffee3668a764849bfb9`
passed all three selectors in 157.00 s using the
[generated score prerequisite](../../target/bumblebee-resident-qk-packet/run.0rzxLv1E/native.xml).
BFV projections and centered lifts ran natively. Exact MPC for floors,
causal softmax, and weighted resident V used two local reference roles.

| Generated case | Result |
| --- | --- |
| Dense refusal | Public logit bound refused before material issuance; no opening. |
| Sparse late-floor fault | Both roles retained five byte-identical K/V rows. After 494 multiplication rounds per role, the unused final floor and carries were canceled; peers and material retired with no opening, staged file, or published context. |
| Sparse success | After 513 multiplication rounds per role and retirement, only terminal context opened. All 896 signed codes matched the independent integer oracle. Against independent FP64 exp-softmax, NRMSE was 0.00380010 (limit 0.01); maximum error/reference RMS was 0.00380613 (limit 0.05). |

Each sparse arm recorded 40 K/V and 16 Q positive BFV noise budgets,
38,563,680 framed BFV bytes, and 8,704 spent and retired lift pairs
(15,937,024 inner lift bytes). Launch availability was 11,089,248,256 B
against the 3,398,187,968 B floor. Across sparse arms the lowest sampled
availability was 8,639,545,344 B (2 GiB ongoing floor); peak sampled
aggregate RSS was 261,472,256 B (8 GiB cap, 50 ms sampling). Pressure
was normal and neither swap-used nor Mach Swapouts grew through the
post-exit check. No owned native process or binding staging remained.

Ordinary local outputs: [run log](../../target/bumblebee-native-context-packet/run.c8KXyLzC/native.log),
[three-case JUnit](../../target/bumblebee-native-context-packet/run.c8KXyLzC/native.xml),
and [sole success JSON](../../target/bumblebee-native-context-packet/run.c8KXyLzC/pytest/test_live_generated_resident_c1/bumblebee-context.json).
This pass covers one generated decode position. Trained context and full
generation remain unqualified.

## First trained attention gate

Replace the terminal score opening with a protected conversion at decode
position 4. For signed score code `c`, the real logit is
`c / (8*S_q*S_k)` (`D=64`); bind `S_q`, `S_k`, the target softmax inverse
unit `S_l`, and the exact signed rounding rule. Certify that
`floor(c*S_l / (8*S_q*S_k))` fits the conversion ring and lies within
`[-S_l/2, S_l/2]` before issuing material for a polynomial that requires
`|logit| <= 1/2`. A ring64 QK bound alone does not establish this domain.
Fail closed if public bounds cannot establish it; do not open or clip
scores to enter the polynomial.

**Retained evidence cannot certify the trained Q20 domain.** The accepted
JSON/JUnit and earlier trained score evidence retain source/plan digests,
parity, and resource measurements. They do not retain producer lane bounds
or an authenticated inequality against the exact trained score scale.
The digests bind descriptors; they do not reveal their bound tables.
BFV noise budgets, ring64 safety, and integer/FP64 parity do not bound
every admitted logit. Observed private scores are not admission inputs.

The smallest missing producer certificate can reuse the existing owners.
For the exact authenticated trained selection, bind the publisher and both
selection pins, score-composition digest, ordered Q/K floor owners and
their exact scales and bounds (or a verified derivation of those bounds).
Take each lane bound as `ceil(wide_bound/2^25)`, which covers mathematical
floor at the negative endpoint. For each query head `h` and causal key `t`
compute `B[h,t] = sum_i Q[h,i]*K[t,h//7,i]` over 64 lanes. The current
profile needs `max(B[h,t]) <= 4*S_q*S_k` and `max(B[h,t]) < 2^62`,
using the same committed scale and conversion at admission. A Q20 context
certificate would also bind the ordered V owners and establish
`2^21 * max_c(sum_t V[t,c]) < 2^62` before issuing context material.

The checkpoint-free oracle in `ebd889b8` checks the same owner derivation
on generated descriptors: the inclusive score endpoint passes, one code
over refuses, and the weighted endpoint at `2^62` refuses. This validates
the control, not a trained envelope. A producer must still attest the
actual trained bounds for the authenticated selection; missing, mismatched,
or over-limit certificates fail closed before context material issuance.

Then commit a five-position normalization and weighted-V schedule, with
certified positive normalizer/reciprocal range, probability error and
mass, and a signed accumulator bound for `sum_i p_i*V_i` in the
independent probability and V units. Decode must use all five keys;
qualify prefill causal exclusion in a separate case. Keep scores,
probabilities, and cache private and open only terminal context after
retirement, comparing against exact integer and independent FP64
references. This gate precedes context projection and decoder execution.
