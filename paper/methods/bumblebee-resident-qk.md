# BumbleBee resident K/V → QK

One reference session runs `K0,V0,…,K4,V4,Q4` and forms 14 grouped
query-head scores over five committed keys. The two role-local owners
retain the independently scaled projected V shares; the score operator
reads K only. Only the 70 terminal signed scores are reconstructed, after
the owners and peers retire. This is an in-process qualification.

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
binding. Retain the monitored score report separately from refusal
properties, and confirm process retirement and swap counters at handoff.

## First attention gate

Replace the terminal score opening with a protected conversion at decode
position 4. For signed score code `c`, the real logit is
`c / (8*S_q*S_k)` (`D=64`); bind `S_q`, `S_k`, the target softmax inverse
unit `S_l`, and the exact signed rounding rule. Certify that
`floor(c*S_l / (8*S_q*S_k))` fits the conversion ring and lies within
`[-S_l/2, S_l/2]` before issuing material for a polynomial that requires
`|logit| <= 1/2`. A ring64 QK bound alone does not establish this domain.
Fail closed if public bounds cannot establish it; do not open or clip
scores to enter the polynomial.

Then commit a five-position normalization and weighted-V schedule, with
certified positive normalizer/reciprocal range, probability error and
mass, and a signed accumulator bound for `sum_i p_i*V_i` in the
independent probability and V units. Decode must use all five keys;
qualify prefill causal exclusion in a separate case. Keep scores,
probabilities, and cache private and open only terminal context after
retirement, comparing against exact integer and independent FP64
references. This gate precedes context projection and decoder execution.
