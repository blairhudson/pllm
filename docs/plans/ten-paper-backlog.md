# Ten-paper research backlog

The [framework rewrite plan](../../paper/FRAMEWORK-REWRITE-PLAN.md) sets the
submission scope. The [coverage audit](../../paper/TEN-METHOD-COVERAGE.md) maps
the ten original methods, and the [study results](../../paper/artifacts/framework-study/README.md)
record measured PLLM adaptations. No method currently qualifies for the proposed
complete-system ranking. Keep original-paper workloads separate from extensions
and operator adaptations.

The previous roadmap's dated validation and handoff history remains available
with `git show 8e4d21f5:TEN-PAPER-PLAN.md`.

## Shared prerequisites

- **Request lifecycle:** Qualify authenticated ownership, exactly-once
  consumption, cancellation precedence, truthful retirement, and recovery
  after partial failure through SDK, gateway, and CLI. Bind release of request,
  row, worker, and checkpoint-source custody to evidence that the actual owner
  retired. Keep ambiguous cleanup fail-closed. The
  [FuseFSS native worker-failure recovery test](../../tests/test_fss_tiny_sdk_window.py)
  still hits retained-history refusal on same-client readmission. Resolve that
  boundary without refunding spent material. Check that failed requests publish
  no tentative output and expose no private tokens or diagnostics.
- **Reusable implementation:** Extend the shared semantic graphs, numerics,
  checkpoint readers, protected kernels, scheduling, transport, and admission
  contracts. Agree on separate numeric, trust, and source contracts where a
  method requires them. Use upstream sources as specifications and oracles.
- **Validation:** Use the ordinary [contributor workflow](../../CONTRIBUTING.md).
  Keep source inputs fixed during native validation and check a coherent
  installed build on generated cases before trained runs. Preserve one-use
  bindings, exact input validation before copying, immutable identities, and
  existing refusal behavior. Keep method-specific approvals, resource limits,
  and trained-run holds in force.

## Method milestones

| Method | Next work and completion criteria |
|---|---|
| [GKM](../../paper/methods/delegation-contracts.md) | Preserve the historical verified Qwen response. Pin the original Llama profile and qualify current-build original and common profiles against the independent Q11 oracle: logits, KV, positions, history, selections, and feedback. Exercise genuine two-worker final-barrier faults, publication, and retirement through public entry points. Keep the GKM-only 10 GiB combined estimate, oracle charge, margin, live headroom/reserve checks, and 32-input/two-output ceiling. |
| [PUMA](../../paper/methods/puma-completion-plan.md) | Prepared clipped softmax ran on SmolLM2 and Qwen; replicated PUMA still needs a trained response. Reduce compact-publisher work and fund the full authenticated lifecycle, including refusal and retirement; prove fit under existing source-work and native limits. Qualify the fixed-point epsilon, ranges, and stochastic rounding, then run a funded three-worker response with independent numeric, selection, feedback, and quality checks. Keep public-weight adaptation distinct from original private weights. |
| [SIGMA](sigma-layernorm-matrix-handoff.md) | Establish authenticated party-local custody and agreed ring, scale, truncation, domain, and leakage profiles. Qualify a complete protected trained graph with one-use material, authenticated roles, independent arithmetic/state and failure controls, and separate offline/online costs. Keep Qwen and accelerator extensions separate; ring-64 probabilistic truncation does not meet the composed Qwen gate. |
| [FuseFSS](../../paper/methods/fusefss-completion-plan.md) | Generated decoders work. Reduce fresh material and resolve padded sequence geometry under existing limits; qualify actual constructor, dealer, holder, transport, and failure overlap costs. Close signed SiLU range and sticky-validity checks. Require a trained request with independent full-model/head/feedback parity, no output on late invalidity, and one-use burn and replay checks. |
| [Maverick](maverick-numeric-completion.md) | Establish real code provenance and finite distance, privacy, and soundness guarantees. Resolve root-issuer funding and whole-request window costs before extending the graph. Qualify BF16/FP32 numeric profiles, canonical-reply behavior, challenge barriers, and terminal acceptance. Verify original trained logits and quality before adopting generation or KV extensions. |
| [BumbleBee](bumblebee-encrypted-olt-closure.md) | Resolve the authoritative manifest or label the source-derived profile. Establish the finite HE parameters, key graph, composed error budget, and conversion trust. Qualify real encrypted OLT keys/products and a complete trained GPT-2 transaction with feedback, costs, failures, and quality. Track Qwen separately. |
| [NEXUS](../../paper/methods/encrypted-computation-contracts.md) | Lower an executable original BERT profile with genuine dual-key commutable HE, one-use masks, physical conversions, refresh, and readout Argmax. Qualify the complete trained classifier, model-key invalidation, intended disclosure, bounded transport, and task accuracy. Decoder extensions are separate. |
| [THOR](../../paper/methods/thor-execution-contract.md) | Find an admissible paired CKKS/refresh backend and qualify composed errors for nonlinear, normalization, and attention domains. Execute all trained BERT blocks, pooler, and classifier with funded operations, independent accuracy, and public failure tests. Qwen is outside this milestone. |
| [CacheMir](cachemir-numeric-state-packet.md) | Reconcile published reciprocal profiles and checkpoint/GQA mapping; establish client export and backend authority. Execute encrypted prefill and QK/AV schedules with paired atomic KV append, refresh, replay/abort handling, and full trained head/feedback. Verify complete history across cold, repeat, and warm requests; measure setup, prefill, and decode separately. |
| [ROSETTA](rosetta-reciprocal-round-trip.md) | Adopt an exact odd-modulus profile and prove the full CKKS/key-switch/extraction/rotation/trace/recovery graph with real keys, circuit privacy, and bounded error. Execute the four-by-2048 encrypted reciprocal round trip without a public lookup reset, then qualify the trained request with encrypted prefill and persistent state. |

Prioritize shared lifecycle, GKM fault/original-profile qualification, and PUMA
integrated feasibility. Advance SIGMA custody and reusable HE backend work in
parallel where independent. Gate the encoder and CacheMir requests on their
backend profiles, and ROSETTA on conversion and state. FuseFSS material,
Maverick security and funding, and BumbleBee manifest/error work are independent
feasibility lanes.

## Study closeout

Qualify correctness from operator through trained request, including state and
feedback where applicable. Obtain independent security and failure review;
report task quality separately from numeric parity. Match task, model, workload,
privacy disclosure, and measurement scope before comparing; count setup,
preparation, online work, verification, and cleanup, with role-level and all-link
costs and explicit exclusions. Preserve applicable resource bounds and trained
headroom, reserve, RSS, and zero-swap policies. Use reusable recipes, normal
tests, ordinary benchmark reports, and independent confirmation. Incomplete
methods stay unranked.
