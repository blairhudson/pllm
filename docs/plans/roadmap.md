# Roadmap

Work proceeds through evidence gates. Parallel research starts only after contracts stabilize.

The [client-light WAN experiment plan](client-light-wan.md) tracks the anchor-plus-pool
research path from dense 0.5B inference to sparse 35B-A3B inference.

1. Preserve current API, baseline artifacts, provenance, and missing numeric locks.
2. Stabilize configuration, component, plan, lock, source, measurement, and assurance schemas.
3. Add typed representations, conversions, material lifetimes, and compatibility diagnostics around
   existing kernels without changing baseline numerical behavior.
4. Move remaining hot-path allocation, transport, scheduling, measurement, and model processing to
   coarse Rust interfaces; verify wheel and separated-role parity.
5. Connect source-locked methods, immutable lineage, view-restricted attacks, formal scopes, and the
   matched multi-objective benchmark launcher.
6. Recover full real-checkpoint client-heavy baseline with exact numeric and workload locks.
7. Implement complete single-evaluator regions, then decoder state and token feedback. No hidden
   client operations or online Preparation.
8. Add constrained component search: compatibility filtering first, exhaustive or grid search for
   small finite spaces, then seeded random search for larger conditional spaces. Compare only plans
   with identical numeric, privacy, topology, workload, and resource contracts.
9. Promote defaults only after complete coverage, applicable assurance review, tested parameters,
   lifecycle controls, quality checks, and full-system resource/performance evidence.

The paper catalog forms an open-ended reproduction registry, not a set of installed implementations.
Each advances independently through source lock/license/citation, clean-room PLLM reference,
fidelity tests, native implementation, typed composition, scoped assurance, matched multi-objective
benchmark, and documentation/promotion. Blocked and negative results remain records. New PLLM
scientific manuscripts require a novel method or composition and a matched Pareto-frontier advance;
reproduction and engineering improvement remain separately labelled outcomes. Full-text-gated work
cannot claim reproduction until required sources and original artifacts are acquired. The public
[reimplementation backlog](../content/docs/research/backlog.mdx) and
[paper catalog](../data/research/papers.json) record that work.
