# Repository workflow

- Build wheels with standard uv/Maturin commands and normal tool options. See
  `CONTRIBUTING.md`; do not add bespoke build wrappers or attestation drivers.
- Use a disposable Cargo directory for local native installs and wheel builds.
  Install benchmark wheels before cleanup; keep a wheel in `dist/` only for an
  explicit handoff. Use profile-scoped cleanup for older Cargo output because
  `target/` also holds experiment diagnostics.
- Experiment evidence is a reusable `.py` experiment plus the ordinary benchmark
  output. Use normal tests for correctness.
- Measure WAN performance on simulated links with enforced 100 Mbps download
  and 40 Mbps upload per party, shared across concurrent flows in each direction.
  Apply the same profile to every comparison arm. Label unshaped runs as local,
  bandwidth calculations as estimates, and historical measurements with their
  actual rates.
- Do not add receipt collections, copied source trees, environment dumps, nested
  evidence archives, or custom archive/replay verifiers as completion gates.
- Keep build products and temporary diagnostics in ignored `target/` or `dist/`.
  Use Git history for old source and change history.
- Simplify legacy evidence machinery when touching it. Preserve useful experiment
  definitions, benchmark results, numerical contracts, and regression tests.
- Commit completed changes regularly in focused, validated batches. When
  reviewing the worktree, catch up on completed uncommitted changes and leave
  active edits unstaged. Do not push without explicit authorization.
- For delegated work, check the available model catalog and use the latest
  stable Sol for implementation and the latest stable Astra for planning and
  independent review.

## Reusable implementation

- Always run experiments through PLLM SDK components. Extend or add reusable SDK
  components for missing methods, scheduling, transport, and metrics. Keep scripts
  thin: choose inputs and comparison arms, call the SDK, and report results.
  Retain useful components and tests even when an arm loses.
- Before implementing a paper, audit existing primitives, components, capabilities,
  source/import owners, scheduling, transport, and admission machinery.
- Reuse or extend shared model-/method-neutral contracts. Extract shared code when
  needed instead of adding parallel paper-specific implementations.
- Each paper should advance the reusable architecture. Keep its distinct numeric,
  trust, verification, and lifecycle contracts explicit and independently checked.
