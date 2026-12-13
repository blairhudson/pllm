# Contributing

## Develop locally

Install [UV](https://docs.astral.sh/uv/) and the Rust toolchain selected by
`rust-toolchain.toml`. From the repository root, set up the dev environment once:

```bash
uv sync --locked --no-install-project
```

Install the checkout in `.venv` with Maturin. Rerun this block after Rust
changes; Python edits are picked up directly.

```bash
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/local-build.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" uv run --no-sync maturin develop --profile dev --locked --uv -j 1
cargo clean --target-dir "$build_dir"
```

Run `cargo clean --target-dir "$build_dir"` after a failed or interrupted build
as well. Downloaded dependencies stay in the tool caches.
The editable install remains usable through `uv run --no-sync pllm`. Keep
`--no-sync` in this environment so uv does not trigger another editable build.
Rust sources live in `crates/`; Python sources live in `python/pllm/`.

## Build a wheel

For benchmarks or installed-wheel tests, build and install an optimized wheel
before cleaning the disposable Cargo directory:

```bash
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/local-build.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" uv run --no-sync maturin build --release --locked -j 1 --out "$build_dir/wheels" &&
  uv pip install --reinstall --no-deps "$build_dir"/wheels/*.whl
cargo clean --target-dir "$build_dir"
```

Cleanup removes the wheel file; the installation stays usable. Test it with
`uv run --no-sync python -m pytest -o pythonpath=` so the checkout does not
shadow the installation. Rerun `maturin develop` to switch back to editable
development.

If you need to hand off a wheel file, build with `--out dist` instead
and remove the file when done. Rebuild older wheels from Git history and the
committed locks rather than keeping local copies. See [RELEASING.md](RELEASING.md)
for publication.

For the standalone OpenFHE experiment, use its
[serial CMake and Cargo build](benchmarks/native/openfhe_refresh/README.md#build-the-serial-probe).
Run benchmark admission, resource monitoring, and artifact checks at
benchmark execution.

## Experiments and results

Keep reusable experiment `.py` files in `examples/`, ordinary benchmark
outputs in `docs/evidence/` or `paper/artifacts/`, and cited source papers in
`papers/`. Correctness belongs in normal tests. Keep benchmark outputs intact,
including their workload, configuration, build, and metric fields.

Do not add separate receipt collections, source copies, environment dumps,
nested archives, or custom archive validators. Temporary diagnostics belong in
ignored `target/`. Git history supplies old source and change history.

Declare request limits with `ExecutionBudget` and benchmark timeouts and memory limits
with `Sampling` and `BenchmarkResourcePolicy`. The framework checks admission
and monitors running benchmarks.

## Run the documentation site

From the repository root:

```bash
npm --prefix docs ci
npm --prefix docs run dev
```

The development site runs at <http://localhost:3000>. Install the paper build
tools listed in `docs/README.md`. Edit documentation under `docs/content/` and
canonical paper sources under `paper/`. The docs build regenerates publications;
to rebuild only the papers:

```bash
npm --prefix docs run papers
```

Keep working plans in `docs/plans/`, research notes in `docs/research/`, and
session handoffs in `docs/handoffs/`. Use lower-case kebab-case filenames for new
documents.
Do not commit generated PDFs, archives, figures, publication MDX, or download copies.

## Check changes

For the PUMA SmolLM2 recipe, start with these checkpoint-free checks against
the installed wheel. They cover recipe limits, host admission, watchdog
thresholds, and native configuration resolution without starting role servers:

```bash
uv run --no-sync python -m pytest -o pythonpath= -p no:cacheprovider -qx \
  tests/test_puma_trained_recipe.py::test_smollm2_runner_floors_use_source_quote \
  tests/test_benchmark_memory.py::test_host_reserve_admission_and_runtime_boundaries \
  tests/test_benchmark_resource_policy.py::test_exact_available_thresholds \
  tests/test_puma_trained_recipe.py::test_native_configuration_resolution_only
```

For a compact-import change, the focused Rust regression is
`cargo test -j 1 -p pllm-compiler --lib legacy_compact_smollm2_32_plus_2_publisher_gate`.
It exercises the first embedding frame with synthetic bytes. Neither check
measures full checkpoint import or time to first token.

Run checks relevant to your change before opening a pull request:

```bash
cargo test
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
uv run --no-sync ruff check python/pllm scripts docs/scripts docs/tests tests
uv run --no-sync pytest
```

Direct Cargo checks reuse `target/debug` for dependency builds. The dev profile
keeps line tables for backtraces and does not save incremental state. Use
`CARGO_INCREMENTAL=1` if you want incremental caching for a longer edit loop.
For a one-off check, set `CARGO_TARGET_DIR` to the disposable directory when running `cargo test`.

To reclaim older Cargo output, run `cargo clean --profile dev` or
`cargo clean --release` from an idle checkout. Use the profile-specific commands:
plain `cargo clean` would also remove unrelated experiments and diagnostics
stored under `target/`.

For documentation changes:

```bash
uv run --no-sync python scripts/docs_regen.py
uv run --no-sync python scripts/docs_regen.py --check
npm --prefix docs run typecheck
npm --prefix docs run build
```

Do not include credentials, private data, model checkpoints, or generated local
state in a pull request. Follow [SECURITY.md](SECURITY.md) for vulnerabilities
and [RELEASING.md](RELEASING.md) for releases.
