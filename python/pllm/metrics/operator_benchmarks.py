"""Immutable reports for bounded, local research operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import statistics
from typing import Any

from pllm.configuration import ComponentRef, ConfigurationError


_CONFIGURATION_SCHEMA = "pllm.operator_benchmark.v1"


@dataclass(frozen=True, slots=True)
class _OperatorBenchmark:
    component: ComponentRef
    lanes: int = 64
    samples: int = 3

    def __post_init__(self) -> None:
        for name, maximum in (("lanes", 256), ("samples", 16)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ConfigurationError(f"{name} must be an integer in [1, {maximum}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _CONFIGURATION_SCHEMA,
            "component": self.component.to_spec(),
            "lanes": self.lanes,
            "samples": self.samples,
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()


def _sdk_digest(runner: str) -> str:
    if runner in ("polynomial_reference.py", "torus_lwe.py"):
        return _bounded_sdk_digest()
    digest = hashlib.sha256()
    sources = (
        ("pllm.nonlinear", "__init__.py"),
        ("pllm.metrics", "operator_benchmarks.py"),
        ("pllm.metrics", runner),
    )
    if runner == "activations.py":
        sources += (("pllm.protocols", "__init__.py"), ("pllm.components", "_q7_activation.py"))
    if runner in ("logrow_product.py", "compact_product.py"):
        sources += (("pllm.metrics", "wavelet_gated.py"), ("pllm.metrics", "activations.py"))
    if runner == "mixed_gated.py":
        sources += tuple(("pllm.metrics", name) for name in
                         ("compact_product.py", "wavelet_gated.py", "activations.py"))
    if runner == "secret_replication.py":
        sources += (("pllm.correlation", "__init__.py"),)
    if runner in ("packed_embedding.py", "coded_delegation.py", "gkm_primitive.py"):
        sources += (("pllm.protocols", "__init__.py"),)
    if runner == "repacked_embedding.py":
        sources += (("pllm.protocols", "__init__.py"), ("pllm.metrics", "packed_embedding.py"),
                    ("pllm.runtime", "coefficient_repacking.py"))
    if runner == "token_pruning.py":
        sources += (("pllm.passes", "__init__.py"),)
    if runner == "shared_selection.py":
        sources += (("pllm.passes", "__init__.py"), ("pllm.metrics", "token_pruning.py"))
    if runner in ("packed_embedding.py", "repacked_embedding.py", "encrypted_linear.py", "encrypted_softmax.py"):
        sources += (("pllm.runtime", "seal_frames.py"),)
    if runner in ("packed_embedding.py", "repacked_embedding.py"):
        sources += (("pllm.runtime", "packed_embedding.py"),)
    if runner == "encrypted_linear.py":
        sources += (("pllm.protocols", "packed_encrypted.py"), ("pllm.runtime", "ckks_reference.py"))
    if runner == "encrypted_softmax.py":
        sources += (("pllm.runtime", "ckks_reference.py"), ("pllm.runtime", "ckks_softmax.py"))
    declaration_dependencies = {
        "field_float_linear.py": (("pllm.operators", "__init__.py"),
                                  ("pllm.components", "__init__.py")),
        "puma_primitives.py": (("pllm.components", "__init__.py"),
                               ("pllm.protocols", "__init__.py"),
                               ("pllm.protocols", "_replicated_declarations.py")),
    }
    sources += declaration_dependencies.get(runner, ())
    for package, name in sources:
        contents = files(package).joinpath(name).read_bytes()
        digest.update(f"{package}/{name}".encode() + b"\0")
        digest.update(len(contents).to_bytes(8, "little"))
        digest.update(contents)
    return digest.hexdigest()


def _bounded_sdk_digest() -> str:
    """Stream all local SDK code, including declaration/discovery dependencies.

    Separate 4 MiB logical fingerprint allowance; never use the legacy unbounded
    read_bytes path for the polynomial/toy fixtures. Source .py/.pyi only, NOT
    native binary identity or a loaded-module/RSS bound. Artifact identity needs
    separately authorized fresh-wheel custody/origin checks.
    Inventory <=1024 entries, relative paths <=128 chars, root <=256 chars,
    depth <=8, individual code <=1 MiB, aggregate code <=32 MiB, chunks <=64 KiB.
    No imports of enumerated modules, copied trees, or persisted receipts.
    """
    root = files("pllm")
    if not isinstance(root, Path) or len(str(root)) > 256:
        raise ConfigurationError("bounded SDK fingerprint requires local installed files")
    pending = [(root, 0)]
    inventory = []
    entries = total = 0
    while pending:
        directory, depth = pending.pop()
        # scandir streams directory entries: Path.iterdir/listdir may first
        # materialize an unbounded directory, defeating the inventory cap.
        with os.scandir(directory) as stream:
            for entry in stream:
                entries += 1
                item = directory / entry.name
                relative = item.relative_to(root).as_posix()
                if entries > 1024 or len(relative) > 128 or entry.is_symlink():
                    raise ConfigurationError("SDK fingerprint inventory exceeds fixed bounds")
                if item.name == "__pycache__" or item.name.startswith("."):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if depth >= 8:
                        raise ConfigurationError("SDK fingerprint depth exceeds fixed bound")
                    pending.append((item, depth + 1))
                elif item.suffix in (".py", ".pyi"):
                    if not entry.is_file(follow_symlinks=False):
                        raise ConfigurationError("SDK fingerprint code must be a regular file")
                    size = entry.stat(follow_symlinks=False).st_size
                    total += size
                    if size > 1024 * 1024 or total > 32 * 1024 * 1024:
                        raise ConfigurationError("SDK fingerprint source bytes exceed fixed bounds")
                    inventory.append((relative, item, size))
    digest = hashlib.sha256(b"pllm.bounded-sdk-source.v1\0")
    for relative, item, size in sorted(inventory):
        digest.update(relative.encode() + b"\0" + size.to_bytes(8, "little"))
        remaining = size
        with item.open("rb") as stream:
            while remaining:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    raise ConfigurationError("SDK fingerprint source changed during read")
                digest.update(chunk)
                remaining -= len(chunk)
            if stream.read(1):
                raise ConfigurationError("SDK fingerprint source changed during read")
    return digest.hexdigest()


def benchmark_operator(
    component: ComponentRef,
    *,
    lanes: int = 64,
    samples: int = 3,
    inputs: Mapping[str, Sequence[int | float]] | None = None,
    geometry: Mapping[str, int | str] | None = None,
) -> OperatorBenchmarkReport:
    """Measure a supported operator component with fresh invocation-local state/material as applicable.

    Method parameters belong to the component; lanes and samples describe this
    benchmark. Omit inputs for public boundary fixtures, or supply ``gate_q24``
    and ``up_q24`` for masked-wire multiplication, ``values`` for rescaling,
    ``gate_q18`` and ``up_q18`` for complete Haar, LogRow or Compact gated blocks, or
    ``values_q7`` for the bounded Compact, Curl and LogRow activations.
    PCF scalar/vector multiplication accepts ``scalar`` (one value) and ``vector``.
    Private embedding lookup accepts row-major ``table`` and one-element ``token``;
    ``lanes`` is the embedding width.
    Token pruning accepts ``attention_q16`` and row-major ``words``; ``lanes``
    is the feature width and ``geometry`` supplies ``tokens`` and ``heads``.
    RAA delegation accepts signed-i8 ``weights`` and ``vectors``; ``lanes`` counts
    serial queries and ``geometry`` supplies matrix ``rows`` and ``columns``.
    Packed CKKS linear accepts finite [-1,1] ``weights`` and ``vectors`` with
    the same rows/columns geometry; ``lanes`` counts serial encrypted vectors.
    Input values and their fingerprints are never stored in the report.
    """
    from pllm.components import create_component
    from pllm.operators import PolynomialSoftmaxReference

    if not isinstance(component, ComponentRef):
        raise TypeError("component must be a ComponentRef")
    if component.component == "pllm/torus-lwe-identity-key-switch/v1":
        component = create_component(component.component, component.params)
        if component.to_spec() != {"component": "pllm/torus-lwe-identity-key-switch/v1", "params": {}}:
            raise ConfigurationError("toy requires canonical empty params")
        if inputs is not None or geometry is not None:
            raise ConfigurationError("toy accepts no custom inputs or geometry")
        if type(lanes) is not int or lanes != 4:
            raise ConfigurationError("toy requires exact int lanes=4")
        if type(samples) is not int or samples != 3:
            raise ConfigurationError("toy requires exact int samples=3")
        from .torus_lwe import _TorusLweBenchmark

        return _TorusLweBenchmark(component, lanes, samples).run()
    if component.component == PolynomialSoftmaxReference.descriptor.component:
        component = create_component(component.component, component.params)
        if inputs is not None:
            raise ConfigurationError("polynomial reference accepts only its fixed public fixture")
        if geometry is not None and (
            not isinstance(geometry, Mapping) or set(geometry) != {"width"}
            or type(geometry["width"]) is not int or geometry["width"] != 4
        ):
            raise ConfigurationError("polynomial reference requires exact width=4 geometry")
        if type(lanes) is not int or lanes != 1:
            raise ConfigurationError("polynomial reference requires exact int lanes=1")
        if type(samples) is not int or samples != 3:
            raise ConfigurationError("polynomial reference requires exact int samples=3")
        from .polynomial_reference import _PolynomialReferenceBenchmark

        return _PolynomialReferenceBenchmark(component, lanes, samples).run()

    from pllm.correlation import SecretReplicationPcf
    from pllm.nonlinear import (
        CompactPiecewiseActivation, CompactGatedMultiplyQ12, CurlWaveletEncodedTable, CurlWaveletGatedMultiplyQ9,
        LogRowGatedMultiplyQ9, MaskedWireGatedMultiplyQ12, SharedRescale, PackedEncryptedSoftmax,
    )
    from pllm.protocols import LogRowGarbledLookup, PrivateEmbeddingLookup, MaverickDelegatedLinear, PackedEncryptedLinear
    from pllm.protocols import OpenWeightVerifiableOutsourcing
    from pllm.protocols import ReplicatedSecretMultiply
    from pllm.operators import FieldFloatLinear
    from pllm.passes import CipherPruneTokenPruning
    from .activations import _ActivationBenchmark
    from .masked_wire import _MaskedWireBenchmark
    from .shared_rescale import _SharedRescaleBenchmark
    from .wavelet_gated import _WaveletGatedBenchmark
    from .logrow_product import _LogRowProductBenchmark
    from .compact_product import _CompactProductBenchmark
    from .secret_replication import _SecretReplicationBenchmark
    from .packed_embedding import _PackedEmbeddingBenchmark
    from .token_pruning import _TokenPruningBenchmark
    from .coded_delegation import _CodedDelegationBenchmark
    from .mixed_gated import _MixedGatedBenchmark
    from .encrypted_linear import _EncryptedLinearBenchmark
    from .encrypted_softmax import _EncryptedSoftmaxBenchmark

    component = create_component(component.component, component.params)
    if isinstance(component, FieldFloatLinear):
        if inputs is not None or geometry is not None:
            raise ConfigurationError("field-float linear accepts only its fixed public fixture")
        if type(lanes) is not int or lanes != 128:
            raise ConfigurationError("field-float linear requires exact int lanes=128")
        from .field_float_linear import _FieldFloatLinearBenchmark

        return _FieldFloatLinearBenchmark(component, lanes, samples).run()
    if isinstance(component, ReplicatedSecretMultiply) and geometry is not None:
        if (not isinstance(geometry, Mapping) or set(geometry) != {"primitive"}
                or type(geometry["primitive"]) is not str or geometry["primitive"] != "ring_product"):
            raise ConfigurationError("PUMA primitive geometry requires exactly primitive='ring_product'")
        if inputs is not None:
            raise ConfigurationError("PUMA primitive accepts only its fixed public fixture")
        if type(lanes) is not int or not 1 <= lanes <= 4:
            raise ConfigurationError("PUMA primitive requires exact int lanes in [1, 4]")
        from .puma_primitives import _PumaPrimitivesBenchmark

        return _PumaPrimitivesBenchmark(component, lanes, samples).run()
    primitive = (isinstance(component, OpenWeightVerifiableOutsourcing)
                 and geometry is not None and component.params.get("execution") is None)
    if primitive:
        from .gkm_primitive import _GkmPrimitiveBenchmark

        if not isinstance(geometry, Mapping) or set(geometry) != {"size"}:
            raise ConfigurationError("GKM primitive geometry requires exactly size")
        if inputs is not None:
            raise ConfigurationError("GKM primitive accepts only its fixed public fixture")
        return _GkmPrimitiveBenchmark(component, lanes, samples, size=geometry["size"]).run()
    if geometry is not None and not isinstance(component, (CipherPruneTokenPruning, MaverickDelegatedLinear, PackedEncryptedLinear, PackedEncryptedSoftmax)):
        raise ConfigurationError("this operator does not accept additional benchmark geometry")
    if isinstance(component, PackedEncryptedSoftmax):
        if geometry is None:
            geometry = {"width": 4}
        if not isinstance(geometry, Mapping) or set(geometry) != {"width"}:
            raise ConfigurationError("encrypted softmax geometry requires exactly width")
        benchmark = _EncryptedSoftmaxBenchmark(component, lanes, samples, **geometry)
        fields = {"scores"}
    elif isinstance(component, PackedEncryptedLinear):
        if geometry is None:
            geometry = {"rows": 8, "columns": 8}
        if not isinstance(geometry, Mapping) or set(geometry) != {"rows", "columns"}:
            raise ConfigurationError("encrypted linear geometry requires exactly rows and columns")
        benchmark = _EncryptedLinearBenchmark(component, lanes, samples, **geometry)
        fields = {"weights", "vectors"}
    elif isinstance(component, MaverickDelegatedLinear):
        if geometry is None:
            geometry = {"rows": 64, "columns": 64}
        if not isinstance(geometry, Mapping) or set(geometry) != {"rows", "columns"}:
            raise ConfigurationError("Maverick geometry requires exactly rows and columns")
        benchmark = _CodedDelegationBenchmark(component, lanes, samples, **geometry)
        fields = {"weights", "vectors"}
    elif isinstance(component, CipherPruneTokenPruning):
        if geometry is None:
            geometry = {"tokens": 4, "heads": 1}
        if not isinstance(geometry, Mapping) or set(geometry) != {"tokens", "heads"}:
            raise ConfigurationError("pruning geometry requires exactly tokens and heads")
        benchmark = _TokenPruningBenchmark(component, lanes, samples, **geometry)
        fields = {"attention_q16", "words"}
    elif isinstance(component, PrivateEmbeddingLookup):
        benchmark = _PackedEmbeddingBenchmark(component, lanes, samples)
        fields = {"table", "token"}
    elif isinstance(component, SecretReplicationPcf):
        benchmark = _SecretReplicationBenchmark(component, lanes, samples)
        fields = {"scalar", "vector"}
    elif isinstance(component, MaskedWireGatedMultiplyQ12):
        if component.get_params()["dispatch"] != "serial":
            raise ConfigurationError("overlap dispatch requires a compiled two-worker benchmark")
        benchmark = _MaskedWireBenchmark(component, lanes, samples)
        fields = {"gate_q24", "up_q24"}
    elif isinstance(component, (CurlWaveletGatedMultiplyQ9, LogRowGatedMultiplyQ9, CompactGatedMultiplyQ12)) and component.params.get("backend") == "mixed":
        benchmark = _MixedGatedBenchmark(component, lanes, samples)
        fields = {"gate_q18", "up_q18"}
    elif isinstance(component, CurlWaveletGatedMultiplyQ9):
        benchmark = _WaveletGatedBenchmark(component, lanes, samples)
        fields = {"gate_q18", "up_q18"}
    elif isinstance(component, LogRowGatedMultiplyQ9):
        benchmark = _LogRowProductBenchmark(component, lanes, samples)
        fields = {"gate_q18", "up_q18"}
    elif isinstance(component, CompactGatedMultiplyQ12):
        benchmark = _CompactProductBenchmark(component, lanes, samples)
        fields = {"gate_q18", "up_q18"}
    elif isinstance(component, SharedRescale):
        benchmark = _SharedRescaleBenchmark(component, lanes, samples)
        fields = {"values"}
    elif isinstance(component, (CompactPiecewiseActivation, CurlWaveletEncodedTable, LogRowGarbledLookup)):
        benchmark = _ActivationBenchmark(component, lanes, samples)
        fields = {"values_q7"}
    else:
        raise ConfigurationError(f"no operator benchmark executor for {component.component}")
    if inputs is not None and (
        not isinstance(inputs, Mapping)
        or set(inputs) != fields
        or any(value is None for value in inputs.values())
    ):
        raise ConfigurationError(f"inputs must contain exactly {sorted(fields)}")
    return benchmark.run(**({} if inputs is None else inputs))


def replay_operator_benchmark(
    configuration: Mapping[str, Any],
    *,
    inputs: Mapping[str, Sequence[int | float]] | None = None,
) -> OperatorBenchmarkReport:
    """Replay a report's configuration; caller-owned inputs must be supplied again.

    Historical probe-v1 records are migrated to the component configuration.
    Their new configuration/SDK digests identify that migration; retained
    measurements and their original identities are not rewritten.
    """
    from pllm.components import create_component
    from pllm.nonlinear import MaskedWireGatedMultiplyQ12, SharedRescale
    from .masked_wire import _PROFILE
    from .shared_rescale import _NUMERIC

    if not isinstance(configuration, Mapping):
        raise ConfigurationError("operator benchmark configuration must be a mapping")
    schema = configuration.get("schema")
    geometry = None
    if schema in (_CONFIGURATION_SCHEMA, "pllm.operator_benchmark.v2"):
        expected_fields = {"schema", "component", "lanes", "samples"}
        if schema == "pllm.operator_benchmark.v2":
            expected_fields.add("geometry")
            geometry = configuration.get("geometry")
            if not isinstance(geometry, Mapping):
                raise ConfigurationError("operator benchmark v2 requires explicit geometry")
        if set(configuration) != expected_fields:
            raise ConfigurationError("unsupported operator benchmark configuration fields")
        spec = configuration["component"]
        if not isinstance(spec, Mapping) or set(spec) != {"component", "params"}:
            raise ConfigurationError("invalid operator benchmark component specification")
        component = create_component(spec["component"], spec["params"])
        if component.component == "pllm/torus-lwe-identity-key-switch/v1":
            if schema != "pllm.operator_benchmark.v2" or not isinstance(geometry, Mapping) or geometry:
                raise ConfigurationError("toy replay requires v2 empty mapping geometry")
            geometry = None
        from pllm.operators import FieldFloatLinear, PolynomialSoftmaxReference

        if isinstance(component, PolynomialSoftmaxReference):
            if schema != "pllm.operator_benchmark.v2":
                raise ConfigurationError("polynomial reference replay requires v2 explicit geometry")
        if isinstance(component, FieldFloatLinear):
            if (schema != "pllm.operator_benchmark.v2" or type(geometry) is not dict
                    or set(geometry) != {"rows", "columns"}
                    or any(type(value) is not int or value != 128 for value in geometry.values())):
                raise ConfigurationError("field-float replay requires exact 128x128 geometry")
            geometry = None
    elif schema in ("pllm.masked_wire_gated_block_probe.v1", "pllm.shared_rescale_probe.v1"):
        rescale = schema == "pllm.shared_rescale_probe.v1"
        fields = {"bits", "shift", "rounding", "layout", "backend"} if rescale else set()
        if (
            set(configuration) != fields | {"schema", "numeric_profile", "lanes", "samples"}
            or configuration["numeric_profile"] != (_NUMERIC if rescale else _PROFILE)
        ):
            raise ConfigurationError("unsupported historical operator benchmark configuration")
        component = (
            SharedRescale(**{name: configuration[name] for name in fields})
            if rescale else MaskedWireGatedMultiplyQ12()
        )
    else:
        raise ConfigurationError("unsupported operator benchmark configuration schema")
    return benchmark_operator(
        component, lanes=configuration["lanes"], samples=configuration["samples"], inputs=inputs, geometry=geometry,
    )


@dataclass(frozen=True, slots=True)
class OperatorCitation:
    """Primary source and the exact component adapted by an operator."""

    paper_id: str
    title: str
    url: str
    source_sha256: str
    scope: str


@dataclass(frozen=True, slots=True)
class OperatorBenchmarkSample:
    """One fresh issuance; wall timings cover local roles, not network latency."""

    issuance_seconds: float
    online_seconds: float
    clear_seconds: float
    native_call_process_cpu_seconds: float
    peer_frame_bytes_by_phase: tuple[tuple[int, ...], ...]
    public_setup_seconds: float = 0.0
    correlation_expansion_seconds: float = 0.0
    input_sharing_seconds: float = 0.0
    evaluation_seconds: float | None = None
    verification_seconds: float | None = None
    homomorphic_operations: tuple[tuple[str, int], ...] | None = None
    minimum_remaining_depth: int | None = None


@dataclass(frozen=True, slots=True)
class OperatorBenchmarkResources:
    """Per-invocation material, measured peer frames and bounded allocation estimate."""

    raw_key_payload_bytes_per_party: tuple[int, ...]
    raw_key_payload_bits_per_party: tuple[int, ...]
    peer_frame_bytes_by_direction: tuple[int, ...]
    peer_payload_bits: int
    peer_rounds: int
    public_table_bytes_per_party: int
    protocol_allocation_estimate_bytes: int
    client_mask_payload_estimate_bytes: int
    client_entry_exit_payload_estimate_bytes: int
    role_names: tuple[str, ...] = ("party_0", "party_1")
    public_metadata_bytes_estimate: int | None = None
    public_profile_bytes_estimate: int | None = None
    evaluator_ciphertext_bytes: int | None = None
    evaluator_constant_label_bytes: int | None = None
    key_payload_bytes_by_operation: tuple[tuple[str, int, int], ...] | None = None
    expanded_correlation_bytes_per_party: tuple[int, int] | None = None
    prf_field_evaluations_per_party: tuple[int, int] | None = None
    public_table_bytes_by_party: tuple[int, ...] | None = None
    setup_frame_bytes_by_operation: tuple[tuple[str, int, int], ...] | None = None
    homomorphic_polynomial_degree: int | None = None
    homomorphic_coefficient_bits: tuple[int, ...] | None = None
    homomorphic_scale_bits: int | None = None

    @property
    def combined_raw_key_payload_bytes(self) -> int:
        return sum(self.raw_key_payload_bytes_per_party)

    @property
    def peer_frame_bytes(self) -> int:
        return sum(self.peer_frame_bytes_by_direction)


@dataclass(frozen=True, slots=True)
class OperatorBenchmarkQuality:
    """Exact declared-integer parity and separate approximation error on supplied inputs."""

    checked_outputs: int
    exact_integer_outputs: int
    float_reference: str
    maximum_absolute_error: float
    mean_absolute_error: float
    base_profile_exact_outputs: int | None = None
    maximum_encoded_profile_error: int | None = None
    absolute_tolerance: float | None = None
    outputs_within_tolerance: int | None = None
    maximum_profile_absolute_error: float | None = None
    mean_profile_absolute_error: float | None = None
    maximum_normalization_error: float | None = None


@dataclass(frozen=True, slots=True)
class OperatorBenchmarkReport:
    """Replayable local measurements with independent paper/SDK/decoder status.

    Reports intentionally omit input/output values, their hashes and secret
    material. Caller-supplied data must be supplied again when replaying.
    """

    method: str
    configuration_json: str
    configuration_digest: str
    numeric_contract_digest: str
    native_implementation_digest: str
    sdk_implementation_digest: str
    input_source: str
    resources: OperatorBenchmarkResources
    quality: OperatorBenchmarkQuality
    samples: tuple[OperatorBenchmarkSample, ...]
    citations: tuple[OperatorCitation, ...]
    environment: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...]

    @property
    def configuration(self) -> dict[str, Any]:
        """Return an independent configuration for ``replay_operator_benchmark``."""
        return json.loads(self.configuration_json)

    @property
    def median_online_seconds(self) -> float:
        return statistics.median(sample.online_seconds for sample in self.samples)

    @property
    def median_issuance_seconds(self) -> float:
        return statistics.median(sample.issuance_seconds for sample in self.samples)

    def to_dict(self) -> dict[str, Any]:
        """Export JSON-compatible, aggregate-only evidence without automatic ranking."""
        result = asdict(self)
        result.pop("configuration_json")
        result.update(
            schema="pllm.operator_benchmark_report.v1",
            configuration=self.configuration,
            environment=dict(self.environment),
            median_online_seconds=self.median_online_seconds,
            median_issuance_seconds=self.median_issuance_seconds,
            scope="bounded in-process operator; fresh invocation-local state/material as applicable per sample",
            paper_coverage="component-reference",
            sdk_availability="operator-benchmark",
            benchmark_status="completed",
            resources_scope="per-sample",
            whole_model_executable=False,
            independent_role_transport=False,
            privacy_reviewed=False,
            full_wire_bytes=None,
            peak_memory_bytes=None,
            checkpoint_quality=None,
        )
        # Normalize tuples as arrays, including nested frozen records.
        return json.loads(json.dumps(result, allow_nan=False))

    def to_json(self) -> str:
        """Serialize one report; no files or telemetry are written implicitly."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n"
