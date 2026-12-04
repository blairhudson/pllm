from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import re
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import msgpack
import numpy as np
from filelock import FileLock
from pllm import _native

from .engine import EngineCapabilities
from .bfv_correlations import BFVCorrelationServer
from .loaders import ModelLoadError, resolve_hf_source_geometry
from .models import ModelManifest, StageSpec, gemma4_stage_plan, transformer_stage_plan
from .native_kernels import MaskedGEMM
from .preparation_protocol import (
    CorrectionPush,
    PreparationRequest,
    SeededRingProfile,
    SessionAuthorization,
    freivalds_binding,
    freivalds_material_id,
    expand_output_mask,
    expand_preparation_mask,
    seeded_ring_profile,
)
from .quantization import (
    QuantizedWeight,
    choose_plain_modulus,
    choose_wire_bits,
    quantize_weight_per_row,
    signed_qmax,
)
from .public_equalization import (
    PublicEqualizationError,
    PublicEqualizationProfile,
    equalize_weight_chunk,
    load_public_equalization_profile,
    validate_input_scale,
)
from .safetensors_store import SafeTensorStore, TensorStoreError
from .semantic_tensors import (
    SemanticTensorError,
    preflight_semantic_checkpoint,
    required_client_tensors,
)
from .semantic_stages import client_owns_linear, provider_owns_linear
from .client_tensor_contract import (
    CONTRACT_FIELD, capture_legacy_presence, legacy_source_geometry,
    legacy_local_requirements, legacy_record_counts, legacy_bundle_record_counts, validate_legacy_manifest,
    validate_legacy_stages, validate_legacy_runtime,
)
from .stage_protocol import MaskedStageRequest, MaskedStageResponse, RingKind, StageCorrelation
from .tiled_bfv import TiledBFVError, TiledBFVServer, tiled_context_modulus


class TransformerEngineError(RuntimeError):
    pass


def _populate_semantic_runtime_geometry(
    config: dict[str, Any], raw_config: dict[str, Any], manifest: ModelManifest,
) -> None:
    """Fill runtime-only geometry from source; this grants no capability."""
    try:
        geometry = resolve_hf_source_geometry(raw_config)
    except ModelLoadError as exc:
        raise TransformerEngineError(f"invalid semantic source geometry: {exc}") from exc
    for key, expected in geometry.items():
        if key in config:
            actual = config[key]
            if type(actual) is not int or actual <= 0 or actual != expected:
                raise TransformerEngineError(f"runtime geometry {key!r} disagrees with source")
        field = "context_length" if key == "max_position_embeddings" else key
        actual = getattr(manifest, field)
        if type(actual) is not int or actual <= 0 or actual != expected:
            raise TransformerEngineError(f"manifest geometry {field!r} disagrees with source")
    # Validate every field before updating. Never write into raw_config or its
    # nested text view; native lowering and source snapshots retain exact input.
    config.update(geometry)


# Shared allocation contracts used by benchmark admission. A single exceptionally
# wide row remains indivisible; admission prices its width explicitly.
WEIGHT_CHUNK_ELEMENTS = 1 << 20


def _weight_chunks(values: np.ndarray):
    rows = max(1, WEIGHT_CHUNK_ELEMENTS // values.shape[1])
    for start in range(0, values.shape[0], rows):
        yield np.ascontiguousarray(values[start:start + rows], dtype=np.int8)


@dataclass(frozen=True, slots=True)
class StageMetadata:
    id: str
    op: str
    in_features: int
    out_features: int
    weight_bits: int
    activation_bits: int
    modulus: int
    wire_bits: int
    weight_scales: np.ndarray
    bias: np.ndarray | None = None
    role: str | None = None
    layer_index: int | None = None
    ring: str = "prime"
    weight_digest: str = ""
    input_equalization: np.ndarray | None = None
    equalization_profile_digest: str | None = None

    def pack(self) -> bytes:
        descriptor = {
            "v": 1,
            "id": self.id,
            "op": self.op,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "weight_bits": self.weight_bits,
            "activation_bits": self.activation_bits,
            "modulus": self.modulus,
            "wire_bits": self.wire_bits,
            "weight_scales": self.weight_scales.astype("<f4", copy=False).tobytes(),
            "bias": None if self.bias is None else self.bias.astype("<f4", copy=False).tobytes(),
            "role": self.role,
            "layer_index": self.layer_index,
            "ring": self.ring,
            "weight_digest": self.weight_digest,
        }
        if self.input_equalization is not None:
            descriptor["input_equalization"] = self.input_equalization.astype(
                "<f4", copy=False
            ).tobytes()
            descriptor["equalization_profile_digest"] = self.equalization_profile_digest
        return msgpack.packb(descriptor, use_bin_type=True)

    @classmethod
    def unpack(cls, payload: bytes) -> "StageMetadata":
        row = msgpack.unpackb(payload, raw=False)
        if int(row.get("v", 0)) != 1:
            raise TransformerEngineError("unsupported stage metadata")
        scales = np.frombuffer(row["weight_scales"], dtype="<f4").copy()
        out_features = int(row["out_features"])
        if scales.shape != (out_features,):
            raise TransformerEngineError("invalid stage scale count")
        bias_payload = row.get("bias")
        bias = None if bias_payload is None else np.frombuffer(bias_payload, dtype="<f4").copy()
        if bias is not None and bias.shape != (out_features,):
            raise TransformerEngineError("invalid stage bias count")
        equalization = row.get("input_equalization")
        scale = None
        if equalization is not None:
            if type(equalization) is not bytes or len(equalization) != int(row["in_features"]) * 4:
                raise TransformerEngineError("invalid stage equalization length")
            scale = np.frombuffer(equalization, dtype="<f4").copy()
            try:
                validate_input_scale(scale, int(row["in_features"]))
            except PublicEqualizationError as exc:
                raise TransformerEngineError("invalid stage equalization scale") from exc
            digest = row.get("equalization_profile_digest")
            if (
                type(digest) is not str
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise TransformerEngineError("invalid stage equalization profile")
        elif "equalization_profile_digest" in row:
            raise TransformerEngineError("stage equalization profile has no input scale")
        return cls(
            id=str(row["id"]),
            op=str(row["op"]),
            in_features=int(row["in_features"]),
            out_features=out_features,
            weight_bits=int(row["weight_bits"]),
            activation_bits=int(row["activation_bits"]),
            modulus=int(row["modulus"]),
            wire_bits=int(row["wire_bits"]),
            weight_scales=scales,
            bias=bias,
            role=row.get("role"),
            layer_index=row.get("layer_index"),
            ring=str(row.get("ring", "prime")),
            weight_digest=str(row.get("weight_digest", "")),
            input_equalization=scale,
            equalization_profile_digest=row.get("equalization_profile_digest"),
        )


@dataclass(slots=True)
class StageRuntime:
    spec: StageSpec
    quantized_weight: QuantizedWeight | None
    modulus: int
    wire_bits: int
    source_keys: tuple[str, ...]
    bias: np.ndarray | None = None
    calls: int = 0
    rows: int = 0
    server_ns: int = 0
    compiled_weight: Any = None
    compiled_cache_entry: Path | None = None
    input_equalization: np.ndarray | None = None
    equalization_profile_digest: str | None = None
    _weight_digest: str = field(init=False)
    _signed_output_bound: int = field(init=False)
    _offset_output_bits: bytes | None = field(default=None, init=False, repr=False)
    weight_scales: np.ndarray = field(init=False, repr=False)
    weight_bits: int = field(init=False)

    def __post_init__(self) -> None:
        self.weight_scales = self.weight.scales
        self.weight_bits = self.weight.bits
        digest = hashlib.sha256()
        row_l1 = 0
        for chunk in _weight_chunks(self.weight.values):
            digest.update(memoryview(chunk))
            row_l1 = max(row_l1, int(np.max(np.sum(np.abs(chunk.astype(np.int16)), axis=1, dtype=np.int64))))
        self._weight_digest = digest.hexdigest()
        self._signed_output_bound = signed_qmax(self.spec.activation_bits) * row_l1

    @property
    def weight(self) -> QuantizedWeight:
        if self.quantized_weight is None:
            raise TransformerEngineError("stage weights are not resident for this role")
        return self.quantized_weight

    def release_weight(self) -> None:
        """Retain checked metadata, never an executable placeholder matrix."""
        from .paged import PagedGEMM

        if isinstance(self.compiled_weight, PagedGEMM):
            self.compiled_weight.close()
        self.quantized_weight = None
        self.compiled_weight = None
        self.compiled_cache_entry = None

    @property
    def metadata(self) -> StageMetadata:
        return StageMetadata(
            id=self.spec.id,
            op=self.spec.op,
            in_features=self.spec.in_features,
            out_features=self.spec.out_features,
            weight_bits=self.weight_bits,
            activation_bits=self.spec.activation_bits,
            modulus=self.modulus,
            wire_bits=self.wire_bits,
            weight_scales=self.weight_scales,
            bias=self.bias,
            role=self.spec.role,
            layer_index=self.spec.layer_index,
            weight_digest=self.weight_digest,
            input_equalization=self.input_equalization,
            equalization_profile_digest=self.equalization_profile_digest,
        )

    @property
    def weight_digest(self) -> str:
        return self._weight_digest

    @property
    def signed_output_bound(self) -> int:
        return self._signed_output_bound

    @property
    def seeded_profile(self) -> SeededRingProfile:
        return seeded_ring_profile(self.signed_output_bound)

    @property
    def output_residue_bits(self) -> bytes:
        if self._offset_output_bits is None:
            from pllm import _native

            digest = hashlib.sha256()
            encoded = bytearray()
            for chunk in _weight_chunks(self.weight.values):
                data = chunk.tobytes()
                digest.update(data)
                encoded.extend(_native.offset_row_bits(data, self.spec.in_features,
                                                       signed_qmax(self.spec.activation_bits)))
            if digest.hexdigest() != self.weight_digest:
                raise TransformerEngineError("offset row layout weight commitment changed")
            widths = bytes(encoded)
            if len(widths) != self.spec.out_features or max(widths) > self.seeded_profile.wire_bits:
                raise TransformerEngineError("offset row layout exceeds the committed ring")
            self._offset_output_bits = widths
        return self._offset_output_bits

    def public_descriptor(
        self,
        *,
        include_weight: bool = False,
        include_seeded_profile: bool = False,
    ) -> dict[str, Any]:
        descriptor = {
            "id": self.spec.id,
            "op": self.spec.op,
            "in_features": self.spec.in_features,
            "out_features": self.spec.out_features,
            "weight_bits": self.weight_bits,
            "activation_bits": self.spec.activation_bits,
            "ring": "prime",
            "weight_digest": self.weight_digest,
            "modulus": self.modulus,
            "wire_bits": self.wire_bits,
            "weight_scales": self.weight_scales.astype("<f4", copy=False).tobytes(),
            "bias": None if self.bias is None else self.bias.astype("<f4", copy=False).tobytes(),
            "source_keys": list(self.source_keys),
            "role": self.spec.role,
            "layer_index": self.spec.layer_index,
        }
        if include_weight:
            descriptor["client_weight"] = {
                "dtype": "i1",
                "shape": list(self.weight.values.shape),
                "data": self.weight.values.astype(np.int8, copy=False).tobytes(),
            }
        if include_seeded_profile:
            descriptor["seeded_profile"] = self.seeded_profile.to_dict()
        if self.input_equalization is not None:
            descriptor["input_equalization"] = self.input_equalization.astype(
                "<f4", copy=False
            ).tobytes()
            descriptor["equalization_profile_digest"] = self.equalization_profile_digest
        return descriptor


@dataclass(slots=True)
class LoadedTransformer:
    manifest: ModelManifest
    store: SafeTensorStore
    config: dict[str, Any]
    stages: dict[str, StageRuntime]
    local_tensors: dict[str, np.ndarray]
    tokenizer: dict[str, Any]
    private_boundary: dict[str, Any] | None = None
    bfv_contexts: dict[str, bytes] = field(default_factory=dict)
    bfv_servers: dict[tuple[str, str], BFVCorrelationServer | TiledBFVServer] = field(
        default_factory=dict
    )
    bfv_lock: threading.Lock = field(default_factory=threading.Lock)


def _body_fingerprint(stages: dict[str, StageRuntime]) -> str:
    body = []
    for stage_id, runtime in sorted(stages.items()):
        if stage_id in {"token_lookup", "lm_head"}:
            continue
        row = {
            "id": stage_id,
            "op": runtime.spec.op,
            "in": runtime.spec.in_features,
            "out": runtime.spec.out_features,
            "weight_bits": runtime.spec.weight_bits,
            "activation_bits": runtime.spec.activation_bits,
            "weight_digest": runtime.weight_digest,
            "weight_scales": runtime.weight_scales.astype("<f4", copy=False).tobytes(),
            "bias": None
            if runtime.bias is None
            else runtime.bias.astype("<f4", copy=False).tobytes(),
        }
        if runtime.input_equalization is not None:
            row["input_equalization"] = runtime.input_equalization.astype(
                "<f4", copy=False
            ).tobytes()
            row["equalization_profile_digest"] = runtime.equalization_profile_digest
        body.append(row)
    return hashlib.sha256(msgpack.packb(body, use_bin_type=True)).hexdigest()


def _seeded_stage_commitment(
    stages: dict[str, StageRuntime],
    *,
    remote_output_head: bool = False,
    client_prefix_layers: int = 0,
    client_linear_roles: tuple[str, ...] = (),
    client_linear_layer_roles: tuple[tuple[int, str], ...] = (),
) -> str:
    body = []
    for stage_id, runtime in sorted(stages.items()):
        if not provider_owns_linear(runtime.spec, remote_output_head=remote_output_head,
                                    client_prefix_layers=client_prefix_layers,
                                    client_linear_roles=client_linear_roles,
                                    client_linear_layer_roles=client_linear_layer_roles):
            continue
        row = {
            "id": stage_id,
            "weight": runtime.weight_digest,
            "in": runtime.spec.in_features,
            "out": runtime.spec.out_features,
            "wb": runtime.spec.weight_bits,
            "ab": runtime.spec.activation_bits,
            "profile": runtime.seeded_profile.to_dict(),
        }
        if runtime.input_equalization is not None:
            row["input_equalization"] = runtime.input_equalization.astype(
                "<f4", copy=False
            ).tobytes()
            row["equalization_profile_digest"] = runtime.equalization_profile_digest
        body.append(row)
    return hashlib.sha256(msgpack.packb(body, use_bin_type=True)).hexdigest()


@dataclass(frozen=True, slots=True)
class ArchitectureProfile:
    family: str
    stage_plan: str
    block_style: str
    norm_offset: float
    embedding_multiplier: float
    attention_scaling: float | None


def classify_architecture(
    manifest: ModelManifest,
    config: dict[str, Any],
) -> ArchitectureProfile:
    architecture = (manifest.architecture + " " + str(config.get("model_type", ""))).lower()
    hidden = int(manifest.hidden_size)
    if "muse_glimmer" in architecture or "museglimmer" in architecture:
        raise TransformerEngineError(
            "Muse Glimmer requires its normalized embedding and gated-attention adapter; "
            "this runtime currently supports Gemma 4 and Llama-compatible decoder graphs"
        )
    if bool(config.get("enable_moe_block")) or int(config.get("num_experts", 0) or 0) > 0:
        raise TransformerEngineError(
            "sparse MoE checkpoints require a route-private expert adapter and are not yet supported"
        )
    if any(name in architecture for name in ("gemma2", "gemma_2", "gemma3", "gemma_3")) and not any(
        name in architecture for name in ("gemma4", "gemma_4")
    ):
        raise TransformerEngineError(
            "Gemma 2/3 use a different residual/norm graph; use Gemma 4 or a Llama-compatible checkpoint"
        )
    if "gemma4" in architecture or "gemma_4" in architecture:
        return ArchitectureProfile(
            family="gemma4",
            stage_plan="gemma4",
            block_style="gemma4",
            norm_offset=0.0,
            embedding_multiplier=math.sqrt(hidden),
            attention_scaling=1.0,
        )

    supported = (
        "llama",
        "mistral",
        "qwen2",
        "qwen_2",
        "qwen3",
        "qwen_3",
        "smollm",
        "granite",
        "olmo",
        "yi",
        "internlm",
    )
    if not any(name in architecture for name in supported):
        raise TransformerEngineError(
            f"unsupported decoder architecture {manifest.architecture!r}; "
            "expected Gemma 4 or a Llama-compatible q/k/v/o + gated-MLP checkpoint"
        )
    if config.get("rope_scaling") not in (None, {}, {"type": "default"}, {"rope_type": "default"}):
        # The base/default RoPE path is exact. More involved YaRN/LongRoPE
        # variants need family-specific position transforms.
        rope = config.get("rope_scaling")
        rope_type = rope.get("rope_type", rope.get("type")) if isinstance(rope, dict) else None
        if rope_type not in (None, "default", "linear"):
            raise TransformerEngineError(
                f"RoPE scaling {rope_type!r} is not implemented by the local runtime client"
            )
    return ArchitectureProfile(
        family="llama-compatible",
        stage_plan="llama",
        block_style="llama",
        norm_offset=0.0,
        embedding_multiplier=1.0,
        attention_scaling=None,
    )


class MaskedTransformerEngine:
    """Safetensors-backed W4A4 Transformer engine with HE-generated masks.

    Online inputs are exact modular one-time-pad masked activations. The server
    owns every learned dense matrix; the client owns tokenisation, nonlinearities,
    attention/KV state, sampling, and the BFV secret key.
    """

    capabilities = EngineCapabilities(
        name="masked-transformer-w4a4",
        model_sources=("huggingface", "safetensors", "vllm", "mlx-lm"),
        protocols=("masked.stage/v3", "prepared-correction/v3", "bfv-correlation/v1"),
        online_fhe=False,
        preprocessed=True,
        continuous_batching=True,
        notes=(
            "all learned dense matrices remain server-side",
            "exact modular online GEMM over one-time masked W4A4 activations",
            "client executes nonlinearities, attention/KV and sampling",
        ),
    )

    def __init__(
        self,
        *,
        weight_bits: int = 4,
        activation_bits: int = 4,
        modulus: int | None = None,
        threads: int | None = None,
        native_library: str | Path | None = None,
        tenseal_path: str | None = None,
        local_correlation_seed: int = 20260817,
        compiled_cache_dir: str | Path | None = None,
        streaming_threshold_elements: int = 50_000_000,
        quantization_chunk_rows: int = 64,
        verification_component: str = "none",
        verification_target_failure_bits: int = 0,
        public_equalization_digest: str | None = None,
        metal_min_rows: int | None = None,
        remote_output_head: bool = False,
        private_boundary: bool = False,
        client_prefix_layers: int = 0,
        client_linear_roles: tuple[str, ...] = (),
        client_linear_layer_roles: tuple[tuple[int, str], ...] = (),
        prepared_output_encoding: str = "raw",
        weight_residency: str = "all",
        weight_storage: str = "resident",
        preparation_kernel: str = "native",
        preparation_min_rows: int = 64,
    ) -> None:
        if modulus is not None and (modulus <= 2 or modulus >= 2**31):
            raise ValueError("modulus must satisfy 2 < p < 2^31")
        self.weight_bits = int(weight_bits)
        if weight_residency not in {"all", "provider", "provider_and_bundle"} or (
            weight_residency != "all" and type(self) is not MaskedTransformerEngine
        ):
            raise ValueError("role weight residency requires the public masked-linear engine")
        self.weight_residency = weight_residency
        if weight_storage not in {"resident", "paged"} or (
            weight_storage == "paged" and (weight_residency != "provider"
                or metal_min_rows is not None or verification_component != "none")
        ):
            raise ValueError("paged weights require CPU-only unverified Preparation residency")
        self.weight_storage = weight_storage
        if (preparation_kernel not in {"native", "digit8"}
                or type(preparation_min_rows) is not int or not 1 <= preparation_min_rows <= 4096
                or (preparation_kernel == "digit8" and (weight_residency != "provider"
                    or metal_min_rows is not None or verification_component != "none"))):
            raise ValueError("digit8 requires CPU-only unverified Preparation residency")
        if preparation_kernel == "digit8":
            import platform
            if platform.system() != "Darwin" or platform.machine() != "arm64":
                raise ValueError("digit8 requires Apple Silicon CPU Accelerate")
        self.preparation_kernel = preparation_kernel
        self.preparation_min_rows = preparation_min_rows
        if (type(prepared_output_encoding) is not str
            or prepared_output_encoding not in {"raw", "row_residues"}
            or (prepared_output_encoding != "raw" and type(self) is not MaskedTransformerEngine)):
            raise ValueError("prepared output encoding requires public masked-linear execution")
        self.prepared_output_encoding = prepared_output_encoding
        self.activation_bits = int(activation_bits)
        self.fixed_modulus = None if modulus is None else int(modulus)
        # Backward-compatible attribute. With automatic profiles this is the
        # largest configured stage modulus after model load.
        self.modulus = self.fixed_modulus
        self.tenseal_path = tenseal_path
        self.kernel = MaskedGEMM(native_library, threads=threads)
        if metal_min_rows is not None:
            if (
                type(self) is not MaskedTransformerEngine
                or type(metal_min_rows) is not int
                or not 2 <= metal_min_rows <= 256
            ):
                raise ValueError("public Metal kernel requires a min_rows integer from 2 to 256")
            from .metal import MetalGEMM

            self._metal_kernel = MetalGEMM()
        else:
            self._metal_kernel = None
        self._metal_min_rows = metal_min_rows
        self._metal_stages: dict[str, dict[str, Any]] = {}
        self.compiled_cache_dir = Path(
            compiled_cache_dir or (Path.home() / ".cache" / "pllm" / "compiled")
        )
        from .compiled_cache import compiled_cache_max_bytes

        self.compiled_cache_max_bytes = compiled_cache_max_bytes()
        self._active_cache_entries: dict[str, set[Path]] = {}
        self.streaming_threshold_elements = max(1, int(streaming_threshold_elements))
        self.quantization_chunk_rows = max(1, int(quantization_chunk_rows))
        if verification_component == "none":
            if verification_target_failure_bits != 0:
                raise ValueError("disabled verification requires a zero failure target")
        elif verification_component == "pllm/freivalds-verify/v1":
            if not 1 <= verification_target_failure_bits <= 80:
                raise ValueError("invalid Freivalds failure target")
        else:
            raise ValueError("unsupported verification component")
        self.verification_component = verification_component
        self.verification_target_failure_bits = verification_target_failure_bits
        if type(remote_output_head) is not bool:
            raise ValueError("remote output head requires a boolean")
        self.remote_output_head = remote_output_head
        if type(private_boundary) is not bool or (private_boundary and (
            type(self) is not MaskedTransformerEngine or remote_output_head
            or (self.weight_bits, self.activation_bits) != (8, 8)
            or verification_component != "none" or public_equalization_digest is not None
            or metal_min_rows is not None or modulus is not None
            or client_prefix_layers or client_linear_roles or client_linear_layer_roles
        )):
            raise ValueError("private boundary requires unverified CPU W8A8 prepared body")
        self.private_boundary = private_boundary
        if (
            type(client_prefix_layers) is not int
            or not 0 <= client_prefix_layers <= 8
            or (
                client_prefix_layers
                and (
                    type(self) is not MaskedTransformerEngine
                )
            )
        ):
            raise ValueError("client-owned prefix requires bounded prepared public execution")
        self.client_prefix_layers = client_prefix_layers
        if client_linear_roles or client_linear_layer_roles:
            from pllm.roles import ClientLinearRoles

            if (
                type(self) is not MaskedTransformerEngine
            ):
                raise ValueError("client linear roles require baseline prepared execution")
            selection = ClientLinearRoles(client_linear_roles, layer_roles=client_linear_layer_roles)
            client_linear_roles = selection.roles
            client_linear_layer_roles = selection.layer_roles
        elif (not isinstance(client_linear_roles, (tuple, list))
              or not isinstance(client_linear_layer_roles, (tuple, list))):
            raise ValueError("client linear roles must be a sequence")
        self.client_linear_roles = tuple(client_linear_roles)
        self.client_linear_layer_roles = tuple(client_linear_layer_roles)
        if public_equalization_digest is not None:
            if (self.weight_bits, self.activation_bits) != (
                8,
                8,
            ) or verification_component != "none":
                raise ValueError("public equalization requires unverified W8A8 stages")
            from .public_equalization import profile_path

            profile_path(".", public_equalization_digest)
        self.public_equalization_digest = public_equalization_digest
        self._public_equalization_profile: PublicEqualizationProfile | None = None
        self.models: dict[str, LoadedTransformer] = {}
        self._loading_model_ids: set[str] = set()
        self._rng = np.random.default_rng(local_correlation_seed)
        self._rng_lock = threading.Lock()

    async def load(self, manifest: ModelManifest) -> None:
        if manifest.id in self.models:
            raise TransformerEngineError(f"model {manifest.id!r} is already loaded")
        if manifest.id in self._loading_model_ids:
            raise TransformerEngineError(f"model {manifest.id!r} load is already in progress")
        self._loading_model_ids.add(manifest.id)
        # Only the explicit legacy branch populates this single pending model.
        # Failed admission must not depend on unload() finding a published model.
        pending: list[LoadedTransformer] = []
        auxiliary = {}
        mappings = {}
        try:
            await self._load_checkpoint(manifest, pending=pending,
                auxiliary=auxiliary, mappings=mappings)
        except BaseException as exc:
            for model in pending:
                self._cleanup_attempt(exc, "pending model retirement", partial(
                    self._retire_failed_load, model, primary=exc,
                    auxiliary=auxiliary, mappings=mappings))
            raise
        finally:
            pending.clear()
            auxiliary.clear()
            mappings.clear()
            self._loading_model_ids.discard(manifest.id)

    @staticmethod
    def _legacy_note(primary, message) -> None:
        if primary is not None:
            try:
                primary.add_note(message)
            except BaseException:
                pass

    @staticmethod
    def _cleanup_attempt(primary, label, action) -> None:
        try:
            action()
        except BaseException:
            MaskedTransformerEngine._legacy_note(primary, "legacy load cleanup failed: " + label)

    @staticmethod
    async def _drain_legacy_worker(callable_):
        """Drain the actual default-executor future despite repeated task cancels.

        No wrapper Task can confuse task cancellation with worker completion.
        Return (result, worker_error, first_cancel); the caller adopts successful
        ownership synchronously before rethrowing the exact primary exception.
        """
        context = contextvars.copy_context()
        future = asyncio.get_running_loop().run_in_executor(None, context.run, callable_)
        first_cancel = None
        while True:
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError as exc:
                if first_cancel is None:
                    first_cancel = exc
                if not future.done():
                    continue
            except BaseException:
                # A shield failure from the worker is retrieved below, once.
                pass
            break
        try:
            return future.result(), None, first_cancel
        except BaseException as exc:
            return None, exc, first_cancel

    @staticmethod
    def _raise_legacy_worker_outcome(worker_error, first_cancel) -> None:
        if first_cancel is not None:
            if worker_error is not None and worker_error is not first_cancel:
                MaskedTransformerEngine._legacy_note(first_cancel,
                    "legacy load worker failed after cancellation")
            raise first_cancel
        if worker_error is not None:
            raise worker_error

    @staticmethod
    def _close_array_mappings(arrays, *, mappings=None, primary=None) -> None:
        # Retain marked owners too: an id cannot be reused during this attempt.
        mappings = {} if mappings is None else mappings
        for array in arrays:
            try:
                while isinstance(array, np.ndarray):
                    if isinstance(array, np.memmap):
                        mapping = array._mmap
                        if mapping is not None and id(mapping) not in mappings:
                            mappings[id(mapping)] = mapping
                            MaskedTransformerEngine._cleanup_attempt(primary,
                                "array mapping close", mapping.close)
                    array = array.base
            except BaseException:
                MaskedTransformerEngine._legacy_note(primary,
                    "legacy load cleanup failed: array mapping traversal")

    def _retire_failed_load(self, model: LoadedTransformer, *, rollback=True,
                            primary=None, auxiliary=None, mappings=None) -> None:
        """Retire unpublished legacy ownership; cache files remain reusable."""
        from .bundle_storage import FilePayload
        mappings = {} if mappings is None else mappings
        auxiliary = {} if auxiliary is None else auxiliary
        if rollback:
            if self.models.get(model.manifest.id) is model:
                self._cleanup_attempt(primary, "published model rollback",
                    lambda: self.models.pop(model.manifest.id))
            for name, registry in (("metal", self._metal_stages),
                                   ("cache", self._active_cache_entries)):
                installed = auxiliary.get("installed_" + name)
                if installed is not None and registry.get(model.manifest.id) is installed:
                    def rollback_entry():
                        previous = "previous_" + name
                        if previous in auxiliary:
                            registry[model.manifest.id] = auxiliary[previous]
                        else:
                            registry.pop(model.manifest.id)
                    self._cleanup_attempt(primary, name + " registry rollback", rollback_entry)
        # Metal owners are refcount-owned, not fake-closeable. Drop them before
        # CPU backing retirement, including cancellation before publication.
        metal = auxiliary.get("metal")
        if metal is not None:
            self._cleanup_attempt(primary, "pending Metal owner retirement", metal.clear)
        for runtime in model.stages.values():
            arrays = []
            for field in ("weight_scales", "bias", "input_equalization"):
                self._cleanup_attempt(primary, "stage array snapshot",
                    lambda: arrays.append(getattr(runtime, field)))
            try:
                weight = runtime.quantized_weight
            except BaseException:
                weight = None
                self._legacy_note(primary, "legacy load cleanup failed: quantized owner snapshot")
            if weight is not None:
                for field in ("values", "scales"):
                    self._cleanup_attempt(primary, "quantized array snapshot",
                        lambda: arrays.append(getattr(weight, field)))
            self._cleanup_attempt(primary, "stage release", runtime.release_weight)
            self._cleanup_attempt(primary, "stage mappings", partial(self._close_array_mappings,
                arrays, mappings=mappings, primary=primary))
            for field in ("quantized_weight", "compiled_weight", "compiled_cache_entry",
                          "weight_scales", "bias", "input_equalization"):
                self._cleanup_attempt(primary, "stage ownership detach",
                    partial(setattr, runtime, field, None))
        self._cleanup_attempt(primary, "stage container clear", model.stages.clear)
        self._cleanup_attempt(primary, "local tensor container clear", model.local_tensors.clear)
        payload = model.tokenizer.get("model")
        if type(payload) is FilePayload:
            self._cleanup_attempt(primary, "tokenizer close", payload.close)
        self._cleanup_attempt(primary, "tokenizer container clear", model.tokenizer.clear)
        # SafeTensorStore safe_open handles are context-managed; only its tensor
        # cache is retained. Never clear unrelated engine/global caches.
        if rollback:
            self._cleanup_attempt(primary, "source tensor cache clear", model.store.clear_cache)

    async def _load_checkpoint(self, manifest: ModelManifest, *, pending, auxiliary, mappings) -> None:
        if manifest.id in self.models:
            raise TransformerEngineError(f"model {manifest.id!r} is already loaded")
        if self.private_boundary and not manifest.tied_embeddings:
            raise TransformerEngineError("private boundary requires a tied token/head checkpoint")
        if self.remote_output_head and manifest.tied_embeddings:
            raise TransformerEngineError(
                "remote output head requires an untied token/head checkpoint"
            )
        if self.client_prefix_layers and self.client_prefix_layers >= manifest.num_hidden_layers:
            raise TransformerEngineError(
                "client-owned prefix must leave at least one remote decoder layer"
            )
        source = Path(manifest.source)
        raw_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        if type(raw_config) is dict and (CONTRACT_FIELD in raw_config or
                type(raw_config.get("text_config")) is dict and CONTRACT_FIELD in raw_config["text_config"]):
            raise TransformerEngineError("source cannot supply reserved captured source contract")
        try:
            legacy_geometry = legacy_source_geometry(raw_config)
            if legacy_geometry is not None:
                if self.private_boundary:
                    raise ValueError("legacy source route does not support private boundary")
                from .bundle_document import bounded_metadata, MAX_OBJECTS
                bounded_metadata(manifest.metadata, json_mode=True)
                if len(manifest.stages) > MAX_OBJECTS:
                    raise ValueError("legacy manifest stage count exceeds bound")
                legacy_record_counts(len(manifest.stages), 0, 0)
                if any(type(stage) is not StageSpec for stage in manifest.stages):
                    raise ValueError("legacy manifest requires exact stage specifications")
                source_manifest = {
                    key: getattr(manifest, "context_length" if key == "max_position_embeddings" else key)
                    for key in legacy_geometry.dimensions
                }
                source_manifest["context_length"] = source_manifest.pop("max_position_embeddings")
                source_manifest.update(architecture=manifest.architecture,
                    tied_embeddings=manifest.tied_embeddings, metadata=manifest.metadata,
                    stages=[{key: getattr(stage, key) for key in (
                        "id", "op", "in_features", "out_features", "role", "layer_index")}
                        for stage in manifest.stages])
                validate_legacy_manifest(legacy_geometry, source_manifest)
                validate_legacy_stages(legacy_geometry, source_manifest["stages"])
                # Snapshot before runtime enrichment, independently of config.
                original_source = json.loads(json.dumps(raw_config, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False))
            else:
                original_source = None
        except (ValueError, TypeError) as exc:
            raise TransformerEngineError(str(exc)) from exc
        store = SafeTensorStore(source)
        pending_model = None
        if legacy_geometry is not None:
            pending_model = LoadedTransformer(manifest, store, {}, {}, {}, {})
            pending.append(pending_model)
        legacy_presence = None
        if legacy_geometry is not None:
            try:
                legacy_presence = capture_legacy_presence(
                    legacy_geometry, self._legacy_header_inventory(store))
                legacy_record_counts(
                    (3 + 6 * manifest.num_hidden_layers) if legacy_geometry.ple else
                    (2 + 4 * manifest.num_hidden_layers), 2, len(legacy_presence))
                # Source negatives finish before any stage coefficients, cache
                # mappings, native compilation, or publication can occur.
                pending_model.local_tensors.update(self._load_local_tensors(store,
                    legacy_geometry=legacy_geometry, legacy_presence=legacy_presence))
            except (ValueError, KeyError) as exc:
                raise TransformerEngineError(str(exc)) from exc
        config = (
            raw_config.get("text_config")
            if isinstance(raw_config.get("text_config"), dict)
            else raw_config
        )
        config = dict(config)
        if legacy_geometry is not None:
            config.update(legacy_geometry.dimensions)
            config[CONTRACT_FIELD] = {"v": 1, "source": original_source,
                                      "present_local_tensors": legacy_presence}

        from pllm.configuration import Model
        from pllm.modeling import lower_model
        from pllm.profiles import MaskedLinearCpu
        from pllm.roles import ClientLinearRoles, ClientPrefixLayers, OutputHeadAtInference
        from pllm.quantization import PublicPerChannelEqualized, SymmetricPerRow

        from .semantic_stages import scheduled_stage_specs

        composition = MaskedLinearCpu(
            Model(manifest.id),
            quantization=(
                PublicPerChannelEqualized(self.public_equalization_digest)
                if self.public_equalization_digest is not None
                else SymmetricPerRow(
                    weight_bits=self.weight_bits, activation_bits=self.activation_bits
                )
            ),
            boundary=OutputHeadAtInference() if self.remote_output_head else None,
            placement=(
                ClientLinearRoles(self.client_linear_roles, prefix_layers=self.client_prefix_layers,
                                  layer_roles=self.client_linear_layer_roles)
                if self.client_linear_roles or self.client_linear_layer_roles
                else ClientPrefixLayers(self.client_prefix_layers)
                if self.client_prefix_layers
                else None
            ),
        )
        try:
            semantic_plan = (None if legacy_geometry is not None else
                lower_model(raw_config, batch=1, max_input_tokens=1, max_new_tokens=1))
        except ValueError as exc:
            if not any(
                marker in str(exc)
                for marker in ("has no decoder adapter", "model_type must be a string")
            ):
                raise TransformerEngineError(
                    "model cannot lower into the semantic decoder"
                ) from exc
            semantic_plan = None
        if semantic_plan is not None:
            try:
                preflight_semantic_checkpoint(semantic_plan, store)
            except SemanticTensorError as exc:
                raise TransformerEngineError(str(exc)) from exc
        if semantic_plan is not None and semantic_plan.coverage(composition).complete:
            _populate_semantic_runtime_geometry(config, raw_config, manifest)
            try:
                stages = scheduled_stage_specs(semantic_plan, composition)
            except ValueError as exc:
                raise TransformerEngineError(
                    "semantic decoder cannot materialize its stages"
                ) from exc
            # These fields keep the existing bundle wire representation while
            # the stage and execution graphs come solely from semantic lowering.
            profile = ArchitectureProfile(
                family=semantic_plan.to_dict()["model_family"],
                stage_plan="semantic",
                block_style="llama",
                norm_offset=0.0,
                embedding_multiplier=1.0,
                attention_scaling=None,
            )
        else:
            profile = classify_architecture(manifest, config)
            if legacy_geometry is not None or profile.stage_plan == "gemma4":
                stages = gemma4_stage_plan(config, include_lm_head=True)
            elif semantic_plan is None:
                # Existing sources without semantic adapters retain the older
                # graph until an adapter passes parity and compiler admission.
                stages = transformer_stage_plan(
                    hidden_size=manifest.hidden_size,
                    intermediate_size=manifest.intermediate_size,
                    num_hidden_layers=manifest.num_hidden_layers,
                    num_attention_heads=manifest.num_attention_heads,
                    num_key_value_heads=manifest.num_key_value_heads,
                    head_dim=manifest.head_dim,
                    vocab_size=manifest.vocab_size,
                    include_embedding=True,
                    include_lm_head=True,
                )
            else:
                raise TransformerEngineError(
                    "checkpoint has no complete executable semantic decoder schedule"
                )
        # Token-addressed tables are fused into one remote lookup. All learned
        # dense projections, including Gemma 4 PLE gate/projection matrices,
        # remain server-owned. The client bundle contains only normalization
        # vectors and public tokenizer assets.
        ple = int(config.get("hidden_size_per_layer_input", 0) or 0)
        stages = [
            stage for stage in stages if stage.id not in {"embed_tokens_per_layer", "embed_tokens"}
        ]
        if not any(stage.id == "token_lookup" for stage in stages):
            stages.insert(
                0,
                StageSpec(
                    id="token_lookup",
                    op="embedding",
                    in_features=manifest.vocab_size,
                    out_features=manifest.hidden_size + manifest.num_hidden_layers * ple,
                    weight_keys=(
                        "model.embed_tokens.weight",
                        *(("model.embed_tokens_per_layer.weight",) if ple else ()),
                    ),
                    transpose_weight=True,
                    role="token_lookup",
                    metadata={"ple_width": manifest.num_hidden_layers * ple},
                ),
            )
        output_weight = (
            "model.embed_tokens.weight"
            if bool(config.get("tie_word_embeddings", False))
            else "lm_head.weight"
        )
        if profile.stage_plan != "semantic":
            stages = [
                replace(stage, weight_keys=(output_weight,)) if stage.role == "lm_head" else stage
                for stage in stages
            ]
        stages = [
            replace(
                stage,
                weight_bits=self.weight_bits,
                activation_bits=self.activation_bits,
            )
            for stage in stages
        ]
        if self.public_equalization_digest is not None:
            lock = manifest.source_lock_digest
            if lock is None or semantic_plan is None:
                raise TransformerEngineError(
                    "public equalization requires a locked semantic decoder"
                )
            try:
                profile_record = load_public_equalization_profile(
                    source,
                    self.public_equalization_digest,
                    lock,
                )
            except PublicEqualizationError as exc:
                raise TransformerEngineError(str(exc)) from exc
            body_specs = {
                stage.id: stage for stage in stages if stage.id not in {"token_lookup", "lm_head"}
            }
            if set(profile_record.stage_scales) != set(body_specs) or any(
                profile_record.stage_scales[stage_id].shape != (spec.in_features,)
                for stage_id, spec in body_specs.items()
            ):
                raise TransformerEngineError("calibration profile does not cover exact body stages")
            self._public_equalization_profile = profile_record
        manifest.stages = stages
        # A caller may reload this mutable source manifest with another placement.
        # Optional ownership fields describe this load, never a prior engine.
        for key in ("remote_output_head", "client_prefix_layers", "client_linear_roles",
                    "client_linear_layer_roles"):
            manifest.metadata.pop(key, None)
        manifest.metadata.update(
            {
                "client_runtime": "masked_transformer_v1",
                "runtime": "masked_transformer",
                "engine": self.capabilities.name,
                "native_masked_gemm": self.kernel.available,
                "kernel_backend": "mlx-metal+cpu"
                if self._metal_kernel is not None
                else self.kernel.backend,
                **(
                    {"kernel_min_rows": self._metal_min_rows}
                    if self._metal_min_rows is not None
                    else {}
                ),
                "weight_bits": self.weight_bits,
                "activation_bits": self.activation_bits,
                "model_family": profile.family,
                "block_style": profile.block_style,
                "stage_origin": (
                    "semantic_schedule_v1"
                    if profile.stage_plan == "semantic"
                    else "legacy_stage_plan_v1"
                ),
                "decoder_execution": (
                    "semantic_schedule_v1"
                    if profile.stage_plan == "semantic"
                    else "legacy_verified_runtime_v1"
                    if self.verification_component != "none"
                    else "legacy_runtime_graph_v1"
                ),
                "privacy_mode": "public",
                "privacy_protocol": f"masked_w{self.weight_bits}a{self.activation_bits}",
                "verification_component": self.verification_component,
                "verification_target_failure_bits": self.verification_target_failure_bits,
                "online_fhe": False,
                "preprocessed": True,
                "model_weight_correlations_disclosed": True,
                "model_privacy_threat_model": "public_weights",
                **({"remote_output_head": True} if self.remote_output_head else {}),
                **(
                    {"client_prefix_layers": self.client_prefix_layers}
                    if self.client_prefix_layers
                    else {}
                ),
                **(
                    {"client_linear_roles": list(self.client_linear_roles)}
                    if self.client_linear_roles
                    else {}
                ),
                **({"client_linear_layer_roles": [list(pair) for pair in self.client_linear_layer_roles]}
                   if self.client_linear_layer_roles else {}),
                **(
                    {"public_equalization_digest": self.public_equalization_digest}
                    if self.public_equalization_digest is not None
                    else {}
                ),
            }
        )

        if self.client_prefix_layers or self.client_linear_roles or self.client_linear_layer_roles:
            if profile.stage_plan != "semantic":
                raise TransformerEngineError(
                    "client placement requires a complete semantic schedule"
                )
            local_specs = [stage for stage in stages if self._client_owns_stage(stage)]
            local_bytes = sum(
                stage.in_features * stage.out_features + 4 * stage.out_features
                for stage in local_specs
            )
            if not local_specs or local_bytes > 512 << 20:
                raise TransformerEngineError("client-owned prefix exceeds its 512 MiB weight bound")
        retained = {stage.id for stage in stages if self.weight_residency != "provider"
                    or self._provider_owns_stage(stage)}
        if self.weight_residency == "provider_and_bundle" and manifest.tied_embeddings:
            token = next(stage for stage in stages if stage.id == "token_lookup")
            head = next(stage for stage in stages if stage.id == "lm_head")
            token_sources = self._resolve_stage_sources(store, token, manifest)
            head_sources = self._resolve_stage_sources(store, head, manifest)
            # Schema 2 uses the head orientation for a tied main token table.
            # Auxiliary slices still need their independently quantized source.
            if token.out_features == head.in_features and token_sources[0][0] == head_sources[0][0]:
                retained.remove(token.id)
        runtimes = pending_model.stages if pending_model is not None else {}
        for stage in stages:
            if pending_model is None:
                runtimes[stage.id] = await asyncio.to_thread(self._load_stage, store, stage, manifest,
                    retain_weight=stage.id in retained)
            else:
                runtime, worker_error, first_cancel = await self._drain_legacy_worker(partial(
                    self._load_stage, store, stage, manifest,
                    retain_weight=stage.id in retained, legacy=True, mappings=mappings))
                if worker_error is None:
                    # Adopt the genuine result before cancellation can unwind.
                    # No await separates adoption from rethrow.
                    runtimes[stage.id] = runtime
                self._raise_legacy_worker_outcome(worker_error, first_cancel)
        metal_stages: dict[str, Any] = {}
        if self._metal_kernel is not None:
            from .native import NativeKernelError

            existing = sum(
                matrix.weight_bytes
                for matrices in self._metal_stages.values()
                for matrix in matrices.values()
            )
            try:
                bindings = {
                        stage_id: runtime.weight.values
                        for stage_id, runtime in runtimes.items()
                        if self._provider_owns_stage(runtime.spec)
                    }
                if pending_model is None:
                    metal_stages = await asyncio.to_thread(self._metal_kernel.bind_stages,
                        bindings, already_resident=existing)
                else:
                    metal_stages, worker_error, first_cancel = await self._drain_legacy_worker(
                        partial(self._metal_kernel.bind_stages, bindings, already_resident=existing))
                    if worker_error is None:
                        # Local ownership only; registry publication is commit-time.
                        auxiliary["metal"] = metal_stages
                    self._raise_legacy_worker_outcome(worker_error, first_cancel)
            except NativeKernelError as exc:
                if pending_model is not None:
                    raise
                raise TransformerEngineError(f"public Metal stage admission failed: {exc}") from exc
        moduli = sorted({runtime.modulus for runtime in runtimes.values()})
        manifest.metadata.update(
            {
                "prime_modulus": max(moduli),
                "plain_moduli": moduli,
                "stage_specific_moduli": self.fixed_modulus is None,
                "body_fingerprint": _body_fingerprint(runtimes),
                "seeded_stage_commitment": _seeded_stage_commitment(
                    runtimes,
                    remote_output_head=self.remote_output_head,
                    client_prefix_layers=self.client_prefix_layers,
                    client_linear_roles=self.client_linear_roles,
                    client_linear_layer_roles=self.client_linear_layer_roles,
                ),
            }
        )
        if self.modulus is None:
            self.modulus = max(moduli)
        config.update(
            {
                "model_family": profile.family,
                "block_style": profile.block_style,
                "norm_offset": profile.norm_offset,
                "embedding_multiplier": profile.embedding_multiplier,
                "attention_scaling": profile.attention_scaling,
                "hidden_activation": config.get("hidden_activation")
                or config.get("hidden_act")
                or "silu",
            }
        )
        if profile.stage_plan == "semantic":
            # Preserve every semantic source independently of mutable runtime
            # settings, including flat sources and nested JSON values.
            config["semantic_source_config"] = json.loads(json.dumps(raw_config))
        try:
            local_requirements = (
                required_client_tensors(semantic_plan) if semantic_plan is not None else None
            )
        except SemanticTensorError as exc:
            raise TransformerEngineError(str(exc)) from exc
        tokenizer_descriptor = self._load_tokenizer_descriptor(source, manifest, config)
        if config.get("bos_token_id") is None:
            if tokenizer_descriptor.get("add_bos_token") is not False:
                raise TransformerEngineError(
                    "source without BOS requires a tokenizer that does not add BOS"
                )
            fallback = tokenizer_descriptor.get("bos_token_id")
            if type(fallback) is not int or not 0 <= fallback < manifest.vocab_size:
                raise TransformerEngineError("tokenizer BOS fallback is outside the vocabulary")
            # The source lock keeps the absent BOS. The transport field remains
            # an integer for existing tokenizers; it cannot authorize empty input.
            config["bos_token_id"] = fallback
            config["bos_token_policy"] = "nonempty_only"
        loaded = pending_model or LoadedTransformer(
            manifest=manifest,
            store=store,
            config=config,
            stages=runtimes,
            local_tensors=self._load_local_tensors(store, required=local_requirements),
            tokenizer=tokenizer_descriptor,
        )
        if pending_model is not None:
            loaded.config = config
            loaded.tokenizer = tokenizer_descriptor
        else:
            self.models[manifest.id] = loaded
        if self._metal_kernel is not None and pending_model is None:
            self._metal_stages[manifest.id] = metal_stages
        self._bundle_runtime_config(loaded)
        cache_entries = {
            runtime.compiled_cache_entry
            for runtime in runtimes.values()
            if runtime.compiled_cache_entry is not None
        }
        if pending_model is not None:
            if manifest.id in self._active_cache_entries:
                auxiliary["previous_cache"] = self._active_cache_entries[manifest.id]
            auxiliary["installed_cache"] = cache_entries
        self._active_cache_entries[manifest.id] = cache_entries
        self._trim_compiled_cache()
        if pending_model is not None:
            if self._metal_kernel is not None:
                if manifest.id in self._metal_stages:
                    auxiliary["previous_metal"] = self._metal_stages[manifest.id]
                auxiliary["installed_metal"] = metal_stages
                self._metal_stages[manifest.id] = metal_stages
            self.models[manifest.id] = loaded

    async def unload(self, model_id: str) -> None:
        model = self.models.pop(model_id, None)
        if model is None:
            raise TransformerEngineError(f"unknown model {model_id!r}")
        if self.weight_storage == "paged":
            for runtime in model.stages.values():
                runtime.release_weight()
        self._metal_stages.pop(model_id, None)
        self._active_cache_entries.pop(model_id, None)
        self._trim_compiled_cache()

    def _trim_compiled_cache(self) -> None:
        from .compiled_cache import cache_lock, trim_compiled_cache

        protected = (
            set().union(*self._active_cache_entries.values())
            if self._active_cache_entries
            else set()
        )
        with cache_lock(self.compiled_cache_dir):
            trim_compiled_cache(
                self.compiled_cache_dir,
                max_bytes=self.compiled_cache_max_bytes,
                protected=protected,
            )

    def _public_stage_matrix(self, model_id: str, runtime: StageRuntime, rows: int) -> Any:
        if self._metal_min_rows is not None and rows >= self._metal_min_rows:
            metal = self._metal_stages.get(model_id, {}).get(runtime.spec.id)
            if metal is None:
                raise TransformerEngineError("admitted Metal stage is missing from loaded model")
            return metal
        return runtime.compiled_weight

    def model_manifest(self, model_id: str) -> ModelManifest:
        return self._model(model_id).manifest

    def _resolve_stage_sources(
        self,
        store: SafeTensorStore,
        stage: StageSpec,
        manifest: ModelManifest,
    ) -> list[tuple[str, bool]]:
        semantic = manifest.metadata.get("stage_origin") == "semantic_schedule_v1"
        keys = (
            stage.weight_keys if semantic else stage.weight_keys or self._default_weight_keys(stage)
        )
        if semantic:
            if not keys:
                raise TransformerEngineError(f"semantic stage {stage.id} has no declared weight")
            return [
                (store.resolve(key), stage.op == "embedding" or bool(stage.transpose_weight))
                for key in keys
            ]
        if stage.id == "token_lookup":
            output = [
                (
                    store.resolve_first(("model.embed_tokens.weight", "embed_tokens.weight")),
                    True,
                )
            ]
            try:
                output.append(
                    (
                        store.resolve_first(
                            (
                                "model.embed_tokens_per_layer.weight",
                                "embed_tokens_per_layer.weight",
                            )
                        ),
                        True,
                    )
                )
            except TensorStoreError:
                pass
            return output
        if stage.op == "lm_head":
            candidates = list(keys)
            if manifest.tied_embeddings:
                candidates = ["model.embed_tokens.weight", "embed_tokens.weight", *candidates]
            return [(store.resolve_first(candidates), bool(stage.transpose_weight))]
        resolved = [(store.resolve(key), False) for key in keys]
        if stage.transpose_weight:
            if len(resolved) != 1:
                raise TransformerEngineError(f"stage {stage.id} cannot transpose fused weights")
            resolved[0] = (resolved[0][0], True)
        return resolved

    def _oriented_shape(
        self,
        store: SafeTensorStore,
        key: str,
        transpose: bool,
    ) -> tuple[int, int]:
        shape = store.tensor_shape(key)
        if len(shape) != 2:
            raise TransformerEngineError(f"tensor {key!r} must be rank two, got {shape}")
        return (shape[1], shape[0]) if transpose else (shape[0], shape[1])

    def _stage_cache_key(
        self,
        store: SafeTensorStore,
        stage: StageSpec,
        sources: list[tuple[str, bool]],
    ) -> str:
        payload = {
            "stage": stage.to_dict(),
            "bits": stage.weight_bits or self.weight_bits,
            "sources": [
                {**row, "transpose": transpose}
                for row, (_, transpose) in zip(
                    store.source_signature(key for key, _ in sources),
                    sources,
                    strict=True,
                )
            ],
        }
        if self.public_equalization_digest is not None and stage.id not in {
            "token_lookup",
            "lm_head",
        }:
            scale = self._stage_equalization(stage)
            payload["public_equalization_digest"] = self.public_equalization_digest
            payload["input_equalization_digest"] = hashlib.sha256(scale.tobytes()).hexdigest()
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def _iter_oriented_rows(
        self,
        store: SafeTensorStore,
        key: str,
        *,
        transpose: bool,
        chunk_rows: int,
    ):
        source_shape = store.tensor_shape(key)
        if len(source_shape) != 2:
            raise TransformerEngineError(f"tensor {key!r} must be rank two")
        dtype = store.tensor_dtype(key).upper()
        if dtype not in {"F16", "BF16", "F32", "F64"}:
            # Packed MLX and other quantized layouts currently use the existing
            # dequantizer. This remains bounded for normal projection shards.
            value = store.get_linear((key,))
            if transpose:
                value = value.T
            for start in range(0, value.shape[0], chunk_rows):
                yield np.ascontiguousarray(value[start : start + chunk_rows], dtype=np.float32)
            return
        out_features = source_shape[1] if transpose else source_shape[0]
        selections = (
            (slice(None), slice(start, min(out_features, start + chunk_rows)))
            if transpose
            else (slice(start, min(out_features, start + chunk_rows)), slice(None))
            for start in range(0, out_features, chunk_rows)
        )
        for value in store.iter_slices(key, selections, dtype=np.float32):
            if transpose:
                value = value.T
            yield np.ascontiguousarray(value, dtype=np.float32)

    def _stage_equalization(self, stage: StageSpec) -> np.ndarray | None:
        if self.public_equalization_digest is None or stage.id in {"token_lookup", "lm_head"}:
            return None
        profile = self._public_equalization_profile
        if profile is None:
            raise TransformerEngineError("public equalization is not bound to its checkpoint")
        scale = profile.stage_scales.get(stage.id)
        if scale is None:
            raise TransformerEngineError("stage is absent from public calibration")
        return validate_input_scale(scale, stage.in_features)

    def _quantize_sources(
        self,
        store: SafeTensorStore,
        stage: StageSpec,
        sources: list[tuple[str, bool]],
    ) -> QuantizedWeight:
        shapes = [self._oriented_shape(store, key, transpose) for key, transpose in sources]
        in_features = shapes[0][1]
        if any(shape[1] != in_features for shape in shapes):
            raise TransformerEngineError(f"stage {stage.id} source widths differ: {shapes}")
        out_features = sum(shape[0] for shape in shapes)
        expected = (stage.out_features, stage.in_features)
        if (out_features, in_features) != expected:
            raise TransformerEngineError(
                f"stage {stage.id} expected {expected} but sources produce "
                f"{(out_features, in_features)} from {[key for key, _ in sources]}"
            )
        bits = stage.weight_bits or self.weight_bits
        input_equalization = self._stage_equalization(stage)
        elements = out_features * in_features
        if elements < self.streaming_threshold_elements:
            values = np.empty((out_features, in_features), dtype=np.int8)
            scales = np.empty(out_features, dtype=np.float32)
            offset = 0
            chunk_rows = min(self.quantization_chunk_rows,
                             max(1, WEIGHT_CHUNK_ELEMENTS // in_features))
            for key, transpose in sources:
                for chunk in self._iter_oriented_rows(store, key, transpose=transpose,
                                                     chunk_rows=chunk_rows):
                    if input_equalization is not None:
                        chunk = equalize_weight_chunk(chunk, input_equalization)
                    quantized = quantize_weight_per_row(chunk, bits=bits)
                    rows = chunk.shape[0]
                    values[offset:offset + rows] = quantized.values
                    scales[offset:offset + rows] = quantized.scales
                    offset += rows
            if offset != out_features:
                raise TransformerEngineError("chunked weight import has incomplete output rows")
            return QuantizedWeight(values, scales, bits)

        from .compiled_cache import cache_lock

        with cache_lock(self.compiled_cache_dir):
            return self._quantize_sources_disk(
                store,
                stage,
                sources,
                out_features,
                in_features,
                bits,
                input_equalization,
            )

    def _quantize_sources_disk(
        self,
        store: SafeTensorStore,
        stage: StageSpec,
        sources: list[tuple[str, bool]],
        out_features: int,
        in_features: int,
        bits: int,
        input_equalization: np.ndarray | None,
    ) -> QuantizedWeight:
        cache_key = self._stage_cache_key(store, stage, sources)
        elements = out_features * in_features
        safe_stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", stage.id)
        root = self.compiled_cache_dir / cache_key[:2] / cache_key
        root.mkdir(parents=True, exist_ok=True)
        values_path = root / f"{safe_stage}.i8"
        scales_path = root / f"{safe_stage}.scales.f32"
        metadata_path = root / f"{safe_stage}.json"
        metadata = {
            "cache_key": cache_key,
            "shape": [out_features, in_features],
            "bits": bits,
            "sources": [key for key, _ in sources],
        }
        if input_equalization is not None:
            metadata["public_equalization_digest"] = self.public_equalization_digest
            metadata["input_equalization_digest"] = hashlib.sha256(
                input_equalization.tobytes()
            ).hexdigest()
        expected_bytes = elements

        def open_cached() -> QuantizedWeight | None:
            if not (
                metadata_path.exists()
                and values_path.exists()
                and scales_path.exists()
                and values_path.stat().st_size == expected_bytes
                and scales_path.stat().st_size == out_features * 4
            ):
                return None
            try:
                if json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
                    return None
            except Exception:
                return None
            values = np.memmap(
                values_path,
                dtype=np.int8,
                mode="r",
                shape=(out_features, in_features),
            )
            scales = np.memmap(
                scales_path,
                dtype="<f4",
                mode="r",
                shape=(out_features,),
            )
            return QuantizedWeight(values, scales, bits)

        cached = open_cached()
        if cached is not None:
            metadata_path.touch()
            return cached

        lock_path = root / f"{safe_stage}.compile.lock"
        with FileLock(str(lock_path)):
            # Another worker may have finished while this process waited.
            cached = open_cached()
            if cached is not None:
                metadata_path.touch()
                return cached

            nonce = f"{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
            temporary_values = root / f"{safe_stage}.{nonce}.i8.tmp"
            temporary_scales = root / f"{safe_stage}.{nonce}.scales.f32.tmp"
            values = np.memmap(
                temporary_values,
                dtype=np.int8,
                mode="w+",
                shape=(out_features, in_features),
            )
            scales = np.memmap(
                temporary_scales,
                dtype="<f4",
                mode="w+",
                shape=(out_features,),
            )
            try:
                qmax = signed_qmax(bits)
                output_offset = 0
                for key, transpose in sources:
                    for chunk in self._iter_oriented_rows(
                        store,
                        key,
                        transpose=transpose,
                        chunk_rows=min(self.quantization_chunk_rows,
                                       max(1, WEIGHT_CHUNK_ELEMENTS // in_features)),
                    ):
                        if input_equalization is not None:
                            chunk = equalize_weight_chunk(chunk, input_equalization)
                        rows = chunk.shape[0]
                        max_abs = np.max(np.abs(chunk), axis=1)
                        row_scales = np.where(max_abs > 0, max_abs / qmax, 1.0).astype(np.float32)
                        quantized = np.clip(
                            np.rint(chunk / row_scales[:, None]),
                            -qmax,
                            qmax,
                        ).astype(np.int8)
                        values[output_offset : output_offset + rows] = quantized
                        scales[output_offset : output_offset + rows] = row_scales
                        output_offset += rows
                if output_offset != out_features:
                    raise TransformerEngineError(
                        f"streaming quantizer wrote {output_offset} rows, expected {out_features}"
                    )
                values.flush()
                scales.flush()
                del values, scales
                temporary_values.replace(values_path)
                temporary_scales.replace(scales_path)
                metadata_tmp = root / f"{safe_stage}.{nonce}.json.tmp"
                metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                metadata_tmp.replace(metadata_path)
            finally:
                for temporary in (temporary_values, temporary_scales):
                    try:
                        temporary.unlink()
                    except FileNotFoundError:
                        pass

        cached = open_cached()
        if cached is None:  # pragma: no cover - atomic commit invariant
            raise TransformerEngineError(f"compiled stage cache is incomplete for {stage.id}")
        return cached

    def _load_stage(
        self, store: SafeTensorStore, stage: StageSpec, manifest: ModelManifest,
        *, retain_weight: bool = True, legacy: bool = False, mappings=None,
    ) -> StageRuntime:
        if not legacy:
            return self._load_stage_owned(store, stage, manifest, retain_weight=retain_weight)
        owned = {}
        mappings = {} if mappings is None else mappings
        try:
            return self._load_stage_owned(store, stage, manifest,
                retain_weight=retain_weight, owned=owned)
        except BaseException as exc:
            original_arrays = []
            try:
                weight = owned.get("quantized")
                if weight is not None:
                    for field in ("values", "scales"):
                        self._cleanup_attempt(exc, "original quantized array snapshot",
                            lambda: original_arrays.append(getattr(weight, field)))
                runtime = owned.get("runtime")
                if runtime is not None:
                    abandoned = LoadedTransformer(manifest, store, {}, {stage.id: runtime}, {}, {})
                    self._cleanup_attempt(exc, "partial stage retirement", partial(
                        self._retire_failed_load, abandoned, rollback=False,
                        primary=exc, mappings=mappings))
                self._cleanup_attempt(exc, "original quantized mappings", partial(
                    self._close_array_mappings, original_arrays,
                    mappings=mappings, primary=exc))
            finally:
                # Clear only our explicit tracking, never foreign traceback frames.
                owned.clear()
                original_arrays.clear()
                runtime = weight = abandoned = None
            raise

    def _load_stage_owned(
        self, store: SafeTensorStore, stage: StageSpec, manifest: ModelManifest,
        *, retain_weight: bool = True, owned=None,
    ) -> StageRuntime:
        sources = self._resolve_stage_sources(store, stage, manifest)
        resolved = [key for key, _ in sources]
        source_shapes = [self._oriented_shape(store, key, transpose) for key, transpose in sources]
        quantized = self._quantize_sources(store, stage, sources)
        if owned is not None:
            owned["quantized"] = quantized
        bias: np.ndarray | None = None
        semantic = manifest.metadata.get("stage_origin") == "semantic_schedule_v1"
        if semantic:
            if stage.bias_keys and len(stage.bias_keys) != len(sources):
                raise TransformerEngineError("semantic stage bias order disagrees with weights")
            declared_parts: list[np.ndarray] = []
            for index, ((resolved_key, _), shape) in enumerate(
                zip(sources, source_shapes, strict=True)
            ):
                declared = stage.bias_keys[index] if stage.bias_keys else ""
                inferred = resolved_key.removesuffix(".weight") + ".bias"
                if not declared and store.get_optional((inferred,), dtype=np.float32) is not None:
                    raise TransformerEngineError("semantic stage contains an undeclared bias")
                if declared:
                    try:
                        value = store.get(store.resolve(declared), dtype=np.float32)
                    except TensorStoreError as exc:
                        raise TransformerEngineError(
                            "semantic stage declared a missing bias"
                        ) from exc
                    if value is None:
                        raise TransformerEngineError("semantic stage declared a missing bias")
                    value = np.asarray(value, dtype=np.float32).reshape(-1)
                    if value.shape != (shape[0],):
                        raise TransformerEngineError("semantic stage bias has the wrong shape")
                    declared_parts.append(value)
                else:
                    declared_parts.append(np.zeros(shape[0], dtype=np.float32))
            if stage.bias_keys:
                bias = np.concatenate(declared_parts)
        else:
            bias = (
                store.get_optional(stage.bias_keys, dtype=np.float32) if stage.bias_keys else None
            )
        if bias is None and stage.id != "token_lookup" and not semantic:
            bias_parts: list[np.ndarray | None] = []
            any_bias = False
            for (resolved_key, _), shape in zip(sources, source_shapes, strict=True):
                candidate = resolved_key.removesuffix(".weight") + ".bias"
                item = store.get_optional((candidate,), dtype=np.float32)
                if item is not None:
                    item = np.asarray(item, dtype=np.float32).reshape(-1)
                    if item.shape != (shape[0],):
                        raise TransformerEngineError(
                            f"bias {candidate} has shape {item.shape}, expected {(shape[0],)}"
                        )
                    any_bias = True
                bias_parts.append(item)
            if any_bias:
                bias = np.concatenate(
                    [
                        np.zeros(shape[0], dtype=np.float32) if item is None else item
                        for item, shape in zip(bias_parts, source_shapes, strict=True)
                    ]
                )
        if bias is not None:
            bias = np.asarray(bias, dtype=np.float32).reshape(-1)
            if bias.shape != (stage.out_features,):
                raise TransformerEngineError(
                    f"stage {stage.id} bias has shape {bias.shape}, expected {(stage.out_features,)}"
                )
        store.drop(*resolved)
        if self.fixed_modulus is not None:
            modulus = self.fixed_modulus
        elif stage.op == "embedding" or stage.role == "token_lookup":
            modulus = choose_plain_modulus(
                1,
                weight_bits=stage.weight_bits or self.weight_bits,
                activation_bits=stage.activation_bits or self.activation_bits,
            )
        else:
            modulus = choose_plain_modulus(
                stage.in_features,
                weight_bits=stage.weight_bits or self.weight_bits,
                activation_bits=stage.activation_bits or self.activation_bits,
            )
        cache_entry = (Path(quantized.values.filename).parent
                       if isinstance(quantized.values, np.memmap) else None)
        paged = retain_weight and self.weight_storage == "paged"
        try:
            compiled = self.kernel.compile(quantized.values) if retain_weight and not paged else None
            if owned is not None:
                owned["compiled"] = compiled
            # Retire the Python weight allocation/mapping. Metadata, preparation and
            # GPU import share a read-only view whose base retains the Rust snapshot.
            if compiled is not None:
                quantized = QuantizedWeight(compiled.weight_view(), quantized.scales, quantized.bits)
            runtime = StageRuntime(
                spec=stage,
                quantized_weight=quantized,
                modulus=modulus,
                wire_bits=choose_wire_bits(modulus),
                source_keys=tuple(resolved),
                bias=bias,
                compiled_weight=compiled,
                compiled_cache_entry=cache_entry,
                input_equalization=self._stage_equalization(stage),
                equalization_profile_digest=(
                    self.public_equalization_digest
                    if stage.id not in {"token_lookup", "lm_head"}
                    else None
                ),
            )
            if owned is not None:
                owned["runtime"] = runtime
            if not retain_weight:
                runtime.release_weight()
            elif paged:
                from .paged import PagedGEMM
                import tempfile

                # Cache validation and exact bounds run before retiring the staging
                # array. Native import owns an authenticated private file snapshot.
                _ = runtime.output_residue_bits
                with tempfile.TemporaryDirectory(prefix="pllm-preparation-") as directory:
                    path = Path(directory) / "weight.i8"
                    with path.open("xb") as output:
                        for chunk in _weight_chunks(quantized.values):
                            output.write(memoryview(chunk))
                    runtime.compiled_weight = PagedGEMM._from_raw_executor(
                        path, runtime.weight_digest, quantized.values.shape, self.kernel._executor)
                runtime.quantized_weight = None
            return runtime
        except BaseException:
            if owned is not None:
                # Retire our frame's extra references; the legacy caller still
                # owns tracking and will attempt each resource's actual cleanup.
                compiled = runtime = quantized = bias = None
            raise

    @staticmethod
    def _default_weight_keys(stage: StageSpec) -> tuple[str, ...]:
        if stage.id == "embed_tokens":
            return ("model.embed_tokens.weight", "embed_tokens.weight")
        if stage.id == "lm_head":
            return ("lm_head.weight",)
        if stage.id.endswith("qkv_proj"):
            prefix = stage.id.removesuffix("qkv_proj")
            return (prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight")
        if stage.id.endswith("gate_up_proj"):
            prefix = stage.id.removesuffix("gate_up_proj")
            return (prefix + "gate_proj.weight", prefix + "up_proj.weight")
        return (stage.id + ".weight",)

    @staticmethod
    def _load_local_tensors(
        store: SafeTensorStore, *, required: dict[str, tuple[int, ...]] | None = None,
        legacy_geometry=None, legacy_presence=None,
    ) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        if legacy_geometry is not None:
            allowed = legacy_local_requirements(legacy_geometry)
            exact_keys = store.keys
            for key in legacy_presence:
                # contains()/resolve() alone deliberately permit suffixes. The
                # header census plus exact membership must precede either get.
                if key not in exact_keys or store.tensor_shape(key) != allowed[key]:
                    result.clear()
                    raise TransformerEngineError("legacy source norm header differs")
                value = store.get(key, dtype=np.float32)
                if value.shape != allowed[key] or not np.all(np.isfinite(value)):
                    result.clear()
                    value = None
                    raise TransformerEngineError("legacy source norm has invalid shape or values")
                result[key] = value
            return result
        if required is not None:
            for weight_id, expected_shape in required.items():
                try:
                    key = store.resolve(weight_id)
                    value = store.get(key, dtype=np.float32)
                except TensorStoreError as exc:
                    raise TransformerEngineError("semantic client tensor is missing") from exc
                if value.shape != expected_shape or not np.all(np.isfinite(value)):
                    raise TransformerEngineError(
                        "semantic client tensor has invalid shape or values"
                    )
                result[key] = value
            return result
        for key in store.keys:
            lower = key.lower()
            if lower.endswith("norm.weight") or lower.endswith("norm.scale"):
                result[key] = store.get(key, dtype=np.float32)
        return result

    @staticmethod
    def _legacy_header_inventory(store):
        """Read actual shard headers, not an index's claimed membership."""
        from safetensors import safe_open
        from .bundle_document import MAX_OBJECTS
        if len(store._locations) > MAX_OBJECTS:
            raise ValueError("legacy source header inventory exceeds object bound")
        inventory = {}
        paths = {location.path for location in store._locations.values()}
        for path in paths:
            with safe_open(path, framework="np") as handle:
                for key in handle.keys():
                    if key in inventory:
                        raise ValueError("duplicate legacy source tensor header identity")
                    if len(inventory) >= MAX_OBJECTS:
                        raise ValueError("legacy source header inventory exceeds object bound")
                    inventory[key] = tuple(handle.get_slice(key).get_shape())
        return inventory

    @staticmethod
    def _load_tokenizer_descriptor(
        source: Path, manifest: ModelManifest, config: dict[str, Any]
    ) -> dict[str, Any]:
        custom = source / "pllm_tokenizer.json"
        if custom.exists():
            value = json.loads(custom.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or "type" not in value:
                raise TransformerEngineError("invalid pllm_tokenizer.json")
            return value

        tokenizer_config: dict[str, Any] = {}
        tokenizer_config_path = source / "tokenizer_config.json"
        if tokenizer_config_path.exists():
            try:
                tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise TransformerEngineError("invalid tokenizer_config.json") from exc
        eos_value = config.get("eos_token_id", 1)
        if isinstance(eos_value, list):
            eos_value = eos_value[0] if eos_value else 1
        bos_value = config.get("bos_token_id", 2)
        common = {
            "vocab_size": manifest.vocab_size,
            "bos_token_id": int(2 if bos_value is None else bos_value),
            "eos_token_id": int(1 if eos_value is None else eos_value),
            "chat_template": tokenizer_config.get("chat_template") or manifest.chat_template,
            "bos_token": tokenizer_config.get("bos_token", ""),
            "eos_token": tokenizer_config.get("eos_token", ""),
            "add_bos_token": bool(tokenizer_config.get("add_bos_token", True)),
        }
        if config.get("pllm_test_tokenizer") == "byte":
            return {"type": "byte", **common}
        sentencepiece = source / "tokenizer.model"
        if sentencepiece.exists():
            return {"type": "sentencepiece", "model": sentencepiece.read_bytes(), **common}
        tokenizer_json = source / "tokenizer.json"
        if tokenizer_json.exists():
            return {"type": "tokenizer_json", "model": tokenizer_json.read_bytes(), **common}
        raise TransformerEngineError(
            "private runtime client requires tokenizer.model, tokenizer.json, or pllm_tokenizer.json"
        )

    async def execute_stage(
        self, model_id: str, stage: StageSpec, payloads: list[bytes]
    ) -> list[bytes]:
        from .planned_client import (
            _WorkerOutcome, _capture_async, _capture_worker,
            _owned_thread as accepted_owned_thread, _resolve_owned, _settle_owned,
        )

        model = self._model(model_id)
        runtime = self._runtime(model_id, stage.id)
        requests = [MaskedStageRequest.unpack(payload) for payload in payloads]
        if not requests:
            return []
        profiles = {
            (request.ring or "prime", request.modulus, request.wire_bits) for request in requests
        }
        if len(profiles) != 1:
            raise TransformerEngineError("masked stage arithmetic profile mismatch")
        ring, modulus, wire_bits = profiles.pop()
        prime_profile = (
            ring == "prime" and modulus == runtime.modulus and wire_bits == runtime.wire_bits
        )
        wrapping_profile = ring in {"u16", "u24", "u32"} and (modulus, wire_bits) == (
            1 << wire_bits,
            wire_bits,
        )
        if not prime_profile and not wrapping_profile:
            raise TransformerEngineError("masked stage arithmetic profile mismatch")
        if wrapping_profile and runtime.signed_output_bound >= 1 << (wire_bits - 1):
            raise TransformerEngineError("stage signed output exceeds wrapping ring range")
        for request in requests:
            if request.model != model_id or request.stage != stage.id:
                raise TransformerEngineError("masked stage request route mismatch")
            if (
                request.masked_input.ndim != 2
                or request.masked_input.shape[1] != runtime.spec.in_features
            ):
                raise TransformerEngineError("masked stage input width mismatch")
            if request.body_fingerprint and request.body_fingerprint != model.manifest.metadata.get(
                "body_fingerprint"
            ):
                raise TransformerEngineError("masked stage model fingerprint mismatch")
            if request.weight_digest and request.weight_digest != runtime.weight_digest:
                raise TransformerEngineError("masked stage weight commitment mismatch")
            if request.weight_bits and request.weight_bits != runtime.spec.weight_bits:
                raise TransformerEngineError("masked stage weight quantization mismatch")
            if request.activation_bits and request.activation_bits != runtime.spec.activation_bits:
                raise TransformerEngineError("masked stage activation quantization mismatch")
            if request.session_id and (
                request.out_features != runtime.spec.out_features
                or SeededRingProfile(
                    request.signed_output_bound,
                    request.ring or "prime",  # type: ignore[arg-type]
                    request.modulus,
                    request.wire_bits,
                )
                != runtime.seeded_profile
            ):
                raise TransformerEngineError("masked stage seeded profile mismatch")

        row_counts = [request.masked_input.shape[0] for request in requests]
        combined = np.array(
            requests[0].masked_input
            if len(requests) == 1
            else np.concatenate([r.masked_input for r in requests], axis=0),
            dtype=np.uint32,
            order="C", copy=True,
        )
        started = time.perf_counter_ns()

        def execute_owned():
            output = None
            outcome = _WorkerOutcome()
            cleanup = []
            try:
                matrix = self._public_stage_matrix(model_id, runtime, combined.shape[0])
                output = (matrix.wrap32(combined) if ring == "u32" else
                          matrix.modular(combined, modulus if wrapping_profile else runtime.modulus))
                elapsed = time.perf_counter_ns() - started
                results: list[bytes] = []
                offset = 0
                for request, count in zip(requests, row_counts):
                    chunk = output[offset:offset + count]
                    offset += count
                    results.append(MaskedStageResponse(
                        correlation_id=request.correlation_id, masked_output=chunk,
                        modulus=modulus, wire_bits=wire_bits,
                        server_ns=int(elapsed * count / max(1, combined.shape[0])),
                        stage_id=stage.id,
                        ring=cast(RingKind, ring if wrapping_profile else "prime"),
                    ).pack())
                outcome = _WorkerOutcome(value=(results, elapsed))
            except BaseException as error:
                outcome = _WorkerOutcome(error=error)
            finally:
                # Only this physical worker touches inputs/output during native
                # execution. Independent cleanup follows native return/raise.
                # Native kernels can return immutable bytes-backed masked
                # residues, just like the packed response. Wipe mutable scratch.
                if output is not None and output.flags.writeable:
                    cleanup.append(_capture_worker(output.fill, 0))
            return _resolve_owned(_settle_owned(outcome, secondary=cleanup))

        # Helper distinguishes caller cancellation from worker CancelledError,
        # drains actual published driver exit, and retains full failure ledger.
        delivered = await _capture_async(accepted_owned_thread(execute_owned, cancel=lambda: None))
        cleanup = _capture_worker(combined.fill, 0)
        results, elapsed = _resolve_owned(_settle_owned(delivered, secondary=(cleanup,)))
        runtime.calls += len(requests)
        runtime.rows += int(combined.shape[0])
        runtime.server_ns += elapsed
        return results

    def validate_seeded_preparation(self, request: PreparationRequest) -> None:
        model = self._model(request.model)
        runtime = self._runtime(request.model, request.stage_id)
        if request.body_fingerprint != model.manifest.metadata.get("body_fingerprint"):
            raise TransformerEngineError("preparation model body fingerprint mismatch")
        if request.weight_digest != runtime.weight_digest:
            raise TransformerEngineError("preparation stage weight commitment mismatch")
        if request.in_features != runtime.spec.in_features:
            raise TransformerEngineError("preparation stage input width mismatch")
        if request.out_features != runtime.spec.out_features:
            raise TransformerEngineError("preparation stage output width mismatch")
        if (
            request.weight_bits != runtime.spec.weight_bits
            or request.activation_bits != runtime.spec.activation_bits
        ):
            raise TransformerEngineError("preparation stage quantization mismatch")
        if request.profile != runtime.seeded_profile:
            raise TransformerEngineError("preparation stage ring profile mismatch")
        if self.prepared_output_encoding == "row_residues" and request.rows * request.out_features > 4_000_000:
            raise TransformerEngineError("prepared residue frame exceeds bounded codec capacity")

    async def prepare_seeded_stage(self, request: PreparationRequest) -> CorrectionPush:
        self.validate_seeded_preparation(request)
        runtime = self._runtime(request.model, request.stage_id)
        mask = expand_preparation_mask(request)
        output_mask = expand_output_mask(request)
        started = time.perf_counter_ns()
        matrix = self._public_stage_matrix(request.model, runtime, request.rows)
        def multiply():
            from .paged import PagedGEMM

            apply = matrix.wrap32 if request.ring == "u32" else lambda x: matrix.modular(x, request.modulus)
            use_digit = (self.preparation_kernel == "digit8"
                         and self.preparation_min_rows <= request.rows <= 4096
                         and min(matrix.shape) >= 32
                         and request.rows * max(matrix.shape) <= 4 << 20)
            if use_digit:
                return matrix.digit8(mask, request.wire_bits)
            if not isinstance(matrix, PagedGEMM):
                return apply(mask)
            width = max(1, (4 << 20) // max(matrix.shape))
            result = np.empty((request.rows, request.out_features), dtype=np.uint32)
            for start in range(0, request.rows, width):
                result[start:start + width] = apply(mask[start:start + width])
            return result

        transformed = await asyncio.to_thread(multiply)
        # The validated seeded profile is a power-of-two ring of at most 32 bits.
        # Unsigned subtraction wraps exactly; narrowing keeps the same residue
        # without retaining two widened inputs and an int64 remainder tensor.
        correction = np.subtract(transformed, output_mask, dtype=np.uint32)
        if request.wire_bits < 32:
            np.bitwise_and(correction, np.uint32(request.modulus - 1), out=correction)
        elapsed = time.perf_counter_ns() - started
        runtime.calls += 1
        runtime.rows += request.rows
        runtime.server_ns += elapsed
        return CorrectionPush(
            attempt_id=request.attempt_id,
            session_id=request.session_id,
            model=request.model,
            body_fingerprint=request.body_fingerprint,
            server_ns=elapsed,
            stage_id=request.stage_id,
            weight_digest=request.weight_digest,
            rows=request.rows,
            in_features=request.in_features,
            out_features=request.out_features,
            weight_bits=request.weight_bits,
            activation_bits=request.activation_bits,
            signed_output_bound=request.signed_output_bound,
            ring=request.ring,
            modulus=request.modulus,
            wire_bits=request.wire_bits,
            correction=correction,
            output_residue_bits=self.prepared_output_widths(request.model, request.stage_id),
        )

    def prepared_output_widths(self, model_id: str, stage_id: str) -> bytes | None:
        return (self._runtime(model_id, stage_id).output_residue_bits
                if self.prepared_output_encoding == "row_residues" else None)

    async def stage_metadata(self, model_id: str, stage_id: str) -> StageMetadata:
        return self._runtime(model_id, stage_id).metadata

    def seeded_profile(self, model_id: str, stage_id: str) -> SeededRingProfile:
        return self._runtime(model_id, stage_id).seeded_profile

    def prepare_freivalds(self, authorization, request, policy):
        runtime = self._runtime(request.model, request.stage_id)
        if runtime.weight.values.dtype != np.int8 or not runtime.weight.values.flags.c_contiguous:
            raise TransformerEngineError("Freivalds weights must be contiguous int8")
        return _native.prepare_freivalds(
            runtime.weight.values.tobytes(order="C"),
            runtime.spec.out_features,
            runtime.spec.in_features,
            request.rows,
            request.seed,
            freivalds_binding(authorization, request),
            freivalds_material_id(authorization, request),
            signed_qmax(runtime.spec.activation_bits),
            runtime.signed_output_bound,
            policy,
        )

    def _client_owns_stage(self, stage: StageSpec) -> bool:
        return client_owns_linear(
            stage,
            client_prefix_layers=self.client_prefix_layers,
            client_linear_roles=self.client_linear_roles,
            client_linear_layer_roles=self.client_linear_layer_roles,
        )

    def seeded_stage_ids(self, model_id: str) -> tuple[str, ...]:
        model = self._model(model_id)
        return tuple(
            stage_id
            for stage_id, runtime in model.stages.items()
            if self._provider_owns_stage(runtime.spec)
        )

    def _provider_owns_stage(self, stage: StageSpec) -> bool:
        return provider_owns_linear(stage, remote_output_head=self.remote_output_head,
            client_prefix_layers=self.client_prefix_layers, client_linear_roles=self.client_linear_roles,
            client_linear_layer_roles=self.client_linear_layer_roles)

    def validate_seeded_correction(self, correction: CorrectionPush) -> None:
        model = self._model(correction.model)
        runtime = self._runtime(correction.model, correction.stage_id)
        if (
            correction.body_fingerprint != model.manifest.metadata.get("body_fingerprint")
            or correction.weight_digest != runtime.weight_digest
            or correction.in_features != runtime.spec.in_features
            or correction.out_features != runtime.spec.out_features
            or correction.weight_bits != runtime.spec.weight_bits
            or correction.activation_bits != runtime.spec.activation_bits
            or correction.profile != runtime.seeded_profile
            or correction.output_residue_bits != self.prepared_output_widths(correction.model, correction.stage_id)
        ):
            raise TransformerEngineError("correction stage metadata mismatch")

    def validate_seeded_activation(self, request: MaskedStageRequest) -> None:
        model = self._model(request.model)
        runtime = self._runtime(request.model, request.stage_id)
        if (
            request.body_fingerprint != model.manifest.metadata.get("body_fingerprint")
            or request.weight_digest != runtime.weight_digest
            or request.masked_input.shape[-1] != runtime.spec.in_features
            or request.out_features != runtime.spec.out_features
            or request.weight_bits != runtime.spec.weight_bits
            or request.activation_bits != runtime.spec.activation_bits
            or SeededRingProfile(
                request.signed_output_bound,
                request.ring or "prime",  # type: ignore[arg-type]
                request.modulus,
                request.wire_bits,
            )
            != runtime.seeded_profile
        ):
            raise TransformerEngineError("prepared activation stage metadata mismatch")

    def seeded_session_authorization(
        self,
        model_id: str,
        session_id: str,
        max_attempts: int,
        *, rows: int | None = None, stage_rows: tuple[int, ...] = (),
    ) -> SessionAuthorization:
        model = self._model(model_id)
        remote = [
            runtime
            for stage_id, runtime in model.stages.items()
            if stage_id != "token_lookup"
            and (stage_id != "lm_head" or self.remote_output_head)
            and not self._client_owns_stage(runtime.spec)
        ]
        weight_bits = {runtime.spec.weight_bits for runtime in remote}
        activation_bits = {runtime.spec.activation_bits for runtime in remote}
        if len(weight_bits) != 1 or len(activation_bits) != 1:
            raise TransformerEngineError("seeded stages require uniform quantization")
        return SessionAuthorization(
            session_id=session_id,
            model=model_id,
            body_fingerprint=str(model.manifest.metadata["body_fingerprint"]),
            stage_commitment=str(model.manifest.metadata["seeded_stage_commitment"]),
            weight_bits=next(iter(weight_bits)),
            activation_bits=next(iter(activation_bits)),
            max_attempts=max_attempts,
            rows=max_attempts // len(self.seeded_stage_ids(model_id)) if rows is None else rows,
            stage_ids=self.seeded_stage_ids(model_id),
            verification_component=self.verification_component,
            verification_target_failure_bits=self.verification_target_failure_bits,
            stage_rows=stage_rows,
        )

    def validate_seeded_session_authorization(
        self,
        authorization: SessionAuthorization,
    ) -> None:
        authorization._validate()
        model = self._model(authorization.model)
        max_budget = max(1, len(model.manifest.stages)) * (
            max(1, model.manifest.context_length) + 1
        )
        if authorization.max_attempts > max_budget:
            raise TransformerEngineError("session authorization attempt budget exceeds model limit")
        expected = self.seeded_session_authorization(
            authorization.model,
            authorization.session_id,
            authorization.max_attempts,
            rows=authorization.rows, stage_rows=authorization.stage_rows,
        )
        if authorization != expected:
            raise TransformerEngineError("session authorization model commitment mismatch")

    async def client_bundle_bytes(self, model_id: str) -> bytes:
        return self.client_bundle(model_id)

    def create_local_correlations(
        self,
        model_id: str,
        stage_id: str,
        count: int,
        *,
        ring: str | None = None,
        rows: int | None = None,
        seed: int | None = None,
    ) -> list[StageCorrelation]:
        runtime = self._runtime(model_id, stage_id)
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        lock = threading.Lock() if seed is not None else self._rng_lock
        output: list[StageCorrelation] = []
        with lock:
            for _ in range(int(count)):
                mask = rng.integers(
                    0, runtime.modulus, size=runtime.spec.in_features, dtype=np.uint32
                )
                transformed = runtime.compiled_weight.modular(
                    mask[None, :],
                    runtime.modulus,
                )[0]
                output.append(
                    StageCorrelation(
                        id=secrets.token_hex(12),
                        stage_id=stage_id,
                        mask=mask,
                        transformed_mask=transformed,
                        modulus=runtime.modulus,
                        ring="prime",
                    )
                )
        return output

    def register_bfv_context(self, model_id: str, context_id: str, public_context: bytes) -> None:
        model = self._model(model_id)
        tiled_modulus = tiled_context_modulus(public_context)
        if tiled_modulus is None:
            # Validate immediately and retain public bytes for lazy per-stage registration.
            first = next(iter(model.stages.values()))
            validator = BFVCorrelationServer(first.weight.values[:1], pydeps_path=self.tenseal_path)
            validator.register_context(context_id, public_context)
        else:
            if not any(stage.modulus == tiled_modulus for stage in model.stages.values()):
                raise TransformerEngineError("tiled BFV context modulus is not used by this model")
            try:
                TiledBFVServer(public_context, np.zeros((1, 1), dtype=np.int8))
            except TiledBFVError as exc:
                raise TransformerEngineError("invalid tiled BFV public context") from exc
        with model.bfv_lock:
            model.bfv_contexts[context_id] = public_context
            for key in tuple(model.bfv_servers):
                if key[1] == context_id:
                    del model.bfv_servers[key]

    def evaluate_bfv_correlation(
        self,
        model_id: str,
        stage_id: str,
        context_id: str,
        encrypted_mask: bytes,
    ) -> bytes:
        model = self._model(model_id)
        runtime = self._runtime(model_id, stage_id)
        with model.bfv_lock:
            public = model.bfv_contexts.get(context_id)
            if public is None:
                raise TransformerEngineError("unknown BFV context")
            tiled_modulus = tiled_context_modulus(public)
            if tiled_modulus is not None and tiled_modulus != runtime.modulus:
                raise TransformerEngineError("tiled BFV context modulus does not match stage")
            key = (stage_id, context_id)
            server = model.bfv_servers.get(key)
            if server is None:
                if tiled_context_modulus(public) is not None:
                    server = TiledBFVServer(
                        public, runtime.weight.values, threads=self.kernel.threads
                    )
                else:
                    server = BFVCorrelationServer(
                        runtime.weight.values, pydeps_path=self.tenseal_path
                    )
                    server.register_context(context_id, public)
                model.bfv_servers[key] = server
        if isinstance(server, TiledBFVServer):
            return server.evaluate_many([encrypted_mask])[0]
        raw = server.evaluate(context_id, encrypted_mask)
        value = msgpack.unpackb(raw, raw=False)
        return msgpack.packb(
            {
                "v": 1,
                "stage_id": stage_id,
                "out_features": runtime.spec.out_features,
                "ciphertexts": value["ciphertexts"],
            },
            use_bin_type=True,
        )

    def evaluate_bfv_correlations(
        self,
        model_id: str,
        stage_id: str,
        context_id: str,
        encrypted_masks: list[bytes],
        *,
        cancel_event: threading.Event | None = None,
    ) -> list[bytes]:
        if not encrypted_masks:
            return []
        model = self._model(model_id)
        runtime = self._runtime(model_id, stage_id)
        with model.bfv_lock:
            public = model.bfv_contexts.get(context_id)
            if public is None:
                raise TransformerEngineError("unknown BFV context")
            tiled_modulus = tiled_context_modulus(public)
            if tiled_modulus is not None and tiled_modulus != runtime.modulus:
                raise TransformerEngineError("tiled BFV context modulus does not match stage")
            key = (stage_id, context_id)
            server = model.bfv_servers.get(key)
            if server is None and tiled_context_modulus(public) is not None:
                server = TiledBFVServer(public, runtime.weight.values, threads=self.kernel.threads)
                model.bfv_servers[key] = server
        if isinstance(server, TiledBFVServer):
            return server.evaluate_many(encrypted_masks, cancel_event=cancel_event)
        results = []
        for payload in encrypted_masks:
            if cancel_event is not None and cancel_event.is_set():
                raise TransformerEngineError("BFV evaluation cancelled")
            results.append(self.evaluate_bfv_correlation(model_id, stage_id, context_id, payload))
        return results

    @staticmethod
    def _bundle_runtime_config(model: LoadedTransformer) -> dict[str, Any]:
        if CONTRACT_FIELD in model.config:
            legacy_bundle_record_counts({"stages": model.manifest.stages}, model.local_tensors,
                stages=model.stages, weights=model.stages)
        config = dict(model.config)
        if model.manifest.metadata.get("stage_origin") == "semantic_schedule_v1":
            _populate_semantic_runtime_geometry(
                config, config.get("semantic_source_config"), model.manifest,
            )
        norm_offset = float(config.get("norm_offset", 0.0))
        block_style = str(config.get("block_style", "llama"))
        config.update(
            {
                "rms_norm_centered": bool(norm_offset),
                "norm_offset": norm_offset,
                "embedding_multiplier": float(config.get("embedding_multiplier", 1.0)),
                "block_style": block_style,
                "model_family": config.get("model_family", "llama-compatible"),
                "qk_norm": block_style == "gemma4"
                or any(
                    key.endswith(("q_norm.weight", "k_norm.weight")) for key in model.local_tensors
                ),
                "v_norm": block_style == "gemma4",
                "prime_modulus": max(runtime.modulus for runtime in model.stages.values()),
                "plain_moduli": sorted({runtime.modulus for runtime in model.stages.values()}),
                "attention_scaling": config.get("attention_scaling"),
            }
        )
        if CONTRACT_FIELD in config:
            from .bundle_document import bounded_metadata
            bounded_metadata(config, json_mode=True)
            geometry = legacy_source_geometry(config[CONTRACT_FIELD]["source"])
            if geometry is None:
                raise TransformerEngineError("legacy source contract identity is not eligible")
            try:
                validate_legacy_runtime(config, geometry)
            except ValueError as exc:
                raise TransformerEngineError(str(exc)) from exc
        model.manifest.metadata["runtime_config_digest"] = hashlib.sha256(
            json.dumps(
                config,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        return config

    def client_bundle_artifacts(self, model_id: str):
        """Export reusable public prepared tensors with the original raw commitment."""
        from .bundle_artifacts import ArtifactError, export_bundle

        model = self._model(model_id)
        if model.manifest.metadata.get("privacy_mode") != "public":
            raise ArtifactError("artifacts require public prepared weights")
        return export_bundle(self.client_bundle_document(model_id)
                             if type(self) is MaskedTransformerEngine else self.client_bundle(model_id))

    def client_bundle(
        self, model_id: str, *, include_local_weights: bool = True,
        placement: str = "prepared", output_encoding: str | None = None,
    ) -> bytes:
        return self.client_bundle_document(model_id, include_local_weights=include_local_weights,
            placement=placement, output_encoding=output_encoding).to_bytes()

    def client_bundle_document(
        self,
        model_id: str,
        *,
        include_local_weights: bool = True,
        placement: str = "prepared",
        output_encoding: str | None = None,
    ):
        from .bundle_document import BundleDocument
        if output_encoding is None:
            output_encoding = self.prepared_output_encoding if placement == "prepared" else "raw"
        if output_encoding not in {"raw", "row_residues"} or (output_encoding != "raw" and placement not in {"offset", "prepared"}):
            raise TransformerEngineError("row-residue bundles require prepared or offset placement")
        if placement not in {"prepared", "client", "offset"}:
            raise TransformerEngineError("unknown compiled client-bundle placement")
        if placement == "client" and not include_local_weights:
            raise TransformerEngineError("client-owned execution requires local token boundaries")
        if placement != "prepared" and self.verification_component != "none":
            raise TransformerEngineError("non-prepared execution cannot claim remote verification")
        if self.remote_output_head and (placement != "prepared" or not include_local_weights):
            raise TransformerEngineError("remote output head requires prepared client token lookup")
        if self.private_boundary and (placement != "prepared" or not include_local_weights):
            raise TransformerEngineError("private boundary requires its prepared thin bundle")
        if (self.client_prefix_layers or self.client_linear_roles or self.client_linear_layer_roles) and (
            placement != "prepared" or not include_local_weights
        ):
            raise TransformerEngineError("client-owned prefix requires prepared client weights")
        model = self._model(model_id)
        if CONTRACT_FIELD in model.config:
            # Admission precedes retaining descriptor/weight/tensor collections.
            from .client_tensor_contract import legacy_presence_requirements
            try:
                legacy_bundle_record_counts({"stages": model.manifest.stages}, model.local_tensors,
                    stages=model.stages, weights=model.stages)
                geometry = legacy_source_geometry(model.config[CONTRACT_FIELD]["source"])
                if geometry is None:
                    raise ValueError("legacy source contract identity is not eligible")
                presence = legacy_presence_requirements(model.config, geometry, model.local_tensors)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise TransformerEngineError(str(exc)) from exc
        local_stage_ids = (
            ({"token_lookup"} if self.remote_output_head else {"token_lookup", "lm_head"})
            if include_local_weights
            else set()
        )
        if self.private_boundary:
            local_stage_ids.clear()
        if self.client_prefix_layers or self.client_linear_roles or self.client_linear_layer_roles:
            local_stage_ids.update(
                sid
                for sid, runtime in model.stages.items()
                if self._client_owns_stage(runtime.spec)
            )
        stage_descriptors = {
            sid: runtime.public_descriptor(
                include_weight=False,
                include_seeded_profile=include_local_weights and sid not in local_stage_ids,
            )
            for sid, runtime in model.stages.items()
        }
        if output_encoding == "row_residues":
            for sid, runtime in model.stages.items():
                if sid not in local_stage_ids and not (
                    self.private_boundary and sid in {"token_lookup", "lm_head"}
                ):
                    stage_descriptors[sid]["output_residue_bits"] = runtime.output_residue_bits
        client_weights: dict[str, dict[str, Any]] = {}

        def add_client_weight(weight_id: str, weight: QuantizedWeight) -> None:
            client_weights[weight_id] = {
                "dtype": "i1",
                "shape": list(weight.values.shape),
                "data": memoryview(weight.values).cast("B"),
                "scales": weight.scales.astype("<f4", copy=False).tobytes(),
            }

        if include_local_weights and not self.private_boundary:
            token_lookup = model.stages["token_lookup"]
            lm_head = model.stages["lm_head"]
            tied = (
                model.manifest.tied_embeddings
                and token_lookup.source_keys
                and lm_head.source_keys
                and token_lookup.source_keys[0] == lm_head.source_keys[0]
            )
            if tied:
                if self.remote_output_head:
                    raise TransformerEngineError("tied token/head table cannot be remote-only")
                add_client_weight("tied_embeddings", lm_head.weight)
                stage_descriptors["lm_head"]["client_weight"] = {
                    "ref": "tied_embeddings",
                    "layout": "linear",
                }
                stage_descriptors["token_lookup"]["client_weight"] = {
                    "ref": "tied_embeddings",
                    "layout": "embedding",
                }
                auxiliary_width = token_lookup.spec.out_features - lm_head.spec.in_features
                if auxiliary_width:
                    auxiliary = QuantizedWeight(
                        np.ascontiguousarray(token_lookup.weight.values[-auxiliary_width:]),
                        np.ascontiguousarray(token_lookup.weight.scales[-auxiliary_width:]),
                        token_lookup.weight.bits,
                    )
                    add_client_weight("token_lookup_aux", auxiliary)
                    stage_descriptors["token_lookup"]["client_aux_weight"] = {
                        "ref": "token_lookup_aux"
                    }
            else:
                boundaries = (("token_lookup", token_lookup), ("lm_head", lm_head))
                for stage_id, runtime in boundaries:
                    if stage_id == "lm_head" and self.remote_output_head:
                        continue
                    add_client_weight(stage_id, runtime.weight)
                    stage_descriptors[stage_id]["client_weight"] = {
                        "ref": stage_id,
                        "layout": (
                            "transposed_embedding" if stage_id == "token_lookup" else "linear"
                        ),
                    }
            for stage_id in sorted(local_stage_ids - {"token_lookup", "lm_head"}):
                runtime = model.stages[stage_id]
                add_client_weight(stage_id, runtime.weight)
                stage_descriptors[stage_id]["client_weight"] = {
                    "ref": stage_id,
                    "layout": "linear",
                }
        tensors = {
            key: {
                "shape": list(value.shape),
                "dtype": "f4",
                "data": value.astype("<f4", copy=False).tobytes(),
            }
            for key, value in model.local_tensors.items()
        }
        config = self._bundle_runtime_config(model)
        manifest = model.manifest.to_dict()
        if output_encoding == "row_residues":
            from .residue_codec import row_layout_digest

            manifest["metadata"] = {**manifest["metadata"], f"{placement}_residue_layout_digest": row_layout_digest([
                (sid, row["weight_digest"], row["in_features"], row["out_features"],
                 row["activation_bits"], row["output_residue_bits"].hex())
                for sid, row in stage_descriptors.items() if "output_residue_bits" in row
            ], namespace=placement)}
            if placement == "prepared":
                from .residue_codec import encode_layout
                for row in stage_descriptors.values():
                    if "output_residue_bits" in row:
                        row["output_residue_bits"] = encode_layout(row["output_residue_bits"])
        protocols = {
            "prepared": f"masked_w{self.weight_bits}a{self.activation_bits}",
            "client": f"local_clear_w{self.weight_bits}a{self.activation_bits}",
            "offset": f"two_online_offset_w{self.weight_bits}a{self.activation_bits}",
        }
        runtimes = {
            "prepared": "masked_transformer_v1",
            "client": "compiled_client_local_v1",
            "offset": "compiled_offset_v1",
        }
        bundle_runtimes = {
            "prepared": "masked_transformer",
            "client": "client_local_transformer",
            "offset": "two_online_offset_transformer",
        }
        privacy_protocol = protocols[placement]
        if placement != "prepared":
            manifest["metadata"] = {
                **manifest["metadata"],
                "client_runtime": runtimes[placement],
                "privacy_mode": "client_only" if placement == "client" else "offset_public",
                "privacy_protocol": privacy_protocol,
            }
        if placement != "prepared" or output_encoding != "raw":
            fingerprint_payload = {
                key: value
                for key, value in manifest.items()
                if key not in {"fingerprint", "created_at"}
            }
            manifest["fingerprint"] = hashlib.sha256(
                json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        document = {
                "v": 2,
                "runtime": bundle_runtimes[placement],
                "model": model_id,
                "manifest": manifest,
                "config": config,
                "tokenizer": model.tokenizer,
                "stages": stage_descriptors,
                "local_tensors": tensors,
                "client_weights": client_weights,
                "privacy": {
                    "mode": "offset_public" if placement == "offset" else "public",
                    "protocol": privacy_protocol,
                    "online_fhe": False,
                    "preprocessed": placement == "prepared",
                    "model_weight_correlations_disclosed": True,
                    "dense_weights_in_bundle": bool(local_stage_ids),
                    "local_quantized_stages": sorted(local_stage_ids),
                    "tied_embedding_quantization": (
                        "per_token_row_v1" if model.manifest.tied_embeddings else None
                    ),
                    "token_ids_remote": False,
                    "plaintext_activations_remote": False,
                    "plaintext_logits_remote": False,
                    "client_intermediate_activations": True,
                    "model_privacy_threat_model": "public_weights",
                    "body_fingerprint": model.manifest.metadata["body_fingerprint"],
                    "stage_commitment": model.manifest.metadata["seeded_stage_commitment"],
                    "weight_bits": self.weight_bits,
                    "activation_bits": self.activation_bits,
                    "verification_component": self.verification_component,
                    "verification_target_failure_bits": self.verification_target_failure_bits,
                    **({"prepared_output_encoding": output_encoding}
                       if placement == "prepared" and output_encoding != "raw" else {}),
                    **({"remote_output_head": True} if self.remote_output_head else {}),
                    **({"private_boundary": self.private_boundary_bundle(model_id)}
                       if self.private_boundary else {}),
                    **(
                        {"client_prefix_layers": self.client_prefix_layers}
                        if self.client_prefix_layers
                        else {}
                    ),
                    **(
                        {"client_linear_roles": list(self.client_linear_roles)}
                        if self.client_linear_roles
                        else {}
                    ),
                    **({"client_linear_layer_roles": [list(pair) for pair in self.client_linear_layer_roles]}
                       if self.client_linear_layer_roles else {}),
                    **(
                        {"public_equalization_digest": self.public_equalization_digest}
                        if self.public_equalization_digest is not None
                        else {}
                    ),
                },
            }
        if CONTRACT_FIELD in config:
            from .bundle_document import bounded_metadata
            from .client_tensor_contract import validate_legacy_bundle_contract
            try:
                bounded_metadata(document)
                validate_legacy_bundle_contract(config, manifest, tensors,
                    stages=stage_descriptors, weights=client_weights)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise TransformerEngineError(str(exc)) from exc
        return BundleDocument(document)

    def private_boundary_bundle(self, model_id: str) -> dict[str, Any]:
        """Commit the original tied table without serializing a second weight owner."""
        from pllm import _native

        model = self._model(model_id)
        if model.private_boundary is not None:
            return dict(model.private_boundary)
        token = model.stages["token_lookup"]
        head = model.stages["lm_head"]
        if (not self.private_boundary or not model.manifest.tied_embeddings
                or not token.source_keys or token.source_keys != head.source_keys
                or token.spec.out_features != head.spec.in_features
                or token.spec.in_features != head.spec.out_features
                or head.weight.values.dtype != np.int8 or head.weight.values.ndim != 2
                or head.bias is not None):
            raise TransformerEngineError("private boundary requires one tied bias-free table")
        scales = head.weight.scales.astype("<f4", copy=False).tobytes()
        if head.compiled_weight is None or head.compiled_weight._matrix is None:
            raise TransformerEngineError("private boundary requires an immutable native head")
        lookup = _native.PrivatePageServer.from_matrix(head.compiled_weight._matrix, scales, 0)
        lookup_digest, records, record_bytes = lookup.descriptor()
        del lookup
        model.private_boundary = {"schema": "pllm.private_boundary_bundle.v1",
                "lookup": {"digest": bytes(lookup_digest).hex(), "records": records,
                           "record_bytes": record_bytes},
                "head_stage": "lm_head", "head_weight_digest": head.weight_digest,
                "head_scales_digest": hashlib.sha256(scales).hexdigest()}
        return dict(model.private_boundary)

    def metrics(self) -> dict[str, Any]:
        return {
            model_id: {
                "stages": {
                    stage_id: {
                        "calls": runtime.calls,
                        "rows": runtime.rows,
                        "server_ms": runtime.server_ns / 1e6,
                        "rows_per_second": (
                            runtime.rows / (runtime.server_ns / 1e9) if runtime.server_ns else None
                        ),
                    }
                    for stage_id, runtime in model.stages.items()
                }
            }
            for model_id, model in self.models.items()
        }

    def stats(self) -> dict[str, Any]:
        metrics = self.metrics()
        return {
            "execute_calls": sum(
                s["calls"] for m in metrics.values() for s in m["stages"].values()
            ),
            "execute_items": sum(s["rows"] for m in metrics.values() for s in m["stages"].values()),
            "models": metrics,
        }

    def _model(self, model_id: str) -> LoadedTransformer:
        model = self.models.get(model_id)
        if model is None:
            raise TransformerEngineError(f"unknown model {model_id!r}")
        return model

    def _runtime(self, model_id: str, stage_id: str) -> StageRuntime:
        model = self._model(model_id)
        runtime = model.stages.get(stage_id)
        if runtime is None:
            raise TransformerEngineError(f"unknown stage {stage_id!r}")
        return runtime


# Stable public aliases used by the Round 8 tests and external integrations.
SafetensorsW4A4Engine = MaskedTransformerEngine
