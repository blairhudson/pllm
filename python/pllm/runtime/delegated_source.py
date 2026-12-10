"""Experiment-bound, bounded float32 source ownership for the GKM runtime.

Native Experiment and complete-budget admission precede hashing, tokenizer
construction and tensor loading. Model probes remain available internally. This
slice accepts local HF/Safetensors directories, complete tokenizer.json vocabularies,
and F32/F16/BF16 tensors converted exactly to little-endian float32.

Locks use the ordinary model-source schema and digest domains. Bounded readers
reject observed filesystem changes; they do not promise an atomic filesystem
snapshot or authenticate a caller-selected local checkpoint against a publisher.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from pllm.configuration import Experiment, Model
from pllm import _native, model_loader
from pllm.modeling import ModelPlan

from . import checkpoint_shards, source_io, tokenizer_admission
from .checkpoint_shards import FLOAT_DTYPES as _DTYPES, parse_shards
from .delegated_decoder import _MAX_CONFIG_BYTES, _encode_config, decoder_contract
from .loaders import _architecture, _int
from .models import ModelManifest
from .safetensors_store import SafeTensorStore
from .semantic_tensors import preflight_semantic_checkpoint, required_checkpoint_tensors
from .source_io import (
    DelegatedSourceError as DelegatedSourceError,
    _DECODER_HEADER_BYTES, _DECODER_METADATA_BYTES, _DECODER_SOURCE_BYTES, _DECODER_TOKENIZER_BYTES,
    _MAX_FILES, _MAX_HEADER_BYTES, _MAX_METADATA_BYTES, _MAX_SOURCE_BYTES, _MAX_TOKENIZER_BYTES,
    _checkpoint_json as _json,
)
from .transformer_client import TokenizersJSONTokenizer


_MAX_EXPERIMENT_BYTES = 32 << 10
_DECODER_SCHEMA = "pllm.gkm.decoder-reference.v1"
_RUNTIME_SCHEMA = "pllm.gkm.sdk-contract.v1"


# Existing delegated callers import these internal entry points.
_canonical = model_loader._canonical
_AdmittedTensorStore = checkpoint_shards._AdmittedTensorStore
_source_float_frame = checkpoint_shards._source_float_frame
_source_float_frame_from_bytes = checkpoint_shards._source_float_frame_from_bytes
_identity = source_io._checkpoint_identity
_stat_identity = source_io._stat_identity
_read_bounded = source_io._read_bounded
_read_range = source_io._read_range
_files = source_io._checkpoint_files
_unchanged = source_io._checkpoint_unchanged
_locked = source_io._lock_checkpoint
_FixedReader = source_io._FixedReader
_LockPath = source_io._LockPath


class _MetadataTensorStore(SafeTensorStore):
    """Resolution/semantic preflight only; no inherited path-read fallback."""

    def __init__(self, specs):
        checkpoint_shards._initialize_tensor_metadata(self, None, specs)

    def _tensor_metadata(self, key_or_suffix):
        key = self.resolve(key_or_suffix)
        try:
            return self._metadata[key]
        except KeyError as exc:
            raise DelegatedSourceError("GKM parsed tensor metadata is unavailable") from exc

    def _unavailable(self, *args, **kwargs):
        raise DelegatedSourceError("GKM metadata-only tensor store cannot read paths or values")

    _discover = _load_quantization_config = _unavailable
    get = get_slice = iter_slices = source_signature = read_float_vector_bytes = _unavailable
    read_float_tensor_bytes = _unavailable


def _tensor_geometry(contract):
    """Keep native/shared geometry refusal ahead of ordinary filesystem checks."""
    capacity = _capacity(contract)
    expanded = capacity == "decoder"
    header_limit = _DECODER_HEADER_BYTES if expanded else _MAX_HEADER_BYTES
    metadata_limit = _DECODER_METADATA_BYTES if expanded else _MAX_METADATA_BYTES
    shapes = {key: tuple(shape) for key, shape in contract["source_shapes"].items()}
    plan = ModelPlan(_canonical(contract["plan"]))  # Metadata only; never a native digest.
    if required_checkpoint_tensors(plan) != shapes:
        raise DelegatedSourceError("GKM native and shared source shapes differ")
    # Native admission owns the source envelope. Derive reader bounds from its
    # checked geometry rather than a second method-specific size table. Shared
    # semantic preflight below still checks every tensor's exact shape and dtype.
    dimension_limit = max(max(shape) for shape in shapes.values())
    element_limit = max(math.prod(shape) for shape in shapes.values())
    return header_limit, metadata_limit, shapes, plan, dimension_limit, element_limit


def _parse_tensor_inventory(inventory, read_at, geometry, *, strict_inventory=True):
    """Parse one frozen inventory through exact, at-most-64-KiB positioned reads.

    The reader owns byte provenance. This parser neither discovers files nor
    retains the reader in its metadata-only result. Geometry comes from the
    same native/shared contract check used by the ordinary adapter. Sealed-reader
    names default to the stricter flat namespace; ordinary POSIX paths retain
    their admitted literal backslash basenames.
    """
    header_limit, metadata_limit, shapes, plan, dimension_limit, element_limit = geometry
    if type(inventory) is not tuple or len(inventory) > _MAX_FILES:
        raise DelegatedSourceError("GKM invalid parser inventory")
    sizes = {}
    for row in inventory:
        if (type(row) is not tuple or len(row) != 2
                or type(row[0]) is not str or not row[0] or row[0] in {".", ".."}
                or "/" in row[0] or (strict_inventory and "\\" in row[0]) or "\0" in row[0]
                or row[0] in sizes or type(row[1]) is not int or row[1] < 0):
            raise DelegatedSourceError("GKM invalid parser inventory")
        sizes[row[0]] = row[1]

    def read(name, offset, count, *, limit):
        # Cap the whole assembly before the first read, not merely each piece.
        if (type(offset) is not int or type(count) is not int or offset < 0
                or not 0 <= count <= min(limit, _DECODER_METADATA_BYTES)
                or offset + count > sizes[name]):
            raise DelegatedSourceError("GKM source read range exceeds admitted file bounds")
        raw = bytearray()
        block = None
        try:
            for begin in range(0, max(1, count), 64 << 10):
                size = min(64 << 10, count - begin)
                block = read_at(name, offset + begin, size)
                if type(block) is not bytes or len(block) != size:
                    raise DelegatedSourceError("GKM source positioned reader returned an inexact range")
                raw.extend(block)
            return bytes(raw)
        finally:
            # A retained traceback must not retain preceding assembly pieces
            # through this frame. Do not touch callback locals or owner custody.
            raw.clear()
            del block

    specs = parse_shards(
        inventory,
        file_size=lambda size: size,
        read_range=lambda name, _size, offset, count: read(
            name, offset, count, limit=8 if offset == 0 else header_limit,
        ),
        read_index=lambda name, count, limit: read(name, 0, count, limit=limit),
        parse_json=lambda raw, label, _limit: _json(raw, label),
        validate_shape=lambda _key, shape: max(shape) <= dimension_limit and math.prod(shape) <= element_limit,
        tensor_count=len(shapes),
        max_rank=2,
        header_limit=header_limit,
        metadata_limit=metadata_limit,
        fail=lambda message: DelegatedSourceError(f"GKM {message}"),
    )
    store = _MetadataTensorStore(specs)
    preflight_semantic_checkpoint(plan, store)
    if {store.resolve(name) for name in shapes} != set(specs):
        raise DelegatedSourceError("GKM source tensor identities differ")
    return store, tuple(sorted(specs.items()))


def _checked_path_metadata(root: Path, identities, contract):
    """Ordinary checked-path adapter for the shared bounded metadata parser."""
    geometry = _tensor_geometry(contract)
    capacity = _capacity(contract)
    source_io._checkpoint_unchanged(root, contract["source_float32_bytes"], identities, capacity)
    by_name = dict(identities)
    inventory = tuple((name, identity[9]) for name, identity in identities)

    def read_at(name, offset, count):
        return source_io._read_range(root / name, by_name[name], offset, count)

    metadata, specs = _parse_tensor_inventory(inventory, read_at, geometry, strict_inventory=False)
    return metadata, specs, capacity


def _checked_path_specs(root: Path, identities, contract) -> tuple:
    """Admit path-backed specs without constructing a tensor-value owner."""
    metadata, specs, capacity = _checked_path_metadata(root, identities, contract)
    del metadata
    source_io._checkpoint_unchanged(root, contract["source_float32_bytes"], identities, capacity)
    return specs


def _store(root: Path, identities, contract) -> tuple[SafeTensorStore, tuple]:
    """Keep value-owner construction before the trailing inventory check."""
    metadata, specs, capacity = _checked_path_metadata(root, identities, contract)
    # Public specs remain sorted, but ordinary keys() retains shard/header order.
    store = checkpoint_shards._AdmittedTensorStore(root, identities, metadata._specs)
    del metadata
    source_io._checkpoint_unchanged(root, contract["source_float32_bytes"], identities, capacity)
    return store, specs


def _manifest(root, model, raw, identities, *, _model_id=None):
    """Reuse source dimension parsing without a second, ordinary W8A8 lowering.

    Native admission has already validated this immutable configuration snapshot.
    Calling load_hf_directory here would re-read a mutable path before lowering.
    The GKM contract, rather than ordinary stage specs, owns executable metadata.
    """
    cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    hidden = _int(cfg, "hidden_size", "d_model", "n_embd")
    heads = _int(cfg, "num_attention_heads", "n_head", "num_heads")
    return ModelManifest(
        id=model_loader.expected_model_id(model) if _model_id is None else _model_id,
        architecture=_architecture(raw, cfg),
        source_format=model.kind, source=str(root), vocab_size=_int(cfg, "vocab_size"),
        hidden_size=hidden, intermediate_size=_int(cfg, "intermediate_size", "ffn_dim", "n_inner",
                                                  default=hidden * 4),
        num_hidden_layers=_int(cfg, "num_hidden_layers", "n_layer", "num_layers"),
        num_attention_heads=heads, num_key_value_heads=_int(cfg, "num_key_value_heads", "n_kv_head",
                                                          default=heads),
        head_dim=_int(cfg, "head_dim", default=hidden // heads),
        context_length=_int(cfg, "max_position_embeddings", "max_sequence_length", "seq_length",
                            default=2048),
        tokenizer_path=str(root), quantization=raw.get("quantization_config") or cfg.get("quantization_config"),
        tied_embeddings=bool(cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
        metadata={"model_type": cfg.get("model_type", raw.get("model_type")), "text_config": cfg,
                  "architectures": raw.get("architectures", []),
                  "weight_files": [name for name, _ in identities if name.endswith(".safetensors")]},
    )


def _tokenizer(root, manifest, config, contract):
    expanded = _capacity(contract) == "decoder"
    raw = _read_bounded(root / "tokenizer.json", _DECODER_TOKENIZER_BYTES if expanded else _MAX_TOKENIZER_BYTES)
    options = {}
    if (root / "tokenizer_config.json").exists():
        options = _json(_read_bounded(root / "tokenizer_config.json", _MAX_CONFIG_BYTES),
                        "tokenizer_config.json")
    return _tokenizer_from_bytes(raw, options, manifest, config, contract)


def _tokenizer_from_bytes(raw, options, manifest, config, contract):
    """Shared descriptor policy; callers own byte provenance and assembly limits."""
    expanded = _capacity(contract) == "decoder"
    context = options.get("model_max_length", manifest.context_length)
    if (type(context) is not int or context < contract["input_rows"] + contract["decode_steps"]
            or manifest.context_length < contract["input_rows"] + contract["decode_steps"]):
        raise DelegatedSourceError("GKM workload exceeds source/tokenizer context")
    return tokenizer_admission._source_descriptor(raw, config, options,
        policy=tokenizer_admission._DescriptorPolicy.DELEGATED,
        vocabulary=contract["vocabulary"],
        max_entries=contract["vocabulary"] if expanded else 256,
        allow_model_padding=expanded, manifest_template=manifest.chat_template,
        error=DelegatedSourceError, label="GKM")


@dataclass(frozen=True, slots=True)
class AdmittedSource:
    """Metadata-only source owner; all document properties return independent copies."""

    model: Model
    path: Path
    config_bytes: bytes
    config_source_bytes: bytes
    contract_bytes: bytes
    checkpoint_digest: str
    source_lock_digest: str
    tokenizer_bytes: bytes
    tokenizer_digest: str
    _source_lock_bytes: bytes = field(repr=False)
    _manifest_bytes: bytes = field(repr=False)
    _tokenizer_options_bytes: bytes = field(repr=False)
    _identities: tuple = field(repr=False)
    _tensor_specs: tuple = field(repr=False)
    experiment_bytes: bytes | None = field(default=None, repr=False)
    runtime_contract_bytes: bytes | None = field(default=None, repr=False)

    @property
    def config(self) -> dict[str, Any]:
        return json.loads(self.config_bytes)

    @property
    def contract(self) -> dict[str, Any]:
        return json.loads(self.contract_bytes)

    def runtime_contract(self, experiment: Experiment, rows: int, outputs: int) -> bytes:
        """Bind an actual request to the exact admitted Experiment; retain native bytes.

        Model-only probes cannot enter SDK transport. The envelope was admitted
        in full before source access, so a smaller request cannot relax its costs.
        """
        encoded = _experiment_bytes(experiment)
        if self.experiment_bytes is None or encoded != self.experiment_bytes:
            raise DelegatedSourceError("GKM runtime requires the exact admitted Experiment")
        if (type(rows) is not int or type(outputs) is not int
                or not 1 <= rows <= experiment.budget.max_input_tokens
                or not 1 <= outputs <= experiment.budget.max_new_tokens):
            raise DelegatedSourceError("GKM actual request exceeds the admitted Experiment budget")
        decoder_bytes = decoder_contract(self.config, input_rows=rows, decode_steps=outputs - 1,
                                         capacity=self.capacity, streamed=True)
        return _bind_runtime(experiment, encoded, self.config_bytes, decoder_bytes,
                             self.source_lock_digest, self.tokenizer_digest)

    @property
    def config_digest(self) -> str:
        return self.contract["plan"]["config_digest"]

    @property
    def contract_digest(self) -> str:
        return hashlib.sha256(_DECODER_SCHEMA.encode() + b"\0" + self.contract_bytes).hexdigest()

    @property
    def capacity(self) -> str:
        return _capacity(self.contract)

    @property
    def runtime_contract_digest(self) -> str:
        if self.runtime_contract_bytes is None:
            raise DelegatedSourceError("GKM Model probe has no SDK runtime contract")
        return hashlib.sha256(_RUNTIME_SCHEMA.encode() + b"\0" + self.runtime_contract_bytes).hexdigest()

    @property
    def configuration_digest(self) -> str:
        if self.runtime_contract_bytes is None:
            raise DelegatedSourceError("GKM Model probe has no SDK runtime contract")
        return json.loads(self.runtime_contract_bytes)["configuration"]

    @property
    def composition_digest(self) -> str:
        if self.runtime_contract_bytes is None:
            raise DelegatedSourceError("GKM Model probe has no SDK runtime contract")
        return json.loads(self.runtime_contract_bytes)["composition"]

    @property
    def source_shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: tuple(shape) for name, shape in self.contract["source_shapes"].items()}

    @property
    def source_float32_bytes(self) -> int:
        return self.contract["source_float32_bytes"]

    @property
    def execution_payload_estimate_bytes(self) -> int:
        return self.contract["execution_payload_estimate_bytes"]

    @property
    def batch_copy_prices(self) -> dict:
        from .delegated_protocol import batch_memory_bytes

        return ({} if self.runtime_contract_bytes is None else
                batch_memory_bytes(json.loads(self.runtime_contract_bytes), self.capacity))

    @property
    def source_lock(self) -> dict[str, Any]:
        return json.loads(self._source_lock_bytes)

    @property
    def source(self) -> model_loader.ResolvedModel:
        return model_loader.ResolvedModel(
            self.model, ModelManifest.from_dict(json.loads(self._manifest_bytes)), self.path,
            self.checkpoint_digest, self.source_lock_digest,
        )

    @property
    def tokenizer_descriptor(self) -> dict[str, Any]:
        return {**json.loads(self._tokenizer_options_bytes), "model": self.tokenizer_bytes}

    def tokenizer(self) -> TokenizersJSONTokenizer:
        from tokenizers import Tokenizer as HFTokenizer

        descriptor = self.tokenizer_descriptor
        return TokenizersJSONTokenizer(HFTokenizer.from_buffer(self.tokenizer_bytes),
                                       descriptor["bos_token_id"], descriptor["eos_token_id"])

    def load_values(self) -> LoadedSource:
        """Load exact admitted tensors after the caller has reserved its payload."""
        contract = self.contract
        if self.capacity != "capsule":
            raise DelegatedSourceError("GKM decoder capacity requires streaming native source import")
        expected_lock = (self.checkpoint_digest, self.source_lock_digest, self.source_lock)
        if _locked(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected_lock:
            raise DelegatedSourceError("GKM source lock changed after admission")
        store, specs = _store(self.path, self._identities, contract)
        tensors = {}
        try:
            if specs != self._tensor_specs:
                raise DelegatedSourceError("GKM source tensor metadata changed after admission")
            _unchanged(self.path, self.source_float32_bytes, self._identities)
            for name, shape in self.source_shapes.items():
                value = store.get(name, dtype=np.dtype("<f4"))
                if (value.shape != shape or value.dtype != np.dtype("<f4")
                        or not np.all(np.isfinite(value))):
                    raise DelegatedSourceError(f"GKM source tensor {name!r} has invalid values")
                # F16/BF16 -> F32 conversion is exact; no quantization or arithmetic.
                # F32 bytes, including signed zero, are retained unchanged.
                tensors[name] = value.tobytes(order="C")
                store.drop(name)
            if sum(map(len, tensors.values())) != self.source_float32_bytes:
                raise DelegatedSourceError("GKM source byte accounting differs")
            if _locked(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected_lock:
                raise DelegatedSourceError("GKM source lock changed while loading values")
            return LoadedSource(self, tensors, {name: tensors[name] for name in contract["local_tensors"]})
        except BaseException:
            tensors.clear()
            raise
        finally:
            store.clear_cache()

    def load_transport(self, experiment: Experiment, rows: int, outputs: int, *,
                       worker=None, cancelled=None, approved=None):
        if approved is not None:
            from .delegated_publication import _check_candidate, _require_scalar_full

            _require_scalar_full(experiment)
            _check_candidate(approved.candidate, self.capacity)
            if approved.approval is None:
                raise DelegatedSourceError("GKM missing local publication approval")

        def finish(importer):
            if approved is None:
                return importer.client() if worker is None else importer.worker(*worker)
            args = (approved.candidate, approved.approval.identity)
            if worker is None:
                return importer.approved_client(*args)
            return importer.approved_worker(*args, *worker)

        return self._stream_transport(experiment, rows, outputs, finish, cancelled=cancelled)

    def _export_publication(self, experiment: Experiment, rows: int, outputs: int):
        """Create candidate bytes and their local identity before any window."""
        from .delegated_publication import _ApprovedPublication, _PublicationApproval, _require_scalar_full
        from .delegated_transport import request_memory_bytes
        from pllm.deployment.resources import reserve_incremental_memory

        _require_scalar_full(experiment)
        with reserve_incremental_memory(request_memory_bytes(self)):
            candidate, identity = self._stream_transport(
                experiment, rows, outputs, lambda importer: importer.export_publication())
            return _ApprovedPublication(candidate, _PublicationApproval(identity))

    def _stream_transport(self, experiment, rows, outputs, finish, *, cancelled=None):
        """Stream public values into one native SDK owner under caller admission.

        The native importer bounds each original float32 frame to 64 KiB. No
        complete Python float tensor dictionary escapes. Source identities and
        all headers still revalidate before values and again before publication.
        """
        self.runtime_contract(experiment, rows, outputs)
        contract = self.contract
        expected_lock = (self.checkpoint_digest, self.source_lock_digest, self.source_lock)
        if _locked(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected_lock:
            raise DelegatedSourceError("GKM source lock changed after admission")
        store, specs = _store(self.path, self._identities, contract)
        importer = native = None
        try:
            if specs != self._tensor_specs:
                raise DelegatedSourceError("GKM source tensor metadata changed after admission")
            importer = _native._GkmTransportImport(
                experiment.canonical_bytes(), self.config_bytes, rows, outputs,
                self.source_lock_digest, self.tokenizer_digest,
            )
            identities = dict(self._identities)
            total = 0
            specs_by_name = dict(specs)
            for name in sorted(contract["source_shapes"]):
                filename, shape, dtype, offset, size = specs_by_name[store.resolve(name)]
                itemsize = _DTYPES[dtype].itemsize
                elements = math.prod(shape)
                if size != elements * itemsize:
                    raise DelegatedSourceError("GKM source byte accounting differs")
                for begin in range(0, elements, (64 << 10) // 4):
                    if cancelled is not None and cancelled():
                        raise DelegatedSourceError("GKM source import cancelled")
                    count = min((64 << 10) // 4, elements - begin)
                    # Scope conversions to this frame: no previous tensor/frame
                    # alias survives while reading the next frame.
                    frame = _source_float_frame(self.path / filename, identities[filename],
                                                offset + begin * itemsize, count, dtype)
                    importer.push(name, begin * 4, frame)
                    total += len(frame)
                    del frame
            if total != self.source_float32_bytes:
                raise DelegatedSourceError("GKM source byte accounting differs")
            if _locked(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected_lock:
                raise DelegatedSourceError("GKM source lock changed while loading values")
            if cancelled is not None and cancelled():
                raise DelegatedSourceError("GKM source import cancelled")
            native = finish(importer)
            return native
        except BaseException:
            if native is not None:
                native.abort()
            raise
        finally:
            if importer is not None:
                importer.abort()
            store.clear_cache()


@dataclass(frozen=True, slots=True, init=False)
class LoadedSource:
    """Read-only source bytes; close releases owned references, without secure erasure."""

    admission: AdmittedSource
    _tensors: dict[str, bytes] = field(repr=False)
    _coefficients: dict[str, bytes] = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __init__(self, admission: AdmittedSource, tensors: Mapping[str, bytes],
                 coefficients: Mapping[str, bytes]):
        object.__setattr__(self, "admission", admission)
        object.__setattr__(self, "_tensors", dict(tensors))
        object.__setattr__(self, "_coefficients", dict(coefficients))
        object.__setattr__(self, "_closed", False)

    def _check_open(self):
        if self._closed:
            raise DelegatedSourceError("GKM source values are retired")

    @property
    def tensors(self) -> Mapping[str, bytes]:
        self._check_open()
        return MappingProxyType(self._tensors)

    @property
    def coefficients(self) -> Mapping[str, bytes]:
        self._check_open()
        return MappingProxyType(self._coefficients)

    @property
    def tokenizer(self) -> TokenizersJSONTokenizer:
        self._check_open()
        return self.admission.tokenizer()

    def close(self) -> None:
        self._tensors.clear()
        self._coefficients.clear()
        object.__setattr__(self, "_closed", True)

    retire = close

    def __enter__(self) -> LoadedSource:
        self._check_open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _capacity(contract):
    resources = None
    try:
        resources = contract.get("decoder_resources")
        if resources is None:
            return "capsule"
        if (contract.get("schema_version") == "pllm.replicated.sdk-contract.v1"
                and contract.get("weights") == "public"
                and resources == {"profile": "pllm.puma.public-source-capacity.v1"}):
            return "decoder"
        if type(resources) is not dict or resources.get("profile") != "pllm.gkm.decoder-capacity.v1":
            raise DelegatedSourceError("GKM invalid native capacity contract")
        return "decoder"
    finally:
        del resources, contract


def _validate_contract(contract):
    expanded = _capacity(contract) == "decoder"
    shapes = contract.get("source_shapes")
    if (contract.get("schema_version") != _DECODER_SCHEMA or type(shapes) is not dict
            or not 1 <= len(shapes) <= (2048 if expanded else 256)):
        raise DelegatedSourceError("GKM invalid native source-shape contract")
    for name, shape in shapes.items():
        if (type(name) is not str or not name or type(shape) is not list or not 1 <= len(shape) <= 2
                or any(type(d) is not int or not 1 <= d <= (262144 if expanded else 4096) for d in shape)
                or math.prod(shape) > (1 << 28 if expanded else 262144)):
            raise DelegatedSourceError("GKM native source shape exceeds its limit")
    source_bytes = sum(math.prod(shape) * 4 for shape in shapes.values())
    if (type(contract.get("source_float32_bytes")) is not int
            or source_bytes != contract["source_float32_bytes"]
            or not 0 < source_bytes <= (_DECODER_SOURCE_BYTES if expanded else _MAX_SOURCE_BYTES)
            or type(contract.get("vocabulary")) is not int
            or not 1 <= contract["vocabulary"] <= (262144 if expanded else 256)
            or type(contract.get("execution_payload_estimate_bytes")) is not int
            or not 0 < contract["execution_payload_estimate_bytes"] <= (_DECODER_SOURCE_BYTES if expanded else 64 << 20)
            or (not expanded and contract["execution_payload_estimate_bytes"] < source_bytes)
            or type(contract.get("local_tensors")) is not list
            or any(type(name) is not str or name not in shapes for name in contract["local_tensors"])):
        raise DelegatedSourceError("GKM native source payload exceeds its bounded contract")
    return source_bytes


def _experiment_bytes(experiment: Experiment) -> bytes:
    if not isinstance(experiment, Experiment):
        raise TypeError("GKM runtime requires an Experiment")
    from pllm.configuration import ConfigurationError, _bounded_canonical_preflight
    try:
        census = _bounded_canonical_preflight(experiment, max_bytes=_MAX_EXPERIMENT_BYTES)
    except ConfigurationError as error:
        raise DelegatedSourceError("GKM Experiment exceeds its 32 KiB limit") from error
    encoded = experiment.canonical_bytes()
    if not 0 < len(encoded) <= _MAX_EXPERIMENT_BYTES or len(encoded) != census.encoded_bytes:
        raise DelegatedSourceError("GKM Experiment exceeds its 32 KiB limit")
    # Native canonical/composition/deployment/budget validation is mandatory,
    # including when Python's broader runtime resolver would accept a profile.
    _native.resolve_experiment(encoded)
    if not callable(getattr(_native, "gkm_runtime_contract", None)):
        raise DelegatedSourceError("installed native core lacks GKM runtime admission")
    return encoded


def _bind_runtime(experiment, experiment_bytes, config_bytes, decoder_bytes,
                  source_lock_digest, tokenizer_digest) -> bytes:
    decoder = _json(decoder_bytes, "native decoder contract")
    result = _native.gkm_runtime_contract(
        experiment_bytes, config_bytes, decoder["input_rows"], decoder["decode_steps"] + 1,
        source_lock_digest, tokenizer_digest,
    )
    if type(result) is not bytes:
        raise DelegatedSourceError("GKM native runtime contract must be immutable bytes")
    bound = _json(result, "native runtime contract")
    expected = {
        "schema_version": _RUNTIME_SCHEMA, "configuration": experiment.configuration_digest(),
        "composition": experiment.pipeline.digest(), "source_lock": source_lock_digest,
        "tokenizer": tokenizer_digest,
    }
    if experiment.pipeline.components["linear"].params["sharing"] == "seeded":
        expected["sharing_profile"] = "gkm.seeded.aes128.duplicate-le64.two-purpose.window.v1"
    execution = experiment.pipeline.components["linear"].params.get("execution")
    if execution is not None:
        from .delegated_protocol import BATCH_EXECUTIONS, batch_memory_bytes

        if execution not in BATCH_EXECUTIONS or "batch_execution" not in bound:
            raise DelegatedSourceError("GKM native batch execution differs from Experiment")
        if (not batch_memory_bytes(bound, _capacity(decoder))
                or bound["batch_execution"]["execution"] != execution):
            raise DelegatedSourceError("GKM native batch execution metadata is missing")
        expected["batch_execution"] = bound["batch_execution"]
    if (set(bound) != {*expected, "decoder"}
            or any(bound[key] != value for key, value in expected.items())
            or bound["decoder"] != decoder):
        raise DelegatedSourceError("GKM native runtime contract differs from its source or Experiment")
    # Native float spelling is part of its canonical digest. Never re-encode
    # either this record or its nested decoder to produce transport/digest bytes.
    return result


def _admit_source(
    model_or_experiment: Model | Experiment | str | Mapping[str, Any], *,
    input_rows: int | None = None, decode_steps: int | None = None,
) -> AdmittedSource:
    """Admit a complete source envelope before tensor values or ordinary lowering.

    Experiment uses its complete budget (max_input_tokens, max_new_tokens - 1),
    with native canonical validation before file access. Model probes require
    both explicit workload sizes and carry no SDK admission. Use the returned
    owner's runtime_contract(experiment, rows, outputs) for actual SDK requests.
    Native source/estimated payload bytes are available before load_values().
    """
    experiment = model_or_experiment if isinstance(model_or_experiment, Experiment) else None
    experiment_bytes = None
    if experiment is not None:
        if input_rows is not None or decode_steps is not None:
            raise DelegatedSourceError("GKM Experiment workload comes from its complete budget")
        experiment_bytes = _experiment_bytes(experiment)
        input_rows, decode_steps = experiment.budget.max_input_tokens, experiment.budget.max_new_tokens - 1
        model_or_experiment = experiment.pipeline.model
    model = model_loader.coerce_model(model_or_experiment)
    model_loader._reject_unenforced_checkpoint_pin(model)
    if model.kind == "tiny":
        from pllm.sources import _tiny_model_config

        decoder_contract(_tiny_model_config(), input_rows=input_rows, decode_steps=decode_steps,
                         streamed=experiment is not None)
        raise DelegatedSourceError("GKM Model.tiny() full vocabulary is unsupported")
    if model.kind not in {"huggingface", "safetensors"}:
        raise DelegatedSourceError("GKM source requires an HF/Safetensors Model")
    root = Path(model.source).expanduser()
    if model.kind == "huggingface" and not root.exists() and not root.is_absolute():
        # Resolve through the shared Hub cache without constructing an ordinary
        # W8A8 graph. Native geometry admission still precedes tensor decoding.
        from .hf_hub import resolve_huggingface_source

        root = resolve_huggingface_source(
            model.source, model_id=model.model_id, revision=model.revision,
            local_files_only=model.local_files_only,
        ).path
    if not root.is_dir():
        raise DelegatedSourceError("GKM source requires an existing local HF/Safetensors directory")
    root = root.resolve()
    original_identity = _identity(root / "config.json")
    original = _read_bounded(root / "config.json", _MAX_CONFIG_BYTES)
    raw_config = _json(original, "config.json")
    config_bytes = _encode_config(raw_config)
    for cfg in (raw_config, raw_config.get("text_config", {})):
        if isinstance(cfg, dict) and any(cfg.get(key) is not None for key in ("quantization", "quantization_config")):
            raise DelegatedSourceError("GKM requires original unquantized floating-point tensors")
    # Full-envelope geometry precedes hashing, header readers and tokenizers.
    capacity = "capsule" if experiment is None else experiment.pipeline.components["linear"].params.get("capacity", "capsule")
    envelope_bytes = decoder_contract(raw_config, input_rows=input_rows, decode_steps=decode_steps,
                                      capacity=capacity, streamed=experiment is not None)
    envelope = _json(envelope_bytes, "native envelope contract")
    source_bytes = _validate_contract(envelope)
    if _capacity(envelope) != capacity:
        raise DelegatedSourceError("GKM native capacity differs from Experiment")
    identities = _files(root, source_bytes, capacity)
    if dict(identities)["config.json"] != original_identity:
        raise DelegatedSourceError("GKM source configuration changed during admission")
    store, specs = _store(root, identities, envelope)
    store.clear_cache()
    checkpoint, lock_digest, lock = _locked(root, model, source_bytes, identities, capacity)
    hashes = {row["path"]: row["sha256"] for row in lock["files"]}
    if hashes["config.json"] != hashlib.sha256(original).hexdigest():
        raise DelegatedSourceError("GKM source configuration differs from its lock")
    tokenizer_bytes = _read_bounded(root / "tokenizer.json", _DECODER_TOKENIZER_BYTES
                                    if capacity == "decoder" else _MAX_TOKENIZER_BYTES)
    tokenizer_digest = hashlib.sha256(tokenizer_bytes).hexdigest()
    if hashes["tokenizer.json"] != tokenizer_digest:
        raise DelegatedSourceError("GKM tokenizer differs from its source lock")
    runtime_bytes = None if experiment is None else _bind_runtime(
        experiment, experiment_bytes, config_bytes, envelope_bytes, lock_digest, tokenizer_digest,
    )
    manifest = _manifest(root, model, raw_config, identities)
    if (manifest.vocab_size != envelope["vocabulary"] or manifest.hidden_size != envelope["width"]
            or manifest.context_length < input_rows + decode_steps):
        raise DelegatedSourceError("GKM source table/head geometry or context differs")
    descriptor = _tokenizer(root, manifest, manifest.metadata["text_config"], envelope)
    if descriptor.pop("model") != tokenizer_bytes:
        raise DelegatedSourceError("GKM tokenizer changed during construction")
    if _locked(root, model, source_bytes, identities, capacity) != (checkpoint, lock_digest, lock):
        raise DelegatedSourceError("GKM source lock changed during admission")
    manifest.metadata.update(model_spec=model.to_spec(), checkpoint_digest=checkpoint,
                             source_lock_digest=lock_digest, source_lock=lock, config_only=False)
    manifest.chat_template = descriptor["chat_template"]
    return AdmittedSource(
        model, root, config_bytes, original, envelope_bytes, checkpoint, lock_digest,
        tokenizer_bytes, tokenizer_digest, _canonical(lock),
        _canonical(manifest.to_dict(include_fingerprint=False)), _canonical(descriptor), identities, specs,
        experiment_bytes, runtime_bytes,
    )


def admit_source(model_or_experiment, *, input_rows=None, decode_steps=None) -> AdmittedSource:
    """Admit source metadata and the complete native envelope before tensor reads."""
    if (isinstance(model_or_experiment, Experiment)
            and model_or_experiment.pipeline.components.get("linear") is not None
            and model_or_experiment.pipeline.components["linear"].params.get("capacity") == "decoder"):
        # Experiment transform, full-vocabulary JSON parsing, reverse indexes,
        # tokenizer construction, source graph copies and retained raw bytes are
        # real metadata owners. Capacity failure may precede an invalid Experiment,
        # intentionally before source I/O.
        fixed_owner = _native.resolved_experiment_fixed_owner_bytes()
        with tokenizer_admission.reserve_decoder_metadata(extra_bytes=fixed_owner):
            _experiment_bytes(model_or_experiment)
            return _admit_source(model_or_experiment, input_rows=input_rows, decode_steps=decode_steps)
    return _admit_source(model_or_experiment, input_rows=input_rows, decode_steps=decode_steps)


__all__ = ["AdmittedSource", "DelegatedSourceError", "LoadedSource", "admit_source"]
