"""Bounded public FuseFSS source import, not an SDK serving qualification.

Native geometry precedes hashing and tensor reads. Checkpoint IEEE bytes retain
their original dtype and orientation; Python never quantizes or owns a complete
tensor copy. Source locks detect observed mutations, not atomic filesystem
snapshots or publisher authenticity. Closing releases references; no Python
secure-erasure claim is made.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import struct

from pllm import _native
from pllm.configuration import Experiment, _DIGEST_DOMAIN
from pllm.profiles import _fss_policy

from . import delegated_source as io
from . import tokenizer_admission

_FRAME = 64 << 10
_SOURCE = 8 << 20
_METADATA = 1 << 20
# sdk.rs ResolvedAdmission::new bounds source/revision/model_id to 1024 bytes
# each before cloning. Prepay both original host backing and the early PyO3
# from_resolved try_owned clone, before SourceBuilder's later custody quote.
# Fixed enclosing headers are prepaid by the native getter; charge potential
# backing even when legacy admission is None. This adds 3072 to the prior quote.
# This is not a price for canonical/model/digest copies or a full metadata peak.
_RESOLVED_DESCRIPTOR_BACKING_BYTES = 2 * 3 * 1024
_TABLE_PROCEDURE = "pllm.fss.host-libm-f32-split-half.v1"


class FssSourceError(ValueError):
    """Source or native admission is unavailable, changed or unsupported."""


def _document(payload, label, limit=_METADATA):
    if type(payload) is not bytes or not 0 < len(payload) <= limit:
        raise FssSourceError(f"FuseFSS invalid bounded {label} bytes")
    return io._json(payload, label)


def _pin(value):
    return (type(value) is str and len(value) == 64 and value != "0" * 64
            and all(c in "0123456789abcdef" for c in value))


def _cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise FssSourceError("FuseFSS source import cancelled")


def _request_envelope(experiment, rows, outputs):
    if (type(rows) is not int or type(outputs) is not int
            or not 1 <= rows <= experiment.budget.max_input_tokens
            or not 1 <= outputs <= experiment.budget.max_new_tokens):
        raise FssSourceError("FuseFSS request exceeds saved envelope")


def _notify_failure(observer):
    if observer is not None:
        try:
            observer()
        except BaseException:
            pass  # Observation cannot replace the source error or cleanup.


def _capacity(record):
    capacity = record.get("capacity", "capsule")
    if type(capacity) is not str or capacity not in {"capsule", "decoder"}:
        raise FssSourceError("FuseFSS capacity must be capsule or decoder")
    return capacity


def _material_delivery(record):
    from .fss_protocol import material_delivery
    try:
        return material_delivery(record.get("material_delivery", "single"))
    except ValueError as error:
        raise FssSourceError("FuseFSS material delivery must be single or batch-v1") from error


def _online_schedule(record):
    schedule = record.get("online_schedule", "serial")
    if type(schedule) is not str or schedule not in {"serial", "wavefront-v1", "tensor-v1"}:
        raise FssSourceError("FuseFSS online schedule must be serial, wavefront-v1 or tensor-v1")
    return schedule


def _policy(experiment):
    policy = _fss_policy(experiment.pipeline)
    if policy is None:
        raise FssSourceError("FuseFSS source requires its complete explicit numeric profile and policy")
    return policy


def _check_contract_policy(record, policy):
    if (record.get("numeric_profile") != policy.numeric_profile
            or _capacity(record) != policy.capacity
            or _material_delivery(record) != policy.material_delivery
            or _online_schedule(record) != policy.online_schedule):
        raise FssSourceError("FuseFSS native source policy differs from configuration")


@dataclass
class _FssAdmission:
    encoded: bytes
    model: object
    policy: object
    resolved: object


def _resolved_experiment(experiment):
    if not isinstance(experiment, Experiment):
        raise TypeError("FuseFSS source requires an Experiment")
    from pllm._decoder_admission import require_decoder_experiment
    require_decoder_experiment(experiment)
    if not callable(getattr(_native, "fss_source_contract", None)) or not callable(
            getattr(_native, "FssSourceBuilder", None)):
        raise FssSourceError("installed native core lacks FuseFSS source admission; rebuild required")
    encoded = experiment.canonical_bytes()
    if not 0 < len(encoded) <= 32 << 10:
        raise FssSourceError("FuseFSS Experiment exceeds its byte limit")
    resolved = _native.resolve_experiment(encoded)
    policy = _policy(experiment)
    if policy.selected and not callable(getattr(_native.FssSourceBuilder, "from_resolved", None)):
        raise FssSourceError("installed native core lacks bound FuseFSS source admission; rebuild required")
    model = experiment.pipeline.model
    if model.kind not in {"huggingface", "safetensors"}:
        raise FssSourceError("FuseFSS requires public HF/Safetensors source")
    return _FssAdmission(encoded, model, policy, resolved if policy.selected else None)


def _experiment(experiment):
    # Compatibility validation adapter: no opaque handle escapes this frame.
    admission = _resolved_experiment(experiment)
    return admission.encoded, admission.model, admission.policy.numeric_profile, admission.policy.capacity


def _builder(admission, config, rows, outputs):
    policy = admission.policy
    if policy.selected:
        # Genuine original resolver owner only; never raw JSON or legacy fallback.
        return _native.FssSourceBuilder.from_resolved(admission.resolved, config, rows, outputs)
    kwargs = {"capacity": policy.capacity} if policy.capacity == "decoder" else {}
    return _native.FssSourceBuilder(config, rows, outputs, policy.numeric_profile, **kwargs)


def _geometry(config, rows, outputs, admission):
    # SourceBuilder::new lowers/bounds geometry before reserving metadata vectors;
    # it allocates no tensor/rotary payload until append. No fabricated source pin.
    owner = _builder(admission, config, rows, outputs)
    owner.close()


def _files(root, size, capacity="capsule"):
    # The explicit decoder uses the shared expanded metadata envelope. Capsule
    # retains its original additional limits and documentation-ignore behavior.
    identities = io._files(root, size, "decoder")
    if capacity == "decoder":
        return identities
    limits = {**io._METADATA_LIMITS, "vocab.json": 256 << 10, "merges.txt": 256 << 10}
    total = 0
    for name, identity in identities:
        limit = (size + (64 << 10) + 8 if name.endswith(".safetensors") else
                 (64 << 10) if name.endswith(".safetensors.index.json") else limits[name])
        if identity[9] > limit:
            raise FssSourceError("FuseFSS source file exceeds bounded geometry/metadata")
        total += identity[9]
    if total > size + _METADATA:
        raise FssSourceError("FuseFSS source inventory exceeds total bounds")
    return identities


def _unchanged(root, size, identities, capacity="capsule"):
    if _files(root, size, capacity) != identities:
        raise FssSourceError("FuseFSS source changed after admission")


def _locked(root, model, size, identities, capacity="capsule"):
    _unchanged(root, size, identities, capacity)
    result = io._locked(root, model, size, identities, "decoder")
    _unchanged(root, size, identities, capacity)
    return result


def _contract(experiment, encoded, config, rows, outputs, sourcepin, tokenizerpin, *, admission):
    policy = admission.policy
    if policy.selected:
        owner = _builder(admission, config, rows, outputs)
        try:
            payload = owner.source_contract(sourcepin, tokenizerpin)
        finally:
            owner.close()
    else:
        payload = _native.fss_source_contract(encoded, config, rows, outputs, sourcepin, tokenizerpin)
    record = _document(payload, "native source contract")
    expected = {"schema_version": "pllm.fss.sdk-contract.v1", "weights": "public",
                "configuration": hashlib.sha256(_DIGEST_DOMAIN + encoded).hexdigest(),
                "composition": experiment.pipeline.digest(), "source_lock": sourcepin,
                "tokenizer": tokenizerpin, "input_rows": rows, "output_tokens": outputs,
                "numeric_profile": policy.numeric_profile}
    if any(record.get(k) != v for k, v in expected.items()):
        raise FssSourceError("FuseFSS native contract differs from source or Experiment")
    capacity = _capacity(record)
    if capacity != policy.capacity:
        raise FssSourceError("FuseFSS native capacity differs from Experiment")
    if _material_delivery(record) != policy.material_delivery:
        raise FssSourceError("FuseFSS native material delivery differs from Experiment")
    if _online_schedule(record) != policy.online_schedule:
        raise FssSourceError("FuseFSS native online schedule differs from Experiment")
    expanded = capacity == "decoder"
    shapes, layouts = record.get("source_shapes"), record.get("source_layouts")
    if (type(shapes) is not dict or not 1 <= len(shapes) <= 1024
            or type(layouts) is not dict or set(layouts) != set(shapes)):
        raise FssSourceError("FuseFSS invalid source inventory")
    for name, shape in shapes.items():
        if (type(name) is not str or not name or len(name.encode()) > 1024
                or type(shape) is not list or not 1 <= len(shape) <= 2
                or any(type(d) is not int or d < 1 for d in shape)
                or (not expanded and math.prod(shape) > 32768)
                or layouts[name] not in {"features", "rows_features", "input_output", "output_input"}
                or (len(shape) == 1) != (layouts[name] == "features")):
            raise FssSourceError("FuseFSS invalid source shape/layout")
    total = sum(math.prod(shape) * 4 for shape in shapes.values())
    source_limit = io._DECODER_SOURCE_BYTES if expanded else _SOURCE
    if type(record.get("source_float32_bytes")) is not int or not 0 < total <= source_limit or total != record["source_float32_bytes"]:
        raise FssSourceError("FuseFSS source byte accounting differs")
    if expanded:
        # Native storage admission owns these exact bounds. They must be present;
        # source geometry never grants an expanded activation/material allowance.
        matrix_bytes = sum(math.prod(s) * 8 for s in shapes.values() if len(s) == 2)
        if (type(record.get("source_q12_value_bytes")) is not int
                or record["source_q12_value_bytes"] != 2 * total
                or type(record.get("source_disk_bytes")) is not int
                or not matrix_bytes <= record["source_disk_bytes"] <= 2 * source_limit
                or type(record.get("source_resident_bound_bytes")) is not int
                or not 0 < record["source_resident_bound_bytes"] <= _SOURCE):
            raise FssSourceError("FuseFSS missing or invalid native source storage admission")
    vocabulary_limit = max(max(s) for s in shapes.values()) if expanded else 32768
    if (type(rows) is not int or type(outputs) is not int or not 1 <= outputs <= 4
            or not 1 <= rows <= rows + outputs - 1 <= 16
            or record.get("maximum_sequence") != rows + outputs - 1
            or type(record.get("vocabulary")) is not int or not 1 <= record["vocabulary"] <= vocabulary_limit):
        raise FssSourceError("FuseFSS invalid request geometry")
    _rotary_specs(record)  # Validate the semantic label and explicit D13 override.
    return payload, record


def _store(root, identities, contract, *, _custody=None):
    """Shared frozen store/geometry access, with native authoritative inventory.

    The older shared semantic inventory cannot describe positional lookups,
    LayerNorm bias or input_output Conv1D. Never reinterpret these as dense OI.
    """
    shapes = contract["source_shapes"]
    expanded = _capacity(contract) == "decoder"
    metadata_limit = io._DECODER_METADATA_BYTES if expanded else _METADATA
    header_limit = min(io._DECODER_HEADER_BYTES if expanded else 64 << 10, max(1024, 1024 + sum(
        len(name.encode()) + 192 + 24 * len(shape) for name, shape in shapes.items())))
    specs, locations, indexes = {}, {}, []
    header_bytes = 0
    for filename, identity in identities:
        if filename.endswith(".safetensors.index.json"):
            indexes.append(filename)
        if not filename.endswith(".safetensors"):
            continue
        path = root / filename
        size = int.from_bytes(io._read_range(path, identity, 0, 8), "little")
        header_bytes += size
        if not 0 < size <= header_limit or 8 + size > identity[9] or header_bytes > metadata_limit:
            raise FssSourceError("FuseFSS Safetensors header exceeds geometry-derived bounds")
        header = _document(io._read_range(path, identity, 8, size), "Safetensors header", header_limit)
        metadata = header.pop("__metadata__", {})
        if type(metadata) is not dict or any(type(v) is not str for v in metadata.values()):
            raise FssSourceError("FuseFSS malformed Safetensors metadata")
        if not header or len(specs) + len(header) > len(shapes):
            raise FssSourceError("FuseFSS source tensor cardinality differs")
        spans = []
        for name, item in header.items():
            if (name not in shapes or name in specs or type(item) is not dict
                    or set(item) != {"shape", "dtype", "data_offsets"}
                    or item["shape"] != shapes[name]
                    or type(item["shape"]) is not list
                    or any(type(d) is not int for d in item["shape"])
                    or type(item["dtype"]) is not str or item["dtype"] not in io._DTYPES):
                raise FssSourceError("FuseFSS source tensor shape/dtype/identity differs")
            offsets, dtype = item["data_offsets"], item["dtype"]
            if (type(offsets) is not list or len(offsets) != 2
                    or any(type(i) is not int or i < 0 for i in offsets)
                    or offsets[1] - offsets[0] != math.prod(shapes[name]) * io._DTYPES[dtype].itemsize
                    or offsets[1] > identity[9] - 8 - size):
                raise FssSourceError("FuseFSS source byte range differs")
            specs[name] = (filename, tuple(shapes[name]), dtype, 8 + size + offsets[0], offsets[1] - offsets[0])
            locations[name] = filename
            spans.append(offsets)
        end = 0
        for begin, stop in sorted(spans):
            if begin != end:
                raise FssSourceError("FuseFSS source has gapped/overlapping ranges")
            end = stop
        if end + 8 + size != identity[9]:
            raise FssSourceError("FuseFSS source payload differs from header")
        # Retire parsed containers before the next header/index or shared store.
        del header, metadata, spans, item, offsets
    if set(specs) != set(shapes) or len(indexes) > 1:
        raise FssSourceError("FuseFSS source tensor inventory differs")
    if indexes:
        index = _document(io._read_bounded(root / indexes[0], header_limit), "tensor index", header_limit)
        if index.get("weight_map") != locations:
            raise FssSourceError("FuseFSS shard index differs from headers")
        del index
    if _custody is not None:
        _custody.begin()
    store = io._AdmittedTensorStore(root, identities, specs)
    if _custody is not None:
        _custody.acquired(0, store)
    for name, shape in shapes.items():
        if store.tensor_shape(name) != tuple(shape) or store.tensor_dtype(name) not in io._DTYPES:
            raise FssSourceError("FuseFSS shared reader geometry differs")
    return store, tuple(sorted(specs.items()))


def _rotary_specs(contract):
    shapes = contract.get("rotary_shapes")
    plan = contract.get("plan")
    if type(shapes) is not dict or type(plan) is not dict:
        raise FssSourceError("FuseFSS missing semantic rotary inventory")
    operations = plan.get("prefill", {}).get("operations")
    if type(operations) is not list or len(operations) > 1024:
        raise FssSourceError("FuseFSS invalid semantic view")
    rotary = [op for op in operations if op.get("operator") == "rotary_embedding"]
    if len(rotary) != len(shapes) or {op["id"] for op in rotary} != set(shapes):
        raise FssSourceError("FuseFSS rotary inventory differs")
    result = []
    for op in sorted(rotary, key=lambda op: op["id"]):
        attrs, shape = op["attributes"], shapes[op["id"]]
        width = op["output_shape"][-1]
        if (type(shape) is not list or len(shape) != 2 or any(type(d) is not int for d in shape)
                or shape != [contract["maximum_sequence"], width] or math.prod(shape) > 32768
                or type(width) is not int or not 2 <= width <= 4096 or width % 2
                or type(attrs.get("theta")) is not int or not 1 <= attrs["theta"] <= 1000000
                or attrs.get("rotary_dimensions") != width or attrs.get("pairing") != "split_half"
                or attrs.get("position_policy") != "sequential_absolute"
                or attrs.get("coefficient_profile") != "pllm.numeric.rope.q30.libm.v1"
                or attrs.get("tail_policy") != "unchanged" or attrs.get("frequency_scaling") is not None):
            raise FssSourceError("FuseFSS requires approved unscaled full split-half rotary semantics")
        result.append((op["id"], shape, attrs["theta"]))
    return result


def _rotary_frames(shape, theta):
    # Binary64 host pow/multiply/libm, then exactly one binary32 packing. This is
    # the frozen example's procedure, not a portable exact-real libm specification.
    # Fresh coefficient hashes authenticate this host's actual F32 bytes.
    rows, width = shape
    half = width // 2
    for begin in range(0, rows * width, _FRAME // 8):
        end = min(rows * width, begin + _FRAME // 8)
        cosine, sine = bytearray(), bytearray()
        for index in range(begin, end):
            position, feature = divmod(index, width)
            angle = position * (theta ** (-2.0 * (feature % half) / width))
            cosine.extend(struct.pack("<f", math.cos(angle)))
            sine.extend(struct.pack("<f", math.sin(angle)))
        yield begin, bytes(cosine), bytes(sine)


def _tokenizer(root, config, contract):
    expanded = _capacity(contract) == "decoder"
    tokenizer_limit = io._DECODER_TOKENIZER_BYTES if expanded else io._MAX_TOKENIZER_BYTES
    raw = io._read_bounded(root / "tokenizer.json", tokenizer_limit)
    options = {}
    if (root / "tokenizer_config.json").exists():
        options = _document(io._read_bounded(root / "tokenizer_config.json", 16384), "tokenizer options", 16384)
    context = options.get("model_max_length", contract["maximum_sequence"])
    if type(context) is not int or context < contract["maximum_sequence"]:
        raise FssSourceError("FuseFSS tokenizer context is too small")
    descriptor = tokenizer_admission._source_descriptor(raw, config, options,
        policy=tokenizer_admission._DescriptorPolicy.FSS,
        vocabulary=contract["vocabulary"], max_entries=contract["vocabulary"],
        allow_model_padding=expanded, manifest_template=None,
        error=FssSourceError, label="FuseFSS")
    del descriptor["model"]
    return raw, io._canonical(descriptor)


@dataclass(frozen=True, slots=True)
class FrozenFssSource:
    """Metadata/tokenizer only; no client source tensor payload owner."""

    model: object
    path: Path
    experiment_bytes: bytes
    config_bytes: bytes
    config_source_bytes: bytes
    contract_bytes: bytes
    checkpoint_digest: str
    source_lock_digest: str
    tokenizer_digest: str
    tokenizer_bytes: bytes = field(repr=False)
    _lock: bytes = field(repr=False)
    _tokenizer_options: bytes = field(repr=False)
    _identities: tuple = field(repr=False)
    _specs: tuple = field(repr=False)

    @property
    def contract(self):
        return _document(self.contract_bytes, "source contract")

    @property
    def capacity(self):
        return _capacity(self.contract)

    @property
    def material_delivery(self):
        return _material_delivery(self.contract)

    @property
    def snapshot_pins(self):
        return {"checkpoint": self.checkpoint_digest, "source_lock": self.source_lock_digest,
                "tokenizer": self.tokenizer_digest,
                "config": hashlib.sha256(self.config_source_bytes).hexdigest()}

    @property
    def tokenizer_descriptor(self):
        return {**_document(self._tokenizer_options, "tokenizer options"), "model": self.tokenizer_bytes}

    def tokenizer(self):
        from tokenizers import Tokenizer
        from .transformer_client import TokenizersJSONTokenizer

        descriptor = self.tokenizer_descriptor
        return TokenizersJSONTokenizer(Tokenizer.from_buffer(self.tokenizer_bytes),
                                       descriptor["bos_token_id"], descriptor["eos_token_id"])

    def runtime_contract(self, experiment, rows, outputs):
        fixed_owner = _native.resolved_experiment_fixed_owner_bytes()
        with tokenizer_admission.reserve_decoder_metadata(
                extra_bytes=fixed_owner + _RESOLVED_DESCRIPTOR_BACKING_BYTES):
            return _runtime_contract_in_metadata(self, experiment, rows, outputs)


def _runtime_contract_in_metadata(source, experiment, rows, outputs, *, admission=None):
    # Caller owns the metadata scope. On failure this callee frame is inactive,
    # so reservation cleanup can retire its temporaries before release.
    if admission is None:
        admission = _resolved_experiment(experiment)
    encoded = admission.encoded
    if encoded != source.experiment_bytes:
        raise FssSourceError("FuseFSS requires exact admitted Experiment")
    _request_envelope(experiment, rows, outputs)
    if io._canonical(_document(source.config_source_bytes, "original config", 16384)) != source.config_bytes:
        raise FssSourceError("FuseFSS canonical config differs from original snapshot")
    _unchanged(source.path, source.contract["source_float32_bytes"], source._identities, source.capacity)
    return _contract(experiment, encoded, source.config_bytes, rows, outputs,
                     source.source_lock_digest, source.tokenizer_digest, admission=admission)[0]


def _check_pins(source, expected):
    if not isinstance(expected, Mapping) or dict(expected) != source.snapshot_pins:
        raise FssSourceError("FuseFSS worker original snapshot pins differ")


def _resolve_client_source(experiment, *, expected_pins=None, lifecycle=None):
    """Resolve original source pins and tokenizer without decoding any weight values."""
    admission = _resolved_experiment(experiment)
    encoded, model, capacity = admission.encoded, admission.model, admission.policy.capacity
    root = Path(model.source).expanduser()
    if model.kind == "huggingface" and not root.exists() and not root.is_absolute():
        from .hf_hub import resolve_huggingface_source
        root = resolve_huggingface_source(model.source, model_id=model.model_id,
                                         revision=model.revision, local_files_only=model.local_files_only).path
    if not root.is_dir():
        raise FssSourceError("FuseFSS requires an existing HF/Safetensors directory")
    root = root.resolve()
    if lifecycle is not None:
        lifecycle("source_config")
    identity = io._identity(root / "config.json")
    original = io._read_bounded(root / "config.json", 16384)
    raw = _document(original, "config.json", 16384)
    for cfg in (raw, raw.get("text_config", {})):
        if isinstance(cfg, dict) and any(cfg.get(key) is not None for key in ("quantization", "quantization_config")):
            raise FssSourceError("FuseFSS requires original unquantized floating-point source")
    config = io._canonical(raw)
    rows, outputs = experiment.budget.max_input_tokens, experiment.budget.max_new_tokens
    if lifecycle is not None:
        lifecycle("source_geometry")
    _geometry(config, rows, outputs, admission)
    source_limit = io._DECODER_SOURCE_BYTES if capacity == "decoder" else _SOURCE
    tokenizer_limit = io._DECODER_TOKENIZER_BYTES if capacity == "decoder" else io._MAX_TOKENIZER_BYTES
    if lifecycle is not None:
        lifecycle("source_inventory")
    identities = _files(root, source_limit, capacity)
    if dict(identities)["config.json"] != identity:
        raise FssSourceError("FuseFSS config changed during admission")
    if lifecycle is not None:
        lifecycle("source_lock")
    checkpoint, lock_digest, lock = _locked(root, model, source_limit, identities, capacity)
    hashes = {row["path"]: row["sha256"] for row in lock["files"]}
    tokenizer = io._read_bounded(root / "tokenizer.json", tokenizer_limit)
    tokenizer_digest = hashlib.sha256(tokenizer).hexdigest()
    if hashes.get("config.json") != hashlib.sha256(original).hexdigest() or hashes.get("tokenizer.json") != tokenizer_digest:
        raise FssSourceError("FuseFSS config/tokenizer differ from original source lock")
    if lifecycle is not None:
        lifecycle("source_contract")
    contract, record = _contract(experiment, encoded, config, rows, outputs, lock_digest, tokenizer_digest,
                                 admission=admission)
    admission.resolved = None  # Last descriptor clone done; never retained in frozen metadata.
    size = record["source_float32_bytes"]
    if lifecycle is not None:
        lifecycle("source_headers")
    _unchanged(root, size, identities, capacity)
    store, specs = _store(root, identities, record)
    store.clear_cache()
    if lifecycle is not None:
        lifecycle("source_tokenizer")
    tokenizer_again, descriptor = _tokenizer(root, raw.get("text_config", raw), record)
    if lifecycle is not None:
        lifecycle("source_recheck")
    if tokenizer_again != tokenizer or _locked(root, model, size, identities, capacity) != (checkpoint, lock_digest, lock):
        raise FssSourceError("FuseFSS source changed during admission")
    result = FrozenFssSource(model, root, encoded, config, original, contract, checkpoint,
                             lock_digest, tokenizer_digest, tokenizer, io._canonical(lock), descriptor,
                             identities, specs)
    if expected_pins is not None:
        _check_pins(result, expected_pins)
    return result


def resolve_client_source(experiment, *, expected_pins=None, lifecycle=None, on_failure=None):
    """Reserve metadata; emit only fixed phase names, never paths or source data.

    The optional callback runs once per phase, not once per tensor/frame. Callers
    own role attribution and any cached cross-process forwarding.
    """
    def resolve():
        try:
            return _resolve_client_source(experiment, expected_pins=expected_pins, lifecycle=lifecycle)
        except BaseException:
            _notify_failure(on_failure)  # Before expanded metadata lease retirement.
            raise

    if lifecycle is not None:
        lifecycle("source_resolution")
    # This covers every serialization/resolution path, not only source I/O for
    # expanded capacity. It is not a complete variable-copy peak price.
    fixed_owner = _native.resolved_experiment_fixed_owner_bytes()
    with tokenizer_admission.reserve_decoder_metadata(
            extra_bytes=fixed_owner + _RESOLVED_DESCRIPTOR_BACKING_BYTES):
        return resolve()


@dataclass(slots=True)
class LoadedFssSource:
    """One native program owner; close is idempotent and releases native ownership."""

    source: FrozenFssSource
    contract_bytes: bytes
    native_program: object
    manifest_bytes: bytes
    _rotary_source_bytes: bytes = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _close_unknown: bool = field(default=False, init=False, repr=False)

    @property
    def manifest(self):
        return _document(self.manifest_bytes, "program manifest", 1024)

    @property
    def rotary_source(self):
        return _document(self._rotary_source_bytes, "F32 rotary source descriptor")

    def close(self):
        if not self._closed:
            if self._close_unknown:
                raise FssSourceError("FuseFSS native retirement unknown")
            self._close_unknown = True
            if self.native_program.close() is not None:
                raise FssSourceError("FuseFSS native retirement did not acknowledge")
            self._closed = True
            self._close_unknown = False

    def __enter__(self):
        if self._closed or self._close_unknown:
            raise FssSourceError("FuseFSS program is closed")
        return self

    def __exit__(self, *_exc):
        self.close()


def load_role_source(experiment, *, expected_pins, input_rows=None, outputs=None, cancelled=None, source=None,
                      lifecycle=None, on_failure=None, _custody=None):
    """Import a role's own public checkpoint, pinned to coordinator's original snapshot.

    This does not send weights from client or manufacture serving admission.
    Native seal owns Q12 conversion, numeric/range rejection and program creation.
    Lifecycle callbacks receive fixed names only. The failure callback runs before
    owned cleanup; callers must signal stop before nonblocking cached diagnostics.
    """
    internal = {} if _custody is None else {"_custody": _custody}
    return _load_source(experiment, expected_pins=expected_pins, input_rows=input_rows,
                        outputs=outputs, cancelled=cancelled, source=source,
                        lifecycle=lifecycle, on_failure=on_failure, **internal)


def describe_source(experiment, *, cancelled=None, lifecycle=None, on_failure=None, work_policy=None,
                    observe_peer_frames=False, input_rows=None, outputs=None,
                    _source=None, _expected_pins=None, _custody=None):
    """Import/recheck actual source and describe tensor-v1 without a Client.

    Returns scalars only, before any manifest or executable capsule is created.
    Complete means the walk finished despite any material refusal, not admission
    or trained fit. Partial counters can reflect different intra-kernel progress.
    This performs real source I/O and compilation; it is not a geometry estimate.
    Optional request geometry stays within the unchanged saved Experiment envelope;
    an omitted dimension inherits its budget, without granting serving admission.
    mixed-work-40 is a finite description-only mixed-work ceiling, not funding
    or an execution limit change. Default serialization remains unchanged.
    observe_peer_frames records the first predicted cumulative peer-frame refusal
    without emitting frames; actual transport/public-copy/native limits stay hard.
    """
    if work_policy is not None and (type(work_policy) is not str or work_policy != "mixed-work-40"):
        raise FssSourceError("FuseFSS unsupported source-description work policy")
    if type(observe_peer_frames) is not bool:
        raise FssSourceError("FuseFSS observe_peer_frames requires bool")
    internal = {}
    if _source is not None:
        internal["source"] = _source
    if _custody is not None:
        internal["_custody"] = _custody
    if input_rows is not None or outputs is not None:
        return _load_source(experiment, expected_pins=_expected_pins, input_rows=input_rows, outputs=outputs,
                            cancelled=cancelled, lifecycle=lifecycle, on_failure=on_failure,
                            describe_only=True, work_policy=work_policy,
                            observe_peer_frames=observe_peer_frames, **internal)
    return _load_source(experiment, expected_pins=_expected_pins, cancelled=cancelled,
                        lifecycle=lifecycle, on_failure=on_failure, describe_only=True,
                        work_policy=work_policy, observe_peer_frames=observe_peer_frames,
                        **internal)


def _load_source(experiment, *, expected_pins, input_rows=None, outputs=None, cancelled=None, source=None,
                 lifecycle=None, on_failure=None, describe_only=False, work_policy=None,
                 observe_peer_frames=False, _custody=None):
    # One import-through-recheck path. The descriptive terminal cannot produce
    # a program; normal seal/manifest order and cleanup remain unchanged.
    failure_notified = False

    def notify_failure_once():
        nonlocal failure_notified
        if not failure_notified:
            # Share this invocation's notification across both exception scopes.
            # Mark before calling: reentry or BaseException cannot notify twice.
            failure_notified = True
            _notify_failure(on_failure)

    try:
        if lifecycle is not None:
            lifecycle("qualification_metadata")
        _cancelled(cancelled)
        if _custody is not None and (source is not _custody.source or expected_pins != _custody.pins):
            raise FssSourceError("FuseFSS funded source binding differs")
        if describe_only:
            fixed_owner = _native.resolved_experiment_fixed_owner_bytes()
            with tokenizer_admission.reserve_decoder_metadata(
                    extra_bytes=fixed_owner + _RESOLVED_DESCRIPTOR_BACKING_BYTES):
                try:
                    _experiment(experiment)
                    if _policy(experiment).online_schedule != "tensor-v1":
                        raise FssSourceError("FuseFSS description requires tensor-v1")
                except BaseException:
                    notify_failure_once()  # Notify before this metadata lease retires.
                    raise
        # An already supplied owner must retain its original identity/pin error
        # precedence. Geometry cannot authenticate it or authorize a replacement.
        if source is not None:
            if not isinstance(source, FrozenFssSource):
                raise TypeError("FuseFSS source requires FrozenFssSource metadata")
            if describe_only and expected_pins is None:
                expected_pins = source.snapshot_pins
            _check_pins(source, expected_pins)
        check_envelope = describe_only and (input_rows is not None or outputs is not None)
        rows = experiment.budget.max_input_tokens if input_rows is None else input_rows
        outputs = experiment.budget.max_new_tokens if outputs is None else outputs
        # Scalar refusal only: no source/config/native work is needed to know
        # that the final selection reads prefix rows + outputs - 1. Keep the
        # independent native and _contract checks; this grants no admission.
        if (type(rows) is not int or type(outputs) is not int or not 1 <= outputs <= 4
                or not 1 <= rows <= rows + outputs - 1 <= 16):
            raise FssSourceError("FuseFSS invalid request geometry")
        if check_envelope:
            _request_envelope(experiment, rows, outputs)
        if source is None:
            source = resolve_client_source(
                experiment, expected_pins=expected_pins, lifecycle=lifecycle, on_failure=notify_failure_once)
            if not isinstance(source, FrozenFssSource):
                raise TypeError("FuseFSS source requires FrozenFssSource metadata")
            if describe_only and expected_pins is None:
                expected_pins = source.snapshot_pins
            _check_pins(source, expected_pins)
        fixed_owner = _native.resolved_experiment_fixed_owner_bytes()
        with tokenizer_admission.reserve_decoder_metadata(
                extra_bytes=fixed_owner + _RESOLVED_DESCRIPTOR_BACKING_BYTES):
            return _load_bound_source_in_metadata(
                source, experiment, rows, outputs, cancelled=cancelled, lifecycle=lifecycle,
                notify_failure_once=notify_failure_once, describe_only=describe_only,
                work_policy=work_policy, observe_peer_frames=observe_peer_frames, _custody=_custody)
    except BaseException:
        notify_failure_once()  # Also covers refusal to acquire the metadata scope.
        raise


def _load_bound_source_in_metadata(source, experiment, rows, outputs, *, cancelled, lifecycle,
                                   notify_failure_once, describe_only, work_policy,
                                   observe_peer_frames, _custody):
    # Scope spans contract/lock/store/manifest metadata and conservative overlap
    # with building. It does not replace native budgets or productive custody,
    # nor prove that the historical allowance prices the complete live peak.
    builder = program = store = None
    try:
        if lifecycle is not None:
            lifecycle("source_contract")
        admission = _resolved_experiment(experiment)
        contract_bytes = _runtime_contract_in_metadata(source, experiment, rows, outputs, admission=admission)
        record = _document(contract_bytes, "source contract")
        capacity = _capacity(record)
        size = record["source_float32_bytes"]
        expected_lock = (source.checkpoint_digest, source.source_lock_digest, _document(source._lock, "source lock"))
        if lifecycle is not None:
            lifecycle("source_lock")
        if _locked(source.path, source.model, size, source._identities, capacity) != expected_lock:
            raise FssSourceError("FuseFSS source changed after admission")
        if lifecycle is not None:
            lifecycle("source_headers")
        internal = {} if _custody is None else {"_custody": _custody}
        store, specs = _store(source.path, source._identities, record, **internal)
        if specs != source._specs:
            raise FssSourceError("FuseFSS tensor headers changed after admission")
        if lifecycle is not None:
            lifecycle("qualification_import")
        _cancelled(cancelled)
        if _custody is not None:
            _custody.begin()
        builder = _builder(admission, source.config_bytes, rows, outputs)
        policy = admission.policy
        admission.resolved = None  # Final import clone owns its native descriptor now.
        if _custody is not None:
            _custody.acquired(1, builder)
        original_hash = hashlib.sha256(b"pllm.fss.original-ieee-stream.v1\0")
        identities, specs = dict(source._identities), dict(specs)
        if lifecycle is not None:
            lifecycle("source_weights")
        for name in sorted(record["source_shapes"]):
            filename, shape, dtype, offset, size_bytes = specs[name]
            itemsize = io._DTYPES[dtype].itemsize
            original_hash.update(struct.pack("<Q", len(name.encode())) + name.encode())
            original_hash.update(bytes([{"F32": 0, "F16": 1, "BF16": 2}[dtype]]))
            original_hash.update(struct.pack("<Q", len(shape)))
            for dimension in shape:
                original_hash.update(struct.pack("<Q", dimension))
            for begin in range(0, size_bytes // itemsize, _FRAME // itemsize):
                _cancelled(cancelled)
                count = min(_FRAME // itemsize, size_bytes // itemsize - begin)
                frame = io._read_range(source.path / filename, identities[filename],
                                       offset + begin * itemsize, count * itemsize, limit=_FRAME)
                _cancelled(cancelled)
                if _custody is not None:
                    _custody.begin()
                builder.append(name, dtype, begin, frame)
                if _custody is not None:
                    _custody.returned()
                original_hash.update(frame)
                del frame
        tables = []
        if lifecycle is not None:
            lifecycle("source_rotary")
        for operation, shape, theta in _rotary_specs(record):
            cosine_hash, sine_hash = hashlib.sha256(), hashlib.sha256()
            original_hash.update(struct.pack("<Q", len(operation.encode())) + operation.encode())
            original_hash.update(struct.pack("<QQQ", theta, *shape))
            for begin, cosine, sine in _rotary_frames(shape, theta):
                _cancelled(cancelled)
                if _custody is not None:
                    _custody.begin()
                builder.append_rotary(operation, begin, cosine, sine)
                if _custody is not None:
                    _custody.returned()
                cosine_hash.update(cosine)
                sine_hash.update(sine)
                for i in range(0, len(cosine), 4):
                    original_hash.update(cosine[i:i+4])
                    original_hash.update(sine[i:i+4])
                del cosine, sine
            tables.append({"operation": operation, "shape": shape, "theta": theta,
                           "cosine_sha256": cosine_hash.hexdigest(), "sine_sha256": sine_hash.hexdigest()})
        if lifecycle is not None:
            lifecycle("source_recheck")
        if _locked(source.path, source.model, size, source._identities, capacity) != expected_lock:
            raise FssSourceError("FuseFSS source changed during import")
        _cancelled(cancelled)
        if describe_only:
            if lifecycle is not None:
                lifecycle("source_description")
            options = {}
            if work_policy is not None:
                options["work_policy"] = work_policy
            if observe_peer_frames:
                options["observe_peer_frames"] = True
            _cancelled(cancelled)
            if _custody is not None:
                _custody.begin()
            description = builder.describe_tensor(**options)
            if _custody is not None:
                _custody.returned()
            _cancelled(cancelled)
            return description
        seal = {"serial": "seal", "wavefront-v1": "seal_wavefront", "tensor-v1": "seal_tensor"}[policy.online_schedule]
        if lifecycle is not None:
            lifecycle("qualification_seal")
        _cancelled(cancelled)
        if _custody is not None:
            _custody.begin()
        program = getattr(builder, seal)()
        if _custody is not None:
            _custody.acquired(2, program)
            if _custody.disk is not None and hasattr(program, "disk_backing"):
                _custody.disk.bind_backing(program.disk_backing)
        if lifecycle is not None:
            lifecycle("source_manifest")
        _cancelled(cancelled)
        if _custody is not None:
            _custody.begin()
        manifest_bytes = program.manifest(contract_bytes)
        if _custody is not None:
            _custody.returned()
        manifest = _document(manifest_bytes, "program manifest", 1024)
        expected = {"schema": "pllm.fss.channel.program.v1", "contract": hashlib.sha256(contract_bytes).hexdigest(),
                    "input_digest": original_hash.hexdigest(), "profile": policy.numeric_profile,
                    "initial": rows, "selections": outputs, "vocabulary": record["vocabulary"]}
        if (set(manifest) != {*expected, "source", "program"}
                or any(manifest.get(k) != v for k, v in expected.items())
                or not _pin(manifest["source"]) or not _pin(manifest["program"])):
            raise FssSourceError("FuseFSS native program manifest differs from original source/contract")
        _cancelled(cancelled)
        descriptor = {"procedure": _TABLE_PROCEDURE, "tables": tables,
                      "semantic_coefficient_profile": "pllm.numeric.rope.q30.libm.v1" if tables else None,
                      "numeric_override": "D13:F32-to-Q12;split-half;per-product-floor" if tables else None}
        descriptor["sha256"] = hashlib.sha256(b"pllm.fss.public-f32-rotary-source.v1\0" + io._canonical(descriptor)).hexdigest()
        if _custody is not None:
            _custody.begin()
        loaded = LoadedFssSource(source, contract_bytes, program, manifest_bytes, io._canonical(descriptor))
        if _custody is not None:
            _custody.acquired(3, loaded, replaces=2)
        return loaded
    except BaseException:
        try:
            notify_failure_once()
        finally:
            if _custody is None and program is not None:
                program.close()
        raise
    finally:
        try:
            try:
                if _custody is None and builder is not None:
                    builder.close()
            finally:
                if _custody is None and store is not None:
                    store.clear_cache()
        except BaseException:
            notify_failure_once()
            raise


admit_source = resolve_client_source

__all__ = ["FrozenFssSource", "FssSourceError", "LoadedFssSource", "admit_source",
           "describe_source", "load_role_source", "resolve_client_source"]
