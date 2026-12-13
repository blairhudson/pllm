"""Generated source bytes only; independent integer and real-valued RMSNorm checks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from decimal import Decimal, localcontext
from errno import EBADF
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
import os
import struct
from threading import Event

import numpy as np
import pytest
from safetensors.numpy import save_file

from benchmarks.research import sigma_source_rmsnorm
from benchmarks.research.sigma_gate_up_envelope import coefficient_row
from benchmarks.research.sigma_source_rmsnorm import (
    SHARD, _admit_generated_projection, _bf16_code, _matrix_pin, _open_projection_source,
)
from pllm.runtime import checkpoint_shards, rms_norm_source_reference, source_io
from pllm.runtime._authenticated_safetensors import _Bf16RowBinding, _Bf16RowRequest, _Bf16RowSpan
from pllm.runtime._authenticated_source_file import _AuthenticatedSourceFile
from pllm.runtime.rms_norm_source_reference import (
    NormEpsilonError, NormGateUpPin, NormHandoffPin, NormMatrixPin, NormProducerPin, NormProjectionPhase,
    NormProjectionPin, NormSourceError, NormSourcePin, ProjectionInputBounds,
    admit_rms_norm_source,
)
from pllm.runtime.safetensors_store import SafeTensorStore, TensorStoreError
from pllm.sources import _tiny_model_config


WIDTH = 896
Q = 4096
WEIGHT = "model.layers.1.input_layernorm.weight"
SITE = "layer.1.input_norm"
CUSTODY = "public:dealer,evaluator-0,evaluator-1"


def test_projection_derivation_uses_only_the_authenticated_shard(tmp_path):
    locked = tmp_path / SHARD
    original = tmp_path / "publisher-blob"
    redirect = tmp_path / "redirect.safetensors"
    header = b'{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
    prefix = len(header).to_bytes(8, "little") + header
    trusted, substituted = b"\x80\x3f", b"\x00\x40"
    original.write_bytes(prefix + trusted)
    redirect.write_bytes(prefix + substituted)
    locked.symlink_to(original)
    (tmp_path / "arbitrary.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": redirect.name}})
    )
    assert SafeTensorStore(tmp_path).read_float_vector_bytes("x", width=1, dtype="BF16") == substituted
    pins = dict(digest=hashlib.sha256(prefix + trusted).digest(), size=len(prefix) + 2,
                tensor_count=1, header_limit=len(header), shapes={"x": (1,)})
    with _open_projection_source(tmp_path, **pins) as store:
        assert store.read_float_vector_bytes("x", width=1, dtype="BF16") == trusted

    with pytest.raises(ValueError, match="locked shard path changed"):
        with _open_projection_source(tmp_path, **pins) as store:
            locked.unlink()
            locked.symlink_to(redirect)
            assert store.read_float_vector_bytes("x", width=1, dtype="BF16") == trusted

    with pytest.raises(RuntimeError, match="whole SHA-256 mismatch"):
        with _open_projection_source(tmp_path, **pins):
            pytest.fail("redirected shard passed authentication")


def _pin(config, raw, *, dtype="BF16", weight=WEIGHT, site=SITE):
    source, revision = "fixture/generated-qwen2-norm", "a" * 40
    config_hash, tensor_hash = [hashlib.sha256(data).hexdigest() for data in (config, raw)]
    manifest = (
        f'["{source}","{revision}","{site}","{weight}",[896],"{dtype}",'
        f'"{config_hash}","{tensor_hash}","{CUSTODY}",'
        '"signed-i16-le-floor-q12","nearest-ties-even-sum-q24"]'
    )
    commitment = hashlib.sha256(b"pllm.rms-norm-source-reference.v1\0" + manifest.encode()).hexdigest()
    return NormSourcePin(source, revision, site, weight, dtype, CUSTODY,
                         config_hash, tensor_hash, commitment)


def _fixture(tmp_path, *, dtype="BF16", epsilon=b"1.000000e-6", values=None,
             actual_key=WEIGHT, model_dtype="bfloat16", intermediate_size=4864):
    config = _tiny_model_config()
    config.update(hidden_size=WIDTH, num_hidden_layers=2, num_attention_heads=14,
                  num_key_value_heads=2, head_dim=64, intermediate_size=intermediate_size,
                  rms_norm_eps="epsilon-token", torch_dtype=model_dtype)
    config = json.dumps(config).encode().replace(b'"epsilon-token"', epsilon)
    if values is None:
        values = np.resize([1, -1 / 8192, 1 / 8192, -8, 0.0, -0.0, 1.125], WIDTH)
    tensor = np.asarray(values, dtype={"BF16": "bfloat16", "F32": "<f4", "F16": "<f2"}[dtype])
    raw = tensor.tobytes()
    (tmp_path / "config.json").write_bytes(config)
    save_file({actual_key: tensor}, tmp_path / "model.safetensors")
    return config, raw


def _handoff(pin, *, predecessor="layer.0.mlp_residual", guard=15032, gamma=None):
    if gamma is None:
        expected = (4096, -1, 0, -32768, 0, 0, 4608)
        gamma = struct.pack("<896h", *(expected[i % len(expected)] for i in range(WIDTH)))
    manifest = (
        f'["{pin.commitment}","{predecessor}",{guard},"fp32-rms-bf16-before-gamma-bf16-after",'
        f'"signed-floor-q12-before-gamma-signed-floor-q12-after","{hashlib.sha256(gamma).hexdigest()}"]'
    )
    digest = hashlib.sha256(b"pllm.rms-norm-source-handoff.v1\0" + manifest.encode()).hexdigest()
    return NormHandoffPin(predecessor, digest)


def test_handoff_binds_residual_producer_and_ordered_arithmetic(tmp_path):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    handoff = _handoff(pin)
    reference = admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin, handoff=handoff)
    assert reference.handoff == handoff
    assert reference.rounded_epsilon_energy == 15032


@pytest.mark.parametrize(("fault", "error"), [
    (None, None),
    ("swapped", "semantic contract"),
    ("decode", "semantic contract"),
    ("layout", "matrix shape or encoding"),
    ("raw", "raw gate/up row"),
    ("quantized", "ordered Q12"),
    ("gate-limit", "gate/up Q24 dot"),
    ("up-limit", "gate/up Q24 dot"),
])
def test_generated_post_norm_gate_up_pins_read_only_complete_row_zero(
    tmp_path, monkeypatch, fault, error,
):
    weight = "model.layers.0.post_attention_layernorm.weight"
    site = "layer.0.post_norm"
    # Original coefficients must survive BF16 encoding before Q12 quantization.
    gamma_codes = (13312, -32768, 4096, -2048, 0, 1, -1, 4096) * (WIDTH // 8)
    config, raw_gamma = _fixture(tmp_path, actual_key=weight, values=np.array(gamma_codes) / Q)
    source = _pin(config, raw_gamma, weight=weight, site=site)
    handoff = _handoff(source, predecessor="layer.0.attention_residual",
                       gamma=struct.pack("<896h", *gamma_codes))
    sites = tuple(f"layer.0.{name}" for name in ("gate_proj", "up_proj", "silu", "gated_multiply"))
    tensors = {weight: np.frombuffer(raw_gamma, dtype="bfloat16")}
    pins = []
    expected_rows = []
    for branch, tiles, lane in (("gate", (2, -3, 4, -6), 159 + (fault == "gate-limit")),
                                ("up", (-8, 10, -11, 13), -236 - (fault == "up-limit"))):
        key = f"model.layers.0.mlp.{branch}_proj.weight"
        codes = coefficient_row(tiles, lane)
        packed = struct.pack("<896h", *codes)
        expected_rows.append(packed)
        matrix = np.zeros((4864, WIDTH), dtype="bfloat16")
        matrix[0] = np.asarray(codes) / Q
        matrix[1, 0] = np.nan  # A different row is outside the admitted Q12 domain.
        pins.append(NormMatrixPin(
            key, matrix.shape, "BF16", hashlib.sha256(matrix[0].tobytes()).hexdigest(),
            hashlib.sha256(packed).hexdigest(), "output-input",
        ))
        if branch == "gate" and fault == "raw":
            matrix[0, 0] = 3 / Q
        tensors[key] = matrix
    if fault == "swapped":
        pins.reverse()
    if fault == "layout":
        pins[0] = replace(pins[0], layout="input-tile-256-output-input")
    if fault == "quantized":
        pins[0] = replace(pins[0], q12_sha256="0" * 64)
    manifest = [
        handoff.commitment, "signed-i16-le-floor-q12",
        "public-row-0:ordered-gate-up:signed-q12-dot-q24-no-floor",
        ["prefill", "decode"], sites, *map(asdict, pins),
    ]
    digest = hashlib.sha256(
        b"pllm.rms-norm-gate-up-source.v1\0" + json.dumps(manifest, separators=(",", ":")).encode()
    ).hexdigest()
    pin = NormGateUpPin(*pins, sites, digest)
    if fault == "decode":
        plan = rms_norm_source_reference.lower_model(config, batch=1, max_input_tokens=2,
                                                      max_new_tokens=1).to_dict()
        product_op = next(op for op in plan["decode"]["operations"] if op["id"] == sites[-1])
        product_op["inputs"].reverse()

        class ReorderedDecode:
            def to_dict(self):
                return plan

        monkeypatch.setattr(rms_norm_source_reference, "lower_model", lambda *a, **k: ReorderedDecode())

    save_file(tensors, tmp_path / SHARD)
    shard = (tmp_path / SHARD).read_bytes()
    reads = []
    read_verified = _AuthenticatedSourceFile.read_verified

    def track(owner, offset, count, **kwargs):
        reads.append((offset, count))
        return read_verified(owner, offset, count, **kwargs)

    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", track)
    header_size = int.from_bytes(shard[:8], "little")
    with _open_projection_source(
        tmp_path, digest=hashlib.sha256(shard).digest(), size=len(shard),
        tensor_count=len(tensors), header_limit=header_size, shapes={weight: (WIDTH,)},
        row_shapes={item.weight: item.shape for item in pins},
    ) as store:
        reads.clear()
        if error is not None:
            with pytest.raises(NormSourceError, match=error):
                admit_rms_norm_source(config, store, source, handoff=handoff, gate_up=pin)
            if fault in {"swapped", "decode", "layout"}:
                assert not reads
        else:
            reference = admit_rms_norm_source(config, store, source, handoff=handoff, gate_up=pin)
            assert reference.gate_up.rows_q12_le == tuple(expected_rows)
            assert reference.gate_up.bounds_q24 == ((-804503136, 804504392), (-2147156368, 2147154544))
            header = json.loads(shard[8:8 + header_size])
            assert reads == [
                (8 + header_size + header[key]["data_offsets"][0], 2 * WIDTH)
                for key in (weight, pins[0].weight, pins[1].weight)
            ]


def _producer(handoff, **overrides):
    fields = dict(
        attention_residual="layer.0.attention_residual",
        attention_inputs=("token_lookup", "layer.0.o_proj"),
        down_projection="layer.0.down_proj",
        down_input="layer.0.gated_multiply",
        down_weight="model.layers.0.mlp.down_proj.weight",
        down_shape=(896, 4864),
        dot_shift=0,
        cast_order="signed-q12-by-q12-dot-q24-add-q24-floor-to-q12",
    )
    fields.update(overrides)
    manifest = json.dumps([handoff.commitment, *fields.values()], separators=(",", ":")).encode()
    digest = hashlib.sha256(b"pllm.rms-norm-source-producer.v1\0" + manifest).hexdigest()
    return NormProducerPin(**fields, commitment=digest)


def test_handoff_binds_ordered_residual_and_down_projection(tmp_path):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    handoff = _handoff(pin)
    handoff = replace(handoff, producer=_producer(handoff))
    reference = admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin, handoff=handoff)
    assert reference.handoff == handoff


def _sign_projection(handoff, pin):
    manifest = [handoff.producer.commitment, SITE, pin.quantizer, pin.profile,
                asdict(pin.o), asdict(pin.down), [asdict(phase) for phase in pin.phases]]
    return replace(pin, commitment=hashlib.sha256(
        b"pllm.rms-norm-projection-certificate.v1\0"
        + json.dumps(manifest, separators=(",", ":")).encode(),
    ).hexdigest())


def _projection_fixture(tmp_path, *, o_values=(2 / Q, -1 / Q), same_shape=False):
    inputs = WIDTH if same_shape else 257
    o_column = 256 if same_shape else 1
    config, gamma = _fixture(tmp_path, intermediate_size=inputs)
    source = _pin(config, gamma)
    handoff = _handoff(source)
    handoff = replace(handoff, producer=_producer(handoff, down_shape=(WIDTH, inputs)))
    o_key = "model.layers.0.self_attn.o_proj.weight"
    down_key = handoff.producer.down_weight
    o = np.zeros((WIDTH, WIDTH), dtype="bfloat16")
    o[0, [0, o_column]] = o_values
    down = np.zeros((WIDTH, inputs), dtype="bfloat16")
    down[1, 0], down[1, 256] = -1 / (2 * Q), 3 / Q
    down[2, :16] = 4
    save_file({WEIGHT: np.frombuffer(gamma, dtype="bfloat16"), o_key: o, down_key: down},
              tmp_path / "model.safetensors")

    o_codes = bytearray(o.size * 2)
    for column, value in zip((0, o_column), o_values, strict=True):
        struct.pack_into("<h", o_codes, 2 * column, math.floor(value * Q))
    # Native down order traverses the complete first tile, then row 1 of tile 2.
    down_codes = bytearray(down.size * 2)
    struct.pack_into("<h", down_codes, 256 * 2, -1)
    struct.pack_into("<16h", down_codes, 2 * 256 * 2, *([4 * Q] * 16))
    struct.pack_into("<h", down_codes, (WIDTH * 256 + min(256, inputs - 256)) * 2, 3)
    o_pin = NormMatrixPin(o_key, o.shape, "BF16", hashlib.sha256(o.tobytes()).hexdigest(),
                          hashlib.sha256(o_codes).hexdigest(), "output-input")
    down_pin = NormMatrixPin(down_key, down.shape, "BF16", hashlib.sha256(down.tobytes()).hexdigest(),
                             hashlib.sha256(down_codes).hexdigest(), "input-tile-256-output-input")
    phases = tuple(NormProjectionPhase(
        phase, "layer.0.o_proj", "layer.0.attention_hidden", "token_lookup",
        "layer.0.down_proj", "layer.0.gated_multiply",
    ) for phase in ("prefill", "decode"))
    pin = NormProjectionPin(o_pin, down_pin, phases, "signed-i16-le-floor-q12",
                            "ring50-o-skip-q24:ring40-gated-down-q24:retained-signed-floor-q12-v1", "")
    return config, source, handoff, _sign_projection(handoff, pin)


def test_projection_certificate_checks_stats_and_exact_signed_endpoints(tmp_path):
    config, source, handoff, pin = _projection_fixture(tmp_path)
    result = admit_rms_norm_source(config, SafeTensorStore(tmp_path), source,
                                   handoff=handoff, projections=pin).projections
    assert result.o_rows[:2] == ((-1, 2), (0, 0))
    assert result.down_rows[:3] == ((0, 0), (-1, 3), (0, 16 * 4 * Q))

    def bounds(context):
        return result.q12_ranges(context=context, skip=(0, 0), gate_bound=1, up_bound=1)

    assert bounds((-3, 5))[:2] == ((-1, 0), (-4, 4))
    for endpoint in (-(1 << 31), (1 << 31) + 4095):
        assert bounds((endpoint, endpoint))[0] == (endpoint // Q,) * 2
    for endpoint in (-(1 << 31) - 1, (1 << 31) + 4096):
        with pytest.raises(NormSourceError, match="retained Q12 floor"):
            bounds((endpoint, endpoint))
    for endpoint in (-(1 << 26), 1 << 26):
        with pytest.raises(NormSourceError, match="retained residual"):
            result.q12_ranges(context=(0, 0), skip=(endpoint, endpoint),
                              gate_bound=1, up_bound=1)
    # The down dot reaches the strict quarter-ring boundary, still inside
    # the native signed dot envelope.
    with pytest.raises(NormSourceError, match="retained down"):
        result.q12_ranges(context=(0, 0), skip=(0, 0), gate_bound=16, up_bound=16)


def test_candidate_pin_derivation_matches_independent_fixture_bytes(tmp_path):
    _, _, _, pin = _projection_fixture(tmp_path)
    store = SafeTensorStore(tmp_path)
    for matrix, tiled in ((pin.o, False), (pin.down, True)):
        assert _matrix_pin(store, matrix.weight, matrix.shape, tiled=tiled) == matrix
    assert _bf16_code(0x8001) == -1  # Negative subnormal floors down.
    assert _bf16_code(0x8000) == 0   # Raw hash, not Q12 bytes, binds signed zero.
    assert _bf16_code(0xC100) == -32768
    for word in (0x4100, 0x7F80, 0x7FC1):
        with pytest.raises(ValueError):
            _bf16_code(word)


@pytest.fixture
def generated_projection(tmp_path, monkeypatch):
    # Same-shaped matrices make a cross-role swap distinguishable only by binding/content.
    config, source, handoff, pin = _projection_fixture(tmp_path, same_shape=True)
    shape = (896, 896)
    o_name, down_name = "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"
    inventory = ((WEIGHT, (896,), "BF16"), (o_name, shape, "BF16"), (down_name, shape, "BF16"))
    o = _Bf16RowSpan("layer.0.o_proj", "decode", "weight", o_name, "BF16-LE-C", shape, 0, 1)
    down = _Bf16RowSpan("layer.0.down_proj", "decode", "weight", down_name,
                        "BF16-LE-C", shape, 1, 1)
    # Frozen config, projection certificate, and shard pins; never derived from
    # the shard under test. The shard SHA also matches a literal LE reconstruction.
    binding = _Bf16RowBinding(
        "a" * 40, bytes.fromhex("2efdc26b94ce1cc334ce50edec81de16b6a39a5501ba698979df74821c933d2d"),
        bytes.fromhex("3c9fe39e10f54b5878bacffae61fa3bc9b391fd8ef7ee7fabe158e37dd3b113a"),
        SHARD, 3213384, bytes.fromhex("9c8393f3312185ba519f6ebd40c2ed194a07cd2b585f31f34787126870ddc50d"),
        inventory, (o, down),
    )
    # Generated semantic input for admission; no native lowering in this test.
    def phase_plan(batch_tokens):
        output = [1, batch_tokens, WIDTH]

        def op(name, operator, *inputs, **attrs):
            return dict(id=name, operator=operator, inputs=list(inputs), attributes=attrs,
                        output_shape=output)

        return {"operations": [
            op("token_lookup", "embedding"),
            op("layer.0.attention_hidden", "attention"),
            op("layer.0.o_proj", "linear", "layer.0.attention_hidden", weight=pin.o.weight),
            op("layer.0.attention_residual", "residual_add", "token_lookup", "layer.0.o_proj"),
            op("layer.0.gated_multiply", "multiply"),
            op("layer.0.down_proj", "linear", "layer.0.gated_multiply", weight=pin.down.weight),
            op("layer.0.mlp_residual", "residual_add", "layer.0.attention_residual", "layer.0.down_proj"),
            op(SITE, "rms_norm", "layer.0.mlp_residual", weight=WEIGHT,
               weight_offset=0, epsilon="1.000000e-6"),
        ]}

    class GeneratedPlan:
        def to_dict(self):
            return {"prefill": phase_plan(2), "decode": phase_plan(1)}

    monkeypatch.setattr(rms_norm_source_reference, "lower_model", lambda *_a, **_kw: GeneratedPlan())
    options = dict(digest=binding.shard_sha256, size=binding.shard_size, tensor_count=3,
                   header_limit=320, shapes={name: dims for name, dims, _ in inventory},
                   generated_row_binding=binding)
    return config, source, handoff, pin, options


@pytest.mark.parametrize("fault", [None, "phase", "producer", "cross_role", "foreign_reference"])
def test_generated_projection_source_checks_authenticated_o_and_down_rows(
    tmp_path, monkeypatch, generated_projection, fault,
):
    config, source, handoff, pin, options = generated_projection
    binding = options["generated_row_binding"]
    o, down = binding.spans
    if fault == "cross_role":
        binding = replace(binding, spans=(replace(o, name=down.name), replace(down, name=o.name)))
        options["generated_row_binding"] = binding
    if fault in ("phase", "producer"):
        override = {"phase": "prefill"} if fault == "phase" else {"o": down.operation}
        phases = (pin.phases[0], replace(pin.phases[1], **override))
        pin = _sign_projection(handoff, replace(pin, phases=phases))
    if fault == "foreign_reference":
        foreign = _admit_generated_projection(
            tmp_path, config, source, handoff=handoff, projections=pin, **options,
        )
        # Change a coefficient outside the selected rows, preserving shape and the
        # four probed words. Re-pin only the shard, leaving the full matrix pins intact.
        shard = tmp_path / SHARD
        raw = bytearray(shard.read_bytes())
        header_size = options["header_limit"]
        header = json.loads(raw[8:8 + header_size])
        offset = 8 + header_size + header[o.name]["data_offsets"][0] + 2 * 896
        struct.pack_into("<H", raw, offset, 0x3A00)
        shard.write_bytes(raw)
        digest = hashlib.sha256(raw).digest()
        options.update(digest=digest, generated_row_binding=replace(binding, shard_sha256=digest))

    opens, retired, published = [], [], []
    open_fd, close, consume = os.open, _AuthenticatedSourceFile.close, _Bf16RowRequest.consume

    def track_open(path, *args, **kwargs):
        opens.append(path)
        return open_fd(path, *args, **kwargs)

    def track_close(owner):
        retired.append(close(owner))
        return retired[-1]

    def track_bundle(request, *args, **kwargs):
        assert retired == [True]  # Full reader retired before row bundle.
        frames = consume(request, *args, **kwargs)
        assert retired == [True, True]
        published.append(frames)
        return frames

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(_AuthenticatedSourceFile, "close", track_close)
    monkeypatch.setattr(_Bf16RowRequest, "consume", track_bundle)

    def admit():
        return _admit_generated_projection(
            tmp_path, config, source, handoff=handoff, projections=pin, **options,
        )

    if fault in ("phase", "producer"):
        with pytest.raises(NormSourceError, match="projection producer differs from its decode pin"):
            admit()
        assert not opens and not retired and not published
    elif fault == "cross_role":
        with pytest.raises(ValueError, match="binding differs"):
            admit()
        assert len(opens) == 1 and retired == [True] and not published
    elif fault == "foreign_reference":
        with _open_projection_source(tmp_path, **options) as store:
            assert not hasattr(store, "check_generated_rows")
            assert not hasattr(store, "admit_generated_projection")
        with pytest.raises(TypeError):
            _admit_generated_projection(tmp_path, foreign, **options)
        assert not opens and not published
        with pytest.raises(NormSourceError, match="projection.*bytes differ"):
            admit()
        assert len(opens) == 1 and retired == [True] and not published
    else:
        reference = admit()
        assert reference.projections.o_rows[0] == (-1, 2)
        assert reference.projections.down_rows[1] == (-1, 3)
        assert len(opens) == 2 and len(published) == 1
        row_o, row_down = published[0]
        assert row_o[:2] == b"\x00\x3a" and row_o[512:514] == b"\x80\xb9"
        assert row_down[:2] == b"\x00\xb9" and row_down[512:514] == b"\x40\x3a"


@pytest.mark.parametrize("change", ["retarget", "replace_link", "replace_target"])
def test_generated_projection_rejects_lock_change_after_word_check(
    tmp_path, monkeypatch, generated_projection, change,
):
    config, source, handoff, pin, options = generated_projection
    logical = tmp_path / SHARD
    blob, other = tmp_path / "fixture-blob", tmp_path / "other-blob"
    logical.rename(blob)
    other.write_bytes(blob.read_bytes())
    logical.symlink_to(blob.name)
    checked, published = [], []
    check_words = sigma_source_rmsnorm._check_generated_projection_words

    def change_lock(frames):
        check_words(frames)
        if change == "replace_target":
            other.replace(blob)
        else:
            # Create the new link before retiring the old one so identities cannot overlap.
            replacement = tmp_path / "replacement-link"
            replacement.symlink_to((blob if change == "replace_link" else other).name)
            replacement.replace(logical)
        checked.append(True)

    monkeypatch.setattr(sigma_source_rmsnorm, "_check_generated_projection_words", change_lock)
    with pytest.raises(ValueError, match="locked shard path changed"):
        published.append(_admit_generated_projection(
            tmp_path, config, source, handoff=handoff, projections=pin, **options,
        ))
    assert checked == [True] and not published


def test_generated_projection_refuses_foreign_thread_before_paused_first_open(
    tmp_path, monkeypatch, generated_projection,
):
    _, _, _, _, options = generated_projection
    attempted_or_finished, context_exited = Event(), Event()
    opens = []

    def paused_open(path, *_args, **_kwargs):
        opens.append(path)
        attempted_or_finished.set()
        assert context_exited.wait(timeout=5)
        pytest.fail("foreign reader reached first shard open")

    def foreign_read(store):
        try:
            return store.read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16")
        finally:
            attempted_or_finished.set()

    monkeypatch.setattr(os, "open", paused_open)
    scope = _open_projection_source(tmp_path, **options)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(TensorStoreError, match="owner thread"):
            pool.submit(scope.__enter__).result(timeout=5)
        try:
            with scope as store:
                with pytest.raises(TensorStoreError, match="owner thread"):
                    pool.submit(scope.__exit__, None, None, None).result(timeout=5)
                future = pool.submit(foreign_read, store)
                assert attempted_or_finished.wait(timeout=5)
        finally:
            context_exited.set()
        with pytest.raises(TensorStoreError, match="owner thread"):
            future.result(timeout=5)
    assert not opens


@pytest.mark.parametrize("stage", ["eager_open", "lazy_open", "read", "close"])
def test_projection_context_refuses_reentrant_exit_and_retires_descriptor(
    tmp_path, monkeypatch, generated_projection, stage,
):
    _, _, _, _, options = generated_projection
    if stage == "eager_open":
        options.pop("generated_row_binding")
    expected = SafeTensorStore(tmp_path).read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16")
    scope = _open_projection_source(tmp_path, **options)
    fd_open, pread, close = os.open, os.pread, os.close
    descriptors, refused = [], []
    reading_gamma = False

    def attempt_exit():
        # Model an audit callback at the descriptor boundary without installing
        # a process-wide hook.
        with pytest.raises(TensorStoreError, match="operation already in progress"):
            scope.__exit__(None, None, None)
        refused.append(stage)

    def on_open(path, *args, **kwargs):
        if stage in ("eager_open", "lazy_open"):
            attempt_exit()
        fd = fd_open(path, *args, **kwargs)
        descriptors.append(fd)
        return fd

    def on_read(fd, length, offset):
        if stage == "read" and reading_gamma and not refused:
            attempt_exit()
        return pread(fd, length, offset)

    def on_close(fd):
        if stage == "close" and fd in descriptors:
            attempt_exit()
        return close(fd)

    monkeypatch.setattr(os, "open", on_open)
    monkeypatch.setattr(os, "pread", on_read)
    monkeypatch.setattr(os, "close", on_close)
    with scope as store:
        if stage == "read":
            # Open and parse first; the callback then fires during a tensor read.
            assert store.read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16") == expected
        reading_gamma = True
        assert store.read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16") == expected
        assert len(descriptors) == 1
        os.fstat(descriptors[0])
    assert refused == [stage]
    with pytest.raises(OSError) as retired:
        os.fstat(descriptors[0])
    assert retired.value.errno == EBADF
    with pytest.raises(TensorStoreError, match="store is closed"):
        store.read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16")


@pytest.mark.parametrize("state", ["unused", "opened", "body_error", "header_error"])
def test_generated_projection_store_cannot_open_or_read_after_retirement(
    tmp_path, monkeypatch, generated_projection, state,
):
    _, _, _, _, options = generated_projection
    if state == "header_error":
        options["tensor_count"] += 1

    def read(store):
        return store.read_float_vector_bytes(WEIGHT, width=WIDTH, dtype="BF16")

    if state == "body_error":
        with pytest.raises(RuntimeError, match="fixture body failure"):
            with _open_projection_source(tmp_path, **options) as escaped:
                assert len(read(escaped)) == 2 * WIDTH
                raise RuntimeError("fixture body failure")
    else:
        with _open_projection_source(tmp_path, **options) as escaped:
            if state == "opened":
                assert len(read(escaped)) == 2 * WIDTH
            elif state == "header_error":
                with pytest.raises(ValueError, match="tensor cardinality differs"):
                    read(escaped)
                with pytest.raises(TensorStoreError, match="store is closed"):
                    read(escaped)

    def unexpected_io(*_args, **_kwargs):
        pytest.fail("retired store attempted source I/O")

    monkeypatch.setattr(os, "open", unexpected_io)
    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", unexpected_io)
    with pytest.raises(TensorStoreError, match="store is closed"):
        read(escaped)
    with pytest.raises(TensorStoreError, match="store is closed"):
        escaped.read_float_matrix_row_bytes(WEIGHT, shape=(WIDTH,), dtype="BF16", row=0)


def test_projection_certificate_refuses_intermediate_overrun_even_when_sum_fits(tmp_path):
    config, source, handoff, pin = _projection_fixture(tmp_path, o_values=(1, 1))
    result = admit_rms_norm_source(config, SafeTensorStore(tmp_path), source,
                                   handoff=handoff, projections=pin).projections
    context, skip = 1 << 35, -(1 << 36)
    assert context * (2 * Q) + Q * skip == 0
    with pytest.raises(NormSourceError, match="O dot outside"):
        result.q12_ranges(context=(context, context), skip=(skip, skip), gate_bound=1, up_bound=1)


def test_ordered_projection_bounds_match_integer_oracle_where_uniform_bounds_fail(tmp_path):
    config, source, handoff, pin = _projection_fixture(tmp_path)
    reference = admit_rms_norm_source(config, SafeTensorStore(tmp_path), source,
                                      handoff=handoff, projections=pin).projections
    phase = pin.phases[1]
    big = 1 << 31
    context = ProjectionInputBounds(
        pin.commitment, phase.phase, phase.context,
        ((big, big + 2), (2 * big + 1, 2 * big + 3)) + ((0, 0),) * (WIDTH - 2),
    )
    skip = ProjectionInputBounds(
        pin.commitment, phase.phase, phase.skip, ((-2, -1),) + ((0, 0),) * (WIDTH - 1),
    )
    actual = reference.ordered_q12_ranges(phase="decode", context=context, skip=skip,
                                          gate_bound=1, up_bound=1)
    # Independent oracle: enumerate each relevant corner using the fixture's
    # integer coefficients, without using row stats or interval helpers.
    row0 = [(2 * c0 - c1 + Q * s) // Q
            for c0, c1, s in product(*context.lanes[:2], skip.lanes[0])]
    row1 = [(-g0 + 3 * g256) // Q for g0, g256 in product((-Q, Q), repeat=2)]
    row2 = [sum(4 * Q * g for g in values) // Q for values in ((-Q,) * 16, (Q,) * 16)]
    assert actual == tuple((min(row), max(row)) for row in (row0, row1, row2)) + (
        (0, 0),
    ) * (WIDTH - 3)
    with pytest.raises(NormSourceError, match="retained Q12 floor"):
        reference.q12_ranges(context=(0, 2 * big + 3), skip=(-2, 0), gate_bound=1, up_bound=1)

    for wrong in (
        None,
        replace(context, phase="prefill"),
        replace(context, producer=phase.gated),
        replace(context, projection_commitment="0" * 64),
        replace(context, lanes=context.lanes[:-1]),
    ):
        with pytest.raises(NormSourceError, match="ordered projection input binding"):
            reference.ordered_q12_ranges(phase="decode", context=wrong, skip=skip,
                                         gate_bound=1, up_bound=1)
    with pytest.raises(NormSourceError, match="ordered projection input outside"):
        reference.ordered_q12_ranges(
            phase="decode", context=context, skip=replace(skip, lanes=((2, 1),) + skip.lanes[1:]),
            gate_bound=1, up_bound=1,
        )


@pytest.mark.parametrize("override", [{"phase": "prefill"}, {"o": "layer.0.down_proj"}])
def test_projection_certificate_refuses_wrong_phase_or_producer_with_same_digests(tmp_path, override):
    config, source, handoff, pin = _projection_fixture(tmp_path)
    wrong = replace(pin, phases=(pin.phases[0], replace(pin.phases[1], **override)))
    wrong = _sign_projection(handoff, wrong)
    assert (wrong.o, wrong.down) == (pin.o, pin.down)
    with pytest.raises(NormSourceError, match="projection producer differs from its decode pin"):
        admit_rms_norm_source(config, object(), source, handoff=handoff, projections=wrong)


@pytest.mark.parametrize("field", ["raw_sha256", "q12_sha256", "layout"])
def test_projection_certificate_refuses_changed_matrix_contract(tmp_path, field):
    config, source, handoff, pin = _projection_fixture(tmp_path)
    wrong = replace(pin, down=replace(pin.down, **{field: "0" * 64}))
    with pytest.raises(NormSourceError, match="projection"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), source, handoff=handoff,
                              projections=_sign_projection(handoff, wrong))


def test_producer_rejects_decode_only_residual_reordering(tmp_path, monkeypatch):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    handoff = _handoff(pin)
    plan = rms_norm_source_reference.lower_model(
        config, batch=1, max_input_tokens=2, max_new_tokens=1,
    ).to_dict()
    residual = next(op for op in plan["decode"]["operations"] if op["id"] == handoff.predecessor)
    residual["inputs"].reverse()

    class ReorderedPlan:
        def to_dict(self):
            return plan

    monkeypatch.setattr(rms_norm_source_reference, "lower_model", lambda *a, **kw: ReorderedPlan())
    with pytest.raises(NormSourceError, match="semantic producer"):
        admit_rms_norm_source(
            config, SafeTensorStore(tmp_path), pin,
            handoff=replace(handoff, producer=_producer(handoff)),
        )


@pytest.mark.parametrize("override, message", [
    ({"attention_inputs": ("layer.0.o_proj", "token_lookup")}, "semantic producer"),
    ({"down_projection": "layer.0.o_proj"}, "semantic producer"),
    ({"down_input": "layer.0.silu"}, "semantic producer"),
    ({"down_weight": "foreign.weight"}, "semantic producer"),
    ({"down_shape": (4864, 896)}, "semantic producer"),
    ({"cast_order": "truncation-toward-zero"}, "cast order"),
    ({"dot_shift": 1}, "cast order"),
    ({}, "producer commitment"),
])
def test_producer_refuses_unproven_edges_and_casts_before_tensor_read(tmp_path, override, message):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    handoff = _handoff(pin)
    producer = _producer(handoff, **override)
    if not override:
        producer = replace(producer, commitment="0" * 64)

    class NoTensorReads:
        def read_float_vector_bytes(self, *args, **kwargs):
            pytest.fail("producer must refuse before any tensor read")

    with pytest.raises(NormSourceError, match=message):
        admit_rms_norm_source(config, NoTensorReads(), pin,
                              handoff=replace(handoff, producer=producer))


def test_handoff_rejects_another_residual_even_with_valid_digest(tmp_path):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    handoff = _handoff(pin, predecessor="layer.0.attn_residual")
    with pytest.raises(NormSourceError, match="predecessor"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin, handoff=handoff)


@pytest.mark.parametrize("tensor_dtype,model_dtype", [("BF16", "float32"), ("F32", "bfloat16")])
def test_handoff_rejects_unsupported_cast_source(tmp_path, tensor_dtype, model_dtype):
    config, raw = _fixture(tmp_path, dtype=tensor_dtype, model_dtype=model_dtype)
    pin = _pin(config, raw, dtype=tensor_dtype)
    with pytest.raises(NormSourceError, match="cast order"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin, handoff=_handoff(pin))


@pytest.mark.parametrize("substitution", [{"guard": 1}, {"gamma": bytes(2 * WIDTH)}])
def test_handoff_rejects_numeric_substitution(tmp_path, substitution):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    with pytest.raises(NormSourceError, match="handoff commitment"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin,
                              handoff=_handoff(pin, **substitution))


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
def test_generated_import_binds_original_bytes_and_floor_order(tmp_path, dtype):
    config, raw = _fixture(tmp_path, dtype=dtype)
    pin = _pin(config, raw, dtype=dtype)
    profile = admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin)
    assert profile.pin.source == "fixture/generated-qwen2-norm"
    # Independent nearest rounding proof from the decimal source token.
    numerator, denominator = WIDTH * 16777216, 1000000
    expected, remainder = divmod(numerator, denominator)
    assert 2 * remainder < denominator
    assert profile.exact_epsilon_energy == Fraction(numerator, denominator)
    assert profile.rounded_epsilon_energy == expected == 15032
    expected_codes = (4096, -1, 0, -32768, 0, 0, 4608)
    assert profile.gamma_q12_le == b"".join(
        struct.pack("<h", expected_codes[index % len(expected_codes)]) for index in range(WIDTH)
    )


def test_admitted_store_preserves_raw_bytes_and_read_custody(tmp_path):
    config, raw = _fixture(tmp_path)
    filename = "model.safetensors"
    path = tmp_path / filename
    identity = source_io._checkpoint_identity(path)
    specs = checkpoint_shards.parse_shards(
        [(filename, identity)],
        file_size=lambda entry: entry[9],
        read_range=lambda name, entry, offset, size: source_io._read_range(
            tmp_path / name, entry, offset, size
        ),
        read_index=None,
        parse_json=lambda data, *_: json.loads(data),
        validate_shape=lambda key, shape: key == WEIGHT and shape == [WIDTH],
        tensor_count=1,
        max_rank=1,
        header_limit=1024,
        metadata_limit=1024,
        fail=ValueError,
    )
    pin = _pin(config, raw)
    store = checkpoint_shards._AdmittedTensorStore(tmp_path, {filename: identity}, specs)
    expected = admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin)
    assert admit_rms_norm_source(config, store, pin) == expected
    from pllm.runtime.delegated_source import _MetadataTensorStore

    with pytest.raises(NormSourceError, match="cannot import") as metadata_only:
        admit_rms_norm_source(config, _MetadataTensorStore(specs), pin)
    assert "metadata-only" in str(metadata_only.value.__cause__)
    # Rewrite the same bytes: byte equality cannot bypass the admitted identity.
    snapshot = path.read_bytes()
    other = tmp_path / "replacement.safetensors"
    other.write_bytes(snapshot)
    other.replace(path)
    with pytest.raises(NormSourceError, match="cannot import") as replaced:
        admit_rms_norm_source(config, store, pin)
    assert "changed before reading" in str(replaced.value.__cause__)


@pytest.mark.parametrize("mutation", ["config", "revision", "site", "custody", "dtype",
                                      "shape", "key", "bytes", "signed_zero", "operator"])
def test_refuses_changed_source_and_semantic_contracts(tmp_path, mutation):
    config, raw = _fixture(tmp_path)
    pin = _pin(config, raw)
    if mutation == "config":
        config += b" "
    elif mutation == "revision":
        pin = replace(pin, revision="b" * 40)
    elif mutation == "site":
        pin = _pin(config, raw, site="layer.0.input_norm")
    elif mutation == "custody":
        pin = replace(pin, custody="private")
    elif mutation == "dtype":
        pin = _pin(config, raw, dtype="F16")
    elif mutation == "shape":
        _fixture(tmp_path, values=np.ones((1, WIDTH)))
    elif mutation == "key":
        _fixture(tmp_path, actual_key="wrapped." + WEIGHT)
    elif mutation in {"bytes", "signed_zero"}:
        changed = np.frombuffer(raw, dtype="bfloat16").copy()
        if mutation == "bytes":
            changed[[0, 1]] = changed[[1, 0]]
        else:
            changed[5] = 0.0
        _fixture(tmp_path, values=changed)
    else:
        # A different operator at the pinned site is not a gamma consumer.
        pin = _pin(config, raw, site="layer.0.mlp_residual")
    with pytest.raises(NormSourceError):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), pin)


@pytest.mark.parametrize("epsilon", [b"null", b"0", b"-1e-6", b'"1/1000000"',
                                     b'"1e999999999999999999999"', b"1e-20", b"1e5"])
def test_explicit_refusal_for_unsupported_epsilon(tmp_path, epsilon):
    config, raw = _fixture(tmp_path, epsilon=epsilon)
    with pytest.raises(NormEpsilonError):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), _pin(config, raw))


def test_semantic_default_does_not_supply_missing_checkpoint_epsilon(tmp_path):
    config, raw = _fixture(tmp_path)
    config = config.replace(b', "rms_norm_eps": 1.000000e-6', b"")
    with pytest.raises(NormEpsilonError, match="explicit"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), _pin(config, raw))


@pytest.mark.parametrize(("epsilon", "rounded"), [
    (b"0.00000000023283064365386962890625", 4),
    (b"0.00000000069849193096160888671875", 10),
])
def test_exact_energy_half_ties_round_to_even(tmp_path, epsilon, rounded):
    # 2**-32 and 3*2**-32 give 3.5 and 10.5 Q24 sum codes exactly.
    config, raw = _fixture(tmp_path, epsilon=b'"' + epsilon + b'"')
    profile = admit_rms_norm_source(config, SafeTensorStore(tmp_path), _pin(config, raw))
    assert abs(profile.exact_epsilon_energy - rounded) == Fraction(1, 2)
    assert profile.rounded_epsilon_energy == rounded


@pytest.mark.parametrize("value", [8, -8.0625, np.inf, -np.inf, np.nan])
def test_refuses_nonfinite_or_out_of_range_gamma(tmp_path, value):
    config, raw = _fixture(tmp_path, values=np.full(WIDTH, value))
    with pytest.raises(NormSourceError, match="signed i16"):
        admit_rms_norm_source(config, SafeTensorStore(tmp_path), _pin(config, raw))


def test_existing_table_scale_and_candidate_guard_range_proof():
    # Independent expression of all table cells from exact squared inequalities.
    # Here e=0..63; each m=128..255 describes an energy bucket, not sampled rows.
    numerator = WIDTH << 55
    table = []
    guard = 15032
    bound = 1 << 19
    last_energy = guard + WIDTH * bound**2
    assert last_energy < 1 << 50
    # Ideal Q12 inverse remains >31 throughout candidate energy range.
    assert 31**2 * last_energy < WIDTH * Q**4
    covered = max_inverse = 0
    for mantissa in range(128, 256):
        for exponent in range(64):
            divisor = mantissa * (1 << exponent)
            inverse = math.isqrt(numerator // divisor)
            table.append(struct.pack("<Q", inverse))
            assert inverse**2 * divisor <= numerator < (inverse + 1)**2 * divisor
            low = max(guard, (divisor + 127) // 128)
            high = min(last_energy, (divisor + (1 << exponent) - 1) // 128)
            if low <= high:
                assert low.bit_length() == high.bit_length() == exponent + 1
                covered += high - low + 1
                max_inverse = max(max_inverse, inverse)
                assert divisor <= 128 * low <= 128 * high
                assert 128 * high * 128 < divisor * 129
    assert covered == last_energy - guard + 1
    assert hashlib.sha256(b"".join(table)).hexdigest() == (
        "e66cfc18d493e20ce93ded5b2cf1972e03f631d276803288b03a4654cdcf4a06"
    )
    assert max_inverse == 4103703
    # Conservative absolute bounds, independent of row samples and gamma values.
    first_product = bound * max_inverse
    normalized = (first_product + Q - 1) // Q
    assert first_product < 1 << 48
    assert normalized * 32768 == 17212177907712 < 1 << 48
    # Round Q*sqrt(width) up before evaluating the analytic error enclosure.
    scaled_sqrt_upper = 122607
    assert WIDTH * Q**2 < scaled_sqrt_upper**2
    mantissa_error = max(Fraction(bound, Q), Fraction(scaled_sqrt_upper, 256))
    guard_error = Fraction(scaled_sqrt_upper, 4 * (guard - 1))
    assert 8 * (mantissa_error + 1 + guard_error) + 1 < 3857


@pytest.mark.parametrize(("first", "rest"), [(0, 0), (1, 0), (-123, 0),
                                            (123, 0), (-4096, 2048), (1 << 19, -(1 << 19))])
def test_candidate_table_against_independent_exact_epsilon_rmsnorm(first, rest):
    x = (first,) + (rest,) * (WIDTH - 1)
    energy = sum(v * v for v in x) + 15032
    unit = 1 << (energy.bit_length() - 1)
    divisor = 128 * energy // unit * unit
    inverse = math.isqrt((WIDTH << 55) // divisor)
    signed_gamma = -32768
    q12 = (first * inverse // Q) * signed_gamma // Q
    # Independent real-valued Q12 output for quantized inputs and gamma,
    # before either floor and using the exact unrounded source epsilon.
    with localcontext() as ctx:
        ctx.prec = 70
        mean_square = sum((Decimal(v) / Q)**2 for v in x) / WIDTH
        exact = Decimal(first * signed_gamma) / Q / (mean_square + Decimal("1e-6")).sqrt()
        assert abs(q12 - exact) < 3857
        if first == rest == 0:
            assert q12 == exact == 0
        if first == 1 and rest == 0:
            paper_q12 = math.isqrt((WIDTH << 55) // 256) // Q * signed_gamma // Q
            assert abs(paper_q12 - exact) > 3857
