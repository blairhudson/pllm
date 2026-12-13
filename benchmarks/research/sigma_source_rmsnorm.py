"""Compare SIGMA Q12 RMSNorm with BF16, or derive candidate O/down source pins.

Run with a local checkpoint snapshot path. The rows are generated, exactly
representable in both BF16 and Q12; no trained activations or evaluator run.
"""

from fractions import Fraction
from hashlib import sha256
from math import floor, isqrt, prod
from pathlib import Path
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
import json
import struct
from threading import current_thread

from benchmarks.research import decoder_numeric_reference as decoder
from benchmarks.research.maverick_numeric_encoding_oracle import decode_bf16, round_bf16_bits
from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import (
    _Bf16RowRequest, _Bf16RowSpan, _import_bound, _open_authenticated_shard, _parse_header,
)
from pllm.runtime._authenticated_source_file import _LEAF_BYTES, _SelectedFile
from pllm.runtime.rms_norm_source_reference import (
    NormHandoffPin, NormMatrixPin, NormProducerPin, NormProjectionPhase, NormProjectionPin,
    NormSourcePin, admit_rms_norm_source,
)
from pllm.runtime.safetensors_store import SafeTensorStore, TensorStoreError


SOURCE = NormSourcePin(
    source="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    site="layer.1.input_norm",
    weight="model.layers.1.input_layernorm.weight",
    dtype="BF16",
    custody="public:dealer,evaluator-0,evaluator-1",
    config_sha256="18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    tensor_sha256="4e108f6b8790ef9cfcec937bad3e8d318c4f90b2ea82a842ddaa0fe72451791c",
    commitment="ffe1f9c7ba7384bfdd44691f94b6ac1021500a3291ffa4a013ed8bf2cc079f80",
)
HANDOFF = NormHandoffPin(
    "layer.0.mlp_residual",
    "853c551afebed428ed90ee7c244f882ebf3abb9de1db79c0b8ee5b67dc34053b",
)
Q12 = 4096
WIDTH = 896
SHARD = "model.safetensors"
# Whole-file pin from docs/evidence/orthogonal-frontier-qwen25-source-lock.json.
SHARD_SIZE = 988097824
SHARD_SHA256 = bytes.fromhex("fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe")
# Geometry from the retained publisher header attestation for the same shard.
SHARD_TENSORS = 290
SHARD_HEADER_BYTES = 32280
O_KEY = "model.layers.0.self_attn.o_proj.weight"
DOWN_KEY = "model.layers.0.mlp.down_proj.weight"
PIN_TENSORS = {SOURCE.weight: (WIDTH,), O_KEY: (WIDTH, WIDTH), DOWN_KEY: (WIDTH, 4864)}


class _ProjectionSourceContext:
    """Keep context transitions and descriptor I/O on one thread, without reentry."""

    def __init__(self, snapshot, **options):
        self._owner = current_thread()
        self._busy = False
        self._scope = _projection_source_scope(snapshot, self._operation, **options)

    @contextmanager
    def _operation(self):
        if current_thread() is not self._owner:
            raise TensorStoreError("projection source must be used on its owner thread")
        if self._busy:
            raise TensorStoreError("projection source operation already in progress")
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    def __enter__(self):
        with self._operation():
            return self._scope.__enter__()

    def __exit__(self, *error):
        with self._operation():
            return self._scope.__exit__(*error)


def _open_projection_source(snapshot, **options):
    return _ProjectionSourceContext(snapshot, **options)


@contextmanager
def _projection_source_scope(snapshot, operation, *, digest, size, tensor_count, header_limit, shapes,
                             row_shapes=None, generated_row_binding=None):
    """Resolve the exact local lock name once; never consult a shard index."""
    locked_name = snapshot / SHARD
    path = locked_name.resolve(strict=True)
    row = _SelectedFile(str(path), path.name, size, source_io._stat_identity(path.lstat()), digest)
    quote = _import_bound(size, tensor_count, header_limit, metadata_only=True)
    # Candidate derivation and independent admission each read a tensor once.
    calls = 2 * sum((2 * prod(shape) + _LEAF_BYTES - 1) // _LEAF_BYTES
                    for shape in shapes.values())
    row_shapes = {} if row_shapes is None else dict(row_shapes)
    for shape in row_shapes.values():
        if len(shape) != 2 or shape[0] < 1 or not 0 < 2 * shape[1] <= _LEAF_BYTES:
            raise ValueError("unsupported matrix row extent")
    calls += len(row_shapes)  # One independently admitted row per matrix.
    quote = replace(quote, range_calls=quote.range_calls + calls,
                    range_leaf_bytes=quote.range_leaf_bytes + 2 * calls * _LEAF_BYTES)
    with ExitStack() as stack:
        opened = None
        closed = False

        def retire_store(error=None):
            nonlocal closed, opened
            closed = True
            opened = None
            if error is None:
                stack.close()
            else:
                stack.__exit__(type(error), error, error.__traceback__)

        def check_store():
            if closed:
                raise TensorStoreError("projection source store is closed")

        def open_store():
            nonlocal opened
            check_store()
            if opened is None:
                try:
                    owner, read = stack.enter_context(_open_authenticated_shard(
                        SHARD, row, quote, file_limit=size, cancelled=None,
                    ))
                    specs = _parse_header(
                        SHARD, size, read,
                        lambda raw, label, _: source_io._checkpoint_json(raw, label),
                        lambda *_: True, tensor_count, header_limit,
                    )
                except BaseException as error:
                    retire_store(error)
                    raise
                opened = owner, specs
            return opened

        request = logical_identity = None
        if generated_row_binding is None:
            open_store()
        else:
            # Keep the full reader lazy so semantic refusal never opens the shard.
            logical_identity = source_io._checkpoint_identity(locked_name)
            request = _Bf16RowRequest(
                generated_row_binding, row, logical_path=str(locked_name),
                logical_identity=logical_identity,
                header_limit=header_limit,
            )

        class Store:
            def read_float_tensor_bytes(self, key, *, shape, dtype):
                with operation():
                    owner, specs = open_store()
                    spec = specs.get(key)
                    if (shapes.get(key) != shape or dtype != "BF16"
                            or spec is None or spec[1:3] != (shape, dtype)):
                        raise TensorStoreError("float tensor metadata differs from its pin")
                    _, _, _, offset, extent = spec
                    return b"".join(
                        owner.read_verified(offset + start, min(_LEAF_BYTES, extent - start))
                        for start in range(0, extent, _LEAF_BYTES)
                    )

            def read_float_vector_bytes(self, key, *, width, dtype):
                return self.read_float_tensor_bytes(key, shape=(width,), dtype=dtype)

            def read_float_matrix_row_bytes(self, key, *, shape, dtype, row):
                with operation():
                    owner, specs = open_store()
                    spec = specs.get(key)
                    if (row != 0 or row_shapes.get(key) != shape or dtype != "BF16"
                            or spec is None or spec[1:3] != (shape, dtype)):
                        raise TensorStoreError("matrix row metadata differs from its pin")
                    return owner.read_verified(spec[3], 2 * shape[1])

            def _verify_generated_rows(self, binding):
                with operation():
                    check_store()
                    if request is None:
                        raise ValueError("expected the generated projection fixture")
                    retire_store()
                    frames = request.consume(binding, generation=request.generation, grant=request.quote)
                    _check_generated_projection_words(frames)

        try:
            yield Store()
        finally:
            closed = True
            opened = None
            if request is not None:
                request.invalidate()
    if (locked_name.resolve(strict=True) != path
            or (logical_identity is not None
                and source_io._checkpoint_identity(locked_name) != logical_identity)):
        raise ValueError("locked shard path changed before derivation completed")


def _admit_generated_projection(snapshot, config, source, *, handoff, projections,
                                generated_row_binding, **options):
    """Return generated admission only after full source retirement and path checks."""
    if (generated_row_binding is None or source.source != "fixture/generated-qwen2-norm"
            or projections is None):
        raise ValueError("expected the generated projection fixture")
    with _open_projection_source(snapshot, generated_row_binding=generated_row_binding, **options) as store:
        reference = admit_rms_norm_source(
            config, store, source, handoff=handoff, projections=projections,
        )
        pin = reference.projections.pin
        for matrix, tiled in ((pin.o, False), (pin.down, True)):
            if _matrix_pin(store, matrix.weight, matrix.shape, tiled=tiled) != matrix:
                raise ValueError("generated full projection digest differs from its pin")
        phase = next(item for item in pin.phases if item.phase == "decode")
        binding = replace(
            generated_row_binding, revision=reference.pin.revision,
            config_sha256=bytes.fromhex(reference.pin.config_sha256),
            plan_sha256=bytes.fromhex(pin.commitment),
            spans=(
                _Bf16RowSpan(phase.o, phase.phase, "weight", pin.o.weight, "BF16-LE-C", pin.o.shape, 0, 1),
                _Bf16RowSpan(phase.down, phase.phase, "weight", pin.down.weight,
                             "BF16-LE-C", pin.down.shape, 1, 1),
            ),
        )
        store._verify_generated_rows(binding)
    return reference


def _check_generated_projection_words(frames):
    words = tuple(tuple(struct.unpack_from("<H", frame, 2 * col)[0] for col in (0, 256))
                  for frame in frames)
    if words != ((0x3A00, 0xB980), (0xB900, 0x3A40)):
        raise ValueError("generated projection BF16 words differ from their pins")
    if tuple(tuple(map(_bf16_code, row)) for row in words) != ((2, -1), (-1, 3)):
        raise ValueError("generated projection floor-Q12 codes differ from their pins")


def _manifest_digest(domain, fields):
    payload = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return sha256(domain + b"\0" + payload).hexdigest()


def _bf16_code(word):
    """Independently decode BF16 directly to a signed floor-Q12 code."""
    exponent = (word >> 7) & 255
    if exponent == 255:
        raise ValueError("nonfinite projection coefficient")
    mantissa = word & 127
    if exponent:
        mantissa += 128
    if word & 0x8000:
        mantissa = -mantissa
    shift = max(exponent, 1) - 122
    code = mantissa << shift if shift >= 0 else mantissa >> -shift
    if not -32768 <= code <= 32767:
        raise ValueError("projection coefficient outside signed i16 Q12")
    return code


def _matrix_pin(store, key, shape, *, tiled=False):
    raw = store.read_float_tensor_bytes(key, shape=shape, dtype="BF16")
    outputs, inputs = shape
    tile = 256 if tiled else inputs
    digest = sha256()
    for first in range(0, inputs, tile):
        width = min(tile, inputs - first)
        for output in range(outputs):
            start = (output * inputs + first) * 2
            codes = [_bf16_code(word) for (word,) in
                     struct.iter_unpack("<H", raw[start:start + 2 * width])]
            digest.update(struct.pack(f"<{width}h", *codes))
    layout = "input-tile-256-output-input" if tiled else "output-input"
    return NormMatrixPin(key, shape, "BF16", sha256(raw).hexdigest(), digest.hexdigest(), layout)


def derive_projection_pins(snapshot: Path) -> None:
    """Emit candidate pins and cross-check the independent derivation with admission."""
    with (snapshot / "config.json").open("rb") as config_file:
        config = config_file.read(1 << 20)
    if sha256(config).hexdigest() != SOURCE.config_sha256:
        raise ValueError("config differs from its independent checkpoint pin")
    with _open_projection_source(
        snapshot, digest=SHARD_SHA256, size=SHARD_SIZE, tensor_count=SHARD_TENSORS,
        header_limit=SHARD_HEADER_BYTES, shapes=PIN_TENSORS,
    ) as store:
        candidate = _derive_projection_pins(config, store)
    print(json.dumps(candidate, indent=2))


def _derive_projection_pins(config, store):
    # Refuse an unexpected config/gamma before reading the candidate matrices.
    admit_rms_norm_source(config, store, SOURCE, handoff=HANDOFF)
    down_shape = PIN_TENSORS[DOWN_KEY]
    producer_fields = (
        "layer.0.attention_residual", ("token_lookup", "layer.0.o_proj"),
        "layer.0.down_proj", "layer.0.gated_multiply", DOWN_KEY, down_shape, 0,
        "signed-q12-by-q12-dot-q24-add-q24-floor-to-q12",
    )
    producer = NormProducerPin(*producer_fields, _manifest_digest(
        b"pllm.rms-norm-source-producer.v1", [HANDOFF.commitment, *producer_fields],
    ))
    handoff = replace(HANDOFF, producer=producer)
    o = _matrix_pin(store, O_KEY, PIN_TENSORS[O_KEY])
    down = _matrix_pin(store, DOWN_KEY, down_shape, tiled=True)
    phases = tuple(NormProjectionPhase(
        phase, "layer.0.o_proj", "layer.0.attention_hidden", "token_lookup",
        "layer.0.down_proj", "layer.0.gated_multiply",
    ) for phase in ("prefill", "decode"))
    quantizer = "signed-i16-le-floor-q12"
    profile = "ring50-o-skip-q24:ring40-gated-down-q24:retained-signed-floor-q12-v1"
    projections = NormProjectionPin(o, down, phases, quantizer, profile, _manifest_digest(
        b"pllm.rms-norm-projection-certificate.v1",
        [producer.commitment, SOURCE.site, quantizer, profile,
         asdict(o), asdict(down), [asdict(phase) for phase in phases]],
    ))
    admit_rms_norm_source(config, store, SOURCE, handoff=handoff, projections=projections)
    return {
        "status": "candidate; requires independent checkpoint provenance approval",
        "source": asdict(SOURCE),
        "handoff": asdict(handoff),
        "projections": asdict(projections),
    }


def fixed_point_row(row: tuple[int, ...], gamma: tuple[int, ...], guard: int) -> tuple[int, ...]:
    """Independent integer equations, no inverse table or protocol code."""
    energy = sum(value**2 for value in row) + guard
    bucket = 1 << (energy.bit_length() - 1)
    denominator = (128 * energy // bucket) * bucket
    inverse = isqrt((len(row) << 55) // denominator)
    return tuple((value * inverse // Q12) * coefficient // Q12
                 for value, coefficient in zip(row, gamma, strict=True))


def compare(snapshot: Path) -> None:
    store = SafeTensorStore(snapshot)
    with (snapshot / "config.json").open("rb") as config:
        source = admit_rms_norm_source(config.read(1 << 20), store, SOURCE, handoff=HANDOFF)
    raw_gamma = store.read_float_vector_bytes(SOURCE.weight, width=WIDTH, dtype="BF16")
    if sha256(raw_gamma).hexdigest() != SOURCE.tensor_sha256:
        raise ValueError("checkpoint gamma changed between reads")
    gamma_bf16 = struct.unpack("<896H", raw_gamma)
    gamma_q12 = tuple(floor(decode_bf16(word).value * Q12) for word in gamma_bf16)
    if struct.pack("<896h", *gamma_q12) != source.gamma_q12_le:
        raise ValueError("source quantizer and independent oracle differ")
    print(f"{source.pin.source}@{source.pin.revision} {source.pin.site}")
    print(f"gamma BF16 SHA-256 {SOURCE.tensor_sha256}; epsilon energy {source.rounded_epsilon_energy}")
    print("Generated BF16/Q12 inputs; errors measured in Q12 codes against BF16 reference")
    cases = {
        "zero": (0,) * WIDTH,
        "near-epsilon": tuple((i % 7) - 3 for i in range(WIDTH)),
        "signed": tuple(((i % 17) - 8) * 256 for i in range(WIDTH)),
        "endpoints": tuple(((-1)**i) * (1 << 19) for i in range(WIDTH)),
    }
    for name, row in cases.items():
        words = tuple(round_bf16_bits(Fraction(value, Q12)) for value in row)
        if any(decode_bf16(word).value * Q12 != value for word, value in zip(words, row, strict=True)):
            raise ValueError("oracle input differs across encodings")
        fixed = fixed_point_row(row, gamma_q12, source.rounded_epsilon_energy)
        checkpoint = decoder.norm(words, gamma_bf16)
        errors = [abs(code - decode_bf16(word).value * Q12)
                  for code, word in zip(fixed, checkpoint, strict=True)]
        print(f"{name}: different {sum(bool(error) for error in errors)}/{WIDTH}; "
              f"max absolute {float(max(errors)):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="local snapshot directory")
    parser.add_argument("--derive-projection-pins", action="store_true")
    args = parser.parse_args()
    command = derive_projection_pins if args.derive_projection_pins else compare
    command(args.snapshot)
