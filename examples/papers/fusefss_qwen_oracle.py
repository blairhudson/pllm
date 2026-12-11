"""Independent integer oracle for the pinned FuseFSS 1+2 continuation."""

from contextlib import contextmanager
from enum import IntEnum
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import struct
import sys
import time

import numpy as np


WEIGHTS = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
CONFIG = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
INPUT = 9707
WIDTH, HEADS, KV_HEADS, HEAD_WIDTH = 896, 14, 2, 64
MLP, LAYERS, VOCAB = 4864, 24, 151936
ROWS_PER_READ = 256
ONE = 4096
HALF = 1 << 49


class _LiteralStage(IntEnum):
    EMBEDDING = 0
    INPUT_NORM = 1
    QKV = 2
    ATTENTION = 3
    ATTENTION_RESIDUAL = 4
    POST_ATTENTION_NORM = 5
    MLP_PROJECTIONS = 6
    MLP_GATE = 7
    MLP_RESIDUAL = 8
    FINAL_NORM = 9
    TIED_HEAD = 10


class _CheckpointLayoutError(ValueError):
    pass


class _NumericRefusal(ValueError):
    pass


class _WeightQuantizationError(_NumericRefusal):
    pass


class _RmsGuardError(_NumericRefusal):
    pass


_RMS_EXIT_BASE = {
    _LiteralStage.INPUT_NORM: 90,
    _LiteralStage.POST_ATTENTION_NORM: 98,
    _LiteralStage.FINAL_NORM: 106,
}


@contextmanager
def oracle_phase(exit_code):
    """Report only a fixed phase code to the benchmark supervisor."""
    try:
        yield
    except Exception:
        raise SystemExit(exit_code) from None


@contextmanager
def _literal_stage(stage, ref):
    # Exit 32 + 5*stage + reason: layout, I/O, numeric, contract, unexpected.
    code = 32 + 5 * stage
    try:
        yield
    except _CheckpointLayoutError:
        raise SystemExit(code) from None
    except (OSError, EOFError):
        raise SystemExit(code + 1) from None
    except (_NumericRefusal, ref.RingRangeError, ArithmeticError) as error:
        # RMS-only offsets: gamma quantization, native guard, then scalar checks.
        rms_base = _RMS_EXIT_BASE.get(stage)
        if rms_base is not None:
            if isinstance(error, _WeightQuantizationError):
                raise SystemExit(rms_base) from None
            if isinstance(error, _RmsGuardError):
                raise SystemExit(rms_base + 1) from None
            if isinstance(error, ref.NormRingError):
                raise SystemExit(rms_base + 2 + int(error.check)) from None
        raise SystemExit(code + 2) from None
    except ValueError:
        raise SystemExit(code + 3) from None
    except Exception:
        raise SystemExit(code + 4) from None


def scalar_reference():
    path = (Path(__file__).resolve().parents[2]
            / "crates/pllm-compiler/tests/fixtures/fss_decoder/oracle.py")
    spec = importlib.util.spec_from_file_location("fss_scalar_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quantize_bf16(raw):
    """BF16 expands exactly to F32; power-of-two scaling is exact in F64."""
    words = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    rounded = np.rint(words.view(np.float32).astype(np.float64) * ONE)
    if not np.all((rounded >= -HALF) & (rounded < HALF)):
        raise _WeightQuantizationError("invalid public Q12 weight")
    return rounded.astype(np.int64)


class Checkpoint:
    def __init__(self, stream):
        self.stream = stream
        header_length, = struct.unpack("<Q", stream.read(8))
        if not 0 < header_length <= 1 << 20:
            raise ValueError("invalid safetensors header bound")
        self.header = json.loads(stream.read(header_length))
        self.data_offset = 8 + header_length

    def rows(self, name, shape, start, stop):
        try:
            entry = self.header[name]
            begin, end = entry["data_offsets"]
            actual_shape = tuple(entry["shape"])
            dtype = entry["dtype"]
        except (KeyError, TypeError, ValueError) as error:
            raise _CheckpointLayoutError("invalid oracle weight entry") from error
        width = math.prod(shape[1:])
        if (actual_shape != shape or not 0 <= start < stop <= shape[0]
                or dtype != "BF16" or type(begin) is not int or type(end) is not int
                or begin < 0 or end - begin != 2 * math.prod(shape)):
            raise _CheckpointLayoutError("unexpected oracle weight geometry")
        self.stream.seek(self.data_offset + begin + 2 * start * width)
        count = 2 * (stop - start) * width
        raw = self.stream.read(count)
        if len(raw) != count:
            raise EOFError("truncated oracle weight")
        return quantize_bf16(raw).reshape((stop - start,) + shape[1:])

    def vector(self, name, width):
        return self.rows(name, (width,), 0, width)

    def project(self, x, name, outputs, *, bias=None):
        features = x.shape[-1]
        result = np.empty((len(x), outputs), dtype=np.int64)
        for start in range(0, outputs, ROWS_PER_READ):
            stop = min(outputs, start + ROWS_PER_READ)
            weights = self.rows(name, (outputs, features), start, stop)
            # Prove every product and every partial sum fits signed ring50.
            if int(np.max(np.abs(x))) * int(np.max(np.abs(weights))) * features >= HALF:
                raise _NumericRefusal("oracle dot exceeds signed ring50 bound")
            result[:, start:stop] = x @ weights.T // ONE
        if bias is not None:
            result += self.vector(bias, outputs)
        return ring(result)


def ring(value):
    if np.any((value < -HALF) | (value >= HALF)):
        raise _NumericRefusal("oracle value outside signed ring50")
    return value


def rms(ref, x, gamma, *, checked_energy=False):
    rows = x.tolist()
    if checked_energy:
        # Python integers are essential: neither the squares nor their sum
        # may wrap. Validate every row, including the padded row.
        if any(1 + sum(value * value for value in row) >= HALF for row in rows):
            raise _RmsGuardError("oracle RMS row violates the checked-energy profile")
    else:
        guard = math.isqrt((HALF - 2) // x.shape[-1])
        if np.any(np.abs(x) > guard):
            raise _RmsGuardError("oracle RMS row violates the checked-range profile")
    # Scalar reference uses the pinned reciprocal bins and two signed floors.
    # In particular, the signed gamma product must fit before its floor.
    return np.asarray(ref.norm(rows, gamma.tolist(), [0] * x.shape[-1],
                                "rms", ref.Trace(), "rms"), dtype=np.int64)


def silu_activation(ref, gate, table):
    # SiLU is pointwise; the scalar fixture admits at most 4096 features per trace.
    trace_width = 4096
    result = np.empty_like(gate)
    for start in range(0, gate.shape[1], trace_width):
        features = slice(start, start + trace_width)
        result[:, features] = ref.activation(gate[:, features].tolist(), table, ref.Trace(), "silu")
    return result


def rotary_tables(ref, theta, rows):
    result = []
    for function in (math.cos, math.sin):
        result.append([
            [ref.ieee_q12("f32", struct.pack(">f", function(
                p * theta ** (-2 * (j % (HEAD_WIDTH // 2)) / HEAD_WIDTH))).hex())
             for j in range(HEAD_WIDTH)] for p in range(rows)
        ])
    return result


def attention(ref, tables, rope, prefix, q, k, v):
    def heads(value, count):
        return value.reshape(len(value), count, HEAD_WIDTH).transpose(1, 0, 2).tolist()

    q = ref.rotary(heads(q, HEADS), *rope, ref.Trace(), "q")
    k = ref.rotary(heads(k, KV_HEADS), *rope, ref.Trace(), "k")
    v = heads(v, KV_HEADS)
    result = []
    for head, queries in enumerate(q):
        kv = head // (HEADS // KV_HEADS)
        values = list(zip(*v[kv]))
        rows = []
        for position, query in enumerate(queries):
            scores = [ref.checked((ref.dot(query, key) // ONE) * 512) // ONE for key in k[kv]]
            probs = ref.softmax(scores, min(position, prefix - 1), tables, ref.Trace(), "softmax")
            rows.append([ref.dot(probs, column) // ONE for column in values])
        result.append(rows)
    return np.asarray(result, dtype=np.int64).transpose(1, 0, 2).reshape(len(q[0]), WIDTH)


def logits(ref, checkpoint, prefix, tables, rope, *, checked_energy=False):
    embedding = "model.embed_tokens.weight"
    tokens = prefix + [0] * (2 - len(prefix))
    with _literal_stage(_LiteralStage.EMBEDDING, ref):
        x = np.concatenate([checkpoint.rows(embedding, (VOCAB, WIDTH), t, t + 1) for t in tokens])
    for layer in range(LAYERS):
        base = f"model.layers.{layer}."
        with _literal_stage(_LiteralStage.INPUT_NORM, ref):
            a = rms(ref, x, checkpoint.vector(base + "input_layernorm.weight", WIDTH),
                    checked_energy=checked_energy)
        with _literal_stage(_LiteralStage.QKV, ref):
            q, k, v = [
                checkpoint.project(a, base + f"self_attn.{name}_proj.weight", width,
                                   bias=base + f"self_attn.{name}_proj.bias")
                for name, width in (("q", WIDTH), ("k", KV_HEADS * HEAD_WIDTH), ("v", KV_HEADS * HEAD_WIDTH))
            ]
        with _literal_stage(_LiteralStage.ATTENTION, ref):
            merged = attention(ref, tables, rope, len(prefix), q, k, v)
        with _literal_stage(_LiteralStage.ATTENTION_RESIDUAL, ref):
            x = ring(x + checkpoint.project(merged, base + "self_attn.o_proj.weight", WIDTH))
        with _literal_stage(_LiteralStage.POST_ATTENTION_NORM, ref):
            a = rms(ref, x, checkpoint.vector(base + "post_attention_layernorm.weight", WIDTH),
                    checked_energy=checked_energy)
        with _literal_stage(_LiteralStage.MLP_PROJECTIONS, ref):
            gate = checkpoint.project(a, base + "mlp.gate_proj.weight", MLP)
            up = checkpoint.project(a, base + "mlp.up_proj.weight", MLP)
        with _literal_stage(_LiteralStage.MLP_GATE, ref):
            silu = silu_activation(ref, gate, tables["silu"])
            if int(np.max(np.abs(silu))) * int(np.max(np.abs(up))) >= HALF:
                raise _NumericRefusal("oracle SiLU product exceeds signed ring50 bound")
            gated = silu * up // ONE
        with _literal_stage(_LiteralStage.MLP_RESIDUAL, ref):
            x = ring(x + checkpoint.project(gated, base + "mlp.down_proj.weight", WIDTH))
    with _literal_stage(_LiteralStage.FINAL_NORM, ref):
        final = rms(ref, x, checkpoint.vector("model.norm.weight", WIDTH), checked_energy=checked_energy)
    with _literal_stage(_LiteralStage.TIED_HEAD, ref):
        return checkpoint.project(final[len(prefix) - 1:len(prefix)], embedding, VOCAB)[0]


def run(snapshot, *, checked_energy=False):
    with oracle_phase(21):  # Source metadata and literal token.
        from tokenizers import Tokenizer

        config = (snapshot / "config.json").read_bytes()
        tokenizer = (snapshot / "tokenizer.json").read_bytes()
        if hashlib.sha256(config).hexdigest() != CONFIG or hashlib.sha256(tokenizer).hexdigest() != TOKENIZER:
            raise ValueError("oracle config or tokenizer pin differs")
        if Tokenizer.from_buffer(tokenizer).encode("Hello", add_special_tokens=False).ids != [INPUT]:
            raise ValueError("oracle literal input differs")
    with oracle_phase(22):  # Independent scalar fixture and tables.
        ref = scalar_reference()
        tables = ref.load_tables()
        rope = rotary_tables(ref, json.loads(config)["rope_theta"], 2)
    prefix, states = [INPUT], []
    with oracle_phase(23):  # Checkpoint open, pin and header.
        with (snapshot / "model.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS:
                raise ValueError("oracle checkpoint pin differs")
            stream.seek(0)
            checkpoint = Checkpoint(stream)
            with oracle_phase(24):  # Exact prefix evaluation.
                for _ in range(2):
                    scores = logits(ref, checkpoint, prefix, tables, rope, checked_energy=checked_energy)
                    token = int(np.argmax(scores))  # First maximum wins ties.
                    states.append({"prefix": prefix.copy(), "selected": token,
                                   "logits_sha256": hashlib.sha256(scores.astype("<i8").tobytes()).hexdigest()})
                    prefix.append(token)
    return states


if __name__ == "__main__":
    started = time.monotonic()
    with oracle_phase(20):  # Bounded output setup and supervised locator.
        # The oracle reads inputs only. Prevent fixture bytecode writes and
        # cap the regular file used by the supervisor to stage stdout.
        sys.dont_write_bytecode = True
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
        # The suite withholds stdin until it has registered and observed this child.
        args = sys.argv[1:]
        checked_energy = args[:1] == ["--checked-energy"]
        if checked_energy:
            args = args[1:]
        if len(args) > 1:
            raise ValueError("oracle accepts at most one snapshot path")
        locator = args[0] if args else sys.stdin.buffer.read(8193).decode()
        if not locator or len(locator) > 8192 or not Path(locator).is_absolute():
            raise ValueError("oracle requires a bounded absolute snapshot path")
    states = run(Path(locator), checked_energy=checked_energy)
    with oracle_phase(25):  # Serialize and flush inside the diagnostic boundary.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps({"states": states, "seconds": time.monotonic() - started,
                          "rss_peak_bytes": rss * (1 if sys.platform == "darwin" else 1024)}), flush=True)
