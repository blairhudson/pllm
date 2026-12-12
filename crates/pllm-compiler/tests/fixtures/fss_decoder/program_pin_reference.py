"""Public proof ledger for generated mixed IEEE 1+2 Decoder/TensorV1 fixtures.

Inputs are the independent semantic graph and replayable IEEE coefficients.
This covers direct SourceBuilder (no resolved experiment identity). It models
the ordered public bounds and wire identities, not gate or tape admission.
The eventual native comparison is
``SourceBuilder::seal_with_schedule(TensorV1)?.program.digest()`` after the
separate IEEE, Q12, and semantic-plan pins have matched.
"""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product, repeat
from math import isqrt, prod
from struct import iter_unpack, pack

from oracle import ieee_q12
from pinned_source_reference import retained_shard
from semantic_plan_reference import PLAN_SCHEMA, canonical_stream, semantic_plan, tensor_shapes
from source_digest_reference import (
    DTYPE_TAG, ROTARY, TENSORS, _raw_q12, source_digests, streaming_source_digests,
)

Q = 4096
HALF = 1 << 49
NO_TENSOR = (1 << 64) - 1
INPUT_TOKENS = 1
SELECTIONS = 2
SEQUENCE = INPUT_TOKENS + SELECTIONS - 1
PROFILE = b"fusefss.dense-rope-checked-energy-ring50-q12.v1"
READ_BYTES = 128 << 10
MAX_MATRIX_AXIS = 16_384
MAX_RMS_WIDTH = 896
MAX_VOCABULARY = 1 << 18  # Decoder capacity; not a matrix certificate limit.
SIGNED_SUM_BYTES = 16
ROW_SUM_BYTES = 2 * SIGNED_SUM_BYTES


def literal_coefficients(tensors):
    def chunks(words):
        yield b"".join(bytes.fromhex(word)[::-1] for word in words)

    return {name: (dtype, shape, lambda words=words: chunks(words))
            for name, (dtype, shape, words) in tensors.items()}


class Coefficients:
    """Replay an exact IEEE inventory using fresh bounded chunks on each pass."""

    def __init__(self, tensors, rotary, expected):
        self.tensors = dict(tensors)
        self.digests = {}
        for dtype, shape, _ in self.tensors.values():
            limits = (MAX_MATRIX_AXIS,) if len(shape) == 1 else (MAX_VOCABULARY, MAX_MATRIX_AXIS)
            if dtype not in DTYPE_TAG or len(shape) != len(limits) or any(
                type(dim) is not int or not 1 <= dim <= limit
                for dim, limit in zip(shape, limits, strict=True)
            ):
                raise ValueError("unsupported coefficient extent")
        ieee, source = streaming_source_digests(
            ((name, dtype, shape, self._chunks(name))
             for name, (dtype, shape, _) in sorted(self.tensors.items())),
            rotary,
        )
        if (ieee, source) != expected:
            raise ValueError("coefficient source pins differ")
        self.source = bytes.fromhex(source)

    def _chunks(self, name):
        dtype, shape, read = self.tensors[name]
        word_bytes = 4 if dtype == "f32" else 2
        remaining = prod(shape) * word_bytes
        digest = sha256()
        for chunk in read():
            if (type(chunk) is not bytes or not 0 < len(chunk) <= min(READ_BYTES, remaining)
                    or len(chunk) % word_bytes):
                raise ValueError("invalid bounded coefficient chunk")
            remaining -= len(chunk)
            digest.update(chunk)
            yield chunk
        if remaining:
            raise ValueError("coefficient extent differs")
        actual = digest.digest()
        if self.digests.setdefault(name, actual) != actual:
            raise ValueError("coefficient replay differs")

    def shape(self, name):
        return self.tensors[name][1]

    def rows(self, name):
        dtype, shape, _ = self.tensors[name]
        width = shape[-1]
        row = []
        for chunk in self._chunks(name):
            for value, in iter_unpack("<q", _raw_q12(dtype, chunk)):
                row.append(value)
                if len(row) == width:
                    yield row
                    row = []

    def vector(self, name, width):
        if self.shape(name) != (width,):
            raise ValueError("coefficient vector extent differs")
        vector, = self.rows(name)
        return vector


def u64(*values):
    return pack(f"<{len(values)}Q", *values)


def wide(value, *, signed=False):
    return value.to_bytes(16, "little", signed=signed)


def ceil_root(value):
    root = isqrt(value)
    return root + (root * root != value)


def row_energy(values):
    return sum(value * value for value in values)


def rescaled(raw, width, error=1):
    return ((ceil_root(raw) + Q - 1) // Q + ceil_root(width) * error) ** 2


def sum_energy(left, right):
    return (ceil_root(left) + ceil_root(right)) ** 2


def interval(lo, hi):
    if not -HALF <= lo <= hi < HALF:
        raise ValueError("invalid signed50 interval")
    return lo, hi


def union(ranges):
    ranges = iter(ranges)
    first = next(ranges, None)
    if first is None:
        raise ValueError("empty signed50 interval union")
    lower, upper = first
    for lo, hi in ranges:
        lower, upper = min(lower, lo), max(upper, hi)
    return interval(lower, upper)


def add(left, right):
    return interval(left[0] + right[0], left[1] + right[1])


def floor_scale(bounds, coefficient):
    raw = sorted(code * coefficient for code in bounds)
    interval(*raw)
    return raw[0] // Q, raw[1] // Q


def silu_width(lo, hi):
    """Return the signed width after flooring Q12 to Q6 and the clamp flag."""
    if not -(1 << 37) <= lo <= hi < 1 << 37:
        raise ValueError("SiLU corridor exceeds signed38")
    lower, upper = lo // 64, hi // 64
    bits = max(10, 1 + max(upper, -1 - lower).bit_length())
    return bits, lower < -1023 or upper > 1023


def nearest_even(numerator, denominator):
    quotient, remainder = divmod(numerator, denominator)
    midpoint = 2 * remainder
    return quotient + (midpoint > denominator or (midpoint == denominator and quotient % 2))


def attention_scale(head_dim):
    """Round sqrt and reciprocal separately to binary32, then quantize to Q12."""
    if type(head_dim) is not int or not 1 <= head_dim <= 4096:
        raise ValueError("invalid attention head dimension")
    fraction_bits = 23
    sqrt_exponent = (head_dim.bit_length() - 1) // 2
    radicand = head_dim << (2 * (fraction_bits - sqrt_exponent))
    root = isqrt(radicand)
    # The midpoint squared has an odd numerator over four, so no ties.
    root += 4 * radicand > (2 * root + 1) ** 2
    reciprocal_exponent = -sqrt_exponent - (root != 1 << fraction_bits)
    reciprocal = nearest_even(1 << (2 * fraction_bits - sqrt_exponent - reciprocal_exponent), root)
    return nearest_even(reciprocal * Q, 1 << (fraction_bits - reciprocal_exponent))


def clamp(lo, hi, radius):
    if radius is None:
        return interval(lo, hi)
    return interval(max(lo, -radius), min(hi, radius))


def dot_radius(left, right):
    squared = left * right
    return ceil_root(squared) if squared < 1 << 128 else None


def minimum_energy(bounds, width):
    lo, hi = bounds
    return width * max(lo, -hi, 0) ** 2


def ledger_row(scalar, width, derived):
    if width <= 0:
        raise ValueError("invalid row width")
    ceiling = width * max(map(abs, scalar)) ** 2
    squared = ceiling if derived is None else min(derived, ceiling)
    if minimum_energy(scalar, width) > squared:
        raise ValueError("inconsistent row energy")
    return clamp(*scalar, isqrt(squared)), squared


@dataclass(frozen=True)
class Matrix:
    rows: int
    columns: int
    row_l1: int
    column_l1: int
    frobenius: int
    max_row_energy: int

    @classmethod
    def scan(cls, rows, height, width):
        """Reduce ordered integer rows with one column accumulator and no matrix copy."""
        scan = MatrixScan(height, width)
        for _, row in zip(range(height), rows, strict=True):
            scan.push(row)
        return scan.finish()

    def operator_bound(self):
        return min(self.row_l1 * self.column_l1, self.frobenius)

    def encode(self):
        return u64(self.rows, self.columns) + b"".join(map(wide, (
            self.row_l1, self.column_l1, self.frobenius, self.max_row_energy,
        )))


class MatrixScan:
    def __init__(self, height, width):
        if not 0 < height <= MAX_MATRIX_AXIS or not 0 < width <= MAX_MATRIX_AXIS:
            raise ValueError("invalid matrix extent")
        self.height = height
        self.columns = [0] * width
        self.row_l1 = self.frobenius = self.max_row_energy = 0

    def push(self, row):
        positive, negative, energy = row_statistics(row, len(self.columns), self.columns)
        self.row_l1 = max(self.row_l1, positive - negative)
        self.frobenius += energy
        self.max_row_energy = max(self.max_row_energy, energy)
        return positive, negative

    def finish(self):
        if self.frobenius >= 1 << 128:
            raise ValueError("matrix energy exceeds unsigned128")
        return Matrix(self.height, len(self.columns), self.row_l1, max(self.columns),
                      self.frobenius, self.max_row_energy)


def row_statistics(row, width, columns=None):
    positive = negative = energy = 0
    for column, value in zip(range(width), row, strict=True):
        if not -(1 << 63) <= value < 1 << 63:
            raise ValueError("matrix coefficient exceeds signed64")
        positive += max(value, 0)
        negative += min(value, 0)
        if columns is not None:
            columns[column] += abs(value)
        energy += value * value
    return positive, negative, energy


def scan_projection(rows, height, width, gamma=None):
    """Reduce one physical output-input stream, each row a replayable sequence."""
    original = MatrixScan(height, width)
    weighted = MatrixScan(height, width) if gamma is not None else None
    signs = bytearray(height * ROW_SUM_BYTES)
    for offset, row in zip(range(0, len(signs), ROW_SUM_BYTES), rows, strict=True):
        positive, negative = original.push(row)
        signs[offset:offset + ROW_SUM_BYTES] = (
            wide(positive, signed=True) + wide(negative, signed=True)
        )
        if weighted is not None:
            weighted.push(w * g for w, g in zip(row, gamma, strict=True))
    return original.finish(), weighted.finish() if weighted is not None else None, signs


@dataclass(frozen=True)
class Affine:
    norm: int
    gamma: int
    beta: int
    normalized: int
    weighted: Matrix
    original: Matrix
    beta_min: int
    beta_max: int
    beta_prefix: int
    beta_energy: int

    @classmethod
    def from_scan(cls, norm, node, original, weighted):
        if node.code[3] != NO_TENSOR:
            raise ValueError("checked-energy affine projection requires zero beta")
        return cls(norm, node.code[2], NO_TENSOR, norm_bounds(original.columns)[1],
                   weighted, original, 0, 0, 0, 0)

    def encode(self):
        return (
            u64(self.norm, self.gamma, self.beta) + wide(self.normalized)
            + self.weighted.encode() + self.original.encode()
            + wide(self.beta_min, signed=True) + wide(self.beta_max, signed=True)
            + wide(self.beta_prefix) + wide(self.beta_energy)
        )

    def raw_bounds(self, positive, negative, *, prefix):
        radius = ceil_root(self.normalized * self.weighted.max_row_energy)
        beta_lo, beta_hi = (-self.beta_prefix, self.beta_prefix) if prefix else (
            self.beta_min, self.beta_max,
        )
        # For Q*x = q*gamma - r + Q*beta, 0 <= r <= Q-1 even for negative
        # products. Take ceil at the lower raw endpoint and floor at the upper.
        return (-((radius + positive * (Q - 1)) // Q) + beta_lo,
                (radius - negative * (Q - 1)) // Q + beta_hi)

    def output_energy(self, bias):
        width = self.original.rows
        main = rescaled(self.normalized * self.weighted.operator_bound(), width, 0)
        error = rescaled(self.original.columns * (Q - 1) ** 2
                         * self.original.operator_bound(), width, 0)
        raw = sum_energy(sum_energy(main, error), self.beta_energy)
        return sum_energy(rescaled(raw, width), row_energy(bias))


@dataclass(frozen=True)
class Dot:
    inner: int
    left: int
    right: int
    raw: tuple

    def encode(self):
        return u64(self.inner) + wide(self.left) + wide(self.right) + pack("<2q", *self.raw)


def dot_bounds(a, b, inner, left, right):
    if inner <= 0 or minimum_energy(a, inner) > left or minimum_energy(b, inner) > right:
        raise ValueError("inconsistent dot premises")
    radius = dot_radius(left, right)
    products = tuple(x * y for x, y in product(a, b))
    lo, hi = min(products), max(products)
    clamp(lo, hi, radius)
    clamp(min(0, inner * lo), max(0, inner * hi), radius)
    raw = clamp(inner * lo, inner * hi, radius)
    return raw, None if radius is None else Dot(inner, left, right, raw)


@dataclass(frozen=True)
class Node:
    id: str
    code: tuple
    shape: tuple
    scalar: tuple
    energy: int
    dot: Dot | None
    affine: Affine | None

    def encode(self, index):
        return (
            u64(index, len(self.shape), *self.code, *self.shape, *([0] * (4 - len(self.shape))))
            + pack("<2q", *self.scalar) + wide(self.energy)
            + (b"\1" + self.dot.encode() if self.dot else b"\0")
            + (b"\1" + self.affine.encode() if self.affine else b"\0")
        )


def norm_bounds(width):
    if not 1 <= width <= MAX_RMS_WIDTH:
        raise ValueError("invalid checked-energy RMS width")
    # The rsqrt index bin gives the strict raw energy bound 129*k*2^41.
    # The first signed floor adds at most Q-1 raw remainder per coordinate.
    raw_energy = 129 * width * (1 << 41) - 1
    radius = isqrt(raw_energy)
    error = width * (Q - 1) ** 2
    normalized = (raw_energy + error + 2 * ceil_root(raw_energy * error)) // Q ** 2
    return ((-radius) // Q, radius // Q), normalized


def raw_linear_bounds(node, positive, negative, radius, affine):
    lo, hi = node.scalar
    prefixes = (min(lo, 0) * positive + max(hi, 0) * negative,
                max(hi, 0) * positive + min(lo, 0) * negative)
    complete = (lo * positive + hi * negative, hi * positive + lo * negative)
    if affine:
        al, ah = affine.raw_bounds(positive, negative, prefix=True)
        prefixes = max(prefixes[0], al), min(prefixes[1], ah)
        al, ah = affine.raw_bounds(positive, negative, prefix=False)
        complete = max(complete[0], al), min(complete[1], ah)
    return clamp(*prefixes, radius), clamp(*complete, radius)


def scan_tied_head(rows, height, width):
    """Keep exact row energy and signed sums without column totals or Frobenius."""
    if not MAX_MATRIX_AXIS < height <= MAX_VOCABULARY or not 0 < width <= MAX_MATRIX_AXIS:
        raise ValueError("invalid row-only head extent")
    maximum = 0
    signs = bytearray(height * ROW_SUM_BYTES)
    for start, row in zip(range(0, len(signs), ROW_SUM_BYTES), rows, strict=True):
        positive, negative, squared = row_statistics(row, width)
        signs[start:start + ROW_SUM_BYTES] = wide(positive, signed=True) + wide(negative, signed=True)
        maximum = max(maximum, squared)
    if maximum >= 1 << 128:
        raise ValueError("row energy exceeds unsigned128")
    return maximum, signs


def linear_bounds(node, signs, bias, max_row_energy, affine):
    height, remainder = divmod(len(signs), ROW_SUM_BYTES)
    if remainder or (bias is not None and len(bias) != height):
        raise ValueError("projection row sums extent differs")
    radius = dot_radius(node.energy, max_row_energy)

    def output_ranges():
        offsets = repeat(0, height) if bias is None else bias
        for start, offset in zip(range(0, len(signs), ROW_SUM_BYTES), offsets, strict=True):
            middle = start + SIGNED_SUM_BYTES
            positive = int.from_bytes(signs[start:middle], "little", signed=True)
            negative = int.from_bytes(signs[middle:start + ROW_SUM_BYTES], "little", signed=True)
            _, (lower, upper) = raw_linear_bounds(node, positive, negative, radius, affine)
            yield interval(lower // Q + offset, upper // Q + offset)

    return union(output_ranges())


def lowered_nodes(plan, coefficients, rotary):
    """Enumerate sealed nodes in prefill order, widened to the fixed prefix."""
    names = sorted(coefficients.tensors)
    nodes = []
    index = {}
    embedding = None
    vocabulary = None
    # Only the current norm vector survives its consecutive projection group.
    gamma_owner = gamma_values = None
    for op in plan["prefill"]["operations"]:
        node_id, kind, attrs = op["id"], op["operator"], op["attributes"]
        inputs = [index[name] for name in op["inputs"] if name in index]
        operands = [nodes[i] for i in inputs]
        if kind != "linear" or inputs != [gamma_owner]:
            gamma_owner = gamma_values = None
        shape = tuple(op["output_shape"])
        squared = dot = affine = None
        if kind == "token_lookup":
            weight = names.index(attrs["weight"])
            embedding = weight
            vocabulary, _ = coefficients.shape(names[weight])
            code, shape = (0, weight, 0, 0, 0), (1, SEQUENCE, shape[-1])
            lo, hi, squared = HALF, -HALF, 0
            for row in coefficients.rows(names[weight]):
                lo, hi = min(lo, min(row)), max(hi, max(row))
                squared = max(squared, row_energy(row))
            scalar = interval(lo, hi)
        elif kind == "rms_norm":
            a, = operands
            if attrs.get("bias") is not None:
                raise ValueError("checked-energy RMS does not admit a beta tensor")
            gamma = names.index(attrs["weight"])
            bounds, normalized = norm_bounds(shape[-1])
            gamma_values = coefficients.vector(names[gamma], shape[-1])
            gamma_owner = len(nodes)
            scalar = union([(0, 0), *(floor_scale(bounds, g) for g in gamma_values)])
            squared = rescaled(normalized * max(map(abs, gamma_values)) ** 2, len(gamma_values))
            code, shape = (2, inputs[0], gamma, NO_TENSOR, 0), a.shape
        elif kind in ("linear", "output_head"):
            a, = operands
            weight = names.index(attrs["weight"])
            bias = names.index(attrs["bias"]) if attrs.get("bias") else NO_TENSOR
            name = names[weight]
            height, width = coefficients.shape(name)
            if (height, width) != (shape[-1], a.shape[-1]):
                raise ValueError("projection extent differs")
            offsets = None if bias == NO_TENSOR else coefficients.vector(names[bias], height)
            if height > MAX_MATRIX_AXIS:
                if kind != "output_head" or weight != embedding or bias != NO_TENSOR:
                    raise ValueError("row-only proof requires the tied embedding")
                max_row_energy, signs = scan_tied_head(coefficients.rows(name), height, width)
            else:
                if a.code[0] == 2 and gamma_owner is None:
                    gamma_values = coefficients.vector(names[a.code[2]], width)
                    gamma_owner = inputs[0]
                matrix, weighted, signs = scan_projection(
                    coefficients.rows(name), height, width, gamma_values,
                )
                max_row_energy = matrix.max_row_energy
                if weighted is not None:
                    affine = Affine.from_scan(inputs[0], a, matrix, weighted)
                squared = sum_energy(rescaled(a.energy * matrix.operator_bound(), height),
                                     row_energy(offsets or ()))
                if affine:
                    squared = min(squared, affine.output_energy(offsets or ()))
            scalar = linear_bounds(a, signs, offsets, max_row_energy, affine)
            del signs, offsets
            code, shape = (1, inputs[0], weight, bias, 0), (*a.shape[:-1], height)
        elif kind == "reshape":
            a, = operands
            split = len(shape) == 4
            shape = (1, shape[1], SEQUENCE, shape[3]) if split else (1, SEQUENCE, shape[2])
            scalar, squared = a.scalar, a.energy if split else a.energy * a.shape[1]
            code = (7, inputs[0], int(split), 0, 0)
        elif kind == "rotary_embedding":
            a, = operands
            _, (positions, width), cos, sin = rotary[node_id]
            if positions != SEQUENCE or width != a.shape[-1]:
                raise ValueError("rotary extent differs")
            pairs = [(ieee_q12("f32", c), ieee_q12("f32", s))
                     for c, s in zip(cos, sin, strict=True)]
            scalar = union(add(floor_scale(a.scalar, c), floor_scale(a.scalar, s * sign))
                           for c, s in pairs for sign in (-1, 1))
            squared = max(
                rescaled(a.energy * max(c * c + s * s for c, s in pairs[start:start + width // 2]),
                         width, 2)
                for start in range(0, len(pairs), width)
            )
            code, shape = (8, inputs[0], sorted(rotary).index(node_id), 0, 0), a.shape
        elif kind in ("attention_scores", "attention_values", "multiply"):
            a, b = operands
            group = attrs.get("group_size")
            if kind != "multiply" and (not group or a.shape[1] != b.shape[1] * group):
                raise ValueError("invalid attention grouping")
            if kind == "attention_scores":
                raw, dot = dot_bounds(a.scalar, b.scalar, a.shape[-1], a.energy, b.energy)
                code, shape = (10, *inputs, group, 0), (1, a.shape[1], SEQUENCE, SEQUENCE)
            elif kind == "attention_values":
                # The right dot vector gathers one feature across physical rows.
                gathered = SEQUENCE * min(b.energy, max(map(abs, b.scalar)) ** 2)
                raw, dot = dot_bounds(a.scalar, b.scalar, SEQUENCE, a.energy, gathered)
                code, shape = (14, *inputs, group, 0), (1, a.shape[1], SEQUENCE, b.shape[-1])
                squared = rescaled(SEQUENCE * a.energy * b.energy, shape[-1])
            else:
                raw, dot = dot_bounds(a.scalar, b.scalar, 1, a.energy, b.energy)
                code, shape = (4, *inputs, 0, 0), a.shape
                squared = rescaled(min(a.energy * b.energy,
                                       a.energy * max(map(abs, b.scalar)) ** 2,
                                       b.energy * max(map(abs, a.scalar)) ** 2), shape[-1])
            scalar = tuple(word // Q for word in raw)
        elif kind == "attention_scale":
            a, = operands
            coefficient = attention_scale(attrs["head_dim"])
            scalar, shape = floor_scale(a.scalar, coefficient), a.shape
            squared = rescaled(a.energy * coefficient ** 2, shape[-1])
            code = (11, inputs[0], coefficient, 0, 0)
        elif kind == "residual_add":
            a, b = operands
            code, shape = (3, *inputs, 0, 0), a.shape
            scalar, squared = add(a.scalar, b.scalar), sum_energy(a.energy, b.energy)
        else:
            a, = operands
            tag = {"kv_cache_append": 9, "cache_suffix": 9, "causal_mask": 12,
                   "softmax": 13, "silu": 5, "last_token": 15,
                   "greedy_token_selection": 16, "token_feedback": 9}[kind]
            code = (tag, inputs[0], int(kind == "silu"), 0, 0)
            scalar = a.scalar
            if kind not in ("last_token", "greedy_token_selection", "token_feedback"):
                shape = a.shape
            if kind == "silu":
                silu_width(*a.scalar)
                scalar = -65536, max(a.scalar[1], 0)
                squared = sum_energy(a.energy, shape[-1] * 65536 ** 2)
            elif kind == "softmax":
                scalar = 0, Q
            elif kind == "greedy_token_selection":
                scalar = 0, vocabulary - 1
            elif kind != "token_feedback":
                squared = a.energy

        scalar, squared = ledger_row(scalar, shape[-1], squared)
        index[node_id] = len(nodes)
        nodes.append(Node(node_id, code, shape, scalar, squared, dot, affine))
    return tuple(nodes)


def seal_nodes(nodes, source, semantic):
    """Context binds raw source digest and ASCII semantic-plan hex."""
    context = sha256(b"pllm.fss.complete-row-provenance.ring50-q12.v1\0"
                     + source + semantic.encode("ascii")).digest()
    seals = [sha256(context + node.encode(i)).digest() for i, node in enumerate(nodes)]
    return context, tuple(seals)


def program_witness(plan=None, *, tensors=None, rotary=ROTARY, expected_source=None):
    if plan is None:
        plan = semantic_plan()
    semantic = sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest()
    if tensors is None:
        tensors = literal_coefficients(TENSORS)
        # The tape census also uses this entry point with three trusted literal
        # variants. File-backed callers supply their independently pinned pair.
        if expected_source is None:
            expected_source = source_digests(TENSORS, rotary)
    if expected_source is None:
        raise ValueError("coefficient source pins required")
    coefficients = Coefficients(tensors, rotary, expected_source)
    return _coefficient_witness(plan, coefficients, rotary, semantic)


def _coefficient_witness(plan, coefficients, rotary, semantic):
    source = coefficients.source
    nodes = lowered_nodes(plan, coefficients, rotary)
    context, seals = seal_nodes(nodes, source, semantic)
    ledger = sha256(context + b"".join(seals)).digest()
    return nodes, seals, ledger.hex(), program_digest(nodes, ledger, source, semantic)


def retained_program_pin(path, inventory, plan, rotary, *, expected_semantic, expected_source, **pins):
    """Return only bounded candidate output, after authenticated replay and close."""
    inventory = deepcopy(inventory)
    plan = deepcopy(plan)
    rotary = deepcopy(rotary)
    semantic = sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest()
    if semantic != expected_semantic:
        raise ValueError("semantic plan pin differs")
    operations = plan["prefill"]["operations"]
    embedding, = (op["attributes"]["weight"] for op in operations if op["operator"] == "token_lookup")
    head, = (op["attributes"]["weight"] for op in operations if op["operator"] == "output_head")
    if embedding != head:
        raise ValueError("retained Program replay requires the tied embedding")
    vocabulary = inventory[embedding][0]
    if any(tensor_shapes(plan, phase, vocabulary) != inventory for phase in ("prefill", "decode")):
        raise ValueError("semantic tensor inventory differs")
    with retained_shard(path, inventory, **pins) as shard:
        tensors = {name: ("bf16", tuple(shape), lambda name=name: shard.chunks(name))
                   for name, shape in inventory.items()}
        shard.begin_pass("source")
        coefficients = Coefficients(tensors, rotary, expected_source)
        shard.begin_pass("replay", reread=embedding)
        _, _, ledger, program = _coefficient_witness(plan, coefficients, rotary, semantic)
        read_bytes = dict(shard.bytes_read)
    return {"ledger": ledger, "program": program, "read_bytes": read_bytes}


def program_digest(nodes, ledger, source, semantic):
    # Decoder matrices are file-backed. At least one projection spans two
    # physical rows, so column-major full-dot floors are committed.
    assert any(node.code[0] == 1 and prod(node.shape[:-1]) > 1 for node in nodes)
    vocabulary = next(node.shape[-1] for node in nodes if node.id == "output_head")
    stream = (
        b"pllm.fss-decoder.program.fixed-T.full-prefix.v2\0"
        b"rotary=floor(l*c)+floor((-r)*s),floor(r*c)+floor(l*s)\0"
        + PROFILE
        + b"rms-all-rows:energy<=2^49-2;fallback=whole-row-zero;"
        b"sticky-a50-and;all-selections;final-unscaled-token-mask\0"
        b"storage=immutable-fixed-files;public-contractions=complete-ring50;capacity=decoder.v1\0"
        b"public-file-linear-floors=column-major;one-certificate-per-column.v1\0"
        b"source-derived-complete-row-energy.v1\0"
        + ledger + source
        + b"online=tensor-v1;compact-template-lanes;bounded-frontier;balanced-stable-selection\0"
        + semantic.encode("ascii") + u64(INPUT_TOKENS, SELECTIONS, SEQUENCE, vocabulary)
    )
    return sha256(stream).hexdigest()
