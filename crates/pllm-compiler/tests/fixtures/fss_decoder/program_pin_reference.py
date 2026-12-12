"""Public proof ledger for the mixed IEEE 1+2 Decoder/TensorV1 fixture.

Inputs are the independent semantic graph and fixed IEEE source literals.
This covers direct SourceBuilder (no resolved experiment identity). It models
the ordered public bounds and wire identities, not gate or tape admission.
The eventual native comparison is
``SourceBuilder::seal_with_schedule(TensorV1)?.program.digest()`` after the
separate IEEE, Q12, and semantic-plan pins have matched.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate, product
from math import isqrt, prod
from struct import pack

from oracle import ieee_q12
from semantic_plan_reference import PLAN_SCHEMA, canonical_stream, semantic_plan
from source_digest_reference import ROTARY, TENSORS, source_digests

Q = 4096
HALF = 1 << 49
NO_TENSOR = (1 << 64) - 1
SEQUENCE = 2
PROFILE = b"fusefss.dense-rope-checked-energy-ring50-q12.v1"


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
    ranges = tuple(ranges)
    return interval(min(lo for lo, _ in ranges), max(hi for _, hi in ranges))


def add(left, right):
    return interval(left[0] + right[0], left[1] + right[1])


def floor_scale(bounds, coefficient):
    raw = sorted(code * coefficient for code in bounds)
    interval(*raw)
    return raw[0] // Q, raw[1] // Q


def clamp(lo, hi, radius):
    return interval(max(lo, -radius), min(hi, radius))


def minimum_energy(bounds, width):
    lo, hi = bounds
    return width * max(lo, -hi, 0) ** 2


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
        if height <= 0 or width <= 0:
            raise ValueError("invalid matrix extent")
        column_l1 = [0] * width
        row_l1 = frobenius = max_row_energy = 0
        for _, row in zip(range(height), rows, strict=True):
            l1 = energy = 0
            for column, value in zip(range(width), row, strict=True):
                magnitude = abs(value)
                l1 += magnitude
                column_l1[column] += magnitude
                energy += value * value
            row_l1 = max(row_l1, l1)
            frobenius += energy
            max_row_energy = max(max_row_energy, energy)
        return cls(height, width, row_l1, max(column_l1), frobenius, max_row_energy)

    def operator_bound(self):
        return min(self.row_l1 * self.column_l1, self.frobenius)

    def encode(self):
        return u64(self.rows, self.columns) + b"".join(map(wide, (
            self.row_l1, self.column_l1, self.frobenius, self.max_row_energy,
        )))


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
    def derive(cls, norm, node, gamma, beta, rows, original):
        weighted_rows = ((w * g for w, g in zip(row, gamma, strict=True)) for row in rows)
        weighted = Matrix.scan(weighted_rows, original.rows, original.columns)
        terms = [tuple(w * b for w, b in zip(row, beta, strict=True)) for row in rows]
        sums = [sum(row) for row in terms]
        max_prefix = max(abs(value) for row in terms for value in (*row, *accumulate(row)))
        return cls(norm, node.code[2], node.code[3], norm_bounds(len(gamma))[1],
                   weighted, original, min(sums), max(sums), max_prefix, row_energy(sums))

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

    @classmethod
    def derive(cls, a, b, inner, left, right):
        if minimum_energy(a, inner) > left or minimum_energy(b, inner) > right:
            raise ValueError("inconsistent dot premises")
        radius = ceil_root(left * right)
        products = tuple(x * y for x, y in product(a, b))
        lo, hi = min(products), max(products)
        clamp(lo, hi, radius)
        clamp(min(0, inner * lo), max(0, inner * hi), radius)
        return cls(inner, left, right, clamp(inner * lo, inner * hi, radius))

    def encode(self):
        return u64(self.inner) + wide(self.left) + wide(self.right) + pack("<2q", *self.raw)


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
    # The rsqrt index bin gives the strict raw energy bound 129*k*2^41.
    # The first signed floor adds at most Q-1 raw remainder per coordinate.
    raw_energy = 129 * width * (1 << 41) - 1
    radius = isqrt(raw_energy)
    error = width * (Q - 1) ** 2
    normalized = (raw_energy + error + 2 * ceil_root(raw_energy * error)) // Q ** 2
    return ((-radius) // Q, radius // Q), normalized


def linear_bounds(node, rows, bias, matrix, affine):
    radius = ceil_root(node.energy * matrix.max_row_energy)
    lo, hi = node.scalar
    result = []
    for row, offset in zip(rows, bias, strict=True):
        positive = sum(w for w in row if w > 0)
        negative = sum(w for w in row if w < 0)
        prefixes = (min(lo, 0) * positive + max(hi, 0) * negative,
                    max(hi, 0) * positive + min(lo, 0) * negative)
        complete = (lo * positive + hi * negative, hi * positive + lo * negative)
        if affine:
            al, ah = affine.raw_bounds(positive, negative, prefix=True)
            prefixes = max(prefixes[0], al), min(prefixes[1], ah)
            al, ah = affine.raw_bounds(positive, negative, prefix=False)
            complete = max(complete[0], al), min(complete[1], ah)
        clamp(*prefixes, radius)
        lower, upper = clamp(*complete, radius)
        result.append((lower // Q + offset, upper // Q + offset))
    return union(result)


def lowered_nodes(plan):
    """Enumerate sealed nodes in prefill order, widened to the fixed prefix."""
    names = sorted(TENSORS)
    values = [tuple(ieee_q12(TENSORS[name][0], word) for word in TENSORS[name][2])
              for name in names]
    nodes = []
    index = {}
    for op in plan["prefill"]["operations"]:
        node_id, kind, attrs = op["id"], op["operator"], op["attributes"]
        inputs = [index[name] for name in op["inputs"] if name in index]
        operands = [nodes[i] for i in inputs]
        shape = tuple(op["output_shape"])
        squared = dot = affine = None
        if kind == "token_lookup":
            weight = names.index(attrs["weight"])
            codes = values[weight]
            code, shape = (0, weight, 0, 0, 0), (1, SEQUENCE, shape[-1])
            scalar = min(codes), max(codes)
            squared = max(row_energy(codes[i:i + shape[-1]]) for i in range(0, len(codes), shape[-1]))
        elif kind == "rms_norm":
            a, = operands
            gamma = names.index(attrs["weight"])
            gamma_values = values[gamma]
            bounds, normalized = norm_bounds(len(gamma_values))
            scalar = union([(0, 0), *(floor_scale(bounds, g) for g in gamma_values)])
            squared = rescaled(normalized * max(map(abs, gamma_values)) ** 2, len(gamma_values))
            code, shape = (2, inputs[0], gamma, NO_TENSOR, 0), a.shape
        elif kind in ("linear", "output_head"):
            a, = operands
            weight = names.index(attrs["weight"])
            bias = names.index(attrs["bias"]) if attrs.get("bias") else NO_TENSOR
            height, width = TENSORS[names[weight]][1]
            rows = tuple(values[weight][i:i + width] for i in range(0, width * height, width))
            offsets = (0,) * height if bias == NO_TENSOR else values[bias]
            matrix = Matrix.scan(rows, height, width)
            if a.code[0] == 2:
                # Checked-energy RMS admits no beta; projection bias is separate.
                affine = Affine.derive(inputs[0], a, values[a.code[2]], (0,) * width, rows, matrix)
            scalar = linear_bounds(a, rows, offsets, matrix, affine)
            squared = sum_energy(rescaled(a.energy * matrix.operator_bound(), height),
                                 row_energy(offsets))
            if affine:
                squared = min(squared, affine.output_energy(offsets))
            code, shape = (1, inputs[0], weight, bias, 0), (*a.shape[:-1], height)
        elif kind == "reshape":
            a, = operands
            split = len(shape) == 4
            shape = (1, shape[1], SEQUENCE, shape[3]) if split else (1, SEQUENCE, shape[2])
            scalar, squared = a.scalar, a.energy  # Exactly one head.
            code = (7, inputs[0], int(split), 0, 0)
        elif kind == "rotary_embedding":
            a, = operands
            _, (_, width), cos, sin = ROTARY[node_id]
            pairs = [(ieee_q12("f32", c), ieee_q12("f32", s))
                     for c, s in zip(cos[::width], sin[::width], strict=True)]
            scalar = union(add(floor_scale(a.scalar, c), floor_scale(a.scalar, s * sign))
                           for c, s in pairs for sign in (-1, 1))
            squared = max(rescaled(a.energy * (c * c + s * s), width, 2) for c, s in pairs)
            code, shape = (8, inputs[0], sorted(ROTARY).index(node_id), 0, 0), a.shape
        elif kind in ("attention_scores", "attention_values", "multiply"):
            a, b = operands
            if kind == "attention_scores":
                dot = Dot.derive(a.scalar, b.scalar, a.shape[-1], a.energy, b.energy)
                code, shape = (10, *inputs, 1, 0), (1, 1, SEQUENCE, SEQUENCE)
            elif kind == "attention_values":
                # The right dot vector gathers one feature across physical rows.
                gathered = SEQUENCE * min(b.energy, max(map(abs, b.scalar)) ** 2)
                dot = Dot.derive(a.scalar, b.scalar, SEQUENCE, a.energy, gathered)
                code, shape = (14, *inputs, 1, 0), b.shape
                squared = rescaled(SEQUENCE * a.energy * b.energy, shape[-1])
            else:
                dot = Dot.derive(a.scalar, b.scalar, 1, a.energy, b.energy)
                code, shape = (4, *inputs, 0, 0), a.shape
                squared = rescaled(min(a.energy * b.energy,
                                       a.energy * max(map(abs, b.scalar)) ** 2,
                                       b.energy * max(map(abs, a.scalar)) ** 2), shape[-1])
            scalar = tuple(word // Q for word in dot.raw)
        elif kind == "attention_scale":
            a, = operands
            coefficient = 2896  # Nearest-even Q12 to 1/sqrt(2).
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
                scalar = -65536, max(a.scalar[1], 0)
                squared = sum_energy(a.energy, shape[-1] * 65536 ** 2)
            elif kind == "softmax":
                scalar = 0, Q
            elif kind == "greedy_token_selection":
                scalar = 0, 2
            elif kind != "token_feedback":
                squared = a.energy

        scalar_energy = shape[-1] * max(map(abs, scalar)) ** 2
        squared = scalar_energy if squared is None else min(squared, scalar_energy)
        if minimum_energy(scalar, shape[-1]) > squared:
            raise ValueError(f"inconsistent row energy for {node_id}")
        scalar = clamp(*scalar, isqrt(squared))
        index[node_id] = len(nodes)
        nodes.append(Node(node_id, code, shape, scalar, squared, dot, affine))
    return tuple(nodes)


def seal_nodes(nodes, source, semantic):
    """Context binds raw source digest and ASCII semantic-plan hex."""
    context = sha256(b"pllm.fss.complete-row-provenance.ring50-q12.v1\0"
                     + source + semantic.encode("ascii")).digest()
    seals = [sha256(context + node.encode(i)).digest() for i, node in enumerate(nodes)]
    return context, tuple(seals)


def program_witness(plan=None):
    if plan is None:
        plan = semantic_plan()
    semantic = sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest()
    source = bytes.fromhex(source_digests(TENSORS, ROTARY)[1])
    nodes = lowered_nodes(plan)
    context, seals = seal_nodes(nodes, source, semantic)
    ledger = sha256(context + b"".join(seals)).digest()
    return nodes, seals, ledger.hex(), program_digest(nodes, ledger, source, semantic)


def program_digest(nodes, ledger, source, semantic):
    # Decoder matrices are file-backed. At least one projection spans two
    # physical rows, so column-major full-dot floors are committed.
    assert any(node.code[0] == 1 and prod(node.shape[:-1]) > 1 for node in nodes)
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
        + semantic.encode("ascii") + u64(1, 2, SEQUENCE, 3)
    )
    return sha256(stream).hexdigest()
