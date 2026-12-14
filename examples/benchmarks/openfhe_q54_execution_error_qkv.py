"""Generated seed-643 QKV switch-order discriminator (CPU only).

Run with PYTHONPATH=python and OPENBLAS_NUM_THREADS=1:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_qkv

Input radius is an all-root complex disk around the ideal packed gamma
product, after dividing decryption by the physical scale A46**2 (before the
last RMS drop/reset). It includes all earlier RMS errors and gamma encoding,
including errors in clear padding.
Outputs are mathematical Q44 decryption in nominal A44 units, after bias.
"""

import re
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import ceil, prod
from struct import unpack_from

import numpy as np

from benchmarks.research.rosetta_public_encoder import binary64
from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_prefix as directed
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_residual as residual
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap
from examples.benchmarks.qwen_ckks_qkv import folded_projection


U, require = base.upstream, base.prior.require
N, ORBIT, PERIOD = base.N, directed.ORBIT, directed.PERIOD
ROWS, WIDTH, TILES, BABIES = U.ROWS, U.TILE_WIDTH, 2, 8
GIANTS, GIANT_STEP = WIDTH // BABIES, ROWS * BABIES
E, CAP = base.E, 500
V_GATE, KV_GATE = F("8.4e-6"), F("0.73")
# Pin the regions around the actual geometry declarations, including the
# refresh_slots dependency and the expression deriving width from stride.
_SOURCE_PINS = (
    ("refresh geometry", "\nstatic_assert(sizeof(double) == sizeof(uint64_t));", "\nstruct RefreshProfile {",
     "0ef1c7af75df83033db26edeef58828bcd7546f5804cde3846c6dbfbe267fb84"),
    ("unary dense geometry", "\nstd::vector<double> read_block_diagonals(", "\nstd::vector<uint32_t> operator_indices(",
     "cfaf047a46a00df8b721decce0a84505fcc048a6863fc1a2310a1069246470c0"),
    ("key stages", "\n    static std::vector<int32_t> rotations(KeyStage stage) {", "\n    }",
     "7e82fcfffff3ff213c640086907b29ee67805565adfbbee6ccd5ff5e1139ab33"),
    ("unary dense execution", "\nstd::vector<Ciphertext<DCRTPoly>> evaluate_unary_dense(", "\n}",
     "3c861a53236800b770f40c25a91bf45afed16e6498d84f4b7c74cd6688a66002"),
)
_NON_CODE = re.compile(r'/\*[\s\S]*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_sum, _mul, _bound, _roll = directed._sum, directed._mul, directed._bound, directed._roll


@dataclass(frozen=True)
class Drop:
    towers: int
    product: F
    prime: int
    scale: F
    metadata_after: F
    modulus: int
    output_modulus: int

    @property
    def gain(self):
        return self.product / (self.prime * self.scale)

    @property
    def error(self):
        return reciprocal._centered_alignment_sup(CAP) * base.D / self.scale


@dataclass(frozen=True)
class Arm:
    baby_state: tuple[int, int]
    baby_step: int
    gamma_drops: int
    giant_state: tuple[int, int]
    giant_step: int
    giant_switches: int  # Per tile.
    output_drops: int    # Per tile.


STOCK = Arm((45, 1), 4, 1, (45, 2), 32, 127, 1)
RAW = Arm((46, 2), 4, 8, (45, 2), 32, 127, 1)


@cache
def _check_source_pins(source):
    # Preserve offsets so anchors must be live source while the digest still
    # covers the exact original text, including whitespace and comments.
    code = _NON_CODE.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    for label, start, end, digest in _SOURCE_PINS:
        begin = code.find(start)
        finish = code.find(end, begin + len(start))
        require(code.count(start) == 1 and finish >= 0
                and sha256(source[begin:finish + len(end)].encode()).hexdigest() == digest,
                f"audited Q54 QKV {label} differs")
    # Shared pins cover PackedBlock::baby_count, dense accumulation, and
    # the generated evaluator's call from RMS into unary dense.
    base._check_source(source)


def _check_source(source):
    _check_source_pins(source)
    _check_geometry()


def _check_geometry():
    require((U.SLOTS, ROWS, WIDTH, TILES, BABIES) == (4096, 4, 1024, 2, 8)
            and (PERIOD, ROWS, WIDTH) == (U.SLOTS, U.ROWS, U.TILE_WIDTH)
            and (GIANTS, GIANT_STEP, ORBIT, N) == (128, 32, 65536, 131072),
            "Python Q54 QKV geometry differs from audited provider")


def _check_arm(arm):
    require(arm.baby_step == ROWS and arm.giant_step == GIANT_STEP,
            "wrong QKV rotation direction or key")
    require(arm.baby_state in ((45, 1), (46, 2)) and arm.giant_state == (45, 2),
            "wrong QKV rotation basis or scale degree")
    require(arm.gamma_drops == (1 if arm.baby_state == (45, 1) else BABIES)
            and arm.giant_switches == GIANTS - 1 and arm.output_drops == 1,
            "wrong QKV drop or giant multiplicity")


def _profiles():
    # The shared public profile is a NamedTuple of integer words. Each drop
    # owns the Fractions decoded from those words for this call.
    public = parameters.public_profile()
    q = tuple(p for p, _ in public.q)
    drops = []
    for towers in (46, 45):
        prime = q[towers - 1]
        product = public.scale(towers)**2  # physical; metadata rounds the multiplication
        meta = binary64(public.big(towers) / prime)
        drop = Drop(towers, product, prime, public.scale(towers - 1), meta,
                    prod(q[:towers]), prod(q[:towers - 1]))
        require(meta == drop.scale and drop.gain - 1 == public.product_drift(towers),
                "wrong QKV physical gain or reset metadata")
        drops.append(drop)
    return public, *drops


def _digits(public, towers):
    require(towers in (45, 46), "wrong QKV HYBRID basis")
    q = tuple(p for p, _ in public.q[:towers])
    p = tuple(p for p, _ in public.p)
    digits = q[:27], q[27:]
    require(tuple(map(len, digits)) == {45: (27, 18), 46: (27, 19)}[towers]
            and len(p) == 20, "wrong QKV active HYBRID digits")
    return tuple(F(39 * N**2 * len(digit) * prod(digit), prod(p)) for digit in digits)


@cache
def _numerator_bytes(towers):
    public = parameters.public_profile()
    digit = sum(_digits(public, towers))
    # Bound the P lift at the switch's destination root, after automorphism:
    # centered tails <= C independently of the directed unsigned bias, for
    # both components. Only the second component multiplies the secret.
    bias = routed._bias_radii()
    radii = {b: _bound(digit + (1 + base.S) * (CAP + b)) for b in set(bias)}
    return np.array([radii[b] for b in bias], dtype="<f8").tobytes()


def _numerator(towers):
    # New view on immutable bytes: callers cannot re-enable writes or
    # change the shape of another replay's view.
    return np.frombuffer(_numerator_bytes(towers), dtype="<f8")


def _orbits():
    physical = np.arange(ORBIT)
    exponents = 2 * np.array(residual._slot_roots(N)) + 1
    require(ORBIT % PERIOD == 0 and ORBIT * 2 == N
            and len(np.unique(np.concatenate((exponents, 2 * N - exponents)))) == N,
            "wrong physical replica or conjugate coverage")
    for step, index in ((ROWS, 625), (GIANT_STEP, 61313)):
        require(index == pow(5, step, 2 * N)
                and np.array_equal(_roll(exponents, step), exponents * index % (2 * N)),
                "wrong QKV physical key index")
    physical.setflags(write=False)
    return physical


def _normalized(source, norm, gamma, rows):
    records = U._audit_packed_wire(norm, "Q54 input RMS")
    quote = U._packed_admission(norm, "Q54 input RMS", (54,), 45,
                                operation_cap=U._RMS_OPERATIONS, tower_cap=U._RMS_LIVE_TOWERS)
    require(len(records) == quote["operations"] == 72
            and unpack_from("<HHH", records[-2]) == (1, 6, 70)
            and unpack_from("<HHH", records[-1]) == (3, 71, 0),
            "wrong Q54 final normalized/gamma product")
    words = np.frombuffer(records[-1], "<f8", offset=6).reshape(WIDTH, ROWS)
    expected = np.zeros_like(words)
    expected[:U.HIDDEN, :rows] = np.asarray(gamma)[:, None]
    require(np.array_equal(words, expected), "wrong Q54 gamma weight or row/feature mask")
    box, _, _ = U._program(norm, (U._point(source),), (54,), 45, rows=rows)
    active = expected.ravel() != 0
    require(box is not None and all(not endpoint[~active].any() for endpoint in box),
            "wrong normalized padding or clear RMS domain")
    return box


def _read_table(table, rows, check_work=None):
    words = np.frombuffer(table, "<f8")
    bias_words = TILES * PERIOD
    require(len(words) == TILES * WIDTH**2 * rows + bias_words, "fixed upstream QKV table length differs")
    diags = words[:-bias_words].reshape(TILES, WIDTH, WIDTH, rows)
    bias = words[-bias_words:].reshape(TILES, PERIOD)
    # Bound validation scratch to a small block of diagonals, even at four rows.
    for tile in diags:
        for start in range(0, WIDTH, 32):
            if check_work is not None:
                check_work()
            U._coefficient_limit(tile[start:start + 32], U._WIRE_COEFFICIENT_LIMIT, "Q54 QKV")
    U._coefficient_limit(bias, U._WIRE_BIAS_LIMIT, "Q54 QKV bias")
    return diags, bias


def _dense(rows, prefix, box, table, projections, cosine, sine, *, check_work=None):
    """Verify source routes against independent unfolded V and folded K weights."""
    diags, bias = _read_table(table, rows, check_work)
    active = slice(prefix - rows, prefix)
    k, kb = folded_projection(*projections[1], cosine[active], sine[active])
    v, vb = projections[2]
    expected_bias = np.zeros((WIDTH, ROWS))
    key = np.arange(U.FEATURES) * 8
    value = key + 1
    expected_bias[key, :rows] = kb.T
    expected_bias[value, :rows] = vb[:, None]
    require(np.array_equal(bias[1], expected_bias.ravel()), "wrong KV bias or inactive padding")

    physical = _orbits()
    period = physical[:PERIOD]
    selected = (physical % PERIOD < 32 * U.FEATURES) & (physical // ROWS % 8 == 1) & (physical % ROWS < rows)
    # Explicit selected destination 32f+4+r in each of the 16 replicas.
    slots_v = (np.arange(0, ORBIT, PERIOD)[:, None, None]
               + (32 * np.arange(U.FEATURES) + 4)[None, :, None]
               + np.arange(rows)[None, None, :]).ravel()
    require(np.array_equal(np.flatnonzero(selected), slots_v), "wrong selected V replica layout")
    visited = np.zeros((WIDTH, WIDTH), dtype=bool)
    dest = period[::ROWS] // ROWS
    for diagonal in range(WIDTH):
        if check_work is not None and diagonal % 32 == 0:
            check_work()
        giant, baby = divmod(diagonal, BABIES)
        after_giants = (physical + GIANT_STEP * giant) % ORBIT
        source = (after_giants + ROWS * baby) % ORBIT
        feature = (physical // ROWS + diagonal) % WIDTH
        require(np.array_equal(source, ((physical // ROWS + diagonal) * ROWS + physical % ROWS) % ORBIT)
                and np.array_equal(source % PERIOD, ROWS * feature + physical % ROWS)
                and np.array_equal(after_giants % ROWS, physical % ROWS),
                "wrong KV rotated source or row padding")
        columns = feature[:PERIOD:ROWS]
        require(not visited[dest, columns].any(), "overlapping dense source terms")
        visited[dest, columns] = True
        wire_feature = after_giants[:PERIOD:ROWS] % PERIOD // ROWS
        expected = np.zeros((WIDTH, rows))
        active_key = key[columns[key] < U.HIDDEN]
        active_value = value[columns[value] < U.HIDDEN]
        expected[active_key] = k[:, active_key // 8, columns[active_key]].T
        expected[active_value] = v[active_value // 8, columns[active_value], None]
        require(np.array_equal(diags[1, diagonal, wire_feature], expected),
                "wrong KV weight or diagonal padding")
        # Skipping a whole plaintext changes the live sums and can change
        # switch multiplicity. Both tiles must execute every diagonal.
        require(diags[:, diagonal].any(axis=(1, 2)).all(), "wrong QKV encoded term or giant count")
    require(visited.all(), "incomplete dense source terms")

    # Compute directed clear endpoints, with and without bias (the reset
    # drift applies only before bias). Cross-check against the pinned replay.
    if check_work is not None:
        check_work()
    pins = U._qkv(table, box, rows)
    clear = np.zeros((2, WIDTH, ROWS))
    pre_bias = np.zeros_like(clear)
    for row in range(rows):
        if check_work is not None:
            check_work()
        x = tuple(endpoint.reshape(WIDTH, ROWS)[:U.HIDDEN, row][None] for endpoint in box)
        for index, (channels, weights) in enumerate(((key, k[row]), (value, v)), 2):
            pre_bias[:, channels, row] = np.asarray(U._dot(*x, weights, np.zeros(len(channels))))[:, 0]
            clear[:, channels, row] = np.asarray(U._dot(*x, weights, expected_bias[channels, row]))[:, 0]
            require(np.array_equal(clear[:, channels, row], pins[index][:, row]),
                    "wrong generated KV clear endpoints")
    return diags[1], clear.reshape(2, PERIOD), pre_bias.reshape(2, PERIOD), slots_v


def _switches(arm, *, check_work=None):
    _check_arm(arm)
    _, gamma, output = _profiles()
    raw = arm.baby_state == (46, 2)
    # The raw switch error divides by the gamma limb before being multiplied
    # by Q45 diagonals. Giants stay at physical A45**2 until the Q44 drop.
    divisor = gamma.prime * gamma.scale if raw else gamma.scale
    one = _mul(_numerator(arm.baby_state[0]), _bound(1 / divisor))
    babies = [np.zeros(ORBIT)]
    for _ in range(1, BABIES):
        babies.append(_sum(_roll(babies[-1], arm.baby_step), one))
    one_giant = _mul(_numerator(45), _bound(1 / output.product))
    giants = np.zeros(ORBIT)
    for step in range(arm.giant_switches):
        if check_work is not None and step % 32 == 0:
            check_work()
        giants = _sum(_roll(giants, arm.giant_step), one_giant)
    return babies, giants


@dataclass(frozen=True)
class Boundary:
    slot: int
    slope: F
    constant: F

    @property
    def limit(self):
        return (V_GATE - self.constant) / self.slope

    def error(self, radius):
        return self.constant + self.slope * radius


@dataclass(frozen=True)
class Phase:
    prefix: int
    selected_count: int
    clear_extent: F
    selected_floor: F
    baby_only: F
    boundary: Boundary | None
    global_floor: F
    global_slope: F
    wrap_bits: int

    @property
    def incoming_limit(self):
        return None if self.boundary is None else self.boundary.limit

    def all_slots(self, radius):
        return self.global_floor + self.global_slope * radius


@dataclass(frozen=True)
class K4Screen:
    selected_floor: F
    selected_error: F
    global_error: F
    clear_extent: F
    clear_v_extent: F
    wrap_bits: int


def _boundary(slots, slope, constant):
    """Exact boundary of the outward affine envelopes on selected roots."""
    if F(float(np.max(constant))) > V_GATE:
        return None
    return min((Boundary(int(slot), F(float(a)), F(float(b)))
                for slot, a, b in zip(slots, slope, constant, strict=True)), key=lambda row: row.limit)


def _extent(box):
    values = np.asarray(box)
    return F(float(max(-values.min(), values.max())))


def _local_wrap(arm, box, clear, weights, rho):
    """All-root extent for every local intermediate, including partial sums.

    Inverse embedding bounds each decrypted coefficient by the root sup.
    This starts at the gamma product and does not bound individual RNS limbs.
    """
    _, gamma, output = _profiles()
    raw = arm.baby_state == (46, 2)
    extent = _extent(box)
    root_max = F(float(_numerator(arm.baby_state[0]).max()))
    raw_babies = extent + rho + (7 * root_max / gamma.product if raw else 0)
    q45_babies = gamma.gain * raw_babies + gamma.error + (0 if raw else 7 * root_max / gamma.scale)
    partial = WIDTH * (_extent(weights) + E) * q45_babies + 127 * F(float(_numerator(45).max())) / output.product
    # |bias| <= |clear post-bias| + |clear pre-bias| at every slot.
    bias = _extent(clear) + extent * WIDTH * _extent(weights)
    post = output.gain * partial + output.error + bias + E
    states = ((gamma.modulus, gamma.product * raw_babies),
              (gamma.output_modulus, gamma.scale * q45_babies),
              (output.modulus, output.product * partial),
              (output.output_modulus, output.scale * post))
    require(all(0 < 2 * extent < modulus for modulus, extent in states), "local QKV centered wrap")
    return min(wrap._headroom(modulus, 2 * extent) for modulus, extent in states)


def _phase(arm, prefix, box, diags, clear, pre_bias, slots_v, *, gamma_error=None, check_work=None):
    _, gamma, output = _profiles()
    if gamma_error is not None:
        _check_arm(arm)
        require(arm.baby_state == (46, 2), "wrong K4 raw QKV state")
        wrap_bits = _local_wrap(arm, box, clear, diags, _extent(gamma_error))
        require(wrap_bits > 0, "insufficient local QKV centered wrap headroom")
    babies, giants = _switches(arm, check_work=check_work)
    deltas = np.abs(box).max(axis=0)
    mass = np.zeros(PERIOD)
    encoder = np.zeros(PERIOD)
    baby_error = np.zeros(ORBIT)
    incoming = None if gamma_error is None else np.zeros(ORBIT)
    replicas = ORBIT // PERIOD
    for diagonal, weights in enumerate(diags):
        if check_work is not None and diagonal % 32 == 0:
            check_work()
        giant, baby = divmod(diagonal, BABIES)
        padded = np.zeros((WIDTH, ROWS))
        padded[:, :weights.shape[1]] = weights
        routed_weights = _roll(np.abs(padded.ravel()), giant * arm.giant_step)
        mass = _sum(mass, routed_weights)
        # Every executed plaintext includes its encoded zero slots. The
        # incoming, drop and switch terms all use (abs(weight) + E).
        encoder = _sum(encoder, _roll(deltas, ROWS * diagonal))
        encoded_weights = _sum(routed_weights, _bound(E))
        if incoming is not None:
            sources = _roll(gamma_error, ROWS * diagonal).reshape(replicas, PERIOD)
            incoming = _sum(incoming, _mul(encoded_weights, sources).ravel())
        if baby:
            switches = _roll(babies[baby], giant * arm.giant_step).reshape(replicas, PERIOD)
            baby_error = _sum(baby_error, _mul(encoded_weights, switches).ravel())
    encoded_mass = _sum(mass, _bound(WIDTH * E))
    # Stock drop error is shared by all rotated babies; the raw arm pays a
    # separate drop on each baby. In either arm, each diagonal depends on
    # exactly one gamma drop, so the same absolute envelope is valid.
    local = _sum(_mul(_bound(gamma.error), encoded_mass),
                 _mul(_bound(E * gamma.gain), encoder))
    pre_drop = _sum(_sum(baby_error, giants), np.tile(local, ORBIT // PERIOD))
    drift = _mul(_bound(abs(output.gain * gamma.gain - 1)), np.abs(pre_bias).max(axis=0))
    constant = _sum(_sum(_mul(_bound(output.gain), pre_drop), np.tile(drift, ORBIT // PERIOD)),
                    _bound(output.error + E))
    selected_floor = F(float(constant[slots_v].max()))
    if incoming is not None:
        error = _sum(constant, _mul(_bound(output.gain * gamma.gain), incoming))
        np.copyto(error, constant, where=incoming == 0)
        if check_work is not None:
            check_work()
        # The public diagnostic uses positive upper bounds, including for an
        # identically zero clear projection.
        smallest = F(float(np.nextafter(0., np.inf)))
        return K4Screen(selected_floor, _extent(error[slots_v]), _extent(error),
                        max(smallest, _extent(clear)), max(smallest, _extent(clear[:, slots_v % PERIOD])),
                        wrap_bits)
    slope = _mul(_bound(output.gain * gamma.gain), encoded_mass)
    boundary = _boundary(slots_v, slope[slots_v % PERIOD], constant[slots_v])
    wrap_radius = F("1e-5") if boundary is None else max(F("1e-5"), boundary.limit)
    return Phase(prefix, len(slots_v), _extent(clear), selected_floor,
                 F(float(_mul(_bound(output.gain), baby_error[slots_v]).max())),
                 boundary, F(float(constant.max())), F(float(slope.max())),
                 _local_wrap(arm, box, clear, diags, wrap_radius))


def _k4_screen(rows, prefix, box, table, projections, gamma_error, *, check_work=None):
    """Conditional CPU bound from raw K4 gamma (physical A46**2) to biased Q44 KV.

    Caller binds the source, K4 program and phase table. Clear endpoints are
    periodic; complex error disks can differ on every root (and bound its
    conjugate). This estimates hypothetical RAW Q46/2 babies followed by
    eight drops; the provider instead rotates babies after the Q45 reset.
    The result reports both pilot misses and passes under the existing switch,
    encoder and centered-tail hypotheses.
    """
    if check_work is not None:
        check_work()
    _check_geometry()
    require((U.Q, U.RMS_TOWERS, U.QKV_TOWERS) == (54, 45, 44), "wrong K4 QKV tower path")
    require(type(rows) is int and type(prefix) is int and (rows, prefix) in U.TWO_DECODE_SHAPES,
            "wrong K4 QKV phase")
    require(type(box) is tuple and len(box) == 2
            and all(type(x) is np.ndarray and x.dtype == np.dtype("<f8") and x.shape == (PERIOD,)
                    and np.isfinite(x).all() for x in box) and np.all(box[0] <= box[1]),
            "invalid K4 clear gamma interval")
    for endpoint in box:
        lanes = endpoint.reshape(WIDTH, ROWS)
        require(not lanes[U.HIDDEN:].any() and not lanes[:, rows:].any(), "wrong K4 clear gamma padding")
    require(type(gamma_error) is np.ndarray and gamma_error.dtype == np.dtype("<f8")
            and gamma_error.shape == (ORBIT,) and np.isfinite(gamma_error).all() and np.all(gamma_error >= 0),
            "invalid K4 raw gamma error")
    require(type(table) is bytes, "wrong K4 QKV table type")
    require(type(projections) is tuple and len(projections) == 3
            and all(type(pair) is tuple and len(pair) == 2
                    and all(type(x) is np.ndarray and x.dtype in (np.float32, np.float64) and x.shape == shape
                            for x, shape in zip(pair, ((U.FEATURES, U.HIDDEN), (U.FEATURES,)), strict=True))
                    for pair in projections[1:]), "wrong K4 KV projection shape or dtype")
    cosine, sine = U.default_rotary_coefficients(np.array(U.POSITIONS), U.FEATURES, U.THETA)
    cosine, sine = cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            dense = _dense(rows, prefix, box, table, projections, cosine, sine, check_work=check_work)
            return _phase(RAW, prefix, box, *dense, gamma_error=gamma_error, check_work=check_work)
    except FloatingPointError as exc:
        raise ValueError("nonfinite K4 QKV arithmetic") from exc


def replay():
    """Validate live pins and build fresh caller-owned envelopes for both arms."""
    _check_source(base._PROVIDER.read_text())
    require((U.Q, U.RMS_TOWERS, U.QKV_TOWERS, U.TWO_DECODE_SHAPES)
            == (54, 45, 44, ((4, 4), (1, 5), (1, 6))), "wrong generated QKV phase/state schedule")
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    generated = candidate.phases
    del candidate  # The pinned provider wire duplicates the phase tables.
    fixture = b"".join(np.asarray(source, dtype="<f8").tobytes() + phase_skip
                       for source, _, _, _, phase_skip in generated)
    U._require_generated_payload(fixture, U._CLIENT_PIN, "client fixture")
    cosine, sine = U.default_rotary_coefficients(np.array(U.POSITIONS), U.FEATURES, U.THETA)
    cosine, sine = cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64)
    stock, raw = [], []
    for (rows, prefix), (source, norm, table, _, _) in zip(U.TWO_DECODE_SHAPES, generated, strict=True):
        box = _normalized(source, norm, staged[1], rows)
        dense = _dense(rows, prefix, box, table, staged[2], cosine, sine)
        for arm, results in ((STOCK, stock), (RAW, raw)):
            results.append(_phase(arm, prefix, box, *dense))
    return tuple(stock), tuple(raw)


def main():
    print("Generated Q54 4/1/1 QKV, CPU only; centered P B/A and drop c1 caps C=500, S=4096, "
          "key error <=39, diagonal and bias encoder error <=2^-29 over all roots.", flush=True)
    _, gamma, output = _profiles()
    for drop in (gamma, output):
        print(f"  Q{drop.towers}/2 -> Q{drop.towers - 1}/1: prime {drop.prime}, "
              f"physical gain minus 1 {float(drop.gain - 1):+.8g}, metadata resets to {float(drop.scale):.17g}")
    print("  Both: seven +4 uses (625), 127 +32 uses (61313) and one Q44 drop per tile. "
          "Stock: one Q45 drop before Q45/1 babies. Raw: Q46/2 babies, eight separate Q45 drops.")
    for label, phases in zip(("stock", "raw"), replay(), strict=True):
        limits = [phase.incoming_limit for phase in phases]
        limit = None if None in limits else min(limits)
        print(f"{label}: common max selected incoming radius (floor in 1e-12): "
              f"{'none' if limit is None else int(limit * 10**12)}.")
        for phase in phases:
            threshold = "none" if phase.incoming_limit is None else int(phase.incoming_limit * 10**12)
            print(f"  prefix {phase.prefix}: {phase.selected_count} selected V slots (+ conjugates), "
                  f"selected zero-input/baby-only (ceil in 1e-12) "
                  f"{ceil(phase.selected_floor * 10**12)}/{ceil(phase.baby_only * 10**12)}; "
                  f"max incoming (floor in 1e-12) {threshold}; "
                  f"all-slot KV at incoming 1e-5 (ceil in 1e-12) {ceil(phase.all_slots(F('1e-5')) * 10**12)}, "
                  f"target {float(KV_GATE)}, clear KV sup <= {ceil(phase.clear_extent * 10**9) / 10**9:.9f}, "
                  f"local centered headroom >= {phase.wrap_bits} bits.")
    print("Separate conditional gates: selected V <=8.4e-6 at each arm's passing incoming radius; "
          "all-slot post-bias KV <=0.73 at the stated 1e-5 incoming radius "
          "(unused channels, row padding, replicas and conjugates included).")
    print("Still open: source/RMS no-wrap and incoming complex radius, encoder/tail/key cap evidence, "
          "native scale/state/epoch binding, Q/K or downstream attention admission, and raw-arm key/stage scratch.")


if __name__ == "__main__":
    main()
