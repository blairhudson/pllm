"""Generated local Q/K attribution from the semantic RMSNorm output seam."""

from contextlib import ExitStack
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
import json
from math import sqrt
from threading import Lock
from unittest.mock import patch

import numpy as np

from bumblebee_rmsnorm_handoff_controls import _candidates, _forbidden, _refuse, _roles
from bumblebee_rmsnorm_projection_controls import KEY, REQUEST, SESSION, WIRE, _accept, _dispatch, _pair
from examples.benchmarks import qwen_bumblebee_rmsnorm_handoff as handoff
from pllm.runtime.semantic_executor import SemanticLocalOperators
from pllm.runtime.semantic_numeric import _BoundLocalNumeric


WIDTH = KEY.WIDTH
SCHEDULE = (("prefill", 0), ("prefill", 1), ("prefill", 2), ("prefill", 3), ("decode", 4))
EPSILON = handoff.screen.EPSILON
EPSILON_BITS = bytes.fromhex("bd378635")
TOKENS = (3, 0, 4, 2, 1)
PINS = handoff._Pins(
    "6df94ed0d27ad2ab98d5925606a46cb72bfcd89720c48d09e59989a1dfb4e97a",
    "e8c81339bf93ddb65923880f956152847fc496140de53bd714266bd0360dd231",
    "9b697d08619186b5c78cb40ff5af914f3df35ba6accc94c40521805a460a5f07",
    "14ddf1b24065115ed8a63de8a4a6d2a49e8951db32370807665322d9e6573bd0",
)


def _freeze(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _graph(rows):
    shape = [1, rows, WIDTH]
    return (
        {"id": "initial-residual", "operator": "token_lookup", "inputs": ["input.tokens"],
         "output_shape": shape, "attributes": {"index_domain": "tokens", "weight_shape": [5, WIDTH],
                                                "weight": "embedding"}},
        {"id": "attention-input", "operator": "rms_norm", "layer": 0, "inputs": ["initial-residual"],
         "output_shape": shape, "attributes": {"epsilon": 1e-6, "weight": "gamma", "weight_offset": 0}},
    )


class _LocalPrefix(SemanticLocalOperators):
    """Bind generated tensors only; use the executor's actual local ops and output boundary."""

    def __init__(self, table, gamma, lookup, rows):
        kernel = _BoundLocalNumeric.__new__(_BoundLocalNumeric)
        kernel.operation, kernel.max_rows, kernel.width = lookup, rows, WIDTH
        kernel.table_shape, kernel.weight = table.shape, table
        kernel._coefficient(table, table.shape)
        kernel._coefficient(gamma, (WIDTH,))
        self._phase_local_numeric = {lookup["id"]: kernel}
        self._phase_numeric_rows = rows
        self._gamma = gamma

    def _weight(self, name):
        assert name == "gamma"
        return self._gamma


def _scalar_row(raw, gamma):
    """Independent ordered binary32 oracle for the fixture's sparse square sums."""
    if not np.isfinite(raw).all() or not np.isfinite(gamma).all():
        raise ValueError("nonfinite producer operand")
    with np.errstate(over="ignore"):
        squares = [np.float32(float(x) * float(x)) for x in raw if x]
    if not all(np.isfinite(squares)):
        raise ValueError("nonfinite producer square")
    # At most two nonzero squares: NumPy pairwise reduction and +0 have
    # exactly the same result as one RNE addition of the two terms.
    assert len(squares) <= 2
    total = np.float32(sum(map(float, squares)))
    mean = np.float32(float(total) / WIDTH)
    epsilon = np.frombuffer(EPSILON_BITS, dtype="<f4")[0]
    adjusted = np.float32(float(mean) + float(epsilon))
    root = np.float32(sqrt(float(adjusted)))
    return np.array([
        np.float32(float(np.float32(float(x) / float(root))) * (float(g) + 0.0))
        for x, g in zip(raw, gamma, strict=True)
    ], dtype="<f4")


@dataclass(frozen=True, eq=False)
class _Row:
    invocation: object
    step: tuple
    emitted: np.ndarray
    planes: tuple


class _Invocation:
    """The exact issued row objects are the only transferable producer claims."""

    def __reduce_ex__(self, protocol):
        raise TypeError("semantic RMSNorm invocation cannot be copied")

    def __init__(self, table, gamma, *, decode_tokens=TOKENS[-1:], decode_start=4, decode_graph=None):
        self._lock = Lock()
        self._invocation = object()
        book = handoff._wide.codebook("radix255", gamma)
        radius = WIDTH * Fraction(handoff._wide.DOMAIN_SLACK)**2
        issued = []
        operands = []
        count = []
        for phase, start, tokens, operations in (
            ("prefill", 0, TOKENS[:4], _graph(4)),
            ("decode", decode_start, decode_tokens, _graph(1) if decode_graph is None else decode_graph),
        ):
            if (start, tokens, operations) != ((0, TOKENS[:4], _graph(4)) if phase == "prefill"
                                               else (4, TOKENS[-1:], _graph(1))):
                raise ValueError("producer phase, graph or positions differ")
            lookup, rms = operations
            assert np.float32(rms["attributes"]["epsilon"]).astype("<f4").tobytes() == EPSILON_BITS
            local = _LocalPrefix(table, gamma, lookup, len(tokens))
            values = {"input.tokens": np.array(tokens, dtype=np.int64)}
            for operation in operations:
                value = local._numeric_output(operation, local._local(operation, values, {}, {}))
                values[operation["id"]] = value
            raw = values[lookup["id"]]
            operands.append(raw)
            handoff._require_canonical(value, "<f4", (len(tokens), WIDTH))
            count.append((phase, len(value)))
            for position, (row, operand) in enumerate(zip(value, raw, strict=True), start):
                if row.tobytes() != _scalar_row(operand, gamma).tobytes() or not np.isfinite(row).all():
                    raise ValueError("semantic RMSNorm emitted words differ")
                emitted = _freeze(row)
                planes = tuple(map(_freeze, handoff.screen._check_row(emitted, book, radius)))
                handoff._planes_digest(planes)  # Canonical typed, immutable bytes backing.
                for low, high, word in zip(*planes, emitted, strict=True):
                    code = round(Fraction(float(word)) / book.scale)
                    expected_high = (code + 127) // 255
                    assert (int(low), int(high)) == (code - 255 * expected_high, expected_high)
                issued.append(_Row(self._invocation, (phase, position), emitted, planes))
        self._issued = tuple(issued)
        self._operands = _freeze(np.concatenate(operands))
        self._gamma = gamma
        self.phase_rows = tuple(count)
        self._retired = False

    def rows(self):
        with self._lock:
            if self._retired:
                raise ValueError("producer invocation retired")
            return self._issued

    def claim(self, candidate, raw, gamma, sources, roles, reprice):
        with self._lock:
            if self._retired:
                raise ValueError("producer invocation retired")
            self._retired = True
            expected, self._issued = self._issued, ()
            operands, self._operands = self._operands, None
        if (type(candidate) is not tuple or len(candidate) != len(SCHEDULE)
                or any(actual is not wanted or actual.step != step or actual.invocation is not self._invocation
                       for actual, wanted, step in zip(candidate, expected, SCHEDULE, strict=True))):
            raise ValueError("producer invocation or ordered row identity differs")
        handoff._require_canonical(raw, "<f4", operands.shape)
        handoff._require_canonical(gamma, "<f4", self._gamma.shape)
        if raw.tobytes() != operands.tobytes() or gamma.tobytes() != self._gamma.tobytes():
            raise ValueError("producer lookup operands or gamma differ from fixture")
        normalized = np.stack([row.emitted for row in expected])
        dry = handoff._DryHandoff(
            operands, self._gamma, sources, pins=PINS, roles=roles, session=SESSION, request=REQUEST,
            _generated_emission=(normalized, tuple(row.planes for row in expected)),
        )
        grants = dry.claim(dry.prepared, reprice)
        return dry.prepared, dry.enroll(*_candidates(grants, roles))


def _fixture():
    raw, gamma, *sources = handoff.generated.fixture()
    raw[:, 2] = -0.0
    raw[:, 4] = -0.0
    raw[2, 3] = np.nextafter(np.float32(0), np.float32(1))
    gamma[2:4] = (-1.0, -0.0)
    table = np.empty_like(raw)
    table[list(TOKENS)] = raw
    return _freeze(table), _freeze(raw), _freeze(gamma), tuple(sources)


def main():
    table, raw, gamma, sources = _fixture()
    roles = _roles()
    codebook = type(handoff._wide.codebook("radix255", gamma))
    calls = []
    encode = codebook.encode

    def count_encode(self, row):
        calls.append(row)
        return encode(self, row)

    with patch.object(codebook, "encode", count_encode):
        producer = _Invocation(table, gamma)
    handles = producer.rows()
    assert producer.phase_rows == (("prefill", 4), ("decode", 1))
    assert len(calls) == 5 and all(np.shares_memory(call, row.emitted) for call, row in zip(calls, handles, strict=True))
    assert not np.signbit(handles[-1].emitted[2]) and not np.signbit(handles[-1].emitted[3])
    assert np.signbit(handles[-1].emitted[4]) and all(plane[4] == 0 for plane in handles[-1].planes)
    assert len(set(handles)) == 5

    def reprice(quote):
        _refuse("invocation retired", producer.rows)
        return dict(quote)["provisional_rmsnorm_proof_bytes"] == 158_924_800

    with patch.object(codebook, "encode", _forbidden):
        prepared, lease = producer.claim(handles, raw, gamma, sources, roles, reprice)
    assert prepared.query_planes is prepared.keys[-1][-1][1] is handles[-1].planes
    products = tuple(product for k, v in zip(prepared.composition.kv.keys, prepared.composition.kv.values, strict=True)
                     for op in (k, v) for product in op.bfv_products()) + prepared.composition.projection.bfv_products()
    assert len(products) == 44
    by_step = {row.step: row for row in handles}
    saved = []
    for product in products:
        projection = product.projection
        handle = by_step[projection.phase, projection.position]
        plane = handle.planes[product.digits[0]]

        def inspect(view):
            assert np.shares_memory(view, plane) and not view.flags.writeable

        replies = _dispatch(lease, product, inspect=inspect, saved=saved if not saved else None)
        _pair(lease, roles, replies)
    lease.close()
    faults = {
        "completed_producer_replay": _refuse("invocation retired", lambda: producer.claim(
            handles, raw, gamma, sources, roles, _forbidden)),
        "completed_delivery_replay": _refuse("already retired", lambda: _accept(lease, roles, 0, replies[0])),
        "completed_late_sender": _refuse("stale sender", lambda: saved[0](None)),
        "copy_producer": _refuse("cannot be copied", lambda: copy(producer), error_type=TypeError),
        "deepcopy_producer": _refuse("cannot be copied", lambda: deepcopy(producer), error_type=TypeError),
        "no_provisioning_identity": _refuse("not issued", lambda:
            handoff._resident._check_issued(prepared, context=True)),
    }
    changed_lookup = table.copy()
    changed_lookup[TOKENS[2], 3] = np.nextafter(raw[2, 3], np.float32(1))
    substituted = _Invocation(_freeze(changed_lookup), gamma)
    same_emits = substituted.rows()
    assert all(a.emitted.tobytes() == b.emitted.tobytes() for a, b in zip(same_emits, handles, strict=True))
    faults["wrong_lookup_same_emits"] = _refuse("lookup operands or gamma differ", lambda: substituted.claim(
        same_emits, raw, gamma, sources, roles, _forbidden))
    incomplete = _Invocation(table, gamma)
    incomplete_rows = incomplete.rows()
    _, incomplete_lease = incomplete.claim(incomplete_rows, raw, gamma, sources, roles, lambda quote: True)
    callbacks = []
    pair = _dispatch(incomplete_lease, products[0], saved=callbacks)
    _accept(incomplete_lease, roles, 0, pair[0])
    faults["missing_second_delivery"] = _refuse("missing delivery", incomplete_lease.close)
    faults["missing_second_late_delivery"] = _refuse("already retired", lambda: _accept(
        incomplete_lease, roles, 1, pair[1]))
    faults["missing_second_late_sender"] = _refuse("stale sender", lambda: callbacks[1](None))
    faults["missing_second_producer_replay"] = _refuse("invocation retired", lambda: incomplete.claim(
        incomplete_rows, raw, gamma, sources, roles, _forbidden))
    foreign = _Invocation(table, gamma)
    for case in ("missing", "substituted", "foreign", "alias", "reordered", "reprice"):
        attempt = _Invocation(table, gamma)
        rows = attempt.rows()
        other = foreign.rows()[-1]
        assert rows[-1].emitted.tobytes() == other.emitted.tobytes()
        assert all(a.tobytes() == b.tobytes() for a, b in zip(rows[-1].planes, other.planes, strict=True))
        candidate = {
            "missing": rows[:-1], "substituted": (*rows[:-1], replace(rows[-1])),
            "foreign": (*rows[:-1], other), "alias": (*rows[:-1], rows[0]),
            "reordered": (rows[1], rows[0], *rows[2:]), "reprice": rows,
        }[case]
        reprice = (lambda quote: False) if case == "reprice" else _forbidden
        if case == "reprice":
            descriptor = handoff._resident._describe_radix
        else:
            descriptor = _forbidden
        alias = attempt
        with patch.object(handoff._resident, "_describe_radix", descriptor), patch.object(codebook, "encode", _forbidden):
            faults[case] = _refuse("reprice refused" if case == "reprice" else "ordered row identity differs",
                                   lambda: attempt.claim(candidate, raw, gamma, sources, roles, reprice))
        faults[f"{case}_replay_through_alias"] = _refuse(
            "invocation retired", lambda: alias.claim(rows, raw, gamma, sources, roles, _forbidden))
    _refuse("ordered row identity differs", lambda: foreign.claim((), raw, gamma, sources, roles, _forbidden))

    for name, field, changed in (
        ("wrong_epsilon", "epsilon", 2e-6), ("early_bfloat16", "output_dtype", "bfloat16"),
        ("wrong_offset", "weight_offset", -1),
    ):
        lookup, rms = _graph(1)
        rms["attributes"][field] = changed
        faults[name] = _refuse("graph or positions differ", lambda: _Invocation(
            table, gamma, decode_graph=(lookup, rms)))
    lookup, rms = _graph(1)
    rms["inputs"] = ["wrong-residual-edge"]
    faults["wrong_predecessor"] = _refuse("graph or positions differ", lambda: _Invocation(
        table, gamma, decode_graph=(lookup, rms)))
    faults["wrong_position"] = _refuse("graph or positions differ", lambda: _Invocation(table, gamma, decode_start=3))
    faults["wrong_token"] = _refuse("graph or positions differ", lambda: _Invocation(table, gamma, decode_tokens=(2,)))
    for name, invalid in (("infinite", np.float32(np.inf)), ("square_overflow", np.finfo(np.float32).max)):
        bad = table.copy()
        bad[TOKENS[-1], 0] = invalid
        with np.errstate(over="ignore", invalid="ignore"):
            faults[name] = _refuse("nonfinite producer", lambda: _Invocation(_freeze(bad), gamma))
    near_limit = table.copy()
    near_limit[TOKENS[-1], 0] = np.nextafter(np.float32(sqrt(np.finfo(np.float32).max)), np.float32(0))
    finite = _Invocation(_freeze(near_limit), gamma)
    assert np.isfinite(finite.rows()[-1].emitted).all()
    faults["changed_fixture"] = _refuse("fixture, gamma or numeric contract differs", lambda: finite.claim(
        finite.rows(), near_limit[list(TOKENS)], gamma, sources, roles, _forbidden))

    wide = handoff._wide
    book = wide.codebook("radix255", np.ones(WIDTH, dtype="<f4"))
    slack = Fraction(wide.DOMAIN_SLACK)
    radius = WIDTH * slack**2
    edge = np.full(WIDTH, float(slack), dtype="<f4")
    handoff.screen._check_row(edge, book, radius)
    edge[-1] = np.nextafter(edge[-1], np.float32(np.inf))
    faults["gamma_energy_outside"] = _refuse("outside exact gamma-weighted domain", lambda:
        handoff.screen._check_row(edge, book, radius))

    ties = np.zeros(WIDTH, dtype="<f4")
    for index, half in enumerate((-1.5, -0.5, 0.5, 1.5)):
        tie = np.float32(half * float(book.scale))
        ties[3 * index:3 * index + 3] = (
            np.nextafter(tie, np.float32(-np.inf)), tie, np.nextafter(tie, np.float32(np.inf)),
        )
    low, high = handoff.screen._check_row(ties, book, radius)
    assert tuple(low[:12].astype(int) + wide.RADIX * high[:12].astype(int)) == (
        -2, -2, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2,
    )

    print(json.dumps({"phase_rows": producer.phase_rows, "producer_encodes": len(calls),
                      "preparation_encodes": 0, "epsilon_bits": "0x358637bd",
                      "products": len(products), "inert_replies": 2 * len(products),
                      "quantizer_tie_and_adjacent_checks": 12, "gamma_energy_equality_accepted": True,
                      "finite_square_boundary_accepted": True, "faults": faults},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    with ExitStack() as blocked:
        for name in ("pllm.runtime.shared_mpc.ReferenceDealer", "subprocess.Popen", "os.posix_spawn", "os.fork",
                     "socket.socket", "socket.socketpair", "multiprocessing.Pipe", "threading.Thread.start"):
            blocked.enter_context(patch(name, _forbidden))
        for module, name in ((KEY, "_read_bounded_checkpoint"), (handoff._resident, "_read_joined_source"),
                             (WIRE.NativeKeyCache, "__init__")):
            blocked.enter_context(patch.object(module, name, _forbidden))
        main()
