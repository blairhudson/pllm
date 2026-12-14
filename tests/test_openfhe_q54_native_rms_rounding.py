"""CPU checks for the native observer's public commitments, not live evidence."""

import re
from hashlib import blake2b
from pathlib import Path
from struct import pack, unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_residual as roots
from examples.benchmarks import openfhe_q54_execution_error_rms_events as events
from examples.benchmarks import openfhe_q54_execution_error_rms_weighted as weighted


HEADER = (Path(__file__).resolve().parents[1]
          / "benchmarks/native/openfhe_refresh/q54_rms_rounding.h").read_text()


def _table(name):
    return re.search(rf"\b{name}\{{\{{(.*?)\}}\}};", HEADER, re.DOTALL)[1]


def _digest(data):
    return blake2b(data, digest_size=32).hexdigest()


def test_all_native_sites_match_canonical_delayed_rms_events(public_phases):
    sites = [tuple(map(int, re.findall(r"\d+", record)))
             for record in re.findall(r"\{([^{}]+)\}", _table("sites"))]
    _, programs = public_phases
    assert len(programs) == 3
    assert len(sites) == 34
    assert sum(site[-1] == 0 for site in sites) == 26
    assert sum(site[-1] != 0 for site in sites) == 8
    for shape, program in zip(events.U.TWO_DECODE_SHAPES, programs, strict=True):
        records = tuple(unpack_from("<HHH", record) for record in program)
        schedule = events._event_schedule(shape, records, parameters.public_profile())
        assert sites == [
            (event.ssa, *records[event.ssa - 1][1:], event.source, event.target, event.scalar or 0)
            for event in schedule
        ]


def test_native_basis_and_scales_match_public_profile():
    profile = parameters.public_profile()
    basis = b"".join(pack("<QQ", modulus, root) for modulus, root in profile.q)
    assert re.search(r'basis_pin\s*=\s*"([0-9a-f]{64})"', HEADER)[1] == _digest(basis)
    assert [float.fromhex(word) for word in re.findall(r"0x[\da-f.]+p[+-]\d+", _table("scales"))] == [
        float(profile.scale(n)) for n in range(46, 55)
    ]


@pytest.fixture(scope="module")
def public_phases():
    operands = events.U._generated_composition_operands()
    phases = events.U._checked_generated_candidate(*operands).phases
    programs = tuple(events.U._audit_packed_wire(phase[1], "Q54 native RMS rounding") for phase in phases)
    return phases, programs


@pytest.mark.parametrize("phase", range(3))
def test_native_v_support_and_weights_match_directed_checker(public_phases, phase):
    phases, programs = public_phases
    rows = (4, 1, 1)[phase]
    gamma = programs[phase][71][6:]
    diagonals = phases[phase][2][:-65536]
    assert re.findall(r'"([0-9a-f]{64})"', _table("gamma_pins"))[phase] == _digest(gamma)
    assert re.findall(r'"([0-9a-f]{64})"', _table("diagonal_pins"))[phase] == _digest(diagonals)

    gamma = np.frombuffer(gamma, dtype="<f8").reshape(1024, 4)
    v = np.frombuffer(diagonals, dtype="<f8").reshape(2, 1024, 1024, rows)[1]
    destinations, supports, weights = weighted._geometry(rows)
    destinations = np.array(destinations)
    destination = (destinations % 4096 // 4)[:, None]
    row = (destinations % 4)[:, None]
    offset = (supports - destinations[:, None]) % 65536 // 4
    source = (destination + offset) % 1024
    wire = (destination + offset // 8 * 8) % 1024
    assert np.array_equal(np.abs(gamma[source, row] * v[offset, wire, row]), weights)

    # An extra 4096-slot replica is physically different even when its weight
    # is identical; the native observer must visit each root separately.
    root = np.array(roots._slot_roots(131072))
    exponents = np.array([pow(5, int(slot), 262144) for slot in destinations])
    forward = np.array([pow(625, k, 262144) for k in range(1024)])
    assert np.array_equal((exponents[:, None] * forward[offset] % 262144) // 2, root[supports])
