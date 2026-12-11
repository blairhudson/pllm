"""Generated reference vectors; no OpenFHE build, keys, or checkpoint."""
import hashlib
import json
import os

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_mlp_key_trace as trace


def test_projection_calls_only_rotate_an_existing_giant_sum():
    table = np.zeros((trace.WIDTH, trace.WIDTH))
    babies = [(baby, 0, trace.STRIDE) for baby in range(1, 8)]
    assert trace.projection_calls(table) == babies
    table[19, 43] = -1
    assert trace.projection_calls(table) == babies + [(1, 1, 8 * trace.STRIDE), (0, 1, 8 * trace.STRIDE)]


def test_three_key_schedule_from_admitted_fixture():
    calls = trace.trace(trace.fixture()[1])
    keys = list(map(trace.physical_key, calls))
    states = trace.schedule(keys, 3, "offline")
    epoch, spool = trace.ingress(trace.records(trace.EPOCH), trace.AuthenticatedRequest(trace.EPOCH))
    result = trace.replay(calls, epoch, spool, states)
    assert [call[0] for call in calls] == [0] * 100 + [1] * 100
    wire = json.dumps(calls, separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() == "d61beeb16f795cde503858072cf6aec424f92c4e8501dc7bef29dad6761d4197"
    assert result["loads"] == trace.minimum_installs(keys, 3) == 11
    assert result["peak_keys"] == 3 and result["reloads"] == 5
    assert result["read_bytes"] == 3_414_163_456


@pytest.mark.parametrize("fault", ["none", "old-stream", "old-control-and-stream", "short", "invalid-tag"])
def test_local_request_epoch_before_first_record(fault):
    fresh = os.urandom(32)
    old = os.urandom(32)
    old_epoch = "1" * 32
    stream = trace.records(old_epoch if "stream" in fault else trace.EPOCH)
    response = fresh + trace.EPOCH.encode()
    if fault == "old-control-and-stream":
        response = old + old_epoch.encode()
    elif fault == "short":
        response = response[:-1]
    elif fault == "invalid-tag":
        response = response[:-1] + b"G"
    # Anonymous pipe supplied by the trusted launcher; control parser is
    # intentionally not a public authenticator for arbitrary response bytes.
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as request:
        with os.fdopen(writer, "wb") as client:
            client.write(response)
        control = request.read(64)
    if fault == "none":
        assert trace.ingress(stream, trace.local_pipe_control(fresh, control))[0] == trace.EPOCH
    else:
        reason = {"old-stream": "invalid key ingress", "invalid-tag": "invalid epoch"}.get(
            fault, "invalid local request binding")
        with pytest.raises(ValueError, match=reason):
            trace.ingress(stream, trace.local_pipe_control(fresh, control))
