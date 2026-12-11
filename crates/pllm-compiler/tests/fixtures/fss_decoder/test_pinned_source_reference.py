from hashlib import sha256
from io import BytesIO
import json
from struct import pack

import pytest

from pinned_source_reference import _authenticate, _checked_chunks, _shard_digests, pinned_rotary
from semantic_plan_reference import pinned_semantic_plan
from source_digest_reference import ROTARY, _raw_q12, source_digests
from test_semantic_plan_reference import pinned_metadata


def generated_shard():
    # Physical offsets deliberately reverse lexical order, including BF16 ties.
    header = json.dumps({
        "z": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
        "a": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [2, 6]},
    }).encode()
    data = pack("<Q", len(header)) + header + pack("<3H", 0xBF80, 0x3900, 0x39C0)
    pins = dict(shard_size=len(data), shard_digest=sha256(data).hexdigest(),
                header_size=len(header), header_digest=sha256(header).hexdigest())
    return data, {"z": [1], "a": [1, 2]}, pins


def test_authenticated_digest_uses_lexical_order_across_chunks(monkeypatch):
    import pinned_source_reference

    monkeypatch.setattr(pinned_source_reference, "CHUNK_BYTES", 2)
    data, inventory, pins = generated_shard()
    expected = source_digests({
        "a": ("bf16", [1, 2], ("3900", "39c0")),
        "z": ("bf16", [1], ("bf80",)),
    }, ROTARY)
    assert _shard_digests(BytesIO(data), inventory, ROTARY, **pins) == expected


def test_bf16_stream_rounds_exact_half_ties_and_rejects_nonfinite():
    assert _raw_q12("bf16", pack("<4H", 0x3900, 0x39C0, 0xB900, 0xB9C0)) == pack(
        "<4q", 0, 2, 0, -2,
    )
    with pytest.raises(ValueError, match="nonfinite"):
        _raw_q12("bf16", pack("<H", 0x7F80))


def test_publisher_file_and_tensor_revalidation():
    data, inventory, pins = generated_shard()
    with pytest.raises(ValueError, match="shard digest"):
        _shard_digests(BytesIO(data[:-1] + b"\xff"), inventory, ROTARY, **pins)
    with pytest.raises(ValueError, match="short"):
        _shard_digests(BytesIO(data[:-1]), inventory, ROTARY, **pins)
    with pytest.raises(ValueError, match="tensor metadata"):
        _shard_digests(BytesIO(data), inventory | {"a": [2]}, ROTARY, **pins)

    stream = BytesIO(data)
    offset, size, digest = _authenticate(stream, inventory, **pins)["z"]
    stream.seek(offset + 1)
    stream.write(b"\x3f")
    with pytest.raises(ValueError, match="changed after authentication"):
        list(_checked_chunks(stream, offset, size, digest))


def test_full_width_rotary_joins_independent_semantics_with_metadata_pin(pinned_metadata):
    plan = pinned_semantic_plan(*pinned_metadata)
    rotary = pinned_rotary(plan)
    assert len(rotary) == 48
    assert len(set(rotary.values())) == 1
    theta, shape, cosine, sine = rotary["layer.0.rope_q"]
    assert (theta, shape) == (1_000_000, (2, 64))
    assert set(cosine[:64]) == {"3f800000"} and set(sine[:64]) == {"00000000"}
    assert cosine[64] == cosine[96] == "3f0a5140"
    assert sine[64] == sine[96] == "3f576aa4"
    rope = next(op for op in plan["decode"]["operations"] if op["id"] == "layer.0.rope_q")
    rope["attributes"]["theta"] //= 2
    with pytest.raises(ValueError, match="rotary semantics"):
        pinned_rotary(plan)
