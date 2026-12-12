from hashlib import sha256
from io import BytesIO
import json
from struct import pack

import pytest

import pinned_source_reference
import program_pin_reference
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


def test_program_cli_binds_full_width_metadata_and_independent_source_pins(
        pinned_metadata, tmp_path, monkeypatch, capsys):
    config, storage = pinned_metadata
    inventory_path = tmp_path / "storage.json"
    inventory_path.write_bytes(storage)
    absent_blob = tmp_path / "not-a-checkpoint"
    argv = ["--program", str(absent_blob), str(inventory_path)]
    expected_source = (
        "0b8e9708f8bc3c44ccaa8b1aa46d4731efdc190ba5d3f50e4b67cca63435e3d8",
        "229f5b1f2951a1717f60b7693f0911344f40b6f5f6f590f0b78da6210d0c6671",
    )
    read_bytes = dict(authenticate=988_097_824, source=988_065_536, replay=1_260_334_848)

    def assert_bindings(path, inventory, plan, rotary, *, expected_semantic, **pins):
        assert path == absent_blob
        assert len(inventory) == 290 and inventory["model.embed_tokens.weight"] == [151_936, 896]
        assert plan == pinned_semantic_plan(config, storage)
        assert len(rotary) == 48 and rotary == pinned_rotary(plan)
        assert expected_semantic == "9789aca4a6a9f8623ad463f4ecf63a1608feb8c71ce1b830563566784dccd19a"
        assert pins["expected_source"] == expected_source
        assert pins["shard_size"] == 988_097_824 and pins["header_size"] == 32_280
        return dict(ledger="a" * 64, program="b" * 64, read_bytes=read_bytes)

    monkeypatch.setattr(program_pin_reference, "retained_program_pin", assert_bindings)
    pinned_source_reference.main(argv)
    assert json.loads(capsys.readouterr().out) == {
        "capacity": "decoder.v1", "schedule": "tensor-v1", "geometry": [1, 2, 2, 151_936],
        "profile": "fusefss.dense-rope-checked-energy-ring50-q12.v1",
        "ordered_ieee": expected_source[0], "q12_source": expected_source[1],
        "semantic_plan": pinned_source_reference.PLAN_SHA256, "read_bytes": read_bytes,
        "ledger": "a" * 64, "program": "b" * 64,
    }

    inventory_path.write_bytes(storage.replace(b'"BF16"', b'"F16"', 1))
    with pytest.raises(ValueError, match="storage pin"):
        pinned_source_reference.main(argv)
    assert capsys.readouterr().out == ""

    inventory_path.write_bytes(storage)
    monkeypatch.setattr(pinned_source_reference, "ROTARY_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="rotary F32 pin"):
        pinned_source_reference.main(argv)
    assert capsys.readouterr().out == ""


def test_program_geometry_refuses_before_open(pinned_metadata, tmp_path):
    plan = pinned_semantic_plan(*pinned_metadata)
    inventory = {name: shape for name, shape, _ in json.loads(pinned_metadata[1])}
    plan["decode"]["maximum_key_sequence"] = 3
    with pytest.raises(ValueError, match="ordinary Program geometry"):
        pinned_source_reference._pinned_program(tmp_path / "absent", inventory, plan, {})


def test_source_cli_keeps_source_only_output(tmp_path, monkeypatch, capsys):
    data, shapes, pins = generated_shard()
    inventory = tmp_path / "storage.json"
    inventory.write_text(json.dumps([[name, shape, "BF16"] for name, shape in shapes.items()]))
    blob = tmp_path / "generated.safetensors"
    blob.write_bytes(data)
    plan = {}
    semantic = sha256(pinned_source_reference.canonical_stream(
        pinned_source_reference.PLAN_SCHEMA, plan,
    )).hexdigest()
    monkeypatch.setattr(pinned_source_reference, "PUBLISHER_PINS", pins)
    monkeypatch.setattr(pinned_source_reference, "pinned_semantic_plan", lambda *_: plan)
    monkeypatch.setattr(pinned_source_reference, "PLAN_SHA256", semantic)
    monkeypatch.setattr(pinned_source_reference, "pinned_rotary", lambda _: ROTARY)

    pinned_source_reference.main([str(blob), str(inventory)])
    ieee, q12 = _shard_digests(BytesIO(data), shapes, ROTARY, **pins)
    assert json.loads(capsys.readouterr().out) == dict(
        ordered_ieee=ieee, q12_source=q12, semantic_plan=semantic,
    )
