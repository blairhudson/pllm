from contextlib import contextmanager
from copy import deepcopy
import json
from dataclasses import replace
from hashlib import sha256
from itertools import accumulate, product
import os
from pathlib import Path
from struct import pack
from weakref import ref

import pytest

import pinned_source_reference
import program_pin_reference
from oracle import ieee_q12
from program_pin_reference import (
    Affine, Coefficients, Dot, HALF, MAX_MATRIX_AXIS, Matrix, NO_TENSOR, READ_BYTES, dot_bounds,
    ledger_row, linear_bounds, literal_coefficients, norm_bounds, program_digest, program_witness,
    raw_linear_bounds, retained_program_pin,
    scan_projection, scan_tied_head, seal_nodes, wide,
)
from semantic_plan_reference import (
    PLAN_SCHEMA, PLAN_SHA256, _plan, canonical_stream, normalized_config, semantic_plan,
)
from source_digest_reference import EMBEDDING, EXPECTED_IEEE, EXPECTED_SOURCE, ROTARY, TENSORS, source_digests

LEDGER = "37d7ceb002ee1b5f0f144581b4b606501da2308e602afb8e4430855cad1dcd04"
PROGRAM = "c7c6c88cab1a431a80aa970dfa499762ba2d6dfe5690a25920cba74b772d8110"
GROUPED_IEEE = "d56789277fb9d40e5dd3c02388708112a9469919e30ed9351caeb3b766e81884"
GROUPED_SOURCE = "75f9638cab8099400cc6b6054bfc810215c59f0a838fd113d305f2037a146460"
GROUPED_PLAN = "b7190a09c50a610347adcf5b00f742f1ea13dfdd60c07f5354ad630973f39aad"
GROUPED_LEDGER = "780f18a190ba6606f302dd3b2aa508f7a9b01db44bf35bcd9e4718f5b534b271"
GROUPED_PROGRAM = "0d26343516542dc8d1d6980aeae0533e9d6433701caa1b82d609c94f52d5b00b"


@pytest.fixture
def retained_bf16_fixture(tmp_path):
    height = MAX_MATRIX_AXIS + 1
    plan = _plan({**normalized_config(), "vocab_size": height})
    tensors = {
        name: ("bf16", shape, tuple(pack(">f", ieee_q12(dtype, word) / 4096)[:2].hex()
                                    for word in words))
        for name, (dtype, shape, words) in TENSORS.items()
    }
    tensors[EMBEDDING] = "bf16", (height, 2), (
        ("3e00", "be80") + ("3b80", "bc00") * (height - 2) + ("bf00", "3f20")
    )
    header, payload = {}, bytearray()
    for name, (_, shape, words) in sorted(tensors.items(), reverse=True):
        start = len(payload)
        for word in words:
            payload.extend(bytes.fromhex(word)[::-1])
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [start, len(payload)]}
    header_bytes = json.dumps(header).encode()
    data = pack("<Q", len(header_bytes)) + header_bytes + payload
    path = tmp_path / "generated.safetensors"
    path.write_bytes(data)
    inventory = {name: row["shape"] for name, row in header.items()}
    expected_source = source_digests(tensors, ROTARY)
    pins = dict(shard_size=len(data), shard_digest=sha256(data).hexdigest(),
                header_size=len(header_bytes), header_digest=sha256(header_bytes).hexdigest(),
                expected_source=expected_source,
                expected_semantic=sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest())
    return path, inventory, plan, tensors, pins


def test_retained_program_exhausts_exact_passes_and_releases_matrix_sums(
        retained_bf16_fixture, monkeypatch):
    path, inventory, plan, tensors, pins = retained_bf16_fixture
    reads, streams = [], []
    checked_chunks = pinned_source_reference._checked_chunks

    def observe(stream, offset, size, expected):
        streams.append(stream._stream)
        reads.append((stream._phase, offset, size))
        yield from checked_chunks(stream, offset, size, expected)

    class RowSums(bytearray):
        pass

    scans = []

    def observe_scan(scan):
        def checked(*args):
            assert all(sums() is None for sums in scans)
            *stats, sums = scan(*args)
            tracked = RowSums(sums)
            scans.append(ref(tracked))
            return *stats, tracked
        return checked

    monkeypatch.setattr(pinned_source_reference, "CHUNK_BYTES", 4094)
    monkeypatch.setattr(pinned_source_reference, "_checked_chunks", observe)
    for name in ("scan_projection", "scan_tied_head"):
        monkeypatch.setattr(program_pin_reference, name,
                            observe_scan(getattr(program_pin_reference, name)))
    result = retained_program_pin(path, inventory, plan, ROTARY, **pins)
    assert len({id(stream) for stream in streams}) == 1 and streams[0].closed
    assert len(scans) == 8 and all(sums() is None for sums in scans)
    source = [(offset, size) for phase, offset, size in reads if phase == "source"]
    replay = [(offset, size) for phase, offset, size in reads if phase == "replay"]
    embedding_size = 4 * inventory[EMBEDDING][0]
    embedding, = (extent for extent in source if extent[1] == embedding_size)
    assert len(source) == len(inventory)
    assert sorted(replay) == sorted(source + [embedding])
    payload_bytes = sum(size for _, size in source)
    assert result["read_bytes"] == dict(authenticate=path.stat().st_size, source=payload_bytes,
                                       replay=payload_bytes + embedding_size)

    # Cross-check unchanged lowering via the pre-existing literal path.
    _, _, ledger, program = program_witness(
        plan, tensors=literal_coefficients(tensors), expected_source=pins["expected_source"],
    )
    assert (result["ledger"], result["program"]) == (ledger, program)


@pytest.mark.parametrize(("fault", "error"), (
    ("semantic", "semantic plan pin"),
    ("ieee", "coefficient source pins"),
    ("q12", "coefficient source pins"),
    ("shard", "shard digest"),
    ("extent", "regular file of the pinned size"),
    ("symlink", "regular file of the pinned size"),
    ("replay", "changed after authentication"),
    ("identity", "descriptor identity changed"),
    ("abandon", "pass did not exhaust"),
))
def test_retained_program_does_not_return_candidate_on_failure(
        retained_bf16_fixture, monkeypatch, fault, error):
    path, inventory, plan, _, pins = retained_bf16_fixture
    result = None
    streams = []
    checked_chunks = pinned_source_reference._checked_chunks
    embedding_size = 4 * inventory[EMBEDDING][0]
    embedding_replays = 0

    def fault_chunks(stream, offset, size, expected):
        nonlocal embedding_replays
        streams.append(stream._stream)
        if stream._phase == "replay" and size == embedding_size:
            embedding_replays += 1
            if fault == "replay" and embedding_replays == 2:
                with path.open("r+b") as writer:
                    assert ieee_q12("bf16", "3b80") == ieee_q12("bf16", "3b81")
                    writer.seek(offset + 4)
                    writer.write(b"\x81")  # Same extent and Q12, different IEEE.
        yield from checked_chunks(stream, offset, size, expected)
        if fault == "identity" and stream._phase == "replay" and embedding_replays == 2:
            # The final range has already passed its digest check.
            path.chmod((path.stat().st_mode & 0o777) ^ 0o200)

    monkeypatch.setattr(pinned_source_reference, "_checked_chunks", fault_chunks)
    if fault == "semantic":
        pins["expected_semantic"] = "0" * 64
    elif fault == "ieee":
        pins["expected_source"] = ("0" * 64, pins["expected_source"][1])
    elif fault == "q12":
        pins["expected_source"] = (pins["expected_source"][0], "0" * 64)
    elif fault == "shard":
        pins["shard_digest"] = "0" * 64
    elif fault == "extent":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "symlink":
        target = path.rename(path.with_suffix(".original"))
        path.symlink_to(target)
    elif fault == "abandon":
        def abandon(plan, coefficients, rotary, semantic):
            next(coefficients.rows(EMBEDDING))
            return (), (), "invalid-ledger", "invalid-program"

        monkeypatch.setattr(program_pin_reference, "_coefficient_witness", abandon)

    with pytest.raises(ValueError, match=error):
        result = retained_program_pin(path, inventory, plan, ROTARY, **pins)
    assert result is None and all(stream.closed for stream in streams)


def test_retained_program_uses_snapshots_after_source_pins(retained_bf16_fixture, monkeypatch):
    path, inventory, plan, _, pins = retained_bf16_fixture
    rotary = deepcopy(ROTARY)
    expected = retained_program_pin(path, inventory, plan, rotary, **pins)
    replay = program_pin_reference._coefficient_witness
    expected_inventory, expected_plan, expected_rotary = deepcopy((inventory, plan, rotary))

    def mutate_callers(owned_plan, coefficients, owned_rotary, semantic):
        assert coefficients.source.hex() == pins["expected_source"][1]
        inventory[EMBEDDING][1] = 100
        plan["prefill"]["operations"][1]["attributes"]["weight"] = "other"
        name = next(iter(rotary))
        theta, shape, cosine, sine = rotary[name]
        rotary[name] = (theta, shape, sine, cosine)
        assert owned_plan == expected_plan and owned_rotary == expected_rotary
        assert {name: list(coefficients.shape(name)) for name in coefficients.tensors} == expected_inventory
        return replay(owned_plan, coefficients, owned_rotary, semantic)

    monkeypatch.setattr(program_pin_reference, "_coefficient_witness", mutate_callers)
    assert retained_program_pin(path, inventory, plan, rotary, **pins) == expected


@pytest.mark.parametrize("phase", ("open", "source", "close"))
def test_retained_program_rejects_replaced_parent_and_path(
        retained_bf16_fixture, tmp_path, monkeypatch, phase):
    original, inventory, plan, _, pins = retained_bf16_fixture
    parent = tmp_path / "publisher"
    parent.mkdir()
    path = original.rename(parent / original.name)
    data = path.read_bytes()
    moved = tmp_path / "publisher-moved"
    result = None
    streams = []

    def replace_path(stream):
        before = pinned_source_reference._file_identity(os.fstat(stream.fileno()))
        parent.rename(moved)
        parent.mkdir()
        path.write_bytes(data)
        assert pinned_source_reference._file_identity(os.fstat(stream.fileno())) == before

    @contextmanager
    def open_and_replace(*args, **kwargs):
        with open(*args, **kwargs) as stream:
            streams.append(stream)
            if phase == "open":
                replace_path(stream)
            yield stream
            if phase == "close":
                # This runs after the final pass check, just before actual close.
                replace_path(stream)

    checked_chunks = pinned_source_reference._checked_chunks

    def replace_during_source(shard, offset, size, expected):
        yield from checked_chunks(shard, offset, size, expected)
        if phase == "source" and shard._phase == "source" and not moved.exists():
            replace_path(shard._stream)

    monkeypatch.setattr(pinned_source_reference, "open", open_and_replace, raising=False)
    monkeypatch.setattr(pinned_source_reference, "_checked_chunks", replace_during_source)
    with pytest.raises(ValueError, match="publisher pathname identity changed"):
        result = retained_program_pin(path, inventory, plan, ROTARY, **pins)
    assert result is None and len(streams) == 1 and streams[0].closed


def test_retained_program_suppresses_candidate_on_close_failure(retained_bf16_fixture, monkeypatch):
    path, inventory, plan, _, pins = retained_bf16_fixture
    streams = []
    result = None

    @contextmanager
    def failing_close(*args, **kwargs):
        with open(*args, **kwargs) as stream:
            streams.append(stream)
            yield stream
        raise OSError("simulated close failure")

    monkeypatch.setattr(pinned_source_reference, "open", failing_close, raising=False)
    with pytest.raises(OSError, match="simulated close failure"):
        result = retained_program_pin(path, inventory, plan, ROTARY, **pins)
    assert result is None and len(streams) == 1 and streams[0].closed


def grouped_fixture():
    plan = _plan({**normalized_config(), "hidden_size": 4, "num_attention_heads": 2})
    tensors = {}
    for name, (dtype, shape, words) in TENSORS.items():
        if name.endswith("down_proj.weight"):
            tensors[name] = dtype, (4, 2), words * 2
            continue
        expand_rows = name.endswith(("q_proj.weight", "o_proj.weight"))
        if len(shape) == 2:
            rows = []
            for a, b in zip(words[::2], words[1::2], strict=True):
                negative_b = f"{int(b, 16) ^ (1 << (len(b) * 4 - 1)):0{len(b)}x}"
                rows.extend((a, b, negative_b, a))
            shape, words = (shape[0] * (2 if expand_rows else 1), 4), tuple(rows)
        if expand_rows or (len(shape) == 1 and name.endswith(("norm.weight", "q_proj.bias"))):
            if len(shape) == 1:
                shape = (4,)
            words = words * 2
        tensors[name] = dtype, shape, words
    return plan, tensors


@pytest.fixture
def grouped_files(tmp_path):
    plan, tensors = grouped_fixture()
    files = {}

    def chunks(path, size):
        with path.open("rb") as source:
            yield from iter(lambda: source.read(size), b"")

    for index, (name, (dtype, shape, read)) in enumerate(literal_coefficients(tensors).items()):
        path = tmp_path / str(index)
        path.write_bytes(b"".join(read()))
        size = 3 * (4 if dtype == "f32" else 2)  # Split four-wide rows across chunks.
        files[name] = path, (dtype, shape, lambda path=path, size=size: chunks(path, size))
    return plan, tensors, files


def test_file_backed_replay_rejects_source_and_replay_substitution(grouped_files):
    plan, tensors, files = grouped_files
    expected = source_digests(tensors, ROTARY)
    path, _ = files["model.layers.0.self_attn.k_proj.weight"]
    inventory = {name: entry for name, (_, entry) in files.items()}
    name = "model.layers.0.self_attn.k_proj.weight"
    dtype, shape, original_read = inventory[name]

    with pytest.raises(ValueError, match="source pins differ"):
        program_witness(plan, tensors=inventory, expected_source=(EXPECTED_IEEE, EXPECTED_SOURCE))

    def changed_after_authentication():
        yield from original_read()
        # Same extent, same path, still valid BF16: change a coefficient after
        # the source pass. No witness may escape even when the changed row fits.
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    inventory[name] = dtype, shape, changed_after_authentication
    with pytest.raises(ValueError, match="coefficient replay differs"):
        program_witness(plan, tensors=inventory, expected_source=expected)


@pytest.mark.parametrize(("shape", "chunk", "error"), (
    ((5, 16_384), bytes(READ_BYTES + 2), "invalid bounded coefficient chunk"),
    ((2,), bytes(1), "invalid bounded coefficient chunk"),
    ((2,), bytes(2), "coefficient extent differs"),
))
def test_coefficient_reader_rejects_oversized_unaligned_or_short_stream(shape, chunk, error):
    inventory = {"generated": ("bf16", shape, lambda: iter((chunk,)))}
    with pytest.raises(ValueError, match=error):
        Coefficients(inventory, {}, (EXPECTED_IEEE, EXPECTED_SOURCE))


def test_file_backed_grouped_program_pin(grouped_files):
    plan, tensors, files = grouped_files
    source = GROUPED_IEEE, GROUPED_SOURCE
    assert source_digests(tensors, ROTARY) == source
    assert sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest() == GROUPED_PLAN
    opens = []

    def count_reads(name, read):
        opens.append(name)
        return read()

    inventory = {name: (dtype, shape, lambda name=name, read=read: count_reads(name, read))
                 for name, (_, (dtype, shape, read)) in files.items()}
    witness = program_witness(plan, tensors=inventory, expected_source=source)
    for role in ("q", "k", "v"):
        for kind in ("weight", "bias"):
            # Source authentication and exactly one replay of each projection input.
            assert opens.count(f"model.layers.0.self_attn.{role}_proj.{kind}") == 2
    assert witness == program_witness(plan, tensors=literal_coefficients(tensors), expected_source=source)
    nodes, seals, ledger, program = witness
    assert (ledger, program) == (GROUPED_LEDGER, GROUPED_PROGRAM)
    key = nodes[3]
    assert key.affine.original == Matrix(2, 4, 6144, 3072, 13_107_200, 10_485_760)
    assert key.affine.weighted == Matrix(2, 4, 25_264_128, 12_681_216,
                                        221_627_023_360_000, 177_301_618_688_000)
    assert (key.scalar, key.energy) == ((-6466, 6593), 54_390_625)
    assert nodes[14].code[3] == nodes[18].code[3] == 2
    assert nodes[19].shape == (1, 2, 4)
    assert nodes[19].energy == 2 * nodes[18].energy
    assert nodes[31].code[2] == nodes[0].code[1]  # Tied output head.

    weighted = replace(key.affine.weighted, row_l1=key.affine.weighted.row_l1 + 1)
    changed = replace(key.affine, weighted=weighted)
    assert changed.output_energy((64, -32)) == key.affine.output_energy((64, -32))
    for prefix in (True, False):
        assert changed.raw_bounds(4096, -2048, prefix=prefix) == key.affine.raw_bounds(
            4096, -2048, prefix=prefix,
        )
    variant = nodes[:3] + (replace(key, affine=changed),) + nodes[4:]
    context, changed_seals = seal_nodes(variant, bytes.fromhex(GROUPED_SOURCE), GROUPED_PLAN)
    assert [i for i, (before, after) in enumerate(zip(seals, changed_seals, strict=True))
            if before != after] == [3]
    changed_ledger = sha256(context + b"".join(changed_seals)).digest()
    assert changed_ledger.hex() != ledger
    assert program_digest(variant, changed_ledger, bytes.fromhex(GROUPED_SOURCE), GROUPED_PLAN) != program


def tied_head_fixture(path, height):
    plan = _plan({**normalized_config(), "vocab_size": height})
    first, middle, last = (5121, -8193), (17, -29), (-10241, 3073)
    words = tuple(pack(">f", value / 4096).hex()
                  for row in (first, *([middle] * (height - 2)), last) for value in row)
    tensors = {**TENSORS, EMBEDDING: ("f32", (height, 2), words)}
    inventory = literal_coefficients(tensors)
    _, _, literal = inventory[EMBEDDING]
    path.write_bytes(b"".join(literal()))
    opens = []

    def read():
        opens.append(None)
        with path.open("rb") as source:
            yield from iter(lambda: source.read(4092), b"")  # Split rows across chunks.

    inventory[EMBEDDING] = "f32", (height, 2), read
    return plan, inventory, source_digests(tensors, ROTARY), opens


@pytest.mark.parametrize("height", (MAX_MATRIX_AXIS, MAX_MATRIX_AXIS + 1))
def test_tied_head_file_backed_program_pin(tmp_path, height):
    plan, inventory, source, opens = tied_head_fixture(tmp_path / "embedding", height)
    assert "lm_head.weight" not in inventory
    nodes, seals, ledger, program = program_witness(plan, tensors=inventory, expected_source=source)
    assert len(opens) == 3  # Source, lookup, then one authenticated head reread.
    lookup, head = nodes[0], nodes[31]
    assert head.code == (1, 30, lookup.code[1], NO_TENSOR, 0)
    assert (lookup.scalar, lookup.energy) == ((-10241, 5121), 10241 ** 2 + 3073 ** 2)
    # Signed floor of a negative raw bound differs from truncation toward zero.
    assert head.scalar == (-15428, 15427)
    scalar_fallback = height * max(map(abs, head.scalar)) ** 2
    if height > MAX_MATRIX_AXIS:
        assert head.affine is None
        assert head.energy == scalar_fallback
        coefficients = Coefficients(inventory, ROTARY, source)
        maximum, signs = scan_tied_head(coefficients.rows(EMBEDDING), height, 2)
        assert maximum == lookup.energy
        assert signs[:32] == wide(5121, signed=True) + wide(-8193, signed=True)
        assert signs[-32:] == wide(3073, signed=True) + wide(-10241, signed=True)
        assert linear_bounds(nodes[30], signs, (0,) * height, maximum, None) == head.scalar
    else:
        assert head.energy < scalar_fallback
    assert nodes[32].scalar == (0, height - 1)
    pins = json.loads(Path(__file__).with_name("tied_head_program_pins.json").read_text())
    assert {
        "height": height, "ieee": source[0], "source": source[1],
        "semantic": sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest(),
        "lookup_seal": seals[0].hex(), "head_seal": seals[31].hex(),
        "ordered_seals": sha256(b"".join(seals)).hexdigest(), "ledger": ledger, "program": program,
    } == pins[height - MAX_MATRIX_AXIS]


def test_tied_head_refuses_tail_substitution_on_head_reread(tmp_path):
    path = tmp_path / "embedding"
    plan, inventory, source, opens = tied_head_fixture(path, MAX_MATRIX_AXIS + 1)
    dtype, shape, read = inventory[EMBEDDING]

    def substituted_head():
        if len(opens) == 2:
            with path.open("r+b") as target:
                offset = target.seek(-4, 2)
                # Change only the lowest mantissa bit of the final word.
                changed = target.read(1)[0] ^ 1
                target.seek(offset)
                target.write(bytes([changed]))
        yield from read()

    inventory[EMBEDDING] = dtype, shape, substituted_head
    with pytest.raises(ValueError, match="coefficient replay differs"):
        program_witness(plan, tensors=inventory, expected_source=source)
    assert len(opens) == 3


def test_rectangular_signed_prefix_complete_and_bias(tmp_path):
    # Positive-only input makes complete and prefix differ. Exhaust the corners
    # independently; bias belongs after the signed floor of the complete dot.
    rows = ((511, -1025, 513), (-2049, 513, 256))
    bias = (-3, 5)
    producer = replace(program_witness()[0][1], shape=(1, 2, 3), scalar=(1, 3), energy=27)
    words = tuple(pack(">f", value / 4096).hex() for row in rows for value in row)
    path = tmp_path / "projection"
    path.write_bytes(b"".join(bytes.fromhex(word)[::-1] for word in words))

    def chunks():
        with path.open("rb") as source:
            yield from iter(lambda: source.read(8), b"")

    expected = source_digests({"projection": ("f32", (2, 3), words)}, {})
    coefficients = Coefficients({"projection": ("f32", (2, 3), chunks)}, {}, expected)
    matrix, weighted, signs = scan_projection(
        coefficients.rows("projection"), 2, 3, (-4096, 2048, 8192),
    )
    proof = Affine.from_scan(1, producer, matrix, weighted)
    assert (proof.beta, proof.beta_min, proof.beta_max, proof.beta_prefix,
            proof.beta_energy) == (NO_TENSOR, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="requires zero beta"):
        Affine.from_scan(1, replace(producer, code=(2, 0, 1, 42, 0)), matrix, weighted)
    assert proof.original == Matrix(2, 3, 2818, 2560, 6_102_021, 4_527_106)
    assert proof.weighted == Matrix(2, 3, 11_540_480, 10_485_760,
                                    102_387_834_421_248, 75_939_337_732_096)
    signed_totals = ((1024, -1025), (769, -2049))
    assert signs == b"".join(wide(sum_, signed=True) for pair in signed_totals for sum_ in pair)
    outputs = []
    conservative_prefixes = ((-3075, 3072), (-6147, 2307))
    for row, totals, offset, expected_prefix in zip(
        rows, signed_totals, bias, conservative_prefixes, strict=True,
    ):
        prefixes = [(0, *accumulate(x * w for x, w in zip(xs, row, strict=True)))
                    for xs in product(producer.scalar, repeat=3)]
        complete = [sums[-1] for sums in prefixes]
        prefix = [value for sums in prefixes for value in sums]
        bounded_prefix, bounded_complete = raw_linear_bounds(producer, *totals, HALF - 1, proof)
        assert bounded_prefix == expected_prefix
        assert bounded_prefix[0] <= min(prefix) <= max(prefix) <= bounded_prefix[1]
        assert bounded_complete == (min(complete), max(complete))
        outputs.extend(value // 4096 + offset for value in complete)
    assert linear_bounds(producer, signs, bias, matrix.max_row_energy, proof) == (
        min(outputs), max(outputs),
    ) == (-4, 5)
    unit_input = replace(producer, scalar=(1, 1))
    assert raw_linear_bounds(unit_input, 0, -HALF, HALF, None) == ((-HALF, 0), (-HALF, -HALF))
    assert raw_linear_bounds(unit_input, HALF - 1, 0, HALF, None) == (
        (0, HALF - 1), (HALF - 1, HALF - 1),
    )
    # Completed dot is exactly zero, but the first prefix is out of signed50.
    with pytest.raises(ValueError, match="signed50"):
        raw_linear_bounds(replace(producer, scalar=(2, 2)), HALF // 2, -HALF // 2, HALF, None)


def test_matrix_scan_consumes_rectangular_integer_rows_once():
    rows = ((-2, 0, 3), (4, -5, 1))
    assert Matrix.scan(map(iter, rows), 2, 3) == Matrix(2, 3, 10, 6, 55, 42)
    for height, width in ((1, 3), (3, 3), (2, 2), (2, 4)):
        with pytest.raises(ValueError):
            Matrix.scan(map(iter, rows), height, width)


def test_lowered_order_and_witness_counts():
    nodes, seals, _, _ = program_witness()
    assert [node.id.removeprefix("layer.0.") for node in nodes] == [
        "token_lookup", "input_norm", "q_linear", "k_linear", "v_linear",
        "q_heads", "k_heads", "v_heads", "rope_q", "rope_k", "key_append",
        "value_append", "key_view", "value_view", "attention_scores", "attention_scale",
        "causal_mask", "softmax", "attention_values", "attention_hidden", "o_proj",
        "attention_residual", "post_norm", "gate_proj", "up_proj", "silu",
        "gated_multiply", "down_proj", "mlp_residual", "final_norm", "last_hidden",
        "output_head", "token_selection", "token_feedback",
    ]
    assert len(seals) == len(set(seals)) == 34
    assert [i for i, node in enumerate(nodes) if node.dot] == [14, 18, 26]
    assert [i for i, node in enumerate(nodes) if node.affine] == [2, 3, 4, 23, 24]
    assert nodes[8].code == (8, 5, 1, 0, 0)
    assert nodes[9].code == (8, 6, 0, 0, 0)
    assert nodes[31].code == (1, 30, 0, NO_TENSOR, 0)  # Tied embedding.
    assert nodes[32].code == (16, 31, 0, 0, 0)
    assert nodes[33].code == (9, 32, 0, 0, 0)


def test_signed_scalar_row_and_affine_bounds():
    nodes, _, _, _ = program_witness()
    assert norm_bounds(2) == ((-5816, 5815), 33_833_021)
    expected = {
        0: ((1, 2, 2), (-2048, 2560), 10_747_904),
        1: ((1, 2, 2), (-5862, 5860), 34_398_225),
        2: ((1, 2, 2), (-3687, 3621), 16_638_241),
        8: ((1, 1, 2, 2), (-4084, 4084), 16_679_056),
        17: ((1, 1, 2, 2), (0, 4096), 33_554_432),
        18: ((1, 1, 2, 2), (-6290, 6798), 57_608_100),
        26: ((1, 2, 2), (-48672, 48688), 3_068_495_236),
        31: ((1, 3), (-4731, 4730), 32_228_329),
        33: ((1, 1), (0, 2), 4),
    }
    for index, witness in expected.items():
        node = nodes[index]
        assert (node.shape, node.scalar, node.energy) == witness

    q_projection = nodes[2].affine
    assert (q_projection.norm, q_projection.gamma, q_projection.beta) == (1, 1, NO_TENSOR)
    assert q_projection.normalized == 33_833_021
    assert q_projection.original == Matrix(2, 2, 3584, 3072, 7_864_320, 6_553_600)
    assert q_projection.weighted == Matrix(
        2, 2, 14_745_600, 12_681_216, 133_321_153_576_960, 111_054_969_372_672,
    )
    for proof in (node.affine for node in nodes if node.affine):
        # Checked-energy RMS has no beta; Q/K/V still have separate linear bias.
        assert (proof.beta, proof.beta_min, proof.beta_max, proof.beta_prefix,
                proof.beta_energy) == (NO_TENSOR, 0, 0, 0, 0)
    assert nodes[2].code[3] == 9
    assert q_projection.output_energy((64, -32)) == 16_638_241


def test_dot_inner_axes_and_raw_endpoints():
    nodes, _, _, _ = program_witness()
    assert nodes[14].dot == Dot(2, 16_679_056, 13_845_841, (-15_196_564, 15_196_564))
    assert nodes[18].dot == Dot(2, 33_554_432, 23_106_402, (-25_763_840, 27_844_608))
    assert nodes[18].dot.right == 2 * 3399 ** 2  # One value per retained row.
    assert nodes[18].dot.right != nodes[13].energy
    assert nodes[26].dot == Dot(1, 8_589_934_592, 11_985_444, (-199_360_512, 199_426_048))


def test_signed50_dot_proof_checks_terms_prefix_and_complete():
    magnitude = 1 << 24
    row = (-magnitude, magnitude)
    energy = magnitude ** 2
    raw, proof = dot_bounds(row, row, 64, energy, energy)
    assert 64 * energy >= HALF
    assert raw == (-energy, energy)
    assert proof == Dot(64, energy, energy, raw)

    # -2^49 fits, +2^49 does not. Neither permits a wider prefix.
    assert dot_bounds((-magnitude, 0), (0, 2 * magnitude), 1, energy, 4 * energy)[0] == (-HALF, 0)
    with pytest.raises(ValueError, match="signed50"):
        dot_bounds((0, magnitude), (0, 2 * magnitude), 1, energy, 4 * energy)
    with pytest.raises(ValueError, match="inconsistent dot premises"):
        dot_bounds((1, 2), row, 64, 63, energy)


def test_optional_dot_overflow_keeps_scalar_proof():
    # Synthetic unsigned128 overflow at the helper boundary. Omitting the
    # optional certificate still requires all scalar terms and prefixes to fit.
    large = 1 << 64
    assert dot_bounds((-1, 2), (0, 3), 2, large, large) == ((-6, 12), None)
    with pytest.raises(ValueError, match="signed50"):
        dot_bounds((-(1 << 24), 1 << 24), (-1 << 24, 1 << 24), 2, large, large)
    node = replace(program_witness()[0][0], scalar=(-4, 7), energy=large)
    sums = wide(4096, signed=True) + wide(-4096, signed=True)
    assert linear_bounds(node, sums, (2,), large, None) == (-9, 13)
    node = replace(node, scalar=(-1 << 47, 1 << 47))
    with pytest.raises(ValueError, match="signed50"):
        linear_bounds(node, sums, (2,), large, None)


def test_ledger_row_uses_width_and_tightens_without_losing_signed_endpoints():
    assert ledger_row((-4, 3), 64, None) == ((-4, 3), 1024)
    assert ledger_row((-4, 3), 64, 1025) == ((-4, 3), 1024)
    assert ledger_row((-4, 3), 64, 15) == ((-3, 3), 15)
    for scalar in ((2, 4), (-4, -2)):
        assert ledger_row(scalar, 64, 256) == (scalar, 256)
        with pytest.raises(ValueError, match="inconsistent row energy"):
            ledger_row(scalar, 64, 255)


def test_ordinary_rms_proof_width_guard_and_zero_gamma():
    assert norm_bounds(896) == ((-123085, 123084), 15_157_193_792)
    for invalid in (0, 897):
        with pytest.raises(ValueError, match="RMS width"):
            norm_bounds(invalid)

    tensors = dict(TENSORS)
    name = "model.layers.0.input_layernorm.weight"
    dtype, shape, words = tensors[name]
    tensors[name] = (dtype, shape, ("0000",) * len(words))
    nodes, _, _, _ = program_witness(
        tensors=literal_coefficients(tensors), expected_source=source_digests(tensors, ROTARY),
    )
    assert (nodes[1].scalar, nodes[1].energy) == ((0, 0), 0)
    assert nodes[2].affine.weighted.max_row_energy == 0
    # Bias survives; the certificate still charges one floor unit per coordinate.
    assert (nodes[2].scalar, nodes[2].energy) == ((-32, 64), (2 + 72) ** 2)

    plan = semantic_plan()
    norm = next(op for op in plan["prefill"]["operations"] if op["operator"] == "rms_norm")
    norm["attributes"]["bias"] = name
    with pytest.raises(ValueError, match="does not admit a beta tensor"):
        program_witness(plan)


def test_ordered_seals_ledger_and_program_pin():
    nodes, seals, ledger, program = program_witness()
    assert [seals[i].hex() for i in (0, 2, 18, 33)] == [
        "c9e3665f230bdd4e2eb5b6af5bd69fdd889f399531e5400593b64da13d72cb88",
        "52f3ff920658cccba93089520e40b31796c3d01a4dc0df190360f1ecf604e416",
        "9108111ce99862a6d820c32e7b843ac36947c0da384d8656b4de0bc258b9b5a3",
        "1d30af3be329a7b85dc64218b64d226bd6a33f461a0182232cfd28f78b8bb2c1",
    ]
    assert ledger == LEDGER
    assert program == PROGRAM
    context, _ = seal_nodes(nodes, bytes.fromhex(EXPECTED_SOURCE), PLAN_SHA256)
    assert sha256(context + b"".join(reversed(seals))).hexdigest() != ledger
    _, swapped = seal_nodes(nodes[:2] + (nodes[3], nodes[2]) + nodes[4:],
                            bytes.fromhex(EXPECTED_SOURCE), PLAN_SHA256)
    assert swapped[2] != seals[3]  # Index itself is also sealed.


def test_decode_only_rename_rebinds_every_seal_without_relowering():
    variant = semantic_plan()
    old, new = "layer.0.q_linear", "layer.0.q_linear_plan_only"
    for op in variant["decode"]["operations"]:
        if op["id"] == old:
            op["id"] = new
        op["inputs"] = [new if name == old else name for name in op["inputs"]]

    semantic = sha256(canonical_stream(PLAN_SCHEMA, variant)).hexdigest()
    assert semantic == "b7668c7d403a1d6fdb9ecffbfb855cf0d403115a68700fb574f277fc7443823b"
    nodes, seals, _, _ = program_witness()
    mutated_nodes, mutated_seals, mutated_ledger, mutated_program = program_witness(variant)
    assert mutated_nodes == nodes
    assert all(a != b for a, b in zip(seals, mutated_seals, strict=True))
    assert mutated_ledger == "22957fa630b3a99958b36f26d7ae379f4f8cdd6076a3c2388b5b31dd48b30c60"
    assert mutated_program == "accea66eb8b9af6397cfb35bc8527558f44a01c5dc54a3774e072c801e0efaf3"


def test_affine_row_l1_only_rebinds_node_two_and_program():
    nodes, seals, ledger, program = program_witness()
    node = nodes[2]
    proof = node.affine
    assert proof.weighted.row_l1 == 14_745_600
    weighted = replace(proof.weighted, row_l1=14_745_601)
    mutant = replace(proof, weighted=weighted)
    assert weighted.operator_bound() == proof.weighted.operator_bound() == weighted.frobenius
    assert mutant.output_energy((64, -32)) == proof.output_energy((64, -32))
    # Positive and negative weight sums for each of the two Q projection rows.
    for positive, negative in ((1024, -512), (2048, -1536)):
        for prefix in (False, True):
            assert mutant.raw_bounds(positive, negative, prefix=prefix) == proof.raw_bounds(
                positive, negative, prefix=prefix,
            )

    # The negative changes one serialized proof field after deriving all bounds.
    # Both sides use the same untouched IEEE/Q12 source and semantic plan.
    variant_node = replace(node, affine=mutant)
    assert replace(variant_node, affine=proof) == node
    variant = nodes[:2] + (variant_node,) + nodes[3:]
    ieee, q12 = source_digests(TENSORS, ROTARY)
    semantic = sha256(canonical_stream(PLAN_SCHEMA, semantic_plan())).hexdigest()
    assert (ieee, q12, semantic) == (EXPECTED_IEEE, EXPECTED_SOURCE, PLAN_SHA256)
    source = bytes.fromhex(q12)
    baseline_context, _ = seal_nodes(nodes, source, semantic)
    context, mutant_seals = seal_nodes(variant, source, semantic)
    assert context == baseline_context
    assert [i for i, (a, b) in enumerate(zip(seals, mutant_seals, strict=True)) if a != b] == [2]
    assert mutant_seals[2].hex() == "eda84f74b97afeff55eed29b9ba0957bbdc5fbaab3186dd46e841d004ffad86b"
    mutant_ledger = sha256(context + b"".join(mutant_seals)).digest()
    assert mutant_ledger.hex() != ledger
    assert mutant_ledger.hex() == "8778ab4a08342c7bba6567caf82251be02ce73ad1ec9675a2143cd4102ad538f"
    mutant_program = program_digest(variant, mutant_ledger, source, semantic)
    assert mutant_program != program
    assert mutant_program == "3a5dbb2e0d3c5c18cf54b7554bffc6cdac311a45882126058ba388ac3d0d8b3f"
