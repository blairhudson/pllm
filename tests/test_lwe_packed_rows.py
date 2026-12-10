from dataclasses import replace
from itertools import product
from random import Random

import pytest

from benchmarks.research.coefficient_extraction import extract_constant
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_at_same_modulus, switch_extracted
from benchmarks.research.lwe_packed_rows import (
    Binding,
    Layout,
    Limits,
    PackedRows,
    publish_rows,
    write_rows,
)
from benchmarks.research.lwe_sampled_row_switch import (
    GEOMETRY,
    LIMITS as ROLE_LIMITS,
    OFF_GRID_ROTATION,
    REQUEST,
    ROTATION,
    SOURCE_MODULUS,
    TARGET_MODULUS,
    encrypt_polynomial,
    invoke_evaluator,
    run,
    sampled_rows,
)


BINDING = Binding(1, b"a" * 32, b"b" * 32, Geometry(3, 2, 32, 4))
LIMITS = Limits(file_bytes=4096, row_bytes=80, tag_bytes=2048)


def test_rounding_variants_match_the_native_full_switch_witness(tmp_path):
    modulus = GEOMETRY.modulus
    # Same public rows as the native witness, through the owned file accessor.
    rows = (
        (modulus - 1 - index * 69621, index * 470397257 % modulus,
         (modulus // 2 + index * 128911231) % modulus)
        for coordinate in range(3)
        for digit in range(1, 32)
        for position in range(7)
        for index in [(coordinate * 32 + digit) * 7 + position]
    )
    binding = replace(BINDING, geometry=replace(GEOMETRY, input_dimension=3))
    limits = Limits(file_bytes=16384, row_bytes=32, tag_bytes=32768)
    words = (9007199254964224, 0, 0, 0)
    with publish_rows(tmp_path, binding, limits, rows) as backing:
        assert switch_extracted(
            backing, words, SOURCE_MODULUS, TARGET_MODULUS, Rounding.PINNED_BINARY64,
        ) == (1, 1183, 2175)
        assert switch_extracted(
            backing, words, SOURCE_MODULUS, TARGET_MODULUS, Rounding.EXACT_HALF_UP,
        ) == (1, 1575, 235)


@pytest.mark.parametrize("rounding", list(Rounding))
def test_sampled_rows_cross_local_role_boundary(tmp_path, rounding):
    assert run(tmp_path, rounding) == (868, 1)
    assert list(tmp_path.iterdir()) == []


def test_extracted_sample_recovers_generated_constant_exactly():
    random = Random(17)
    for _ in range(64):
        mask, plaintext = (tuple(random.randrange(SOURCE_MODULUS) for _ in range(4)) for _ in range(2))
        key = tuple(random.choice((-1, 0, 1)) for _ in range(4))
        polynomial = encrypt_polynomial(mask, key, plaintext)
        *sample_mask, body = extract_constant(mask, polynomial, SOURCE_MODULUS)
        phase = (body - sum(a * s for a, s in zip(sample_mask, key, strict=True))) % SOURCE_MODULUS
        assert phase == plaintext[0]


@pytest.mark.parametrize("fault", [
    "trailing", "mode", "coefficient", "late-row", "off-grid", "rotation-key", "margin-binary", "margin-exact",
])
def test_extraction_evaluator_refuses_without_ciphertext_release(tmp_path, fault):
    binding = replace(BINDING, geometry=GEOMETRY)
    path = tmp_path / "rows"
    with path.open("xb") as writer:
        manifest = write_rows(writer, binding, ROLE_LIMITS, sampled_rows((1, 0, -1, 1), (1, -1), Random(19)))
    # Maps first extracted word to 1 and last to qKS-1, so both the first
    # row and the last row are selected when the frame is valid.
    unit = SOURCE_MODULUS // GEOMETRY.modulus
    mask = (unit, unit, 0, 0)
    if fault == "coefficient":
        mask = (unit, unit, SOURCE_MODULUS, 0)
    if fault == "late-row":
        layout = Layout.checked(binding, ROLE_LIMITS)
        with path.open("r+b") as writer:
            writer.seek(layout.file_bytes - layout.row_bytes)
            original = writer.read(1)
            writer.seek(-1, 1)
            writer.write(bytes((original[0] ^ 1,)))
    mode = {"mode": 2, "margin-exact": 1}.get(fault, 0)
    header = REQUEST.pack(binding.epoch, binding.source_id, binding.target_id, mode,
                          *mask, 0, 0, 0, 0)
    rotate_lut = fault in ("off-grid", "rotation-key")
    off_grid = fault.startswith("margin-")
    rotation = bytearray(OFF_GRID_ROTATION.size if off_grid else ROTATION.size if rotate_lut else 0)
    if fault == "off-grid":
        rotation[0] = 8
    if fault == "rotation-key":
        rotation[3:11] = SOURCE_MODULUS.to_bytes(8, "little")
    if off_grid:
        rotation[16:24] = (SOURCE_MODULUS // 16).to_bytes(8, "little")
    payload = header + rotation + manifest.tags + (b"\0" if fault == "trailing" else b"")
    with path.open("rb") as reader:
        process = invoke_evaluator(reader.fileno(), payload, rotate_lut, off_grid)
    diagnostics = {
        "trailing": b"wrong switch manifest length",
        "mode": b"unknown switch rounding",
        "coefficient": b"noncanonical RLWE coefficient",
        "late-row": b"row authentication mismatch",
        "off-grid": b"off-grid rotation word",
        "rotation-key": b"noncanonical rotation key",
        "margin-binary": b"uncertified LUT segment margin",
        "margin-exact": b"uncertified LUT segment margin",
    }
    assert process.returncode == 1
    assert process.stdout == b""
    assert diagnostics[fault] in process.stderr


class DenseRows:
    geometry = BINDING.geometry

    def read(self, coordinate, position, digit):
        # Canonical public fixture with a partial top position; no generator secrets.
        return (
            (31 + 13 * coordinate + 7 * position - digit) % 32,
            (11 * coordinate + 23 * position + 17 * digit) % 32,
            (26 + coordinate + position + digit) % 32,
        )


def fixture_rows():
    dense = DenseRows()
    return (
        dense.read(coordinate, position, digit)
        for coordinate in range(3)
        for digit in range(1, 4)
        for position, extent in enumerate((4, 4, 2))
        if digit < extent
    )


def test_backing_matches_dense_for_every_fixture_mask(tmp_path):
    dense = DenseRows()
    with publish_rows(tmp_path, BINDING, LIMITS, fixture_rows()) as backing:
        for mask in product(range(32), repeat=3):
            body = (7 * mask[0] + mask[2]) % 32
            assert switch_at_same_modulus(backing, mask, body) == switch_at_same_modulus(
                dense, mask, body
            )
        with pytest.raises(ValueError, match="nonexistent row"):
            backing.read(0, 2, 2)
    with pytest.raises(ValueError, match="retired"):
        backing.read(0, 0, 1)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def backing_file(tmp_path):
    path = tmp_path / "rows"
    with path.open("xb") as output:
        manifest = write_rows(output, BINDING, LIMITS, fixture_rows())
    return path, manifest


@pytest.mark.parametrize(
    "change",
    [
        {"epoch": 2},
        {"source_id": b"c" * 32},
        {"target_id": b"c" * 32},
        {"geometry": replace(BINDING.geometry, base=8)},
    ],
)
def test_rejects_wrong_manifest_binding(backing_file, change):
    path, manifest = backing_file
    with path.open("rb") as reader:
        with pytest.raises(ValueError, match="manifest binding mismatch"):
            PackedRows(reader.fileno(), manifest, replace(BINDING, **change), LIMITS)


def test_rejects_modified_file_descriptor_and_writable_handle(backing_file):
    path, manifest = backing_file
    with path.open("r+b") as writer:
        with pytest.raises(ValueError, match="invalid row backing file"):
            PackedRows(writer.fileno(), manifest, BINDING, LIMITS)
        writer.seek(8)
        writer.write(b"\x02")  # Change on-disk epoch without altering the trusted manifest.
    with path.open("rb") as reader:
        with pytest.raises(ValueError, match="invalid row backing file"):
            PackedRows(reader.fileno(), manifest, BINDING, LIMITS)


@pytest.mark.parametrize("fault", ["truncate", "mutate", "swap"])
def test_late_corruption_does_not_publish_partial_result(backing_file, fault):
    path, manifest = backing_file
    layout = Layout.checked(BINDING, LIMITS)
    with path.open("rb") as reader:
        backing = PackedRows(reader.fileno(), manifest, BINDING, LIMITS)
        with path.open("r+b") as writer:
            last = layout.file_bytes - layout.row_bytes
            writer.seek(last)
            if fault == "truncate":
                writer.truncate(layout.file_bytes - 1)
            elif fault == "mutate":
                original = writer.read(1)[0]
                writer.seek(last)
                writer.write(bytes((original ^ 1,)))
            else:
                writer.seek(last - layout.row_bytes)
                neighbor = writer.read(layout.row_bytes)
                writer.write(neighbor)
        assert backing.read(0, 0, 1) == DenseRows().read(0, 0, 1)
        published = []
        message = "short row read" if fault == "truncate" else "row authentication mismatch"
        with pytest.raises(ValueError, match=message):
            published.append(switch_at_same_modulus(backing, (1, 0, 12), 0))
        assert published == []


@pytest.mark.parametrize("modulus", [2, 31, 32, 257, 2**35, 2**64 - 1])
def test_exact_packing_matches_independent_bit_oracle(modulus):
    binding = replace(BINDING, geometry=Geometry(1, 3, modulus, modulus))
    wide = Limits(file_bytes=2**80, row_bytes=80, tag_bytes=2**80)
    # Keep backing geometry tiny even when the words need 64 bits.
    layout = Layout.checked(replace(binding, geometry=replace(binding.geometry, base=2)), wide)
    words = (modulus - 1, 0, modulus // 2, 1)
    expected = sum(word << (layout.bits * i) for i, word in enumerate(words))
    encoded = layout.pack(words)
    assert encoded == expected.to_bytes(layout.row_bytes, "little")
    assert layout.unpack(encoded) == words


def test_generation_inventory_or_budget_failure_retires_stage(tmp_path):
    with pytest.raises(ValueError, match="missing row"):
        with publish_rows(tmp_path, BINDING, LIMITS, ()):
            pytest.fail("partial backing published")
    with pytest.raises(ValueError, match="extra row"):
        with publish_rows(tmp_path, BINDING, LIMITS, (*fixture_rows(), None)):
            pytest.fail("overlong backing published")
    with pytest.raises(ValueError, match="exceeds limits"):
        with publish_rows(tmp_path, BINDING, replace(LIMITS, tag_bytes=671), fixture_rows()):
            pytest.fail("overbudget backing published")
    assert list(tmp_path.iterdir()) == []
