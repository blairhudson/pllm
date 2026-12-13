from dataclasses import replace
from math import inf, nextafter
from struct import pack, unpack_from

import pytest

from examples.benchmarks import openfhe_q54_measurement_parity as parity


def test_exact_public_oracle_checks_both_components_all_limbs_and_partial_chunks():
    for ring, chunk in ((16, 1), (32, 7), (64, 512)):
        source = parity.generated_chunks(ring=ring, chunk_words=chunk)
        assert parity.check_public_drop(source, ring=ring, chunk_words=chunk) == 94 * ring
    p = parity.PRIME
    half = p // 2
    assert [parity._round_drop(x) for x in (half, half + 1, -half, -half - 1)] == [0, 1, 0, -1]


def _mutate_word(chunk, modulus, *, canonical=True):
    word = unpack_from("<Q", chunk.words, len(chunk.words) - 8)[0]
    changed = (word + 1) % modulus if canonical else modulus
    return replace(chunk, words=chunk.words[:-8] + pack("<Q", changed))


@pytest.mark.parametrize(("stage", "component", "limb"), [
    (parity.RAW, 0, 23), (parity.RAW, 1, 22), (parity.DROPPED, 1, 22),
])
def test_perturbed_removed_raw_retained_and_final_post_drop_limbs(stage, component, limb):
    raw = list(parity.generated_chunks())
    start = raw.index(stage)
    tail = next((i for i, item in enumerate(raw[start + 1:], start + 1) if type(item) is parity.State), len(raw))
    index = max(i for i in range(start + 1, tail) if (raw[i].component, raw[i].limb) == (component, limb))
    raw[index] = _mutate_word(raw[index], stage.basis[limb])
    with pytest.raises(ValueError, match="public signed-integer oracle"):
        parity.check_public_drop(iter(raw), ring=32, chunk_words=7)
    with pytest.raises(ValueError, match="centered-drop coefficient mismatch"):
        parity.check_drop(iter(raw), ring=32, chunk_words=7)


@pytest.mark.parametrize(("change", "message"), [
    (lambda rows: rows[1:], "metadata"),
    (lambda rows: [replace(rows[0], basis=rows[0].basis[::-1]), *rows[1:]], "metadata"),
    (lambda rows: rows[:-1], "coefficient chunk"),
    (lambda rows: [*rows, None], "trailing"),
    (lambda rows: [rows[0], rows[2], rows[1], *rows[3:]], "coefficient chunk"),
    (lambda rows: [rows[0], replace(rows[1], words=rows[1].words * 2), *rows[2:]], "coefficient chunk"),
    (lambda rows: [rows[0], _mutate_word(rows[1], parity.PRIME, canonical=False), *rows[2:]], "noncanonical"),
])
def test_malformed_or_incomplete_coefficient_stream(change, message):
    with pytest.raises(ValueError, match=message):
        parity.check_drop(change(list(parity.generated_chunks())), ring=32, chunk_words=7)


def test_one_ulp_scale_drift_and_unsupported_stream_coverage_refuse():
    source = (replace(item, scale=nextafter(item.scale, inf)) if item is parity.DROPPED else item
              for item in parity.generated_chunks())
    with pytest.raises(ValueError, match="metadata"):
        parity.check_drop(source, ring=32, chunk_words=7)
    for ring, chunk_words in ((32, 513), (15, 7), (48, 7), (parity.RING * 2, 7)):
        with pytest.raises(ValueError, match="unsupported"):
            parity.check_drop((), ring=ring, chunk_words=chunk_words)
