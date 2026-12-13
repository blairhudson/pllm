from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import os
from struct import pack
from threading import Event

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_generated_embeddings as generated
from pllm.runtime._authenticated_safetensors import _Bf16RowBinding, _Bf16RowSpan
from pllm.runtime._authenticated_source_file import _AuthenticatedSourceFile, _SourceFileError
from test_openfhe_fixed_tail_source import _decimal_residuals
from test_openfhe_fixed_upstream import _dense_decimal


_PLAN = (
    b'["generated.q54.layer0.embedding",[[0,9707,0,0,"prefill"],[1,11,1,0,"prefill"],'
    b'[2,1495,2,0,"prefill"],[3,0,3,0,"prefill"],[4,198,4,1,"decode"],'
    b'[5,785,5,2,"decode"]],[[4,4],[5,1],[6,1]]]'
)


def _fixture(directory, seed):
    control, _, _ = upstream.generated_control()
    values = control[0]
    if seed == 643:
        magnitudes = np.random.default_rng(643).integers(0, 2, (6, 896)) + 15
        values = np.where(values < 0, -magnitudes, magnitudes).astype(np.float32) / 1024
    # Independent scalar encoding, checking that no low FP32 bits are discarded.
    words = [pack("<f", value) for value in values.flat]
    assert all(word[:2] == b"\0\0" for word in words)
    payload = b"".join(word[2:] for word in words)
    header = b'{"embedding":{"dtype":"BF16","shape":[6,896],"data_offsets":[0,10752]}}'.ljust(80)
    shard = pack("<Q", len(header)) + header + payload
    path = directory / f"generated-q54-{seed}.safetensors"
    path.write_bytes(shard)
    claim = _Bf16RowBinding(
        seed.to_bytes(20, "big").hex(),
        sha256(b"generated-q54-embedding-v1/" + str(seed).encode() + b"/6x896").digest(),
        sha256(_PLAN).digest(),
        path.name,
        len(shard),
        sha256(shard).digest(),
        (("embedding", (6, 896), "BF16"),),
        tuple(
            _Bf16RowSpan(
                "generated.q54.layer0.embedding",
                phase,
                "embedding",
                "embedding",
                "BF16-LE-C",
                (6, 896),
                i,
                1,
            )
            for i, phase in enumerate(("prefill",) * 4 + ("decode",) * 2)
        ),
    )
    return path, claim, (values, *control[1:])


def _run(seed, request, **overrides):
    options = dict(generation=request.generation, grant=request.quote)
    options.update(overrides)
    return generated._discriminate_generated_embeddings(seed, request, **options)


@pytest.mark.parametrize("seed", [642, 643])
def test_generated_embeddings_reproduce_energy_and_slack(seed, tmp_path, monkeypatch):
    _, claim, staged = _fixture(tmp_path, seed)
    request = generated._issue_generated_embedding_request(tmp_path, seed, claim)
    read, close = _AuthenticatedSourceFile.read_verified, _AuthenticatedSourceFile.close
    serialize = upstream.serialize_candidate
    spans, retired = [], []

    def record_read(owner, offset, length, **kwargs):
        spans.append((offset, length))
        return read(owner, offset, length, **kwargs)

    def record_close(owner):
        retired.append(close(owner))
        return retired[-1]

    def check_inputs(operands, binding, skip):
        assert retired == [True]
        assert spans == [(0, 8), (8, 80), *((88 + i * 1792, 1792) for i in range(6))]
        np.testing.assert_array_equal(operands[0].view(np.uint32), staged[0].view(np.uint32))
        assert not np.shares_memory(skip, operands[0])
        return serialize(operands, binding, skip)

    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", record_read)
    monkeypatch.setattr(_AuthenticatedSourceFile, "close", record_close)
    monkeypatch.setattr(upstream, "serialize_candidate", check_inputs)
    report = _run(seed, request)
    energies = [
        Fraction(sum(int(value * 1024) ** 2 for value in row), 896 * 256) + Fraction(1e-6) * 4096
        for row in staged[0]
    ]
    for energy, (lo, hi) in zip(energies, report["scaled_energy"], strict=True):
        assert Fraction(lo) <= energy <= Fraction(hi)
        assert hi == lo or hi == np.nextafter(lo, np.inf)
    if seed == 642:
        assert max(energies) < Fraction(1, 2)
        assert report["status"] == "input-energy-refusal" and report["positions"] == list(range(6))
    else:
        assert all(Fraction(1, 2) <= energy <= 2 for energy in energies)
        assert report["status"] == "deterministic-slack"
        ideal = _decimal_residuals(staged)
        dense = _dense_decimal(staged, staged[0][:, :128].copy())
        with localcontext() as ctx:
            ctx.prec = 60
            for position, row in enumerate(report["rows"]):
                distance = sum(
                    (a - b) ** 2 for a, b in zip(ideal[position], dense[position], strict=True)
                ).sqrt()
                assert row["position"] == position
                assert (
                    0
                    <= Decimal(row["l2_lower"])
                    <= distance
                    <= Decimal(row["l2_upper"])
                    < Decimal("0.001")
                )
                assert 0 < Decimal(row["remaining_slack"]) <= Decimal("0.001") - distance
        assert len(report["rows"]) == 6
        assert max(row["l2_upper"] for row in report["rows"]) == pytest.approx(
            9.140600058213551e-8,
            rel=0,
            abs=1e-14,
        )
        assert min(row["remaining_slack"] for row in report["rows"]) == pytest.approx(
            0.0009999085939994177,
            rel=0,
            abs=1e-14,
        )
    with pytest.raises(ValueError, match="already spent"):
        _run(seed, request)


@pytest.mark.parametrize(
    "fault", ["producer", "row_order", "token", "position", "phase", "repinned_shard"]
)
def test_generated_embedding_claim_refuses_before_source_metadata(tmp_path, monkeypatch, fault):
    path, claim, _ = _fixture(tmp_path, 642)
    if fault == "producer":
        claim = replace(claim, spans=(replace(claim.spans[0], operation="other"), *claim.spans[1:]))
    elif fault == "row_order":
        claim = replace(claim, spans=claim.spans[::-1])
    elif fault == "repinned_shard":
        raw = path.read_bytes()
        swapped = (
            raw[:88] + raw[88 + 1792 : 88 + 2 * 1792] + raw[88 : 88 + 1792] + raw[88 + 2 * 1792 :]
        )
        path.write_bytes(swapped)
        claim = replace(claim, shard_sha256=sha256(swapped).digest())
    else:
        ordinal = b'4,198,4,1,"decode"'
        changed = {
            "token": b'4,199,4,1,"decode"',
            "position": b'4,198,5,1,"decode"',
            "phase": b'4,198,4,2,"decode"',
        }[fault]
        claim = replace(claim, plan_sha256=sha256(_PLAN.replace(ordinal, changed)).digest())

    resolve = type(path).resolve

    def unexpected(candidate, *args, **kwargs):
        assert candidate != path, "bad claim inspected the source"
        return resolve(candidate, *args, **kwargs)

    monkeypatch.setattr(type(path), "resolve", unexpected)
    with pytest.raises(ValueError, match="embedding binding differs"):
        generated._issue_generated_embedding_request(tmp_path, 642, claim)


@pytest.mark.parametrize(
    "fault,match",
    [
        ("stale", "generation is stale"),
        ("unfunded", "unfunded"),
        ("seed", "binding differs"),
    ],
)
def test_generated_embedding_refuses_unusable_request_before_open(
    tmp_path, monkeypatch, fault, match
):
    _, claim, _ = _fixture(tmp_path, 642)
    request = generated._issue_generated_embedding_request(tmp_path, 642, claim)

    def unexpected(*args, **kwargs):
        pytest.fail("unusable request opened the shard")

    monkeypatch.setattr(os, "open", unexpected)
    options = {}
    if fault == "stale":
        request.invalidate()
    if fault == "unfunded":
        options["grant"] = replace(request.quote, range_calls=request.quote.range_calls - 1)
    with pytest.raises(ValueError, match=match):
        _run(643 if fault == "seed" else 642, request, **options)
    with pytest.raises(ValueError, match="already spent"):
        _run(642, request)


@pytest.mark.parametrize(
    "fault,match",
    [
        ("bytes", "whole SHA-256 mismatch"),
        ("skip", "independent skip differs"),
        ("control", "descriptor operand digest differs"),
        ("wire", "upstream wire differs"),
        ("close", "unconfirmed Safetensors descriptor retirement"),
        ("cancel", "source operation cancelled"),
        ("retarget", "logical BF16 row shard identity changed"),
    ],
)
def test_generated_embedding_failure_withholds_result_and_burns_request(
    tmp_path, monkeypatch, fault, match
):
    logical, claim, _ = _fixture(tmp_path, 642)
    blob, alternate = tmp_path / "blob", tmp_path / "alternate"
    logical.rename(blob)
    logical.symlink_to(blob.name)
    if fault == "bytes":
        raw = blob.read_bytes()
        blob.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    elif fault == "retarget":
        alternate.write_bytes(blob.read_bytes())
    request = generated._issue_generated_embedding_request(tmp_path, 642, claim)
    cancelled = Event()
    close, control, discriminate = (
        _AuthenticatedSourceFile.close,
        upstream.generated_control,
        upstream.discriminate,
    )

    def unconfirmed_close(owner):
        assert close(owner)
        return False

    def wrong_control():
        staged, binding, skip = control()
        if fault == "skip":
            skip[0, 0] += 1
        else:
            staged[1][0] += 1
        return staged, binding, skip

    def finish_then_veto(*args):
        assert fault in ("cancel", "retarget")
        report = discriminate(*args)
        assert report["status"] == "input-energy-refusal"
        if fault == "cancel":
            cancelled.set()
        else:
            replacement = tmp_path / "replacement"
            replacement.symlink_to(alternate.name)
            replacement.replace(logical)
        return report

    if fault == "close":
        monkeypatch.setattr(_AuthenticatedSourceFile, "close", unconfirmed_close)
        monkeypatch.setattr(
            upstream, "serialize_candidate", lambda *args: pytest.fail("unretired input serialized")
        )
    elif fault in ("skip", "control"):
        monkeypatch.setattr(upstream, "generated_control", wrong_control)
    elif fault == "wire":
        monkeypatch.setattr(upstream, "serialize_candidate", lambda *args: b"changed upstream wire")
    monkeypatch.setattr(upstream, "discriminate", finish_then_veto)
    error = {"bytes": _SourceFileError, "cancel": _SourceFileError, "close": RuntimeError}.get(
        fault, ValueError
    )
    with pytest.raises(error, match=match):
        _run(642, request, cancelled=cancelled.is_set)
    with pytest.raises(ValueError, match="already spent"):
        _run(642, request)
