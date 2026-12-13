from dataclasses import astuple, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import os
from struct import pack
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_generated_embeddings as generated
from examples.benchmarks import openfhe_post_mlp_gain as tail_packed
from pllm.runtime import _authenticated_source_file as source_file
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


def _output_fixture(directory):
    staged, _, _ = upstream.generated_control()
    words = [pack("<f", value) for value in staged[3].flat]
    assert all(word[:2] == b"\0\0" for word in words)
    payload = b"".join(word[2:] for word in words)
    header = b'{"o_proj.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]}}'.ljust(
        88
    )
    raw = pack("<Q", 88) + header + payload
    path = directory / "generated-q54-o.safetensors"
    path.write_bytes(raw)
    return path, raw, staged[3]


def _replay_output(request, *, cancelled=None):
    return generated._replay_generated_output(
        request,
        generation=request.generation,
        grant=request.quote,
        cancelled=cancelled,
    )


def test_authenticated_output_matches_fixed_schedule(tmp_path, monkeypatch):
    _, raw, physical = _output_fixture(tmp_path)
    pin = _Bf16RowBinding(
        (643).to_bytes(20, "big").hex(),
        sha256(b"generated-q54-output-v1/642/128x128").digest(),
        bytes.fromhex("73fefd44556c4c606849ae346d0c31e39601beac8d8874cfe4fb105dc67819bf"),
        "generated-q54-o.safetensors",
        len(raw),
        sha256(raw).digest(),
        (("o_proj.weight", (128, 128), "BF16"),),
        tuple(
            _Bf16RowSpan(
                "generated.q54.layer0.attention.o_proj",
                "prefill+decode",
                "output weight",
                "o_proj.weight",
                "BF16-LE-C",
                (128, 128),
                first,
                32,
            )
            for first in (0, 32, 64, 96)
        ),
    )
    request = generated._issue_generated_output_request(tmp_path, pin)
    assert request.quote == type(request.quote)(2, 32865, 6, 12, 786432, 852160, 65848, 98528)

    read, close = _AuthenticatedSourceFile.read_verified, _AuthenticatedSourceFile.close
    pread, serialize = os.pread, upstream.serialize_candidate
    replay_rms = tail_packed._replay_rms
    ranges, retired, io = [], [], []
    position = 0
    dense = None

    def record_pread(fd, count, offset):
        io.append((count, offset))
        return pread(fd, count, offset)

    def check_read(owner, offset, length, **options):
        frame = read(owner, offset, length, **options)
        assert frame == raw[offset : offset + length]
        ranges.append((offset, length))
        return frame

    def record_close(owner):
        retired.append(close(owner))
        return retired[-1]

    def check_inputs(staged, binding, skip):
        nonlocal dense
        assert retired == [True]
        assert ranges == [(0, 8), (8, 88), *((96 + i * 8192, 8192) for i in range(4))]
        np.testing.assert_array_equal(staged[3], physical / 32)
        # Asymmetric coordinates distinguish physical [output,input] from its transpose.
        assert [pack("<f", physical[r, c])[2:].hex() for r, c in ((0, 1), (1, 0), (32, 0))] == [
            "603a",
            "c03a",
            "f0ba",
        ]
        assert np.all(staged[3] * 262144 == np.rint(staged[3] * 262144))
        dense = np.asarray(_dense_decimal(staged, skip), dtype=np.float64)
        return serialize(staged, binding, skip)

    def check_residual(source, records, gain, rows):
        nonlocal position
        actual = source.reshape(128, 32).T
        np.testing.assert_allclose(
            actual[:rows], dense[position : position + rows], rtol=0, atol=2e-15
        )
        assert not actual[rows:].any()
        position += rows
        return replay_rms(source, records, gain, rows)

    monkeypatch.setattr(os, "pread", record_pread)
    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", check_read)
    monkeypatch.setattr(_AuthenticatedSourceFile, "close", record_close)
    monkeypatch.setattr(upstream, "serialize_candidate", check_inputs)
    monkeypatch.setattr(tail_packed, "_replay_rms", check_residual)
    report = _replay_output(request)
    assert io == [(32864, 0), (1, 32864), *([(32864, 0)] * 6)]
    assert position == 6
    assert report["status"] == "fixed-token-pass"
    assert report["upstream"]["status"] == "deterministic-slack"
    assert max(row["l2_upper"] for row in report["upstream"]["rows"]) <= 2.857e-9
    assert report["tail"]["checked_terminal_slots"] == 24576
    with pytest.raises(ValueError, match="already spent"):
        _replay_output(request)
    assert len(io) == 8


@pytest.mark.parametrize("fault", ["producer", "range", "layout", "order"])
def test_generated_output_rejects_wrong_span_before_lookup(tmp_path, fault):
    pin = generated._output_pin()
    first, *others = pin.spans
    spans = {
        "producer": (replace(first, operation="generated.q54.layer0.mlp.down_proj"), *others),
        "range": (replace(first, first_row=1), *others),
        "layout": (replace(first, layout="BF16-LE-F"), *others),
        "order": pin.spans[::-1],
    }[fault]
    # No shard exists: getting as far as lookup would raise FileNotFoundError.
    with pytest.raises(ValueError, match="binding differs|span layout"):
        generated._issue_generated_output_request(tmp_path, replace(pin, spans=spans))


@pytest.mark.parametrize("fault", ["transpose", "mutate", "leaf", "late", "terminal_lookup"])
def test_generated_output_withholds_result_and_burns_request(tmp_path, monkeypatch, fault):
    path, raw, physical = _output_fixture(tmp_path)
    if fault == "transpose":
        path.write_bytes(raw[:96] + b"".join(pack("<f", x)[2:] for x in physical.T.flat))
    elif fault == "mutate":
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))

    request = generated._issue_generated_output_request(tmp_path, generated._output_pin())
    cancelled = Event()
    staged_result = False
    terminal_lookups = 0
    lookup = generated.source_io._checkpoint_identity
    pread = os.pread
    reads = 0

    def finish(*args):
        nonlocal staged_result
        assert fault in ("late", "terminal_lookup")
        staged_result = True
        if fault == "late":
            cancelled.set()
        return {"status": "private staged result"}

    def terminal_lookup(candidate):
        nonlocal terminal_lookups
        identity = lookup(candidate)
        if staged_result:
            terminal_lookups += 1
            cancelled.set()
        return identity

    def mutate_second_window(fd, count, offset):
        nonlocal reads
        data = pread(fd, count, offset)
        reads += 1
        # Seal and header are valid; present a changed leaf on the second window.
        return data[:-1] + bytes([data[-1] ^ 1]) if reads == 6 else data

    monkeypatch.setattr(upstream, "_composed_clear", finish)
    monkeypatch.setattr(generated.source_io, "_checkpoint_identity", terminal_lookup)
    if fault == "leaf":
        monkeypatch.setattr(os, "pread", mutate_second_window)
    match = {
        "transpose": "whole SHA-256 mismatch",
        "mutate": "whole SHA-256 mismatch",
        "leaf": "leaf SHA-256 mismatch",
        "late": "source operation cancelled",
        "terminal_lookup": "source operation cancelled",
    }[fault]
    with pytest.raises(_SourceFileError, match=match):
        _replay_output(request, cancelled=cancelled.is_set)
    assert staged_result == (fault in ("late", "terminal_lookup"))
    assert terminal_lookups == (fault == "terminal_lookup")
    with pytest.raises(ValueError, match="already spent"):
        _replay_output(request)


def _combined_fixture(directory, seed):
    embedding_path, embedding, staged = _fixture(directory, seed)
    _, output_raw, physical = _output_fixture(directory)
    header = (
        b'{"embedding":{"dtype":"BF16","shape":[6,896],"data_offsets":[0,10752]},'
        b'"o_proj.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[10752,43520]}}'
    ).ljust(176)
    raw = pack("<Q", len(header)) + header + embedding_path.read_bytes()[88:] + output_raw[96:]
    path = directory / f"generated-q54-combined-{seed}.safetensors"
    path.write_bytes(raw)
    output_spans = tuple(
        _Bf16RowSpan(
            "generated.q54.layer0.attention.o_proj",
            "prefill+decode",
            "output weight",
            "o_proj.weight",
            "BF16-LE-C",
            (128, 128),
            start,
            32,
        )
        for start in (0, 32, 64, 96)
    )
    template = _Bf16RowBinding(
        seed.to_bytes(20, "big").hex(),
        sha256(
            embedding.config_sha256 + sha256(b"generated-q54-output-v1/642/128x128").digest()
        ).digest(),
        bytes.fromhex("527a1d029419031a6dec3020dbd3293d79166a2a8cdeaea6f55909cfc058cc90"),
        path.name,
        len(raw),
        sha256(raw).digest(),
        (("embedding", (6, 896), "BF16"), ("o_proj.weight", (128, 128), "BF16")),
        embedding.spans + output_spans,
    )
    return path, template, (*staged[:3], physical / 32, *staged[4:]), embedding


def _replay_combined(seed, request, **overrides):
    options = dict(
        generation=request.generation,
        grant=request.quote,
        numeric_grant=(1_209_344, 208_085_516, 24_576),
    )
    options.update(overrides)
    return generated._replay_generated_combined(request, seed, **options)


@pytest.mark.parametrize("seed", [642, 643])
def test_combined_generated_replay_and_source_cost(tmp_path, monkeypatch, seed):
    path, pin, expected, embedding = _combined_fixture(tmp_path, seed)
    request = generated._issue_generated_combined_request(tmp_path, seed, pin)
    raw = path.read_bytes()
    pread, close, verify = (
        os.pread,
        _AuthenticatedSourceFile.close,
        _AuthenticatedSourceFile.read_verified,
    )
    serialize, replay_rms = upstream.serialize_candidate, tail_packed._replay_rms
    io, ranges, retired, hashes = [], [], [], []
    dense, position = None, 0

    def read(fd, count, offset):
        io.append((count, offset))
        return pread(fd, count, offset)

    def record_hash(initial=None):
        if initial is not None:
            hashes.append(len(initial))
            return sha256(initial)
        digest = sha256()

        def update(data):
            hashes.append(len(data))
            digest.update(data)

        return SimpleNamespace(update=update, digest=digest.digest)

    def verified(owner, offset, length, **options):
        data = verify(owner, offset, length, **options)
        if not retired:
            assert data == raw[offset : offset + length]
        ranges.append((offset, length))
        return data

    def retire(owner):
        retired.append(close(owner))
        return retired[-1]

    def check_operands(staged, binding, skip):
        nonlocal dense
        assert retired == [True]
        assert ranges == [
            (0, 8),
            (8, 176),
            *((184 + 1792 * row, 1792) for row in range(6)),
            *((10936 + 8192 * i, 8192) for i in range(4)),
        ]
        for index in (0, 3):
            np.testing.assert_array_equal(
                staged[index].view(np.uint32), expected[index].view(np.uint32)
            )
        assert binding.sha256 == upstream.descriptor_operand_digest(expected)
        assert not np.shares_memory(skip, staged[0])
        if seed == 643:
            dense = np.asarray(_dense_decimal(expected, skip), dtype=np.float64)

        def fp32_bytes(value):
            if type(value) is tuple:
                return sum(map(fp32_bytes, value))
            return value.nbytes if isinstance(value, np.ndarray) else 0

        assert fp32_bytes(staged) + skip.nbytes == 1_209_344
        wire = serialize(staged, binding, skip)
        assert len(wire) == 104_042_758
        return wire

    def check_residual(source, records, gain, rows):
        nonlocal position
        actual = source.reshape(128, 32).T
        np.testing.assert_allclose(
            actual[:rows], dense[position : position + rows], rtol=0, atol=2e-15
        )
        assert not actual[rows:].any()
        position += rows
        return replay_rms(source, records, gain, rows)

    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(source_file, "hashlib", SimpleNamespace(sha256=record_hash))
    monkeypatch.setattr(_AuthenticatedSourceFile, "close", retire)
    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", verified)
    monkeypatch.setattr(upstream, "serialize_candidate", check_operands)
    monkeypatch.setattr(tail_packed, "_replay_rms", check_residual)

    report = _replay_combined(seed, request)
    assert io == [(43704, 0), (1, 43704), *([(43704, 0)] * 12)]
    assert hashes == [43704] * 14  # leaf + whole at seal, then one leaf per verified range
    assert request.quote == type(request.quote)(2, 43705, 12, 24, 1572864, 1660272, 87616, 130960)
    assert sum(length for _, length in ranges[2:]) == 43520
    with pytest.raises(ValueError, match="already spent"):
        _replay_combined(seed, request)
    assert len(io) == 14
    if seed == 642:
        assert report["status"] == "input-energy-refusal"
        assert report["upstream"]["positions"] == list(range(6))
        assert position == 0 and "tail" not in report
        return

    assert position == 6
    assert report["status"] == "fixed-token-pass"
    assert max(row["l2_upper"] for row in report["upstream"]["rows"]) <= 2.857e-9
    assert report["tail"]["checked_terminal_slots"] == 24576

    # Same seed-643 embeddings and same physical O, original individual headers;
    # consume bytes only for the reader comparison (no standalone numeric replay).
    io.clear()
    hashes.clear()
    separate_bytes = 0
    separate_bounds = []
    output = generated._output_pin()
    for claim, standalone in (
        (embedding, generated._issue_generated_embedding_request(tmp_path, seed, embedding)),
        (output, generated._issue_generated_output_request(tmp_path, output)),
    ):
        frames = standalone.consume(claim, generation=standalone.generation, grant=standalone.quote)
        separate_bytes += sum(map(len, frames))
        separate_bounds.append(standalone.quote)
        del frames
    assert retired == [True] * 3
    assert (len(io), sum(count for count, _ in io), sum(hashes), separate_bytes) == (
        18,
        327610,
        371312,
        43520,
    )
    assert [
        (q.bridge_payload_peak_bytes, q.append_payload_peak_bytes) for q in separate_bounds
    ] == [
        (21792, 32464),
        (65848, 98528),
    ]

    # Identical combined shard bytes; isolate the extra seal and header reads.
    io.clear()
    hashes.clear()
    for spans, expected_peak in ((pin.spans[:6], 98192), (pin.spans[6:], 120208)):
        split = replace(pin, spans=spans)
        standalone = generated._issue_generated_request(tmp_path, split, split, 176)
        assert standalone.quote.append_payload_peak_bytes == expected_peak
        standalone.consume(split, generation=standalone.generation, grant=standalone.quote)
    assert retired == [True] * 5
    assert (len(io), sum(count for count, _ in io), sum(hashes)) == (18, 699266, 786672)


@pytest.mark.parametrize("fault", ["embedding producer", "output producer", "schedule", "order"])
def test_combined_rejects_wrong_claim_before_lookup(tmp_path, fault):
    pin, _ = generated._combined_pin(643)
    if fault == "schedule":
        pin = replace(pin, plan_sha256=bytes(32))
    elif fault == "order":
        pin = replace(pin, spans=pin.spans[::-1])
    else:
        index = 0 if fault == "embedding producer" else 6
        spans = list(pin.spans)
        spans[index] = replace(spans[index], operation="different.producer")
        pin = replace(pin, spans=tuple(spans))
    with pytest.raises(ValueError, match="binding differs"):
        generated._issue_generated_combined_request(tmp_path, 643, pin)


@pytest.mark.parametrize("fault", ["seed", "reader", "fp32", "wire", "replay", "generation"])
def test_combined_refuses_unfunded_or_unbound_request_before_open(tmp_path, monkeypatch, fault):
    _, pin, _, _ = _combined_fixture(tmp_path, 643)
    request = generated._issue_generated_combined_request(tmp_path, 643, pin)
    options = {}
    if fault == "generation":
        request.invalidate()
    elif fault == "reader":
        options["grant"] = replace(request.quote, range_calls=request.quote.range_calls - 1)
    elif fault != "seed":
        debit = [1_209_344, 208_085_516, 24_576]
        debit[("fp32", "wire", "replay").index(fault)] -= 1
        options["numeric_grant"] = tuple(debit)
    monkeypatch.setattr(os, "open", lambda *a, **k: pytest.fail("invalid request opened source"))
    with pytest.raises(ValueError, match="unfunded|binding differs|generation is stale"):
        _replay_combined(642 if fault == "seed" else 643, request, **options)
    with pytest.raises(ValueError, match="already spent"):
        _replay_combined(643, request)


@pytest.mark.parametrize(
    "fault, match",
    [
        ("embedding", "leaf SHA-256 mismatch"),
        ("output", "leaf SHA-256 mismatch"),
        ("embedding_frame", "embedding BF16 digest differs"),
        ("output_frame", "output BF16 digest differs"),
        ("close", "unconfirmed Safetensors descriptor retirement"),
        ("widen", "staging failed"),
        ("cancel_between", "source operation cancelled"),
        ("cancel_after_wire", "source operation cancelled"),
        ("terminal_lookup", "source operation cancelled"),
        ("retarget", "logical BF16 row shard identity changed"),
    ],
)
def test_combined_failure_burns_both_operands(tmp_path, monkeypatch, fault, match):
    logical, pin, _, _ = _combined_fixture(tmp_path, 642)
    blob = tmp_path / "blob"
    logical.rename(blob)
    logical.symlink_to(blob.name)
    alternate = tmp_path / "alternate"
    alternate.write_bytes(blob.read_bytes())
    request = generated._issue_generated_combined_request(tmp_path, 642, pin)
    cancelled = Event()
    close, pread = _AuthenticatedSourceFile.close, os.pread
    verified = _AuthenticatedSourceFile.read_verified
    widen, lookup = generated._widen_rows, generated.source_io._checkpoint_identity
    serialize = upstream.serialize_candidate
    reads, terminal_lookups, widened = 0, 0, []
    staged = False

    def read(fd, count, offset):
        nonlocal reads
        reads += 1
        data = pread(fd, count, offset)
        # Change one word after seal, on the first authenticated read of that tensor.
        if (fault, reads) in (("embedding", 5), ("output", 11)):
            index = 184 if fault == "embedding" else 10936
            return data[:index] + bytes([data[index] ^ 1]) + data[index + 1 :]
        return data

    def unconfirmed(owner):
        assert close(owner)
        return False

    def drift_frame(owner, offset, count, **kwargs):
        data = verified(owner, offset, count, **kwargs)
        if (fault, offset) in (("embedding_frame", 184), ("output_frame", 10936)):
            return bytes([data[0] ^ 1]) + data[1:]
        return data

    def track_widen(frames, spans, shape):
        widened.append(shape)
        if fault == "widen" and len(widened) == 2:
            raise ValueError("staging failed")
        values = widen(frames, spans, shape)
        if fault == "cancel_between" and len(widened) == 1:
            cancelled.set()
        return values

    def track_wire(*args):
        assert fault in ("cancel_after_wire", "terminal_lookup", "retarget")
        wire = serialize(*args)
        if fault == "cancel_after_wire":
            cancelled.set()
        return wire

    def stage(*args):
        nonlocal staged
        assert fault in ("terminal_lookup", "retarget")
        staged = True
        if fault == "retarget":
            replacement = tmp_path / "replacement"
            replacement.symlink_to(alternate.name)
            replacement.replace(logical)
        return {"private": True}

    def terminal_lookup(path):
        nonlocal terminal_lookups
        identity = lookup(path)
        if staged:
            terminal_lookups += 1
            if fault == "terminal_lookup":
                cancelled.set()
        return identity

    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", drift_frame)
    if fault == "close":
        monkeypatch.setattr(_AuthenticatedSourceFile, "close", unconfirmed)
    monkeypatch.setattr(generated, "_widen_rows", track_widen)
    monkeypatch.setattr(upstream, "serialize_candidate", track_wire)
    monkeypatch.setattr(upstream, "_composed_clear", stage)
    monkeypatch.setattr(generated.source_io, "_checkpoint_identity", terminal_lookup)
    error = {
        "widen": ValueError,
        "retarget": ValueError,
        "embedding_frame": ValueError,
        "output_frame": ValueError,
        "close": RuntimeError,
    }.get(fault, _SourceFileError)
    with pytest.raises(error, match=match):
        _replay_combined(642, request, cancelled=cancelled.is_set)
    if fault in ("embedding", "output", "embedding_frame", "output_frame", "close"):
        assert not widened
    elif fault == "cancel_between":
        assert widened == [(6, 896)]
    else:
        assert widened == [(6, 896), (128, 128)]
    assert staged == (fault in ("retarget", "terminal_lookup"))
    assert terminal_lookups == int(fault == "terminal_lookup")
    with pytest.raises(ValueError, match="already spent"):
        _replay_combined(642, request)


_ATTENTION_DEBIT = (504576, 2018304, 12288, 12288, 5376, 1376256, 576, 2688, 42, 2688, 98304)


def _replay_attention(request, **overrides):
    options = dict(generation=request.generation, grant=request.quote, numeric_grant=_ATTENTION_DEBIT)
    return generated._replay_generated_attention(request, **(options | overrides))


@pytest.fixture(scope="module")
def attention_oracle():
    # Assemble expected operands without the authenticated fixture writer,
    # reader, phase cache or interval arithmetic.
    control, _, _ = upstream.generated_control()
    magnitudes = np.random.default_rng(643).integers(15, 17, (6, 896))
    embeddings = np.where(control[0] < 0, -magnitudes, magnitudes) / 1024
    trace = []
    rows = _decimal_residuals((embeddings, *control[1:3], control[3] / 32, *control[4:]), trace=trace)
    return rows, trace


def test_authenticated_attention_all_residuals_ranges_and_source_cost(tmp_path, monkeypatch, attention_oracle):
    path = generated._write_generated_attention(tmp_path)
    raw = path.read_bytes()
    pin = generated._attention_pin()
    request = generated._issue_generated_attention_request(tmp_path, pin)
    assert len(pin.spans) == 16
    assert pin.plan_sha256.hex() == "ba9f8d321b96277a747539970db321b9922fca59ff1aafe6c1a2993ab65c248a"
    assert pin.config_sha256.hex() == "48ab49b7e5fc71a7bce3ba5318ff9cd608a332de8551dcaf07864ffdbbbfd6fb"
    assert astuple(request.quote) == (
        9, 505609, 18, 36, 2359296, 3370512, 132352, 635904,
    )
    assert sha256(raw).hexdigest() == "c7871ee720d0e25ac5473a1c514ac7eedcfc3e59d3e693b346999e83b6ea079c"
    meta = json.loads(raw[8:1032])
    ranges = [(0, 8), (8, 1024)]
    for name, row_bytes, counts in (
        ("embedding", 1792, (4, 1, 1)),
        ("input_layernorm.weight", 2, (896,)),
        ("q_proj.weight", 1792, (32,) * 4), ("q_proj.bias", 2, (128,)),
        ("k_proj.weight", 1792, (32,) * 2), ("k_proj.bias", 2, (64,)),
        ("v_proj.weight", 1792, (32,) * 2), ("v_proj.bias", 2, (64,)),
        ("o_proj.weight", 256, (128,)),
    ):
        start, end = (1032 + offset for offset in meta[name]["data_offsets"])
        for count in counts:
            length = count * row_bytes
            ranges.append((start, length))
            start += length
        assert start == end

    reads, retired, io, hashes = [], [], [], []
    read, close, pread = _AuthenticatedSourceFile.read_verified, _AuthenticatedSourceFile.close, os.pread
    bounds = generated._attention_bounds

    def verified(owner, offset, length, **options):
        frame = read(owner, offset, length, **options)
        assert frame == raw[offset:offset + length]
        reads.append((offset, length))
        return frame

    def retire(owner):
        retired.append(close(owner))
        return retired[-1]

    def record_pread(fd, length, offset):
        io.append((offset, length))
        return pread(fd, length, offset)

    def record_hash(data=None):
        if data is not None:
            hashes.append(len(data))
            return sha256(data)
        digest = sha256()

        def update(data):
            hashes.append(len(data))
            digest.update(data)

        return SimpleNamespace(update=update, digest=digest.digest)

    def closed_before_math(operands, **options):
        assert retired == [True]
        assert reads == ranges
        assert sum(array.nbytes for array in operands) == 2018304
        return bounds(operands, **options)

    def forbidden(*args, **kwargs):
        pytest.fail("replay used a generated fallback or packed plan")

    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", verified)
    monkeypatch.setattr(_AuthenticatedSourceFile, "close", retire)
    monkeypatch.setattr(os, "pread", record_pread)
    monkeypatch.setattr(source_file, "hashlib", SimpleNamespace(sha256=record_hash))
    monkeypatch.setattr(generated, "_attention_bounds", closed_before_math)
    monkeypatch.setattr(upstream, "generated_control", forbidden)
    monkeypatch.setattr(upstream, "serialize_candidate", forbidden)
    report = _replay_attention(request)

    leaves = [(offset, min(65536, len(raw) - offset)) for offset in range(0, len(raw), 65536)]
    verified_leaves = [leaves[i] for offset, length in ranges
                       for i in range(offset // 65536, (offset + length - 1) // 65536 + 1)]
    assert io == [*leaves, (len(raw), 1), *verified_leaves]
    assert sum(hashes) == 2 * len(raw) + sum(length for _, length in verified_leaves)
    assert (len(io), sum(length for _, length in io), sum(hashes)) == (34, 2087969, 2593576)
    assert report["source"]["verified_operand_bytes"] == 504576
    assert tuple(report["work"].values()) == _ATTENTION_DEBIT
    assert report["phases"] == [
        {"prefix": 4, "appended": 4, "reused": 0},
        {"prefix": 5, "appended": 1, "reused": 4},
        {"prefix": 6, "appended": 1, "reused": 5},
    ]
    assert report["status"] == "clear-attention-replay"

    def contains(box, values):
        assert Decimal(float(box[0])) <= min(values) <= max(values) <= Decimal(float(box[1]))

    residuals, trace = attention_oracle
    with localcontext() as ctx:
        ctx.prec = 80
        for pos, (row, residual, (energy, norm, scores)) in enumerate(
            zip(report["rows"], residuals, trace, strict=True)
        ):
            assert (row["position"], row["visible"]) == (pos, pos + 1)
            contains(row["scaled_energy"], [energy])
            contains(row["normalized"], norm)
            contains(row["scores"], [x for head in scores for x in head])
            centered = [x - sum(head) / len(head) for head in scores for x in head]
            contains(row["centered_scores"], centered)
            for head, shift, box in zip(scores, row["softmax_shift"], row["shifted_denominator"], strict=True):
                contains(box, [sum((x - Decimal(float(shift))).exp() for x in head)])
            for lo, hi, exact in zip(row["lower"], row["upper"], residual, strict=True):
                contains((lo, hi), [exact])
                assert hi - lo < 1e-10
    with pytest.raises(ValueError, match="already spent"):
        _replay_attention(request)


@pytest.mark.parametrize(
    "fault", ["embedding", "gamma", "qw0", "qw1", "qb", "kw", "kb", "vw", "vb", "o", "rope", "kv", "skip"],
)
def test_generated_attention_is_sensitive_to_operands_and_cache(tmp_path, monkeypatch, attention_oracle, fault):
    generated._write_generated_attention(tmp_path)
    request = generated._issue_generated_attention_request(tmp_path, generated._attention_pin())
    bounds, rope, score = generated._attention_bounds, generated._rope_intervals, generated._scores

    def changed_bounds(operands, **options):
        roles = ("embedding", "gamma", "qw1", "qb", "kw", "kb", "vw", "vb", "o")
        if fault == "qw0":
            operands[2][0, -1] += 1 / 16
        elif fault in roles:
            operand = operands[roles.index(fault)]
            # Include the RMS-relevant embedding tail and asymmetrical O.
            # K bias needs a fast rotary lane; a nearly constant score shift
            # cancels in causal softmax.
            operand.flat[0 if fault == "kb" else -1] += 1 / 16
        return bounds(operands, **options)

    if fault == "rope":
        def reset_decode_positions(*args, **options):
            angles = rope(*args, **options)
            angles[:, :, 4:] = angles[:, :, :1]
            return angles

        monkeypatch.setattr(generated, "_rope_intervals", reset_decode_positions)
    elif fault == "kv":
        def replace_decode_cache(query, keys):
            if len(keys[0]) > 4:
                keys = tuple(np.broadcast_to(side[-1:], side.shape) for side in keys)
            return score(query, keys)

        monkeypatch.setattr(generated, "_scores", replace_decode_cache)
    elif fault == "skip":
        monkeypatch.setattr(generated, "_add", lambda attended, skip: attended)
    monkeypatch.setattr(generated, "_attention_bounds", changed_bounds)
    report = _replay_attention(request)
    errors = np.max(np.abs(
        np.array([row["lower"] for row in report["rows"]]) - np.array(attention_oracle[0], dtype=np.float64)
    ), axis=1)
    assert max(errors) > 1e-9
    if fault in ("rope", "kv"):
        assert max(errors[:4]) < 1e-10 < min(errors[4:])
    if fault == "embedding":
        assert max(errors[:5]) < 1e-10 < errors[5]


@pytest.mark.parametrize("fault", ["order", "range", "layout", "plan", "config"])
def test_generated_attention_refuses_bad_binding_before_lookup(tmp_path, fault):
    pin = generated._attention_pin()
    spans = pin.spans
    change = {
        "order": dict(spans=spans[::-1]),
        "range": dict(spans=(*spans[:4], replace(spans[4], first_row=1), *spans[5:])),
        "layout": dict(spans=(replace(spans[0], layout="BF16-LE-F"), *spans[1:])),
        "plan": dict(plan_sha256=b"p" * 32),
        "config": dict(config_sha256=b"c" * 32),
    }
    with pytest.raises(ValueError, match="binding differs|span layout"):
        generated._issue_generated_attention_request(tmp_path, replace(pin, **change[fault]))


@pytest.mark.parametrize("fault,error,message", [
    ("bytes", _SourceFileError, "whole SHA-256 mismatch"),
    ("frame", ValueError, "V0 bias BF16 digest differs"),
    ("close", RuntimeError, "unconfirmed Safetensors descriptor retirement"),
    ("cancel", _SourceFileError, "source operation cancelled"),
    ("late_cancel", _SourceFileError, "source operation cancelled"),
    ("late_invalidate", ValueError, "generation is stale"),
    ("unfunded", ValueError, "unfunded"),
])
def test_generated_attention_failure_burns_request_without_publication(tmp_path, monkeypatch, fault, error, message):
    path = generated._write_generated_attention(tmp_path)
    if fault == "bytes":
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    request = generated._issue_generated_attention_request(tmp_path, generated._attention_pin())
    cancel = Event()
    late = fault.startswith("late_")
    staged = []
    bounds, read, close = generated._attention_bounds, _AuthenticatedSourceFile.read_verified, _AuthenticatedSourceFile.close
    ranges = 0

    def changed_read(owner, offset, length, **options):
        nonlocal ranges
        data = read(owner, offset, length, **options)
        ranges += 1
        if fault == "frame" and ranges == 17:
            return bytes([data[0] ^ 1]) + data[1:]
        if fault == "cancel" and ranges == 5:
            cancel.set()
        return data

    def unconfirmed(owner):
        assert close(owner)
        return False

    def stage(operands, **options):
        assert late
        result = bounds(operands, **options)
        staged.append(len(result["rows"]))
        if fault == "late_invalidate":
            request.invalidate()
        return result

    def terminal_lookup(candidate):
        if staged and fault == "late_cancel":
            cancel.set()
        return identity(candidate)

    identity = generated.source_io._checkpoint_identity
    monkeypatch.setattr(generated.source_io, "_checkpoint_identity", terminal_lookup)
    monkeypatch.setattr(generated, "_attention_bounds", stage)
    monkeypatch.setattr(_AuthenticatedSourceFile, "read_verified", changed_read)
    if fault == "close":
        monkeypatch.setattr(_AuthenticatedSourceFile, "close", unconfirmed)
    if not late:
        def forbid_widening(*args):
            pytest.fail("unauthenticated frames reached widening")

        monkeypatch.setattr(generated, "_widen_rows", forbid_widening)
    debit = (0, *_ATTENTION_DEBIT[1:]) if fault == "unfunded" else _ATTENTION_DEBIT
    with pytest.raises(error, match=message):
        _replay_attention(request, cancelled=cancel.is_set, numeric_grant=debit)
    assert staged == ([6] if late else [])
    if fault == "unfunded":
        assert ranges == 0
    with pytest.raises(ValueError, match="already spent"):
        _replay_attention(request)
