from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from secrets import token_bytes
from sqlite3 import connect
from struct import pack
from threading import Barrier

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from benchmarks.research.rosetta_committed_input import (
    SHARED_CIRCUIT_MAX_WIRES,
    check_fixture_openings,
    literal_sha256_wire_floor,
)
from benchmarks.research.rosetta_label_link import (
    CAPSULE_BYTES,
    ROW_BYTES,
    Link,
    issue_fixture_link,
    translate_fixture_label,
)
from benchmarks.research.rosetta_split_owner import M, N, Q25, extract_constant, phase_share
from benchmarks.research.rosetta_split_owner_ingress import (
    FRAME_BYTES,
    IngressBinding,
    IngressRefused,
    admit_owner_inputs,
    attest_owner_input,
)
from pllm.runtime.shared_mpc import PreprocessingBurnLedger, SQLitePreprocessingBurnLedger


@pytest.fixture
def owners():
    return tuple(Ed25519PrivateKey.from_private_bytes(bytes([i]) * 32) for i in (1, 2))


@pytest.fixture
def issuance(owners):
    # Public carrier with nonzero wrapped term x^(N-1) * x = -1.
    body = (11,) + (0,) * (N - 1)
    mask = (0,) * (N - 1) + (31,)
    carrier = sha256(b"generated BA constant lane/" + pack(f">{2 * N}Q", *body, *mask))
    return IngressBinding(
        request=sha256(b"generated request").digest(),
        source=carrier.digest(),
        plan=sha256(b"generated exact odd-M to Q25 profile").digest(),
        source_epoch=sha256(b"generated dense key domain and epoch").digest(),
        target_epoch=sha256(b"generated forward key domain and epoch").digest(),
        material_id=sha256(b"generated single issuance").digest(),
        lane=0,
        owner_keys=tuple(key.public_key().public_bytes_raw() for key in owners),
    ), extract_constant(body, mask)


@pytest.fixture
def owner_frames(issuance, owners):
    binding, (body, mask) = issuance
    # Dense key shares sum to a unit at index 1. No phase recombination in admission.
    phase0 = phase_share(M - 1, mask, (0, 7) + (0,) * (N - 2))
    phase1 = phase_share((body + 1) % M, mask, (0, M - 6) + (0,) * (N - 2))
    assert (phase0, phase1) == (M - 218, 198)
    blinds = tuple(sha256(label).digest() for label in (b"fixture blind A", b"fixture blind B"))
    phases = (phase0, phase1)
    frames = tuple(attest_owner_input(binding, i, owners[i], phases[i], blinds[i])
                   for i in (0, 1))
    return frames, phases, blinds


def refuse(issued, frames, ledger):
    with pytest.raises(IngressRefused, match="^split-owner ingress refused$"):
        admit_owner_inputs(issued, frames, ledger)


def flip(value, index):
    return value[:index] + bytes([value[index] ^ 1]) + value[index + 1:]


def fixture_label_pair():
    zero = token_bytes(16)
    delta = int.from_bytes(token_bytes(16)) | 1
    return zero, (int.from_bytes(zero) ^ delta).to_bytes(16)


@pytest.fixture
def label_edge(issuance, owner_frames):
    binding, _ = issuance
    frames, _, _ = owner_frames
    attested = admit_owner_inputs(binding, frames, PreprocessingBurnLedger(capacity=1))
    dealer = Ed25519PrivateKey.generate()
    link = Link(binding, attested, token_bytes(32), token_bytes(32), 11, 17, 1,
                token_bytes(32), token_bytes(32))
    return link, dealer, fixture_label_pair(), fixture_label_pair()


@pytest.mark.parametrize("bit", [0, 1])
def test_label_link_returns_only_the_matching_active_successor_label(label_edge, bit):
    link, dealer, predecessor, successor = label_edge
    capsule = issue_fixture_link(link, dealer, predecessor, successor)
    assert len(capsule) == CAPSULE_BYTES
    ledger = PreprocessingBurnLedger(capacity=1)
    assert translate_fixture_label(
        link, link.evaluator, dealer.public_key(), capsule, predecessor[bit], ledger,
    ) == successor[bit]
    with pytest.raises(IngressRefused, match="^label link refused$"):
        translate_fixture_label(
            link, link.evaluator, dealer.public_key(), capsule, predecessor[bit], ledger,
        )


def test_label_link_setup_requires_separate_issuance_and_delta(label_edge):
    link, dealer, predecessor, successor = label_edge
    moved = tuple(flip(label, 0) for label in predecessor)
    with pytest.raises(IngressRefused, match="^label link refused$"):
        issue_fixture_link(link, dealer, predecessor, moved)
    with pytest.raises(IngressRefused, match="^label link refused$"):
        issue_fixture_link(replace(link, successor=link.predecessor), dealer, predecessor, successor)


@pytest.mark.parametrize("fault", [
    "row-swap", "capsule-tamper", "signature-tamper", "invalid-label", "foreign-wire",
    "foreign-dealer", "authenticated-evaluator", "evaluator-bytearray", "predecessor", "successor",
    "output-position", "input-position", "owner-role", "channel", "signed-pair",
    "material-id", "source-epoch", "target-epoch",
])
def test_label_link_burns_local_edge_on_fault(label_edge, owner_frames, owners, fault):
    link, dealer, predecessor, successor = label_edge
    good = issue_fixture_link(link, dealer, predecessor, successor)
    supplied = link
    capsule, active, peer, public_key = good, predecessor[0], link.evaluator, dealer.public_key()
    if fault == "row-swap":
        capsule = good[ROW_BYTES:2 * ROW_BYTES] + good[:ROW_BYTES] + good[2 * ROW_BYTES:]
    elif fault == "capsule-tamper":
        capsule = flip(good, 0)
    elif fault == "signature-tamper":
        capsule = flip(good, len(good) - 1)
    elif fault == "invalid-label":
        active = flip(active, 0)
    elif fault == "foreign-wire":
        active = fixture_label_pair()[0]
    elif fault == "foreign-dealer":
        public_key = Ed25519PrivateKey.generate().public_key()
    elif fault == "authenticated-evaluator":
        peer = flip(peer, 0)
    elif fault == "evaluator-bytearray":
        peer = bytearray(peer)
    elif fault in ("signed-pair", "material-id", "source-epoch", "target-epoch"):
        binding = link.binding
        _, phases, blinds = owner_frames
        if fault == "signed-pair":
            blinds = tuple(flip(blind, 0) for blind in blinds)
        else:
            field = fault.replace("-", "_")
            binding = replace(binding, **{field: flip(getattr(binding, field), 0)})
        frames = tuple(
            attest_owner_input(binding, role, owners[role], phases[role], blinds[role])
            for role in (0, 1)
        )
        supplied = replace(link, binding=binding, attested=admit_owner_inputs(
            binding, frames, PreprocessingBurnLedger(capacity=1),
        ))
    else:
        field = fault.replace("-", "_")
        value = getattr(link, field)
        supplied = replace(link, **{field: flip(value, 0) if type(value) is bytes else value ^ 1})
    if supplied != link:
        capsule = issue_fixture_link(supplied, dealer, predecessor, successor)

    ledger = PreprocessingBurnLedger(capacity=1)
    with pytest.raises(IngressRefused, match="^label link refused$"):
        translate_fixture_label(link, peer, public_key, capsule, active, ledger)
    with pytest.raises(IngressRefused, match="^label link refused$"):
        translate_fixture_label(
            link, link.evaluator, dealer.public_key(), good, predecessor[0], ledger,
        )


def test_label_link_sqlite_failure_publishes_no_label(label_edge, tmp_path, monkeypatch):
    link, dealer, predecessor, successor = label_edge
    capsule = issue_fixture_link(link, dealer, predecessor, successor)
    path = tmp_path / "label-edge.sqlite3"
    ledger = SQLitePreprocessingBurnLedger(path)

    def unexpected_translation(*args):
        pytest.fail("row translation reached after failed ledger admission")

    monkeypatch.setattr("benchmarks.research.rosetta_label_link._row_cipher", unexpected_translation)
    db = connect(path)
    try:
        # Force a real OperationalError from the ledger's INSERT.
        db.execute("ALTER TABLE burned RENAME TO retired_for_test")
        with pytest.raises(IngressRefused, match="^label link refused$"):
            translate_fixture_label(
                link, link.evaluator, dealer.public_key(), capsule, predecessor[0], ledger,
            )
        assert db.execute("SELECT count(*) FROM retired_for_test").fetchone() == (0,)
    finally:
        db.close()
        ledger.close()


def test_admits_only_two_public_commitments(issuance, owner_frames, owners):
    binding, _ = issuance
    frames, phases, blinds = owner_frames
    ledger = PreprocessingBurnLedger(capacity=1)
    result = admit_owner_inputs(binding, frames, ledger)

    # Independent encoding and signature check from the public wire spec.
    domain = b"pllm/rosetta/split-owner-ingress/v1/"
    digest = sha256(b"".join((
        domain, b"binding/", pack(">IQQ", 0, M, Q25), binding.request,
        binding.source, binding.plan, binding.source_epoch, binding.target_epoch,
        binding.material_id, *binding.owner_keys,
    ))).digest()
    assert result.binding_digest == digest
    for role, (phase, blind, frame) in enumerate(zip(phases, blinds, frames, strict=True)):
        assert len(frame) == FRAME_BYTES == 96
        commitment = sha256(domain + b"phase/" + digest + bytes([role])
                            + blind + phase.to_bytes(8, "big")).digest()
        assert result.commitments[role] == frame[:32] == commitment
        Ed25519PublicKey.from_public_bytes(binding.owner_keys[role]).verify(
            frame[32:], domain + b"attest/" + digest + bytes([role]) + commitment,
        )
        assert attest_owner_input(binding, role, owners[role], phase, flip(blind, 0))[:32] != commitment
    assert result.__slots__ == ("binding_digest", "commitments")
    refuse(binding, frames, ledger)


@pytest.mark.parametrize("field", [
    "request", "source", "plan", "source_epoch", "target_epoch", "material_id",
    "lane", "owner_keys",
])
def test_context_substitution_burns_locally_admitted_material(
    issuance, owner_frames, owners, field,
):
    binding, _ = issuance
    frames, phases, blinds = owner_frames
    wrong = {"lane": 1, "owner_keys": tuple(reversed(binding.owner_keys))}
    if field not in wrong:
        wrong[field] = flip(getattr(binding, field), 0)
    issued = replace(binding, **{field: wrong[field]})
    ledger = PreprocessingBurnLedger(capacity=2)
    refuse(issued, frames, ledger)
    issued_owners = owners[::-1] if field == "owner_keys" else owners
    resigned = tuple(attest_owner_input(issued, i, issued_owners[i], phases[i], blinds[i])
                     for i in (0, 1))
    refuse(issued, resigned, ledger)
    if field != "material_id":
        refuse(binding, frames, ledger)
    else:
        assert admit_owner_inputs(binding, frames, ledger).binding_digest == binding.digest()


@pytest.mark.parametrize("mutate", [
    lambda a, b: (b, a),
    lambda a, b: (a, a),
    lambda a, b: (flip(a, 0), b),
    lambda a, b: (a, flip(b, 95)),
    lambda a, b: (a[:-1], b),
    lambda a, b: (a, b + b"\x00"),
    lambda a, b: (a, bytearray(b)),
    lambda a, b: (a,),
])
def test_frame_fault_burns_before_any_partial_admission(issuance, owner_frames, mutate):
    binding, _ = issuance
    frames, _, _ = owner_frames
    ledger = PreprocessingBurnLedger(capacity=1)
    refuse(binding, mutate(*frames), ledger)
    refuse(binding, frames, ledger)


@pytest.mark.parametrize("role,signer,phase,blind", [
    (True, 1, 0, bytes(32)),
    (0, 1, 0, bytes(32)),
    (0, 0, -1, bytes(32)),
    (0, 0, M, bytes(32)),
    (0, 0, False, bytes(32)),
    (0, 0, 0, bytes(31)),
])
def test_owner_encoding_rejects_invalid_local_inputs(issuance, owners, role, signer, phase, blind):
    binding, _ = issuance
    with pytest.raises(ValueError, match="^invalid split-owner input$"):
        attest_owner_input(binding, role, owners[signer], phase, blind)


def test_authenticated_owner_can_attest_opaque_bytes_without_proving_a_share(
    issuance, owner_frames, owners,
):
    binding, _ = issuance
    frames, phases, blinds = owner_frames
    unrelated = bytes(32)
    signed = owners[0].sign(
        b"pllm/rosetta/split-owner-ingress/v1/attest/" + binding.digest() + b"\x00" + unrelated
    )
    result = admit_owner_inputs(
        binding, (unrelated + signed, frames[1]), PreprocessingBurnLedger(capacity=1),
    )
    assert result.commitments[0] == unrelated
    with pytest.raises(IngressRefused, match="^split-owner opening refused$"):
        check_fixture_openings(binding, result, tuple(zip(phases, blinds, strict=True)))


def test_check_fixture_openings_returns_no_share_or_phase(issuance, owner_frames):
    binding, _ = issuance
    frames, phases, blinds = owner_frames
    attested = admit_owner_inputs(binding, frames, PreprocessingBurnLedger(capacity=1))
    assert check_fixture_openings(binding, attested, tuple(zip(phases, blinds, strict=True))) is None


@pytest.mark.parametrize("fault", [
    "left-phase", "right-phase", "blind", "roles", "noncanonical", "missing",
    "source-epoch", "target-epoch",
])
def test_opening_relation_rejects_substitution(issuance, owner_frames, fault):
    binding, _ = issuance
    frames, phases, blinds = owner_frames
    ledger = PreprocessingBurnLedger(capacity=1)
    attested = admit_owner_inputs(binding, frames, ledger)
    left, right = tuple(zip(phases, blinds, strict=True))
    if fault.endswith("-epoch"):
        field = fault.replace("-", "_")
        binding = replace(binding, **{field: flip(getattr(binding, field), 0)})
    openings = {
        "left-phase": ((phases[0] - 1, blinds[0]), right),
        "right-phase": (left, (phases[1] + 1, blinds[1])),
        "blind": (left, (phases[1], flip(blinds[1], 31))),
        "roles": (right, left),
        "noncanonical": (left, (M + phases[1], blinds[1])),
        "missing": (left,),
    }.get(fault, (left, right))
    with pytest.raises(IngressRefused, match="^split-owner opening refused$"):
        check_fixture_openings(binding, attested, openings)
    refuse(issuance[0], frames, ledger)


def test_literal_two_owner_sha256_exceeds_shared_circuit_wire_limit():
    # The first padded block is public; both owner checks need 64 private
    # rounds each. The floor excludes the ingress circuit and output costs.
    assert literal_sha256_wire_floor() == 103_040 > SHARED_CIRCUIT_MAX_WIRES


def test_material_replay_race_has_exactly_one_winner(issuance, owner_frames):
    binding, _ = issuance
    frames, _, _ = owner_frames
    ledger = PreprocessingBurnLedger(capacity=1)
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        try:
            return admit_owner_inputs(binding, frames, ledger)
        except IngressRefused:
            return None

    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(lambda _: attempt(), range(2)))
    assert sum(result is not None for result in results) == 1


def test_burn_persists_after_failure_and_reopen(issuance, owner_frames, tmp_path):
    binding, _ = issuance
    frames, _, _ = owner_frames
    path = tmp_path / "ingress.sqlite3"
    ledger = SQLitePreprocessingBurnLedger(path)
    try:
        refuse(binding, frames[::-1], ledger)
    finally:
        ledger.close()
    reopened = SQLitePreprocessingBurnLedger(path)
    try:
        refuse(binding, frames, reopened)
    finally:
        reopened.close()
    refuse(binding, frames, reopened)
