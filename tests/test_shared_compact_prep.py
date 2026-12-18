import copy
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from pllm.metrics.shared_compact_prep_probe import (
    check_compact_preparation, measure_compact_preparation,
)
from pllm.runtime import shared_compact_prep as compact
from pllm.runtime.shared_dpf import PointKeyDealer
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule

GRAPH = hashlib.sha256(b"test compact prep").hexdigest()


def _workload():
    exact, exact_carries = exact_probe_schedule([("exact", (3,), 2)], "beaver")
    linear, linear_carries = exact_probe_schedule([("linear", (2,), 11)], "hybrid")
    hybrid, tree_carries = exact_probe_schedule([("fss", (2, 3), 4), ("tree", (2,), 11)], "hybrid_tree")
    return exact + linear + hybrid, {"product": (2, 3)} | exact_carries | linear_carries | tree_carries


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_correlations_across_all_exact_methods(seeded, packed):
    slots, triples = _workload()
    dealer = compact.CompactPreparationDealer(GRAPH, slots, triples)
    packets = dealer.issue(compact.CompactPrepFormat(seeded, packed))
    inventories = []
    for party, packet in enumerate(packets):
        assert packet.retained_body_bytes == packet.encoded.encoded_bytes
        packet.stage(dealer.admission.session_id, party)
        storage = packet.prepare_offline()
        assert storage.array_bytes > 0
        assert storage.comparison_table_bytes == 6 * 2 + 4 * 32
        assert packet.retained_body_bytes == storage.body_bytes
        inventories.append(packet.take_inventory())
        assert packet.retained_body_bytes == 0
        with pytest.raises(SharedMPCError, match="consumed"):
            packet.take_inventory()
    checks = check_compact_preparation(inventories, dealer.admission, triples)
    assert checks == dict(mask_lanes=13, comparison_outputs=10, triple_lanes=21)


@pytest.mark.parametrize("packed", [False, True])
def test_codec_reconstructs_every_query_with_independently_issued_keys(packed):
    bits = 3
    dealer = PointKeyDealer("exhaustive-codec")
    for point in range(1 << bits):
        for query in range(1 << bits):
            gate = f"{point}.{query}"
            decoded = []
            for party, key in enumerate(dealer.issue(gate, point, bits=bits)):
                payload = compact._encode_key(key, packed)
                assert len(payload) == 16 * (bits + 1) + (1 if packed else bits + 1)
                cursor = compact._Cursor(memoryview(payload))
                decoded.append(compact._decode_key(cursor, key.session_id, gate, party, bits, packed))
                assert not cursor.remaining
                key.cancel()
                decoded[-1].prepare()
            assert decoded[0].less_than_share(query) ^ decoded[1].less_than_share(query) == (query < point)


def _issued(encoding=None):
    slots, _ = exact_probe_schedule([("mask", (1,), 4)], "fss")
    dealer = compact.CompactPreparationDealer(GRAPH, slots, {})
    return dealer, dealer.issue(encoding or compact.CompactPrepFormat(packed_controls=True))


def test_wrong_role_and_early_take_fail_closed():
    dealer, (left, right) = _issued()
    session = dealer.admission.session_id
    with pytest.raises(SharedMPCError, match="another party"):
        left.stage(session, 1)
    with pytest.raises(SharedMPCError, match="unavailable"):
        left.stage(session, 0)
    right.stage(session, 1)
    with pytest.raises(SharedMPCError, match="not READY"):
        right.take_inventory()
    assert left.retained_body_bytes == right.retained_body_bytes == 0
    with pytest.raises(SharedMPCError, match="unavailable"):
        right.prepare_offline()


def test_fresh_sessions_and_single_use_packet_ownership():
    dealer, (left, right) = _issued()
    second, _ = _issued()
    assert dealer.admission.session_id != second.admission.session_id
    with pytest.raises(SharedMPCError, match="already consumed"):
        dealer.issue(compact.CompactPrepFormat())
    with pytest.raises(TypeError, match="cannot be copied"):
        copy.copy(dealer)
    with pytest.raises(TypeError, match="cannot be copied"):
        copy.copy(left)
    with pytest.raises(SharedMPCError, match="another party or session"):
        right.stage(second.admission.session_id, 1)
    left.stage(dealer.admission.session_id, 0)
    with pytest.raises(SharedMPCError, match="already staged"):
        left.stage(dealer.admission.session_id, 0)
    left.prepare_offline()
    left.cancel()
    assert left.retained_body_bytes == 0
    with pytest.raises(SharedMPCError, match="not READY"):
        left.take_inventory()


def test_concurrent_ready_handoff_has_one_winner():
    dealer, (left, right) = _issued()
    right.cancel()
    left.stage(dealer.admission.session_id, 0)
    left.prepare_offline()

    def take():
        try:
            return left.take_inventory()
        except SharedMPCError:
            return None

    with ThreadPoolExecutor(max_workers=2) as threads:
        inventories = [inventory for inventory in threads.map(lambda _: take(), range(2)) if inventory]
    assert len(inventories) == 1
    assert inventories[0].remaining == 1
    inventories[0].cancel()


@pytest.mark.parametrize("fault", ["short", "checksum", "binding", "padding", "bit", "control", "trailing"])
def test_invalid_envelopes_burn_without_ready(fault):
    encoding = compact.CompactPrepFormat(packed_controls=fault != "control")
    dealer, (left, right) = _issued(encoding)
    right.cancel()
    record = left._record
    body = bytearray(record[:-compact._DIGEST_BYTES])
    if fault == "short":
        left._record = record[:12]
    elif fault == "checksum":
        left._record = record[:-1] + bytes((record[-1] ^ 1,))
    elif fault == "binding":
        body[4] ^= 1
        left._record = bytes(body) + hashlib.sha256(body).digest()
    else:
        payload = body[compact._HEADER.size:]
        if fault == "padding":
            payload[-1] |= 0x80
        elif fault == "bit":
            payload[4 * 8] = 2
        elif fault == "control":
            payload[-2] = 4
        else:
            payload.extend(b"\x00")
        left._record = compact._record(left._layout, 0, encoding, payload)
    left.stage(dealer.admission.session_id, 0)
    with pytest.raises(SharedMPCError):
        left.prepare_offline()
    assert left.retained_body_bytes == 0
    with pytest.raises(SharedMPCError, match="unavailable"):
        left.prepare_offline()
    with pytest.raises(SharedMPCError, match="not READY"):
        left.take_inventory()


def test_cannot_publish_ready_if_admitted_carry_material_is_missing():
    slots, _ = exact_probe_schedule([("mask", (1,), 2)], "beaver")
    dealer = compact.CompactPreparationDealer(GRAPH, slots, {})
    left, right = dealer.issue(compact.CompactPrepFormat())
    right.cancel()
    left.stage(dealer.admission.session_id, 0)
    with pytest.raises(SharedMPCError, match="comparison material is incomplete"):
        left.prepare_offline()
    assert left.retained_body_bytes == 0


def test_actual_byte_arithmetic_and_staged_storage():
    slots, _ = exact_probe_schedule([("mask", (10,), 4)], "fss")
    result = measure_compact_preparation("size checks", slots, {"mul": (12,)}, repeats=2)
    arms = result["local_measurements"]
    dense, packed, eager, staged = (arms[name] for name in (
        "dense_eager", "packed_eager", "seeded_packed_eager", "seeded_packed_staged",
    ))
    assert dense["total_encoded_bytes"] - packed["total_encoded_bytes"] == 2 * 10 * (5 - 2)
    assert packed["total_encoded_bytes"] - eager["total_encoded_bytes"] == 10 * 33 + 12 * 40 - 64
    left, right = staged["per_holder_encoded"]
    assert left["share_seed_bytes"] == right["share_seed_bytes"] == 32
    assert left["share_correction_bytes"] == 0
    assert right["share_correction_bytes"] == 10 * 33 + 12 * 8
    assert staged["per_holder_retained_before_offline_barrier_bytes"] == [
        left["encoded_bytes"], right["encoded_bytes"],
    ]
    assert staged["per_holder_ready"] == eager["per_holder_ready"] == dense["per_holder_ready"]
    assert eager["per_holder_retained_before_offline_barrier_bytes"] == [
        row["body_bytes"] for row in eager["per_holder_ready"]
    ]
    assert result["online_schedule_estimates"] == dict(duplex_exchanges=3, total_peer_body_bytes=548)
