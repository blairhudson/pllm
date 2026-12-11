"""Generated and opt-in pinned score-only K/V/Q qualification."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_qk_precision as precision
from examples.benchmarks import qwen_bumblebee_resident_qk as resident
from examples.benchmarks import qwen_bumblebee_share_handoff as handoff
from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_wide_rope as wide
from pllm.runtime import checkpoint_shards, shared_mpc
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from test_qwen_bumblebee_query_rope import _deliver_radix_query, _radix_q_wire_quote
from test_qwen_bumblebee_trained_key import (
    _ExpectedRadixRefusal,
    _LiftLoopback,
    _RadixNativeLifts,
    _cache_qk_fixture,
    _check_fp64_scores,
    _independent_k_source_pin,
    _qualify_radix_refusal,
    admitted_darwin,
    pinned_sparse_source,
    sparse_staged_source,
)


def _fixture():
    x, gamma, (q, k) = precision._fixture()
    v = np.roll(k[0], 9, axis=1) * np.float32(8), -k[1] * np.float32(8)
    return x, gamma, k, v, q


def _prepare(native=False):
    session, request = (os.urandom(32), os.urandom(32)) if native else (b"s" * 32, b"r" * 32)
    prepared = resident.prepare_generated(*_fixture(), session=session, request=request)
    join = prepared.composition
    assert join.kv.values[0].floor_scale * 8 == join.kv.keys[0].floor_scale
    return prepared


def _run(prepared, case, monkeypatch, resources, *, native, pinned):
    resources.observe()
    join, x = prepared.composition, prepared.rows
    q, kv = join.projection, join.kv
    slots = join.exact_slots()
    plan, session, request = q.plan, q.session.hex(), q.request.hex()
    _, products, inputs, steps = key._radix_kv_schedule(
        (prepared.keys[0], prepared.keys[-1]), (prepared.values[0], prepared.values[-1]),
    )
    q_products = q.bfv_products()
    assert tuple(p.projection.floor_operation() for p in (*products, *q_products)[::4]) == tuple(
        slot.operation_id for slot in slots)
    assert all(a[1] is b[1] for a, b in zip(prepared.keys[-1], prepared.values[-1], strict=True))
    assert prepared.query_planes is prepared.keys[-1][-1][1]
    addresses = tuple((p.operation(), lane) for p in (*products, *q_products)
                      for lane in range(p.projection.heads * key.DIM))
    assert len(addresses) == len(set(addresses)) == 8704
    assert len(join.query.score_bounds) == 14 and all(len(head) == 5 for head in join.query.score_bounds)
    assert sum(int(np.prod(s.shape)) for s in slots) == 2176
    assert int(np.prod(join.score_shape)) == 4480
    kv_wire = key._radix_k_wire_quote(products, steps, weight_frames=2)
    q_wire = _radix_q_wire_quote(q_products, join.operation())
    quote = resident.resource_quote(pinned=pinned)
    assert kv_wire + q_wire == quote["framed_bfv_bytes"]
    fault_projection = {"late-v": products[-1], "late-q": q_products[-1]}.get(case)
    fail_at = (None if fault_projection is None else
               (fault_projection.operation(), fault_projection.projection.heads * key.DIM - 1))
    cancelled_from = {"late-v": 9, "late-q": 10, "early-q": 9, "score": 11}[case]
    score_op = join.score_operation()
    capacity = sum(s.bits for s in slots) + 1

    class Inventory(LocalPreprocessingInventory):
        def cancel(self):
            if not self._cancelled:
                remaining = slots[cancelled_from:]
                assert set(self._exact_masks) == {s.operation_id for s in remaining}
                assert set(self._triples) == (
                    {f"{s.operation_id}.carry.{i}" for s in remaining for i in range(1, s.bits)}
                    | ({score_op} if case != "score" else set())
                )
            super().cancel()

    dealer = shared_mpc.ReferenceDealer(session, opened_element_budget=2176)
    admission = dealer.admit_exact_session(request, slots)
    inventories = [Inventory(session, role, capacity=capacity) for role in (0, 1)]
    for slot in slots:
        for inventory, mask in zip(inventories, dealer.exact_truncation_masks(
                slot.shape, slot.operation_id, bits=slot.bits), strict=True):
            inventory.add_exact_truncation(slot.operation_id, mask)
        for bit in range(1, slot.bits):
            op = f"{slot.operation_id}.carry.{bit}"
            for inventory, triple in zip(inventories, dealer.multiplication_triples(slot.shape, op), strict=True):
                inventory.add_triple(op, triple)
    for inventory, triple in zip(inventories, dealer.multiplication_triples(join.score_shape, score_op), strict=True):
        inventory.add_triple(score_op, triple)
        inventory.bind_exact_admission(admission)

    async def run():
        fingerprints = "a" * 64, "b" * 64
        commitment = SharedSessionCommitment(
            session, resident.PROFILE, plan.hex(), request, join.scale_fingerprint(), fingerprints,
            2 * len(addresses) + capacity + len(kv.keys) + 1, schedule_digest=admission.schedule_digest,
        )
        a, b = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
        sockets = _LiftLoopback(a, b), _LiftLoopback(b, a)
        computes = [
            SharedComputeParty(
                shared_mpc.PartyRuntime(session, role, burn_ledger=shared_mpc.PreprocessingBurnLedger(capacity=capacity)),
                SharedPeerConnection(SharedSessionState(commitment, party=role), socket,
                                     max_payload_bytes=1 << 20, timeout_seconds=5,
                                     authenticated_peer_fingerprint=fingerprints[1 - role]),
                inventories[role], max_opening_elements=int(np.prod(join.score_shape)), truncation="exact",
            )
            for role, socket in enumerate(sockets)
        ]
        owners = [handoff.NativeKeyCache(c, kv.keys, composition=join) for c in computes]
        lifts = _RadixNativeLifts(resources, (plan, q.session), addresses, fail_at) if native else None
        issued, refusals, appends, saved, pending = set(), [], [[], []], {}, {}
        stats = {"profile": resident.PROFILE, "plan_sha256": plan.hex(), "resource_quote": quote,
                 "composition_sha256": join.operation().hex()}
        if pinned:
            stats.update(publisher_config_sha256=key.PUBLISHER_CONFIG_SHA256,
                         publisher_shard_sha256=key.PUBLISHER_SHARD_SHA256,
                         qk_source_sha256=resident.QK_SHA256, kv_source_sha256=resident.KV_SHA256)
        rng = np.random.default_rng(97)
        original_open = shared_mpc.reconstruct
        openings = []

        def terminal_open(left, right):
            assert case == "score" and not openings
            assert all(owner._retired for owner in owners) and all(s.closed for s in sockets)
            assert all(t.shape == (1, 14, 1, 5) and t.tensor_id == f"{score_op}.sum" for t in (left, right))
            openings.append(left.tensor_id)
            return original_open(left, right)

        monkeypatch.setattr(shared_mpc, "reconstruct", terminal_open)

        def forbidden_open(*args, **kwargs):
            pytest.fail("a projection reached a terminal opener")

        monkeypatch.setattr(key, "_open_terminal", forbidden_open)
        monkeypatch.setattr(wide, "terminal", forbidden_open)

        async def stub_lift(owner, _, role, residue, modulus, factor, shift, context):
            address = context["operation"], context["first_tensor_index"]
            assert (context["plan"], context["session"]) == (plan, q.session)
            assert (modulus, factor, shift) == (key.MODULUS, 2, 1)
            token = role, address
            expected, word = pending.pop(token)
            assert residue == expected and token not in issued
            issued.add(token)
            if address == fail_at:
                raise ValueError("injected final V lift refusal")
            return word

        if not native:
            monkeypatch.setattr(handoff.NativeKeyCache, "_lift_lane", stub_lift)

        async def deliver(role, product, raw):
            owner = owners[role]
            projection = product.projection
            is_query = projection is q
            final = product.digits == wide.RADIX_PRODUCTS[-1]
            take = None if lifts is None else lifts.take
            if product == products[-8] or (product == q_products[0] and case != "early-q"):
                prior = owner.tensors()
                saved[role] = prior, tuple(t.values.tobytes() for t in prior)
            if is_query:
                bias = prepared.query_bias
            else:
                src = prepared.keys if projection.rotate else prepared.values
                bias = src[5][key.SCHEDULE.index((projection.phase, projection.position))]
            bias = bias if role == 0 and final else None
            try:
                if is_query:
                    frame = handoff.radix_frame(q, role, product.digits, raw.reshape(q.shape), join=join.operation())
                    return await owner.consume_query(join, role, frame, take, client_bias=bias, digits=product.digits)
                await owner.consume_kv_reply(projection.phase, projection.position, raw, product, take, client_bias=bias)
                if final:
                    if projection.rotate:
                        assert owner._pending_key is not None and owner._next == projection.position
                    else:
                        keys, values = owner.tensors()
                        assert owner._pending_key is None and owner._next == projection.position + 1
                        assert keys.scale == kv.keys[0].floor_scale and values.scale == kv.values[0].floor_scale
                    appends[role].append(projection.floor_operation())
            except ValueError as exc:
                if product == fault_projection:
                    assert str(exc) == "injected final V lift refusal"
                elif case == "early-q" and is_query:
                    assert str(exc) == "generated Q binding or resident generation differs"
                else:
                    raise
                refusals.append(role)

        async def stub_product(product, digits, weights):
            limb = product.select_weight(wide._radix_digits(weights.values)).astype(np.int64)
            dot = limb @ digits
            words = dealer.split(dot, product.operation().hex())
            first = rng.integers(key.MODULUS, size=dot.shape, dtype=np.int64)
            raw = first, (dot - first) % key.MODULUS
            for role in (0, 1):
                pending.update({(role, (product.operation(), i)): (int(residue), int(word))
                                for i, (residue, word) in enumerate(zip(raw[role], words[role].values, strict=True))})
            result = await asyncio.gather(*(
                deliver(role, product, raw[role].astype(key.linear.SHARE_DTYPE).reshape(product.projection.shape))
                for role in (0, 1)
            ))
            assert not pending
            return result

        result = None
        try:
            if native:
                loop = asyncio.get_running_loop()

                def sink(role, product, raw):
                    return asyncio.run_coroutine_threadsafe(deliver(role, product, raw), loop).result()

                def kv_sink(role):
                    return lambda phase, position, raw, product: sink(role, product, raw)

                transport = await asyncio.to_thread(
                    key._run_projection, x, None, None, key.SCHEDULE, resources=resources, owned=True,
                    generated_sinks=lambda *_: (kv_sink(0), kv_sink(1)),
                    generated_radix=(prepared.keys[0], prepared.keys[-1]),
                    generated_radix_value=(prepared.values[0], prepared.values[-1]),
                )
                assert transport["framed_bfv_bytes"] == kv_wire
                stats.update(kv_noise_bits=[r["masked_reply_noise_bits"] for r in transport["rows"]],
                             framed_bfv_bytes=kv_wire)
                assert len(stats["kv_noise_bits"]) == 40 and min(stats["kv_noise_bits"]) > 0
                if case != "late-v":
                    result, noise, wire = await _deliver_radix_query(
                        join, prepared.query_weights, prepared.query_planes,
                        lambda product: tuple(lambda raw, r=r: sink(r, product, raw) for r in (0, 1)), resources,
                    )
                    assert wire == q_wire and len(noise) == 16 and min(noise) > 0
                    stats.update(q_noise_bits=noise, framed_bfv_bytes=kv_wire + q_wire)
            else:
                for product, row in zip(products, inputs, strict=True):
                    source = prepared.keys if product.projection.rotate else prepared.values
                    assert await stub_product(product, row, source[0]) == [None, None]
                    if case == "early-q" and product is products[-5]:
                        raw = np.zeros(q.shape, dtype=key.linear.SHARE_DTYPE)
                        await asyncio.gather(*(deliver(r, q_products[0], raw) for r in (0, 1)))
                        break
                if case not in ("late-v", "early-q"):
                    for product in q_products:
                        result = await stub_product(product, prepared.query_planes[product.digits[0]],
                                                    prepared.query_weights)
                        if product is not q_products[-1]:
                            assert result == [None, None]
            assert not openings
            floor_ops = [slot.operation_id for slot in slots[:min(cancelled_from, 10)]]
            assert appends == [floor_ops, floor_ops]  # Every K once; every V went through typed append.
            if case != "score":
                assert sorted(refusals) == [0, 1] and result in (None, [None, None])
                for role, owner in enumerate(owners):
                    assert owner._next == min(cancelled_from // 2, 5)
                    assert owner._pending_key is owner._radix_dot is None
                    with pytest.raises(ValueError, match="owner unavailable"):
                        owner.tensors()
                    prior, snapshots = saved[role]
                    for local, old, snapshot in zip(owner._cache.tensors(), prior, snapshots, strict=True):
                        assert local is old and local.values.tobytes() == snapshot
            else:
                assert not refusals
        finally:
            if lifts is not None:
                lifts.cancel()
            await asyncio.gather(*(owner.retire() for owner in owners))
        assert all(s.closed for s in sockets) and all(inv.remaining == 0 for inv in inventories)
        pairs = {"early-q": 4608, "late-v": 5120, "late-q": 8704, "score": 8704}[case]
        if lifts is None:
            assert issued == {(r, a) for a in addresses[:pairs] for r in (0, 1)}
        else:
            assert tuple(lifts.issued) == addresses[:pairs] and len(lifts.retired) == 2 * pairs and not lifts.pending
            assert lifts.cancelled_addresses == len(addresses) - pairs and lifts.inner_bytes == 1831 * pairs
            stats["inner_lift_bytes"] = lifts.inner_bytes
        assert all(c.runtime.stats.multiplication_rounds == cancelled_from * 24 + (case == "score")
                   for c in computes)
        stats.update(signed_floors=cancelled_from, lift_pairs_spent=pairs,
                     lift_addresses_cancelled=len(addresses) - pairs, terminal_openings=int(case == "score"))
        if case != "score":
            assert not openings
            raise _ExpectedRadixRefusal({**stats, "retained_kv_rows_per_role": cancelled_from // 2,
                                       "floor_slots_cancelled": len(slots) - cancelled_from, "score_triple_cancelled": True})
        resources.begin_terminal()
        resources.observe()

        def codes(row, projection, weights, bias):
            return tuple(v // (1 << wide.RADIX_FLOOR_BITS) for v in wide._scalar_oracle(
                row, weights, bias, projection.codebook, projection.position, projection.target_scale,
            ))

        k_source, _, q_source = prepared.sources
        k_codes = [codes(row, projection, prepared.keys[0], k_source[1])
                   for row, projection in zip(x, kv.keys, strict=True)]
        q_codes = codes(x[-1], q, prepared.query_weights, q_source[1])
        expected = [[sum(q_codes[h * 64 + i] * k[h // 7 * 64 + i] for i in range(64))
                     for k in k_codes] for h in range(14)]
        scale = q.floor_scale * kv.keys[0].floor_scale
        assert all(t.scale == scale for t in result)
        actual = shared_mpc.reconstruct(*result).view("<i8")[0, :, 0, :]
        np.testing.assert_array_equal(actual, expected)
        exact = _check_fp64_scores(x, (k_source, q_source), actual, 1 / scale)
        resources.observe()
        return {**stats, **exact}

    return asyncio.run(run())


def _qualify(case, monkeypatch, tmp_path, *, native=False, pinned=False, cache=None):
    output = tmp_path / "bumblebee-resident-qk-score.json"
    quote = resident.resource_quote(pinned=pinned)
    reserve = quote["reserve_bytes"]
    policy = key._priced_policy(quote["launch_available_bytes"] - reserve, reserve)

    def run(resources):
        resources.check()
        prepared = (resident.prepare_pinned(cache_root=cache, session=os.urandom(32), request=os.urandom(32))
                    if pinned else _prepare(native))
        return _run(prepared, case, monkeypatch, resources, native=native, pinned=pinned)

    if case != "score":
        report = _qualify_radix_refusal(policy, run)
        assert report["terminal_openings"] == 0
        assert not output.exists() and not list(tmp_path.glob(f".{output.name}-*"))
        return report
    key._controlled_report(output, policy, run)
    report = json.loads(output.read_text())
    assert report["signed_scores"] == 70 and report["terminal_openings"] == 1 and report["complete"]
    return report


@pytest.mark.parametrize("case", ["score", "late-v", "late-q", "early-q"])
def test_generated_resident_qk(case, monkeypatch, tmp_path, admitted_darwin):
    _qualify(case, monkeypatch, tmp_path)


@pytest.mark.parametrize(("fault", "error"), [
    ("axis", "source shape"),
    ("row-count", "composed radix source shape"),
    ("bfv", "signed BFV range"),
    ("floor", "strict signed gap|signed wide range"),
    ("score", "QK signed accumulator bound exceeds its ring"),
])
def test_composed_numeric_admission_precedes_material(fault, error, monkeypatch, tmp_path, admitted_darwin):
    rows, gamma, k, v, q = _fixture()
    if fault == "axis":
        v = v[0].T, v[1]
    if fault == "row-count":
        rows = rows[:-1]
    if fault == "bfv":
        monkeypatch.setattr(key, "MODULUS", 3)
    if fault == "floor":
        v[1].fill(1e8)
    if fault == "score":
        for matrix, _ in (q, k):
            matrix.fill(np.float32(1 / 16))

    def no_material(*args, **kwargs):
        pytest.fail("unadmitted composition reached material issuance")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", no_material)
    monkeypatch.setattr("test_qwen_bumblebee_resident_qk._fixture", lambda: (rows, gamma, k, v, q))
    with pytest.raises(ValueError, match=error):
        _qualify("score", monkeypatch, tmp_path)


def test_composition_commits_both_projections_and_order():
    x, gamma, k, v, q = _fixture()
    ids = {"session": b"s" * 32, "request": b"r" * 32}
    join = resident.prepare_generated(x, gamma, k, v, q, **ids).composition
    v[1][0] += np.float32(0.125)
    other = resident.prepare_generated(x, gamma, k, v, q, **ids).composition
    assert join.projection.plan != other.projection.plan
    assert join.operation() != other.operation()
    assert join.score_operation() != other.score_operation()
    with pytest.raises(ValueError, match="same K schedule"):
        replace(join, query=other.query)
    with pytest.raises(ValueError, match="row binding differs"):
        replace(join.kv, values=join.kv.values[::-1])
    root = join.kv.values[-1]
    weights = precision._radix_weights(v[0] * np.float32(2))
    wrong_unit, _, _ = wide.admit_radix(root.plan, root.session, root.request, weights, v[1],
                                      key.SCHEDULE[-1], root.codebook, heads=key.HEADS, rotate=False)
    assert wrong_unit.floor_scale != root.floor_scale
    with pytest.raises(ValueError, match="row binding differs"):
        replace(join.kv, values=(*join.kv.values[:-1], wrong_unit))


@pytest.mark.parametrize("fault", [
    None, "qk-pin", "kv-pin", "swapped-pins", "substituted-q", "substituted-v", "substituted-row",
    "publisher-config", "publisher",
])
def test_pinned_composition_authenticates_both_selections_on_one_descriptor(
        fault, tmp_path, pinned_sparse_source, monkeypatch):
    path, header_length = pinned_sparse_source()
    cache = tmp_path / "cache"
    path = _cache_qk_fixture(cache, path)
    _, gamma, k, v, q = _fixture()
    with path.open("r+b") as file:
        file.seek(8)
        header = json.loads(file.read(header_length))

        def offset(name):
            return 8 + header_length + header[name]["data_offsets"][0]

        def write(name, array):
            file.seek(offset(name))
            file.write(array.astype(checkpoint_shards.FLOAT_DTYPES["BF16"]).tobytes())

        for name, array in zip((key.STAGED_NORM, key.STAGED_WEIGHT, key.STAGED_BIAS, key.STAGED_VALUE_WEIGHT,
                                key.STAGED_VALUE_BIAS, key.STAGED_QUERY_WEIGHT, key.STAGED_QUERY_BIAS),
                               (gamma, *k, *v, *q), strict=True):
            write(name, array)
        file.flush()
        qk_pin = _independent_k_source_pin(path, include_query=True)
        kv_pin = _independent_k_source_pin(path, include_value=True)
        if fault == "swapped-pins":
            qk_pin, kv_pin = kv_pin, qk_pin
        if fault == "substituted-q":
            file.seek(offset(key.STAGED_QUERY_BIAS))
            file.write((q[1] + 1).astype(checkpoint_shards.FLOAT_DTYPES["BF16"]).tobytes())
        if fault == "substituted-v":
            write(key.STAGED_VALUE_BIAS, k[1])
        if fault == "substituted-row":
            file.seek(offset(key.STAGED_EMBEDDING) + key.TOKENS[-1] * key.WIDTH * 2)
            file.write(np.ones(key.WIDTH, dtype=checkpoint_shards.FLOAT_DTYPES["BF16"]).tobytes())

    stream_pin = sha256(b"composed sparse fixture")
    opened, read_offsets, normalized = [], [], []
    pread, normalize = os.pread, key._normalize

    def authenticate(stream, algorithm):
        assert algorithm == "sha256" and os.fstat(stream.fileno()).st_ino == path.stat().st_ino
        opened.append(stream.fileno())
        return stream_pin

    def read(fd, size, start):
        if os.fstat(fd).st_ino == path.stat().st_ino:
            assert opened == [fd]
            read_offsets.append(start)
        return pread(fd, size, start)

    def normalize_once(*args):
        normalized.append(True)
        return normalize(*args)

    config_pin = sha256((path.parent / "config.json").read_bytes()).hexdigest()
    monkeypatch.setattr(key, "PUBLISHER_CONFIG_SHA256", "0" * 64 if fault == "publisher-config" else config_pin)
    monkeypatch.setattr(key, "PUBLISHER_SHARD_SHA256", "0" * 64 if fault == "publisher" else stream_pin.hexdigest())
    monkeypatch.setattr(key, "file_digest", authenticate)
    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(key, "_normalize", normalize_once)
    monkeypatch.setattr(resident, "QK_SHA256", "0" * 64 if fault == "qk-pin" else qk_pin)
    monkeypatch.setattr(resident, "KV_SHA256", "0" * 64 if fault == "kv-pin" else kv_pin)
    args = {"cache_root": cache, "session": b"s" * 32, "request": b"r" * 32}
    if fault is None:
        prepared = resident.prepare_pinned(**args)
        assert prepared.rows.shape == (5, key.WIDTH)
        assert normalized == [True]
        for actual, expected in zip(prepared.sources, (k, v, q), strict=True):
            for array, source in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(array, source.astype(checkpoint_shards.FLOAT_DTYPES["BF16"]))
    else:
        with pytest.raises(ValueError, match={
            "qk-pin": r"Q\+K source digest differs", "kv-pin": r"K\+V source digest differs",
            "swapped-pins": r"Q\+K source digest differs",
            "substituted-q": r"Q\+K source digest differs",
            "substituted-v": r"K\+V source digest differs", "publisher": "shard differs from publisher",
            "substituted-row": r"Q\+K source digest differs",
            "publisher-config": "config differs from publisher",
        }[fault]):
            resident.prepare_pinned(**args)
        assert not normalized
    if fault == "publisher-config":
        assert not opened and not read_offsets
        return
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
    if fault != "publisher":
        for name in (key.STAGED_WEIGHT, key.STAGED_QUERY_WEIGHT, key.STAGED_VALUE_WEIGHT):
            assert read_offsets.count(offset(name)) == 1
        for token in key.TOKENS:
            assert read_offsets.count(offset(key.STAGED_EMBEDDING) + token * key.WIDTH * 2) == 1


def test_pinned_score_launch_veto_precedes_source(monkeypatch, tmp_path, admitted_darwin):
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    snapshot = host_swap.host_snapshot()
    floor = resident.resource_quote(pinned=True)["launch_available_bytes"]
    page = snapshot["page_bytes"]
    available_pages = (floor - 1) // page
    free_pages = min(available_pages, snapshot["free_count_including_speculative"])
    snapshot.update(available_estimate_bytes=available_pages * page, free_bytes=free_pages * page,
                    free_count_including_speculative=free_pages, speculative_count=0,
                    inactive_count=available_pages - free_pages)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())
    monkeypatch.setattr(resident, "prepare_pinned", lambda **_: pytest.fail("source reached before admission"))
    with pytest.raises(ResourcePolicyViolation, match="launch"):
        _qualify("score", monkeypatch, tmp_path, pinned=True, cache=tmp_path / "unopened")
    assert not list(tmp_path.iterdir())


def test_pinned_score_final_resource_veto_keeps_report_private(monkeypatch, tmp_path, admitted_darwin):
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    snapshot = host_swap.host_snapshot()
    observe = key.ExecutionResourceScope._final_observation
    final = False
    output = tmp_path / "bumblebee-resident-qk-score.json"

    def veto_after_sealing(scope):
        nonlocal final
        assert not output.exists()
        sealed = list(tmp_path.glob(f".{output.name}-*/report.json"))
        if sealed:
            (report,) = sealed
            assert json.loads(report.read_text())["signed_scores"] == 70
            final = True
        return observe(scope)

    monkeypatch.setattr(resident, "prepare_pinned", lambda **_: _prepare())
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: {
        **snapshot, "swap_used_bytes": snapshot["swap_used_bytes"] + int(final),
    })
    monkeypatch.setattr(key.ExecutionResourceScope, "_final_observation", veto_after_sealing)
    with pytest.raises(ResourcePolicyViolation, match="swap growth"):
        _qualify("score", monkeypatch, tmp_path, pinned=True, cache=tmp_path / "unopened")
    assert final and not list(tmp_path.iterdir())


def test_composed_quote_charges_source_once():
    generated, pinned = resident.resource_quote(), resident.resource_quote(pinned=True)
    assert (generated["bfv_replies"], generated["lift_pairs"], generated["inner_lift_bytes"]) == (56, 8704, 15_937_024)
    assert (generated["floor_mask_elements"], generated["carry_product_elements"],
            generated["score_product_elements"]) == (2176, 52_224, 4480)
    assert pinned["subtotal_bytes"] - generated["subtotal_bytes"] == pinned["source_backing_bytes"] == key.CHECKPOINT_BYTES
    assert generated["source_backing_bytes"] == 0
    assert pinned["launch_available_bytes"] == pinned["subtotal_bytes"] + pinned["margin_bytes"] + pinned["reserve_bytes"]


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_RESIDENT_QK") != "1", reason="opt-in resident native score")
@pytest.mark.parametrize("case", ["late-v", "late-q", "score"])
def test_live_generated_resident_qk(case, monkeypatch, tmp_path, record_property):
    report = _qualify(case, monkeypatch, tmp_path, native=True)
    record_property("generated_resident_qk", json.dumps(report, allow_nan=False))


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PINNED_RESIDENT_QK") != "1", reason="opt-in pinned native score")
@pytest.mark.parametrize("case", ["late-v", "late-q", "score"])
def test_live_pinned_resident_qk(case, monkeypatch, tmp_path, record_property):
    cache = Path(os.environ["PLLM_BUMBLEBEE_PINNED_RESIDENT_QK_CACHE"])
    report = _qualify(case, monkeypatch, tmp_path, native=True, pinned=True, cache=cache)
    record_property("pinned_resident_qk", json.dumps(report, allow_nan=False))
