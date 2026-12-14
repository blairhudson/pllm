"""Generated and opt-in pinned score-only K/V/Q qualification."""

import asyncio
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import threading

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


def _run(prepared, case, monkeypatch, resources, *, native, pinned, approval=None):
    with ExitStack() as custody:
        return _run_owned(prepared, case, monkeypatch, resources, custody,
                          native=native, pinned=pinned, approval=approval)


def _run_owned(prepared, case, monkeypatch, resources, custody, *, native, pinned, approval):
    context_case = case in ("context", "late-context")
    resident._check_issued(prepared, context=context_case)
    if prepared.composition.refined_context != (approval is not None):
        raise ValueError("refined context requires its one-use approval")
    approval_quote = None
    if approval is not None:
        from examples.benchmarks.qwen_bumblebee_context_proof import _ContextApproval

        if native or pinned or prepared.verified_pins:
            raise ValueError("approved context execution is checkpoint-free reference only")
        if type(approval) is not _ContextApproval:
            raise ValueError("invalid refined context approval")
        approval_quote = approval.claim(prepared, resources)
        custody.callback(approval.retire)
    else:
        resident._check_issued(prepared, context=context_case, consume=True)

    resources.observe()
    join, x = prepared.composition, prepared.rows
    q, kv = join.projection, join.kv
    assert not context_case or not pinned
    context = approval.context if approval is not None else join.context_plan() if context_case else None
    projection_slots = join.exact_slots()
    slots = projection_slots + (context.exact_slots() if context_case else ())
    plan, session, request = q.plan, q.session.hex(), q.request.hex()
    _, products, inputs, steps = key._radix_kv_schedule(
        (prepared.keys[0], prepared.keys[-1]), (prepared.values[0], prepared.values[-1]),
    )
    q_products = q.bfv_products()
    assert tuple(p.projection.floor_operation() for p in (*products, *q_products)[::4]) == tuple(
        slot.operation_id for slot in projection_slots)
    assert all(a[1] is b[1] for a, b in zip(prepared.keys[-1], prepared.values[-1], strict=True))
    assert prepared.query_planes is prepared.keys[-1][-1][1]
    addresses = tuple((p.operation(), lane) for p in (*products, *q_products)
                      for lane in range(p.projection.heads * key.DIM))
    assert len(addresses) == len(set(addresses)) == 8704
    assert len(join.query.score_bounds) == 14 and all(len(head) == 5 for head in join.query.score_bounds)
    assert sum(int(np.prod(s.shape)) for s in projection_slots) == 2176
    assert int(np.prod(join.score_shape)) == 4480
    kv_wire = key._radix_k_wire_quote(products, steps, weight_frames=2)
    q_wire = _radix_q_wire_quote(q_products, join.operation())
    quote = resident.resource_quote(pinned=pinned)
    assert kv_wire + q_wire == quote["framed_bfv_bytes"]
    fault_projection = {"late-v": products[-1], "late-q": q_products[-1]}.get(case)
    fail_at = (None if fault_projection is None else
               (fault_projection.operation(), fault_projection.projection.heads * key.DIM - 1))
    cancelled_from = {"late-v": 9, "late-q": 10, "early-q": 9, "score": 11,
                      "context": len(slots), "late-context": len(slots) - 1}[case]
    success = case in ("score", "context")
    scored = success or case == "late-context"
    score_op = join.score_operation()
    context_triples = context.triples() if context_case else ()
    capacity = sum(s.bits for s in slots) + 1 + len(context_triples)

    class Inventory(LocalPreprocessingInventory):
        def cancel_setup(self):
            if not self._cancelled:
                super().cancel()

        def cancel(self):
            if not self._cancelled:
                remaining = slots[cancelled_from:]
                assert set(self._exact_masks) == {s.operation_id for s in remaining}
                assert set(self._triples) == (
                    {f"{s.operation_id}.carry.{i}" for s in remaining for i in range(1, s.bits)}
                    | ({score_op} if not scored else set())
                )
            super().cancel()

    dealer = shared_mpc.ReferenceDealer(session, opened_element_budget=sum(int(np.prod(s.shape)) for s in slots))
    admission = dealer.admit_exact_session(request, slots)
    inventories = []
    for role in (0, 1):
        inventory = Inventory(session, role, capacity=capacity)
        custody.callback(inventory.cancel_setup)
        inventories.append(inventory)
    for slot in slots:
        for inventory, mask in zip(inventories, dealer.exact_truncation_masks(
                slot.shape, slot.operation_id, bits=slot.bits), strict=True):
            inventory.add_exact_truncation(slot.operation_id, mask)
        for bit in range(1, slot.bits):
            op = f"{slot.operation_id}.carry.{bit}"
            for inventory, triple in zip(inventories, dealer.multiplication_triples(slot.shape, op), strict=True):
                inventory.add_triple(op, triple)
    for op, shape in ((score_op, join.score_shape), *context_triples):
        for inventory, triple in zip(inventories, dealer.multiplication_triples(shape, op), strict=True):
            inventory.add_triple(op, triple)
    for inventory in inventories:
        inventory.bind_exact_admission(admission)

    async def run():
        fingerprints = "a" * 64, "b" * 64
        scale_fingerprint = (approval.fingerprint if approval is not None else
                             join.context_fingerprint(context) if context_case else join.scale_fingerprint())
        commitment = SharedSessionCommitment(
            session, resident.PROFILE, plan.hex(), request,
            scale_fingerprint, fingerprints,
            2 * len(addresses) + capacity + len(kv.keys) + 1, schedule_digest=admission.schedule_digest,
        )
        a, b = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
        sockets = _LiftLoopback(a, b), _LiftLoopback(b, a)
        computes, owners = [], []
        try:
            for role, socket in enumerate(sockets):
                compute = SharedComputeParty(
                    shared_mpc.PartyRuntime(
                        session, role, burn_ledger=shared_mpc.PreprocessingBurnLedger(capacity=capacity)),
                    SharedPeerConnection(SharedSessionState(commitment, party=role), socket,
                                         max_payload_bytes=1 << 20, timeout_seconds=5,
                                         authenticated_peer_fingerprint=fingerprints[1 - role]),
                    inventories[role], max_opening_elements=int(np.prod(join.score_shape)), truncation="exact",
                )
                computes.append(compute)
                owners.append(handoff.NativeKeyCache(compute, kv.keys, composition=join, context=context,
                                                     context_approval=approval))
        except BaseException:
            for inventory in inventories:
                inventory.cancel_setup()
            await asyncio.gather(*(owner.retire() for owner in owners))
            await asyncio.gather(*(compute.peer.close() for compute in computes[len(owners):]))
            await asyncio.gather(*(socket.close() for socket in sockets if not socket.closed))
            raise
        lifts = _RadixNativeLifts(resources, (plan, q.session), addresses, fail_at) if native else None
        issued, refusals, appends, saved, pending = set(), [], [[], []], {}, {}
        stats = {"profile": resident.PROFILE, "plan_sha256": plan.hex(), "resource_quote": quote,
                 "composition_sha256": join.operation().hex()}
        if context_case:
            from examples.benchmarks.qwen_bumblebee_generated_context import resource_quote

            stats = {
                "status": ("generated native BFV/lift with reference exact MPC" if native else
                           "generated protected reference; BFV and centered lift stubbed"),
                "plan_sha256": plan.hex(), "composition_sha256": join.operation().hex(),
                "context_sha256": context.operation("context").split(".")[0],
                "resource_quote": approval_quote if approval is not None else resource_quote(context),
                **context.element_estimate(),
            }
        if case == "late-context":
            truncate = SharedComputeParty.truncate_exact

            async def fail_context_floor(self, value, operation_id, **kwargs):
                if operation_id == context.operation("context_floor"):
                    assert len(self.preprocessing._exact_masks) == 1
                    assert value.shape == (1, 14, 1, 64) and value.scale == (1 << 20) * context.value_scale
                    raise ValueError("injected terminal context floor refusal")
                return await truncate(self, value, operation_id, **kwargs)

            monkeypatch.setattr(SharedComputeParty, "truncate_exact", fail_context_floor)
        if pinned:
            stats.update(publisher_config_sha256=key.PUBLISHER_CONFIG_SHA256,
                         publisher_shard_sha256=key.PUBLISHER_SHARD_SHA256,
                         qk_source_sha256=resident.QK_SHA256, kv_source_sha256=resident.KV_SHA256)
        rng = np.random.default_rng(97)
        original_open = shared_mpc.reconstruct
        openings = []

        def terminal_open(left, right):
            assert success and not openings
            assert all(owner._retired for owner in owners) and all(s.closed for s in sockets)
            shape = (1, 14, 1, 64) if context_case else (1, 14, 1, 5)
            op = f'{context.operation("context_floor")}.result' if context_case else f"{score_op}.sum"
            assert all(t.shape == shape and t.tensor_id == op for t in (left, right))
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
                elif case == "late-context" and is_query:
                    assert str(exc) == "injected terminal context floor refusal"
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
            if not success:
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
        pairs = {"early-q": 4608, "late-v": 5120}.get(case, 8704)
        if lifts is None:
            assert issued == {(r, a) for a in addresses[:pairs] for r in (0, 1)}
        else:
            assert tuple(lifts.issued) == addresses[:pairs] and len(lifts.retired) == 2 * pairs and not lifts.pending
            assert lifts.cancelled_addresses == len(addresses) - pairs and lifts.inner_bytes == 1831 * pairs
            stats["inner_lift_bytes"] = lifts.inner_bytes
        rounds = sum(s.bits - 1 for s in slots[:cancelled_from]) + scored + len(context_triples)
        assert all(c.runtime.stats.multiplication_rounds == rounds for c in computes)
        stats.update(signed_floors=cancelled_from, lift_pairs_spent=pairs,
                     lift_addresses_cancelled=len(addresses) - pairs, terminal_openings=int(success))
        if context_case:
            stats["observed_reference_multiplication_rounds_per_role"] = rounds
            stats["observed_reference_mpc_uploaded_bytes_by_role"] = [
                c.runtime.stats.uploaded_bytes for c in computes]
        if not success:
            assert not openings
            raise _ExpectedRadixRefusal({**stats, "retained_kv_rows_per_role": min(cancelled_from // 2, 5),
                                       "floor_slots_cancelled": len(slots) - cancelled_from,
                                       "score_triple_cancelled": not scored})
        resources.begin_terminal()
        resources.observe()

        def codes(row, projection, weights, bias):
            return tuple(v // (1 << wide.RADIX_FLOOR_BITS) for v in wide._scalar_oracle(
                row, weights, bias, projection.codebook, projection.position if projection.rotate else 0,
                projection.target_scale,
            ))

        k_source, v_source, q_source = prepared.sources
        k_codes = [codes(row, projection, prepared.keys[0], k_source[1])
                   for row, projection in zip(x, kv.keys, strict=True)]
        q_codes = codes(x[-1], q, prepared.query_weights, q_source[1])
        expected = [[sum(q_codes[h * 64 + i] * k[h // 7 * 64 + i] for i in range(64))
                     for k in k_codes] for h in range(14)]
        scale = q.floor_scale * kv.keys[0].floor_scale
        if context_case:
            assert all(t.scale == context.value_scale for t in result)
            v_codes = [codes(row, projection, prepared.values[0], v_source[1])
                       for row, projection in zip(x, kv.values, strict=True)]
            resources.observe()
            actual = shared_mpc.reconstruct(*result).view("<i8")[0, :, 0]
            return {**stats, **_check_context(prepared, expected, v_codes, actual)}
        assert all(t.scale == scale for t in result)
        resources.observe()
        actual = shared_mpc.reconstruct(*result).view("<i8")[0, :, 0, :]
        np.testing.assert_array_equal(actual, expected)
        exact = _check_fp64_scores(x, (k_source, q_source), actual, 1 / scale)
        resources.observe()
        return {**stats, **exact}

    return asyncio.run(run())


def _check_context(prepared, scores, values, actual):
    join = prepared.composition
    score_scale = join.projection.floor_scale * join.kv.keys[0].floor_scale
    unit = 1 << 20
    expected = []
    for head, row in enumerate(scores):
        logits = [score * unit // (8 * score_scale) for score in row]
        exps = [unit + x + x**2 // (2 * unit) for x in logits]
        total = sum(exps)
        reciprocal = (unit + 2) // 5
        for _ in range(4):
            reciprocal = reciprocal * (2 * unit - total * reciprocal // unit) // unit
        probs = [exp * reciprocal // unit for exp in exps]
        assert abs(sum(probs) - unit) <= 586
        expected.append([
            sum(p * words[(head // 7) * 64 + lane] for p, words in zip(probs, values, strict=True)) // unit
            for lane in range(64)
        ])
    np.testing.assert_array_equal(actual, expected)
    assert np.all(actual[:7] > 0)
    assert np.all(actual[7:, ::2] < 0)
    assert np.all(actual[7:, 1::2] > 0)

    # FP64 reference uses original source matrices and exp-softmax, independent
    # of admitted weights, exact masks, quadratic exponent and Newton schedule.
    keys, values, query = prepared.sources

    def project(row, source):
        weights, bias = source
        return (weights.astype(np.float64) @ row.astype(np.float64) + bias).reshape(-1, 64)

    def rope(heads, position):
        angle = position / key.linear.QWEN_THETA ** (np.arange(32) / 32)
        lo, hi = np.split(heads, 2, axis=1)
        return np.concatenate((lo * np.cos(angle) - hi * np.sin(angle),
                               hi * np.cos(angle) + lo * np.sin(angle)), axis=1)

    q = rope(project(prepared.rows[-1], query), 4)
    k = np.stack([rope(project(row, keys), i).repeat(7, axis=0) for i, row in enumerate(prepared.rows)])
    v = np.stack([project(row, values).repeat(7, axis=0) for row in prepared.rows])
    logits = np.einsum("hd,thd->ht", q, k) / 8
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    ref = np.einsum("ht,thd->hd", exp / exp.sum(axis=1, keepdims=True), v)
    assert np.all(np.ptp(logits, axis=1) > 0) and np.all(np.ptp(v, axis=0) > 0)
    error = actual / join.kv.values[0].floor_scale - ref
    rms = np.sqrt(np.mean(ref**2))
    nrmse = float(np.sqrt(np.mean(error**2)) / rms)
    max_error = float(np.max(np.abs(error)) / rms)
    assert nrmse <= 0.01 and max_error <= 0.05
    return {"signed_context_codes": actual.size, "context_nrmse": nrmse, "context_max_error_over_rms": max_error}


@pytest.mark.parametrize("case", ["context", "late-context"])
def test_generated_resident_context(case, monkeypatch, tmp_path, admitted_darwin, record_property):
    record_property("generated_resident_context", json.dumps(
        _qualify_context(case, monkeypatch, tmp_path, native=False), allow_nan=False))


@pytest.mark.parametrize("case,rescued", [("context", False), ("late-context", False), ("context", True)])
def test_approved_generated_context(case, rescued, monkeypatch, tmp_path, admitted_darwin, record_property):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    if rescued:
        fixture = generated.fixture

        def scaled():
            rows, gamma, k, v, (qw, qb) = fixture()
            return rows, gamma, k, v, (np.float32(1.25) * qw, qb)

        monkeypatch.setattr(generated, "fixture", scaled)
    record_property("approved_generated_context", json.dumps(
        _qualify_context(case, monkeypatch, tmp_path, native=False, approved=True, rescued=rescued),
        allow_nan=False))


def test_approved_join_requires_monitored_source_and_exact_quote(monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    cache = tmp_path / "unused-cache"
    reads = []

    def reader(**kwargs):
        reads.append(kwargs)
        rows, gamma, k, (vw, vb), (qw, qb) = generated.fixture()
        assert kwargs["whole_file_pins"] == (key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256)
        assert kwargs["include_query"] and kwargs["include_value"]
        return rows, gamma, k, (qw, qb, vw, vb), {
            "verified_source_sha256": resident.QK_SHA256, "verified_kv_sha256": resident.KV_SHA256,
        }

    monkeypatch.setattr(key, "_read_bounded_checkpoint", reader)

    def prepare(resources):
        return resident._prepare_approved_join(
            lambda: resident._read_joined_source(cache), session=b"s" * 32, request=b"r" * 32,
            resources=resources, pinned=True,
        )

    with pytest.raises(ValueError, match="monitored resource policy"):
        key._controlled_report(tmp_path / "wrong-policy.json", generated.approval_policy(pinned=False), prepare)
    assert not reads

    def run(resources):
        prepared, approval = prepare(resources)
        assert prepared.verified_pins == (key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256,
                                          resident.QK_SHA256, resident.KV_SHA256)
        quote = approval.claim(prepared, resources)
        try:
            assert quote["source_backing_bytes"] == key.CHECKPOINT_BYTES
            assert quote["snapshot_overlap_bytes"] > 0 and quote["proof_work_bytes"] > 0
            assert quote["margin_bytes"] == (quote["subtotal_bytes"] + 3) // 4
            assert quote["launch_available_bytes"] < resources.policy.launch_available_bytes
        finally:
            approval.retire()
        raise ValueError("synthetic descriptor only")

    with pytest.raises(ValueError, match="synthetic descriptor only"):
        key._controlled_report(tmp_path / "synthetic.json", generated.approval_policy(pinned=True), run)
    assert len(reads) == 1 and not list(tmp_path.iterdir())


def test_approved_context_rejects_absent_swapped_downgraded_or_replayed_before_dealer(
        monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    def no_dealer(*args, **kwargs):
        pytest.fail("invalid approval reached the dealer")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", no_dealer)

    def run(resources):
        def prepare(request):
            return resident.prepare_approved_generated(session=b"s" * 32, request=request, resources=resources)

        prepared, approval = prepare(b"r" * 32)
        swapped, _ = prepare(b"t" * 32)
        downgraded = replace(prepared, composition=replace(prepared.composition, refined_context=False))
        transplanted = replace(prepared, composition=swapped.composition)
        for candidate, token, message in (
            (prepared, None, "one-use approval"),
            (swapped, approval, "another prepared owner"),
            (downgraded, approval, "execution identity"),
            (transplanted, approval, "execution identity"),
            (replace(prepared), approval, "not issued"),
        ):
            with pytest.raises(ValueError, match=message):
                _run(candidate, "context", monkeypatch, resources, native=False, pinned=False, approval=token)
        approval.claim(prepared, resources)
        with pytest.raises(ValueError, match="descriptor or lifecycle"):
            approval.check(prepared.composition, replace(approval.context))
        approval.retire()
        with pytest.raises(ValueError, match="already consumed"):
            _run(prepared, "context", monkeypatch, resources, native=False, pinned=False, approval=approval)
        raise ValueError("no issuance")

    with pytest.raises(ValueError, match="no issuance"):
        key._controlled_report(tmp_path / "invalid.json", generated.approval_policy(pinned=False), run)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["score", "context"])
def test_approved_context_mode_cannot_be_downgraded_without_token(case, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    def no_dealer(*args, **kwargs):
        pytest.fail("downgraded request reached dealer")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", no_dealer)

    def run(resources):
        prepared, _ = resident.prepare_approved_generated(
            session=b"s" * 32, request=b"r" * 32, resources=resources,
        )
        downgraded = replace(prepared, composition=replace(
            prepared.composition, refined_context=False, generated_context=case == "context",
        ))
        object.__setattr__(downgraded, "_execution_identity", downgraded.composition.execution_identity())
        _run(downgraded, case, monkeypatch, resources, native=False, pinned=False)

    with pytest.raises(ValueError, match="not issued"):
        key._controlled_report(tmp_path / "downgraded.json", generated.approval_policy(pinned=False), run)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["score", "context"])
def test_only_issued_prepared_instance_reaches_provisioning(case, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    original = None
    reached = []

    def stop_at_dealer(*args, **kwargs):
        reached.append(True)
        raise ValueError("injected dealer fault")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", stop_at_dealer)

    def run(resources):
        nonlocal original
        original = resident.prepare_generated(
            *generated.fixture(), session=b"s" * 32, request=b"r" * 32, context=case == "context",
        )
        candidate = replace(original)
        assert candidate is not original and candidate.composition is original.composition
        with pytest.raises(ValueError, match="not issued"):
            _run(candidate, case, monkeypatch, resources, native=False, pinned=False)
        assert not reached
        try:
            _run(original, case, monkeypatch, resources, native=False, pinned=False)
        finally:
            with pytest.raises(ValueError, match="not issued"):
                _run(original, case, monkeypatch, resources, native=False, pinned=False)

    with pytest.raises(ValueError, match="injected dealer fault"):
        key._controlled_report(tmp_path / "instance.json", generated.approval_policy(pinned=False), run)
    assert reached == [True] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["second-role", "first-mask-role-1", "late-veto", "oracle-veto"])
def test_approved_context_unwinds_without_open_or_publication(fault, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    output = tmp_path / "approved.json"
    snapshot = host_swap.host_snapshot()
    baseline = snapshot.copy()
    seen = []
    create = handoff.NativeKeyCache.__init__
    original_retire = handoff.NativeKeyCache.retire
    original_begin = key.ExecutionResourceScope.begin_terminal
    scalar_oracle = wide._scalar_oracle
    add_mask = LocalPreprocessingInventory.add_exact_truncation
    retired = []
    inventories = []
    scope = None
    vetoes = {"late-veto", "oracle-veto"}

    def inject_mask(self, operation, mask):
        if fault == "first-mask-role-1":
            inventories.append(self)
            if self.party == 1:
                assert inventories[0].remaining == 1 and self.remaining == 0
                raise ValueError("injected approved-context first mask refusal")
        return add_mask(self, operation, mask)

    def inject_setup(self, compute, *args, **kwargs):
        seen.append(compute)
        if fault == "second-role" and compute.runtime.party == 1:
            raise ValueError("injected approved-context role setup refusal")
        create(self, compute, *args, **kwargs)

    async def retire(self):
        await original_retire(self)
        retired.append(self._compute.runtime.party)

    def inject_terminal(resources, error=None, **kwargs):
        if fault == "late-veto" and error is None and resources.terminal_deadline is None:
            assert sorted(retired) == [0, 1]
            snapshot["swap_used_bytes"] += snapshot["page_bytes"]
        return original_begin(resources, error, **kwargs)

    def inject_oracle(*args, **kwargs):
        result = scalar_oracle(*args, **kwargs)
        if fault == "oracle-veto" and len(retired) == 2:
            snapshot["swap_used_bytes"] += snapshot["page_bytes"]
        return result

    def observe_host():
        # Force the oracle fault to reach the foreground gate; a background
        # sample must not make a missing terminal observation look sufficient.
        if fault == "oracle-veto" and threading.current_thread() is not threading.main_thread():
            return baseline.copy()
        return snapshot.copy()

    def not_opened(*args, **kwargs):
        pytest.fail("approved context opened despite refusal")

    monkeypatch.setattr(handoff.NativeKeyCache, "__init__", inject_setup)
    monkeypatch.setattr(handoff.NativeKeyCache, "retire", retire)
    monkeypatch.setattr(key.ExecutionResourceScope, "begin_terminal", inject_terminal)
    monkeypatch.setattr(wide, "_scalar_oracle", inject_oracle)
    monkeypatch.setattr(LocalPreprocessingInventory, "add_exact_truncation", inject_mask)
    monkeypatch.setattr(shared_mpc, "reconstruct", not_opened)
    monkeypatch.setattr(host_swap, "host_snapshot", observe_host)

    def run(resources):
        nonlocal scope
        scope = resources
        prepared, approval = resident.prepare_approved_generated(
            session=b"s" * 32, request=b"r" * 32, resources=resources,
        )
        try:
            return _run(prepared, "context", monkeypatch, resources, native=False, pinned=False, approval=approval)
        finally:
            with pytest.raises(ValueError, match="already claimed"):
                approval.claim(prepared, resources)

    error = ResourcePolicyViolation if fault in vetoes else ValueError
    message = None if fault in vetoes else "injected approved-context"
    with pytest.raises(error, match=message):
        key._controlled_report(output, generated.approval_policy(pinned=False), run)
    if fault == "first-mask-role-1":
        assert not seen and not retired and [inv.party for inv in inventories] == [0, 1]
    else:
        assert sorted(retired) == ([0] if fault == "second-role" else [0, 1])
        assert len(seen) == 2
        inventories = [c.preprocessing for c in seen]
    assert all(inv._cancelled and inv.remaining == 0 for inv in inventories)
    assert all(c.peer.socket.closed for c in seen)
    assert all(bool(c.runtime._burn_ledger._burned) == (fault in vetoes) for c in seen)
    if fault in vetoes:
        assert scope.first_failure["message"] == "resource policy swap growth violated"
    assert scope.monitor_exited and not scope.thread.is_alive()
    assert not output.exists() and not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", [None, "pre-read", "pins", "range", "quote", "terminal", "cleanup"])
def test_pinned_context_cpu_admission_control(fault, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_context_admission as admission
    from examples.benchmarks import qwen_bumblebee_generated_context as generated
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    cache, output = tmp_path / "unopened-cache", tmp_path / "admission.json"
    snapshot = host_swap.host_snapshot()
    reads = []
    quote = admission._check_quote
    finish = key.ExecutionResourceScope._finish
    rmtree = admission.shutil.rmtree

    def banned(*args, **kwargs):
        pytest.fail("CPU admission reached execution")

    def read(root):
        assert root == cache and not reads and not output.exists()
        reads.append(root)
        rows, gamma, *sources = generated.fixture()
        if fault == "range":
            sources[-1][0][:, 0] *= 128
        return rows, gamma, sources, admission.PINS if fault != "pins" else admission.PINS[::-1]

    def check(exact, ceiling):
        if fault == "quote" and exact is not ceiling:
            exact = {**exact, "margin_bytes": exact["margin_bytes"] - 1}
        quote(exact, ceiling)

    def terminal(scope, **kwargs):
        if fault == "terminal":
            assert not output.exists()
            snapshot["swap_used_bytes"] += snapshot["page_bytes"]
        return finish(scope, **kwargs)

    def cleanup(path, *args, **kwargs):
        if fault == "cleanup" and Path(path).name.startswith(".admission.json-"):
            assert output.is_file()
            raise OSError("injected staging cleanup refusal")
        return rmtree(path, *args, **kwargs)

    if fault == "pre-read":
        target = admission.LAUNCH_BYTES - 1
        snapshot["available_estimate_bytes"] = target - target % snapshot["page_bytes"]
        snapshot["free_bytes"] = 0
        snapshot["free_count_including_speculative"] = snapshot["speculative_count"] = 0
        snapshot["inactive_count"] = snapshot["available_estimate_bytes"] // snapshot["page_bytes"]
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())
    monkeypatch.setattr(resident, "_read_joined_source", read)
    monkeypatch.setattr(admission, "_check_quote", check)
    monkeypatch.setattr(key.ExecutionResourceScope, "_finish", terminal)
    monkeypatch.setattr(admission.shutil, "rmtree", cleanup)
    monkeypatch.setattr(shared_mpc, "ReferenceDealer", banned)
    monkeypatch.setattr(shared_mpc, "reconstruct", banned)
    monkeypatch.setattr(LocalPreprocessingInventory, "__init__", banned)
    monkeypatch.setattr(handoff.NativeKeyCache, "__init__", banned)
    if fault:
        expected = {
            "pre-read": (ResourcePolicyViolation, "launch"),
            "pins": (ValueError, "four pins"),
            "range": (ValueError, "bound|range"),
            "quote": (ValueError, "reviewed costs"),
            "terminal": (ResourcePolicyViolation, "swap growth"),
            "cleanup": (OSError, "staging cleanup refusal"),
        }
        error, message = expected[fault]
        with pytest.raises(error, match=message):
            admission._stage_report(cache, output)
        assert output.exists() == (fault == "cleanup")
    else:
        admission._stage_report(cache, output)
        report = json.loads(output.read_text())
        assert report["complete"] and report["approval_retired"] and report["replay_refused"]
        assert len(report["context_sha256"]) == 64
        assert report["pre_read_quote"]["launch_available_bytes"] == admission.LAUNCH_BYTES
        assert report["exact_quote"]["source_backing_bytes"] == key.CHECKPOINT_BYTES
        assert list(tmp_path.iterdir()) == [output]
    assert reads == ([] if fault == "pre-read" else [cache])


@pytest.mark.parametrize("cleanup_fails", [False, True, "uncertain"])
def test_pinned_context_cpu_timeout_retires_only_owned_staging(
        cleanup_fails, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_context_admission as admission

    owned = []
    children = []
    prior = tmp_path / "accepted/admission.json"
    launch = admission.ExecutionResourceScope.launch

    def track_child(resources, *args, **kwargs):
        child = launch(resources, *args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(admission.ExecutionResourceScope, "launch", track_child)
    if cleanup_fails == "uncertain":
        from pllm.runtime import benchmark_resources

        assert benchmark_resources._CONTROLLED_ENTRY is None
        monkeypatch.setattr(benchmark_resources, "_CONTROLLED_ENTRY", None)

        def refuse_retirement(*args, **kwargs):
            raise benchmark_resources.ResourcePolicyViolation("injected writer retirement uncertainty")

        monkeypatch.setattr(admission.ExecutionResourceScope, "_retire", refuse_retirement)

    def worker(report, resources):
        owned.append(report.parent)
        report.write_text("private incomplete result")
        (report.parent / ".admission.json-unfinished").mkdir()
        # An unrelated writer committed while our worker was running.
        prior.parent.mkdir()
        prior.write_bytes(b"prior report")
        admission.run_timed(resources, [sys.executable, "-I", "-S", "-c",
            "import signal, sys; signal.signal(signal.SIGTERM, signal.SIG_IGN); sys.stdin.read(); signal.pause()"],
            timeout=0.5)

    if cleanup_fails == "uncertain":
        def forbidden_cleanup(*args, **kwargs):
            pytest.fail("rmtree called without verified writer retirement")

        monkeypatch.setattr(admission.shutil, "rmtree", forbidden_cleanup)
        with pytest.raises(RuntimeError, match="writer retirement uncertain; retained staging:") as error:
            admission.publish(tmp_path, worker)
        assert str(owned[0]) in str(error.value)
        assert isinstance(error.value.__context__, subprocess.TimeoutExpired)
        assert (owned[0] / "admission.json").read_text() == "private incomplete result"
    elif cleanup_fails:
        def refuse(path):
            assert Path(path) == owned[0]
            raise OSError("injected persistent cleanup failure")

        monkeypatch.setattr(admission.shutil, "rmtree", refuse)
        with pytest.raises(RuntimeError, match="staging cleanup failed") as error:
            admission.publish(tmp_path, worker)
        assert isinstance(error.value.__cause__.__context__, subprocess.TimeoutExpired)
        assert owned[0].is_dir()
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            admission.publish(tmp_path, worker)
        assert not owned[0].exists()
    child, = children
    assert child.returncode == -signal.SIGKILL
    with pytest.raises(ChildProcessError):
        os.waitpid(child.pid, os.WNOHANG)
    assert prior.read_bytes() == b"prior report"
    assert list(prior.parent.iterdir()) == [prior]


def test_pinned_context_cpu_publication_does_not_replace_late_destination(tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_context_admission as admission

    accepted = tmp_path / "accepted"
    inodes = []

    def worker(report, resources):
        report.write_text("{}")
        accepted.mkdir()
        inodes.append(accepted.stat().st_ino)

    with pytest.raises(FileExistsError):
        admission.publish(tmp_path, worker)
    assert accepted.stat().st_ino == inodes[0]
    assert list(tmp_path.iterdir()) == [accepted] and not list(accepted.iterdir())


@pytest.mark.parametrize("fault", [None, "descendant", "combined", "late-rss", "late-swap", "late-pressure",
                                   "missing-rss", "cleanup"])
def test_pinned_context_cpu_packet_resources(fault, monkeypatch, tmp_path, admitted_darwin):
    from types import SimpleNamespace
    import psutil
    from examples.benchmarks import qwen_bumblebee_context_admission as admission
    from pllm.runtime import benchmark_resources, host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    snapshot = host_swap.host_snapshot()
    memory_info = psutil.Process.memory_info
    controller = os.getpid()
    sampled = set()
    terminal = False
    ack = tmp_path / "descendant-sampled"

    if fault == "missing-rss":
        # Uncertain discovery intentionally quarantines the process-wide scope.
        # Isolate that test-only state so later independent cases can run.
        assert benchmark_resources._CONTROLLED_ENTRY is None
        monkeypatch.setattr(benchmark_resources, "_CONTROLLED_ENTRY", None)

    def rss(process):
        sampled.add(process.pid)
        if fault == "missing-rss" and process.pid != controller:
            raise psutil.AccessDenied(process.pid)
        if fault == "combined":
            return SimpleNamespace(rss=5 << 30)
        if fault == "descendant":
            return SimpleNamespace(rss=1 << 30)
        if terminal and fault == "late-rss":
            return SimpleNamespace(rss=(8 << 30) + 1)
        if terminal and fault is None:
            return SimpleNamespace(rss=4 << 30)
        return memory_info(process)

    observe = admission.ExecutionResourceScope.observe

    def sample(resources, **kwargs):
        result = observe(resources, **kwargs)
        if fault == "descendant" and resources.peak_rss == 3 << 30:
            ack.touch()
        return result

    final_peak = admission._final_peak

    def sample_final(resources):
        nonlocal terminal
        terminal = True
        if fault == "late-swap":
            snapshot["swap_used_bytes"] += snapshot["page_bytes"]
        return final_peak(resources)

    success_handoff = admission.ExecutionResourceScope._success_handoff

    def settle(resources):
        success_handoff(resources)
        if fault == "late-pressure":
            assert not (tmp_path / "accepted").exists()
            snapshot["pressure"] = "critical"

    monkeypatch.setattr(psutil.Process, "memory_info", rss)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())
    monkeypatch.setattr(admission.ExecutionResourceScope, "observe", sample)
    monkeypatch.setattr(admission.ExecutionResourceScope, "_success_handoff", settle)
    monkeypatch.setattr(admission, "_final_peak", sample_final)

    def worker(report, resources):
        code = "import pathlib, sys; sys.stdin.read(); pathlib.Path(sys.argv[1]).write_text('{}')"
        if fault == "descendant":
            code += """
import subprocess, time
child = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import signal; signal.pause()"])
try:
    while not pathlib.Path(sys.argv[2]).exists():
        time.sleep(0.01)
finally:
    child.terminate()
    child.wait()
"""
        admission.run_timed(resources, [sys.executable, "-I", "-S", "-c", code, str(report), str(ack)],
                            timeout=5)
        if fault == "cleanup":
            raise OSError("injected worker staging cleanup failure")

    if fault in (None, "descendant"):
        admission.publish(tmp_path, worker)
        report = json.loads((tmp_path / "accepted/admission.json").read_text())
        assert report["packet_sampled_peak_aggregate_rss_bytes"] == (3 if fault == "descendant" else 4) << 30
    else:
        match = {"combined": "launch failed", "late-rss": "aggregate", "late-swap": "swap growth",
                 "late-pressure": "memory pressure refusal", "missing-rss": "writer retirement uncertain",
                 "cleanup": "staging cleanup failure"}[fault]
        error_type = {"cleanup": OSError, "missing-rss": RuntimeError}.get(fault, ResourcePolicyViolation)
        with pytest.raises(error_type, match=match) as error:
            admission.publish(tmp_path, worker)
        if fault == "combined":
            assert "aggregate" in str(error.value.__cause__)
        if fault == "late-swap":
            assert "swap growth" in str(error.value.__cause__)
        if fault == "missing-rss":
            child, = sampled - {controller}
            with pytest.raises(ChildProcessError):
                os.waitpid(child, os.WNOHANG)
            stage, = tmp_path.iterdir()
            assert stage.name.startswith(".private.") and str(stage) in str(error.value)
        else:
            assert not list(tmp_path.iterdir())
    assert controller in sampled and len(sampled) == (3 if fault == "descendant" else 2)
    assert terminal == (fault in (None, "descendant", "late-rss", "late-swap", "late-pressure"))


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_RESIDENT_CONTEXT") != "1",
                    reason="opt-in generated native BFV/lift to causal context")
@pytest.mark.parametrize("case", ["late-context", "context"])
def test_live_generated_resident_context(case, monkeypatch, tmp_path, record_property):
    record_property("generated_resident_native_context", json.dumps(
        _qualify_context(case, monkeypatch, tmp_path, native=True), allow_nan=False))


def _qualify_context(case, monkeypatch, tmp_path, *, native, approved=False, rescued=False):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    output = tmp_path / "bumblebee-context.json"
    reserve = generated.CONTEXT_RESERVE_BYTES
    policy = (generated.approval_policy(pinned=False) if approved else
              key._priced_policy(generated.CONTEXT_LAUNCH_BYTES - reserve, reserve))

    def run(resources):
        session, request = (os.urandom(32), os.urandom(32)) if native else (b"s" * 32, b"r" * 32)
        if approved:
            prepared, approval = resident.prepare_approved_generated(
                session=session, request=request, resources=resources,
            )
            if rescued:
                assert (max(map(max, approval.context.score_bounds)) <= 4 * approval.context.score_scale
                        < max(map(max, prepared.composition.query.score_bounds)))
            return _run(prepared, case, monkeypatch, resources, native=native, pinned=False, approval=approval)
        inputs = generated.fixture()
        resources.observe()
        prepared = resident.prepare_generated(*inputs, session=session, request=request, context=True)
        quote = generated.resource_quote(prepared.composition.context_plan())
        resources.observe()
        assert quote["launch_available_bytes"] == policy.launch_available_bytes
        assert quote["reserve_bytes"] == policy.ongoing_available_bytes
        del inputs
        return _run(prepared, case, monkeypatch, resources, native=native, pinned=False)

    if case == "late-context":
        report = _qualify_radix_refusal(policy, run)
        assert report["retained_kv_rows_per_role"] == 5
        assert report["terminal_openings"] == 0 and report["floor_slots_cancelled"] == 1
        assert not output.exists() and not list(tmp_path.glob(f".{output.name}-*"))
    else:
        key._controlled_report(output, policy, run)
        report = json.loads(output.read_text())
        assert report["complete"] and report["terminal_openings"] == 1
        assert report["signed_context_codes"] == 896
    assert report["estimated_beaver_elements"] == 4732
    assert report["estimated_exact_mask_elements"] == 1218
    assert report["estimated_carry_elements"] == 23772
    if native:
        assert len(report["kv_noise_bits"]) == 40 and len(report["q_noise_bits"]) == 16
        assert report["framed_bfv_bytes"] == 38_563_680
        assert report["inner_lift_bytes"] == 15_937_024
    return report


@pytest.mark.parametrize("case", ["context", "late-context"])
def test_generated_context_preparation_swap_veto(case, monkeypatch, tmp_path, admitted_darwin):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    snapshot = host_swap.host_snapshot()
    scope = None
    start = key.ExecutionResourceScope.start
    fixture = generated.fixture
    prepare = resident.prepare_generated

    def capture(resources):
        nonlocal scope
        assert scope is None
        scope = resources
        start(resources)

    def checked_fixture():
        assert scope is not None and scope.monitor_started and scope.thread.is_alive()
        assert scope.policy.launch_available_bytes == generated.CONTEXT_LAUNCH_BYTES
        assert scope.policy.ongoing_available_bytes == generated.CONTEXT_RESERVE_BYTES
        return fixture()

    def grow_swap_after_quantization(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        snapshot["swap_used_bytes"] += snapshot["page_bytes"]
        return prepared

    def forbidden(*args, **kwargs):
        pytest.fail("preparation veto reached projection or correlation issuance")

    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())
    monkeypatch.setattr(key.ExecutionResourceScope, "start", capture)
    monkeypatch.setattr(generated, "fixture", checked_fixture)
    monkeypatch.setattr(resident, "prepare_generated", grow_swap_after_quantization)
    monkeypatch.setattr(key, "_run_projection", forbidden)
    monkeypatch.setattr(shared_mpc, "ReferenceDealer", forbidden)
    with pytest.raises(ResourcePolicyViolation):
        _qualify_context(case, monkeypatch, tmp_path, native=True)
    assert scope.first_failure["message"] == "resource policy swap growth violated"
    assert scope.monitor_exited and not scope.thread.is_alive()
    assert not list(tmp_path.iterdir())


def test_dense_resident_context_refuses_before_reference_material(monkeypatch):
    def no_material(*args, **kwargs):
        pytest.fail("unadmitted context reached material issuance")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", no_material)
    with pytest.raises(ValueError, match="public logit bound"):
        resident.prepare_generated(*_fixture(), session=b"s" * 32, request=b"r" * 32, context=True)
    with pytest.raises(ValueError, match="generated-only admission"):
        _prepare().composition.context_plan()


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
