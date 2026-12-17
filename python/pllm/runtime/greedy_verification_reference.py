"""Client-local greedy draft verification with exact KV rollback.

Research controllers only. Attempts stay consumed when state rolls back.
The batched controller uses a checked continuation and charges every client head.
"""

from __future__ import annotations

import numpy as np


def _truncate_response_prefix(runtime, kept, owner):
    """Erase rejected clear research KV without refunding any attempted work."""
    import hashlib
    from .transformer_client import _snapshot_state_basis
    basis = runtime._snapshot_basis
    if (basis is None or not basis.valid() or basis.position != runtime.position
            or basis.owner_response_id != owner or not 1 <= kept <= runtime.position):
        raise ValueError("batched response ownership changed during verification")
    for cache in runtime.caches:
        cache.key[kept:cache.length].fill(0)
        cache.value[kept:cache.length].fill(0)
        cache.length = kept
    runtime.position = kept
    execution = hashlib.sha256(b"pllm.research.greedy-prefix.v1\0"
        + basis.execution_digest.encode() + kept.to_bytes(8, "big")).hexdigest()
    runtime._snapshot_basis = _snapshot_state_basis(
        "incremental", kept, basis.source_binding_digest, basis.native_phase_digest,
        execution, owner, basis.prefill_extent,
        verification_failure_bits=basis.verification_failure_bits,
        verification_lineage=basis.verification_lineage,
        verification_inventory_digest=basis.verification_inventory_digest,
    )


def _check_geometry(outputs, width, *, minimum_width):
    if (type(outputs) is not int or not 1 <= outputs <= 32
            or type(width) is not int or not minimum_width <= width <= 16):
        raise ValueError(f"greedy verification requires 1..32 outputs and {minimum_width}..16 draft width")


def prepared_greedy_demand(compiled, prompt_rows, *, outputs, width):
    """Per-stage one-use demand, including the worst case of every draft rejected."""
    _check_geometry(outputs, width, minimum_width=0)
    if type(prompt_rows) is not int or not 1 <= prompt_rows <= 256:
        raise ValueError("prepared greedy verification requires 1..256 prompt rows")
    decode_rows = sum(1 + min(width, remaining - 1) for remaining in range(1, outputs))
    return compiled.prepared_stage_rows(prompt_rows, decode_rows)


def verify_protected_greedy(compiled, contract, remote, prompt, propose=None, *,
                            backend, outputs, width):
    """Run an exclusive, offline-prepared greedy experiment; width zero is serial.

    Each remote batch must pass the existing bound Freivalds verifier. Output is
    buffered until the response completes and the one-use lease has retired.
    The caller owns provider-session cleanup; this is not an SDK serving route.
    """
    import hashlib
    import time
    from .transformer_client import PreparedInventoryLease, PreparedRemoteLinear

    if backend != "prepared":
        raise ValueError("backend lacks verified batched decode and response-local rollback; "
                         "GKM fixed decode windows require their native final barrier")
    if type(remote) is not PreparedRemoteLinear or type(remote.inventory) is not PreparedInventoryLease:
        raise ValueError("protected greedy verification requires a prepared target and owned lease")
    lease = remote.inventory
    runtime = None
    try:
        if (not lease._owner.demand or lease._closed or lease._offsets
                or remote.verification_component != "pllm/freivalds-verify/v1"):
            raise ValueError("protected greedy verification requires a fresh verified demand lease")
        if type(prompt) is not list or not 1 <= len(prompt) <= 256:
            raise ValueError("verification requires a nonempty bounded integer prompt")
        demand = prepared_greedy_demand(compiled, len(prompt), outputs=outputs, width=width)
        if {key: row.request.rows for key, row in lease.stages.items()} != demand:
            raise ValueError("lease does not match worst-case protected greedy demand")
        if width and outputs > 2 and not callable(propose):
            raise ValueError("speculative verification requires a drafter")
        runtime = compiled.runtime(remote)
        if not runtime._verification_bits:
            raise ValueError("protected greedy verification requires a bound independent verifier")

        logit_digest = hashlib.sha256()
        draft_calls = 0
        draft_seconds = 0.0

        def draft(history, cap):
            nonlocal draft_calls, draft_seconds
            draft_calls += 1
            start = time.perf_counter()
            try:
                return propose(history, cap)
            finally:
                draft_seconds += time.perf_counter() - start

        result = _verify_batched_greedy(
            runtime, contract, prompt, draft, outputs=outputs, width=width,
            on_output=lambda scores: logit_digest.update(scores.tobytes()),
        )
        kv_digest = hashlib.sha256()
        for cache in runtime.caches:
            for values in (cache.key, cache.value):
                if np.any(values[cache.length:result["maximum_queried_position"]]):
                    raise AssertionError("rejected KV was not erased")
                kv_digest.update(values[:cache.length].tobytes())
        result.update(logits_digest=logit_digest.hexdigest(), kv_digest=kv_digest.hexdigest(),
                      draft_calls=draft_calls, draft_seconds=draft_seconds)
    finally:
        try:
            if runtime is not None:
                runtime.reset()
        finally:
            lease.close()
    if not lease.retired:
        raise ValueError("prepared greedy lease failed to retire")
    return result


def verify_batched_greedy(runtime, contract, prompt, propose, *, outputs, width,
                          on_output=None):
    """Bounded clear-kernel screen for exact blocks under canonical prefix_f32.

    This research controller owns response-only KV, erases rejected rows and
    charges every target row. It neither reserves provider inventory nor enables
    speculative SDK serving. A live protocol must separately price/admit its
    worst-case attempt budget and provide a real, independently costed drafter.
    """
    from .semantic_executor import SemanticDecoderRuntime

    _check_geometry(outputs, width, minimum_width=1)
    if (type(runtime) is not SemanticDecoderRuntime or runtime._verification_bits
            or hasattr(runtime.remote, "inventory")):
        raise ValueError("batched research verification requires canonical clear full-KV execution")
    return _verify_batched_greedy(runtime, contract, prompt, propose, outputs=outputs,
                                  width=width, on_output=on_output)


def _verify_batched_greedy(runtime, contract, prompt, propose, *, outputs, width, on_output):
    import hashlib
    import secrets

    if (runtime._causal_reduction != "prefix_f32" or runtime.nonlinear_evaluator is not None
            or runtime._retained is not None or runtime._tiered is not None
            or runtime.position or runtime._continuation_failed):
        raise ValueError("batched verification requires fresh canonical full-KV execution")
    if (type(prompt) is not list or not 1 <= len(prompt) <= 256
            or any(type(token) is not int or not 0 <= token < runtime.cfg["vocab_size"]
                   for token in prompt)):
        raise ValueError("verification requires a nonempty bounded integer prompt")
    runtime.install_continuation(contract)
    document = contract.to_dict()
    heads = [op for op in document["graph"]["operations"] if op["operator"] == "output_head"]
    if len(heads) != 1 or len(heads[0]["inputs"]) != 1 or "_local" in runtime.__dict__:
        raise ValueError("research blocks require one ordinary client-owned head")
    head = heads[0]
    last = next(op for op in document["graph"]["operations"] if op["id"] == head["inputs"][0])
    stage_id = runtime._stages[f"prefill:{head['id']}"]
    stage = runtime.bundle.stages[stage_id]
    if (last["operator"] != "last_token" or stage.client_weight is None
            or head["attributes"].get("output_dtype") not in {None, "model_native"}):
        raise ValueError("research blocks require an ordinary final-row client head")

    def target_block(block):
        # The ordinary continuation graph exposes only the final head row. This
        # client-local observer evaluates the same committed local
        # head on earlier hidden rows; no native/provider tensor schedule is
        # silently changed. Price those extra heads and their allocation here.
        extra_bytes = 4 * len(block) * (3 * stage.out_features + stage.in_features)
        if extra_bytes > 32 << 20:
            raise ValueError("research block head workspace exceeds 32 MiB")
        local = runtime._local
        earlier = []

        def observe(operation, values, state_kinds, pending_keys):
            if operation["id"] == last["id"]:
                hidden = np.asarray(values[operation["inputs"][0]])
                if hidden.shape != (len(block), stage.in_features) or hidden.dtype != np.float32:
                    raise ValueError("research block hidden geometry mismatch")
                if len(block) > 1:
                    earlier.append(runtime.bundle.local_linear(stage_id, hidden[:-1]))
            return local(operation, values, state_kinds, pending_keys)

        runtime._local = observe
        try:
            final = runtime.continue_ids(block, memory_bytes=(2 << 30) - extra_bytes)
            return np.concatenate([*earlier, final], axis=0) if earlier else final
        finally:
            runtime.__dict__.pop("_local", None)
    if outputs > 1:
        contract.admit(len(prompt), outputs - 1)
    owner = secrets.token_hex(16)
    generated = []
    offered = accepted_total = wasted = target_rows = windows = batches = 0

    def emit(token, scores):
        generated.append(token)
        if on_output is not None:
            on_output(scores.copy())

    try:
        history, logits, _ = runtime.prepare_ids(prompt)
        if logits.shape != (runtime.cfg["vocab_size"],) or not np.all(np.isfinite(logits)):
            raise ValueError("target prefill did not return finite logits")
        history = list(history)
        if width and outputs > 1:
            runtime.restore_for_response(runtime.snapshot_for_response(owner), owner)
        maximum_queried_position = runtime.position
        # Prefill already determines the first output; no target decode needed.
        first = int(np.argmax(logits))
        emit(first, logits)
        history.append(first)
        pending = first
        while len(generated) < outputs:
            remaining = outputs - len(generated)
            cap = min(width, remaining - 1)
            proposals = propose(list(history), cap) if cap else []
            if cap and (
                type(proposals) is not list
                or not 1 <= len(proposals) <= cap
                or any(type(token) is not int or not 0 <= token < runtime.cfg["vocab_size"]
                       for token in proposals)
            ):
                raise ValueError("draft must return a bounded nonempty token vector")
            start = runtime.position
            block = [pending, *proposals]
            if width:
                scores = target_block(block)
            else:
                scores = runtime.decode_step(pending, runtime.caches)[0][None, :]
            if (scores.shape != (len(block), runtime.cfg["vocab_size"])
                    or not np.all(np.isfinite(scores))):
                raise ValueError("batched target did not return finite logits for every row")
            batches += 1
            target_rows += len(block)
            maximum_queried_position = max(maximum_queried_position, runtime.position)
            accepted = 0
            for index, token in enumerate(proposals):
                if token != int(np.argmax(scores[index])):
                    break
                accepted += 1
            correction = int(np.argmax(scores[accepted]))
            kept = start + 1 + accepted
            # Causal prefix_f32 proves later proposal rows cannot alter earlier
            # rows. Keep this cut response-owned; never qualify it for a fresh
            # prefill cache. Material/callback attempt counters are not rewound.
            if kept < runtime.position:
                _truncate_response_prefix(runtime, kept, owner)
            for index in range(accepted):
                emit(proposals[index], scores[index])
            emit(correction, scores[accepted])
            windows += bool(proposals)
            offered += len(proposals)
            accepted_total += accepted
            wasted += len(proposals) - accepted
            history.extend(proposals[:accepted] + [correction])
            pending = correction
        if runtime.position != len(prompt) + outputs - 1:
            raise AssertionError("verification retained rejected or final-unconsumed KV")
        return {
            "tokens": generated, "draft_offered": offered, "draft_accepted": accepted_total,
            "rejected_target_rows": wasted, "target_decode_rows": target_rows,
            "verification_windows": windows, "target_batches": batches,
            "retained_position": runtime.position,
            "maximum_queried_position": maximum_queried_position,
            "extra_client_head_rows": target_rows - batches,
            "execution_contract": hashlib.sha256(
                b"pllm.research.batched-greedy.v1\0" + contract.canonical_bytes()
                + width.to_bytes(1, "big")
            ).hexdigest(),
        }
    except BaseException:
        runtime.reset()
        runtime._continuation_failed = True
        raise


def verify_greedy(runtime, prompt: list[int], propose, *, outputs: int, width: int) -> dict:
    if (
        type(outputs) is not int
        or not 1 <= outputs <= 32
        or type(width) is not int
        or not 1 <= width <= 8
    ):
        raise ValueError("bounded greedy verification requires 1..32 outputs and 1..8 draft width")
    if (
        not isinstance(prompt, list)
        or not 1 <= len(prompt) <= 256
        or any(type(token) is not int or token < 0 for token in prompt)
    ):
        raise ValueError("verification requires a nonempty bounded integer prompt")
    history, logits, _ = runtime.prepare_ids(prompt)
    history = list(history)
    generated = []
    pending = None
    offered = accepted_total = wasted = target_rows = windows = 0
    while len(generated) < outputs:
        if pending is not None:
            logits = runtime.forward_ids([pending])[-1]
            history.append(pending)
            target_rows += 1
            pending = None
        remaining = outputs - len(generated)
        if remaining == 1:
            generated.append(int(np.argmax(logits)))
            break
        proposals = propose(history, min(width, remaining - 1))
        if (
            not isinstance(proposals, list)
            or not 1 <= len(proposals) <= min(width, remaining - 1)
            or any(type(token) is not int or token < 0 for token in proposals)
        ):
            raise ValueError("draft must return a bounded nonempty token vector")
        windows += 1
        offered += len(proposals)
        snapshots, scores = [runtime.snapshot()], [logits.copy()]
        for token in proposals:
            scores.append(runtime.forward_ids([token])[-1].copy())
            snapshots.append(runtime.snapshot())
            target_rows += 1
        accepted = 0
        for index, token in enumerate(proposals):
            if token != int(np.argmax(scores[index])):
                break
            accepted += 1
        # Restore only KV; charged target attempts never roll back.
        runtime.restore(snapshots[accepted])
        accepted_total += accepted
        wasted += len(proposals) - accepted
        history.extend(proposals[:accepted])
        pending = int(np.argmax(scores[accepted]))
        generated.extend(proposals[:accepted] + [pending])
        logits = scores[accepted]
    if runtime.position != len(prompt) + outputs - 1:
        raise AssertionError("verification retained rejected or final-unconsumed KV")
    return {
        "tokens": generated,
        "draft_offered": offered,
        "draft_accepted": accepted_total,
        "rejected_target_rows": wasted,
        "target_decode_rows": target_rows,
        "verification_windows": windows,
        "retained_position": runtime.position,
    }
