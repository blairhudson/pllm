"""Client-side serial NEXUS heads 0 and 1 over KV head 0."""

from time import perf_counter

import numpy as np

from pllm.runtime import ckks_diagonal_chain as chain
from pllm.runtime import ckks_provider


QUERY_HEADS = ckks_provider.SERIAL_NEXUS_HEADS
EXCHANGES = len(chain.SHAPES) * len(QUERY_HEADS)
GENERATED_FAULT_REFUSAL = "generated NEXUS evaluator refused the wrong second head"


def serial_phase(client, connection, phase, queries, key, value, scaling, *, base_correction, counts):
    """Return contexts in query-head order after both opens; failures burn the session."""
    try:
        if (type(phase) is not int or not 0 <= phase < len(chain.SHAPES)
                or len(queries) != len(QUERY_HEADS)
                or client.next_ordinal != phase * len(QUERY_HEADS)
                or client.remaining != EXCHANGES - client.next_ordinal or client.pending is not None):
            raise ValueError("serial NEXUS client is outside the phase schedule")
        rows, _ = chain.SHAPES[phase]
        slots = client.encoder.slot_count()
        contexts = []
        metrics = []
        for head, query in zip(QUERY_HEADS, queries, strict=True):
            request_bytes, reply_bytes = connection.request_bytes, connection.reply_bytes
            started = perf_counter()
            q, k, v = chain.pack_attention_operands(
                query, key, value, scaling, ordinal=phase, slots=slots,
                nexus=True, base_correction=base_correction,
            )
            request = client.request(q, unit_bound=False)
            if head == QUERY_HEADS[0]:
                request = b"".join((request, client.encrypt_frame(k), client.encrypt_frame(v)))
            del q, k, v
            reply = connection.exchange("evaluate", request, phase=phase, head=head)
            del request
            opened = client.receive(reply.payload, chain.OUTPUT_DEPTH)
            state = reply.header["output_state"]
            if state != {"remaining_levels": 0, "scale": float(2**40)}:
                raise ValueError("serial NEXUS reply differs from the output schedule")
            total_counts = reply.header["operation_counts"]
            metrics.append({
                "request_bytes": connection.request_bytes - request_bytes,
                "reply_bytes": connection.reply_bytes - reply_bytes,
                "operation_counts": {name: total - counts.get(name, 0) for name, total in total_counts.items()},
                "output_state": state,
                "input_ciphertexts": 3 if head == QUERY_HEADS[0] else 1,
                "exchange_seconds": perf_counter() - started,
            })
            counts = total_counts
            del reply
            tiles = np.asarray(opened).reshape(-1, chain.FEATURES, chain.POSITIONS, chain.ROWS)
            contexts.append(np.median(tiles[:, :, 0, :rows], axis=0).T)
            del opened, tiles
        return tuple(contexts), metrics, counts
    except BaseException:
        client.retire()
        connection.close()
        raise


def generated_control(seal, native, directory, resources, *, fault=False):
    """Drive the serial socket without reading model or checkpoint data."""
    from hashlib import sha256

    rng = np.random.default_rng(19)
    queries = rng.normal(0, 0.18, (2, 5, chain.FEATURES))
    key, value = rng.normal(0, 0.18, (2, 5, chain.FEATURES))
    binding = sha256(b"NEXUS serial generated v1|4:4,1:5|Q0,Q1|KV0").digest()
    resources.observe(launch=True)
    resources.phase(b"S")
    client, connection = ckks_provider.open_session(
        seal, native, directory, operator=ckks_provider.SERIAL_NEXUS_ATTENTION,
        width=chain.POSITIONS, queries=EXCHANGES, binding=binding,
        resources=resources, connect=resources.connect,
    )
    rows_report = []
    counts = {}
    injected = False
    try:
        correction = chain.seal_nexus_base_correction(client.context)
        if fault:
            exchange = connection.exchange

            def wrong_second_head(operation, payload, *, phase, head):
                nonlocal injected
                injected = phase == 0 and head == 1
                return exchange(operation, payload, phase=phase, head=0 if injected else head)

            connection.exchange = wrong_second_head
        for phase, (rows, prefix) in enumerate(chain.SHAPES):
            resources.phase(b"P" if phase == 0 else b"D")
            q = queries[:, prefix - rows:prefix]
            k, v = key[:prefix], value[:prefix]
            contexts, metrics, counts = serial_phase(
                client, connection, phase, q, k, v, chain.FEATURES**-0.5,
                base_correction=correction, counts=counts,
            )
            if fault:
                raise RuntimeError("generated NEXUS wrong-head request was accepted")
            for head, context, metric in zip(QUERY_HEADS, contexts, metrics, strict=True):
                recipe, exact = _generated_references(q[head], k, v)
                error = float(np.max(np.abs(context - recipe)))
                approximation = float(np.max(np.abs(recipe - exact)))
                if (not np.isfinite(error) or error > chain.CONTEXT_CKKS_ATOL or approximation > 1e-4):
                    raise ValueError("generated NEXUS context differs from its independent references")
                rows_report.append({
                    "phase": "prefill" if phase == 0 else "decode", "query_head": head, "kv_head": 0,
                    "context_lanes_checked": context.size, "max_abs_ckks_error_vs_clear_recipe": error,
                    "max_abs_approximation_error_vs_clear_softmax": approximation, **metric,
                })
    except ValueError as exc:
        if fault and injected and str(exc) == "local CKKS provider refused the frame":
            raise ValueError(GENERATED_FAULT_REFUSAL) from exc
        raise
    finally:
        try:
            resources.phase(b"R")
        finally:
            client.retire()
            connection.close()
    if (client.next_ordinal != EXCHANGES or sum(record["context_lanes_checked"] for record in rows_report) != 640
            or [record["input_ciphertexts"] for record in rows_report] != [3, 1, 3, 1]):
        raise RuntimeError("incomplete generated NEXUS coverage")
    return {
        "scope": "checkpoint-free local generated NEXUS serial SEAL control",
        "setup_count": 1, "setup_bytes": connection.setup_bytes, "exchanges": EXCHANGES,
        "input_ciphertexts": 8, "context_lanes_checked": 640, "phases": rows_report,
        "all_link_bytes": connection.setup_bytes + connection.request_bytes + connection.reply_bytes,
    }


def _generated_references(q, k, v):
    """Dense exact softmax and scalar recipe independent of packing/circuit."""
    recipe, exact = [], []
    for row, query in enumerate(q, start=len(k) - len(q) + 1):
        scores = (k[:row] - k[0]) @ query / np.sqrt(chain.FEATURES)
        weights = np.exp(scores - max(scores))
        exact.append((weights / weights.sum()) @ v[:row])
        scaled = (1 + scores / 256)**256 * (1.25 / row)
        denominator = scaled.sum()
        recipe.append((scaled @ v[:row]) * (1 - (1 - denominator)**8) / denominator)
    return np.asarray(recipe), np.asarray(exact)
