"""Client-side serial NEXUS heads 0 and 1 over KV head 0."""

from time import perf_counter

import numpy as np

from pllm.runtime import ckks_diagonal_chain as chain
from pllm.runtime.ckks_provider import SERIAL_NEXUS_HEADS


QUERY_HEADS = SERIAL_NEXUS_HEADS
EXCHANGES = len(chain.SHAPES) * len(QUERY_HEADS)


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
