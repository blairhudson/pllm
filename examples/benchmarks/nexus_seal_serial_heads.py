"""Generated-control seam for serial NEXUS heads 0 and 1 over KV head 0.

Uses the reference CKKS ordinal framing and the unchanged diagonal circuit.
The pinned socket provider cannot dispatch this schedule. No trained entry point.
"""

import numpy as np

from pllm.runtime import ckks_diagonal_chain as chain
from pllm.runtime.ckks_reference import HEADER_BYTES


QUERY_HEADS = (0, 1)
EXCHANGES = len(chain.SHAPES) * len(QUERY_HEADS)


class SerialHeadEvaluator:
    """One provider/key set, one phase-local K/V pair, one query at a time."""

    def __init__(self, provider, *, base_correction):
        if not provider.alive or provider.next_ordinal != 0 or provider.remaining != EXCHANGES:
            raise ValueError("serial NEXUS requires a fresh four-exchange provider")
        self.provider = provider
        self.base_correction = base_correction
        self._kv = None

    def close(self):
        self._kv = None
        if self.provider is not None:
            self.provider.retire()
            self.provider = None

    def exchange(self, phase, head, request):
        provider = self.provider
        if provider is None:
            raise ValueError("serial NEXUS evaluator is retired")
        try:
            expected_phase, head_index = divmod(provider.next_ordinal, len(QUERY_HEADS))
            if (type(phase) is not int or type(head) is not int
                    or (phase, head) != (expected_phase, QUERY_HEADS[head_index])):
                raise ValueError("serial NEXUS phase or query head differs")
            first = head_index == 0
            capacity = provider.parameters["ciphertext_frame_bytes"]
            end_query = HEADER_BYTES + capacity
            if len(request) != end_query + (2 * capacity if first else 0):
                raise ValueError("serial NEXUS requires K/V only on the first head of each phase")
            if first != (self._kv is None):
                raise ValueError("serial NEXUS K/V lifetime differs from the phase")
            payload = memoryview(request)

            def evaluate(arithmetic, query):
                if first:
                    self._kv = (provider.load_input(payload[end_query:end_query + capacity]),
                                provider.load_input(payload[end_query + capacity:]))
                return chain.evaluate(
                    arithmetic, query, *self._kv, ordinal=phase,
                    nexus=True, base_correction=self.base_correction,
                )

            # Provider checks the session, binding and ordinal before loading operands.
            result = provider.evaluate(payload[:end_query], evaluate)
            if not first:
                self._kv = None
            if not provider.alive:
                self.close()
            return result
        except BaseException:
            self.close()
            raise


def serial_phase(client, connection, phase, queries, key, value, scaling, *, base_correction):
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
        for head, query in zip(QUERY_HEADS, queries, strict=True):
            q, k, v = chain.pack_attention_operands(
                query, key, value, scaling, ordinal=phase, slots=slots,
                nexus=True, base_correction=base_correction,
            )
            request = client.request(q, unit_bound=False)
            if head == QUERY_HEADS[0]:
                request = b"".join((request, client.encrypt_frame(k), client.encrypt_frame(v)))
            del q, k, v
            reply = connection.exchange(phase, head, request)
            del request
            opened = client.receive(reply, chain.OUTPUT_DEPTH)
            del reply
            tiles = np.asarray(opened).reshape(-1, chain.FEATURES, chain.POSITIONS, chain.ROWS)
            contexts.append(np.median(tiles[:, :, 0, :rows], axis=0).T)
            del opened, tiles
        return tuple(contexts)
    except BaseException:
        client.retire()
        connection.close()
        raise
