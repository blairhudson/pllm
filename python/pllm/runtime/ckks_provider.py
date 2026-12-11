"""Bounded ciphertext-only evaluation over a local, inherited socket.

The helper is part of the local SDK deployment. Execution is isolated from
the key owner; this is not an authenticated remote provider service.
"""
from contextlib import suppress
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import ckks_reference as ckks
from .framing import encode_frame, recv_frame
from .seal_frames import save_frame

_TIMEOUT = 30
_MAX_HEADER = 1024
_SOFTMAX = ("repeated_squaring", "square_normalize")
_CACHE = "interleaved_cache"
GQA_CACHE = "interleaved_gqa"
DIAGONAL_ATTENTION = "diagonal_attention"
ENCRYPTED_DIAGONAL_ATTENTION = "encrypted_diagonal_attention"
NEXUS_DIAGONAL_ATTENTION = "nexus_diagonal_attention"
SERIAL_NEXUS_ATTENTION = "serial_nexus_attention"
SERIAL_NEXUS_HEADS = (0, 1)
RESIDENT_DIAGONAL_ATTENTION = "resident_diagonal_attention"
PROJECTED_DIAGONAL_ATTENTION = "projected_diagonal_attention"
PROJECTED_NEXUS_ATTENTION = "projected_nexus_attention"
PROJECTED_RESIDENT_ATTENTION = "projected_resident_attention"
RESIDUAL_DIAGONAL_ATTENTION = "residual_diagonal_attention"
RESIDUAL_NEXUS_ATTENTION = "residual_nexus_attention"
RESIDUAL_RESIDENT_ATTENTION = "residual_resident_attention"
_RESIDUAL_OPERATORS = (RESIDUAL_DIAGONAL_ATTENTION, RESIDUAL_NEXUS_ATTENTION, RESIDUAL_RESIDENT_ATTENTION)
_PROJECTED_BASE = {
    PROJECTED_DIAGONAL_ATTENTION: ENCRYPTED_DIAGONAL_ATTENTION,
    PROJECTED_NEXUS_ATTENTION: NEXUS_DIAGONAL_ATTENTION,
    PROJECTED_RESIDENT_ATTENTION: RESIDENT_DIAGONAL_ATTENTION,
    RESIDUAL_DIAGONAL_ATTENTION: ENCRYPTED_DIAGONAL_ATTENTION,
    RESIDUAL_NEXUS_ATTENTION: NEXUS_DIAGONAL_ATTENTION,
    RESIDUAL_RESIDENT_ATTENTION: RESIDENT_DIAGONAL_ATTENTION,
}
_ENCRYPTED_ATTENTION_OPERATORS = (
    ENCRYPTED_DIAGONAL_ATTENTION, NEXUS_DIAGONAL_ATTENTION, RESIDENT_DIAGONAL_ATTENTION, *_PROJECTED_BASE,
)


def _options(operator, width, queries):
    from . import ckks_diagonal_attention as diagonal, ckks_diagonal_chain as chain
    from . import ckks_interleaved_cache as cache, ckks_softmax

    serial = operator == SERIAL_NEXUS_ATTENTION
    attention_queries = len(chain.SHAPES) * (len(SERIAL_NEXUS_HEADS) if serial else 1)
    if ((serial or operator in _ENCRYPTED_ATTENTION_OPERATORS)
            and type(width) is int and width == diagonal.POSITIONS
            and type(queries) is int and queries == attention_queries):
        return dict(depth=chain.OUTPUT_DEPTH, rotation_steps=chain.ROTATIONS, live_ciphertexts=32,
                    attention_profile=True, attention_residual=operator in _RESIDUAL_OPERATORS)
    if (operator == DIAGONAL_ATTENTION and type(width) is int and width == diagonal.SLOTS
            and type(queries) is int and queries == diagonal.QUERIES):
        return dict(depth=diagonal.DEPTH, rotation_steps=diagonal.ROTATIONS, live_ciphertexts=8)
    if operator == _CACHE and width == cache.PERIOD and queries == cache.TOKENS:
        return dict(depth=cache.DEPTH, rotation_steps=cache.ROTATIONS, live_ciphertexts=cache.LIVE_CIPHERTEXTS)
    gqa = cache.InterleavedGQACache
    if operator == GQA_CACHE and type(width) is int and width == gqa.SLOTS and queries == gqa.QUERY_COUNT:
        return dict(depth=gqa.DEPTH, rotation_steps=gqa.ROTATIONS, live_ciphertexts=cache.LIVE_CIPHERTEXTS)
    if (
        type(width) is int and type(queries) is int and 1 <= queries <= 8
        and (
            (operator in _SOFTMAX and width in (1, 2, 4, 8, 16, 32))
            or (operator == ckks_softmax.NEXUS_SHIFTED and width == ckks_softmax.NEXUS_WIDTH)
        )
    ):
        return dict(depth=ckks_softmax.DEPTH, rotation_steps=(1,) if width > 1 else (),
                    live_ciphertexts=32, softmax_width=width)
    raise ValueError("invalid CKKS provider schedule")


def evaluator_command(fd, *, pinned=False):
    flags = ["-I"]
    if pinned:
        # Avoid reading cached bytecode as well as writing it.
        flags.extend(["-B", "-X", "pycache_prefix=/dev/null"])
    return [sys.executable, *flags, "-m", "pllm.runtime.ckks_provider", str(fd)]


class Connection:
    def __init__(self, client, frames, operator, width, *, resources=None, channel=None):
        self._resources = resources
        self.process = None
        self.request_bytes = self.reply_bytes = self.setup_bytes = 0
        self.capacity = client.parameters["ciphertext_frame_bytes"]
        self._socket = self._launch(operator, resources) if channel is None else channel
        try:
            self._socket.settimeout(_TIMEOUT)
            self._initialize(client, frames, operator, width)
        except BaseException:
            self.close()
            raise

    def _launch(self, operator, resources):
        parent, child = socket.socketpair()
        try:
            with child:
                launch = subprocess.Popen if resources is None else lambda *a, **kw: resources.launch(
                    subprocess.Popen, *a, **kw,
                )
                pinned = resources is not None and operator in (NEXUS_DIAGONAL_ATTENTION, SERIAL_NEXUS_ATTENTION)
                self.process = launch(
                    evaluator_command(child.fileno(), pinned=pinned),
                    pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        except BaseException:
            parent.close()
            raise
        return parent

    def _initialize(self, client, frames, operator, width):
        initial = encode_frame({
            "operator": operator, "width": width, "queries": client.remaining,
            "session": client.session, "binding": client.binding,
        })
        self._socket.sendall(initial)
        self.setup_bytes += len(initial)
        for name in ckks.public_frame_sizes(client.parameters):
            frame = encode_frame({"key": name}, frames.pop(name))
            self._socket.sendall(frame)
            self.setup_bytes += len(frame)
            del frame
        ready = self._receive("ready", 0)
        self.setup_bytes += len(encode_frame(ready.header))

    def _receive(self, status, capacity):
        try:
            frame = recv_frame(self._socket, max_header=_MAX_HEADER, max_payload=capacity)
        except (EOFError, OSError) as error:
            raise ValueError("local CKKS provider disconnected") from error
        if frame.header.get("status") != status or (capacity == 0 and frame.header != {"status": status}):
            raise ValueError("local CKKS provider refused the frame")
        return frame

    def exchange(self, operation, payload, **header):
        try:
            request = encode_frame({"operation": operation, **header}, payload)
            self._socket.sendall(request)
            self.request_bytes += len(request)
            reply = self._receive("ok", 0 if operation == "append" else ckks.HEADER_BYTES + self.capacity)
            self.reply_bytes += len(encode_frame(reply.header)) + len(reply.payload)
            return reply
        except BaseException:
            self.close()
            raise

    def close(self):
        self._socket.close()
        if self.process is None or self._resources is not None:
            return  # An external owner, if present, collects/retires the child.
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def open_session(seal, native, directory, *, operator, width, queries, binding,
                 resources=None, connect=None):
    client, frames, _ = ckks.setup_client(
        seal, native, directory, queries=queries, binding=binding, relinearization=True,
        **_options(operator, width, queries),
    )
    try:
        if resources is not None:
            resources.check()
        channel = connect() if connect is not None else None
        return client, Connection(client, frames, operator, width, resources=resources, channel=channel)
    except BaseException:
        client.retire()
        raise


class _SerialNexusEvaluator:
    """One provider/key set, one phase-local K/V pair, one query at a time."""

    def __init__(self, provider, *, base_correction):
        self.provider = provider
        self.base_correction = base_correction
        self._kv = None

    @property
    def payload_limit(self):
        capacity = self.provider.parameters["ciphertext_frame_bytes"]
        first = self.provider.next_ordinal % len(SERIAL_NEXUS_HEADS) == 0
        return ckks.HEADER_BYTES + (3 if first else 1) * capacity

    def close(self):
        self._kv = None
        self.provider.retire()

    def exchange(self, phase, head, request):
        from . import ckks_diagonal_chain as chain

        provider = self.provider
        if not provider.alive:
            raise ValueError("serial NEXUS evaluator is retired")
        try:
            expected_phase, head_index = divmod(provider.next_ordinal, len(SERIAL_NEXUS_HEADS))
            if (type(phase) is not int or type(head) is not int
                    or (phase, head) != (expected_phase, SERIAL_NEXUS_HEADS[head_index])):
                raise ValueError("serial NEXUS phase or query head differs")
            first = head_index == 0
            capacity = provider.parameters["ciphertext_frame_bytes"]
            end_query = ckks.HEADER_BYTES + capacity
            if len(request) != self.payload_limit:
                raise ValueError("serial NEXUS requires K/V only on the first head of each phase")
            if first != (self._kv is None):
                raise ValueError("serial NEXUS K/V lifetime differs from the phase")
            payload = memoryview(request)

            def evaluate(arithmetic, query):
                if first:
                    self._kv = (provider.load_input(payload[end_query:end_query + capacity]),
                                provider.load_input(payload[end_query + capacity:]))
                result = chain.evaluate(
                    arithmetic, query, *self._kv, ordinal=phase,
                    nexus=True, base_correction=self.base_correction,
                )
                if arithmetic.level(result) != 0 or result.scale != arithmetic.scale:
                    raise ValueError("serial NEXUS output differs from the fixed level or scale")
                return result

            # Verify session, binding and ordinal before importing any operand.
            result = provider.evaluate(payload[:end_query], evaluate)
            if not first:
                self._kv = None
            return result
        except BaseException:
            self.close()
            raise


def _serve_serial_nexus(channel, provider):
    from . import ckks_diagonal_chain as chain

    evaluator = _SerialNexusEvaluator(provider, base_correction=None)
    try:
        evaluator.base_correction = chain.seal_nexus_base_correction(provider.context)
        channel.sendall(encode_frame({"status": "ready"}))
        while provider.alive:
            frame = recv_frame(channel, max_header=_MAX_HEADER, max_payload=evaluator.payload_limit)
            if (frame.header.keys() != {"operation", "phase", "head"}
                    or frame.header["operation"] != "evaluate"):
                raise ValueError("invalid serial NEXUS operation")
            output = evaluator.exchange(frame.header["phase"], frame.header["head"], frame.payload)
            del frame
            channel.sendall(encode_frame({
                "status": "ok", "operation_counts": dict(provider.arithmetic.counts),
                "output_state": {"remaining_levels": 0, "scale": provider.arithmetic.scale},
            }, output))
            del output
    finally:
        evaluator.close()


def _serve(channel, directory):
    import _sealapi_cpp as seal
    from pllm import _native
    from . import ckks_diagonal_attention as diagonal, ckks_diagonal_chain as chain
    from . import ckks_interleaved_cache as interleaved, ckks_softmax

    initial = recv_frame(channel, max_header=_MAX_HEADER, max_payload=0).header
    if set(initial) != {"operator", "width", "queries", "session", "binding"}:
        raise ValueError("invalid CKKS provider initialization")
    operator, width, queries = initial["operator"], initial["width"], initial["queries"]
    session, binding = initial["session"], initial["binding"]
    if not all(type(value) is bytes and len(value) == 32 for value in (session, binding)):
        raise ValueError("invalid CKKS provider session binding")
    options = _options(operator, width, queries)
    parameters = ckks._parameters(
        _native, relinearization=True, queries=queries, binding=binding, **options,
    )["parameters"]

    def read_key(name, size):
        frame = recv_frame(channel, max_header=_MAX_HEADER, max_payload=size)
        if frame.header != {"key": name}:
            raise ValueError("unexpected CKKS public setup frame")
        return frame.payload

    provider = ckks.import_provider(seal, directory, parameters, session, binding, queries, read_key)
    if operator == SERIAL_NEXUS_ATTENTION:
        return _serve_serial_nexus(channel, provider)
    capacity = parameters["ciphertext_frame_bytes"]
    cache = None
    resident_pair = None
    negative_anchor = None
    last_read = 0
    if operator == _CACHE:
        layout = json.loads(_native.ckks_interleaved_cache_layout(width, 2, 2, interleaved.TOKENS))
        cache = interleaved.InterleavedCKKSCache(provider.arithmetic, layout)
    elif operator == GQA_CACHE:
        cache = interleaved.InterleavedGQACache(provider.arithmetic, _native)
    channel.sendall(encode_frame({"status": "ready"}))
    encrypted_attention = operator in _ENCRYPTED_ATTENTION_OPERATORS
    projected = operator in _PROJECTED_BASE
    with_residual = operator in _RESIDUAL_OPERATORS
    base = _PROJECTED_BASE.get(operator, operator)
    payload_limit = 3 * capacity + ckks.HEADER_BYTES if encrypted_attention else 2 * capacity
    residual_bytes = chain.residual_cost(parameters)["request_bytes"] if with_residual else 0
    while provider.alive:
        resident = base == RESIDENT_DIAGONAL_ATTENTION
        send_anchor = resident and provider.next_ordinal == 0
        request_end = payload_limit + (capacity if send_anchor else 0)
        frame_limit = request_end + residual_bytes
        try:
            frame = recv_frame(channel, max_header=_MAX_HEADER, max_payload=frame_limit)
        except EOFError:
            return
        if cache is not None and frame.header == {"operation": "append", "position": cache.active}:
            if len(frame.payload) != 2 * capacity or cache.active >= len(cache.tokens):
                raise ValueError("invalid CKKS cache append")
            cache.append(provider.load_input(frame.payload[:capacity]), provider.load_input(frame.payload[capacity:]))
            reply = encode_frame({"status": "ok"})
        elif (operator == GQA_CACHE and frame.header.get("operation") == "read"
                and set(frame.header) == {"operation", "family", "index"}):
            def read_cache(_, x):
                return cache.read(frame.header["family"], frame.header["index"], x)

            output = provider.evaluate(frame.payload, read_cache)
            reply = encode_frame({
                "status": "ok", "active": cache.active, "ciphertext_counts": cache.ciphertext_counts,
                "operation_counts": dict(provider.arithmetic.counts),
            }, output)
        elif operator == DIAGONAL_ATTENTION and frame.header == {"operation": "evaluate"}:
            scores = provider.next_ordinal % 2 == 0

            def contract(arithmetic, x):
                return diagonal.evaluate(arithmetic, x, scores=scores)

            output = provider.evaluate(frame.payload, contract)
            reply = encode_frame({"status": "ok", "operation_counts": dict(provider.arithmetic.counts)}, output)
        elif encrypted_attention and frame.header == {"operation": "evaluate"}:
            if len(frame.payload) != frame_limit:
                raise ValueError("invalid CKKS attention frame length")
            ordinal = provider.next_ordinal
            end_query = ckks.HEADER_BYTES + capacity
            end_key = end_query + capacity
            end_value = end_key + capacity
            payload = memoryview(frame.payload)
            residual = None
            if with_residual:
                residual = chain.checked_residual(
                    session, binding, ordinal, payload[:request_end], payload[request_end:], capacity,
                )

            output_state = {}

            def evaluate(arithmetic, query):
                nonlocal resident_pair, negative_anchor
                key = provider.load_input(payload[end_query:end_key])
                value = provider.load_input(payload[end_key:end_value])
                if send_anchor:
                    negative_anchor = arithmetic.negate(provider.load_input(payload[end_value:request_end]))
                if resident_pair is not None:
                    key = arithmetic.add(resident_pair[0], key)
                    value = arithmetic.add(resident_pair[1], value)
                if resident:
                    resident_pair = (key, value)
                    key = arithmetic.add(key, negative_anchor)
                nexus = base == NEXUS_DIAGONAL_ATTENTION
                result = chain.evaluate(
                    arithmetic, query, key, value, ordinal=ordinal,
                    nexus=nexus, projected=projected,
                    base_correction=chain.seal_nexus_base_correction(arithmetic.context) if nexus else 1.0,
                )
                del key, value
                if residual is not None:
                    result = chain.add_residual(arithmetic, result, lambda: provider.load_input(residual))
                if projected:
                    output_state.update(remaining_levels=arithmetic.level(result), scale=result.scale)
                return result

            output = provider.evaluate(payload[:end_query], evaluate)
            del evaluate, payload, residual, frame
            header = {"status": "ok", "operation_counts": dict(provider.arithmetic.counts)}
            if projected:
                header["output_state"] = output_state
            if resident_pair is not None:
                header["cache_remaining_levels"] = [provider.arithmetic.level(part) for part in resident_pair]
            reply = encode_frame(header, output)
        elif operator in (*_SOFTMAX, ckks_softmax.NEXUS_SHIFTED, _CACHE) and frame.header == {"operation": "evaluate"}:
            header = {"status": "ok"}
            if cache is None:
                def evaluate(arithmetic, x):
                    return ckks_softmax.evaluate(arithmetic, x, operator, width)
            else:
                if cache.active <= last_read:
                    raise ValueError("CKKS cache read requires an append")
                last_read = cache.active

                def evaluate(_, x):
                    return cache.attention(x)

                header.update(active=cache.active, ciphertext_counts=cache.ciphertext_counts)
            reply = encode_frame(header, provider.evaluate(frame.payload, evaluate))
        else:
            raise ValueError("invalid CKKS provider operation")
        channel.sendall(reply)


def _main(fd):
    with socket.socket(fileno=fd) as channel, TemporaryDirectory(prefix="pllm-ckks-provider-") as directory:
        try:
            _serve(channel, Path(directory))
        except Exception:
            # Release the failed evaluator's traceback (and its request and
            # resident ciphertexts) before making the refusal visible.
            pass
        else:
            return 0
        with suppress(OSError):
            channel.sendall(encode_frame({"status": "failed"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(_main(int(sys.argv[1])))
