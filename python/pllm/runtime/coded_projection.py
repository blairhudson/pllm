"""Process-separated evaluation for a bounded, uncertified coded projection."""

import json
import socket
import subprocess
import sys

from pllm import _native

from .framing import encode_frame, recv_frame

_MAX_HEADER = 256
_TIMEOUT = 30


def project(rows, columns, queries, seed, weights, inputs):
    _quote(rows, columns, queries)
    if len(weights) != rows * columns or len(inputs) != columns * queries:
        raise ValueError("coded projection input or weight shape mismatch")
    parent, child = socket.socketpair()
    with parent, child:
        with subprocess.Popen(
            [sys.executable, "-I", "-m", "pllm.runtime.coded_projection", str(child.fileno())],
            pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as worker:
            child.close()
            parent.settimeout(_TIMEOUT)
            try:
                parent.sendall(encode_frame({"rows": rows, "columns": columns, "queries": queries}))
                parent.sendall(encode_frame({"kind": "weights"}, weights))

                def evaluate(masked):
                    lanes = len(masked) // (4 * columns)
                    parent.sendall(encode_frame({"kind": "masked"}, masked))
                    reply = recv_frame(parent, max_header=_MAX_HEADER, max_payload=lanes * rows * 4)
                    if reply.header != {"kind": "claim"}:
                        raise ValueError("coded evaluator refused the batch")
                    return reply.payload

                output = _native.coded_delegation_batched(
                    rows, columns, queries, seed, weights, inputs, evaluate,
                )
                if worker.wait(timeout=_TIMEOUT):
                    raise ValueError("coded evaluator failed to retire")
                return output
            finally:
                if worker.poll() is None:
                    worker.kill()


def _quote(rows, columns, queries):
    quote = json.loads(_native.coded_delegation_projection(rows, columns, queries))
    if not quote["admitted"]:
        raise ValueError("coded projection exceeds native resource admission")
    return quote


def _serve(channel):
    channel.settimeout(_TIMEOUT)
    setup = recv_frame(channel, max_header=_MAX_HEADER, max_payload=0).header
    if set(setup) != {"rows", "columns", "queries"} or any(type(v) is not int for v in setup.values()):
        raise ValueError("invalid coded projection setup")
    rows, columns, queries = setup["rows"], setup["columns"], setup["queries"]
    quote = _quote(rows, columns, queries)
    matrix_bytes = rows * columns
    weights = recv_frame(channel, max_header=_MAX_HEADER, max_payload=matrix_bytes)
    if weights.header != {"kind": "weights"} or len(weights.payload) != matrix_bytes:
        raise ValueError("invalid coded projection weight frame")
    matrix = _native.Matrix(weights.payload, rows, columns)
    executor = _native.Executor(threads=1)
    max_batch = quote["max_batch"]
    for start in range(0, queries, max_batch):
        lanes = min(max_batch, queries - start)
        size = lanes * columns * 4
        batch = recv_frame(channel, max_header=_MAX_HEADER, max_payload=size)
        if batch.header != {"kind": "masked"} or len(batch.payload) != size:
            raise ValueError("invalid coded projection batch frame")
        claim = executor.modular(matrix, batch.payload, lanes, quote["field"])
        channel.sendall(encode_frame({"kind": "claim"}, claim))


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        _serve(connection)
