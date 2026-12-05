"""Bounded encrypted attention for the trusted client decoder."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import bfv_lookup, ckks_softmax

WIDTH = 8
_BFV_WORK_BYTES = 256 << 20


def client_work_bytes(method):
    if method == "bfv_affine_reciprocal":
        return _BFV_WORK_BYTES
    from pllm import _native

    parameters = json.loads(_native.ckks_softmax_parameters(WIDTH))["parameters"]
    return parameters["allocation_bytes_estimate"]


def normalize_first_head(scores, probabilities, method, binding):
    """Replace the first head only; retain the decoder's causal mask."""
    import _sealapi_cpp as seal

    if scores.ndim != 4 or scores.shape[0] != 1 or not scores.shape[1] or any(
        not 1 <= size <= WIDTH for size in scores.shape[-2:]
    ):
        raise ValueError("encrypted attention requires at most eight rows and keys")
    target = scores[0, 0]
    visible = target != -np.inf
    rows = [row[mask].astype(np.float64) for row, mask in zip(target, visible, strict=True)]
    if any(not len(row) or not np.isfinite(row).all() for row in rows):
        raise ValueError("encrypted attention requires nonempty finite visible scores")
    if method == "bfv_affine_reciprocal":
        exponentials = [np.exp(row - row.max()) for row in rows]
        inverses, _ = bfv_lookup.affine_reciprocals(
            seal, [float(row.sum()) for row in exponentials], encrypted_selection=True,
        )
        normalized = [row * inverse for row, inverse in zip(exponentials, inverses, strict=True)]
    else:
        normalized = _ckks_rows(seal, rows, method.removeprefix("ckks_"), binding)
    for output, mask, row in zip(probabilities[0, 0], visible, normalized, strict=True):
        output.fill(0)
        output[mask] = row


def _ckks_rows(seal, rows, method, binding):
    from pllm import _native
    from . import ckks_provider

    normalized = []
    nexus = method == "repeated_squaring"
    operator = ckks_softmax.NEXUS_SHIFTED if nexus else method
    with TemporaryDirectory(prefix="pllm-ckks-attention-") as directory:
        client, evaluator = ckks_provider.open_session(
            seal, _native, Path(directory), operator=operator, width=WIDTH, queries=len(rows), binding=binding,
        )
        try:
            for row in rows:
                if nexus:
                    shifted = np.maximum(row - row.max(), ckks_softmax.NEXUS_FLOOR)
                    scaled = shifted / ckks_softmax.NEXUS_DENOMINATOR
                    expected = (1 + scaled)**ckks_softmax.NEXUS_DENOMINATOR
                    # At least one exponent is one, so the unscaled sum lies
                    # in [1, WIDTH]. Fold 2/(WIDTH+1) into the base as a root
                    # to center the reciprocal interval without another level.
                    base = (2 / (WIDTH + 1))**(1 / ckks_softmax.NEXUS_DENOMINATOR)
                    encoded = (1 + scaled) * base - 1
                    padded = encoded.tolist() + [-1.0] * (WIDTH - len(row))
                else:
                    centered = row - (row.max() + row.min()) / 2
                    adapted = centered / max(1.0, np.abs(centered).max() / ckks_softmax.BOUND)
                    expected = np.exp(adapted)
                    padded = adapted.tolist() + [0.0] * (WIDTH - len(row))
                request = client.request(padded * (client.encoder.slot_count() // WIDTH))
                reply = evaluator.exchange("evaluate", request)
                raw = client.receive(reply.payload, ckks_softmax.DEPTH)
                packed = np.asarray(raw[:WIDTH])
                decoded = packed[:len(row)]
                if not np.isfinite(packed).all():
                    raise ValueError("encrypted attention decoded an invalid probability row")
                if nexus:
                    if (
                        abs(decoded.sum() - 1) > 2e-3
                        or np.min(decoded) < -1e-5
                        or np.max(np.abs(packed[len(row):]), initial=0) > 1e-5
                    ):
                        raise ValueError("encrypted NEXUS normalization exceeded its mass or padding bound")
                    decoded = np.maximum(decoded, 0)
                elif (decoded <= 0).any():
                    raise ValueError("encrypted attention decoded an invalid probability row")
                decoded /= decoded.sum()
                expected /= expected.sum()
                if np.max(np.abs(decoded - expected)) > 2e-4:
                    raise ValueError("encrypted attention exceeded adapted softmax tolerance")
                normalized.append(decoded)
        finally:
            client.retire()
            evaluator.close()
    return normalized
