"""Checkpoint-free layer-0 operand binding and causal residual enclosure.

The supervised handoff must supply the expected digest from verified
descriptor slices. Computing a digest here identifies bytes, but establishes
neither checkpoint provenance nor a protected-execution error bound.
"""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import gcd
from struct import pack

import numpy as np

from examples.benchmarks.openfhe_fixed_tail import CHECKPOINT_TOKENS, UPSTREAM_L2, FixedTailPhase, fixed_tail_clear
from examples.benchmarks.openfhe_post_mlp_42 import WIDTH, _pack
from examples.benchmarks.openfhe_post_mlp_gain import MIXED_PHASES
from examples.benchmarks.openfhe_post_rms_batch import HEAD_WIDTH, HIDDEN, _dot, normalized_bounds
from examples.benchmarks.openfhe_post_rms_certificate import hash_shape
from examples.benchmarks.openfhe_post_rms_single_distractor import (
    _add, _mul, _rope_intervals, _rotate, _scores, _sum_last, _weight,
)


POSITIONS = tuple(range(len(CHECKPOINT_TOKENS)))
EPSILON = 1e-6
THETA = 1e6


@dataclass(frozen=True)
class FixedTailSource:
    tokens: tuple[int, ...]
    positions: tuple[int, ...]
    phases: tuple[tuple[int, int], ...]
    sha256: str


@dataclass(frozen=True)
class ProtectedResidualScope:
    source_sha256: str
    enclosure_sha256: str
    execution_sha256: str


@dataclass(frozen=True)
class ProtectedResidualProof:
    """External attestation that each protected row is within L2 of its ideal row."""

    scope: ProtectedResidualScope
    row_l2_bound: Fraction
    evidence: bytes


def _tensor(array, shape):
    if type(array) is not np.ndarray or array.dtype != np.float32 or array.shape != shape:
        raise ValueError("fixed-tail descriptor operand shape or float32 dtype differs")
    owned = np.array(array, dtype="<f4", order="C", copy=True)
    if not np.isfinite(owned).all():
        raise ValueError("nonfinite fixed-tail descriptor operand")
    return owned


def _snapshot(staged):
    # Match _trained_weights' post-verification tuple. No loader or source I/O.
    embeddings, gamma, (q, k, v), output, post_gamma, (gate, up, down), epsilon, theta = staged
    if (type(epsilon) is not float or epsilon != EPSILON
            or type(theta) not in (float, int) or theta != THETA):
        raise ValueError("fixed-tail input RMS or RoPE profile differs")
    qkv = tuple((_tensor(weight, (rows, HIDDEN)), _tensor(bias, (rows,)))
                for (weight, bias), rows in zip((q, k, v), (WIDTH, HEAD_WIDTH, HEAD_WIDTH), strict=True))
    return (
        _tensor(embeddings, (len(POSITIONS), HIDDEN)), _tensor(gamma, (HIDDEN,)), qkv,
        _tensor(output, (WIDTH, WIDTH)), _tensor(post_gamma, (WIDTH,)),
        tuple(_tensor(weight, (WIDTH, WIDTH)) for weight in (gate, up, down)),
    )


def _hash_arrays(digest, arrays):
    for array in arrays:
        hash_shape(digest, array.shape)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _operand_digest(snapshot):
    embeddings, gamma, qkv, output, post_gamma, mlp = snapshot
    digest = sha256(b"openfhe-fixed-tail/layer-0-q0-q1-kv0/f32/v1\0")
    digest.update(pack("<6I6I6I2d", *CHECKPOINT_TOKENS, *POSITIONS,
                       *(value for pair in MIXED_PHASES for value in pair), EPSILON, THETA))
    return _hash_arrays(digest, (embeddings, gamma, *(x for pair in qkv for x in pair), output, post_gamma, *mlp))


def descriptor_operand_digest(staged):
    """Commit ordered operands after source verification, or for generated fixtures."""
    return _operand_digest(_snapshot(staged))


def _is_sha256(value):
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _source_digest(binding):
    if type(binding) is not FixedTailSource or not _is_sha256(binding.sha256):
        raise ValueError("fixed-tail source binding type or digest differs")
    return binding.sha256


def _bind(staged, binding):
    expected_digest = _source_digest(binding)
    tokens, positions, phases = binding.tokens, binding.positions, binding.phases
    if (any(type(x) is not tuple for x in (tokens, positions, phases))
            or any(type(pair) is not tuple for pair in phases)
            or any(type(x) is not int for x in (*tokens, *positions, *(x for pair in phases for x in pair)))
            or (tokens, positions, phases) != (CHECKPOINT_TOKENS, POSITIONS, MIXED_PHASES)):
        raise ValueError("fixed-tail token, absolute position or phase binding differs")
    snapshot = _snapshot(staged)
    if _operand_digest(snapshot) != expected_digest:
        raise ValueError("fixed-tail descriptor operand digest differs")
    return snapshot


def _residual_and_attention_boxes(embeddings, gamma, qkv, output):
    cosine, sine = _rope_intervals(THETA, check=lambda: None)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            norm = normalized_bounds(embeddings, gamma, EPSILON)
            query, key, value = (
                tuple(x.reshape(len(POSITIONS), -1, HEAD_WIDTH) for x in _dot(*norm, weight, bias))
                for weight, bias in qkv
            )
            query = _rotate(query, cosine[:, :, None], sine[:, :, None])
            key = _rotate(key, cosine[:, :, None], sine[:, :, None])
            residuals, attention = [], []
            for pos in POSITIONS:
                prefix = pos + 1
                scores = tuple(x.T for x in _scores(tuple(x[pos] for x in query),
                                                    tuple(x[:prefix] for x in key)))
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite fixed-tail attention score")
                # Shared exact-softmax interval kernel, one weight per visible position.
                mass = tuple(np.stack(x, axis=-1) for x in zip(
                    *(_weight(scores, earlier) for earlier in range(prefix)), strict=True,
                ))
                attention.append(np.stack(mass)[:, :, 0, :])  # endpoint, head, visible token
                context = _sum_last(_mul(mass, tuple(x[:prefix, 0].T[None, :, :] for x in value)))
                attended = _dot(*(x.reshape(1, WIDTH) for x in context), output, np.zeros(WIDTH))
                skip = embeddings[pos, :WIDTH]
                residuals.append(_add(attended, (skip, skip)))
    except FloatingPointError as exc:
        raise ValueError("nonfinite fixed-tail attention arithmetic") from exc
    bounds = np.concatenate(residuals, axis=1)
    if not np.isfinite(bounds).all():
        raise ValueError("nonfinite fixed-tail residual enclosure")
    return bounds, tuple(attention)


def _phases_and_attention(snapshot):
    embeddings, gamma, qkv, output, _, _ = snapshot
    # Float32 is the descriptor handoff dtype; outward arithmetic uses float64
    # for every operation, including each accumulation and input RMS.
    qkv = tuple((weight.astype(np.float64), bias.astype(np.float64)) for weight, bias in qkv)
    (lower, upper), attention = _residual_and_attention_boxes(
        embeddings.astype(np.float64), gamma.astype(np.float64), qkv, output.astype(np.float64),
    )
    center = np.clip(lower / 2 + upper / 2, lower, upper)
    phases = tuple(
        FixedTailPhase(prefix, rows, *(_pack(x[prefix - rows:prefix]) for x in (center, lower, upper)))
        for prefix, rows in MIXED_PHASES
    )
    return phases, attention


def _phases(snapshot):
    return _phases_and_attention(snapshot)[0]


def enclose_fixed_tail(staged, binding):
    """Return ideal residual boxes only; no protected-execution L2 claim."""
    return _phases(_bind(staged, binding))


def protected_residual_scope(binding, phases, execution_sha256):
    """Bind external evidence to exact operands, six boxes and protected execution."""
    source_sha256 = _source_digest(binding)
    if not _is_sha256(execution_sha256):
        raise ValueError("fixed-tail protected execution digest differs")
    if tuple((phase.prefix, phase.rows) for phase in phases) != MIXED_PHASES:
        raise ValueError("fixed-tail protected residual phase binding differs")
    digest = sha256(b"openfhe-fixed-tail/ideal-residual-boxes/f64/v1\0")
    enclosure_sha256 = _hash_arrays(digest, (
        slots.astype("<f8", copy=False) for phase in phases
        for slots in (phase.residual, phase.ideal_lower, phase.ideal_upper)
    ))
    return ProtectedResidualScope(source_sha256, enclosure_sha256, execution_sha256)


def _matches_scope(claim, expected):
    # Dataclass equality delegates to its fields. Refuse custom comparison
    # behavior before comparing anything authenticated by the verifier.
    return (type(claim) is ProtectedResidualScope
            and all(_is_sha256(digest) for digest in (
                claim.source_sha256, claim.enclosure_sha256, claim.execution_sha256,
            ))
            and claim == expected)


def _valid_proof_radius(bound):
    if type(bound) is not Fraction:
        return False
    numerator, denominator = bound.numerator, bound.denominator
    # Fraction can retain non-builtin components supplied by its constructor.
    # Reject them before gcd or cross-multiplication can coerce or overflow.
    return (type(numerator) is int and type(denominator) is int
            and numerator >= 0 and denominator > 0 and gcd(numerator, denominator) == 1
            and numerator * UPSTREAM_L2.denominator <= denominator * UPSTREAM_L2.numerator)


def replay_fixed_tail(staged, binding, *, execution_sha256, proof=None, verify_proof=None):
    """CPU replay only, after a caller-supplied trusted verifier accepts evidence.

    The verifier must authenticate the exact scope and bound in the claim.
    This module does not issue evidence from clear arithmetic or load a
    verifier; its replay result carries only the existing CPU-gate status.
    """
    snapshot = _bind(staged, binding)
    phases = _phases(snapshot)
    scope = protected_residual_scope(binding, phases, execution_sha256)
    if (type(proof) is not ProtectedResidualProof or not _matches_scope(proof.scope, scope)
            or not _valid_proof_radius(proof.row_l2_bound)
            or type(proof.evidence) is not bytes or not proof.evidence
            or verify_proof is None or verify_proof(proof) is not True):
        raise ValueError("fixed-tail protected residual L2 proof missing or out of scope")
    return fixed_tail_clear(CHECKPOINT_TOKENS, phases, snapshot[4], snapshot[5])
