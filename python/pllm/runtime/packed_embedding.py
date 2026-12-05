"""Bounded coefficient-repacked BFV lookup and party-local share conversion."""
from __future__ import annotations

import json
import secrets
import struct
import time

from pllm.configuration import ConfigurationError
from . import coefficient_repacking as packing
from .seal_frames import load_frame as _load_frame, save_frame as _save_frame

_DEGREE, _MODULUS = 4096, 8192
_FRAME_BYTES = 2 * _DEGREE * 8 + 4096
_PARAMETER_FRAME_BYTES = 512
_WIDTHS = {"int8": (8,), "int4": (4, 4), "mixed_4_3_3": (4, 3, 3)}


def _context(seal, *, key_switching=False, coefficient_bits=50):
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(_DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.Create(_DEGREE,
        [coefficient_bits, coefficient_bits] if key_switching else [coefficient_bits]))
    parameters.set_plain_modulus(_MODULUS)
    context = seal.SEALContext(parameters, True, seal.SEC_LEVEL_TYPE.TC128)
    if not context.parameters_set():
        raise RuntimeError("SEAL rejected the fixed 128-bit-security parameter set")
    return parameters, context


def table_allocation_bound(rows, columns, precision, repacking):
    lanes_per_coefficient = len(_WIDTHS[precision])
    padded_rows = 1 << (rows - 1).bit_length()
    packed_columns = (columns + lanes_per_coefficient - 1) // lanes_per_coefficient
    columns_per_polynomial = _DEGREE // padded_rows
    polynomials = (packed_columns + columns_per_polynomial - 1) // columns_per_polynomial
    allocation = 64 * (1 << 20) + 4 * rows * columns + 32 * polynomials * _DEGREE * 2
    if allocation > 128 * (1 << 20):
        raise ConfigurationError("embedding reference exceeds the 128 MiB allocation estimate")
    if repacking is not None:
        allocation = allocation_bound(allocation, padded_rows, polynomials, packed_columns, repacking)
    return padded_rows, polynomials, allocation


def _packing_geometry(stride, count, groups, mode):
    if mode == "pack_lwes":
        return packing.geometry(_DEGREE, groups)
    if mode == "interleave":
        return packing.geometry(stride, count)
    return 1, (), 0


def _convert(native, precision, client_share, provider_share, plan, session, index, party_local):
    if not party_local:
        output, raw = native.packed_embedding_convert(precision, client_share, provider_share)
        r = json.loads(raw)
        return output, {"keys": [r["issuer_encoding_bytes"], r["evaluator_material_bytes"]],
                        "metadata": r["public_metadata_bytes_estimate"], "boundary": r["boundary_label_bytes"],
                        "phases": [], "allocation": r["protocol_allocation_estimate_bytes"]}, r["issuance_seconds"], r["online_seconds"]
    start = time.perf_counter()
    provider, client, raw = native.packed_embedding_issue_parties(precision, plan, session, index)
    issuance = time.perf_counter() - start
    r = json.loads(raw)
    start = time.perf_counter()
    try:
        a, b = provider.start(struct.pack("<I", provider_share)), client.start(struct.pack("<I", client_share))
        phases = [(len(b), len(a))]
        done_a, next_a = provider.advance(b)
        done_b, next_b = client.advance(a)
        if done_a or done_b:
            raise RuntimeError("packed conversion completed before OT response")
        phases.append((len(next_b), len(next_a)))
        done_a, a = provider.advance(next_b)
        done_b, b = client.advance(next_a)
        if not done_a or not done_b or len(a) != len(b):
            raise RuntimeError("packed conversion parties disagree on completion")
        if phases != [tuple(reversed(p)) for p in r["phase_bytes"]]:
            raise RuntimeError("packed conversion frame conservation differs")
        # Trusted benchmark oracle only. Each party receives only its output share.
        count = len(a) // 4
        words = [((x + y) & 0xffffffff) for x, y in zip(struct.unpack(f"<{count}I", a), struct.unpack(f"<{count}I", b))]
        output = struct.pack(f"<{count}I", *words)
    finally:
        provider.cancel()
        client.cancel()
    return output, {"keys": list(reversed(r["key_bytes"])), "metadata": r["public_metadata_bytes"],
                    "boundary": 0, "phases": phases, "allocation": r["allocation_bytes"]}, issuance, time.perf_counter() - start


def lookup_sample(seal, native, texts, shape, precision, token, directory, repacking, party_local, plan):
    """Evaluate a preflighted packed tile, returning codes at the trusted local boundary."""
    started = time.perf_counter()
    stride, count = shape["padded_rows"], shape["polynomials"]
    _, elements, operations = _packing_geometry(stride, count, len(shape["positions"]), repacking)
    keyswitch = bool(elements)
    # 54+54 remains within SEAL's 109-bit TC128 N=4096 bound; one data prime
    # survives key switching and each reply checks its remaining noise budget.
    bits = 54 if keyswitch else 50
    parameters, local = _context(seal, key_switching=keyswitch, coefficient_bits=bits)
    kg = seal.KeyGenerator(local)
    public = seal.PublicKey()
    kg.create_public_key(public)
    pk_capacity = 2 * _DEGREE * 8 * (2 if keyswitch else 1) + 4096
    parameter_frame = _save_frame(parameters, directory / "params", _PARAMETER_FRAME_BYTES)
    public_frame = _save_frame(public, directory / "public", pk_capacity)
    remote_parameters = _load_frame(seal.EncryptionParameters(seal.SCHEME_TYPE.BFV), None,
                                   parameter_frame, directory / "remote-params", _PARAMETER_FRAME_BYTES)
    remote = seal.SEALContext(remote_parameters, True, seal.SEC_LEVEL_TYPE.TC128)
    if not remote.parameters_set():
        raise RuntimeError("provider SEAL parameters rejected")
    remote_public = _load_frame(seal.PublicKey(), remote, public_frame, directory / "remote-pk", pk_capacity)
    key_frame_bytes, remote_keys = 0, None
    if keyswitch:
        keys = seal.GaloisKeys()
        kg.create_galois_keys(list(elements), keys)
        key_frame_bytes = len(elements) * (2 * _DEGREE * 2 * 8 + 4096) + 4096
        frame = _save_frame(keys, directory / "galois", key_frame_bytes)
        remote_keys = _load_frame(seal.GaloisKeys(), remote, frame, directory / "remote-galois", key_frame_bytes)
    encryptor = seal.Encryptor(local, public)
    decryptor = seal.Decryptor(local, kg.secret_key())
    provider_encryptor = seal.Encryptor(remote, remote_public)
    evaluator = seal.Evaluator(remote)
    issuance = time.perf_counter() - started
    query = seal.Ciphertext()
    exponent = stride - 1 - token
    encryptor.encrypt(seal.Plaintext(f"1x^{exponent}" if exponent else "1"), query)
    request = _save_frame(query, directory / "query", _FRAME_BYTES)
    remote_query = _load_frame(seal.Ciphertext(), remote, request, directory / "remote-query", _FRAME_BYTES)
    responses = []
    for text in texts:
        response = seal.Ciphertext()
        if text == "0":
            provider_encryptor.encrypt_zero(response)
        else:
            evaluator.multiply_plain(remote_query, seal.Plaintext(text), response)
        responses.append(response)
    positions = shape["positions"]
    if repacking == "pack_lwes":
        response, positions, actual_operations = packing.pack_lwes(
            seal, native, remote, evaluator, provider_encryptor, remote_keys, responses,
            positions, request[8:24], directory / "rns")
        if operations != actual_operations:
            raise RuntimeError("LWE packing operation budget differs")
        responses = [response]
    elif repacking == "interleave":
        response, position, actual_operations = packing.interleave(
            seal, native, remote, evaluator, provider_encryptor, remote_keys, responses,
            stride, request[8:24], directory / "rns")
        if operations != actual_operations:
            raise RuntimeError("ciphertext repacking operation budget differs")
        positions = [(0, position(owner, coefficient)) for owner, coefficient in positions]
        responses = [response]
    # Independent client/provider secret share owners. The issuer receives no
    # plaintext input. Only the final independent benchmark oracle reconstructs.
    output = [None] * len(positions)
    phases = [(_FRAME_BYTES, len(responses) * _FRAME_BYTES)]
    conversion, minimum_noise = None, None
    session = secrets.token_bytes(32)
    for index, response in enumerate(responses):
        mask_text, mask_bytes = native.packed_embedding_mask()
        evaluator.sub_plain_inplace(response, seal.Plaintext(mask_text))
        reply = _save_frame(response, directory / "reply", _FRAME_BYTES)
        received = _load_frame(seal.Ciphertext(), local, reply, directory / "received", _FRAME_BYTES)
        noise = decryptor.invariant_noise_budget(received)
        if noise <= 0:
            raise RuntimeError("repacked response exhausted BFV noise budget")
        minimum_noise = noise if minimum_noise is None else min(noise, minimum_noise)
        decoded = seal.Plaintext()
        decryptor.decrypt(received, decoded)
        for group, (owner, coefficient) in enumerate(positions):
            if owner != index:
                continue
            client_share = decoded.data(coefficient) if coefficient < decoded.coeff_count() else 0
            provider_share = struct.unpack_from("<H", mask_bytes, 2 * coefficient)[0]
            values, stats, issue_seconds, _ = _convert(native, precision, client_share, provider_share, plan, session, group, party_local)
            issuance += issue_seconds
            if conversion is not None and stats != conversion:
                raise RuntimeError("private values changed conversion resources")
            conversion = stats
            phases.extend(tuple(pair) for pair in stats["phases"])
            output[group] = struct.unpack(f"<{len(values)//4}i", values)
        del decoded, mask_bytes, mask_text, received, reply
    context_keys = (_DEGREE * 8 * (2 if keyswitch else 1) + pk_capacity + _PARAMETER_FRAME_BYTES,
                    pk_capacity + _PARAMETER_FRAME_BYTES)
    stats = {"conversion": conversion, "phases": phases, "context_keys": context_keys,
             "galois_keys": (key_frame_bytes, key_frame_bytes), "automorphisms": operations,
             "setup_delivery": pk_capacity + _PARAMETER_FRAME_BYTES + key_frame_bytes,
             "rns_primes": 2 if keyswitch else 1, "coefficient_bits": bits}
    return [v for group in output for v in group][:shape["columns"]], stats, issuance, time.perf_counter() - started - issuance, minimum_noise


def allocation_bound(allocation, stride, count, groups, repacking):
    _, elements, _ = _packing_geometry(stride, count, groups, repacking)
    allocation += len(elements) * (2 * _DEGREE * 2 * 8 + 4096) * 8 + 8 * (1 << 20)
    if repacking == "pack_lwes":
        allocation += 4 * groups * 2 * _DEGREE * 8
    if allocation > 128 * (1 << 20):
        raise ConfigurationError("repacked embedding exceeds the 128 MiB allocation estimate")
    return allocation


_BLOCK_ROWS, _TILE_WIDTH = 256, 128


def client_work_bytes():
    # One tile's HE material and two bounded block gathers (including a copy).
    return table_allocation_bound(_BLOCK_ROWS, _TILE_WIDTH, "int8", "pack_lwes")[2] + 2 * _BLOCK_ROWS * 4096


def client_repacked_rows(ids, vocabulary, width, gather, *, binding):
    """Recover selected checkpoint codes; both block and offset stay in the SDK."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import _sealapi_cpp as seal
    import numpy as np
    from pllm import _native

    if (type(ids) is not np.ndarray or ids.dtype != np.int64 or ids.ndim != 1
            or not 1 <= ids.size <= 8 or not 1 <= width <= 4096
            or np.any(ids < 0) or np.any(ids >= vocabulary)):
        raise ValueError("repacked BFV embedding exceeds its compiled bounds")
    result = np.empty((ids.size, width), dtype=np.int8)
    with TemporaryDirectory(prefix="pllm-client-embedding-") as directory:
        scratch = Path(directory)
        for row, token in enumerate(ids):
            start = int(token) // _BLOCK_ROWS * _BLOCK_ROWS
            indices = np.arange(start, min(start + _BLOCK_ROWS, vocabulary), dtype=np.int64)
            offset = int(token) - start
            block = gather(indices)
            for column in range(0, width, _TILE_WIDTH):
                tile = block[:, column:column + _TILE_WIDTH]
                rows, features = tile.shape
                padded, polynomials, _ = table_allocation_bound(rows, features, "int8", "pack_lwes")
                texts, raw = _native.packed_embedding_table(rows, features, "int8", tile.tobytes())
                shape = json.loads(raw)
                if shape["padded_rows"] != padded or shape["polynomials"] != polynomials:
                    raise RuntimeError("repacked BFV embedding differs from preflight geometry")
                recovered, _, _, _, _ = lookup_sample(
                    seal, _native, texts, shape, "int8", offset, scratch, "pack_lwes", True, binding,
                )
                if recovered != tile[offset].tolist():
                    raise RuntimeError("repacked BFV embedding differs from checkpoint codes")
                result[row, column:column + features] = recovered
    return result
