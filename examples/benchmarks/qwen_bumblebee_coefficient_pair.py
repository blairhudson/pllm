"""Generated Qwen layer-0 K: live BFV coefficient packing into one shared RoPE pair."""

import argparse
from contextlib import ExitStack
import json
import math
import multiprocessing
from pathlib import Path
import secrets
import struct
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks import qwen_bumblebee_linear as linear
from pllm.runtime import coefficient_repacking as packing
from pllm.runtime.framing import PREFIX, decode_frame, encode_frame
from pllm.runtime.quantization import dequantize_matmul, signed_dot_bound
from pllm.runtime.seal_frames import load_frame, save_frame

POSITION = 4
HEAD, LANE = 1, 7
HALF = linear.QWEN_HEAD_DIM // 2
PAIR = (LANE, LANE + HALF)
CHANNELS = [HEAD * linear.QWEN_HEAD_DIM + lane for lane in PAIR]
WIDTH = linear.QWEN_HIDDEN_WIDTH
MODULUS = linear.MODULUS
DEGREE = packing.DEGREE
DOT_COEFFICIENT = WIDTH - 1
COEFFICIENT_BITS = (36, 36, 37)
PACKED_ADDRESSES = [(0, 0), (0, 1)]
_, GALOIS_ELEMENTS, AUTOMORPHISMS = packing.geometry(DEGREE, len(PAIR))
PARAMS_BYTES = 512
CIPHERTEXT_BYTES = 2 * DEGREE * 8 * 2 + 4096
GALOIS_BYTES = len(GALOIS_ELEMENTS) * 2 * (2 * DEGREE * 8 * 3 + 4096) + 4096
PAIR_BYTES = len(PAIR) * linear.SHARE_DTYPE.itemsize


def _header(kind):
    return {
        "kind": kind, "positions": [POSITION], "input_shape": [1, WIDTH],
        "layout": "one_k_head_split_half_pair", "head_dim": linear.QWEN_HEAD_DIM,
        "head": HEAD, "pair": list(PAIR), "shape": [1, 1, 1, len(PAIR)],
        "coefficient_indices": [coefficient for _, coefficient in PACKED_ADDRESSES],
    }


def _open_pair_frame(data, kind, size):
    frame = decode_frame(data, max_header=linear.SHARE_HEADER_LIMIT, max_payload=size)
    if not linear._matches_generated_header(frame.header, _header(kind)) or len(frame.payload) != size:
        raise ValueError("BFV coefficient handoff disagrees with position, extent or pair")
    return frame.payload


def _receive(connection, size):
    if not connection.poll(linear.TIMEOUT):
        raise TimeoutError("BFV coefficient handoff timed out")
    return connection.recv_bytes(PREFIX.size + linear.SHARE_HEADER_LIMIT + size)


def _polynomial(seal, coefficients):
    terms = []
    for exponent in range(len(coefficients) - 1, -1, -1):
        value = int(coefficients[exponent]) % MODULUS
        if value:
            terms.append(f"{value:X}x^{exponent}" if exponent else f"{value:X}")
    return seal.Plaintext(" + ".join(terms) or "0")


def _context(seal, parameters):
    context = seal.SEALContext(parameters, True, seal.SEC_LEVEL_TYPE.TC128)
    data_moduli = context.first_context_data().parms().coeff_modulus() if context.parameters_set() else ()
    if (parameters.poly_modulus_degree() != DEGREE or parameters.plain_modulus().value() != MODULUS
            or tuple(q.bit_count() for q in parameters.coeff_modulus()) != COEFFICIENT_BITS
            or len(data_moduli) != 2 or not context.using_keyswitching()):
        raise ValueError("unsupported SEAL BFV coefficient handoff parameters")
    return context


def _pair_plan(weights, scales):
    (diagonal, cross, _), output_scales, bits, full_bound = linear._generated_rotation(weights, scales, (POSITION,))
    rotation = diagonal[:, CHANNELS], cross[:, CHANNELS], [1, 0]
    dot_bounds = 127 * np.abs(weights[CHANNELS].astype(np.int64)).sum(axis=1)
    pair_bound = int(np.max(np.abs(rotation[0]) * dot_bounds + np.abs(rotation[1]) * dot_bounds[::-1]))
    if (2 * DOT_COEFFICIENT >= DEGREE or 2 * signed_dot_bound(WIDTH, 8, 8) >= MODULUS
            or not 0 < pair_bound <= full_bound < MODULUS // 2):
        raise ValueError("BFV projection or RoPE exceeds its no-wrap bound")
    return rotation, output_scales[CHANNELS], bits, pair_bound


def _evaluate_request(request, seal, native, context, keys, directory, weights, rotation):
    payload = _open_pair_frame(request, "coefficient_query", CIPHERTEXT_BYTES)
    packed, share = _project_and_mask(payload, seal, native, context, keys, directory, weights)
    reply = save_frame(packed, directory / "reply", CIPHERTEXT_BYTES)
    rotated = linear._rotate_codes(share, *rotation).astype(linear.SHARE_DTYPE)
    return encode_frame(_header("masked_coefficient_reply"), reply), encode_frame(
        _header("rotated_provider_pair"), rotated.tobytes(),
    )


def _project_and_mask(payload, seal, native, context, keys, directory, weights, *, pack_owned=None):
    """Pack one row's dot products in channel order and split them into BFV shares."""
    count = len(weights)
    padded, _, expected_operations = packing.geometry(DEGREE, count)
    if count < 2 or padded != count:
        raise ValueError("keyless projection requires a power-of-two channel count")
    query = load_frame(seal.Ciphertext(), context, payload, directory / "query", CIPHERTEXT_BYTES)
    if query.size() != 2 or query.parms_id() != context.first_parms_id() or query.is_ntt_form():
        raise ValueError("expected a fresh size-two BFV ciphertext in coefficient form")
    evaluator = seal.Evaluator(context)
    def project(row):
        product = seal.Ciphertext()
        evaluator.multiply_plain(query, _polynomial(seal, row[::-1]), product)
        return product

    header, path = payload[8:24], directory / "rns"
    # A power of two needs no public encryptor for padding.
    if pack_owned is None:
        products = [project(row) for row in weights]
        packed, addresses, operations = packing.pack_lwes(
            seal, native, context, evaluator, None, keys, products,
            [(owner, DOT_COEFFICIENT) for owner in range(count)], header, path,
        )
    else:
        next_lane = 0

        def take_product(lane):
            nonlocal next_lane, query
            if lane != next_lane or lane >= count:
                raise ValueError("owned projection requested an out-of-order product")
            product = project(weights[lane])
            next_lane += 1
            if next_lane == count:
                query = None
            return product

        packed, addresses, operations = pack_owned(
            seal, native, context, evaluator, keys, count=count, take_product=take_product,
            coefficient=DOT_COEFFICIENT, header=header, path=path,
        )
        if next_lane != count:
            raise RuntimeError("owned projection did not consume every product")
    if addresses != [(0, i) for i in range(count)] or operations != expected_operations:
        raise RuntimeError("native PackLWEs disagrees with the expected coefficient schedule")
    mask = [secrets.randbelow(MODULUS) for _ in range(DEGREE)]
    evaluator.sub_plain_inplace(packed, _polynomial(seal, mask))
    return packed, np.array([mask[:count]], dtype=np.int64)


def _provider(connection, terminal):
    from tenseal import sealapi as seal
    from pllm import _native as native

    with connection, terminal, TemporaryDirectory(prefix="pllm-coefficient-provider-") as directory:
        directory = Path(directory)
        parameters = load_frame(
            seal.EncryptionParameters(seal.SCHEME_TYPE.BFV), None, _receive(connection, PARAMS_BYTES),
            directory / "parameters", PARAMS_BYTES,
        )
        context = _context(seal, parameters)
        keys = load_frame(
            seal.GaloisKeys(), context, _receive(connection, GALOIS_BYTES), directory / "galois", GALOIS_BYTES,
        )
        weights, scales = linear._generated_key_weights(np.random.default_rng(712))
        rotation, *_ = _pair_plan(weights, scales)
        reply, share = _evaluate_request(
            _receive(connection, CIPHERTEXT_BYTES), seal, native, context, keys, directory, weights[CHANNELS], rotation,
        )
        connection.send_bytes(reply)
        terminal.send_bytes(share)


def _decrypt_and_rotate(reply, seal, context, decryptor, directory, rotation):
    payload = _open_pair_frame(reply, "masked_coefficient_reply", CIPHERTEXT_BYTES)
    pair, budget = _decrypt_coefficients(payload, seal, context, decryptor, directory, len(PAIR))
    return linear._rotate_codes(pair, *rotation), budget


def _decrypt_coefficients(payload, seal, context, decryptor, directory, count):
    masked = load_frame(seal.Ciphertext(), context, payload, directory / "masked", CIPHERTEXT_BYTES)
    budget = decryptor.invariant_noise_budget(masked)
    if budget <= 0:
        raise RuntimeError("masked coefficient projection exhausted its BFV noise budget")
    decoded = seal.Plaintext()
    decryptor.decrypt(masked, decoded)
    share = np.array([[
        decoded.data(coefficient) if coefficient < decoded.coeff_count() else 0
        for coefficient in range(count)
    ]], dtype=np.int64)
    return share, budget


def _terminal_codes(rotated_client, provider_frame):
    payload = _open_pair_frame(provider_frame, "rotated_provider_pair", PAIR_BYTES)
    provider = np.frombuffer(payload, dtype=linear.SHARE_DTYPE).reshape(1, len(PAIR))
    for share in (rotated_client, provider):
        if (share.shape != (1, len(PAIR)) or share.dtype.kind not in "iu"
                or np.any(share < 0) or np.any(share >= MODULUS)):
            raise ValueError("invalid rotated coefficient pair residues")
    signed = (rotated_client.astype(np.int64) + provider) % MODULUS
    signed[signed > MODULUS // 2] -= MODULUS
    return signed


def _check_codes(signed, activation, weights, activation_scale, scales, output_scales, bits, bound):
    """Independent signed scalar dots and split-half rotation; no HE layout or share math."""
    rows = weights.tolist()
    dots = [sum(a * w for a, w in zip(activation.tolist(), row, strict=True)) for row in rows]
    bounds = [127 * sum(map(abs, row)) for row in rows]
    angle = POSITION / linear.QWEN_THETA ** (LANE / HALF)
    cosine, sine = math.cos(angle), math.sin(angle)
    pair_scale = max(scales)
    unit = 1 << bits
    expected, scaled, oracle_bounds = [], [], []
    for index, partner, signed_sine in ((0, 1, -sine), (1, 0, sine)):
        diagonal = round(cosine * scales[index] / pair_scale * unit)
        cross = round(signed_sine * scales[partner] / pair_scale * unit)
        expected.append(diagonal * dots[index] + cross * dots[partner])
        scaled.append(expected[-1] * activation_scale * pair_scale / unit)
        oracle_bounds.append(abs(diagonal) * bounds[index] + abs(cross) * bounds[partner])
    if bound != max(oracle_bounds) or 2 * bound >= MODULUS or not np.all(output_scales == pair_scale / unit):
        raise ValueError("coefficient pair RoPE scale or no-wrap bound disagrees with scalar oracle")
    np.testing.assert_array_equal(signed, [expected])
    np.testing.assert_array_equal(dequantize_matmul(signed, [activation_scale], output_scales), [scaled])


def benchmark():
    from tenseal import sealapi as seal

    rng = np.random.default_rng(712)
    weights, scales = linear._generated_key_weights(rng)
    # Keep the same generated cached-decode row as the tiled experiment.
    rng.integers(-127, 128, size=(4, WIDTH), dtype=np.int8)
    activation = rng.integers(-127, 128, size=WIDTH, dtype=np.int8)
    activation_scale = 2.0 ** -(5 + POSITION % 3)
    rotation, output_scales, bits, bound = _pair_plan(weights, scales)
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.Create(DEGREE, list(COEFFICIENT_BITS)))
    parameters.set_plain_modulus(MODULUS)
    local = _context(seal, parameters)
    keygen = seal.KeyGenerator(local)
    public, galois = seal.PublicKey(), seal.GaloisKeys()
    keygen.create_public_key(public)
    keygen.create_galois_keys(list(GALOIS_ELEMENTS), galois)
    query = seal.Ciphertext()
    seal.Encryptor(local, public).encrypt(_polynomial(seal, activation), query)
    spawn = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="pllm-coefficient-client-")))
        connection, child, terminal, sender = (
            stack.enter_context(pipe) for pipe in (*spawn.Pipe(), *spawn.Pipe(duplex=False))
        )
        parameter_frame = save_frame(parameters, directory / "parameters", PARAMS_BYTES)
        galois_frame = save_frame(galois, directory / "galois", GALOIS_BYTES)
        query_frame = save_frame(query, directory / "query", CIPHERTEXT_BYTES)
        request = encode_frame(_header("coefficient_query"), query_frame)
        process = spawn.Process(target=_provider, args=(child, sender))
        process.start()
        child.close()
        sender.close()
        try:
            for frame in (parameter_frame, galois_frame, request):
                connection.send_bytes(frame)
            reply = _receive(connection, CIPHERTEXT_BYTES)
            decryptor = seal.Decryptor(local, keygen.secret_key())
            rotated_client, noise_bits = _decrypt_and_rotate(reply, seal, local, decryptor, directory, rotation)
            provider_frame = _receive(terminal, PAIR_BYTES)
            signed = _terminal_codes(rotated_client, provider_frame)
            _check_codes(signed, activation, weights[CHANNELS], activation_scale, scales[CHANNELS],
                         output_scales, bits, bound)
            process.join(linear.TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV coefficient provider did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    reply_payload = _open_pair_frame(reply, "masked_coefficient_reply", CIPHERTEXT_BYTES)
    return {
        "model": linear.MODEL, "shape_revision": linear.REVISION, "projection": "layer 0 K",
        "execution": "live local keyless provider (SEAL BFV and native PLLM PackLWEs); clear scalar oracle only",
        "scope": "One generated decode row and one split-half pair; no full K, coefficient-to-slot conversion, "
                 "distributed OT, or circuit-privacy qualification.",
        "layout": _header("masked_coefficient_reply"),
        "activation_coefficients": [0, DOT_COEFFICIENT],
        "activation_extent": "Checked metadata; encrypted support is set by the generated client, not proven.",
        "weight_coefficients": "reversed across the same extent",
        "dot_addresses_before_pack": [[owner, DOT_COEFFICIENT] for owner in range(len(PAIR))],
        "dot_addresses_after_pack": PACKED_ADDRESSES,
        "bfv_degree": DEGREE, "plaintext_modulus": MODULUS, "coefficient_modulus_bits": COEFFICIENT_BITS,
        "automorphisms": AUTOMORPHISMS, "masked_coefficients": DEGREE, "masked_reply_noise_bits": noise_bits,
        "rotation_fraction_bits": bits, "public_signed_pair_bound": bound,
        "activation_scale": activation_scale, "weight_scales": scales[CHANNELS].tolist(),
        "rotated_output_weight_scales": output_scales.tolist(), "exact_terminal_codes": signed[0].tolist(),
        "traffic": {
            "scope": "Local IPC application payloads, including framing and padding; excludes Pipe transport overhead.",
            "client_to_provider_setup_bytes": len(parameter_frame) + len(galois_frame),
            "client_to_provider_query_bytes": len(request),
            "provider_to_client_masked_reply_bytes": len(reply),
            "provider_to_terminal_rotated_share_bytes": len(provider_frame),
            "total_application_bytes": sum(map(len, (parameter_frame, galois_frame, request, reply, provider_frame))),
            "serialized_seal_bytes_before_padding": {
                name: struct.unpack_from("<Q", frame)[0]
                for name, frame in (("parameters", parameter_frame), ("galois_keys", galois_frame),
                                    ("query", query_frame), ("masked_reply", reply_payload))
            },
        },
        "observers": {
            "provider": "Generated public W8 weights and RoPE plan, public parameters/Galois keys, "
                        "encrypted coefficients and its own CSPRNG mask; no secret key or plaintext activation supplied.",
            "client": "Activation, secret key, one full masked decrypted polynomial and its own rotated share.",
            "terminal": "Trusted local harness (client process) combines rotated shares only; "
                        "independent clear oracle checks synthetic fixture at the terminal boundary.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
