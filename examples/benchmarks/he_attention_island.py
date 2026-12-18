"""Bounded generated SEAL CKKS attention; run with uv run --no-sync.

    python -m examples.benchmarks.he_attention_island --output target/he-attention.json

Four independent two-feature heads with scalar V, two prefill rows and two
decode rows. Packed heads occupy distinct SIMD lanes; K/V are token-addressed
ciphertexts, not a sequence-diagonal cache. No intermediate openings.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_setup_amortization import transfer_floor
from pllm.runtime import ckks_reference as ckks
from pllm.runtime.ckks_softmax import reciprocal
from pllm.runtime.seal_frames import save_frame


HEADS = 4
PREFILL = 2
POSITIONS = 4
# QK (1), exponent (2), average (1), reciprocal (2), public scaling (1), AV product (1).
DEPTH = 8
BOUND = 0.25
CKKS_ATOL = 1e-5
EXP_ATOL = 3e-4
PROFILE = dict(depth=DEPTH, rotation_steps=(), relinearization=True, live_ciphertexts=24)
# Same public setup and numerics in every arm. Epoch count changes only when
# cold setups are requested (independent keys and fresh full-prefix encryption).
ARMS = {
    "unpacked-retransmit": (False, False, False),
    "unpacked-resident": (False, True, False),
    "packed-retransmit": (True, False, False),
    "packed-resident": (True, True, False),
    "packed-cold": (True, False, True),
}
_TAG = struct.Struct("<8s32s32sQBBB")


def fixture():
    q, k, v = np.random.default_rng(42).integers(-8, 9, (3, POSITIONS, HEADS, 2)) / 32
    return q, k, v[..., 0]


def checked_fixture(q, k, v):
    for values, shape in (
        (q, (POSITIONS, HEADS, 2)), (k, (POSITIONS, HEADS, 2)), (v, (POSITIONS, HEADS)),
    ):
        if values.shape != shape or not np.isfinite(values).all() or np.max(np.abs(values)) > BOUND:
            raise ValueError("fixture exceeds admitted finite shape or operand range")


def oracle(q, k, v, position, *, exact, omit=()):
    visible = [index for index in range(position + 1) if index not in omit]
    score = np.einsum("hd,thd->th", q[position], k[visible]) / math.sqrt(2)
    weight = np.exp(score) if exact else (1 + score / 4) ** 4
    return np.sum(weight * v[visible], axis=0) / np.sum(weight, axis=0)


def evaluate(arithmetic, query, query_second, rows):
    # Clear client scales Q by 1/(4 sqrt(2)), independent of values. The same
    # formula as NEXUS repeated squaring, with two instead of eight squares.
    # |score| <= 2 * (1/4)^2 / sqrt(2); all average weights are in
    # [(1-score_bound/4)^4, (1+score_bound/4)^4]. Two reciprocal iterations
    # leave |1-average_weight|^4 relative residual (< 8e-5).
    weights = []
    for k_first, k_second, _ in rows:
        dot = arithmetic.sum_products(((query, k_first), (query_second, k_second)))
        base = arithmetic.add_plain(dot, 1.0)
        square = arithmetic.multiply(base, base)
        weights.append(arithmetic.multiply(square, square))
    total = weights[0]
    for weight in weights[1:]:
        total = arithmetic.add(total, weight)
    average = arithmetic.multiply_plain(total, 1 / len(rows))
    inverse = reciprocal(arithmetic, average, 2)
    # Apply the public 1/n to the reciprocal before the final product.
    inverse = arithmetic.multiply_plain(inverse, 1 / len(rows))
    numerator = arithmetic.sum_products(
        (weight, row[2]) for weight, row in zip(weights, rows, strict=True)
    )
    return arithmetic.multiply(numerator, inverse)


def _tag(side, position, row, axis):
    return _TAG.pack(b"HEISLD01", side.session, side.binding, side.next_ordinal - 1, position, row, axis)


def auxiliary(client, position, row, axis, values):
    return _tag(client, position, row, axis) + client.encrypt_frame(values)


@dataclass
class Island:
    provider: ckks.Provider
    position: int
    resident: bool
    stop: int
    cache: tuple = ()

    def retire(self):
        self.cache = ()
        self.provider.retire()

    def step(self, position, query, second, kv):
        try:
            if not self.provider.alive:
                raise ValueError("attention epoch retired")
            if type(position) is not int or position != self.position or not 0 <= position < self.stop:
                raise ValueError("attention position differs from admitted next position")
            first = len(self.cache)
            if (self.resident and first != position) or len(kv) != position + 1 - first:
                raise ValueError("attention cache length or append extent differs")

            def load(frame, row, axis):
                if frame[:_TAG.size] != _tag(self.provider, position, row, axis):
                    raise ValueError("attention input epoch, profile, position or operand differs")
                return self.provider.load_input(memoryview(frame)[_TAG.size:])

            def operation(arithmetic, encrypted_query):
                nonlocal staged
                query_second = load(second, position, 3)
                staged = self.cache + tuple(
                    (load(key_first, row, 0), load(key_second, row, 1), load(value, row, 2))
                    for row, (key_first, key_second, value) in enumerate(kv, first)
                )
                return evaluate(arithmetic, encrypted_query, query_second, staged)

            staged = ()
            response = self.provider.evaluate(query, operation)
            self.position += 1
            if self.provider.alive and self.resident and self.position < self.stop:
                self.cache = staged
            else:
                self.cache = ()
            return response
        except BaseException:
            self.retire()
            raise


def binding(lanes, resident, start, stop):
    if (type(lanes) is not int or lanes not in (1, HEADS)
            or type(resident) is not bool or type(start) is not int or type(stop) is not int
            or not 0 <= start < stop <= POSITIONS or (resident and start != 0)):
        raise ValueError("attention layout or position extent outside profile")
    return sha256(f"pllm/seal-attention-island/v1:{lanes}:{resident}:{start}:{stop}".encode()).digest()


def _setup(seal, native, directory, lanes, resident, start, stop, *, bundles=1):
    queries = (stop - start) * bundles
    client, frames, meta = ckks.setup_client(
        seal, native, directory, queries=queries,
        binding=binding(lanes, resident, start, stop), **PROFILE,
    )
    started = perf_counter()
    provider = ckks.import_provider(
        seal, directory, client.parameters, client.session, client.binding, queries,
        lambda name, size: frames.pop(name),
    )
    meta["provider_import_seconds"] = perf_counter() - started
    return client, Island(provider, start, resident, stop), meta


def _inputs(client, fixture_values, heads, position, first):
    q, k, v = fixture_values
    q = q[position, heads] / (4 * math.sqrt(2))
    request = client.request(q[:, 0].tolist())
    second = auxiliary(client, position, position, 3, q[:, 1].tolist())
    rows = [
        tuple(auxiliary(client, position, row, axis, values.tolist())
              for axis, values in enumerate((k[row, heads, 0], k[row, heads, 1], v[row, heads])))
        for row in range(first, position + 1)
    ]
    return request, second, rows


def _step(client, island, fixture_values, heads, position, outputs):
    started = perf_counter()
    request, second, rows = _inputs(
        client, fixture_values, heads, position, position if island.resident else 0,
    )
    encrypt_seconds = perf_counter() - started
    arithmetic = island.provider.arithmetic
    before = arithmetic.counts.copy()
    started = perf_counter()
    reply = island.step(position, request, second, rows)
    evaluate_seconds = perf_counter() - started
    started = perf_counter()
    decoded = np.asarray(client.receive(reply, output_depth=DEPTH))
    decrypt_seconds = perf_counter() - started
    outputs[position, heads] = decoded[:heads.stop - heads.start]
    padding_error = np.max(np.abs(decoded[heads.stop - heads.start:]))
    if padding_error > CKKS_ATOL:
        raise ValueError("generated encrypted attention leaked into padding lanes")
    return {
        "position": position, "phase": "prefill" if position < PREFILL else "decode",
        "kv_rows_uploaded": len(rows), "kv_upload_bytes": sum(len(frame) for row in rows for frame in row),
        "request_bytes": len(request) + len(second) + sum(len(frame) for row in rows for frame in row),
        "reply_bytes": len(reply), "client_encrypt_seconds": encrypt_seconds,
        "import_evaluate_reply_seconds": evaluate_seconds, "client_decrypt_seconds": decrypt_seconds,
        "operations": dict(arithmetic.counts - before), "padding_max_abs": float(padding_error),
        "resident_ciphertexts_after_reply": 3 * len(island.cache),
        "resident_frame_capacity_bytes_after_reply": (
            3 * len(island.cache) * client.parameters["ciphertext_frame_bytes"]
        ),
    }


def _models(fixture_values, outputs):
    result = {}
    for name, exact, atol in (("polynomial", False, CKKS_ATOL), ("exp_softmax", True, EXP_ATOL)):
        expected = np.stack([
            oracle(*fixture_values, position, exact=exact) for position in range(POSITIONS)
        ])
        error = float(np.max(np.abs(outputs - expected)))
        if not math.isfinite(error) or error > atol:
            raise ValueError(f"{name} plaintext attention parity failed: {error} > {atol}")
        result[name] = {"max_abs_error": error, "atol": atol}
    stale = oracle(*fixture_values, POSITIONS - 1, exact=True, omit=(PREFILL,))
    stale_difference = float(np.max(np.abs(outputs[-1] - stale)))
    if stale_difference <= 10 * EXP_ATOL:
        raise ValueError("fixture does not distinguish loss of the first append")
    result["stale_prefix_max_abs_difference"] = stale_difference
    return result


def _native():
    import _sealapi_cpp as seal
    from pllm import _native as native

    return seal, native


def run_arm(name):
    packed, resident, cold = ARMS[name]
    fixture_values = fixture()
    checked_fixture(*fixture_values)
    seal, native = _native()
    outputs = np.empty((POSITIONS, HEADS))
    calls, setups = [], []
    ordered_transfer_seconds = 0.0
    operations = Counter()
    schedule = [(0, PREFILL), *((i, i + 1) for i in range(PREFILL, POSITIONS))] if cold else [(0, POSITIONS)]
    started = perf_counter()
    lanes = HEADS if packed else 1
    for start, stop in schedule:
        with TemporaryDirectory() as path:
            client, island, meta = _setup(seal, native, Path(path), lanes, resident, start, stop,
                                          bundles=HEADS // lanes)
            try:
                sizes = meta["setup_frame_bytes"]
                setup_bytes = sum(sizes.values())
                setups.append({
                    "position_start": start, "position_stop": stop,
                    "head_bundles": HEADS // lanes, "public_frame_bytes": sizes,
                    "client_keygen_serialization_seconds": meta["setup_seconds"],
                    "provider_import_seconds": meta["provider_import_seconds"],
                })
                ordered_transfer_seconds += transfer_floor([("client", "evaluator", setup_bytes)])
                for head in range(0, HEADS, lanes):
                    if head:
                        island = Island(island.provider, start, resident, stop)
                    heads = slice(head, head + lanes)
                    for position in range(start, stop):
                        call = _step(client, island, fixture_values, heads, position, outputs)
                        call["head_start"] = head
                        calls.append(call)
                        operations.update(call["operations"])
                        ordered_transfer_seconds += (
                            transfer_floor([("client", "evaluator", call["request_bytes"])])
                            + transfer_floor([("evaluator", "client", call["reply_bytes"])])
                        )
                    if island.cache:
                        raise ValueError("bounded attention cache survived its head bundle")
                if client.alive or island.provider.alive:
                    raise ValueError("bounded attention epoch did not retire")
            finally:
                client.retire()
                island.retire()
            del client, island
    elapsed = perf_counter() - started
    return {
        "name": name, "packed": packed, "resident_kv": resident, "fresh_epoch_per_decode": cold,
        "comparisons": _models(fixture_values, outputs), "outputs": outputs.tolist(),
        "local_elapsed_seconds": elapsed, "setups": setups, "calls": calls,
        "public_setup_bytes": sum(sum(setup["public_frame_bytes"].values()) for setup in setups),
        "online_upload_bytes": sum(call["request_bytes"] for call in calls),
        "online_download_bytes": sum(call["reply_bytes"] for call in calls),
        "decode_kv_upload_bytes": sum(call["kv_upload_bytes"] for call in calls if call["phase"] == "decode"),
        "operations": dict(operations), "parameters": meta["parameters"],
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "estimated_payload_only_ordered_seconds": ordered_transfer_seconds,
    }


def _expect_rejection(action, message):
    try:
        action()
    except ValueError as error:
        if message not in str(error):
            raise
        return str(error)
    raise AssertionError(f"expected rejection containing {message!r}")


def negative_controls():
    seal, native = _native()
    results = {}
    values = fixture()
    with TemporaryDirectory() as path:
        directory = Path(path)
        # Native parameter admission, before key generation.
        results["depth_overflow"] = _expect_rejection(
            lambda: native.ckks_parameters(9, 0, True, PROFILE["live_ciphertexts"]), "geometry",
        )
        for label in ("epoch", "profile", "position", "stale", "query_replay", "extent", "retired"):
            client, island, _ = _setup(seal, native, directory, HEADS, True, 0, 2)
            try:
                first = _inputs(client, values, slice(HEADS), 0, 0)
                if label in ("stale", "query_replay", "retired"):
                    reply = island.step(0, *first)
                    client.receive(reply, DEPTH)
                    second = _inputs(client, values, slice(HEADS), 1, 1)
                    if label == "stale":
                        action = lambda: island.step(1, second[0], second[1], first[2])
                        message = "operand differs"
                    elif label == "query_replay":
                        action = lambda: island.step(1, first[0], *second[1:])
                        message = "context, sequence or shape differs"
                    else:
                        client.receive(island.step(1, *second), DEPTH)
                        action = lambda: island.step(1, *second)
                        message = "epoch retired"
                elif label in ("epoch", "profile"):
                    # Mutate just the public epoch or plan ID of a real encrypted
                    # query. Keep size, depth, and sequence completely valid.
                    start = 8 if label == "epoch" else 40
                    frame = bytearray(first[0])
                    frame[start] ^= 1
                    action = lambda: island.step(0, bytes(frame), *first[1:])
                    message = "context, sequence or shape differs"
                elif label == "position":
                    action = lambda: island.step(1, *first)
                    message = "next position"
                else:
                    action = lambda: island.step(0, first[0], first[1], first[2] * 2)
                    message = "append extent"
                results[label] = _expect_rejection(action, message)
                if island.provider.alive or island.cache:
                    raise ValueError(f"{label} did not burn evaluator state")
            finally:
                client.retire()
                island.retire()
            del client, island

        # Real serialized BFV parameters through the same CKKS import path.
        parameters = json.loads(native.ckks_parameters(
            DEPTH, 0, True, PROFILE["live_ciphertexts"],
        ))["parameters"]
        bfv = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
        bfv.set_poly_modulus_degree(parameters["degree"])
        bfv.set_coeff_modulus(seal.CoeffModulus.BFVDefault(parameters["degree"], seal.SEC_LEVEL_TYPE.TC128))
        bfv.set_plain_modulus(65537)
        wire = save_frame(bfv, directory / "bfv", 512)

        def read_parameters(name, size):
            if name != "parameters":
                raise AssertionError("incompatible scheme reached key import")
            return wire

        results["bfv_parameters_in_ckks_import"] = _expect_rejection(
            lambda: ckks.import_provider(
                seal, directory, parameters, bytes(32), bytes(32), 1, read_parameters,
            ), "parameters differ",
        )
    return results


def _compare_arms(arms):
    reference = np.asarray(arms[0]["outputs"])
    for arm in arms:
        error = float(np.max(np.abs(reference - arm["outputs"])))
        if not math.isfinite(error) or error > CKKS_ATOL:
            raise ValueError("encrypted attention comparison arms disagree")
        arm["cross_arm_max_abs"] = error
    by_name = {arm["name"]: arm for arm in arms}
    for layout in ("packed", "unpacked"):
        retransmit, resident = (by_name[f"{layout}-{mode}"] for mode in ("retransmit", "resident"))
        for field in ("public_setup_bytes", "online_download_bytes", "operations"):
            if retransmit[field] != resident[field]:
                raise ValueError(f"cache residency changed fixed comparison field {field}")
        if (resident["decode_kv_upload_bytes"] >= retransmit["decode_kv_upload_bytes"]
                or resident["online_upload_bytes"] >= retransmit["online_upload_bytes"]):
            raise ValueError("cache residency did not omit retransmitted K/V")
    packed, unpacked, cold = (by_name[name] for name in (
        "packed-retransmit", "unpacked-retransmit", "packed-cold",
    ))
    if packed["public_setup_bytes"] != unpacked["public_setup_bytes"]:
        raise ValueError("packing comparison must hold public setup delivery fixed")
    for field in ("online_upload_bytes", "online_download_bytes", "operations"):
        if packed[field] != cold[field]:
            raise ValueError(f"key reuse changed fixed comparison field {field}")
    if cold["public_setup_bytes"] != 3 * packed["public_setup_bytes"]:
        raise ValueError("cold setup did not deliver public material in all three epochs")
    for opcode, count in packed["operations"].items():
        if HEADS * count != unpacked["operations"][opcode]:
            raise ValueError(f"packed arithmetic did not share {opcode} across heads")


def benchmark():
    def child(args):
        return json.loads(subprocess.run(
            [sys.executable, "-m", "examples.benchmarks.he_attention_island", *args],
            check=True, stdout=subprocess.PIPE, text=True, timeout=180,
        ).stdout)

    arms = [child(["--arm", name]) for name in ARMS]
    _compare_arms(arms)
    return {
        "scope": "local generated SEAL TC128; all arms run independently, no WAN measurement",
        "workload": {"heads": HEADS, "qk_features": 2, "v_features": 1, "prefill": PREFILL,
                     "decode": POSITIONS - PREFILL, "operand_bound": BOUND},
        "largest_admitted_cell": "four heads packed in one ciphertext lane bundle, four causal positions, eight levels",
        "rss_scope": "isolated arm lifetime peak including Python, native pools, setup and online; "
                     "native allocation quote is not a process peak bound",
        "wire_scope": "serialized padded frames; no transport, handshake or retransmission overhead",
        "estimate_scope": "ordered payload-only estimate at shared 100 Mbps down / 40 Mbps up per party; excludes RTT and compute",
        "source_audit": {
            "CacheMir": "OpenFHE resident-refresh control appends encrypted K/V but still sends fixed-size "
                        "padded ciphertexts on decode; this token-addressed layout instead drops old frames",
            "NEXUS": "same repeated-squaring formula with a smaller power and input range; no NEXUS bootstrap",
            "THOR": "native generated packed attention-refresh uses a THOR polynomial and OpenFHE refresh; "
                    "this cell does neither",
            "BumbleBee": "BFV/wide-share handoff needs an explicit private share-to-CKKS conversion; "
                         "live SEAL CKKS import rejects serialized BFV parameters",
            "Q54 Compact48": "native K4 role uses a pinned OpenFHE context and staged rotation registry; "
                              "smaller q54_precision.cpp control starts after attention",
            "prior_amortization": "same-epoch SEAL series previously evaluated generated squares; historical "
                                  "Q54 Compact48 delivery/reload counts are from plan accounting",
        },
        "missing_bridges": [
            "No SEAL/OpenFHE context, key, packing or ciphertext conversion. Carrying resident state into "
            "a fresh epoch needs compatible key switching or authorized re-encryption, not a key-cache hit.",
            "No private BFV/share-to-CKKS bridge or compatible key epoch shared with Compact48.",
            "No authenticated remote service, rotation-packed sequence cache, projection, bootstrap, model "
            "checkpoint, trained token feedback, or full-response qualification.",
        ],
        "arms": arms, "negative_controls": child(["--controls"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--controls", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arm:
        report = run_arm(args.arm)
    elif args.controls:
        report = negative_controls()
    else:
        report = benchmark()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
