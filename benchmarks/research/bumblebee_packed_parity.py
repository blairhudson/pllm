"""Opt-in generated SEAL parity for one owned block per encryption path."""

from hashlib import file_digest, sha256
from importlib import import_module
from importlib.machinery import ExtensionFileLoader, PathFinder
import json
import os
from pathlib import Path
from random import SystemRandom
import re
import stat
import struct
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks.research import bumblebee_blinded_phase as phase


LANES = 256
PACKED_ADDRESSES = tuple((0, lane) for lane in range(LANES))
MODES = ("symmetric_q", "public_qp_to_q")
KEY_MODULI = (*phase.DATA_MODULI, phase.SPECIAL_MODULUS)
TENSEAL_COMMIT = "c394345018f780821701771523b04f735f6a8384"
SEAL_COMMIT = "02a5c345a48281da2cdd382daec0ece02a3fae3f"
SOURCE_PROFILE = {
    "tenseal_commit": TENSEAL_COMMIT,
    "seal_commit": SEAL_COMMIT,
    "seal_build": "cmake-4.3.3-static",
    "sampler": "stock-cbd-3.2",
    "pllm_build": "uv-maturin",
}
EVIDENCE = ("seal_cmake_cache", "seal_config", "seal_archive", "seal_link", "pllm_build")
MODULES = {
    "pllm_package": "pllm", "pllm_native": "pllm._native",
    "tenseal": "tenseal", "sealapi": "tenseal.sealapi",
    "sealapi_extension": "_sealapi_cpp", "tenseal_extension": "_tenseal_cpp",
    "packing": "pllm.runtime.coefficient_repacking",
    "projection": "examples.benchmarks.qwen_bumblebee_coefficient_pair",
    "resource_runner": "examples.benchmarks.qwen_bumblebee_trained_key",
}
EXTENSIONS = ("pllm_native", "sealapi_extension", "tenseal_extension")
MIB = 1 << 20
WORK_SECONDS = 540
RETIREMENT_SECONDS = 30


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bound_file(entry, label):
    require(isinstance(entry, dict) and set(entry) == {"path", "sha256"},
            f"missing reviewed file binding: {label}")
    path = Path(entry["path"])
    require(path.is_absolute() and path.is_file() and path.resolve() == path and path.stat().st_size > 0,
            f"invalid reviewed file origin: {label}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    require(digest == entry["sha256"], f"reviewed digest mismatch: {label}")
    return path


def reviewed_build(path, expected_digest):
    # Compare external pins; the caller's digest is not link provenance.
    require(re.fullmatch("[0-9a-f]{64}", expected_digest), "missing reviewed build digest")
    require(path.is_absolute(), "reviewed build record path must be absolute")
    with path.open("rb") as stream:
        raw = stream.read(16 * 1024 + 1)
    require(len(raw) <= 16 * 1024 and sha256(raw).hexdigest() == expected_digest,
            "reviewed build record digest mismatch")
    record = json.loads(raw)
    require(isinstance(record, dict) and all(record.get(k) == v for k, v in SOURCE_PROFILE.items()),
            "unsupported build profile (requires CMake SEAL 4.3.3; Bazel 4.1.1 is excluded)")
    require(re.fullmatch("[0-9a-f]{40}", record.get("pllm_commit", "")),
            "missing reviewed PLLM source commit")
    files = record.get("files")
    require(isinstance(files, dict) and set(files) == {*EVIDENCE, *MODULES},
            "incomplete reviewed build file set")
    paths = {label: bound_file(entry, label) for label, entry in files.items()}
    cache = paths["seal_cmake_cache"].read_text()
    config = paths["seal_config"].read_text()
    for flag in ("SEAL_USE_GAUSSIAN_NOISE", "SEAL_USE_INTEL_HEXL", "BUILD_SHARED_LIBS"):
        require(re.findall(rf"^{flag}:BOOL=(.*)$", cache, re.M) == ["OFF"],
                f"unsupported reviewed CMake option: {flag}")
    require(re.findall(r'^#define SEAL_VERSION (.*)$', config, re.M) == ['"4.3.3"']
            and not re.search(r"^\s*#\s*define\s+SEAL_USE_(GAUSSIAN_NOISE|INTEL_HEXL)\b", config, re.M),
            "unsupported generated SEAL configuration")
    return record, paths


def module_spec(name):
    search_path = None
    for part in name.split("."):
        # Look up one component at a time so PathFinder can traverse
        # namespace packages without importing their parents.
        spec = PathFinder.find_spec(part, search_path)
        if spec is None:
            return None
        search_path = list(spec.submodule_search_locations or ())
    return spec


def preflight(paths):
    # Fresh standalone pytest selector. A preloaded parent can supply a
    # different package __path__, bypassing a clean PathFinder origin check.
    for name in sys.modules.copy():
        require(name not in MODULES.values() and name not in ("examples", "examples.benchmarks")
                and not name.startswith(("pllm.", "tenseal.", "_sealapi_cpp.", "_tenseal_cpp.")),
                f"already imported: {name}")
    site_dirs = {Path(sysconfig.get_path(kind)).resolve() for kind in ("purelib", "platlib")}
    package = paths["pllm_package"].parent
    require(package.name == "pllm" and package.parent in site_dirs
            and paths["packing"].parent == package / "runtime"
            and paths["pllm_native"].parent == package,
            "expected installed PLLM wheel layout; remove editable/source overlays")
    frozen = Path(__file__).resolve().parents[2]
    for label in ("projection", "resource_runner"):
        require(paths[label] == frozen.joinpath(*MODULES[label].split(".")).with_suffix(".py"),
                f"expected frozen experiment source: {label}")
    # Only top-level SEAL extensions are accepted; no package-local fallback.
    for label, name in MODULES.items():
        spec = module_spec(name)
        require(spec is not None and spec.origin and Path(spec.origin).resolve() == paths[label],
                f"unreviewed import origin: {label}")
        if label in EXTENSIONS:
            require(isinstance(spec.loader, ExtensionFileLoader), f"not a native extension: {label}")


def import_reviewed(record, label):
    module = import_module(MODULES[label])
    require(Path(module.__file__).resolve() == bound_file(record["files"][label], label),
            f"loaded import origin mismatch: {label}")
    return module


def validate_apis(seal, util, native):
    for owner, apis in (
        (util, ("NTTTables", "inverse_ntt_negacyclic_harvey")),
        (seal.Encryptor, ("encrypt", "encrypt_symmetric")),
        (seal.Ciphertext, ("dyn_array", "load")),
        (seal.SecretKey, ("data",)),
        (seal.SEALContext.ContextData, ("prev_context_data", "rns_tool")),
        (native, ("coefficient_repacking_extract", "coefficient_repacking_embed",
                  "coefficient_repacking_divide")),
    ):
        for api in apis:
            require(callable(getattr(owner, api, None)),
                    f"required reviewed API unavailable: {api}; same-linked probe may be required")


def load_reviewed_modules(record):
    for label in (*EXTENSIONS, "tenseal", "sealapi"):
        require(MODULES[label] not in sys.modules, f"already imported: {MODULES[label]}")
    try:
        # Import the pinned extensions explicitly so a wrapper's own fallback
        # cannot select a package-local extension if an initializer fails.
        extension = import_reviewed(record, "sealapi_extension")
        import_reviewed(record, "tenseal_extension")
        import_reviewed(record, "tenseal")
        seal = import_reviewed(record, "sealapi")
        import_reviewed(record, "pllm_package")
        native = import_reviewed(record, "pllm_native")
        util = extension.util
        require(seal.Ciphertext is extension.Ciphertext and seal.is_valid_for is extension.is_valid_for,
                "SEAL wrapper does not dispatch to reviewed extension")
        validate_apis(seal, util, native)
    except (AttributeError, ImportError, KeyError) as exc:
        raise ValueError("reviewed SEAL/native import or same-linked API unavailable") from exc
    return seal, util, native


def resource_quote():
    ciphertext = 2 * len(phase.DATA_MODULI) * phase.DEGREE * 8
    key_ciphertext = 2 * len(KEY_MODULI) * phase.DEGREE * 8
    parts = {
        "traced_frontier_words": LANES * ciphertext,
        "galois_key_words": (phase.DEGREE.bit_length() - 1) * 2 * key_ciphertext,
        "query_public_secret_key_and_contexts_estimate": 16 * MIB,
        "pair_trace_serialization_and_seal_pool_estimate": 64 * MIB,
        "crt_ntt_fixture_and_clear_carry_scratch_estimate": 32 * MIB,
        "four_pad_and_two_opening_words": 6 * phase.DEGREE * 16,
        "interpreter_native_libraries_and_monitor_estimate": 256 * MIB,
    }
    subtotal = sum(parts.values())
    peak = subtotal + (subtotal + 3) // 4
    return {**parts, "aggregate_peak_with_margin_estimate": peak, "host_reserve": 2 << 30}


def validate_context(seal, context):
    require(context.parameters_set() and context.using_keyswitching(), "invalid BFV context")
    first, key = context.first_context_data(), context.key_context_data()
    require(first is not None and key is not None, "missing first-data/key context")
    require(first.parms_id() == context.first_parms_id() and key.parms_id() == context.key_parms_id()
            and first.parms_id() != key.parms_id(), "unexpected first-data/key context chain")
    previous, following = first.prev_context_data(), key.next_context_data()
    require(previous is not None and previous.parms_id() == key.parms_id()
            and following is not None and following.parms_id() == first.parms_id(),
            "unexpected first-data/key context chain")
    for level, moduli in ((first, phase.DATA_MODULI), (key, KEY_MODULI)):
        parms = level.parms()
        require(parms.scheme() == seal.SCHEME_TYPE.BFV and parms.poly_modulus_degree() == phase.DEGREE
                and parms.plain_modulus().value() == phase.T
                and tuple(q.value() for q in parms.coeff_modulus()) == moduli
                and level.qualifiers().using_fast_plain_lift,
                "unexpected BFV parameters or plaintext lift")
    require(first.rns_tool().gamma().value() == phase.SEAL_GAMMA, "unexpected SEAL gamma")


def check_ciphertext(seal, context, ciphertext):
    # Pinned SEAL's is_valid_for checks BFV correction factor 1; TenSEAL
    # does not expose Ciphertext::correction_factor.
    require(ciphertext.parms_id() == context.first_parms_id() and ciphertext.size() == 2
            and ciphertext.poly_modulus_degree() == phase.DEGREE
            and ciphertext.coeff_modulus_size() == len(phase.DATA_MODULI)
            and not ciphertext.is_ntt_form() and ciphertext.scale == 1
            and seal.is_valid_for(ciphertext, context), "invalid first-data BFV ciphertext")


def copied_key(seal, util, context, secret):
    require(secret.parms_id() == context.key_parms_id() and seal.is_valid_for(secret, context),
            "invalid SEAL secret key")
    plain = secret.data()
    require(plain.is_ntt_form() and plain.coeff_count() == len(KEY_MODULI) * phase.DEGREE,
            "unexpected secret key coefficient buffer")
    limbs = []
    for i, modulus in enumerate(KEY_MODULI):
        copied = [plain[i * phase.DEGREE + j] for j in range(phase.DEGREE)]
        require(all(0 <= word < modulus for word in copied), "noncanonical NTT key limb")
        table = util.NTTTables(12, seal.Modulus(modulus))
        result = util.inverse_ntt_negacyclic_harvey(copied, table)
        require(len(result) == phase.DEGREE, "invalid inverse NTT result extent")
        # Upstream TenSEAL's named non-lazy wrapper currently calls the lazy kernel.
        residues = [word % modulus for word in result]
        require(all(word in (0, 1, modulus - 1) for word in residues), "nonternary secret coefficient")
        limbs.append(tuple(-1 if word == modulus - 1 else word for word in residues))
    require(limbs[0] == limbs[1] == limbs[2], "inconsistent secret coefficients across limbs")
    return limbs[0]


def ciphertext_limbs(ciphertext):
    data = ciphertext.dyn_array()
    n = phase.DEGREE
    require(data.size() == 4 * n, "unexpected packed RNS buffer extent")
    limbs = tuple(tuple(tuple(data[(component * 2 + limb) * n + j] for j in range(n))
                        for limb in range(2)) for component in range(2))
    require(all(0 <= word < modulus for component in limbs
                for words, modulus in zip(component, phase.DATA_MODULI, strict=True)
                for word in words), "noncanonical packed coefficient")
    return limbs


def crt(low, high):
    q0, q1 = phase.DATA_MODULI
    return low + q0 * ((high - low) * pow(q0, -1, q1) % q1)


def check_selected(limbs, secret, dots, plaintext, ceiling, rng, check):
    require(len(dots) == len(plaintext) == LANES and phase.has_rounding_margin(ceiling),
            "missing lane or analytic rounding margin")
    period = phase.Q * phase.T
    values = []
    for lane, (dot, decrypted) in enumerate(zip(dots, plaintext, strict=True)):
        check()
        value = crt(*(phase.phase_oracle(c0, c1, secret, modulus, lane)
                      for c0, c1, modulus in zip(*limbs, phase.DATA_MODULI, strict=True)))
        residual = (phase.T * value - phase.Q * dot + period // 2) % period - period // 2
        require(abs(residual) <= ceiling, f"packed error exceeds analytic envelope at lane {lane}")
        require(phase.rounding_oracle(value, phase.Q, phase.T) == dot and decrypted == dot % phase.T,
                f"dot/SEAL mismatch at lane {lane}")
        values.append(value)
    combined = [tuple(map(crt, *component)) for component in limbs]
    dealer = phase.GeneratedDealer(phase.DEGREE, phase.Q, rng)
    # Exchange pops the slot before performing any polynomial work, even on failure.
    provider, client = dealer.exchange(dealer.issue(), *combined, secret)
    for lane, (dot, value) in enumerate(zip(dots, values, strict=True)):
        check()
        left, right = provider.phase_share[lane], client.phase_share[lane]
        require((left + right) % phase.Q == value, f"blinded phase mismatch at lane {lane}")
        words, ideal = phase.carry_check(left, right)
        mask = rng.getrandbits(64)
        masked, _ = phase.carry_circuit(*words, mask)
        require(ideal == dot and (masked + mask) % phase.RING64 == dot % phase.RING64,
                f"blinded carry mismatch at lane {lane}")


def decrypted_coefficients(seal, decryptor, ciphertext, count):
    plaintext = seal.Plaintext()
    decryptor.decrypt(ciphertext, plaintext)
    require(not plaintext.is_ntt_form() and plaintext.coeff_count() <= phase.DEGREE,
            "unexpected decrypted plaintext form")
    return tuple(plaintext[i] if i < plaintext.coeff_count() else 0 for i in range(count))


def load_control_frame(ciphertext, context, frame, directory):
    # Two 4096-coefficient components at two data primes, plus 113 bytes
    # for the outer header, metadata, and nested array header/extent.
    require(len(frame) == 4 * phase.DEGREE * 8 + 113, "invalid near-half frame extent")
    load_bytes = getattr(ciphertext, "load_bytes", None)
    if callable(load_bytes):
        load_bytes(context, frame)
        return
    with TemporaryDirectory(prefix="near-half-", dir=directory) as scratch:
        private = Path(scratch)
        attrs = private.stat()
        require(attrs.st_uid == os.getuid() and stat.S_IMODE(attrs.st_mode) == 0o700,
                "near-half scratch is not private")
        path = private / "control.seal"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            require(stream.write(frame) == len(frame), "incomplete near-half frame write")
        ciphertext.load(context, str(path))
    # Leaving the context removes the bounded frame even on loader failure.


def near_half_control(pair, seal, util, directory):
    # Independent disposable key. This function never receives a packed
    # block object, key, ciphertext, or copied secret coefficients.
    context = new_context(pair, seal)
    generator = seal.KeyGenerator(context)
    control_key = generator.secret_key()
    secret = copied_key(seal, util, context, control_key)
    value = ((phase.Q + 1) // 2) * pow(phase.T, -1, phase.Q) % phase.Q
    # c1 = 1 avoids a transparent fixture. Encode c0 = value - s at index
    # zero and -s elsewhere, so phase is independently prescribed.
    c0 = [(int(i == 0) * value - word) % q for q in phase.DATA_MODULI for i, word in enumerate(secret)]
    c1 = [1] + [0] * (phase.DEGREE - 1)
    words = struct.pack(f"<{4 * phase.DEGREE}Q", *c0, *c1, *c1)

    def frame(body):
        return struct.pack("<HBBBBHQ", 0xA15E, 16, 4, 3, 0, 0, 16 + len(body)) + body

    metadata = struct.pack("<4QBQQQdQ", *context.first_parms_id(), 0, 2, phase.DEGREE, 2, 1.0, 1)
    ciphertext = seal.Ciphertext()
    load_control_frame(ciphertext, context, frame(metadata + frame(struct.pack("<Q", 4 * phase.DEGREE) + words)),
                       directory)
    check_ciphertext(seal, context, ciphertext)
    ideal = phase.rounding_oracle(value, phase.Q, phase.T) % phase.T
    decryptor = seal.Decryptor(context, control_key)
    (observed,) = decrypted_coefficients(seal, decryptor, ciphertext, 1)
    require(observed == phase.seal_rounding_model(value) != ideal, "near-half SEAL discriminator mismatch")
    return {"ideal": ideal, "seal": observed}


def new_context(pair, seal):
    parms = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parms.set_poly_modulus_degree(phase.DEGREE)
    parms.set_plain_modulus(phase.T)
    parms.set_coeff_modulus(seal.CoeffModulus.Create(phase.DEGREE, list(pair.COEFFICIENT_BITS)))
    context = pair._context(seal, parms)
    validate_context(seal, context)
    return context


def run_block(pair, packing, seal, util, native, mode, directory, check):
    check()
    activation, rows = phase.generated_packed_fixture(LANES)
    phase.check_packed_fixture(activation, rows, scale=1)
    _, _, ceiling = phase.packed_error_bound(mode)
    elements, operations = phase.packing_schedule(LANES)
    context = new_context(pair, seal)
    generator = seal.KeyGenerator(context)
    secret_key = generator.secret_key()
    secret = copied_key(seal, util, context, secret_key)
    galois = seal.GaloisKeys()
    generator.create_galois_keys(list(elements), galois)
    require(galois.parms_id() == context.key_parms_id() and seal.is_valid_for(galois, context)
            and galois.size() == len(elements)
            and all(galois.has_key(g) and len(galois.key(g)) == len(phase.DATA_MODULI) for g in elements),
            "invalid Galois key schedule")
    if mode == "public_qp_to_q":
        public = seal.PublicKey()
        generator.create_public_key(public)
        require(public.parms_id() == context.key_parms_id() and seal.is_valid_for(public, context),
                "invalid SEAL public key")
        encrypt = seal.Encryptor(context, public).encrypt
    else:
        encrypt = seal.Encryptor(context, secret_key).encrypt_symmetric
    decryptor = seal.Decryptor(context, secret_key)
    query = seal.Ciphertext()
    encrypt(pair._polynomial(seal, activation), query)
    check_ciphertext(seal, context, query)
    payload = pair.save_frame(query, directory / "encrypted", pair.CIPHERTEXT_BYTES)
    del query
    dots = tuple(sum(a * w for a, w in zip(activation, row, strict=True)) for row in rows)
    result = {}

    def capture(*args, **kwargs):
        produce = kwargs.pop("take_product")

        def take(lane):
            check()
            product = produce(lane)
            check_ciphertext(seal, context, product)
            return product

        packed, addresses, count = packing.pack_lwes_owned(*args, take_product=take, **kwargs)
        require(not result and addresses == list(PACKED_ADDRESSES) and count == operations,
                "unexpected pre-mask callback or packed address schedule")
        check_ciphertext(seal, context, packed)
        plain = decrypted_coefficients(seal, decryptor, packed, LANES)
        check_selected(ciphertext_limbs(packed), secret, dots, plain, ceiling, SystemRandom(), check)
        result.update(lanes=LANES, automorphisms=operations, local_query_frame_bytes=len(payload),
                      analytic_error_ceiling=ceiling)
        return packed, addresses, count

    pair._project_and_mask(payload, seal, native, context, galois, directory, rows, pack_owned=capture)
    require(result.get("lanes") == LANES, "missing owned pre-mask observations")
    check()
    return result


def run_reviewed(record, digest, directory, resources):
    start = monotonic()
    work_deadline = resources.clock() + WORK_SECONDS
    resources.command_deadline = work_deadline + RETIREMENT_SECONDS

    def check():
        resources.check()
        resources.remaining(work_deadline)

    check()
    seal, util, native = load_reviewed_modules(record)
    packing = import_reviewed(record, "packing")
    pair = import_reviewed(record, "projection")
    require(pair.packing is packing, "loaded projection packing binding mismatch")
    try:
        modes = {}
        for mode in MODES:
            mode_start = monotonic()
            modes[mode] = run_block(pair, packing, seal, util, native, mode, directory, check)
            modes[mode]["elapsed_seconds"] = monotonic() - mode_start
        check()
        control = near_half_control(pair, seal, util, directory)
        check()
    except (AttributeError, TypeError) as exc:
        raise ValueError("required reviewed SEAL/native API unavailable; same-linked probe may be required") from exc
    _, counts = phase.carry_circuit((0, 0, 0), (0, 0, 0), 0)
    return {
        "scope": "generated isolated same-object parity",
        "external_review_record_digest": digest, "pllm_commit": record["pllm_commit"], **SOURCE_PROFILE,
        "elapsed_seconds": monotonic() - start, "modes": modes, "separate_near_half": control,
        "peer_network_bytes": 0, "resource_estimate": resource_quote(),
        "composed_traffic_estimate_only": phase.cost_quote(counts),
    }


def execute(path, digest, scratch, output):
    record, paths = reviewed_build(path, digest)
    preflight(paths)
    runner = import_reviewed(record, "resource_runner")
    quote = resource_quote()
    policy = runner._priced_policy(quote["aggregate_peak_with_margin_estimate"], quote["host_reserve"])

    def run(resources):
        with TemporaryDirectory(prefix="packed-", dir=scratch) as directory:
            return run_reviewed(record, digest, Path(directory), resources)

    runner._controlled_report(output, policy, run)
