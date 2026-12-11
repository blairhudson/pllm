"""Full-width 1+2 metadata or scalar qualification; no execution authority."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from importlib.util import spec_from_file_location
from pathlib import Path


SCALAR_PYTHON_FLAGS = ("-IBS", "-X", "pycache_prefix=/dev/null")
SCALAR_RESULT_BYTES = 8192
SCALAR_STDLIB = "b802817d6d1e28c67061e1f769b14975f99c9ce172c40424459943b26e58956b"
SCALAR_DEPENDENCIES = "a3645f46f130d7d124f841bab6d90b2c568582ce99fbd7fc6b82dc2a48c76817"
SCALAR_FIXTURES = frozenset({
    "attest_publisher_header", "run_publisher_header", "supervised_quote", "metadata_quote",
    "qualification_frames", "qualification_plan", "run_supervised_quote",
})
SCALAR_SOURCE_BINDING = "independently_pinned_source_only"
SCALAR_DISK_FIELDS = (
    "source_three_owners_bytes", "tape_per_holder_bytes",
    "request_disk_with_reserve_bytes", "observed_free_disk_bytes",
)
PARENT_REFUSAL_SCHEMA = "pllm.fss.scalar-parent-refusal.v1"


def _import_tree_digest(root):
    """Bind installed paths and bytes; cache directories are unreachable under -X."""
    if not root.is_dir() or root.resolve() != root:
        raise ValueError("qualification import root differs")
    digest = hashlib.sha256()
    for directory, dirs, files in os.walk(root, onerror=_raise_walk_error):
        directory = Path(directory)
        dirs[:] = sorted(name for name in dirs if name != "__pycache__")
        for name in sorted(dirs + files):
            path = directory / name
            mode = path.lstat().st_mode
            digest.update(os.fsencode(path.relative_to(root)) + b"\0")
            if stat.S_ISDIR(mode):
                digest.update(b"d")
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    digest.update(b"f" + hashlib.file_digest(stream, "sha256").digest())
            else:
                raise ValueError("qualification import entry differs")
    return digest.hexdigest()


def _raise_walk_error(error):
    raise error


class _ScalarFixtureImports:
    def __init__(self, directory):
        self.directory = directory

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in SCALAR_FIXTURES:
            return None
        source = self.directory / (fullname + ".py")
        if not stat.S_ISREG(source.lstat().st_mode):
            raise ImportError("qualification fixture source differs")
        return spec_from_file_location(fullname, source)


def _verify_scalar_imports(environment):
    # Startup itself relies on the externally frozen interpreter and stdlib.
    # Refuse changes to either import tree before loading wheel/fixture code.
    base = Path(sys.base_prefix) / "lib"
    stdlib = base / "python3.13"
    archive = base / "python313.zip"
    paths = (archive, stdlib, stdlib / "lib-dynload")
    if (not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode
            or sys.pycache_prefix != "/dev/null" or "site" in sys.modules
            or tuple(Path(path).resolve() for path in sys.path) != paths
            or os.path.lexists(archive)):
        raise ValueError("qualification scalar startup differs")
    sys.path[:] = list(map(str, paths))
    dependencies = environment / "lib/python3.13/site-packages"
    if (_import_tree_digest(stdlib) != SCALAR_STDLIB
            or _import_tree_digest(dependencies) != SCALAR_DEPENDENCIES):
        raise ValueError("qualification import tree pin differs")

# Independent expectations: reviewed Qwen2 storage/rotary semantics and the
# historical df885bd0 geometry quote with numeric RMS epsilon (lowered to
# "1e-6"). Quoted "0.000001" adds four owned bytes per RMS op in both graphs.
# The exact-config native executable must match these totals.
ATTESTED_STORAGE = "2f6d91260112711a31ddfe8cd51c2b1fb6268862a57edd5f0a21848138893cb8"
MANIFEST = "c8bce91099d732ff8abab46b87e119946a67b1652e6bff6447b9c378959b0e3c"
TENSOR_LAYOUT = "6ec9ca5cd4b39874fbff4717355eb3542f033391a0a301957295bca70ac46db7"
ROTARY = "0d057add69453c97e0cd97aa293ecdfbdc80db10dca05913190d4ec656254bf3"
TOTALS = {
    "source_disk_bytes": 3_973_580_800,
    "ingestion_peak_bound": 16_708_449,
    "compile_prepare_peak_bound": 46_134_985,
    "scan_allocation_cap": 64 << 20,
    "work_limit": 1 << 38,
}
METADATA_PEAK_ESTIMATE = 96 << 20
SELECTOR = "fss_decoder::transport::tests::exact_energy_completion::quote_adapter::supervised"
RESOURCE_FIELDS = (
    "sampled_peak_aggregate_rss_bytes", "minimum_available_bytes",
    "maximum_swap_used_growth_bytes", "maximum_swapout_growth_bytes",
)
# Independent source-only oracle. The generated Program digest remains
# schema-only; it is neither the semantic plan nor the ordinary Program pin.
SCALAR_COMMITMENTS = {
    "input_digest": bytes.fromhex("0b8e9708f8bc3c44ccaa8b1aa46d4731efdc190ba5d3f50e4b67cca63435e3d8"),
    "source": bytes.fromhex("229f5b1f2951a1717f60b7693f0911344f40b6f5f6f590f0b78da6210d0c6671"),
}
SCALAR_WHEEL = "1d7bed7484cf9c79521524407e847a5f51cebd28deb9405cae94f151adb87f13"
SCALAR_PYTHON = "7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d"
SCALAR_LIBTEST = "8c2cb9d8ef397fc7c426724c6ef0a58630a5ab54592845b735f1004ce0cac3bc"
SCALAR_SHELL = "e0236611691e8bca51b778405812219ff7b64b52057c12538f298dfcdab81e39"
SCALAR_DISK = 7_110_437_712
SCALAR_SECONDS = 600


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _reviewed_tensors():
    # Source-format contract: tied token embedding, affine Q/K/V only,
    # PyTorch [out, in] projections (including the square Q/O weights).
    rows = {
        "model.embed_tokens.weight": ([151936, 896], "rows_features", "BF16"),
        "model.norm.weight": ([896], "features", "BF16"),
    }
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            rows[f"{prefix}{norm}.weight"] = ([896], "features", "BF16")
        for name, outputs, inputs in (
            ("self_attn.q_proj", 896, 896), ("self_attn.k_proj", 128, 896),
            ("self_attn.v_proj", 128, 896), ("self_attn.o_proj", 896, 896),
            ("mlp.gate_proj", 4864, 896), ("mlp.up_proj", 4864, 896),
            ("mlp.down_proj", 896, 4864),
        ):
            rows[f"{prefix}{name}.weight"] = ([outputs, inputs], "output_input", "BF16")
            if name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                rows[f"{prefix}{name}.bias"] = ([outputs], "features", "BF16")
    return rows


def _read_attestation(path):
    from attest_publisher_header import PINNED_HEADER, RESULT_BYTES, _decode
    from metadata_quote import canonical

    flags = os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | flags)
    try:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError("qualification reviewer custody differs")
        fd = os.open(path.name, os.O_RDONLY | flags, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
                    or not 0 < info.st_size <= RESULT_BYTES):
                raise ValueError("qualification attestation custody differs")
            raw = stream.read(RESULT_BYTES + 1)
    finally:
        os.close(parent)
    if len(raw) != info.st_size or _digest(raw) != ATTESTED_STORAGE:
        raise ValueError("qualification attestation output identity differs")
    rows = _decode(raw, PINNED_HEADER.tensor_count)
    if raw != canonical(rows):
        raise ValueError("qualification attestation output is not canonical")
    return rows


def _bind(storage):
    from attest_publisher_header import PINNED_HEADER
    from metadata_quote import MetadataContract, canonical
    from pllm.runtime.fss_benchmark_audit import SNAPSHOT_PINS
    from pllm.runtime.fss_source import _rotary_frames
    from qualification_frames import WeightSpool
    from qualification_plan import HEADER_BYTES, QualificationPlan

    tensors = _reviewed_tensors()
    reviewed = tuple((name, tuple(shape), dtype)
                     for name, (shape, _, dtype) in sorted(tensors.items()))
    if storage != reviewed:
        raise ValueError("qualification attested shape/dtype differs from reviewed semantics")
    if _digest(b"".join(canonical((name, *row)) + b"\n"
                        for name, row in sorted(tensors.items()))) != TENSOR_LAYOUT:
        raise ValueError("qualification layout digest differs")
    actual_rotary = _digest(b"".join(cosine + sine
                                     for _, cosine, sine in _rotary_frames([2, 64], 1_000_000)))
    if actual_rotary != ROTARY:
        raise ValueError("qualification rotary coefficient digest differs")
    rotary = {f"layer.{layer}.rope_{kind}": ROTARY for layer in range(24) for kind in "qk"}
    manifest = canonical(dict(pins=SNAPSHOT_PINS, shard_bytes=PINNED_HEADER.shard_bytes,
                              tensors=tensors, rotary_sha256=rotary))
    contract = MetadataContract.bind(
        manifest, manifest_pin=MANIFEST, pins=SNAPSHOT_PINS, expected_native_totals=TOTALS,
        native_metadata_peak=METADATA_PEAK_ESTIMATE,
    )
    spool = WeightSpool.quote({name: (shape, dtype) for name, (shape, _, dtype) in tensors.items()})
    reader = spool.reader_quote(file_bytes=contract.shard_bytes, header_limit=HEADER_BYTES)
    plan = QualificationPlan._fund(
        manifest, MANIFEST, SNAPSHOT_PINS, spool, contract.shard_bytes, reader, TOTALS, 8 << 30,
    )
    return contract, plan


def _compare(result, directory, *, expected_commitments=None):
    from pllm.runtime._fss_resource_policy import estimated_continuation_resource_policy
    from pllm.runtime.fss_tape import MaterialTape, MAX_PACKET_BYTES, _HEADER, _TAG_BYTES, capacity_limits
    from supervised_quote import (
        COUNTS, DIGESTS, RECEIPT_LAYOUT, RESERVE_BYTES, ParentScalarGate, ParentScalarRefusal,
        ScalarComparisonRefusal, _scalar, _scalar_terminal,
    )

    # Supervision supplies fresh fd-3 bytes and returns only after lock recheck,
    # retirement and the health handoff. Reuse its receipt schema at this output
    # boundary; never publish data from a retained file or a refusal terminal.
    resource = {key: result[key] for key in RESOURCE_FIELDS}
    native = {key: value for key, value in result.items() if key not in RESOURCE_FIELDS}
    receipt = _scalar_terminal(json.dumps(native), RECEIPT_LAYOUT)
    if type(receipt) is not dict:
        raise ValueError("qualification requires a complete scalar receipt")
    binding = "authenticated_input_lineage_only"
    if expected_commitments is not None:
        if (expected_commitments.keys() != {"source", "input_digest"}
                or any(bytes(receipt[key]) != value for key, value in expected_commitments.items())):
            raise ValueError("qualification scalar commitment differs")
        binding = SCALAR_SOURCE_BINDING
    if (result["source_disk_bytes"] != TOTALS["source_disk_bytes"]
            or result["ingestion_peak_bytes"] != TOTALS["ingestion_peak_bound"]
            or result["compile_prepare_peak_bytes"] != TOTALS["compile_prepare_peak_bound"]):
        raise ValueError("qualification scalar binding differs")
    policy = estimated_continuation_resource_policy()
    rss, available, swap, swapouts = resource.values()
    if (not all(_scalar(value) for value in resource.values())
            or not 0 < rss <= policy.aggregate_rss_bytes
            or available < policy.ongoing_available_bytes or swap != 0 or swapouts != 0
            or any(directory.iterdir())):
        raise ValueError("qualification scalar retirement or resource evidence differs")

    records = result["records_per_holder"]
    packet = result["largest_packet_bytes"]
    cumulative = result["cumulative_packet_bytes_per_holder"]
    if not (0 < records <= 1 << 25 and 0 < packet <= cumulative <= records * packet
            and records <= cumulative and result["frames_per_holder"] > 0
            and result["work"] > 0 and result["scan_peak_bytes"] > 0):
        raise ParentScalarRefusal(ParentScalarGate.COMPARISON)
    guard = 33 * (1 << (2 * records - 1).bit_length())
    if (guard != result["guard_disk_bytes_per_holder"] or result["work"] > TOTALS["work_limit"]
            or result["scan_peak_bytes"] > TOTALS["scan_allocation_cap"]
            or result["frame_bytes"] > 8 << 30 or result["material_bytes"] > 32 << 30
            or result["public_copy_bytes"] > 32 << 30 or cumulative > 32 << 30):
        raise ParentScalarRefusal(ParentScalarGate.COMPARISON)

    counters = {key: result[key] for key in COUNTS}
    packet_limit, file_limit = capacity_limits("decoder")
    if packet > MAX_PACKET_BYTES or cumulative > packet_limit:
        raise ParentScalarRefusal(ParentScalarGate.COMPARISON)
    # The counts above prove cumulative <= records * packet. External AAD
    # stores no metadata, so this is the exact file ceiling used by price().
    file_bytes = cumulative + records * (_HEADER.size + _TAG_BYTES)
    if file_bytes > file_limit:
        raise ScalarComparisonRefusal("material_tape_budget", counters, binding)
    tape_price = MaterialTape.price(
        records=records, packet_bytes=packet, total_packet_bytes=cumulative,
        capacity="decoder", metadata_storage="external_aad",
    )

    tape = tape_price.max_file_bytes
    if tape != file_bytes:
        raise ValueError("qualification tape price differs")
    source = 3 * result["source_disk_bytes"]
    disk = source + 2 * (tape + guard) + RESERVE_BYTES
    free = shutil.disk_usage(directory).free
    if not _scalar(free):
        raise ValueError("qualification free disk evidence differs")
    disk_report = {
        "source_three_owners_bytes": source, "tape_per_holder_bytes": tape,
        "request_disk_with_reserve_bytes": disk, "observed_free_disk_bytes": free,
    }
    if disk > free:
        raise ScalarComparisonRefusal("request_disk_budget", counters | disk_report, binding)
    return {key: value for key, value in result.items() if key not in DIGESTS} | disk_report | {
        "request_disk_fits_observed_free": True,
        "qualification_eligible": False,
        "commitment_binding": binding,
    }


def _verified_artifact(path, digest):
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    path = path.resolve(strict=True)
    flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    with os.fdopen(os.open(path, os.O_RDONLY | flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 256 << 20
                or hashlib.file_digest(stream, "sha256").hexdigest() != digest
                or identity(path.stat()) != identity(before)
                or identity(os.fstat(stream.fileno())) != identity(before)):
            raise ValueError("qualification executable identity differs")
    return path


def _scratch(path):
    directory = Path(path).resolve(strict=True)
    info = directory.stat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700 or any(directory.iterdir())):
        raise ValueError("qualification scratch custody differs")
    return directory


def _scalar_snapshot(directory, reserve):
    from pllm.runtime import host_swap

    info = directory.lstat()
    identity = info.st_dev, info.st_ino
    floor = SCALAR_DISK
    swap_baseline = None

    def snapshot():
        nonlocal floor, swap_baseline
        before = directory.lstat()
        free = shutil.disk_usage(directory).free
        after = directory.lstat()
        if (any((row.st_dev, row.st_ino) != identity or not stat.S_ISDIR(row.st_mode)
                or row.st_uid != os.geteuid() or stat.S_IMODE(row.st_mode) != 0o700
                for row in (before, after)) or type(free) is not int or free < floor):
            raise ValueError("qualification scratch resource observation refused")
        floor = reserve
        row = host_swap.host_snapshot()
        swap = row["swap_used_bytes"], row["swapout_bytes"]
        if swap_baseline is None:
            swap_baseline = swap
        elif swap != swap_baseline:
            raise ValueError("qualification swap changed")
        return row

    return snapshot


def _scalar_commands(environment, wheel, digest, executable, executable_digest):
    from run_supervised_quote import CHILD

    if digest != SCALAR_WHEEL or executable_digest != SCALAR_LIBTEST:
        raise ValueError("qualification artifact pins differ")
    shell = _verified_artifact(Path("/bin/bash"), SCALAR_SHELL)
    native = _verified_artifact(Path(executable), SCALAR_LIBTEST)
    reader = (str(environment / "bin/python"), *SCALAR_PYTHON_FLAGS, str(Path(__file__).resolve()),
              "--scalar-reader", str(environment), str(wheel), digest)
    quote = (str(shell), "--noprofile", "--norc", "-c", CHILD, "pinned-qualification",
             str(native), SELECTOR + "::generated_quote_child")
    return reader, quote


def _stage_scalar(result, directory):
    report = _compare(result, directory, expected_commitments=SCALAR_COMMITMENTS)
    return 0, json.dumps({"phase": "scalar", "scope": "source-only", "retired": True,
                          **report}, sort_keys=True)


def _scalar_policy(join):
    policy = join.estimated_continuation_resource_policy()
    if (policy.launch_available_bytes, policy.ongoing_available_bytes, policy.aggregate_rss_bytes,
            policy.interval_seconds, policy.allowed_swap_growth_bytes) != (5 << 30, 1 << 30, 8 << 30, .1, 0):
        raise ValueError("qualification resource policy differs")
    return policy


def _run_scalar(join, environment, wheel, digest, operands, *, deadline=None):
    storage, scratch, executable, executable_digest = operands
    directory = _scratch(scratch)
    scope = join.ExecutionResourceScope(
        _scalar_policy(join), snapshot=_scalar_snapshot(directory, join.RESERVE_BYTES))
    local_deadline = scope.clock() + SCALAR_SECONDS
    deadline = local_deadline if deadline is None else min(local_deadline, deadline)
    try:
        scope.start()
        from pllm.configuration import Model
        from pllm.runtime.fss_benchmark_audit import MODEL, REVISION

        reader, quote = _scalar_commands(environment, wheel, digest, executable, executable_digest)
        _, plan = _bind(_read_attestation(Path(storage).absolute()))
        if plan.disk_bytes + join.RESERVE_BYTES != SCALAR_DISK:
            raise ValueError("qualification disk envelope differs")
        model = Model.hf(MODEL, revision=REVISION, local_files_only=True)
        scope.remaining(deadline)
        scope.check()
        return join._supervise_pinned(model, plan, reader=reader, quote=quote, directory=directory,
                                      timeout=SCALAR_SECONDS, scope=scope, deadline=deadline,
                                      stage_scalar=lambda result: _stage_scalar(result, directory))
    except BaseException as error:
        if scope._scopefull.state in {"PREPARED", "ACTIVE"}:
            scope._failure_handoff(error, error)
        raise


def _load_runtime(mode, environment_arg, wheel_arg, wheel_digest, *, script=False):
    fixture = Path(__file__).resolve().parent
    environment = Path(environment_arg).resolve(strict=True)
    wheel = Path(wheel_arg).resolve(strict=True)
    scalar = mode in {"--scalar", "--scalar-reader", "--scalar-controller"}
    if scalar:
        if wheel_digest != SCALAR_WHEEL:
            raise ValueError("qualification wheel pin differs")
        _verified_artifact(environment / "bin/python", SCALAR_PYTHON)
    if scalar and script:
        _verify_scalar_imports(environment)
        if SCALAR_FIXTURES.intersection(sys.modules):
            raise ValueError("qualification fixture loaded before binding")
        sys.meta_path.insert(0, _ScalarFixtureImports(fixture))
    elif not scalar:
        sys.path.insert(0, str(fixture))
    from run_publisher_header import ExactWheelImports

    sys.meta_path.insert(0, ExactWheelImports(environment, wheel, wheel_digest, no_site=scalar))
    import supervised_quote as join

    return join, environment, wheel


def _main(args, *, script=False):
    mode, environment_arg, wheel_arg, wheel_digest, *operands = args
    join, environment, wheel = _load_runtime(mode, environment_arg, wheel_arg, wheel_digest, script=script)
    if mode in {"--reader", "--scalar-reader"}:
        scalar = mode == "--scalar-reader"
        control, output, end, reader_mode = operands
        if reader_mode != ("--pinned-stream" if scalar else "--pinned-metadata"):
            raise ValueError("qualification reader mode differs")
        if reader_mode == "--pinned-metadata":
            join._read_shard(Path(control), float(end), None, pinned=True, metadata_only=True)
        else:
            join._write_reader_output(Path(control), float(end), Path(output),
                                      streaming=True, pinned=True)
        return

    if mode not in {"--metadata", "--scalar", "--scalar-controller"} or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("qualification requires explicit offline mode")
    if mode in {"--scalar", "--scalar-controller"}:
        try:
            if mode == "--scalar-controller":
                deadline = float(operands.pop())
                return _run_scalar(join, environment, wheel, wheel_digest, operands, deadline=deadline)
            return _run_scalar(join, environment, wheel, wheel_digest, operands)
        except join.ScalarRefusal as error:
            return 1, json.dumps(error.diagnostics) if mode == "--scalar-controller" else str(error)
        except join.ScalarComparisonRefusal as error:
            return 1, json.dumps(error.diagnostic, sort_keys=True)
        except join.ParentScalarRefusal as error:
            stage, reason = error.gate.value
            return 1, json.dumps({
                "schema": PARENT_REFUSAL_SCHEMA,
                "stage": stage, "reason": reason,
                "retired": True, "execution_admitted": False, "qualification_eligible": False,
            }, sort_keys=True)
    from metadata_quote import LOCK_PRICE
    from run_supervised_quote import CHILD

    storage, scratch, executable, executable_digest = operands
    contract, plan = _bind(_read_attestation(Path(storage).absolute()))
    executable = _verified_artifact(Path(executable), executable_digest)
    directory = _scratch(scratch)
    reader = (sys.executable, "-IB", str(Path(__file__).resolve()), "--reader",
              str(environment), str(wheel), wheel_digest)
    selector = SELECTOR + "::metadata::generated_metadata_child"
    quote = ("/bin/sh", "-c", CHILD, "pinned-qualification", str(executable), selector)
    result = join.supervise_pinned_metadata(
        contract, lock_grant=LOCK_PRICE, metadata_grant=contract.price, reader=reader,
        quote=quote, directory=directory, timeout=120,
    )
    return 0, json.dumps({"phase": "metadata", "retired": True, **result}, sort_keys=True)


def _decode_controller_result(raw):
    from supervised_quote import (
        COMPARISON_REFUSAL_SCHEMA, COUNTS, RECEIPT_LAYOUT, REFUSAL_SCHEMA, ParentScalarGate, _scalar,
        _scalar_receipt, _scalar_terminal, _unique_object,
    )

    envelope = json.loads(raw)
    if (type(envelope) is not list or len(envelope) != 2
            or type(envelope[0]) is not int or envelope[0] not in {0, 1}
            or type(envelope[1]) is not str):
        raise ValueError("qualification controller envelope differs")
    status, line = envelope
    row = json.loads(line, object_pairs_hook=_unique_object)
    if type(row) is not dict:
        raise ValueError("qualification controller record differs")
    schema = row.get("schema")
    if status == 1 and schema == REFUSAL_SCHEMA:
        # Transport native refusals as validated records, never free-form text.
        return 1, str(_scalar_terminal(line))

    common = {"retired": True, "execution_admitted": False, "qualification_eligible": False}
    if any(row.get(key) is not value for key, value in common.items()):
        raise ValueError("qualification controller admission fields differ")
    if status == 0:
        flags = {"phase": "scalar", "scope": "source-only",
                 "request_disk_fits_observed_free": True, "commitment_binding": SCALAR_SOURCE_BINDING}
        if (any(type(row.get(key)) is not type(value) or row[key] != value
                for key, value in flags.items())
                or any(not _scalar(row.get(key)) for key in (*RESOURCE_FIELDS, *SCALAR_DISK_FIELDS))
                or row["request_disk_with_reserve_bytes"] > row["observed_free_disk_bytes"]):
            raise ValueError("qualification controller success fields differ")
        outer = {*flags, *RESOURCE_FIELDS, *SCALAR_DISK_FIELDS, "retired", "qualification_eligible"}
        _scalar_receipt({key: value for key, value in row.items() if key not in outer}, RECEIPT_LAYOUT)
    elif schema == PARENT_REFUSAL_SCHEMA:
        if (set(row) != {"schema", "stage", "reason", *common}
                or (row["stage"], row["reason"]) not in tuple(gate.value for gate in ParentScalarGate)):
            raise ValueError("qualification controller parent refusal differs")
    elif schema == COMPARISON_REFUSAL_SCHEMA:
        reason = row.get("reason")
        disk_fields = SCALAR_DISK_FIELDS if reason == "request_disk_budget" else ()
        counters = (*COUNTS, *disk_fields)
        if (set(row) != {"schema", "stage", "reason", "commitment_binding", *common, *counters}
                or reason not in ("request_disk_budget", "material_tape_budget")
                or row["stage"] != "post_scan" or row["commitment_binding"] != SCALAR_SOURCE_BINDING
                or any(not _scalar(row[key]) for key in counters)
                or (disk_fields and row["request_disk_with_reserve_bytes"] <= row["observed_free_disk_bytes"])):
            raise ValueError("qualification controller comparison refusal differs")
    else:
        raise ValueError("qualification controller refusal schema differs")
    return status, json.dumps(row, sort_keys=True)


def _run_bootstrap(args):
    mode, environment_arg, wheel_arg, digest, storage, scratch, exe, exe_digest = args
    if os.environ.get("HF_HUB_OFFLINE") != "1" or exe_digest != SCALAR_LIBTEST:
        raise ValueError("qualification bootstrap pins differ")
    join, environment, wheel = _load_runtime(mode, environment_arg, wheel_arg, digest, script=True)
    directory = _scratch(scratch)
    scope = join.ExecutionResourceScope(
        _scalar_policy(join), snapshot=_scalar_snapshot(directory, join.RESERVE_BYTES))
    deadline = scope.clock() + SCALAR_SECONDS
    env = {key: os.environ[key] for key in ("HOME", "HF_HUB_CACHE") if key in os.environ}
    env["HF_HUB_OFFLINE"] = "1"
    try:
        scope.start()
        command = (str(environment / "bin/python"), *SCALAR_PYTHON_FLAGS, str(Path(__file__).resolve()),
                   "--scalar-controller", str(environment), str(wheel), digest,
                   str(Path(storage).absolute()), str(directory), str(Path(exe).absolute()),
                   exe_digest, str(deadline))
        child = scope.launch(subprocess.Popen, command, result_limit=SCALAR_RESULT_BYTES,
                             cwd=directory, env=env)
        staged = scope.collect_bounded_result(child, timeout=scope.remaining(deadline))
        entry = scope._scopefull
        result = entry.run(entry.records["result"].bind(lambda: _decode_controller_result(staged)))
        scope.finish()
        _scratch(directory)
        scope.remaining(deadline)
        scope._success_handoff()
        return result
    except BaseException as error:
        scope._failure_handoff(error, error)
        raise


def _cli(args, *, script=False):
    try:
        outcome = _main(args, script=True) if script else _main(args)
    except Exception:
        outcome = (1, "pinned FuseFSS qualification refused")
    if outcome is None:
        return 0
    status, line = outcome
    print(line, file=sys.stderr if status else sys.stdout, flush=True)
    return status


def _script(args):
    if not args or args[0] not in {"--scalar", "--scalar-controller"}:
        return _cli(args, script=True)
    # Keep incidental output away from the public streams and private result
    # pipe. Only the post-retirement record uses the saved descriptors.
    with (os.fdopen(os.dup(1), "wb") as output,
          os.fdopen(os.dup(2), "wb") as diagnostic,
          open(os.devnull, "wb") as sink):
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            if args[0] == "--scalar-controller":
                import math

                if not stat.S_ISFIFO(os.fstat(output.fileno()).st_mode) or not math.isfinite(float(args[-1])):
                    raise ValueError("qualification controller transport differs")
                packet = json.dumps(_main(args, script=True)).encode("utf-8")
                if len(packet) > SCALAR_RESULT_BYTES:
                    raise ValueError("qualification controller result exceeds bound")
                output.write(packet)
                return 0
            status, line = _run_bootstrap(args)
        except Exception:
            status, line = 1, "pinned FuseFSS qualification refused"
        stream = diagnostic if status else output
        stream.write((line + "\n").encode("utf-8"))
        return status


if __name__ == "__main__":
    raise SystemExit(_script(sys.argv[1:]))
