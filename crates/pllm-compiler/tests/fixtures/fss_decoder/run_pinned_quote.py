"""Full-width 1+2 metadata or scalar qualification; no execution authority."""

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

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


def _compare(result, directory):
    import shutil

    from pllm.runtime.fss_tape import MaterialTape
    from supervised_quote import RESERVE_BYTES

    records = result["records_per_holder"]
    if not 0 < records <= 1 << 25:
        raise ValueError("qualification replay records exceed original cap")
    guard = 33 * (1 << (2 * records - 1).bit_length())
    tape = MaterialTape.price(
        records=records, packet_bytes=result["largest_packet_bytes"],
        total_packet_bytes=result["cumulative_packet_bytes_per_holder"],
        capacity="decoder", metadata_storage="external_aad",
    ).max_file_bytes
    if (guard != result["guard_disk_bytes_per_holder"] or result["work"] > TOTALS["work_limit"]
            or result["scan_peak_bytes"] > TOTALS["scan_allocation_cap"]
            or result["frame_bytes"] > 8 << 30 or result["material_bytes"] > 32 << 30
            or result["public_copy_bytes"] > 32 << 30):
        raise ValueError("qualification scan exceeds original budget")
    source = 3 * result["source_disk_bytes"]
    disk = source + 2 * (tape + guard) + RESERVE_BYTES
    free = shutil.disk_usage(directory).free
    return {key: value for key, value in result.items() if key not in {"source", "plan", "input_digest"}} | {
        "source_three_owners_bytes": source, "tape_per_holder_bytes": tape,
        "request_disk_with_reserve_bytes": disk, "observed_free_disk_bytes": free,
        "request_disk_fits_observed_free": disk <= free,
    }


def _main(args):
    fixture = Path(__file__).resolve().parent
    sys.path.insert(0, str(fixture))
    from run_publisher_header import ExactWheelImports

    mode, environment_arg, wheel_arg, wheel_digest, *operands = args
    environment = Path(environment_arg).resolve(strict=True)
    wheel = Path(wheel_arg).resolve(strict=True)
    sys.meta_path.insert(0, ExactWheelImports(environment, wheel, wheel_digest))
    import supervised_quote as join
    from metadata_quote import LOCK_PRICE
    from run_supervised_quote import CHILD

    if mode == "--reader":
        control, output, end, reader_mode = operands
        if reader_mode not in {"--pinned-metadata", "--pinned-stream"}:
            raise ValueError("qualification reader mode differs")
        metadata = reader_mode == "--pinned-metadata"
        join._read_shard(Path(control), float(end), None if metadata else Path(output),
                         pinned=True, metadata_only=metadata, streaming=not metadata)
        return

    if mode not in {"--metadata", "--scalar"} or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("qualification requires explicit offline mode")
    storage, scratch, executable, executable_digest = operands
    contract, plan = _bind(_read_attestation(Path(storage).absolute()))
    executable = Path(executable).resolve(strict=True)
    with executable.open("rb") as stream:
        if (not stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
                or hashlib.file_digest(stream, "sha256").hexdigest() != executable_digest):
            raise ValueError("qualification executable identity differs")
    directory = Path(scratch).resolve(strict=True)
    info = directory.stat()
    if (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
            or any(directory.iterdir())):
        raise ValueError("qualification scratch custody differs")
    reader = (sys.executable, "-IB", str(Path(__file__).resolve()), "--reader",
              str(environment), str(wheel), wheel_digest)
    selector = SELECTOR + ("::metadata::generated_metadata_child" if mode == "--metadata"
                           else "::generated_quote_child")
    quote = ("/bin/sh", "-c", CHILD, "pinned-qualification", str(executable), selector)
    if mode == "--metadata":
        result = join.supervise_pinned_metadata(
            contract, lock_grant=LOCK_PRICE, metadata_grant=contract.price, reader=reader,
            quote=quote, directory=directory, timeout=120,
        )
    else:
        from pllm.configuration import Model
        from pllm.runtime.fss_benchmark_audit import MODEL, REVISION

        model = Model.hf(MODEL, revision=REVISION, local_files_only=True)
        try:
            scalar = join._supervise_pinned(
                model, plan, reader=reader, quote=quote, directory=directory, timeout=600,
            )
        except join.ScalarRefusal as error:
            raise SystemExit(str(error)) from None
        result = _compare(scalar, directory)
    print(json.dumps({"phase": mode[2:], "retired": True, **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        _main(sys.argv[1:])
    except Exception:
        raise SystemExit("pinned FuseFSS qualification refused") from None
