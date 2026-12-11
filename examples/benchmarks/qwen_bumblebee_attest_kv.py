"""Independently attest the publisher-authenticated layer-0 K+V BF16 selection."""

import argparse
from hashlib import sha256
from pathlib import Path

from examples.benchmarks import qwen_bumblebee_trained_key as key


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROFILE = "pllm.bumblebee.layer0-kv.independent-attestation.v1"


def _selection_sha256(shard_bytes, config, specs, metadata, read_tensor):
    """Serialize the protocol transcript from raw BF16 bytes, without staging FP32."""
    def word(value):
        return value.to_bytes(8, "little")

    digest = sha256(b"pllm.bumblebee.layer0-kv.source.v1\0" + MODEL.encode() + b"\0" +
                    REVISION.encode() + b"\0" + word(shard_bytes) + word(len(config)) + config)

    def append(offset, raw):
        digest.update(word(offset) + word(len(raw)))
        digest.update(raw)

    (prefix_offset, prefix), (header_offset, header) = metadata
    if prefix_offset != 0 or len(prefix) != 8 or header_offset != 8 or int.from_bytes(prefix, "little") != len(header):
        raise ValueError("K+V transcript requires one safetensors header and its length")
    append(0, prefix)
    append(8, header)

    def rows(name, first, count, row_bytes):
        _, _, _, start, extent = specs[name]
        relative = first * row_bytes
        length = count * row_bytes
        if relative + length > extent:
            raise ValueError("K+V attestation selection exceeds validated tensor range")
        offset = start + relative
        append(offset, read_tensor(offset, length))

    for token in (9707, 11, 1495, 0, 198):
        rows("model.embed_tokens.weight", token, 1, 1792)
    rows("model.layers.0.input_layernorm.weight", 0, 1, 1792)
    for projection in ("k", "v"):
        stem = f"model.layers.0.self_attn.{projection}_proj"
        for first in range(0, 128, 16):
            rows(f"{stem}.weight", first, 16, 1792)
        rows(f"{stem}.bias", 0, 1, 256)
    return digest.hexdigest()


def resource_quote():
    """Price one CPU interpreter, bounded source work, monitor and aggregate report."""
    backing = key.CHECKPOINT_BYTES
    interpreter = 256 * key.MIB
    source_work = key.MIB + 4 * key.STAGED_HEADER_LIMIT + 28_672
    monitor_and_report = 32 * key.MIB
    subtotal = backing + interpreter + source_work + monitor_and_report
    margin = (subtotal + 3) // 4
    reserve = 2 << 30
    return {"source_backing_bytes": backing, "interpreter_bytes": interpreter,
            "source_work_bytes": source_work, "monitor_and_report_bytes": monitor_and_report,
            "subtotal_bytes": subtotal, "margin_bytes": margin, "reserve_bytes": reserve,
            "launch_available_bytes": subtotal + margin + reserve}


def publish(output, *, cache_root):
    if (key.linear.MODEL, key.linear.REVISION) != (MODEL, REVISION):
        raise ValueError("K+V attestation source revision differs")
    quote = resource_quote()
    reserve = quote["reserve_bytes"]
    policy = key._priced_policy(quote["launch_available_bytes"] - reserve, reserve)
    pins = (key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256)

    def run(resources):
        selected, accounting = key._read_bounded_checkpoint(
            include_value=True, cache_root=cache_root, whole_file_pins=pins, attest_ranges=_selection_sha256,
        )
        resources.observe()
        return {"profile": PROFILE, "model": MODEL, "revision": REVISION,
                "publisher_config_sha256": pins[0], "publisher_shard_sha256": pins[1],
                "attested_selection_sha256": selected, "source_accounting": accounting,
                "resource_quote": quote}

    key._controlled_report(output, policy, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.cache_root.is_absolute() or ".." in args.cache_root.parts:
        parser.error("--cache-root must be an absolute path without parent traversal")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    publish(args.output, cache_root=args.cache_root)


if __name__ == "__main__":
    main()
