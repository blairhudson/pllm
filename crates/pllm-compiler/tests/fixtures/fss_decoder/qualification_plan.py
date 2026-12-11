"""Private pre-copy contract for the 1+2 source quote, with no resolver."""

import hashlib
import json
from dataclasses import dataclass

from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import _import_bound, _verify_shard_metadata
from pllm.runtime._authenticated_source_file import _check_cancel

from qualification_frames import WeightSpool


CONTRACT_BYTES = 256 << 10
LAYOUT = (1, 2, 896, 151936)
RECEIPT_LAYOUT = (1, 2, 2, 151936)
HEADER_BYTES = source_io._DECODER_HEADER_BYTES
WORK_LIMIT = 1 << 38
CONTROL_BYTES = 4 * CONTRACT_BYTES  # control files, scratch metadata and block rounding
EXTERNAL_MEMORY = 256 << 20  # retained supervisor/children and bounded control owners
READER_OVERLAP = 16 << 20  # covers full reader table and two maximum header buffers
NATIVE_TOTALS = ("source_disk_bytes", "ingestion_peak_bound", "compile_prepare_peak_bound",
                 "scan_allocation_cap", "work_limit")


@dataclass(frozen=True, slots=True)
class MetadataPrice:
    hash_bytes: int
    pread_bytes: int
    pread_calls: int
    memory_bytes: int
    disk_bytes: int

    @classmethod
    def quote(cls, shard_bytes, tensor_count, native_metadata_peak):
        if type(native_metadata_peak) is not int or not 0 < native_metadata_peak < (8 << 30):
            raise ValueError("invalid native metadata peak bound")
        quote = _import_bound(shard_bytes, tensor_count, HEADER_BYTES, metadata_only=True)
        if quote.bridge_payload_peak_bytes > READER_OVERLAP:
            raise ValueError("qualification metadata reader exceeds overlap")
        return cls(quote.hash_input_bytes, quote.seal_requested_bytes + quote.range_leaf_bytes,
                   quote.seal_pread_calls + quote.range_pread_calls,
                   native_metadata_peak + READER_OVERLAP + EXTERNAL_MEMORY + CONTROL_BYTES,
                   CONTROL_BYTES)

    def require(self, grant):
        for name in self.__dataclass_fields__:
            available = getattr(grant, name)
            if type(available) is not int or available < getattr(self, name):
                raise ValueError(f"qualification metadata {name} unfunded")
        if grant.memory_bytes > 8 << 30:
            raise ValueError("qualification metadata grant exceeds aggregate RSS cap")


def verify_lock_selection(selection, pins, shard_bytes):
    if (selection.snapshot_pins != pins
            or hashlib.sha256(selection.config).hexdigest() != pins["config"]
            or selection.blob.size != shard_bytes):
        raise ValueError("qualification lock differs from funded plan")
    selection.recheck()


@dataclass(frozen=True, slots=True)
class QualificationPlan:
    """Only a pinned physical contract reconciled with native admission is usable."""

    manifest: bytes
    manifest_digest: str
    pins: tuple
    spool: WeightSpool
    shard_bytes: int
    reader_hash_bytes: int
    reader_pread_bytes: int
    reader_peak_bytes: int
    backing_bytes: int
    memory_bytes: int
    disk_bytes: int
    native_totals: tuple

    def verify_selection(self, selection):
        verify_lock_selection(selection, dict(self.pins), self.shard_bytes)

    @classmethod
    def bind(cls, manifest, digest, native, pins, *, aggregate_rss_bytes):
        # A pin comes from separate reviewed metadata, never from the shard
        # header, spool, or the descriptor being admitted.
        if (type(manifest) is not bytes or not 0 < len(manifest) <= CONTRACT_BYTES
                or hashlib.sha256(manifest).hexdigest() != digest):
            raise ValueError("qualification physical manifest pin differs")
        if (type(pins) is not dict or set(pins) != {"config", "tokenizer", "checkpoint", "source_lock"}
                or any(type(pin) is not str or len(pin) != 64
                       or any(c not in "0123456789abcdef" for c in pin) for pin in pins.values())):
            raise ValueError("qualification lock pins invalid")
        row = source_io._checkpoint_json(manifest, "qualification physical manifest")
        if (type(row) is not dict or set(row) != {"pins", "shard_bytes", "tensors", "rotary_sha256"}
                or row["pins"] != pins
                or native.get("source_config_sha256") != pins["config"]
                or tuple(native.get(k) for k in ("input_rows", "output_tokens", "width",
                                                "vocabulary")) != LAYOUT
                or native.get("numeric_profile") != "fusefss.dense-rope-checked-ranges-ring50-q12.v1"
                or native.get("capacity") != "decoder" or native.get("maximum_sequence") != 2):
            raise ValueError("qualification profile or lock binding differs")
        shapes, layouts = native.get("source_shapes"), native.get("source_layouts")
        tensors = row["tensors"]
        if (type(shapes) is not dict or type(layouts) is not dict
                or type(tensors) is not dict or not 1 <= len(tensors) <= 1024
                or tensors.keys() != shapes.keys() or tensors.keys() != layouts.keys()):
            raise ValueError("qualification physical inventory differs")
        weights = {}
        for name, physical in tensors.items():
            if (type(physical) is not list or len(physical) != 3
                    or type(physical[0]) is not list or type(physical[1]) is not str
                    or physical[0] != shapes[name] or physical[1] != layouts[name]
                    or physical[1] not in {"features", "rows_features", "input_output", "output_input"}
                    or (len(physical[0]) == 1) != (physical[1] == "features")):
                raise ValueError("qualification physical layout differs")
            weights[name] = (physical[0], physical[2])
        spool = WeightSpool.quote(weights)
        shard_bytes = row["shard_bytes"]
        payload = sum(tensor[-1] for tensor in spool.inventory)
        if (type(shard_bytes) is not int or not payload + 8 < shard_bytes
                <= min(source_io._DECODER_SOURCE_BYTES, payload + 8 + HEADER_BYTES)):
            raise ValueError("qualification shard extent differs")
        reader = spool.reader_quote(file_bytes=shard_bytes, header_limit=HEADER_BYTES)

        # Reuse the current host reference and semantic label checks.
        from pllm.runtime.fss_source import _rotary_frames, _rotary_specs

        specs = _rotary_specs(native)
        expected = row["rotary_sha256"]
        if (len(specs) != 48 or type(expected) is not dict
                or expected.keys() != {name for name, _, _ in specs}):
            raise ValueError("qualification rotary inventory differs")
        for name, shape, theta in specs:
            if shape != [2, 64] or theta != 1_000_000:
                raise ValueError("qualification rotary geometry differs")
            digest_host = hashlib.sha256()
            for _, cosine, sine in _rotary_frames(shape, theta):
                digest_host.update(cosine)
                digest_host.update(sine)
            if digest_host.hexdigest() != expected[name]:
                raise ValueError("qualification host rotary coefficients differ")

        return cls._fund(manifest, digest, pins, spool, shard_bytes, reader, native,
                         aggregate_rss_bytes)

    @classmethod
    def _fund(cls, manifest, digest, pins, spool, shard_bytes, reader, native, aggregate_rss_bytes):
        def count(name, maximum):
            value = native.get(name)
            if type(value) is not int or not 0 < value <= maximum:
                raise ValueError(f"qualification native {name} exceeds envelope")
            return value

        # Separate Decoder Q12 backing cap, including certificates/statistics.
        backing = count("source_disk_bytes", 2 * source_io._DECODER_SOURCE_BYTES)
        # A full native scan allowance remains reserved; actual source-dependent
        # work and scan prices can only be observed after the consuming seal.
        ingestion = count("ingestion_peak_bound", aggregate_rss_bytes)
        compile_peak = count("compile_prepare_peak_bound", aggregate_rss_bytes)
        scan_cap = count("scan_allocation_cap", aggregate_rss_bytes)
        if native.get("work_limit") != WORK_LIMIT:
            raise ValueError("qualification native work limit differs")
        if reader.bridge_payload_peak_bytes > READER_OVERLAP:
            raise ValueError("qualification reader overlap exceeds envelope")
        memory = max(ingestion + READER_OVERLAP, compile_peak, scan_cap)
        memory += EXTERNAL_MEMORY + CONTROL_BYTES
        if memory > aggregate_rss_bytes:
            raise ValueError("qualification owner overlap exceeds aggregate RSS cap")
        return cls(manifest, digest, tuple(sorted(pins.items())), spool, shard_bytes,
                   reader.hash_input_bytes, reader.seal_requested_bytes + reader.range_leaf_bytes,
                   reader.bridge_payload_peak_bytes, backing, memory,
                   spool.disk_bytes + backing + CONTROL_BYTES,
                   tuple(sorted((key, native[key]) for key in NATIVE_TOTALS)))

    def reader_inventory(self):
        return {name: (shape, dtype) for name, shape, dtype, *_ in self.spool.inventory}

    @classmethod
    def bind_metadata(cls, manifest, digest, native, pins, *, expected_native_totals,
                      aggregate_rss_bytes):
        """Bind native preflight scalars against an independent reviewed contract."""
        keys = set(NATIVE_TOTALS)
        if (expected_native_totals.keys() != keys
                or any(type(expected_native_totals[key]) is not int
                       or native.get(key) != expected_native_totals[key] for key in keys)):
            raise ValueError("qualification native preflight totals differ")
        return cls.bind(manifest, digest, native, pins, aggregate_rss_bytes=aggregate_rss_bytes)

    def metadata_price(self, *, native_metadata_peak):
        """Price overlap with an independently bounded native metadata child."""
        return MetadataPrice.quote(self.shard_bytes, len(self.spool.inventory), native_metadata_peak)

    def fund_metadata(self, *, native_metadata_peak, grant):
        """Check phase allowances before entering exact-lock selection."""
        price = self.metadata_price(native_metadata_peak=native_metadata_peak)
        price.require(grant)
        return price

    def verify_metadata(self, selection, *, native_metadata_peak, grant, cancelled):
        """Private phase result; caller publishes only after scope retirement."""
        price = self.fund_metadata(native_metadata_peak=native_metadata_peak, grant=grant)
        _check_cancel(cancelled)
        self.verify_selection(selection)
        _verify_shard_metadata(
            selection.shard_name, selection.blob, self.reader_inventory(),
            file_limit=source_io._DECODER_SOURCE_BYTES, header_limit=HEADER_BYTES,
            cancelled=cancelled,
        )
        selection.recheck()
        _check_cancel(cancelled)
        return price
