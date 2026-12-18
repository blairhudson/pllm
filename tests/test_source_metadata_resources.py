"""Shared decoder metadata owner precedes inspection and clears failed owners."""
from contextlib import contextmanager
import weakref
import sys

import pytest

from pllm.deployment import resources
from pllm.profiles import FuseFssSourceCpu
from pllm.runtime import delegated_source, fss_source, tokenizer_admission
from test_fss_worker import configuration


def _tensor_decoder_configuration():
    experiment = configuration("decoder")
    params = experiment.pipeline.components["linear"].params
    pipeline = FuseFssSourceCpu(experiment.pipeline.model,
        numeric_profile=params["numeric_profile"], capacity=params["capacity"],
        online_schedule="tensor-v1")
    return experiment.with_params(pipeline=pipeline)


def test_native_metadata_allocation_layout_exact_fixed_headers():
    # Actual native getter, no permissive fake/stub. Requires a fresh wheel;
    # definitions are source-only until the separately authorized native run.
    import struct
    from pllm import _native
    layout = _native.metadata_allocation_layout()
    assert type(layout) is dict
    assert set(layout) == {
        "pointer_size", "pointer_align", "string_size", "string_align",
        "value_size", "value_align", "vec_value_size", "experiment_document_size",
        "experiment_component_size", "experiment_component_align", "json_deserializer_size",
    }
    assert all(type(value) is int and value > 0 for value in layout.values())
    assert layout["pointer_size"] == struct.calcsize("P")
    for name in ("pointer", "string", "value", "experiment_component"):
        size, alignment = layout[f"{name}_size"], layout[f"{name}_align"]
        assert alignment & (alignment - 1) == 0
        assert alignment <= size and size % alignment == 0
    # No mirrored total, allocator/RSS probe, backing bound or admission claim.


@pytest.mark.parametrize("kind", ["fss", "gkm"])
@pytest.mark.parametrize("fail", [False, True])
def test_shared_decoder_metadata_reservation_precedes_inspection_and_retires_frames(monkeypatch, kind, fail):
    events, references = [], []
    expected_prefix = ["reserve", "validate"]
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    class Payload:
        pass
    @contextmanager
    def reserve(amount):
        assert tokenizer_admission.DECODER_METADATA_MEMORY_BYTES == 384 << 20
        assert amount == tokenizer_admission.DECODER_METADATA_MEMORY_BYTES + 96 + (6144 if kind == "fss" else 0)
        events.append("reserve")
        try:
            yield
        finally:
            assert all(reference() is None for reference in references)
            events.append("release")
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    def inspect(*args, **kwargs):
        assert events == expected_prefix
        payload = Payload()
        references.append(weakref.ref(payload))
        events.append("inspect")
        if fail:
            raise RuntimeError("metadata parse failure")
        return "resolved"
    if kind == "fss":
        monkeypatch.setattr(fss_source, "_experiment", lambda *_: events.append("validate"))
        def resolve_inner(experiment, *, expected_pins=None, lifecycle=None):
            fss_source._experiment(experiment)
            return inspect(experiment, expected_pins=expected_pins, lifecycle=lifecycle)
        monkeypatch.setattr(fss_source, "_resolve_client_source", resolve_inner)
        resolve = fss_source.resolve_client_source
    else:
        monkeypatch.setattr(delegated_source, "_experiment_bytes", lambda *_: events.append("validate"))
        monkeypatch.setattr(delegated_source, "_admit_source", inspect)
        resolve = delegated_source.admit_source
    if fail:
        with pytest.raises(RuntimeError, match="metadata parse failure"):
            resolve(configuration("decoder"))
    else:
        assert resolve(configuration("decoder")) == "resolved"
    assert events == expected_prefix + ["inspect", "release"]


def test_gkm_capsule_source_retains_existing_metadata_policy(monkeypatch):
    monkeypatch.setattr(resources, "reserve_incremental_memory", lambda *_: pytest.fail("decoder reserve for Capsule"))
    monkeypatch.setattr(delegated_source, "_admit_source", lambda *_, **__: "resolved")
    assert delegated_source.admit_source(configuration("capsule")) == "resolved"


@pytest.mark.parametrize("entry", ["resolve", "runtime_contract", "description", "bound_load", "gkm"])
@pytest.mark.parametrize("fixed_owner", [0, 96])
def test_metadata_entrypoint_quota_adds_only_fss_descriptor_backing(monkeypatch, entry, fixed_owner):
    events = []
    experiment = configuration("decoder")
    frozen = fss_source.FrozenFssSource(experiment.pipeline.model, None, b"", b"{}", b"{}", b"{}",
        "1" * 64, "2" * 64, "3" * 64, b"", b"{}", b"{}", (), ())
    @contextmanager
    def reserve(amount):
        # FSS adds 3072 to the previously qualified 3072 backing quote; GKM unchanged.
        assert amount == (384 << 20) + fixed_owner + (0 if entry == "gkm" else 6144)
        events.append("reserve")
        try:
            yield
        finally:
            events.append("release")
    def refuse(*args, **kwargs):
        assert events == ["reserve"]
        events.append("inspect")
        raise RuntimeError("quota fixture stop")
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: fixed_owner)
    monkeypatch.setattr(fss_source, "_resolve_client_source", refuse)
    monkeypatch.setattr(fss_source, "_experiment", refuse)
    monkeypatch.setattr(fss_source, "_resolved_experiment", refuse)
    monkeypatch.setattr(fss_source, "_runtime_contract_in_metadata", refuse)
    monkeypatch.setattr(delegated_source, "_experiment_bytes", refuse)
    with pytest.raises(RuntimeError, match="quota fixture stop"):
        if entry == "resolve":
            fss_source.resolve_client_source(experiment)
        elif entry == "runtime_contract":
            frozen.runtime_contract(experiment, 1, 1)
        elif entry == "gkm":
            delegated_source.admit_source(experiment)
        else:
            fss_source._load_source(experiment, source=frozen, expected_pins=frozen.snapshot_pins,
                                    describe_only=entry == "description")
    assert events == ["reserve", "inspect", "release"]


def _fss_validation_metadata_doubles(monkeypatch):
    """Real Python serialization/validation under lease; no real native parsing."""
    import pllm.configuration as config
    events = []
    @contextmanager
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144
        events.append("reserve")
        try:
            yield
        finally:
            events.append("release")
    def census(*args, **kwargs):
        pytest.fail("FSS called descriptive canonical census")
    def native(encoded):
        assert events[-1] == "reserve"
        assert type(encoded) is bytes and 0 < len(encoded) <= 32768
        events.append("native")
        raise ValueError("native validation first")
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(config, "_bounded_canonical_preflight", census)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96)
    monkeypatch.setattr(fss_source._native, "resolve_experiment", native)
    monkeypatch.setattr(fss_source._native, "fss_source_contract", lambda *_: pytest.fail("unexpected contract"))
    monkeypatch.setattr(fss_source._native, "FssSourceBuilder", lambda *_: pytest.fail("unexpected builder"))
    monkeypatch.setattr(fss_source, "Path", lambda *_: pytest.fail("validation reached source IO"))
    return events


@pytest.mark.parametrize("size", [0, 32768, 32769])
def test_fss_canonical_byte_envelope_precedes_native_with_legacy_error(monkeypatch, size):
    from pllm.configuration import Experiment
    events = _fss_validation_metadata_doubles(monkeypatch)
    monkeypatch.setattr(Experiment, "canonical_bytes", lambda _: b"x" * size)
    if size == 32768:
        with pytest.raises(ValueError, match="^native validation first$"):
            fss_source.resolve_client_source(configuration("decoder"))
        assert events == ["reserve", "native", "release"]
    else:
        with pytest.raises(fss_source.FssSourceError, match="^FuseFSS Experiment exceeds its byte limit$"):
            fss_source.resolve_client_source(configuration("decoder"))
        assert events == ["reserve", "release"]


def test_fss_legacy_integer_serializer_digit_error_propagates_without_census(monkeypatch):
    events = _fss_validation_metadata_doubles(monkeypatch)
    experiment = configuration("decoder").with_params(budget__requests=10 ** 700)
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        with pytest.raises(ValueError, match="limit") as caught:
            fss_source.resolve_client_source(experiment)
        assert type(caught.value) is ValueError  # Not translated to FssSourceError.
    finally:
        sys.set_int_max_str_digits(previous)
    assert events == ["reserve", "release"]


def test_fss_legacy_subclass_serializer_error_propagates_without_census(monkeypatch):
    from pllm.configuration import Experiment
    events = _fss_validation_metadata_doubles(monkeypatch)
    error = RuntimeError("subclass serializer failure")
    class SerializerExperiment(Experiment):
        def canonical_bytes(self):
            assert events == ["reserve"]
            raise error
    original = configuration("decoder")
    experiment = SerializerExperiment(original.name, original.pipeline, original.deployment, original.budget)
    with pytest.raises(RuntimeError, match="subclass serializer failure") as caught:
        fss_source.resolve_client_source(experiment)
    assert caught.value is error
    assert events == ["reserve", "release"]


@pytest.mark.parametrize("invalid_python", ["profile", "source"])
def test_fss_native_validation_error_precedes_python_profile_or_source_error(monkeypatch, invalid_python):
    from pllm import Model
    events = _fss_validation_metadata_doubles(monkeypatch)
    experiment = configuration("decoder")
    if invalid_python == "profile":
        monkeypatch.setattr(fss_source, "_fss_policy", lambda *_: None)
        expected = "explicit numeric profile"
    else:
        experiment = experiment.with_params(pipeline__model=Model.tiny())
        expected = "public HF/Safetensors source"
    with pytest.raises(ValueError, match="^native validation first$") as caught:
        fss_source.resolve_client_source(experiment)
    assert type(caught.value) is ValueError
    assert events == ["reserve", "native", "release"]
    # Legacy resolver None still pays potential descriptor backing. Python's
    # later error remains reachable only after native validation succeeds.
    def legacy_native(encoded):
        assert events[-1] == "reserve"
        events.append("native-none")
        return None
    monkeypatch.setattr(fss_source._native, "resolve_experiment", legacy_native)
    with pytest.raises(fss_source.FssSourceError, match=expected):
        fss_source.resolve_client_source(experiment)
    assert events == ["reserve", "native", "release", "reserve", "native-none", "release"]


def test_decoder_metadata_pressure_rejects_before_source_inspection(monkeypatch):
    from pllm.deployment.network import NetworkError
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(fss_source, "_experiment", lambda *_: pytest.fail("unreserved validation"))
    monkeypatch.setattr(fss_source, "_resolve_client_source", lambda *_, **__: pytest.fail("unreserved source inspection"))
    def reject(*_):
        raise NetworkError("CLIENT_CAPACITY_CHANGED")
    monkeypatch.setattr(resources, "reserve_incremental_memory", reject)
    with pytest.raises(NetworkError, match="CAPACITY_CHANGED"):
        fss_source.resolve_client_source(configuration("decoder"))


@pytest.mark.parametrize("extra,error", [(True, TypeError), (False, TypeError), (1.0, TypeError),
    ("1", TypeError), (None, TypeError), (-1, ValueError), (sys.maxsize, OverflowError)])
def test_metadata_extra_bytes_refuses_before_reservation(monkeypatch, extra, error):
    monkeypatch.setattr(resources, "reserve_incremental_memory",
                        lambda *_: pytest.fail("invalid extra reached reservation"))
    with pytest.raises(error):
        with tokenizer_admission.reserve_decoder_metadata(extra_bytes=extra):
            pytest.fail("invalid extra entered owner scope")


@pytest.mark.parametrize("extra", [0, 96, sys.maxsize - (384 << 20)])
def test_metadata_extra_bytes_checked_sum_preserves_baseline(monkeypatch, extra):
    amounts = []
    @contextmanager
    def reserve(amount):
        amounts.append(amount)
        yield
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    with tokenizer_admission.reserve_decoder_metadata(extra_bytes=extra):
        assert amounts == [(384 << 20) + extra]


@pytest.mark.parametrize("capacity", ["capsule", "decoder"])
@pytest.mark.parametrize("native_failure", [False, True])
def test_fss_owner_precedes_serialization_native_and_io_without_census_and_drops_failed_handle(
        monkeypatch, capacity, native_failure):
    import pllm.configuration as config
    from pllm.configuration import Experiment
    events, references = [], []
    class Handle:
        pass
    @contextmanager
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144
        events.append("reserve")
        try:
            yield
        finally:
            assert all(reference() is None for reference in references)
            events.append("release")
    original_encode = Experiment.canonical_bytes
    def census(*args, **kwargs):
        pytest.fail("FSS called descriptive canonical census")
    def encode(experiment):
        assert events == ["reserve"]
        events.append("serialize")
        return original_encode(experiment)
    def native(encoded):
        assert events == ["reserve", "serialize"]
        assert type(encoded) is bytes and 0 < len(encoded) <= 32768
        events.append("native")
        handle = Handle()
        references.append(weakref.ref(handle))
        if native_failure:
            raise RuntimeError("native metadata failure")
        return handle  # Discovery handle must not escape _experiment.
    class Root:
        def expanduser(self):
            return self
        def exists(self):
            return True
        def is_dir(self):
            assert events == ["reserve", "serialize", "native"]
            assert all(reference() is None for reference in references)
            events.append("io")
            return False
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(fss_source._native, "resolve_experiment", native)
    monkeypatch.setattr(fss_source._native, "fss_source_contract", lambda *_: pytest.fail("unexpected contract"))
    monkeypatch.setattr(fss_source._native, "FssSourceBuilder", lambda *_: pytest.fail("unexpected builder"))
    monkeypatch.setattr(config, "_bounded_canonical_preflight", census)
    assert not hasattr(fss_source, "_bounded_canonical_preflight")
    monkeypatch.setattr(Experiment, "canonical_bytes", encode)
    monkeypatch.setattr(fss_source, "Path", lambda _: Root())
    error = RuntimeError if native_failure else fss_source.FssSourceError
    with pytest.raises(error):
        fss_source.resolve_client_source(configuration(capacity))
    assert events == ["reserve", "serialize", "native"] + ([] if native_failure else ["io"]) + ["release"]


@pytest.mark.parametrize("entry", ["runtime_contract", "description"])
def test_fss_recheck_and_descriptive_validation_own_failure_cleanup_scope(monkeypatch, entry):
    events, references = [], []
    class Handle:
        pass
    @contextmanager
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144
        events.append("reserve")
        try:
            yield
        finally:
            assert all(reference() is None for reference in references)
            events.append("release")
    def native(encoded):
        assert events == ["reserve"]
        events.append("native")
        handle = Handle()
        references.append(weakref.ref(handle))
        raise RuntimeError("recheck native metadata failure")
    experiment = configuration("decoder")
    # Metadata-only fixture; this test refuses during validation, before source
    # identity/config/IO. It is not an authenticated or executable source witness.
    frozen = fss_source.FrozenFssSource(experiment.pipeline.model, None, b"", b"{}", b"{}", b"{}",
        "1" * 64, "2" * 64, "3" * 64, b"", b"{}", b"{}", (), ())
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(fss_source._native, "resolve_experiment", native)
    monkeypatch.setattr(fss_source.io, "_read_bounded", lambda *_: pytest.fail("unexpected source IO"))
    with pytest.raises(RuntimeError, match="recheck native metadata failure"):
        if entry == "runtime_contract":
            frozen.runtime_contract(experiment, 1, 1)
        else:
            fss_source._load_source(experiment, expected_pins={}, source=frozen, describe_only=True)
    assert events == ["reserve", "native", "release"]


@pytest.mark.parametrize("describe", [False, True])
def test_fss_supplied_owner_pin_error_still_precedes_contract_and_source_io(monkeypatch, describe):
    events = []
    experiment = _tensor_decoder_configuration()
    frozen = fss_source.FrozenFssSource(experiment.pipeline.model, None, b"", b"{}", b"{}", b"{}",
        "1" * 64, "2" * 64, "3" * 64, b"", b"{}", b"{}", (), ())
    @contextmanager
    def reserve(*, extra_bytes=0):
        assert extra_bytes == 96 + 6144
        events.append("reserve")
        try:
            yield
        finally:
            events.append("release")
    def validate(value):
        assert value is experiment and events == ["reserve"]
        events.append("validate")
    def forbidden(*args, **kwargs):
        pytest.fail("bad supplied pins reached contract/source IO")
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata", reserve)
    monkeypatch.setattr(fss_source, "_experiment", validate)
    monkeypatch.setattr(fss_source.FrozenFssSource, "runtime_contract", forbidden)
    monkeypatch.setattr(fss_source, "_runtime_contract_in_metadata", forbidden)
    monkeypatch.setattr(fss_source.io, "_read_bounded", forbidden)
    with pytest.raises(fss_source.FssSourceError, match="snapshot pins differ"):
        fss_source._load_source(experiment, source=frozen, expected_pins={}, describe_only=describe)
    assert events == (["reserve", "validate", "release"] if describe else [])


@pytest.mark.parametrize("fault", ["validation", "validation-baseexception", "schedule"])
@pytest.mark.parametrize("observer_type", [None, RuntimeError, KeyboardInterrupt])
def test_description_validation_notifies_once_inside_metadata_preserving_failure(
        monkeypatch, fault, observer_type):
    events, failures = [], []
    active_charge = 0
    original = KeyboardInterrupt("validation failure") if fault == "validation-baseexception" else RuntimeError(
        "validation failure")
    observer_error = None if observer_type is None else observer_type("observer failure")

    @contextmanager
    def reserve(*, extra_bytes):
        nonlocal active_charge
        assert extra_bytes == 96 + 6144
        active_charge = extra_bytes
        events.append("reserve")
        try:
            yield
        except BaseException as error:
            failures.append(error)
            assert events == ["reserve", "validate", "notify"]
            raise
        finally:
            events.append("release")
            active_charge = 0

    def validate(experiment):
        assert active_charge == 96 + 6144
        events.append("validate")
        if fault != "schedule":
            raise original

    def notify():
        assert active_charge == 96 + 6144
        assert events == ["reserve", "validate"]
        events.append("notify")
        if observer_error is not None:
            raise observer_error

    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96)
    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata", reserve)
    monkeypatch.setattr(fss_source, "_experiment", validate)
    expected = fss_source.FssSourceError if fault == "schedule" else type(original)
    with pytest.raises(expected) as caught:
        fss_source._load_source(configuration("decoder"), expected_pins={}, describe_only=True, on_failure=notify)
    assert len(failures) == 1 and caught.value is failures[0] and caught.value is not observer_error
    if fault == "schedule":
        assert str(caught.value) == "FuseFSS description requires tensor-v1 or tensor-rms-v1"
    else:
        assert caught.value is original
    assert events == ["reserve", "validate", "notify", "release"] and active_charge == 0


def test_fss_runtime_contract_callee_frame_retires_metadata_before_reservation(monkeypatch):
    # Frame-custody double only: real bytes cannot be weak-referenced. No native
    # allocation/secure-erasure or completed-source-authentication claim.
    references, events = [], []
    class Metadata:
        pass
    experiment = configuration("decoder")
    frozen = fss_source.FrozenFssSource(experiment.pipeline.model, None, b"", b"{}", b"{}", b"{}",
        "1" * 64, "2" * 64, "3" * 64, b"", b"{}", b"{}", (), ())
    def validate(value):
        assert value is experiment and events == ["reserve"]
        metadata = Metadata()
        references.append(weakref.ref(metadata))
        return fss_source._FssAdmission(metadata, None, fss_source._policy(experiment), None)
    @contextmanager
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144
        events.append("reserve")
        try:
            yield
        finally:
            assert all(reference() is None for reference in references)
            events.append("release")
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(fss_source, "_resolved_experiment", validate)
    with pytest.raises(fss_source.FssSourceError, match="exact admitted Experiment"):
        frozen.runtime_contract(experiment, 1, 1)
    assert events == ["reserve", "release"]


@pytest.mark.parametrize("cut", ["clone", "contract", "close"])
def test_selected_bound_owner_failure_retires_inside_metadata(monkeypatch, cut):
    """Failure orchestration only: no fake owner is accepted as native binding."""
    from test_fss_source import selected_experiment
    from pllm.runtime.fss_protocol import clear_failure_frames
    from pathlib import Path
    exp = selected_experiment(Path("unused"))
    encoded = exp.canonical_bytes()
    events, refs = [], []
    active_charge = 0

    class Handle:
        pass

    def resolve(payload):
        assert active_charge == 96 + 6144 and payload == encoded
        handle = Handle()
        refs.append(weakref.ref(handle))
        events.append("resolve")
        return handle

    class BoundOnly:
        @staticmethod
        def from_resolved(handle, config, rows, outputs):
            assert active_charge == 96 + 6144 and refs[-1]() is handle
            events.append("clone")
            clone = Handle()  # Weakref-only orchestration witness, not native authority.
            refs.append(weakref.ref(clone))
            if cut == "clone":
                raise ValueError("clone failure")
            class Builder:
                def __init__(self, owned_clone):
                    self.clone = owned_clone
                def source_contract(self, *_):
                    events.append("contract")
                    raise ValueError("contract failure")
                def close(self):
                    assert active_charge == 96 + 6144
                    events.append("close")
                    if cut == "close":
                        raise ValueError("close failure")
            builder = Builder(clone)
            refs.append(weakref.ref(builder))
            return builder

    @contextmanager
    def reserve(*, extra_bytes):
        nonlocal active_charge
        assert extra_bytes == 96 + 6144
        active_charge = extra_bytes
        try:
            yield
        except BaseException as error:
            clear_failure_frames(error)
            assert refs and all(ref() is None for ref in refs)
            events.append("retired")
            raise
        finally:
            active_charge = 0

    frozen = fss_source.FrozenFssSource(exp.pipeline.model, Path("unused"), encoded, b"{}", b"{}",
        b'{"capacity":"decoder","source_float32_bytes":4}',
        "a" * 64, "b" * 64, "c" * 64, b"{}", b"{}", b"{}", (), ())
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96)
    monkeypatch.setattr(fss_source._native, "resolve_experiment", resolve)
    monkeypatch.setattr(fss_source._native, "FssSourceBuilder", BoundOnly)
    monkeypatch.setattr(fss_source._native, "fss_source_contract", lambda *_: pytest.fail("legacy fallback"))
    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata", reserve)
    monkeypatch.setattr(fss_source, "_unchanged", lambda *_: None)
    with pytest.raises(ValueError, match=f"{cut} failure"):
        frozen.runtime_contract(exp, 1, 2)
    assert events == (["resolve", "clone", "retired"] if cut == "clone" else
                      ["resolve", "clone", "contract", "close", "retired"])


def _bound_load_metadata_doubles(monkeypatch, *, fault=None, custody=False, describe=False, cleanup_fault=None):
    """Python orchestration/temporary-frame witnesses only, never native fit.

    Weakrefs track newly created callee metadata, not caller snapshot/custody
    owners. No native parsing, tensor import or role execution is performed.
    """
    import hashlib
    import json
    import struct
    from pathlib import Path
    from types import SimpleNamespace

    class Injected(RuntimeError):
        pass
    class Temporary(dict):
        pass

    experiment = configuration("decoder")
    if describe:
        experiment = _tensor_decoder_configuration()
    profile = experiment.pipeline.components["linear"].params["numeric_profile"]
    record = {"capacity": "decoder", "numeric_profile": profile, "source_float32_bytes": 4,
              "source_shapes": {"weight": [1]}, "vocabulary": 1}
    if describe:
        record["online_schedule"] = "tensor-v1"
    contract_bytes = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    lock = {"files": []}
    lock_bytes = b'{"files":[]}'
    identity = ("fixture-identity",)
    specs = (("weight", ("data.safetensors", (1,), "F32", 0, 4)),)
    source = fss_source.FrozenFssSource(experiment.pipeline.model, Path("/metadata-fixture"),
        b"fixture-experiment", b"{}", b"{}", contract_bytes, "1" * 64, "2" * 64,
        "3" * 64, b"", lock_bytes, b"{}", (("data.safetensors", identity),), dict(specs))
    pins = source.snapshot_pins
    state = SimpleNamespace(events=[], active=0, reservations=0, references=[],
        builder_closes=0, program_closes=0, cache_clears=0, notifications=0,
        program=None, notification_depths=[], description={"complete": True, "fixture": "description-only"})
    builder_error, store_error = Injected("builder cleanup"), Injected("store cleanup")
    frame = struct.pack("<f", 1.0)
    input_hash = hashlib.sha256(b"pllm.fss.original-ieee-stream.v1\0")
    input_hash.update(struct.pack("<Q", 6) + b"weight" + b"\x00")
    input_hash.update(struct.pack("<QQ", 1, 1) + frame)

    def active(event):
        assert state.active == 1
        state.events.append(event)

    def temporary(contents):
        value = Temporary(contents)
        state.references.append(weakref.ref(value))
        return value

    @contextmanager
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144 and state.active == 0
        state.reservations += 1
        state.events.append("reserve")
        state.active += 1
        try:
            yield
        finally:
            # The actual shared context clears inactive failed callee frames
            # before this underlying reservation's __exit__ runs.
            assert all(reference() is None for reference in state.references)
            assert state.active == 1
            state.active -= 1
            state.events.append("release")

    def contract(owner, intent, rows, outputs, *, admission=None):
        active("contract")
        assert owner is source and intent is experiment and (rows, outputs) == (3, 3)
        return contract_bytes

    def document(payload, label, limit=1 << 20):
        active(label)
        assert type(payload) is bytes and 0 < len(payload) <= limit
        value = temporary(json.loads(payload))
        if {"source contract": "contract", "source lock": "lock", "program manifest": "manifest"}.get(label) == fault:
            raise Injected(label)
        return value

    class Store:
        def clear_cache(self):
            state.cache_clears += 1
            state.events.append("clear-cache")
            if cleanup_fault in {"store", "both"}:
                raise store_error

    class Program:
        def close(self):
            state.program_closes += 1
            state.events.append("close-program")
        def manifest(self, bound):
            active("manifest")
            assert bound == contract_bytes
            return json.dumps({"schema": "pllm.fss.channel.program.v1",
                "contract": hashlib.sha256(bound).hexdigest(), "input_digest": input_hash.hexdigest(),
                "profile": profile, "initial": 3, "selections": 3, "vocabulary": 1,
                "source": "4" * 64, "program": "5" * 64}, sort_keys=True, separators=(",", ":")).encode()

    class Builder:
        def __init__(self, config, rows, outputs, numeric_profile, *, capacity):
            active("builder")
            assert config == b"{}" and (rows, outputs) == (3, 3)
            assert numeric_profile == profile and capacity == "decoder"
        def append(self, name, dtype, begin, payload):
            active("append")
            assert (name, dtype, begin, payload) == ("weight", "F32", 0, frame)
        def seal(self):
            active("seal")
            state.program = Program()
            return state.program
        def describe_tensor(self, *, work_policy=None, observe_peer_frames=False):
            active("describe")
            assert work_policy == "mixed-work-40" and observe_peer_frames is True
            return state.description
        def close(self):
            state.builder_closes += 1
            state.events.append("close-builder")
            if cleanup_fault in {"builder", "both"}:
                raise builder_error

    class Custody:
        disk = None
        def __init__(self):
            self.source, self.pins, self.owners = source, pins, {}
        def begin(self):
            active("custody-begin")
        def returned(self):
            active("custody-returned")
        def acquired(self, slot, owner, *, replaces=None):
            active(f"custody-{slot}")
            self.owners[slot] = owner
            if replaces is not None:
                del self.owners[replaces]
        def retire(self):
            # Explicit external-owner action, not loader cleanup or a production
            # retirement proof. The loader must leave these owners untouched.
            for slot in (3, 2, 1, 0):
                owner = self.owners.pop(slot, None)
                if owner is not None:
                    owner.clear_cache() if slot == 0 else owner.close()

    custodian = Custody() if custody else None

    def store(root, identities, contract_record, *, _custody=None):
        active("store")
        assert root == source.path and identities is source._identities
        assert contract_record == record and _custody is custodian
        value = Store()
        if _custody is not None:
            _custody.begin()
            _custody.acquired(0, value)
        # A returned store followed by incompatible metadata exercises the real
        # loader's acquired-store cleanup, rather than an unowned fake flag.
        return value, temporary({} if fault == "store" else dict(specs))

    def locked(root, model, size, identities, capacity):
        active("locked")
        assert root == source.path and model is source.model and size == 4
        assert identities is source._identities and capacity == "decoder"
        return source.checkpoint_digest, source.source_lock_digest, lock

    def read_range(path, actual_identity, offset, count, *, limit):
        active("read")
        assert path == source.path / "data.safetensors" and actual_identity is identity
        assert offset == 0 and count == 4 and limit == fss_source._FRAME
        return frame

    def notify():
        state.notifications += 1
        state.notification_depths.append(state.active)
        state.events.append("notify")

    def validate(intent):
        active("validate")
        assert describe and intent is experiment
        return source.experiment_bytes, source.model, profile, "decoder"

    def resolve(intent):
        active("resolve")
        assert intent is experiment
        return fss_source._FssAdmission(source.experiment_bytes, source.model, fss_source._policy(experiment), None)

    def forbidden_public_contract(*args, **kwargs):
        pytest.fail("loader nested the public runtime-contract reservation")

    def load():
        return fss_source._load_source(experiment, expected_pins=pins, source=source,
            on_failure=notify, describe_only=describe, work_policy="mixed-work-40" if describe else None,
            observe_peer_frames=describe, _custody=custodian)

    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(fss_source._native, "resolved_experiment_fixed_owner_bytes", lambda: 96, raising=False)
    monkeypatch.setattr(fss_source._native, "FssSourceBuilder", Builder)
    monkeypatch.setattr(fss_source, "_runtime_contract_in_metadata", contract)
    monkeypatch.setattr(fss_source.FrozenFssSource, "runtime_contract", forbidden_public_contract)
    monkeypatch.setattr(fss_source, "_experiment", validate)
    monkeypatch.setattr(fss_source, "_resolved_experiment", resolve)
    monkeypatch.setattr(fss_source, "_document", document)
    monkeypatch.setattr(fss_source, "_locked", locked)
    monkeypatch.setattr(fss_source, "_store", store)
    monkeypatch.setattr(fss_source, "_rotary_specs", lambda _: ())
    monkeypatch.setattr(fss_source.io, "_read_range", read_range)
    return SimpleNamespace(state=state, source=source, experiment=experiment, pins=pins,
        contract_bytes=contract_bytes, custody=custodian, load=load, notify=notify, error=Injected,
        builder_error=builder_error, store_error=store_error)


@pytest.mark.parametrize("resolve", [False, True])
def test_load_bound_metadata_scope_precedes_contract_lock_store_without_nested_recheck(monkeypatch, resolve):
    fixture = _bound_load_metadata_doubles(monkeypatch)
    if resolve:
        def resolve_source(experiment, *, expected_pins, lifecycle, on_failure):
            assert experiment is fixture.experiment and expected_pins is fixture.pins
            assert fixture.state.active == 0 and on_failure is not None
            fixture.state.events.append("resolve")
            return fixture.source
        monkeypatch.setattr(fss_source, "resolve_client_source", resolve_source)
        loaded = fss_source._load_source(fixture.experiment, expected_pins=fixture.pins,
                                         on_failure=fixture.notify)
    else:
        loaded = fixture.load()
    state = fixture.state
    assert state.reservations == 1 and state.active == 0 and state.notifications == 0
    assert state.events.index("reserve") < state.events.index("contract") < state.events.index("source contract")
    assert state.events.index("source contract") < state.events.index("source lock") < state.events.index("store")
    assert state.events[-1] == "release" and all(ref() is None for ref in state.references)
    if resolve:
        assert state.events[0] == "resolve"
    assert type(loaded) is fss_source.LoadedFssSource and loaded.source is fixture.source
    assert loaded.native_program is state.program and loaded.contract_bytes == fixture.contract_bytes
    assert state.program_closes == 0 and state.builder_closes == state.cache_clears == 1
    loaded.close()
    loaded.close()
    assert state.program_closes == 1


@pytest.mark.parametrize("fault", ["contract", "lock", "store", "manifest"])
@pytest.mark.parametrize("custody", [False, True])
def test_load_bound_metadata_failure_retires_callee_temporaries_before_release(monkeypatch, fault, custody):
    fixture = _bound_load_metadata_doubles(monkeypatch, fault=fault, custody=custody)
    error = fss_source.FssSourceError if fault == "store" else fixture.error
    with pytest.raises(error):
        fixture.load()
    state = fixture.state
    assert state.reservations == 1 and state.active == 0 and state.notifications == 1
    assert state.events.index("notify") < state.events.index("release")
    assert state.references and all(reference() is None for reference in state.references)
    acquired_store, acquired_program = fault in {"store", "manifest"}, fault == "manifest"
    if custody:
        assert (state.builder_closes, state.program_closes, state.cache_clears) == (0, 0, 0)
        fixture.custody.retire()
    assert state.cache_clears == int(acquired_store)
    assert state.builder_closes == state.program_closes == int(acquired_program)
    if acquired_program:
        assert state.events.index("notify") < state.events.index("close-program")
    if acquired_store:
        assert state.events.index("notify") < state.events.index("clear-cache")
    if not custody:
        assert state.events[-1] == "release"


@pytest.mark.parametrize("custody", [False, True])
def test_load_bound_metadata_acquisition_refusal_notifies_once_without_metadata_work(monkeypatch, custody):
    fixture = _bound_load_metadata_doubles(monkeypatch, custody=custody)
    def refuse(amount):
        assert amount == (384 << 20) + 96 + 6144
        fixture.state.events.append("refused")
        raise RuntimeError("metadata acquisition refused")
    monkeypatch.setattr(resources, "reserve_incremental_memory", refuse)
    with pytest.raises(RuntimeError, match="metadata acquisition refused"):
        fixture.load()
    state = fixture.state
    assert state.events == ["refused", "notify"] and state.notifications == 1
    assert state.references == [] and state.program is None and state.active == 0
    assert (state.builder_closes, state.program_closes, state.cache_clears) == (0, 0, 0)
    if custody:
        assert fixture.custody.owners == {}


@pytest.mark.parametrize("custody", [False, True])
def test_load_bound_metadata_success_transfers_live_program_without_double_close(monkeypatch, custody):
    import json
    fixture = _bound_load_metadata_doubles(monkeypatch, custody=custody)
    loaded = fixture.load()
    state = fixture.state
    assert type(loaded) is fss_source.LoadedFssSource and loaded.source is fixture.source
    assert loaded.native_program is state.program and not loaded._closed and state.program_closes == 0
    assert loaded.contract_bytes == fixture.contract_bytes
    policy = json.loads(loaded.contract_bytes)
    assert policy["capacity"] == "decoder" and "online_schedule" not in policy and "material_delivery" not in policy
    assert state.reservations == 1 and state.active == state.notifications == 0
    if custody:
        assert state.builder_closes == state.cache_clears == 0
        assert fixture.custody.owners[3] is loaded and 2 not in fixture.custody.owners
        fixture.custody.retire()
    else:
        assert state.builder_closes == state.cache_clears == 1
    loaded.close()
    loaded.close()
    assert (state.builder_closes, state.program_closes, state.cache_clears) == (1, 1, 1)


@pytest.mark.parametrize("custody", [False, True])
def test_load_bound_metadata_descriptive_terminal_stays_before_seal_and_manifest(monkeypatch, custody):
    fixture = _bound_load_metadata_doubles(monkeypatch, custody=custody, describe=True)
    assert fixture.load() is fixture.state.description
    state = fixture.state
    assert state.program is None and "seal" not in state.events and "manifest" not in state.events
    assert state.events.index("describe") < state.events.index("release", state.events.index("describe"))
    assert state.active == state.notifications == 0 and state.reservations == 2
    if custody:
        assert state.builder_closes == state.cache_clears == 0
        fixture.custody.retire()
    assert state.builder_closes == state.cache_clears == 1 and state.program_closes == 0


def test_load_bound_metadata_resolver_failure_keeps_shared_notification_idempotent(monkeypatch):
    fixture = _bound_load_metadata_doubles(monkeypatch)
    def resolve(experiment, *, expected_pins, lifecycle, on_failure):
        assert experiment is fixture.experiment and expected_pins is fixture.pins
        assert fixture.state.active == 0
        on_failure()
        raise RuntimeError("source resolution failed")
    monkeypatch.setattr(fss_source, "resolve_client_source", resolve)
    with pytest.raises(RuntimeError, match="source resolution failed"):
        fss_source._load_source(fixture.experiment, expected_pins=fixture.pins, on_failure=fixture.notify)
    assert fixture.state.events == ["notify"] and fixture.state.notifications == 1
    assert fixture.state.reservations == 0 and fixture.state.references == []


@pytest.mark.parametrize("cleanup_fault", ["builder", "store", "both"])
@pytest.mark.parametrize("body_error", [False, True])
def test_load_bound_cleanup_failures_notify_inside_metadata_and_preserve_exception_order(
        monkeypatch, cleanup_fault, body_error):
    fixture = _bound_load_metadata_doubles(monkeypatch,
        fault="manifest" if body_error else None, cleanup_fault=cleanup_fault)
    with pytest.raises(fixture.error) as raised:
        fixture.load()
    state = fixture.state
    expected = fixture.builder_error if cleanup_fault == "builder" else fixture.store_error
    assert raised.value is expected
    assert state.builder_closes == state.cache_clears == 1  # Both cleanup attempts.
    assert state.program_closes == int(body_error)
    assert state.notifications == 1 and state.notification_depths == [1]
    assert state.events.index("close-builder") < state.events.index("clear-cache")
    assert state.events.index("notify") < state.events.index("release")
    if body_error:
        assert state.events.index("notify") < state.events.index("close-program") < state.events.index("close-builder")
    else:
        assert state.events.index("clear-cache") < state.events.index("notify")
    context = raised.value.__context__
    if cleanup_fault == "both":
        assert context is fixture.builder_error  # Store failure wins; builder is chained.
        context = context.__context__
    if body_error:
        assert isinstance(context, fixture.error) and str(context) == "program manifest"
        assert context.__context__ is None
    else:
        assert context is None
    assert all(reference() is None for reference in state.references)
    assert state.active == 0 and state.events[-1] == "release"
    # Successful-body cleanup failure does not invent explicit program.close.
    # Test holds a mock program for call inspection; real Rust Drop is unmeasured.


@pytest.mark.parametrize("observer_error", [RuntimeError, KeyboardInterrupt])
def test_load_bound_cleanup_observer_error_preserves_policy_and_metadata_order(monkeypatch, observer_error):
    fixture = _bound_load_metadata_doubles(monkeypatch, cleanup_fault="builder")
    observer = observer_error("cleanup observer failure")
    def failure():
        fixture.notify()
        raise observer
    expected = fixture.builder_error
    with pytest.raises(type(expected)) as caught:
        fss_source._load_source(fixture.experiment, expected_pins=fixture.pins,
                               source=fixture.source, on_failure=failure)
    assert caught.value is expected
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert observer.__context__ is fixture.builder_error
    state = fixture.state
    assert state.builder_closes == state.cache_clears == 1
    assert state.notifications == 1 and state.notification_depths == [1]
    assert state.events.index("close-builder") < state.events.index("clear-cache") < state.events.index("notify") < state.events.index("release")
    assert state.active == 0 and all(reference() is None for reference in state.references)
    # Retained exceptions witness chaining, not retirement. No native Drop or
    # program-retirement claim for successful-body cleanup failure.


@pytest.mark.parametrize("custody", [False, True])
def test_load_bound_metadata_enter_refusal_notifies_without_exit_or_acquired_owners(monkeypatch, custody):
    fixture = _bound_load_metadata_doubles(monkeypatch, custody=custody)
    class RefusingLease:
        def __enter__(self):
            fixture.state.events.append("enter-refused")
            raise RuntimeError("metadata enter refused")
        def __exit__(self, kind, error, traceback):
            fixture.state.events.append("unexpected-exit")
            pytest.fail("failed __enter__ must not call __exit__")
    def reserve(amount):
        assert amount == (384 << 20) + 96 + 6144
        fixture.state.events.append("construct")
        return RefusingLease()
    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    with pytest.raises(RuntimeError, match="metadata enter refused"):
        fixture.load()
    state = fixture.state
    assert state.events == ["construct", "enter-refused", "notify"]
    assert state.notifications == 1 and state.notification_depths == [0]
    assert state.references == [] and state.program is None and state.active == 0
    assert (state.builder_closes, state.program_closes, state.cache_clears) == (0, 0, 0)
    if custody:
        assert fixture.custody.owners == {}
