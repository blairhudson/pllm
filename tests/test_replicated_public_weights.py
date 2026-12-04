"""Explicit public-weight adaptation: private feedback, storage and ownership."""

import json
import asyncio
from contextlib import AsyncExitStack, contextmanager
from contextvars import ContextVar
import math
import os
from pathlib import Path
import threading

import numpy as np
import psutil
import pytest
import httpx

from pllm import AsyncOpenAI, Deployment, ExecutionBudget, Model, OpenAI, _native
from pllm.configuration import Experiment
from pllm.model_loader import _canonical
from pllm.protocols import PumaThreePartyDecoder
from pllm.profiles import PumaThreePartyCpu, resolve_runtime_composition
from pllm.runtime import checkpoint_shards, source_io
from pllm.runtime.delegated_decoder import _encode_config
from pllm.runtime.replicated_source import admit_source

from test_replicated_sdk import (
    SYNTHETIC_BRANCHES, SYNTHETIC_TEMPLATE, active_sessions, experiment_fixture,
    native_execution, rendered_synthetic_branch_ids,
)


def test_public_mode_is_explicit_serializable_and_has_separate_numeric_identity(tmp_path):
    private = experiment_fixture(tmp_path)
    public = private.with_params(pipeline__components__linear__weights="public")
    assert not private.pipeline.components["linear"].params
    assert public.pipeline.components["linear"].params["weights"] == "public"
    assert private.configuration_digest() != public.configuration_digest()
    assert resolve_runtime_composition(private.pipeline).numeric_profile != resolve_runtime_composition(public.pipeline).numeric_profile
    assert Experiment.from_spec(public.to_spec()).configuration_digest() == public.configuration_digest()
    for invalid in ("secret", True, None):
        with pytest.raises((TypeError, ValueError)):
            PumaThreePartyDecoder(weights=invalid)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_public_source_keeps_native_feedback_private(tmp_path, family):
    experiment = experiment_fixture(tmp_path, family=family, weights="public", active=True)
    source = admit_source(experiment)
    assert source.contract["weights"] == "public"
    # Independent sign-margin oracle from the active-body fixture, with the
    # same full-prefix recomputation and fresh party-local PRSS each request.
    assert native_execution(source, experiment, (2, 2, 3, 3), 2) == (4, 4)
    assert native_execution(source, experiment, (2, 2, 4, 3), 2) == (1, 1)


def test_public_weights_are_local_files_and_only_tokens_get_secret_share_frames(tmp_path):
    experiment = experiment_fixture(tmp_path, weights="public")
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    worker = None
    before = psutil.Process().num_fds()
    try:
        value = json.loads(manifest)
        assert value["weights"] == "public"
        key, offset, frames = publisher.next_chunk()
        assert (key, offset) == ("input.tokens", 0)
        assert [len(frame) for frame in frames] == [32, 32, 32]
        assert publisher.next_chunk() is None
        worker = _native.ReplicatedWorker(manifest, 0)
        source.populate_public_worker(worker, lambda: False)
        assert psutil.Process().num_fds() > before
    finally:
        if worker is not None:
            worker.close()
        publisher.close()
    assert psutil.Process().num_fds() == before


@pytest.mark.parametrize("checked", [False, True])
def test_public_file_import_rejects_value_substitution_and_burns_owner(tmp_path, monkeypatch, checked):
    experiment = experiment_fixture(tmp_path, weights="public")
    if checked:
        experiment = experiment.with_params(pipeline__components__linear__range_policy="checked")
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    constructor = _native.ReplicatedWorker._from_source_request if checked else _native.ReplicatedWorker
    worker = constructor(manifest, 0)
    before = psutil.Process().num_fds()
    original = checkpoint_shards._source_float_frame
    changed = []

    def corrupt(*args):
        data = original(*args)
        if not changed:
            array = np.frombuffer(data, dtype="<f4").copy()
            array[0] += 0.125
            changed.append(True)
            return array.tobytes()
        return data

    monkeypatch.setattr(checkpoint_shards, "_source_float_frame", corrupt)
    try:
        with pytest.raises((ValueError, source_io.DelegatedSourceError)):
            source.populate_public_worker(worker, lambda: False)
        assert changed
        with pytest.raises(ValueError, match="retired"):
            worker.call("offer", b"", 0)
    finally:
        worker.close()
        publisher.close()
    assert psutil.Process().num_fds() == before


def test_public_matrix_bounds_match_independent_source_rows_and_bind_manifest(tmp_path):
    experiment = experiment_fixture(tmp_path, weights="public", active=True)
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    try:
        value = json.loads(manifest)
        encoded = {}

        def collect(key, offset, frame):
            # Independent source float32 multiplication and truncation to Q18.
            words = (np.frombuffer(frame, dtype="<f4") * np.float32(1 << 18)).astype(np.int64)
            target = encoded.setdefault(key, [])
            assert len(target) == offset
            target.extend(map(int, words))

        source._append_source(sorted(source.source_shapes.items()), collect, lambda: False)
        for key, descriptor in value["tensors"].items():
            shape = descriptor["shape"]
            if len(shape) == 2:
                rows = np.asarray(encoded[key], dtype=np.int64).reshape(shape)
                assert descriptor["row_l1"] == max(sum(abs(int(v)) for v in row) for row in rows)
                assert descriptor["row_squared_norm"] == max(sum(int(v) ** 2 for v in row) for row in rows)
                assert descriptor["row_l1_squared_sum"] == sum(sum(abs(int(v)) for v in row) ** 2 for row in rows)
            else:
                assert "row_l1" not in descriptor
                assert "row_squared_norm" not in descriptor
                assert "row_l1_squared_sum" not in descriptor
        # Native program commitments reject a changed certificate before a
        # worker can accept checkpoint frames or enter setup.
        value["tensors"]["model.embed_tokens.weight"]["row_l1"] -= 1
        with pytest.raises(ValueError, match="program differs|row bound"):
            _native.ReplicatedWorker(_canonical(value), 0)
    finally:
        publisher.close()


@pytest.mark.parametrize("checked", [False, True])
def test_public_sdk_three_workers_complete_two_private_branches(tmp_path, checked):
    experiment = experiment_fixture(tmp_path, weights="public", active=True, chat_template=SYNTHETIC_TEMPLATE)
    if checked:
        experiment = experiment.with_params(pipeline__components__linear__range_policy="checked",
            pipeline__components__linear__max_abs_activation=256)
    rendered_synthetic_branch_ids(admit_source(experiment))
    captured = []
    with OpenAI(experiment=experiment, timeout=300) as client:
        client._core._result_hook = captured.append
        for prompt, _, expected in SYNTHETIC_BRANCHES:
            response = client.responses.create(input=prompt, max_output_tokens=2)
            assert response.usage.output_tokens == 2
            assert captured[-1].selected == expected
            assert active_sessions(client._core) == [0, 0, 0]
        audit = client._core.audit.to_dict()
        assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0


@pytest.mark.parametrize("change", ["commitment", "row_bound", "path_key"])
def test_checked_source_entry_rejects_manifest_tensor_substitution(tmp_path, change):
    experiment = experiment_fixture(tmp_path, weights="public", active=True).with_params(
        pipeline__components__linear__range_policy="checked")
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    owner = None
    try:
        # Entry begins import; intact bytes must also populate/seal successfully.
        owner = _native.ReplicatedWorker._from_source_request(manifest, 0)
        source.populate_public_worker(owner, lambda: False)
        owner.close()
        owner = None
        value = json.loads(manifest)
        original_source = value["source"][:]
        key = "model.embed_tokens.weight"
        if change == "commitment":
            commitment = value["tensors"][key]["digest"]
            assert isinstance(commitment, list) and len(commitment) == 32
            commitment[0] ^= 1
        elif change == "row_bound":
            value["tensors"][key]["row_l1"] -= 1
        else:
            value["tensors"][str(tmp_path / "unrelated-host-file")] = value["tensors"].pop(key)
        assert value["source"] == original_source
        with pytest.raises(ValueError):
            owner = _native.ReplicatedWorker._from_source_request(_canonical(value), 0)
            source.populate_public_worker(owner, lambda: False)
    finally:
        if owner is not None:
            owner.close()
        publisher.close()


class _NativeUseObserver:
    """Test-only use/close ordering, independent of populate's return/raise."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.closed = False

    @contextmanager
    def operation(self):
        with self.lock:
            assert not self.closed, "native operation after close"
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1

    def close(self, close):
        with self.lock:
            assert self.active == 0, "native close while operation active"
            self.closed = True
        return close()  # Repeated cleanup close is legitimate; errors unchanged.


def test_native_use_observer_rejects_close_while_active_and_use_after_close():
    observer = _NativeUseObserver()
    closed = []
    original = ValueError("original operation failure")
    with pytest.raises(ValueError) as caught:
        with observer.operation():
            with pytest.raises(AssertionError, match="while operation active"):
                observer.close(lambda: closed.append(True))
            assert not closed and not observer.closed
            raise original
    assert caught.value is original and observer.active == 0
    observer.close(lambda: closed.append(True))
    observer.close(lambda: closed.append(True))
    assert closed == [True, True]
    with pytest.raises(AssertionError, match="after close"):
        with observer.operation():
            pytest.fail("operation entered after close")
    assert observer.active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("checked,family", [
    (False, "qwen2"), (True, "qwen2"),
    (True, "qwen3"),
], ids=["False", "True", "checked_qwen3_qk_rope"])
@pytest.mark.parametrize("phase", ["import", "execution"])
async def test_public_sdk_cancel_drains_real_source_owners(tmp_path, monkeypatch, checked, family, phase):
    """Ordinary SDK/three worker apps; HTTP IO in-process, native algorithms real.

    Never run on the old wheel: checked mode requires the installed I9 entry.
    Transport substitution permits observing worker retirement, not changing
    publisher acceptance, source import, native frames or execution algorithms.
    """
    from pllm.runtime import replicated_worker as worker
    from pllm.runtime.replicated_protocol import ROLES
    from test_replicated_policy_sdk import observe_publishers, assert_publishers_retired

    experiment = experiment_fixture(tmp_path, family=family, weights="public", active=True)
    if family == "qwen3":
        from safetensors.numpy import load_file, save_file

        # Intentional NEW variant, not the committed active fixture (Q/K=0,
        # O=-I/2). Freeze Q/K=I, O=+I/2 BEFORE source admission; norms, V, MLP,
        # embeddings and head stay unchanged.
        # Conditional sign oracle (Astra224), ALL floor/ceil choices, Q=262144:
        # initial residual=40960 codes; all fixture dyadics are exact. RMS uses
        # native epsilon=1 (not ideal real arithmetic). Its polynomial's
        # normalized argument is [1/4,1/2]; Bernstein coefficients *256 are
        # (134207745,117567898,108500846+2/3,100757960,94914064). Power errors
        # <=1,3/2,7/4 codes give polynomial error <160, hence Q<P<3Q.
        # h_j=(512 or724)*2**(17-floor((j+1)/2)), h_j<=I<=3*h_j+1.
        # Checked inputs <=256Q imply d<=2**34+1 and I>=512; x_i**2<2Q(d+1)
        # gives RMS magnitude <=3Q+257<4Q, sign preserved or zero, gamma=Q.
        # Uniform prefix envelope (Astra236), n<=9: Q<=D<=nQ<=9Q. Normalize to
        # C in [Q/2,Q], G=763940-2*C; AFTER factor multiplication, 0<W<Q.
        # TR(DW/Q) differs from C*G/Q by <=12 codes (2+9+1), hence lies in
        # [3Q/4,5Q/4], and reciprocal corrections give 0<=Irecip<2Q.
        # Nonnegative probabilities have mass <=2*n*Q. V follows prompt sign/zero;
        # weighted sum and O=+I/2 have opposing allowance ZERO. Attention is
        # <4*n*Q+16<=36Q+16; residual plus MLP <37Q<256Q. Q/K norm and original
        # RoPE only alter weights, with score magnitude <129Q. Native admission
        # retains input cap8 plus one feedback<=9; no workload/cap change.
        # Astra236 source-checked delegated_client._encode -> prompt_text:
        # 'user: <text>', no assistant suffix/BOS; WordLevel maps user/colon to
        # unknown ID2, whose fixture embedding is zero. These two-word prompts
        # thus have 4 input/5 feedback tokens by SOURCE inspection, not a newly
        # observed usage assertion. The proof uses n<=9, not that exact framing.
        # Post-RMS <4Q gives gate/up <=32770 codes; SiLU powers |x2|<=4097,
        # |x4|<=65, |x6|<=2 and coefficients 2229,131072,59806,-2913,71 give
        # |SiLU|<=19551<Q/8. Gated product <=4097; two-column 1/64 down <=130,
        # reserve132. Residual margin 40828 survives both same-sign feedback
        # prefixes. Final positive rsqrt I>=512 gives magnitude >=79; +/-1
        # and zero head rows select unique IDs. Not compiler/source authority
        # or a general-model numeric claim; no expected ID comes from execution.
        q = 1 << 18
        assert 40960 - 132 == 40828
        assert 40828 * 512 // q == 79
        assert 19551 < q // 8 and 20 * q + 16 < 256 * q
        path = Path(experiment.pipeline.model.source) / "model.safetensors"
        values = load_file(path)
        attention = "model.layers.0.self_attn."
        assert np.array_equal(values[attention + "v_proj.weight"], np.eye(2))
        assert np.array_equal(values[attention + "o_proj.weight"], -np.eye(2) / 2)
        for projection in ("q", "k"):
            assert np.array_equal(values[attention + projection + "_norm.weight"], np.ones(2))
            assert np.array_equal(values[attention + projection + "_proj.weight"], np.zeros((2, 2)))
            values[attention + projection + "_proj.weight"] = np.eye(2, dtype=np.float32)
        values[attention + "o_proj.weight"] = np.eye(2, dtype=np.float32) / 2
        for key, value in values.items():
            if "mlp." in key:
                assert np.all(value == 1 / 64)
        save_file(values, path, metadata={"format": "pt"})
    if checked:
        experiment = experiment.with_params(pipeline__components__linear__range_policy="checked",
            pipeline__components__linear__max_abs_activation=256)
    native_type = _native.ReplicatedWorker
    if checked:
        assert callable(native_type._from_source_request)  # No missing-method rejection oracle.
    entered, release = threading.Event(), threading.Event()
    async_entered = asyncio.Event()
    errors = []
    original_clear = worker.clear_failure_frames

    def clear(error):
        original_clear(error)
        if not errors:
            errors.append(f"{type(error).__name__}: {str(error)[:160]}")
    events, created, gated = [], [], []
    current_role = ContextVar("test_worker_role")
    generations = [0, 0, 0]

    def gate(role, action):
        if role == 0 and action == phase and not gated:
            gated.append(True)
            entered.set()
            loop.call_soon_threadsafe(async_entered.set)
            assert release.wait(45), "native IO test gate not released"
            events.append(("drained", created[0]))

    class NativeProxy:
        def __init__(self, owner, role, route):
            self.owner, self.role = owner, role
            self.use = _NativeUseObserver()
            self.key = (role, generations[role])
            created.append(self.key)
            events.append((route, self.key))

        def __getattr__(self, name):
            return getattr(self.owner, name)

        def append_public_source(self, *args):
            with self.use.operation():
                result = self.owner.append_public_source(*args)
                events.append(("appended", self.key))
                gate(self.role, "import")
                return result

        def seal_public_source(self):
            with self.use.operation():
                result = self.owner.seal_public_source()
                events.append(("sealed", self.key))
                return result

        def call(self, *args):
            with self.use.operation():
                result = self.owner.call(*args)
                if args[0] == "advance":
                    gate(self.role, "execution")
                return result

        def close(self):
            self.use.close(self.owner.close)
            events.append(("closed", self.key))

    class Constructors:
        def __new__(cls, manifest, role):
            return NativeProxy(native_type(manifest, role), role, "legacy")

        @staticmethod
        def _from_source_request(manifest, role, *, server_policy):
            if family == "qwen3":
                from pllm import lower_model

                # Lower the actual admitted configuration/workload, not an
                # alternate graph or a Python reimplementation of attention.
                request = json.loads(manifest)
                config = json.loads(bytes(request["config"]))
                assert config["model_type"] == "qwen3"
                plan = lower_model(config, batch=1, max_input_tokens=request["rows"],
                    max_new_tokens=request["outputs"]).to_dict()
                for phase in ("prefill", "decode"):
                    operations = plan[phase]["operations"]
                    nodes = {node["id"]: node for node in operations}
                    order = {node["id"]: i for i, node in enumerate(operations)}
                    for projection in ("q", "k"):
                        norm_id = f"layer.0.{projection}_norm"
                        rope_id = f"layer.0.rope_{projection}"
                        assert nodes[norm_id]["operator"] == "rms_norm"
                        assert nodes[norm_id]["attributes"]["weight"] == (
                            f"model.layers.0.self_attn.{projection}_norm.weight")
                        assert nodes[rope_id]["inputs"][0] == norm_id
                        assert order[norm_id] < order[rope_id]
            return NativeProxy(native_type._from_source_request(
                manifest, role, server_policy=server_policy), role, "source")

    original_reserve = worker.reserve_incremental_memory
    from pllm.runtime.replicated_source import ReplicatedSource
    original_populate = ReplicatedSource.populate_public_worker

    def populate(self, owner, cancelled):
        try:
            return original_populate(self, owner, cancelled)
        finally:
            events.append(("populate_returned", owner.key))

    def reserve(size):
        role = current_role.get()
        generations[role] += 1
        key = (role, generations[role])
        context = original_reserve(size)

        class ObservedReservation:
            def __enter__(self):
                return context.__enter__()

            def __exit__(self, *args):
                result = context.__exit__(*args)
                events.append(("refunded", key))
                return result

        return ObservedReservation()

    # Reuse ordinary HTTP envelopes/ASGI worker endpoints, with no server process
    # wrapper or PYTHONPATH injection into a child. Isolated installed package
    # supplies both native and Python production code for this entire test.
    loop = asyncio.get_running_loop()
    ports = [31001, 31002, 31003]
    origins = [f"http://127.0.0.1:{port}" for port in ports]
    keys = [f"test-client-key-{i}-12345678" for i in range(3)]
    apps = []
    original_sync, original_async = httpx.Client, httpx.AsyncClient

    class PeerIO(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            async def serve():
                role = ports.index(request.url.port)
                token = current_role.set(role)
                try:
                    return await httpx.ASGITransport(apps[role]).handle_async_request(request)
                finally:
                    current_role.reset(token)

            # SDK IO-owner loops deliberately prohibit executor work. Worker
            # apps belong on the server loop, where their native_call can drain.
            if asyncio.get_running_loop() is loop:
                return await serve()
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(serve(), loop))

    async def dispatch(request):
        async with original_async(transport=PeerIO()) as client:
            response = await client.request(request.method, request.url,
                headers=request.headers, content=request.content)
            events.append((f"http_{response.status_code}_{request.url.path.rsplit('/', 1)[-1]}",
                           (ports.index(request.url.port), 0)))
            return httpx.Response(response.status_code, headers=response.headers,
                content=response.content, request=request)

    def sync_io(request):
        return asyncio.run_coroutine_threadsafe(dispatch(request), loop).result(timeout=90)

    def sync_client(*args, **kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(sync_io))
        return original_sync(*args, **kwargs)

    def async_client(*args, **kwargs):
        kwargs.setdefault("transport", PeerIO())
        return original_async(*args, **kwargs)

    owners = observe_publishers(monkeypatch)
    monkeypatch.setattr(worker._native, "ReplicatedWorker", Constructors)
    monkeypatch.setattr(worker, "clear_failure_frames", clear)
    monkeypatch.setattr(ReplicatedSource, "populate_public_worker", populate)
    monkeypatch.setattr(worker, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(httpx, "Client", sync_client)
    monkeypatch.setattr(httpx._api, "Client", sync_client)
    monkeypatch.setattr(httpx, "AsyncClient", async_client)
    for i, role in enumerate(ROLES):
        peers = {other: (origins[j], f"directed-{i}-{j}-12345678", f"directed-{j}-{i}-12345678")
                 for j, other in enumerate(ROLES) if i != j}
        apps.append(worker.create_replicated_worker_app(experiment, role, keys[i], peers))
    captured = []
    async with asyncio.timeout(300), AsyncExitStack() as stack:
        for app in apps:
            await stack.enter_async_context(app.router.lifespan_context(app))
        sdk = await asyncio.to_thread(AsyncOpenAI, experiment=experiment,
            role_connections={role: (origins[i], keys[i]) for i, role in enumerate(ROLES)}, timeout=120)
        sdk = await stack.enter_async_context(sdk)
        core = sdk.sync._core
        core._result_hook = captured.append
        task = asyncio.create_task(sdk.responses.create(input="hello hello", max_output_tokens=2))
        gate_task = asyncio.create_task(async_entered.wait())
        try:
            await asyncio.wait({task, gate_task}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
            observed = entered.is_set()
            if not observed and task.done():
                try:
                    await task  # Preserve the actual producer/transport exception.
                except BaseException as error:
                    error.add_note(f"public test phases: {events!r}; worker failure: {errors!r}")
                    raise
            assert observed, "request did not reach native cancellation gate"
            key = created[0]
            assert ("closed", key) not in events and ("refunded", key) not in events
            task.cancel()
            await asyncio.sleep(0)
            assert not captured and not core.records
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert core._active is None and not captured and not core.records
            assert await asyncio.to_thread(active_sessions, core) == [0, 0, 0]
            assert events.index(("drained", key)) < events.index(("closed", key)) < events.index(("refunded", key))
            assert events.index(("populate_returned", key)) < events.index(("refunded", key))
            assert owners and all(owner.finish_calls == 0 for owner in owners)
            assert_publishers_retired(owners)
            route = "source" if checked else "legacy"
            assert not any(kind == ("legacy" if checked else "source") for kind, _ in events)
            assert (route, key) in events
            # The conditional fixed-point bound above fixes these Qwen3 IDs:
            # hello/eos embeddings stay positive; world feedback stays negative.
            # Both native feedback steps must satisfy that independent oracle.
            branches = ([("hello hello", (1, 1)), ("world world", (4, 4))]
                        if family == "qwen3" else
                        [("hello hello", (4, 4)), ("world hello", (1, 1))])
            for prompt, expected in branches:
                previous = set(created)
                previous_publishers = len(owners)
                response = await sdk.responses.create(input=prompt, max_output_tokens=2)
                assert response.usage.output_tokens == 2 and captured[-1].selected == expected
                assert await asyncio.to_thread(active_sessions, core) == [0, 0, 0]
                admitted = set(created) - previous
                assert {role for role, _ in admitted} == {0, 1, 2}
                for owner in admitted:
                    assert (route, owner) in events
                    assert events.index(("appended", owner)) < events.index(("sealed", owner))
                assert len(owners) == previous_publishers + 1
                assert owners[-1].finish_calls == 1  # Original native final acceptance.
            assert {role for role, _ in created} == {0, 1, 2}
            for owner in created:
                assert events.index(("closed", owner)) < events.index(("refunded", owner))
                if ("populate_returned", owner) in events:
                    assert events.index(("populate_returned", owner)) < events.index(("refunded", owner))
            audit = core.audit.to_dict()
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0
            assert_publishers_retired(owners)
        finally:
            release.set()
            task.cancel()
            gate_task.cancel()
            await asyncio.gather(task, gate_task, return_exceptions=True)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_public_guarded_softmax_accepts_wide_scores_and_keeps_private_feedback(tmp_path, family):
    from safetensors.numpy import load_file, save_file

    experiment = experiment_fixture(tmp_path, family=family, weights="public")
    path = Path(experiment.pipeline.model.source) / "model.safetensors"
    values = load_file(path)
    for key, value in values.items():
        if key.endswith(("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight")):
            value.fill(64)
    save_file(values, path, metadata={"format": "pt"})
    source = admit_source(experiment)
    # Nonzero Q/K force wide score bounds and clipped exponentials. V/O/MLP
    # remain zero, so the independent signed-head feedback oracle is unchanged.
    assert native_execution(source, experiment, (3, 4), 2) == (2, 1)
    if family == "qwen2":
        captured = []
        with OpenAI(experiment=experiment, timeout=300) as client:
            client._core._result_hook = captured.append
            response = client.responses.create(input="hello", max_output_tokens=2)
            assert response.usage.output_tokens == 2
            assert captured[-1].selected == (2, 1)
            assert active_sessions(client._core) == [0, 0, 0]
            audit = client._core.audit.to_dict()
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
@pytest.mark.parametrize("concentrated", [False, True])
def test_public_softmax_mass_admits_attention_residual_and_private_feedback(tmp_path, family, concentrated):
    from safetensors.numpy import load_file, save_file

    experiment = experiment_fixture(tmp_path, family=family, weights="public")
    path = Path(experiment.pipeline.model.source) / "model.safetensors"
    values = load_file(path)
    for key, value in values.items():
        if concentrated and key.endswith("o_proj.weight"):
            value[:] = np.diag([28, 0]).astype(np.float32)
        elif key.endswith(("v_proj.weight", "o_proj.weight")):
            value[:] = 8 * np.eye(2, dtype=np.float32)
    save_file(values, path, metadata={"format": "pt"})
    source = admit_source(experiment)
    # Q=K=0 gives uniform attention. V=O=8I amplifies the signed prefix
    # mean; the independent head oracle has a wide margin under every rounding.
    # Uncorrelated softmax boxes reject the following RMSNorm on the old wheel.
    # Concentrated output additionally needs the certified complete-row energy:
    # repeating its largest coordinate's bound across both features rejects.
    assert native_execution(source, experiment, (3, 4), 2) == (2, 2)
    assert native_execution(source, experiment, (2, 2), 2) == (1, 1)
    if family == "qwen2":
        captured = []
        with OpenAI(experiment=experiment, timeout=300) as client:
            client._core._result_hook = captured.append
            # Rendered user: contributes two positive unknown embeddings.
            response = client.responses.create(input="hello", max_output_tokens=2)
            assert response.usage.output_tokens == 2
            assert captured[-1].selected == (1, 2)
            assert active_sessions(client._core) == [0, 0, 0]
            audit = client._core.audit.to_dict()
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_public_guarded_silu_keeps_identity_tails_and_private_feedback(tmp_path, family):
    from safetensors.numpy import load_file, save_file

    experiment = experiment_fixture(tmp_path, family=family, weights="public")
    path = Path(experiment.pipeline.model.source) / "model.safetensors"
    values = load_file(path)
    for key, value in values.items():
        if key.endswith("gate_proj.weight"):
            value[:] = 64 * np.eye(2, dtype=np.float32)
        elif key.endswith(("up_proj.weight", "down_proj.weight")):
            value[:] = np.eye(2, dtype=np.float32) / 128
    save_file(values, path, metadata={"format": "pt"})
    source = admit_source(experiment)
    # Zero attention, signed embeddings, diagonal positive MLP. Negative gates
    # select exact zero; positive gates retain identity, reinforcing the input
    # sign. The independent signed-head oracle therefore alternates feedback.
    # Eager evaluation on this source rejects the unused sixth-degree tails.
    assert native_execution(source, experiment, (3, 4), 2) == (2, 1)
    if family == "qwen2":
        captured = []
        with OpenAI(experiment=experiment, timeout=300) as client:
            client._core._result_hook = captured.append
            response = client.responses.create(input="hello", max_output_tokens=2)
            assert response.usage.output_tokens == 2
            assert captured[-1].selected == (2, 1)
            assert active_sessions(client._core) == [0, 0, 0]
            audit = client._core.audit.to_dict()
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0


def test_public_import_cancellation_closes_partial_files(tmp_path):
    experiment = experiment_fixture(tmp_path, weights="public")
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    worker = _native.ReplicatedWorker(manifest, 0)
    before = psutil.Process().num_fds()
    calls = 0
    opened = False

    def cancel():
        nonlocal calls, opened
        calls += 1
        opened |= psutil.Process().num_fds() > before
        return calls >= 3

    try:
        with pytest.raises(ValueError, match="cancelled"):
            source.populate_public_worker(worker, cancel)
        assert opened
        assert psutil.Process().num_fds() == before
        with pytest.raises(ValueError, match="retired"):
            worker.call("offer", b"", 0)
    finally:
        worker.close()
        publisher.close()


def test_public_wide_mlp_runs_compact_loops_through_installed_binding(tmp_path):
    experiment = experiment_fixture(tmp_path, weights="public", intermediate_size=4864)
    source = admit_source(experiment)
    # Zero body projections preserve signed token embeddings. All 4,864 lanes
    # and complete-sum truncations still execute.
    assert native_execution(source, experiment, (3,), 2) == (2, 1)


def test_pinned_public_qwen_prices_shape_work_before_checkpoint_import():
    config = (Path(__file__).parent / "fixtures/qwen25_0_5b_config.json").read_bytes()
    public = Experiment(
        "puma-metadata-gate",
        PumaThreePartyCpu(Model.hf("Qwen/Qwen2.5-0.5B-Instruct",
            revision="7ae557604adf67be50417f59c2c2f167def9a775",
            local_files_only=True), weights="public"),
        Deployment.local(root="local://puma-metadata-gate"),
        ExecutionBudget(requests=1, max_input_tokens=4, max_new_tokens=2),
    )
    # Placeholder source commitments: this test admits metadata, not checkpoint values.
    source_lock = checkpoint = "00" * 32
    contract = json.loads(_native.replicated_source_contract(public.canonical_bytes(),
        config, 4, 2, source_lock, checkpoint))
    assert contract["weights"] == "public"
    assert contract["vocabulary"] == 151936
    assert contract["selection_prefix_rows"] == [4, 5]
    assert contract["public_weight_snapshot_bytes_per_worker"] == 2 * contract["source_float32_bytes"]
    larger = public.with_params(budget__max_input_tokens=16)
    with pytest.raises(ValueError, match="public lookup operation count"):
        _native.replicated_source_contract(larger.canonical_bytes(),
            config, 16, 2, source_lock, checkpoint)
    private = public.with_params(pipeline__linear__weights="private")
    with pytest.raises(ValueError, match="source expansion budget"):
        _native.replicated_source_contract(private.canonical_bytes(),
            config, 4, 2, source_lock, checkpoint)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("PLLM_RUN_REAL_QWEN25") != "1",
    reason="opt in to the pinned cached real Qwen2.5 checkpoint",
)
def test_pinned_public_qwen_checked_trie_source_publication():
    """Publish the installed SDK source only; never start roles or decode a prompt."""
    import pllm
    from pllm.runtime.benchmark_memory import (
        BenchmarkMemoryError,
        MemoryWatchdog,
        benchmark_memory,
        require_admission,
    )
    from pllm.runtime.replicated_protocol import execution_binding

    # pyproject's default pythonpath otherwise shadows the rebuilt wheel. Do not
    # silently exercise mixed Python/native versions or skip an outdated wheel.
    checkout_python = Path(__file__).resolve().parents[1] / "python"
    for module in (pllm, _native, source_io):
        assert not Path(module.__file__).resolve().is_relative_to(checkout_python), (
            "Run with the rebuilt installed wheel, PYTHONPATH unset and -o pythonpath="
        )

    experiment = Experiment(
        "puma-pinned-public-source-publication",
        PumaThreePartyCpu(
            Model.hf(
                "Qwen/Qwen2.5-0.5B-Instruct",
                revision="7ae557604adf67be50417f59c2c2f167def9a775",
                local_files_only=True,
            ),
            weights="public",
            range_policy="checked",
            max_abs_activation=256,
            lookup="trie",
            selection="tiled",
            peer_transport="streams",
        ),
        Deployment.local(root="local://puma-pinned-public-source-publication"),
        ExecutionBudget(requests=1, max_input_tokens=4, max_new_tokens=2),
    )
    # Keep the ordinary whole-topology estimate, allocation margin, pressure
    # floor and swap guard, even though this test allocates no workers.
    report = benchmark_memory(experiment, backend="native")
    require_admission(report)
    cancelled = threading.Event()
    monitor = MemoryWatchdog(report, lambda _reason: cancelled.set())
    publisher = None

    def check_memory():
        if monitor.error is not None:
            raise BenchmarkMemoryError(monitor.error)
        monitor.check()

    try:
        monitor.start()
        source = admit_source(experiment)
        check_memory()
        assert source.source_lock_digest == "383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29"
        assert source.checkpoint_digest == "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd"
        assert source.contract["weights"] == "public"
        assert source.contract["selection_prefix_rows"] == [4, 5]
        assert source.contract["execution"] == execution_binding(experiment)
        try:
            # Fixed public synthetic IDs; no tokenizer or private prompt decode.
            publisher, manifest = source.publisher(
                experiment, (0, 0, 0, 0), 2, cancelled.is_set,
            )
        except ValueError as error:
            check_memory()
            # Preserve the native public context/stage/ledger verbatim, without
            # persisting exceptions or guessing which numeric contract failed.
            pytest.fail(f"Pinned public source publication rejected: {error}", pytrace=False)
        check_memory()
        value = json.loads(manifest)
        assert value["weights"] == "public"
        assert value["execution"] == execution_binding(experiment)
        assert value.get("norms")
    finally:
        if publisher is not None:
            publisher.close()
        monitor.close()


def large_public_source_fixture(path, dtype="F32", change=None):
    """Native-admitted geometry crossing both old private-header limits.

    Sparse zero payloads avoid allocating full tensors. Three table sentinels
    exercise conversion at a frame boundary and the final partial frame.
    """
    experiment = experiment_fixture(path, weights="public")
    root = Path(experiment.pipeline.model.source)
    config = json.loads((root / "config.json").read_text())
    config.update(hidden_size=128, head_dim=128, intermediate_size=128, vocab_size=8193)
    (root / "config.json").write_text(json.dumps(config))
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    tokenizer["model"]["vocab"].update({f"word{i}": i for i in range(5, 8193)})
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    contract = json.loads(_native.replicated_source_contract(
        experiment.canonical_bytes(), _encode_config(config), 8, 2, "0" * 64, "0" * 64,
    ))
    shapes = dict(contract["source_shapes"])
    if change == "shape":
        shapes["model.norm.weight"] = [64, 2]  # Same bytes; wrong declared layout.
    elif change == "extra":
        shapes["undeclared.weight"] = [1]
    elif change == "missing":
        shapes.pop("model.norm.weight")
    itemsize = checkpoint_shards.FLOAT_DTYPES[dtype].itemsize
    header, offset = {}, 0
    for name, shape in sorted(shapes.items()):
        size = math.prod(shape) * itemsize
        header[name] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, offset + size]}
        offset += size
    table = "model.embed_tokens.weight"
    if change == "dtype":
        header[table]["dtype"] = "I32"
    elif change == "range":
        header[table]["data_offsets"][0] += itemsize
    elif change == "dimension":
        header[table]["shape"] = [8194, 128]
    encoded = _canonical(header)
    encoded += b" " * (-len(encoded) % 8)
    with (root / "model.safetensors").open("wb") as stream:
        stream.write(len(encoded).to_bytes(8, "little") + encoded)
        stream.truncate(8 + len(encoded) + offset)
        begin = header[table]["data_offsets"][0]
        for index, value in ((0, -0.0), (4095, -1.5), (8193 * 128 - 1, 1.25)):
            stream.seek(8 + len(encoded) + begin + index * itemsize)
            stream.write(np.array([value], dtype=checkpoint_shards.FLOAT_DTYPES[dtype]).tobytes())
    return experiment, contract, 8 + len(encoded)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_public_source_uses_admitted_header_geometry_and_bounded_frames(tmp_path, monkeypatch, dtype):
    from test_delegated_source import forbid_values

    experiment, contract, data_offset = large_public_source_fixture(tmp_path, dtype)
    forbid_values(monkeypatch)
    original = source_io._read_range

    def headers_only(path, identity, offset, size, **kwargs):
        if path.name.endswith(".safetensors"):
            assert offset + size <= data_offset
        return original(path, identity, offset, size, **kwargs)

    monkeypatch.setattr(source_io, "_read_range", headers_only)
    source = admit_source(experiment)
    assert source.source_shapes == {k: tuple(v) for k, v in contract["source_shapes"].items()}
    monkeypatch.setattr(source_io, "_read_range", original)
    # Derive the complete producer schedule from admitted geometry, independently
    # of callback offsets/lengths. Exact multiples have no empty terminator.
    declared = sorted(contract["source_shapes"].items())
    expected_frames = [
        (key, offset, min(4096, math.prod(shape) - offset))
        for key, shape in declared
        for offset in range(0, math.prod(shape), 4096)
    ]
    exact_multiples = {key for key, shape in declared if math.prod(shape) % 4096 == 0}
    assert exact_multiples  # Existing 128x128 projections; no larger fixture needed.
    expected_tails = [(key, math.prod(shape) % 4096) for key, shape in declared
                      if math.prod(shape) % 4096]
    assert ("model.embed_tokens.weight", 128) in expected_tails
    received, frames, tails = {}, [], []

    def append(key, offset, frame):
        assert len(frames) < len(expected_frames), "unexpected producer callback"
        expected_key, expected_offset, expected_words = expected_frames[len(frames)]
        assert (key, offset, len(frame)) == (expected_key, expected_offset, 4 * expected_words)
        assert offset == received.get(key, 0)
        assert 0 < len(frame) <= 16384 and len(frame) % 4 == 0
        words = len(frame) // 4
        expected = np.zeros(words, dtype="<u4")
        if key == "model.embed_tokens.weight":
            for index, bits in ((0, 0x80000000), (4095, 0xBFC00000), (8193 * 128 - 1, 0x3FA00000)):
                if offset <= index < offset + words:
                    expected[index - offset] = bits
        np.testing.assert_array_equal(np.frombuffer(frame, dtype="<u4"), expected)
        received[key] = offset + words
        frames.append(len(frame))
        if words < 4096:
            tails.append((key, words))

    source._append_source(declared, append, lambda: False)
    assert len(frames) == len(expected_frames)
    assert received == {k: math.prod(v) for k, v in source.source_shapes.items()}
    assert sum(frames) == source.source_float32_bytes
    assert max(frames) == 16384 and ("model.embed_tokens.weight", 128) in tails
    assert tails == expected_tails
    assert not exact_multiples.intersection(key for key, _ in tails)

    # Re-enter the same real producer, failing inside a real callback after a
    # bounded prefix. Observe cleanup without replacing source reads/conversion.
    sentinel = RuntimeError("public producer callback failed")
    prefix, cleared = [], []
    original_clear = checkpoint_shards._AdmittedTensorStore.clear_cache

    def clear_cache(store):
        result = original_clear(store)
        cleared.append(len(prefix))
        return result

    def fail_append(key, offset, frame):
        prefix.append((key, offset, len(frame) // 4))
        if len(prefix) == 3:
            raise sentinel

    monkeypatch.setattr(checkpoint_shards._AdmittedTensorStore, "clear_cache", clear_cache)
    with pytest.raises(RuntimeError) as caught:
        source._append_source(declared, fail_append, lambda: False)
    assert caught.value is sentinel
    assert prefix == expected_frames[:3]  # No callback after the failed callback.
    assert cleared == [3]


@pytest.mark.parametrize("change", ["shape", "dimension", "dtype", "range", "extra", "missing"])
def test_large_public_headers_reject_substitution_before_hashing_or_values(tmp_path, monkeypatch, change):
    from test_delegated_source import forbid_values, forbidden

    experiment, _, _ = large_public_source_fixture(tmp_path, change=change)
    forbid_values(monkeypatch)
    monkeypatch.setattr(source_io, "_lock_checkpoint", forbidden)
    monkeypatch.setattr(checkpoint_shards, "_source_float_frame", forbidden)
    with pytest.raises(ValueError, match="shape|dtype|range|cardinality"):
        admit_source(experiment)
