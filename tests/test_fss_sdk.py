"""Generated F3 arithmetic through ordinary SDK/gateway and real role children.

Not full5, checkpoint-performance, role-independence, or full-state evidence.
The exact nonzero h2/l1 tensors reproduce fss_decoder/tests.rs::fixture;
its independently established source-table oracle selects (0, 0) for input 1.
Public EOS metadata is 0; it must not truncate the fixed two selections.
"""
import asyncio
import dataclasses
import json
import os
import threading
import time

import httpx
import pytest

from pllm import AsyncOpenAI, OpenAI, Model, _native
from pllm.configuration import Deployment, ExecutionBudget, Experiment
from pllm.profiles import FuseFssSourceCpu
from pllm.runtime import fss_transport as transport
from pllm.runtime.client import ProtocolError
from pllm.runtime.fss_protocol import ROLES

PROFILE = "fusefss.gpt2-complete-ring50-q12.v1"
F3_EXPECTED = (0, 0)
READY = all(callable(getattr(_native, name, None)) for name in (
    "FssSourceBuilder", "FssClientRequest", "FssRoleRequest", "fss_transport_admission", "fss_source_contract"))
pytestmark = pytest.mark.skipif(not READY, reason="pending installed wheel with native FSS role/source/channel symbols")


def fixture_experiment(path, *, requests=8):
    from examples.papers.fusefss_smoke import experiment
    return experiment(path, requests=requests)


@pytest.mark.parametrize("dense", [False, True], ids=["f3", "dense"])
def test_generated_fixture_default_prompt_token_contract(tmp_path, dense):
    from examples.papers.fusefss_smoke import dense_experiment
    from pllm.runtime.responses import _render_prompt, normalize_input
    from pllm.runtime.tokenizer_admission import _DescriptorPolicy, _source_descriptor
    from pllm.runtime.transformer_client import TokenizersJSONTokenizer
    from tokenizers import Tokenizer

    factory = dense_experiment if dense else fixture_experiment
    factory(tmp_path)
    source_root = tmp_path / "source"
    config = json.loads((source_root / "config.json").read_bytes())
    tokenizer_raw = (source_root / "tokenizer.json").read_bytes()
    options = json.loads((source_root / "tokenizer_config.json").read_bytes())
    descriptor = _source_descriptor(tokenizer_raw, config, options, policy=_DescriptorPolicy.FSS,
        vocabulary=3, max_entries=3, allow_model_padding=True, manifest_template=None,
        error=ValueError, label="generated fixture prompt contract")
    assert config["bos_token_id"] == 1 and config["eos_token_id"] == 0
    assert options["add_bos_token"] is False
    assert descriptor["chat_template"] is None and descriptor["add_bos_token"] is False
    assert descriptor["eos_token_id"] == 0
    inner = Tokenizer.from_buffer(tokenizer_raw)
    assert inner.pre_tokenizer is None and inner.post_processor is None
    prompt_token = "user: hello" if dense else "user: hello\nassistant:"
    vocabulary = inner.get_vocab()
    assert vocabulary == {"zero": 0, prompt_token: 1, "<unk>": 2}
    assert len(vocabulary) == len(set(vocabulary.values())) == 3
    tokenizer = TokenizersJSONTokenizer(inner, descriptor["bos_token_id"], descriptor["eos_token_id"])
    messages = normalize_input("hello")
    rendered = _render_prompt(messages, descriptor)
    assert rendered == "user: hello\nassistant:"
    assert tokenizer.encode(rendered) == ([2] if dense else [1])
    if dense:
        unsuffixed = _render_prompt(messages, descriptor, add_generation_prompt=False)
        assert unsuffixed == "user: hello" and tokenizer.encode(unsuffixed) == [1]


def active_sessions(core):
    counts = []
    for role in ROLES:
        url, key = core.role_connections[role]
        response = httpx.get(url.removesuffix("/v1") + "/v1/fss/metrics",
            headers={"authorization": f"Bearer {key}"}, timeout=10, trust_env=False)
        response.raise_for_status()
        counts.append(response.json()["active_sessions"])
    return counts


def assert_retired(core):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if active_sessions(core) == [0, 0, 0]:
            assert core._active is None
            return
        time.sleep(0.02)
    raise AssertionError("FSS native/HTTP owners did not retire")


def checked_selection(result):
    # Internal audit also receives the two holders' public tape counts.
    assert tuple(f.name for f in dataclasses.fields(result)) == ("selected", "tape_records")
    assert type(result.tape_records) is tuple and len(result.tape_records) == 2
    assert all(type(n) is int and 0 < n < 1 << 32 for n in result.tape_records)
    return result.selected


@pytest.mark.parametrize("prompt", ["hello", {"kind": "token_ids", "ids": [1]}],
                         ids=["text", "token-ids"])
def test_sdk_exact_f3_final_only_fixed_count_and_three_real_children(tmp_path, monkeypatch, prompt):
    from pllm.runtime import fss_source, servers
    experiment = fixture_experiment(tmp_path)
    expected_pins = dict(fss_source.resolve_client_source(experiment).snapshot_pins)
    spawned_pins, spawn = [], servers._spawn_role_process

    def observe_spawn(command, **kwargs):
        pins = json.loads(kwargs["environment"]["PLLM_FSS_SOURCE_PINS_JSON"])
        assert pins == expected_pins
        spawned_pins.append(pins)
        return spawn(command, **kwargs)

    def no_parent_tensor_import(*args, **kwargs):
        pytest.fail("client/launcher imported role tensor values")

    monkeypatch.setattr(servers, "_spawn_role_process", observe_spawn)
    # Children are isolated installed interpreters; they do not inherit this
    # parent-only guard. Public metadata/tokenizer/source-lock reads remain real.
    monkeypatch.setattr(fss_source, "load_role_source", no_parent_tensor_import)
    captured, calls = [], []
    original = transport._Peers._post

    async def observe(self, index, action, *args, **kwargs):
        calls.append((index, action, kwargs.get("phase")))  # Public control metadata only.
        return await original(self, index, action, *args, **kwargs)

    monkeypatch.setattr(transport._Peers, "_post", observe)
    with OpenAI(experiment=experiment, timeout=300) as client:
        topology = client._owned_topology
        statuses = topology.statuses
        assert {s.role for s in statuses} == set(ROLES)
        assert len({s.pid for s in statuses}) == 3
        assert all(s.running and s.pid != os.getpid() for s in statuses)
        assert spawned_pins == [expected_pins] * 3
        client._core._result_hook = captured.append
        response = client.responses.create(input=prompt, max_output_tokens=2, store=False)
        result, = captured
        assert checked_selection(result) == F3_EXPECTED
        assert '"tape_records"' not in response.model_dump_json()
        assert response.usage.input_tokens == 1
        assert response.usage.output_tokens == 2  # Includes private feedback after EOS=0.
        assert response.output_text == "zero zero"
        assert response.status == "incomplete"
        assert not client._core.records
        assert_retired(client._core)
        audit = client._core.audit.to_dict()
        assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0
        assert "generation_decode_online_body_bytes" not in audit
        online = [(index, action) for index, action, phase in calls if phase == "online"]
        assert online[:4] == [(0, "input"), (1, "input"), (0, "start"), (1, "start")]
        assert sorted(online[4:]) == [(0, "finish"), (1, "finish")]
        # No per-selection input/feedback roundtrip through client, and dealer
        # has already retired before either initial private frame is sent.
        assert calls.index((2, "finish", "setup")) < calls.index((0, "input", "online"))
        for holder in ("worker_a", "worker_b"):
            assert audit[f"peer_link.dealer.{holder}.online_bytes"] == 0
            assert audit[f"peer_link.{holder}.dealer.online_bytes"] == 0
        assert audit["peer_link.worker_a.worker_b.online_bytes"] > 0
        assert audit["peer_link.worker_b.worker_a.online_bytes"] > 0
        with pytest.raises(Exception):
            client.responses.create(input="hello", previous_response_id=response.id, max_output_tokens=1)
        assert_retired(client._core)
    assert all(not s.running for s in topology.statuses)


@pytest.mark.parametrize("online_schedule", ["serial", "wavefront-v1", "tensor-v1"])
def test_dense_rope_sdk_preserves_native_oracle_and_private_feedback(tmp_path, monkeypatch, online_schedule):
    from examples.papers.fusefss_smoke import dense_experiment
    captured = []
    experiment = dense_experiment(tmp_path).with_params(pipeline__components__linear__online_schedule=online_schedule)
    descriptor, expected_ids, expected_text = _dense_sdk_reference(tmp_path / "source", monkeypatch)
    with OpenAI(experiment=experiment, timeout=300) as client:
        topology = client._owned_topology
        client._core._result_hook = captured.append
        response = client.responses.create(input="hello", max_output_tokens=2, store=False)
        result, = captured
        assert result.selected == expected_ids
        assert response.usage.input_tokens == 1
        assert response.usage.output_tokens == 2
        assert response.output_text == expected_text
        assert_retired(client._core)
    assert all(not status.running for status in topology.statuses)


def _dense_sdk_reference(source_root, monkeypatch):
    """Check generated source and both clear prefixes before SDK construction."""
    import importlib.util
    from pathlib import Path
    import struct
    import sys
    from pllm.runtime.responses import _render_prompt, normalize_input
    from pllm.runtime.tokenizer_admission import _DescriptorPolicy, _source_descriptor
    from pllm.runtime.transformer_client import TokenizersJSONTokenizer
    from tokenizers import Tokenizer

    # Load unchanged reference facilities with scoped absolute-import aliases.
    # No native outputs, source lowering or application code enter the oracle.
    reference_root = (
        Path(__file__).resolve().parents[1] / "crates/pllm-compiler/tests/fixtures/fss_decoder"
    )
    with monkeypatch.context() as reference_imports:
        for name, filename in (("oracle", "oracle.py"), ("semantic_reference", "semantic_reference.py"),
                               ("tiny_selected", "tiny_selected.py"),
                               ("_fss_sdk_fixture_reference", "sdk_fixture_reference.py")):
            spec = importlib.util.spec_from_file_location(name, reference_root / filename)
            module = importlib.util.module_from_spec(spec)
            reference_imports.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
        adapter = module
        expected_config = adapter.dense_fixture_configuration()
        reference_contract = adapter.dense_fixture_contract([1])
        bindings = adapter.SOURCE_BINDINGS
        references = {token: adapter.dense_fixture_reference([token]) for token in (1, 2)}

    config = json.loads((source_root / "config.json").read_bytes())
    assert config == expected_config
    # Check every checkpoint word independently, including asymmetric matrix
    # orientation, all Q/K/V biases, normalization gains and tied embedding.
    checkpoint = (source_root / "model.safetensors").read_bytes()
    header_bytes, = struct.unpack_from("<Q", checkpoint)
    header = json.loads(checkpoint[8:8 + header_bytes])
    payload = checkpoint[8 + header_bytes:]
    assert len(bindings) == len(set(dict(bindings).values())) == len(header) == 14
    assert set(header) == set(dict(bindings))
    ranges = []
    for source_name, reference_name in bindings:
        tensor = reference_contract["tensors"][reference_name]
        metadata = header[source_name]
        assert metadata["dtype"] == "F32"
        assert metadata["shape"] == tensor["shape"]
        start, end = metadata["data_offsets"]
        assert end - start == 4 * len(tensor["words"])
        words = struct.unpack("<" + "I" * len(tensor["words"]), payload[start:end])
        assert [f"{word:08x}" for word in words] == tensor["words"]
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        assert start == cursor
        cursor = end
    assert cursor == len(payload)

    tokenizer_raw = (source_root / "tokenizer.json").read_bytes()
    options = json.loads((source_root / "tokenizer_config.json").read_bytes())
    descriptor = _source_descriptor(tokenizer_raw, config, options, policy=_DescriptorPolicy.FSS,
        vocabulary=3, max_entries=3, allow_model_padding=True, manifest_template=None,
        error=ValueError, label="generated SDK reference")
    assert descriptor["chat_template"] is None and descriptor["add_bos_token"] is False
    inner = Tokenizer.from_buffer(tokenizer_raw)
    assert inner.pre_tokenizer is None and inner.post_processor is None
    assert inner.get_vocab() == {"zero": 0, "user: hello": 1, "<unk>": 2}
    tokenizer = TokenizersJSONTokenizer(inner, descriptor["bos_token_id"], descriptor["eos_token_id"])
    messages = normalize_input("hello")
    rendered = _render_prompt(messages, descriptor)
    unsuffixed = _render_prompt(messages, descriptor, add_generation_prompt=False)
    assert rendered == "user: hello\nassistant:" and tokenizer.encode(rendered) == [2]
    assert unsuffixed == "user: hello" and tokenizer.encode(unsuffixed) == [1]
    for token, reference in references.items():
        assert reference["profile"] == "fusefss.dense-rope-ring50-q12.v1"
        assert reference["final"]["selection_count"] == len(reference["selection_checks"]) == len(reference["states"]) == 2
        for encoding in reference["source_encodings"]:
            tensor = (reference_contract["attention_scale"] if encoding["name"] == "attention_scale"
                      else reference_contract["tensors"][encoding["name"]])
            assert (encoding["dtype"], encoding["shape"], encoding["ieee_words"]) == (
                tensor["dtype"], tensor["shape"], tensor["words"])
        prefix = [token]
        for step, (state, check) in enumerate(zip(reference["states"], reference["selection_checks"])):
            assert state["active_prefix_ids_private"] == prefix
            assert state["input_token_buffer_private"] == prefix + [0] * (2 - len(prefix))
            assert state["active_positions"] == list(range(step + 1))
            assert state["physical_positions_computed"] == [0, 1]
            assert state["persistent_kv"] is False
            maximum = max(check["logits"])
            assert check["maximum_ids"] == [index for index, value in enumerate(check["logits"])
                                             if value == maximum]
            assert check["selected_id"] == check["maximum_ids"][0]
            assert check["tie_rule"] == "lowest-index-maximum"
            assert check["strict_gap"] == maximum - max(
                value for index, value in enumerate(check["logits"]) if index != check["selected_id"])
            assert check["strict_gap"] > 0 or len(check["maximum_ids"]) > 1
            prefix = prefix + [check["selected_id"]]
            assert state["logical_prefix_after_selection_private"] == prefix
        assert reference["final"]["token_ids"] == prefix
        assert reference["final"]["generated_ids"] == prefix[1:]
    assert tuple(references[1]["final"]["generated_ids"]) == (1, 1)
    expected_ids = tuple(references[tokenizer.encode(rendered)[0]]["final"]["generated_ids"])
    expected_text = tokenizer.decode(list(expected_ids))
    return descriptor, expected_ids, expected_text


def _checked_energy_feedback_reference(root):
    """Independent scalar Q12 selection over the generated residual-only decoder."""
    import struct

    import numpy as np
    from examples.papers import fusefss_qwen_oracle as oracle
    from pllm.runtime.tokenizer_admission import _DescriptorPolicy, _source_descriptor
    from pllm.runtime.transformer_client import TokenizersJSONTokenizer
    from tokenizers import Tokenizer

    data = (root / "model.safetensors").read_bytes()
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + size])

    def codes(name):
        start, end = header[name]["data_offsets"]
        return np.frombuffer(data[8 + size + start:8 + size + end], dtype="<f4") * oracle.ONE

    embedding = "model.embed_tokens.weight"
    head = "lm_head.weight"
    assert all(not codes(name).any() for name in header
               if name not in (embedding, head) and "norm" not in name)
    gamma = codes("model.norm.weight").astype(np.int64)
    rows = codes(embedding).astype(np.int64).reshape(3, 2)
    weights = codes(head).astype(np.int64).reshape(3, 2)
    ref = oracle.scalar_reference()

    def select(prefix):
        padded = prefix + [0] * (2 - len(prefix))
        norm = oracle.rms(ref, rows[padded], gamma, checked_energy=True)
        logits = ref.linear([norm[len(prefix) - 1].tolist()], weights.tolist(),
                            [0] * len(weights), ref.Trace(), "head")[0]
        return logits.index(max(logits))

    first = select([1])
    second = select([1, first])
    assert (first, second) == (2, 0)
    assert second != select([1])  # Repeating the first active prefix cannot pass.
    assert all(second != select([1, wrong]) for wrong in set(range(3)) - {first})

    raw = (root / "tokenizer.json").read_bytes()
    config = json.loads((root / "config.json").read_bytes())
    options = json.loads((root / "tokenizer_config.json").read_bytes())
    descriptor = _source_descriptor(raw, config, options, policy=_DescriptorPolicy.FSS,
        vocabulary=3, max_entries=3, allow_model_padding=True, manifest_template=None,
        error=ValueError, label="generated checked-energy reference")
    tokenizer = TokenizersJSONTokenizer(Tokenizer.from_buffer(raw),
                                        descriptor["bos_token_id"], descriptor["eos_token_id"])
    return descriptor, (first, second), tokenizer.decode([first, second])


def test_checked_energy_generated_reference_discriminates_feedback(tmp_path):
    from examples.papers.fusefss_smoke import checked_experiment

    experiment = checked_experiment(tmp_path, input_rows=1, feedback_discriminator=True)
    assert _checked_energy_feedback_reference(tmp_path / "source")[1] == (2, 0)
    assert experiment.budget.max_input_tokens == 1


def test_selected_twenty_dense_rope_public_sdk_real_qualification_and_private_feedback(tmp_path, monkeypatch):
    """Generated selected decoder, not a new numeric trace or security proof.

    Constructor performs real funded coordinator qualification before spawning
    three importing roles. Only the response forbids further parent imports.
    """
    import importlib.util
    from pathlib import Path
    import sys
    from pllm.profiles import _fss_policy
    from pllm.runtime import fss_source, servers

    papers = Path(__file__).resolve().parents[1] / "examples" / "papers"
    missing = object()
    previous = sys.modules.get("common", missing)
    try:
        spec = importlib.util.spec_from_file_location("common", papers / "common.py")
        common = importlib.util.module_from_spec(spec)
        sys.modules["common"] = common
        spec.loader.exec_module(common)
        spec = importlib.util.spec_from_file_location("_fss_sdk_selected_fusefss", papers / "fusefss.py")
        fusefss = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, fusefss)
        spec.loader.exec_module(fusefss)
        spec = importlib.util.spec_from_file_location("_fss_sdk_selected_smoke", papers / "fusefss_smoke.py")
        fusefss_smoke = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, fusefss_smoke)
        spec.loader.exec_module(fusefss_smoke)
    finally:
        if previous is missing:
            sys.modules.pop("common", None)
        else:
            sys.modules["common"] = previous

    generated = fusefss_smoke.dense_experiment(tmp_path)
    descriptor, expected_ids, expected_text = _dense_sdk_reference(tmp_path / "source", monkeypatch)

    selected = fusefss.benchmark_experiment(
        model=generated.pipeline.model, budget=ExecutionBudget(1, 1, 2),
    ).with_params(deployment=generated.deployment)
    original_bytes = selected.canonical_bytes()
    original_configuration = selected.configuration_digest()
    original_composition = selected.pipeline.digest()
    policy = _fss_policy(selected.pipeline)
    assert len(selected.pipeline.components) == 20
    assert (policy.selected, policy.capacity, policy.online_schedule,
            policy.material_delivery) == (True, "decoder", "serial", "single")

    # Observers retain immutable value projections, never imported/native owners.
    qualified, spawned_pins, calls, results = [], [], [], []
    load_role_source = fss_source.load_role_source
    spawn = servers._spawn_role_process
    post = transport._Peers._post
    contract_fields = (
        "configuration", "composition", "source_lock", "tokenizer", "input_rows",
        "output_tokens", "numeric_profile", "capacity",
    )

    def observe_qualification(experiment, **kwargs):
        loaded = load_role_source(experiment, **kwargs)
        try:
            contract = json.loads(loaded.contract_bytes)
            qualified.append((loaded.source.experiment_bytes,
                tuple(sorted(loaded.source.snapshot_pins.items())),
                tuple((name, contract[name]) for name in contract_fields), loaded.contract_bytes))
        except BaseException:
            loaded.close()
            raise
        return loaded

    def observe_spawn(command, **kwargs):
        pins = json.loads(kwargs["environment"]["PLLM_FSS_SOURCE_PINS_JSON"])
        spawned_pins.append(tuple(sorted(pins.items())))
        return spawn(command, **kwargs)

    async def observe_post(self, index, action, *args, **kwargs):
        calls.append((index, action, kwargs.get("phase")))
        return await post(self, index, action, *args, **kwargs)

    def observe_result(result):
        results.append(checked_selection(result))

    def no_additional_parent_tensor_import(*args, **kwargs):
        pytest.fail("response imported additional parent role tensor values after qualification")

    monkeypatch.setattr(fss_source, "load_role_source", observe_qualification)
    monkeypatch.setattr(servers, "_spawn_role_process", observe_spawn)
    monkeypatch.setattr(transport._Peers, "_post", observe_post)
    topology = None
    try:
        with OpenAI(experiment=selected, timeout=300) as client:
            topology = client._owned_topology
            statuses = topology.statuses
            assert {status.role for status in statuses} == set(ROLES)
            assert len({status.pid for status in statuses}) == 3
            assert all(status.running and status.pid != os.getpid() for status in statuses)
            # Distinct child PIDs are not a one-share/role-independence proof.
            assert len(qualified) == 1
            encoded, pins, contract_projection, qualified_contract_bytes = qualified[0]
            contract = dict(contract_projection)
            assert encoded == original_bytes
            assert contract["configuration"] == original_configuration
            assert contract["composition"] == original_composition
            assert contract["source_lock"] == dict(pins)["source_lock"]
            assert contract["tokenizer"] == dict(pins)["tokenizer"]
            assert (contract["input_rows"], contract["output_tokens"]) == (1, 2)
            assert (contract["numeric_profile"], contract["capacity"]) == (policy.numeric_profile, "decoder")
            qualified_contract = json.loads(qualified_contract_bytes)
            assert (fss_source._online_schedule(qualified_contract),
                    fss_source._material_delivery(qualified_contract)) == ("serial", "single")
            assert spawned_pins == [pins] * 3
            assert client._core._ensure_source().tokenizer_descriptor == descriptor
            client._core._result_hook = observe_result
            # Real qualification above is allowed; only response-time imports
            # in this parent are forbidden. Children remain real interpreters.
            with monkeypatch.context() as response_guard:
                response_guard.setattr(fss_source, "load_role_source", no_additional_parent_tensor_import)
                response = client.responses.create(input="hello", max_output_tokens=2, store=False)
            assert results == [expected_ids]
            assert '"tape_records"' not in response.model_dump_json()
            # One rendered input token and two selections require one nonempty
            # decode after prefill. The independent native oracle stays separate.
            assert response.usage.input_tokens == 1
            assert response.usage.output_tokens == 2
            assert response.output_text == expected_text
            assert response.status == "incomplete"
            assert not client._core.records
            source = client._core._source
            assert source.experiment_bytes == original_bytes
            assert tuple(sorted(source.snapshot_pins.items())) == pins
            assert source.contract_bytes == qualified_contract_bytes
            source_contract = source.contract
            assert tuple((name, source_contract[name]) for name in contract_fields) == contract_projection
            assert (fss_source._online_schedule(source_contract),
                    fss_source._material_delivery(source_contract)) == ("serial", "single")
            assert_retired(client._core)
            audit = client._core.audit.to_dict()
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0
            assert "generation_decode_online_body_bytes" not in audit
            online = [(index, action) for index, action, phase in calls if phase == "online"]
            assert online[:4] == [(0, "input"), (1, "input"), (0, "start"), (1, "start")]
            assert sorted(online[4:]) == [(0, "finish"), (1, "finish")]
            for index in (0, 1):
                assert calls.index((2, "finish", "setup")) < calls.index((index, "input", "online"))
            for holder in ("worker_a", "worker_b"):
                assert audit[f"peer_link.dealer.{holder}.online_bytes"] == 0
                assert audit[f"peer_link.{holder}.dealer.online_bytes"] == 0
            assert audit["peer_link.worker_a.worker_b.online_bytes"] > 0
            assert audit["peer_link.worker_b.worker_a.online_bytes"] > 0
            with pytest.raises(Exception):
                client.responses.create(input="hello", previous_response_id=response.id, max_output_tokens=1)
            assert_retired(client._core)
            assert not client._core.records
            assert results == [expected_ids]
            assert selected.canonical_bytes() == original_bytes
            assert selected.configuration_digest() == original_configuration
            assert selected.pipeline.digest() == original_composition
    finally:
        # OpenAI's normal context close runs even when an assertion fails.
        if topology is not None:
            assert all(not status.running for status in topology.statuses)


def test_ordinary_benchmark_prices_dealer_cpu_and_buffered_disclosure(tmp_path):
    from pllm.runtime.benchmark_cli import run_loopback_benchmark
    report = run_loopback_benchmark(experiment=fixture_experiment(tmp_path),
        model="generated-fss", model_id=None, tiny=False, prompt="hello", max_output_tokens=2,
        warmups=0, repetitions=1, timeout_seconds=300, backend="native", capture_output_digest=True)
    assert report["checks"]["passed"], report["checks"]
    contract = report["runtime_contract"]
    assert contract["complete_program_admitted"] is True
    assert len(contract["native_program_digest"]) == 64
    assert len(contract["native_runtime_contract_digest"]) == 64
    assert contract["completed_program_geometry"] == {"input_tokens": 1, "output_tokens": 2}
    # The client never imports role tensors merely to fill an estimate.
    assert contract["program_resources"] is None
    assert contract["native_admission"]["numeric"] == "not_performed"  # Metadata preflight only.
    run, = report["runs"]
    assert run["tokens"]["output_tokens"] == 2
    assert all(run["processes"][role]["cpu_seconds"] > 0 for role in ROLES)
    assert all(run["processes"][role]["rss_peak_bytes"] > 0 for role in ROLES)
    assert run["durations"]["final_disclosure_seconds"] > 0
    assert run["durations"]["online_seconds"] is run["durations"]["ttft_seconds"] is None
    assert report["summary"]["median_tokens_per_second"] is None
    ledger, = report["topology_accounting"]["runs"]
    assert ledger["aggregate_run_window_cpu_seconds"] > 0
    assert ledger["storage_bytes"]["fss_storage.worker_a.read_bytes"] > 0
    phases = ledger["phase_timing"]
    assert phases["preparation_seconds"] > 0
    assert phases["delivery_callback_seconds"] > 0
    assert phases["seal_callback_seconds"] > 0
    assert phases["preparation_outside_callbacks_seconds"] > 0
    assert all(value > 0 for value in phases["online_seconds_by_holder"].values())
    assert phases["online_seconds"] == max(phases["online_seconds_by_holder"].values())
    assert phases["online_scope"] == "maximum_holder_native_run_wall_not_client_online_interval"
    assert run["processes"]["dealer"]["phase_timing"]["preparation_calls"] == 1


@pytest.mark.parametrize("failure", ["partial_admission", "cancel", "malformed", "replay"])
def test_failed_request_publishes_nothing_and_does_not_leave_reusable_state(tmp_path, monkeypatch, failure):
    original, injected, captured = transport._Peers.post, [], []

    def fail(self, index, action, *args, **kwargs):
        target = (index == 1 and action == "admit") if failure == "partial_admission" else (index == 0 and action == "input")
        if target and not injected:
            injected.append(True)
            if failure == "partial_admission":
                raise ProtocolError("injected admission interruption")
            original(self, index, action, *args, **kwargs)
            if failure == "cancel":
                raise asyncio.CancelledError()
            if failure == "malformed":
                return b"invalid acknowledgement"
            return original(self, index, action, *args, **kwargs)
        return original(self, index, action, *args, **kwargs)

    experiment = fixture_experiment(tmp_path)
    with OpenAI(experiment=experiment, timeout=300) as failed_client:
        failed_core, failed_topology = failed_client._core, failed_client._owned_topology
        failed_core._result_hook = captured.append
        with monkeypatch.context() as patch:
            patch.setattr(transport._Peers, "post", fail)
            with pytest.raises((ValueError, ProtocolError, asyncio.CancelledError)):
                with failed_client.responses.create(input="hello", max_output_tokens=1, stream=True, store=False) as stream:
                    for _ in stream:
                        pytest.fail("failed native execution exposed a response event")
            assert injected and not captured and not failed_core.records
            assert_retired(failed_core)
    assert all(not status.running for status in failed_topology.statuses)

    # Recovery uses a fresh client, not cleared history or refunded material.
    with OpenAI(experiment=experiment, timeout=300) as client:
        core, topology = client._core, client._owned_topology
        assert client is not failed_client and core is not failed_core and topology is not failed_topology
        core._result_hook = captured.append
        response = client.responses.create(input="hello", max_output_tokens=2, store=False)
        result, = captured
        assert result.selected == F3_EXPECTED
        assert response.usage.input_tokens == 1 and response.usage.output_tokens == 2
        assert response.output_text == "zero zero"
        assert not core.records
        assert_retired(core)
    assert all(not status.running for status in topology.statuses)


@pytest.mark.asyncio
async def test_async_cancellation_drains_and_closes_children(tmp_path, monkeypatch):
    entered, release, original = threading.Event(), threading.Event(), transport._Peers.post

    def observe(self, index, action, *args, **kwargs):
        if index == 0 and action == "start":
            result = original(self, index, action, *args, **kwargs)
            entered.set()
            if not release.wait(30):
                raise ProtocolError("test cancellation gate expired")
            return result
        return original(self, index, action, *args, **kwargs)

    monkeypatch.setattr(transport._Peers, "post", observe)
    async with AsyncOpenAI(experiment=fixture_experiment(tmp_path), timeout=300) as client:
        topology, core = client.sync._owned_topology, client.sync._core
        task = asyncio.create_task(client.responses.create(input="hello", max_output_tokens=2, store=False))
        try:
            deadline = time.monotonic() + 120
            while not entered.is_set():
                if task.done():
                    await task  # Surface actual admission/readiness error, not a misleading timeout.
                    pytest.fail("request completed without entering the online holder phase")
                assert time.monotonic() < deadline, "request never reached online cancellation gate"
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not core.records
            await asyncio.to_thread(assert_retired, core)
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert all(not s.running for s in topology.statuses)


@pytest.mark.asyncio
@pytest.mark.parametrize(("online_schedule", "failure", "checked_energy"), [
    pytest.param("serial", "malformed", False, id="serial-malformed"),
    pytest.param("serial", "cancel", False, id="serial-cancel"),
    pytest.param("wavefront-v1", "malformed", False, id="wavefront-v1-malformed"),
    pytest.param("wavefront-v1", "cancel", False, id="wavefront-v1-cancel"),
    pytest.param("tensor-v1", "malformed", False, id="tensor-v1-malformed"),
    pytest.param("tensor-v1", "cancel", False, id="tensor-v1-cancel"),
    pytest.param("tensor-v1", "malformed", True, id="checked-energy-late-fault"),
    pytest.param("tensor-rms-v1", "malformed", True, id="parallel-rms-late-fault"),
])
async def test_dense_rope_late_finish_failure(tmp_path, monkeypatch, online_schedule, failure, checked_energy):
    """Late holder failure must retire without publishing any SDK event."""
    from examples.papers.fusefss_smoke import checked_experiment, dense_experiment

    source = tmp_path / "dense"
    if checked_energy:
        experiment = checked_experiment(source, input_rows=1, feedback_discriminator=True).with_params(
            pipeline__linear__online_schedule=online_schedule)
        descriptor, expected_ids, expected_text = _checked_energy_feedback_reference(source / "source")
        prompt = {"kind": "token_ids", "ids": [1]}
    else:
        experiment = dense_experiment(source).with_params(
            pipeline__components__linear__online_schedule=online_schedule)
        descriptor, expected_ids, expected_text = _dense_sdk_reference(source / "source", monkeypatch)
        prompt = "hello"
    test_loop = asyncio.get_running_loop()
    ready, b_exited = asyncio.Event(), asyncio.Event()
    original_post, original_receipt = transport._Peers._post, transport._receipt
    request_ids, captured, events = [], [], []
    consumer = readiness = core = topology = None
    expected_consumer_error = None
    failures = []

    def record_failure(stage, error):
        if not any(saved is error for _, saved, _ in failures):
            failures.append((stage, error, error.__traceback__))

    gate = {"enabled": True, "request_id": None, "io": None, "started": set(),
            "a_accepted": False, "b_http_complete": False, "b_accepted": False,
            "b_parse_failed": False, "b_cancelled": False, "b_exited": False}

    def observe_receipt(raw, role, **kwargs):
        targeted = (gate["enabled"] and gate["io"] is not None
                    and asyncio.get_running_loop() is gate["io"].loop
                    and role in ("worker_a", "worker_b"))
        try:
            receipt = original_receipt(raw, role, **kwargs)
        except BaseException:
            if targeted and role == "worker_b":
                gate["b_parse_failed"] = True
            raise
        if targeted:
            if role == "worker_a":
                gate["a_accepted"] = True
                # The collector clears live[0] synchronously after this return.
                gate["a_parsed"].set()
            else:
                gate["b_accepted"] = True
        return receipt

    async def observe_post(peers, index, action, *args, **kwargs):
        # Record only public request identity, never control or private payloads.
        if index == 0 and action == "manifest":
            request_ids.append(peers.request_id)
        targeted = (gate["enabled"] and index in (0, 1) and action == "finish"
                    and kwargs.get("phase") == "online")
        if targeted and gate["request_id"] is None:
            gate["request_id"] = peers.request_id
            gate["io"] = peers.io
            assert asyncio.get_running_loop() is peers.io.loop
            # Both gates belong to the response's I/O loop, not the test loop.
            gate["a_parsed"], gate["release"] = asyncio.Event(), asyncio.Event()
        targeted = targeted and peers.request_id == gate["request_id"]
        if not targeted:
            return await original_post(peers, index, action, *args, **kwargs)
        gate["started"].add(index)
        if index == 0:
            return await original_post(peers, index, action, *args, **kwargs)
        raw = None
        try:
            # Both genuine FINISH HTTP calls must run before withholding B.
            raw = await original_post(peers, index, action, *args, **kwargs)
            gate["b_http_complete"] = True
            async with asyncio.timeout(max(0.0, peers.deadline - time.monotonic())):
                await gate["a_parsed"].wait()
            assert gate["started"] == {0, 1}
            assert gate["a_accepted"] and not peers.live[0] and peers.live[1]
            assert raw and not gate["b_accepted"]

            def signal_ready():
                ready.set()

            test_loop.call_soon_threadsafe(signal_ready)
            async with asyncio.timeout(min(30.0, max(0.0, peers.deadline - time.monotonic()))):
                await gate["release"].wait()
            # Truncate the actual bounded HTTP body; the real parser rejects it.
            return raw[:0] if failure == "malformed" else raw
        except asyncio.CancelledError:
            gate["b_cancelled"] = True
            raise
        finally:
            raw = None
            gate["b_exited"] = True

            def signal_exit():
                b_exited.set()

            test_loop.call_soon_threadsafe(signal_exit)

    def release_b():
        io = gate["io"]
        if io is None or io.loop.is_closed():
            return

        def release_on_owner():
            gate["release"].set()

        try:
            io.loop.call_soon_threadsafe(release_on_owner)
        except RuntimeError:
            if not io.loop.is_closed():
                raise

    monkeypatch.setattr(transport._Peers, "_post", observe_post)
    monkeypatch.setattr(transport, "_receipt", observe_receipt)
    try:
        async with AsyncOpenAI(experiment=experiment, timeout=300) as client:
            topology, core = client.sync._owned_topology, client.sync._core

            async def consume():
                stream = None
                try:
                    stream = await client.responses.create(
                        input=prompt, max_output_tokens=2, stream=True, store=False)
                    async for event in stream:
                        events.append(event)
                finally:
                    if stream is not None:
                        await stream.aclose()

            try:
                assert core._ensure_source().tokenizer_descriptor == descriptor
                core._result_hook = captured.append
                consumer = asyncio.create_task(consume())
                readiness = asyncio.create_task(ready.wait())
                done, _ = await asyncio.wait((readiness, consumer), timeout=120,
                                            return_when=asyncio.FIRST_COMPLETED)
                if consumer in done:
                    await consumer
                    pytest.fail("SDK stream completed before the late FINISH gate")
                assert readiness in done, "request never reached the late FINISH gate"
                assert ready.is_set() and not b_exited.is_set()
                assert gate["a_accepted"] and gate["b_http_complete"]
                assert not gate["b_accepted"]
                assert events == [] and captured == [] and not core.records
                assert core._completed_program is None
                if failure == "cancel":
                    consumer.cancel()
                    # Do not release B into acceptance before observing cancellation.
                    await asyncio.wait_for(b_exited.wait(), timeout=30)
                    assert gate["b_exited"] and gate["b_cancelled"]
                    with pytest.raises(asyncio.CancelledError):
                        await consumer
                else:
                    release_b()
                    with pytest.raises((ValueError, ProtocolError)) as expected:
                        await consumer
                    expected_consumer_error = expected.value
                    assert gate["b_parse_failed"]
                assert gate["b_exited"] and not gate["b_accepted"]
                assert events == [] and captured == [] and not core.records
                assert core._completed_program is None
            except BaseException as error:
                record_failure("failed request", error)
            finally:
                # Each cleanup step runs independently without replacing the primary.
                try:
                    release_b()
                except BaseException as error:
                    record_failure("gate release", error)
                for task in (consumer, readiness):
                    try:
                        if task is not None and not task.done():
                            task.cancel()
                    except BaseException as error:
                        record_failure("task cancellation", error)
                try:
                    # Preserve the SDK's cooperative owned drain until completion.
                    drained = await asyncio.gather(
                        *(task for task in (consumer, readiness) if task is not None),
                        return_exceptions=True)
                    for outcome in drained:
                        if (isinstance(outcome, BaseException)
                                and not isinstance(outcome, asyncio.CancelledError)
                                and outcome is not expected_consumer_error):
                            record_failure("task drain", outcome)
                except BaseException as error:
                    record_failure("task drain", error)
                try:
                    if core is not None:
                        await asyncio.to_thread(assert_retired, core)
                except BaseException as error:
                    record_failure("request retirement", error)
                try:
                    io = gate["io"]
                    if io is not None:
                        assert io.closed and not io.thread.is_alive()
                        assert not io._fss_finish_pending
                except BaseException as error:
                    record_failure("I/O retirement", error)

            if not failures:
                try:
                    assert events == [] and captured == [] and not core.records
                    assert core._completed_program is None
                except BaseException as error:
                    record_failure("post-cleanup publication", error)

    except BaseException as error:
        record_failure("client context", error)
    finally:
        try:
            if topology is not None:
                assert all(not status.running for status in topology.statuses)
        except BaseException as error:
            record_failure("child shutdown", error)

    if not failures:
        try:
            assert events == [] and captured == [] and not core.records
            assert core._completed_program is None
        except BaseException as error:
            record_failure("post-close publication", error)

    fresh_core = fresh_topology = None
    if not failures:
        gate["enabled"] = False
        try:
            async with AsyncOpenAI(experiment=experiment, timeout=300) as fresh_client:
                fresh_topology, fresh_core = fresh_client.sync._owned_topology, fresh_client.sync._core
                try:
                    fresh_core._result_hook = captured.append
                    response = await fresh_client.responses.create(
                        input=prompt, max_output_tokens=2, store=False)
                    assert len(request_ids) == 2 and request_ids[0] == gate["request_id"]
                    assert request_ids[1] != request_ids[0]
                    result, = captured
                    assert result.selected == expected_ids
                    assert response.output_text == expected_text
                    assert response.usage.input_tokens == 1 and response.usage.output_tokens == 2
                    assert events == [] and not fresh_core.records
                    await asyncio.to_thread(assert_retired, fresh_core)
                    # Recovery uses a new client, not cleared history or a nonce-reuse proof.
                except BaseException as error:
                    record_failure("fresh request", error)
        except BaseException as error:
            record_failure("fresh client context", error)
        finally:
            try:
                if fresh_topology is not None:
                    assert all(not status.running for status in fresh_topology.statuses)
            except BaseException as error:
                record_failure("fresh child shutdown", error)

    if failures:
        _, primary, traceback = failures[0]
        for stage, error, _ in failures[1:]:
            primary.add_note(f"Secondary failure during {stage}: {type(error).__name__}")
        raise primary.with_traceback(traceback)


@pytest.mark.asyncio
@pytest.mark.parametrize("online_schedule", ["serial", "wavefront-v1", "tensor-v1"])
async def test_real_role_children_through_ordinary_gateway_final_buffered_sse(tmp_path, online_schedule):
    from pllm.runtime.servers import build_roles
    experiment = fixture_experiment(tmp_path).with_params(pipeline__components__linear__online_schedule=online_schedule)
    topology = build_roles(experiment, log_dir=tmp_path / "logs")
    await asyncio.to_thread(topology.start)
    role_secrets = {*topology._role_credentials.values(), *topology._peer_credentials.values()}
    try:
        app = topology.gateway_app(local_api_key="generated-gateway-auth")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway",
                    headers={"authorization": "Bearer generated-gateway-auth"}, timeout=300) as client:
                models = await client.get("/v1/models")
                assert models.status_code == 200
                model = models.json()["data"][0]
                assert model["runtime"]["client_runtime"] == "compiled_fss_v1"
                assert model["runtime"]["kv_reuse"] is False
                response = await client.post("/v1/responses", json={"model": model["id"], "input": "hello",
                    "max_output_tokens": 2, "stream": True, "store": False})
                assert response.status_code == 200, response.text
                events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
                final = events[-1]
                assert final["type"] == "response.incomplete"
                assert final["response"]["usage"]["output_tokens"] == 2
                assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "zero zero"
                forbidden = {"logits", "kv", "activations", "token_shares", "executed"}
                assert not forbidden.intersection(final["response"])
    finally:
        await asyncio.to_thread(topology.close)
    assert all(not s.running for s in topology.statuses)
    public = repr(topology.statuses) + "".join(path.read_text() for path in (tmp_path / "logs").glob("*.log"))
    assert all(secret not in public for secret in role_secrets)
