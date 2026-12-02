"""Exact-token CLI input admission, without model or worker execution."""
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pllm import Experiment, metrics
from pllm._cli.app import main
from pllm._cli.targets import resolve_target
from pllm.runtime import response_execution
from pllm.runtime.benchmark_resources import _ControlledEntry
from pllm.runtime.prompt_input import _OwnedIds, _ResponseInputs


PRIVATE_IDS = (217411, 52, 217411, 3)
CAP = 16 << 10

FACTORY = """from pathlib import Path
from pllm import Deployment, ExecutionBudget, Experiment, ForwardBudget, Model
from pllm._benchmark_contract import RESOURCE_AVAILABILITY, BenchmarkResourcePolicy
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario
from pllm.numeric import SourceFloat32
from pllm.profiles import ClientOnlyCpu, MaskedLinearCpu

root = Path(__file__).parent
model = Model.hf(str(root / "unopened-checkpoint"), model_id="synthetic")
experiment = Experiment("token-cli", MaskedLinearCpu(model), Deployment.local(root="unused"),
                        ExecutionBudget(1, 4, 2))

def suite(target, policy=None):
    return BenchmarkSuite(tuple(BenchmarkCase(name, target) for name in ("first", "second")),
        Sampling(processes=2, timeout_seconds=60, memory_bytes=256 << 20, resource_policy=policy))

def target(**options):
    return BenchmarkTarget.response(experiment, **{
        "scenario": Scenario.cold(max_output_tokens=2), "local_dispatch": True, **options})

def campaign():
    return suite(target(expected_input_tokens=4, expected_output_tokens=2))

def controlled():
    return suite(campaign().cases[0].target,
                 BenchmarkResourcePolicy(0, 0, 1 << 30, 0, 0.1, RESOURCE_AVAILABILITY))

def legacy():
    return experiment

def forwarded():
    forward = Experiment("forward-cli", ClientOnlyCpu(model, numeric=SourceFloat32()),
                         experiment.deployment, ForwardBudget(1, 4))
    return suite(BenchmarkTarget.forward(forward))

def http():
    return suite(target(local_dispatch=False))

def auto():
    return suite(target(backend="auto"))

def sequence():
    return suite(target(scenario=Scenario.sequence(count=1, max_output_tokens=2)))

def concurrent():
    return suite(target(concurrent_requests=2))

def remote():
    selected = experiment.with_params(pipeline__model=Model.hf("org/unopened"))
    return suite(BenchmarkTarget.response(selected, local_dispatch=True,
                                         scenario=Scenario.cold(max_output_tokens=2)))

def missing_identity():
    spec = target().to_spec()
    del spec["parameters"]["model"]["_input_identity"]
    return suite(BenchmarkTarget.from_spec(spec))

def invalid_identity_label():
    spec = target().to_spec()
    model = spec["parameters"]["model"]
    model["profile"] = None
    model["_input_identity"]["profile"] = ""
    return suite(BenchmarkTarget.from_spec(spec))
"""


def forbidden(*args, **kwargs):
    pytest.fail("unexpected execution, model I/O, or prompt read")


def forbid_execution_and_checkpoint_io(monkeypatch, locator):
    monkeypatch.setattr(metrics, "benchmark_suite", forbidden)
    monkeypatch.setattr(Experiment, "resolve", forbidden)
    monkeypatch.setattr(response_execution, "preflight_token_source", forbidden)
    for method in ("open", "stat"):
        original = getattr(Path, method)

        def guard(self, *args, _original=original, **kwargs):
            assert self != locator and locator not in self.parents
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, guard)


@pytest.fixture
def factory(tmp_path, monkeypatch):
    path = tmp_path / "campaign.py"
    path.write_text(FACTORY, encoding="utf-8")
    forbid_execution_and_checkpoint_io(monkeypatch, tmp_path / "unopened-checkpoint")
    return path


def args(factory, *options, name="campaign"):
    selection = [] if name is None else ["--experiment", f"{factory}:{name}", "--factory", "--trust-python"]
    return ["benchmark", "run", *selection, "--no-input", "--format", "json", *map(str, options)]


def payload():
    return json.dumps({"kind": "token_ids", "ids": PRIVATE_IDS}).encode()


def intercept_open(monkeypatch, path, opener):
    original = Path.open

    def open_file(self, *args, **kwargs):
        return (opener if self == path else original)(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)


def capture_preflight(monkeypatch):
    captures = []
    preflight = response_execution.preflight_response_inputs

    def track_preflight(parameters, inputs):
        captures.append(preflight(parameters, inputs))
        return captures[-1]

    monkeypatch.setattr(response_execution, "preflight_response_inputs", track_preflight)
    return captures


def test_passes_owned_sdk_inputs_and_intact_suite(factory, tmp_path, monkeypatch, capsys):
    path, output = tmp_path / "private-token-file.json", tmp_path / "output.json"
    path.write_bytes(payload())
    expected = resolve_target(f"{factory}:campaign", factory=True, trust_python=True, no_input=True,
                              output_format="json", allow_benchmark_suite=True).configuration
    captures = capture_preflight(monkeypatch)
    report = {"schema": "pllm.benchmark_run.v1", "results": []}

    def sdk(suite, *, inputs, output):
        assert suite.to_spec() == expected.to_spec()
        assert output == tmp_path / "output.json"
        assert list(inputs) == ["first", "second"]
        assert len(captures) == 2
        for index, private in enumerate(inputs.values()):
            assert private is captures[index] and type(private) is _ResponseInputs
            ids = private["prompt"]["ids"]
            assert type(ids) is _OwnedIds and ids == PRIVATE_IDS
        assert inputs["first"]["prompt"]["ids"] is not inputs["second"]["prompt"]["ids"]
        return SimpleNamespace(to_dict=lambda: report)

    monkeypatch.setattr(metrics, "benchmark_suite", sdk)
    main(args(factory, "--prompt-ids-file", path, "--output", output,
              "--max-output-tokens", 2, "--backend", "native", "--timeout", 60))
    stdout = capsys.readouterr().out
    assert json.loads(stdout)["data"] == {"output": str(output), "report": report}
    assert str(path) not in stdout and str(PRIVATE_IDS[0]) not in stdout


def test_dry_run_reads_exact_cap_but_keeps_private_input_out(factory, tmp_path, monkeypatch, capsys):
    path, output = tmp_path / "private-token-file.json", tmp_path / "not-created.json"
    raw = payload().ljust(CAP)
    path.write_bytes(raw)
    reads = []

    class Stream(io.BytesIO):
        def read(self, count=-1):
            reads.append(count)
            return super().read(count)

    def opened(_, mode):
        assert mode == "rb"
        return Stream(raw)

    intercept_open(monkeypatch, path, opened)
    main(args(factory, "--prompt-ids-file", path, "--dry-run", "--output", output, name="controlled"))
    stdout = capsys.readouterr().out
    data = json.loads(stdout)["data"]
    assert reads == [CAP + 1] and not output.exists()
    assert data["dry_run"] is True and data["report_schema"] == "pllm.benchmark_run.v1"
    assert data["suite"]["sampling"]["resource_policy"]
    assert str(path) not in stdout and str(PRIVATE_IDS[0]) not in stdout


def test_puma_exact_token_dry_run_matches_native_capacity_witness_experiment(
        tmp_path, monkeypatch, capsys):
    # The examples live in the checkout, not in the installed wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    snapshot = "/synthetic/offline/qwen-4plus2/snapshot"
    factory_path = tmp_path / "puma_factory.py"
    factory_path.write_text(
        "from examples.papers.puma_trained import exact_token_benchmark\n"
        "def campaign():\n"
        f"    return exact_token_benchmark({snapshot!r})\n",
        encoding="utf-8",
    )
    path, output = tmp_path / "private-token-file.json", tmp_path / "not-created.json"
    path.write_text('{"kind":"token_ids","ids":[1,2,3,4]}', encoding="utf-8")
    forbid_execution_and_checkpoint_io(monkeypatch, Path(snapshot))
    captures = capture_preflight(monkeypatch)

    main(args(factory_path, "--prompt-ids-file", path, "--dry-run", "--output", output))

    (accepted,) = captures
    assert list(accepted["prompt"]["ids"]) == [1, 2, 3, 4]
    stdout, stderr = capsys.readouterr()
    assert not stderr
    data = json.loads(stdout)["data"]
    assert data["dry_run"] is True and "report" not in data
    assert not output.exists()
    assert path.name not in stdout
    assert all(json.dumps(field) not in stdout for field in ("inputs", "prompt", "ids", "token_ids"))
    assert "[1,2,3,4]" not in "".join(stdout.split())

    (case,) = data["suite"]["cases"]
    target = case["target"]
    assert target["kind"] == "response"
    parameters = target["parameters"]
    assert parameters["backend"] == "native" and parameters["local_dispatch"] is True
    assert (parameters["expected_input_tokens"], parameters["expected_output_tokens"]) == (4, 2)

    # Match only the Experiment in the separate synthetic Rust capacity witness.
    # This synthetic root models a trial rewrite; no native, trained or chat run occurred.
    experiment = Experiment.from_spec(parameters["model"]["experiment"])
    canonical = experiment.with_params(
        deployment__root="/synthetic/benchmark-trial/roles",
    ).canonical_bytes()
    assert len(canonical) == 870
    assert hashlib.sha256(canonical).hexdigest() == (
        "018b0a13ad133c27f7cf732a9d29c93acab921139567a4ad785573ccbbcc6553"
    )


@pytest.mark.parametrize("name,options,code", [
    (None, (), 3), ("legacy", (), 3), ("forwarded", (), 3),
    ("http", (), 3), ("auto", (), 3), ("sequence", (), 3), ("concurrent", (), 3),
    ("remote", (), 3), ("missing_identity", (), 3), ("invalid_identity_label", (), 3),
    ("campaign", ("--prompt", "unused"), 2),
    ("campaign", ("--prompt-file", "unused"), 2),
    ("campaign", ("--input-file", "unused"), 3),
    ("campaign", ("--preflight-only",), 3),
    ("campaign", ("--prompt-sequence-file", "unused"), 3),
    ("campaign", ("--warmup-prompt-file", "unused"), 3),
    ("campaign", ("--wan-upload-mbps", "12"), 3),
    ("campaign", ("--temperature", "0.8"), 3),
    ("campaign", ("--model", "unused"), 3),
])
def test_conflicts_refuse_before_prompt_open(factory, tmp_path, monkeypatch, capsys, name, options, code):
    path = tmp_path / "private-token-file.json"
    intercept_open(monkeypatch, path, forbidden)
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path, *options, name=name))
    assert error.value.code == code
    assert str(path) not in capsys.readouterr().err


@pytest.mark.parametrize("raw", [
    b'\xff', b'{"private-sentinel"', b'"private-sentinel"', b'[]',
    b'{"kind":"token_ids","\\u006bind":"token_ids","ids":[3]}',
    b'{"kind":"token_ids","ids":[{"private-sentinel":1,"private-sentinel":2}]}',
    b'{"kind":"unknown","ids":[3]}',
    b'{"kind":"token_ids","ids":[3],"extra":"private-sentinel"}',
    b'{"kind":"token_ids","ids":' + b'[' * 2000 + b'0' + b']' * 2000 + b'}',
    *[b'{"kind":"token_ids","ids":' + ids + b'}' for ids in (
        b'[]', b'[1,2,3,4,5]', b'[true]', b'[3.0]', b'["3"]', b'[-1]',
        b'[4294967296]', b'[NaN]', b'[Infinity]', b'[1e999]', b'[[3]]', b'null')],
])
def test_malformed_and_strict_ids_never_fall_back(factory, tmp_path, capsys, raw):
    path = tmp_path / "private-token-file.json"
    path.write_bytes(raw)
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path, "--dry-run"))
    assert error.value.code == 3
    stderr = capsys.readouterr().err
    assert json.loads(stderr)["error"]["code"] == "BENCHMARK_PROMPT_IDS"
    assert str(path) not in stderr and "private-sentinel" not in stderr


def test_oversize_rejects_before_decode_or_parse(factory, tmp_path, monkeypatch, capsys):
    path = tmp_path / "private-token-file.json"
    reads = []

    class NoDecode(bytes):
        decode = forbidden

    class Stream(io.BytesIO):
        def read(self, count=-1):
            reads.append(count)
            return NoDecode(super().read(count))

    intercept_open(monkeypatch, path, lambda _, mode: Stream(b"x" * (CAP + 2)))
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path, "--dry-run"))
    assert error.value.code == 3 and reads == [CAP + 1]
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "BENCHMARK_PROMPT_IDS"


def test_input_io_error_is_redacted(factory, tmp_path, capsys):
    path = tmp_path / "missing-private-token-file.json"
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path))
    assert error.value.code == 4
    stderr = capsys.readouterr().err
    assert json.loads(stderr)["error"]["code"] == "BENCHMARK_PROMPT_IDS_READ"
    assert str(path) not in stderr


def intercept_controlled_setup(monkeypatch):
    entry = _ControlledEntry()

    def sdk(suite, *, _private_setup, **kwargs):
        assert suite.sampling.resource_policy is not None and entry.prompt_stream is None
        entry.run(entry.records["input_adapter"].bind(_private_setup, entry))
        pytest.fail("setup should have refused")

    monkeypatch.setattr(metrics, "benchmark_suite", sdk)
    return entry


@pytest.mark.parametrize("controlled", [False, True])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink", "future-parent-hardlink"])
def test_force_prompt_output_alias_refuses_without_reading(
        factory, tmp_path, monkeypatch, capsys, controlled, alias):
    path = tmp_path / "private-token-file.json"
    raw = payload()
    path.write_bytes(raw)
    target = tmp_path / "private-alias.json"
    output = target
    if alias == "same":
        output = path
    elif alias == "symlink":
        target.symlink_to(path.name)
    else:
        os.link(path, target)
        if alias == "future-parent-hardlink":
            output = tmp_path / "not-created" / ".." / target.name
    if controlled:
        entry = intercept_controlled_setup(monkeypatch)
    with monkeypatch.context() as patch:
        intercept_open(patch, path, forbidden)
        with pytest.raises(SystemExit) as error:
            main(args(factory, "--prompt-ids-file", path, "--output", output, "--force",
                      name="controlled" if controlled else "campaign"))
    assert error.value.code == 3
    stderr = capsys.readouterr().err
    assert json.loads(stderr)["error"]["code"] == "BENCHMARK_PROMPT_IDS_OUTPUT"
    assert path.name not in stderr and target.name not in stderr
    assert path.read_bytes() == raw
    if alias != "same":
        assert target.read_bytes() == raw
    if controlled:
        assert entry.records["input_adapter"].started
        assert not any(entry.records[key].started for key in ("prompt_acquire", "prompt_body", "prompt_close"))


def test_unresolvable_output_refuses_without_reading(factory, tmp_path, monkeypatch, capsys):
    path, output = tmp_path / "private-token-file.json", tmp_path / "private-loop.json"
    path.write_bytes(payload())
    output.symlink_to(output.name)
    intercept_open(monkeypatch, path, forbidden)
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path, "--output", output, "--force"))
    assert error.value.code == 4
    stderr = capsys.readouterr().err
    assert json.loads(stderr)["error"]["code"] == "BENCHMARK_PROMPT_IDS_OUTPUT"
    assert path.name not in stderr and output.name not in stderr


@pytest.mark.parametrize("controlled", [False, True])
def test_prompt_home_expansion_error_is_redacted(factory, monkeypatch, capsys, controlled):
    path = Path("~private-home-sentinel/token.json")
    original = Path.expanduser

    def expand(self):
        if self == path:
            raise RuntimeError("private-expand-sentinel")
        return original(self)

    monkeypatch.setattr(Path, "expanduser", expand)
    intercept_open(monkeypatch, path, forbidden)
    if controlled:
        entry = intercept_controlled_setup(monkeypatch)
    with pytest.raises(SystemExit) as error:
        main(args(factory, "--prompt-ids-file", path, name="controlled" if controlled else "campaign"))
    assert error.value.code == 4
    stderr = capsys.readouterr().err
    assert json.loads(stderr)["error"]["code"] == "BENCHMARK_PROMPT_IDS_READ"
    assert "private-home-sentinel" not in stderr and "private-expand-sentinel" not in stderr
    if controlled:
        assert entry.records["input_adapter"].started and not entry.records["prompt_acquire"].started


@pytest.mark.parametrize("valid", [True, False])
def test_controlled_input_uses_existing_entry_records_and_stream_root(
        factory, tmp_path, monkeypatch, capsys, valid):
    path, output = tmp_path / "private-token-file.json", tmp_path / "output.json"
    raw = payload() if valid else b'{"private-sentinel"'
    path.write_bytes(raw)
    entry = _ControlledEntry()
    events = []
    entry.scope = SimpleNamespace(operation_deadline=lambda seconds: seconds,
                                  remaining=lambda _: events.append("close_deadline"))
    records = entry.records

    class Stream(io.BytesIO):
        def read(self, count=-1):
            assert count == CAP + 1
            assert entry.prompt_stream is self
            assert records["prompt_acquire"].raw_value is self
            assert records["prompt_acquire"].action_ack and records["prompt_body"].started
            assert not records["prompt_close"].started
            events.append("read")
            return super().read(count)

        def close(self):
            assert records["prompt_close"].started
            events.append("close")
            return super().close()

    def opened(_, mode):
        assert mode == "rb" and records["input_adapter"].started
        assert records["prompt_acquire"].started and not records["prompt_body"].started
        events.append("open")
        return Stream(raw)

    intercept_open(monkeypatch, path, opened)

    def sdk(suite, *, output, _publication, _private_force, _private_setup):
        assert suite.sampling.resource_policy is not None and output is None
        assert _private_force and events == []
        setup = entry.run(records["input_adapter"].bind(_private_setup, entry))
        assert setup.output == tmp_path / "output.json"
        assert setup.inputs is records["prompt_body"].raw_value
        assert records["input_adapter"].raw_value is setup and records["prompt_close"].action_ack
        assert type(setup.inputs["first"]) is _ResponseInputs
        assert setup.inputs["first"]["prompt"]["ids"] == PRIVATE_IDS
        _publication(SimpleNamespace(to_dict=lambda: {"results": []}), lambda: events.append("publish"))

    monkeypatch.setattr(metrics, "benchmark_suite", sdk)
    argv = args(factory, "--prompt-ids-file", path, "--output", output, "--force", name="controlled")
    if valid:
        main(argv)
        assert events == ["open", "read", "close_deadline", "close", "publish"]
        assert json.loads(capsys.readouterr().out)["data"]["output"] == str(output)
    else:
        with pytest.raises(SystemExit) as error:
            main(argv)
        assert error.value.code == 3
        assert events == ["open", "read", "close_deadline", "close"]
        assert entry.primaryraw is records["prompt_body"].raw_error
        assert entry.primaryraw is records["input_adapter"].raw_error
        stderr = capsys.readouterr().err
        assert "private-sentinel" not in stderr and str(path) not in stderr
    assert entry.prompt_stream.closed
