"""Benchmark a literal pinned Qwen continuation through the native FuseFSS roles."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from pllm import Deployment, ExecutionBudget, Experiment, Model, Pipeline
from pllm._cli.benchmark_output import write_atomic_json
from pllm.kernels import Cpu
from pllm.protocols import FuseFssSourceDecoder
from pllm.roles import TrustedDealerTwoShareRoles
from pllm.runtime.benchmark_cli import run_loopback_benchmark
from pllm.runtime.hf_hub import resolve_huggingface_source
from pllm.runtime.tokenizer_admission import (
    _DescriptorPolicy,
    _capture_prompt_metadata,
    reserve_decoder_metadata,
)
from pllm.state import FixedCountPrivatePrefix

if __package__:
    from .fusefss import qwen_checked_energy_tensor_private_feedback, qwen_checked_tensor_private_feedback
else:
    from fusefss import qwen_checked_energy_tensor_private_feedback, qwen_checked_tensor_private_feedback

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def experiment_for(model):
    return Experiment(
        "fusefss-checked-ranges-tensor",
        Pipeline(
            profile="research.fusefss_source_cpu",
            model=model,
            components={
                "linear": FuseFssSourceDecoder(
                    numeric_profile=FuseFssSourceDecoder.DENSE_ROPE_CHECKED_NUMERIC_PROFILE,
                    capacity="decoder",
                    material_delivery="batch-v1",
                    online_schedule="tensor-v1",
                ),
                "topology": TrustedDealerTwoShareRoles(),
                "state": FixedCountPrivatePrefix(),
                "kernels": Cpu(),
            },
        ),
        Deployment.local(root=".pllm/papers/fusefss-checked-ranges"),
        ExecutionBudget(requests=1, max_input_tokens=3, max_new_tokens=1),
    )


def benchmark_private_feedback(*, timeout, output, checked_energy=False):
    from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario
    from pllm.metrics.benchmark_runner import _ExecutionEpisode, _environment, benchmark_suite
    from pllm.runtime.fss_benchmark_audit import (
        CHECKED_ENERGY, ORACLE_RSS_BYTES, continuation_program_pins,
        estimated_continuation_resource_policy, pinned_snapshot, trained_resource_policy,
    )

    experiment = (qwen_checked_energy_tensor_private_feedback() if checked_energy
                  else qwen_checked_tensor_private_feedback())
    case = BenchmarkCase("pinned-literal-1-plus-2", BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2),
        backend="native", local_dispatch=True, expected_input_tokens=1, expected_output_tokens=2,
    ))
    policy = trained_resource_policy() if checked_energy else estimated_continuation_resource_policy()
    sampling = Sampling(processes=1, repetitions=1, warmups=0, timeout_seconds=timeout,
                        memory_bytes=8 << 30, resource_policy=policy)
    suite = BenchmarkSuite((case,), sampling=sampling, name="fusefss-qwen-private-feedback")

    def setup(entry):
        import tempfile
        from pllm.deployment.network import NetworkError
        from pllm.deployment.resources import reserve_incremental_disk
        from pllm.runtime.benchmark_memory import BenchmarkMemoryError
        from pllm.runtime.source_io import _DECODER_SOURCE_BYTES

        scope = entry.scope
        scope.observe(launch=True)  # Before even the pinned cache lookup.
        if checked_energy:
            continuation_program_pins(CHECKED_ENERGY)
        # Python topology admission and Rust tempfile must price the same
        # directory. Python can fall back if TMPDIR is unset or unusable.
        native_tmp = Path(os.environ.get("TMPDIR", ""))
        try:
            directory = Path(tempfile.gettempdir()).resolve(strict=True)
            if not native_tmp.is_absolute() or native_tmp.resolve(strict=True) != directory:
                raise ValueError("native scratch directory differs")
        except (OSError, ValueError, RuntimeError) as error:
            raise NetworkError("DISK_OBSERVATION_UNAVAILABLE") from error

        # Before opening the checkpoint its exact contract is unknown. Fund the
        # decoder's maximum single Q12 source plus the ordinary disk reserve on
        # the native scratch volume. Full graph admission follows qualification.
        with (reserve_incremental_disk(2 * _DECODER_SOURCE_BYTES,
                                       directory=directory, minimum_free_bytes=2 << 30),
              tempfile.TemporaryFile(dir=directory) as result):
            snapshot = pinned_snapshot()
            script = Path(__file__).with_name("fusefss_qwen_oracle.py").resolve()
            episode = _ExecutionEpisode(scope)
            try:
                command = [sys.executable, "-I", str(script)]
                if checked_energy:
                    command.append("--checked-energy")
                child = scope.launch(subprocess.Popen, command,
                                     stdin=subprocess.PIPE, stdout=result, stderr=subprocess.DEVNULL,
                                     env=_environment(sampling.threads))
                scope.communicate(child, str(snapshot).encode(), timeout=120)
                if child.returncode != 0:
                    raise RuntimeError(f"pinned FuseFSS oracle failed (exit {child.returncode})")
                result.seek(0)
                stdout = result.read(4097)
                if len(stdout) > 4096:
                    raise RuntimeError("pinned FuseFSS oracle failed (oversized result)")
                episode.returned(stdout)
            except BaseException as error:
                episode.failed(error)
                raise
            finally:
                # The read-only oracle creates no Q12 backing; its supervised
                # retirement attempt comes before releasing the preflight charge.
                episode.cleanup()
        oracle = json.loads(stdout)
        if not 0 < oracle["rss_peak_bytes"] <= ORACLE_RSS_BYTES:
            raise BenchmarkMemoryError("pinned FuseFSS oracle exceeded its RSS allowance")
        first, second = oracle["states"]
        if first["prefix"] != [9707] or second["prefix"] != [9707, first["selected"]]:
            raise RuntimeError("pinned FuseFSS oracle did not evaluate both prefix states")
        return {case.name: {"prompt": {"kind": "token_ids", "ids": [9707]},
                            "fss_expected_ids": (first["selected"], second["selected"])}}

    return benchmark_suite(suite, output=output, _private_setup=setup)


def benchmark(*, timeout):
    source = resolve_huggingface_source(MODEL, revision=REVISION, local_files_only=True)
    local_model = Model.path(str(source.path), model_id=MODEL)
    experiment = experiment_for(local_model)
    prefix = "user: hi"
    rows = experiment.budget.max_input_tokens
    outputs = experiment.budget.max_new_tokens

    # Native local dispatch accepts literal continuation IDs. This cohort
    # does not exercise ChatML rendering or qualify the Responses envelope.
    with reserve_decoder_metadata():
        snapshot = _capture_prompt_metadata(
            local_model, policy=_DescriptorPolicy.FSS, capacity="decoder", input_rows=rows, outputs=outputs,
        )
        tokenizer = snapshot.tokenizer()
        try:
            ids = tokenizer.encode(prefix, add_bos=snapshot.tokenizer_descriptor["add_bos_token"])
        finally:
            tokenizer.close()
            del tokenizer, snapshot
    if len(ids) != rows:
        raise ValueError("pinned tokenizer did not produce the required number of input tokens")
    return run_loopback_benchmark(
        model=str(source.path), model_id=MODEL, tiny=False, experiment=experiment,
        prompt={"kind": "token_ids", "ids": ids}, max_output_tokens=outputs, backend="native",
        local_dispatch=True, timeout_seconds=timeout, repetitions=1, warmups=0,
        capture_output_digest=True, progress=lambda message: print(message, flush=True),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-feedback", action="store_true",
                        help="Benchmark the one-token literal 'Hello' through two private selections.")
    parser.add_argument("--estimated-memory", action="store_true",
                        help=argparse.SUPPRESS)  # Compatibility with earlier launch commands.
    parser.add_argument("--timeout", type=int, help="Ordinary benchmark timeout in seconds.")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.estimated_memory and not args.private_feedback:
        parser.error("--estimated-memory requires --private-feedback")

    if args.private_feedback:
        run = benchmark_private_feedback(timeout=args.timeout or 5400, output=args.output,
                                         checked_energy=not args.estimated_memory)
        if run.results[0].to_dict()["status"] != "completed":
            raise RuntimeError(f"FuseFSS benchmark did not complete: {args.output}")
    else:
        report = benchmark(timeout=args.timeout or 900)
        write_atomic_json(args.output, report, replace=False)
    print(f"FuseFSS benchmark passed: {args.output}")


if __name__ == "__main__":
    main()
