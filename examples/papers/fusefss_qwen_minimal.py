"""Benchmark a literal pinned Qwen continuation through the native FuseFSS roles."""

import argparse
from pathlib import Path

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
    from .fusefss import qwen_checked_tensor_private_feedback
else:
    from fusefss import qwen_checked_tensor_private_feedback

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


def benchmark(*, private_feedback, timeout):
    source = resolve_huggingface_source(MODEL, revision=REVISION, local_files_only=True)
    local_model = Model.path(str(source.path), model_id=MODEL)
    if private_feedback:
        experiment = qwen_checked_tensor_private_feedback()
        prefix = "Hello"
    else:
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
    if private_feedback and ids != [9707]:
        raise ValueError("pinned tokenizer did not produce the locked Hello token")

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
    parser.add_argument("--timeout", type=int, default=900, help="Ordinary benchmark timeout in seconds.")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    report = benchmark(private_feedback=args.private_feedback, timeout=args.timeout)
    write_atomic_json(args.output, report, replace=False)
    print(f"FuseFSS benchmark passed: {args.output}")


if __name__ == "__main__":
    main()
