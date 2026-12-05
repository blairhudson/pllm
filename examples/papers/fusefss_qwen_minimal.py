"""Run one private FuseFSS selection on a three-token literal Qwen prefix."""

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")

    source = resolve_huggingface_source(MODEL, revision=REVISION, local_files_only=True)
    local_model = Model.path(str(source.path), model_id=MODEL)
    experiment = experiment_for(local_model)

    # Encode a literal continuation prefix; Qwen's chat template exceeds 3 tokens.
    with reserve_decoder_metadata():
        snapshot = _capture_prompt_metadata(
            local_model, policy=_DescriptorPolicy.FSS, capacity="decoder", input_rows=3, outputs=1,
        )
        tokenizer = snapshot.tokenizer()
        try:
            ids = tokenizer.encode("user: hi", add_bos=snapshot.tokenizer_descriptor["add_bos_token"])
        finally:
            tokenizer.close()
            del tokenizer, snapshot
    if len(ids) != 3:
        raise ValueError("pinned tokenizer did not produce the required three input tokens")

    report = run_loopback_benchmark(
        model=str(source.path), model_id=MODEL, tiny=False, experiment=experiment,
        prompt={"kind": "token_ids", "ids": ids}, max_output_tokens=1, backend="native",
        local_dispatch=True, timeout_seconds=900, repetitions=1, warmups=0,
        capture_output_digest=True, progress=lambda message: print(message, flush=True),
    )
    write_atomic_json(args.output, report, replace=False)
    print(f"FuseFSS benchmark passed: {args.output}")


if __name__ == "__main__":
    main()
