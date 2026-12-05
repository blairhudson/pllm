"""Run one private FuseFSS selection on a three-token literal Qwen prefix."""

import argparse
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from pllm import Model
from pllm._cli.benchmark_output import write_atomic_json
from pllm.runtime.benchmark_cli import run_loopback_benchmark
from pllm.runtime.tokenizer_admission import (
    _DescriptorPolicy,
    _capture_prompt_metadata,
    reserve_decoder_metadata,
)

from examples.papers.fusefss import qwen_checked_tensor_minimal_smoke


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output already exists")

    experiment = qwen_checked_tensor_minimal_smoke()
    model = experiment.pipeline.model
    config = try_to_load_from_cache(model.source, "config.json", revision=model.revision)
    if not isinstance(config, str):
        parser.error(f"pinned checkpoint {model.source}@{model.revision} must already be cached")
    root = Path(config).parent.absolute()
    local_model = Model.path(str(root), model_id=model.source)
    experiment = experiment.with_params(pipeline__model=local_model)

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
        model=str(root), model_id=model.source, tiny=False, experiment=experiment,
        prompt={"kind": "token_ids", "ids": ids}, max_output_tokens=1, backend="native",
        local_dispatch=True, timeout_seconds=14_400, repetitions=1, warmups=0,
        capture_output_digest=True, progress=lambda message: print(message, flush=True),
    )
    write_atomic_json(args.output, report, replace=False)
    print(f"FuseFSS benchmark passed: {args.output}")


if __name__ == "__main__":
    main()
