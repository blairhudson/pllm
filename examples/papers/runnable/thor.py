"""THOR: normalize one Qwen attention head with square/normalize CKKS softmax."""

from examples.papers.qwen_generation import (
    ckks_attention_rows, install_normalized_attention, run_example, run_generation,
)


def install(torch, model, stack, records):
    # The trusted host range-fits scores before encryption and removes padding after.
    evaluate = ckks_attention_rows(
        torch, stack, method="square_normalize", binding=b"generation-thor".ljust(32, b"\0"),
    )
    install_normalized_attention(torch, model, stack, records, evaluate)


def experiment():
    return run_generation("thor", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
