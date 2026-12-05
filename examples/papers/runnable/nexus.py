"""NEXUS: normalize one Qwen attention head with repeated-squaring CKKS softmax."""

from examples.papers.qwen_generation import (
    ckks_attention_rows, install_normalized_attention, run_example, run_generation,
)


def install(torch, model, stack, records):
    # The trusted host range-fits scores before encryption and removes padding after.
    evaluate = ckks_attention_rows(
        torch, stack, method="repeated_squaring", binding=b"generation-nexus".ljust(32, b"\0"),
    )
    install_normalized_attention(torch, model, stack, records, evaluate)


def experiment():
    return run_generation("nexus", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
