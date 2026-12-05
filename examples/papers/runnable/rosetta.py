"""ROSETTA: normalize a Qwen attention head with a BFV affine reciprocal lookup."""

from examples.papers.qwen_generation import (
    bfv_reciprocal_rows, install_normalized_attention, run_example, run_generation,
)


def install(torch, model, stack, records):
    # The trusted host forms denominators; BFV evaluates the encoded selector.
    install_normalized_attention(torch, model, stack, records, bfv_reciprocal_rows)


def experiment():
    return run_generation("rosetta", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
