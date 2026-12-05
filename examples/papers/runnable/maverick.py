"""Maverick: use coded delegation for Qwen's first query projection."""

from functools import partial

from examples.papers.qwen_generation import coded_projection, run_example, run_generation


def install(torch, model, stack, records):
    # Public INT8 weights; delegate the activation rows to the local coded evaluators.
    query_projection = model.model.layers[0].self_attn.q_proj
    evaluate = partial(coded_projection, torch, query_projection, records)
    hook = query_projection.register_forward_hook(evaluate)
    stack.callback(hook.remove)


def experiment():
    return run_generation("maverick", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
