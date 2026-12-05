"""FuseFSS: evaluate fused secret-shared floor rescaling and sign in Qwen's MLP."""

from functools import partial

from examples.papers.qwen_generation import fused_rescale, run_example, run_generation


def install(torch, model, stack, records):
    # An in-process dealer and two evaluators handle 32 channels per token.
    down_projection = model.model.layers[0].mlp.down_proj
    hook = down_projection.register_forward_pre_hook(partial(fused_rescale, torch, records))
    stack.callback(hook.remove)


def experiment():
    return run_generation("fusefss", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
