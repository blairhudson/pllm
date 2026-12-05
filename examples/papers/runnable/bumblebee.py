"""BumbleBee: encrypted lookup of Qwen embeddings within a public vocabulary block."""

from functools import partial

from examples.papers.qwen_generation import packed_embeddings, run_example, run_generation


def install(torch, model, stack, records):
    # Public weights; the local BFV lookup hides the row offset but exposes the block.
    weights = model.model.embed_tokens.weight.detach()
    return partial(packed_embeddings, torch, weights, records)


def experiment():
    return run_generation("bumblebee", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
