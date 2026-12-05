"""CacheMir: keep a Qwen K/V slice encrypted between prefill and cached decode."""

from examples.papers.qwen_generation import (
    encrypted_cache, install_attention, run_example, run_generation,
)


def install(torch, model, stack, records):
    # The fifth token grows both interleaved CKKS banks. The rest of Qwen stays local.
    install_attention(model, stack, encrypted_cache(torch, stack, records))


def experiment():
    return run_generation("cachemir", install)


if __name__ == "__main__":
    run_example(experiment, __doc__)
