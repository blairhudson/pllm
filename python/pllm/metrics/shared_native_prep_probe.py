"""Local benchmark of offline preparation for actual Boolean point-key shares."""

from contextlib import nullcontext
from statistics import median
from time import perf_counter

from pllm import __version__
from pllm.runtime.shared_dpf import PointKeyDealer
from pllm.runtime.shared_dpf_native import native_point_preparation, prepare_point_keys


def _measure(layout: tuple[tuple[int, int], ...], threads: int) -> float:
    dealer = PointKeyDealer("native-prefix-expansion-probe")
    comparisons = tuple(
        (bits, i * ((1 << bits) - 1) // max(1, count - 1))
        for bits, count in layout
        for i in range(count)
    )
    pairs = tuple(
        dealer.issue(str(i), point, bits=bits)
        for i, (bits, point) in enumerate(comparisons)
    )
    roles = tuple(tuple(pair[role] for pair in pairs) for role in (0, 1))
    try:
        scope = native_point_preparation(threads=threads) if threads else nullcontext()
        with scope:
            start = perf_counter()
            for keys in roles:
                prepare_point_keys(keys)
            elapsed = perf_counter() - start
        for i, ((bits, point), (left, right)) in enumerate(zip(comparisons, pairs, strict=True)):
            # Exercise both outcomes, including both ends of the domain.
            query = max(0, point - i % 2)
            assert left.expanded_bytes == right.expanded_bytes == ((1 << bits) + 7) // 8
            if left.less_than_share(query) ^ right.less_than_share(query) != int(query < point):
                raise AssertionError("point-share expansion produced an incorrect comparison")
        return elapsed
    finally:
        for keys in roles:
            for key in keys:
                key.cancel()


def run_shared_native_prep(
    layout: tuple[tuple[int, int], ...], *, repeats: int, threads: int,
) -> dict:
    """Compare Python tree prep, native serial, and native parallel for one layout."""
    if repeats < 1 or not 2 <= threads <= 8 or not layout or any(
        not 1 <= bits <= 10 or count < 1 for bits, count in layout
    ):
        raise ValueError("invalid native point-key preparation benchmark")
    arms = (("python_tree", 0), ("native_serial", 1), ("native_parallel", threads))
    samples: dict[str, list[float]] = {name: [] for name, _ in arms}
    for repeat in range(repeats):
        offset = repeat % len(arms)
        for name, workers in arms[offset:] + arms[:offset]:
            samples[name].append(_measure(layout, workers))
    medians = {name: median(times) for name, times in samples.items()}
    return {
        "scope": "local offline Boolean PointKeyShare preparation, both roles separately",
        "pllm_version": __version__,
        "includes": "key packing, prefix expansion and one-use prefix installation",
        "excludes": "dealer issuance, executor creation, online consumption, network",
        "repeats": repeats,
        "comparison_layout": [{"bits": bits, "comparisons": count} for bits, count in layout],
        "comparisons_per_repeat": sum(count for _, count in layout),
        "party_keys_per_repeat": 2 * sum(count for _, count in layout),
        "parallel_threads": threads,
        "samples_seconds": samples,
        "median_seconds": medians,
        "python_over_native_serial": medians["python_tree"] / medians["native_serial"],
        "python_over_native_parallel": medians["python_tree"] / medians["native_parallel"],
    }
