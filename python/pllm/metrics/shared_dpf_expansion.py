"""Local comparison of scalar and tree Boolean point-share preparation."""

from collections.abc import Callable
from statistics import median
from time import perf_counter

from pllm.runtime.shared_dpf import PointKeyDealer, PointKeyShare


def _expand_scalar(key: PointKeyShare) -> bytearray:
    """Previous preparation cost: recompute the whole path for each leaf."""
    size = 1 << key.bits
    prefix = bytearray((size + 7) // 8)
    running = 0
    for index in range(size - 1, -1, -1):
        running ^= key._eval_leaf(index)
        prefix[index // 8] |= running << (index % 8)
    return prefix


def _prepare_scalar(key: PointKeyShare) -> None:
    key._prepare(_expand_scalar)


def _measure(
    bits: int, points: tuple[int, ...], prepare: Callable[[PointKeyShare], None],
) -> float:
    dealer = PointKeyDealer("dpf-expansion-probe")
    pairs = [dealer.issue(str(i), point, bits=bits) for i, point in enumerate(points)]
    try:
        start = perf_counter()
        for pair in pairs:
            for key in pair:
                prepare(key)
        elapsed = perf_counter() - start

        for i, (point, (left, right)) in enumerate(zip(points, pairs, strict=True)):
            query = max(0, point - i % 2)
            if left.less_than_share(query) ^ right.less_than_share(query) != int(query < point):
                raise AssertionError("point-share expansion produced an incorrect comparison")
        return elapsed
    finally:
        for pair in pairs:
            for key in pair:
                key.cancel()


def run_shared_dpf_expansion(
    workloads: tuple[tuple[int, int], ...], *, repeats: int,
) -> dict:
    """Measure one preparation per fresh key, with equal widths, points and roles."""
    if repeats < 1 or any(count < 1 for _, count in workloads):
        raise ValueError("point-share benchmark requires positive repeats and comparison counts")
    results = []
    for bits, count in workloads:
        points = tuple(i * ((1 << bits) - 1) // max(1, count - 1) for i in range(count))
        arms = (("scalar", _prepare_scalar), ("tree", PointKeyShare.prepare))
        samples: dict[str, list[float]] = {name: [] for name, _ in arms}
        for repeat in range(repeats):
            for name, prepare in (reversed(arms) if repeat % 2 else arms):
                samples[name].append(_measure(bits, points, prepare))
        medians = {name: median(times) for name, times in samples.items()}
        results.append(dict(
            bits=bits,
            comparisons_per_repeat=count,
            party_keys_per_repeat=2 * count,
            samples_seconds=samples,
            median_seconds=medians,
            scalar_over_tree=medians["scalar"] / medians["tree"],
        ))
    return dict(scope="local offline point-key expansion only", repeats=repeats, results=results)
