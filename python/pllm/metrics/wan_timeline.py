"""Estimate a dependency graph with fluid, full-duplex party access links."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import groupby, pairwise
from math import inf

from pllm.deployment.network import finite
from pllm.deployment.wan import BENCHMARK_WAN, LinkConditions, WanConditions


@dataclass(frozen=True, slots=True)
class _Step:
    after: tuple[int, ...]
    seconds: float
    size: float
    buckets: tuple[tuple[str, str], ...]


class WanTimeline:
    """Append compute and streaming transfers; dependencies refer to prior steps.

    A path names roles. Each inter-party hop incurs one propagation delay.
    Streaming hops share capacity concurrently, without store-and-forward,
    packet boundaries, bursts or socket overhead. Estimates only.
    """

    def __init__(self, conditions: WanConditions = BENCHMARK_WAN,
                 link: LinkConditions = LinkConditions(latency_ms=15)):
        if type(conditions) is not WanConditions or type(link) is not LinkConditions:
            raise TypeError("expected WanConditions and LinkConditions")
        if link.loss_fraction or link.bytes_per_second is not None:
            raise ValueError("timeline requires delay-only links and party access rates")
        self._conditions = conditions
        self._delay = link.latency_ms / 1000
        self._steps: list[_Step] = []

    def add(self, after=(), seconds: float = 0, *, size: float = 0,
            path: tuple[str, ...] = (), wan: bool = True) -> int:
        """Complete after dependencies, transfer and any additional work in seconds."""
        finite(seconds, "seconds")
        finite(size, "size")
        if type(wan) is not bool or type(path) is not tuple or (size and len(path) < 2):
            raise ValueError("invalid transfer path or WAN flag")
        parents = tuple(after)
        if any(type(i) is not int or not 0 <= i < len(self._steps) for i in parents):
            raise ValueError("schedule requires earlier dependency indices")
        parties = tuple(p for p, _ in groupby(map(self._conditions.party_for, path))) if wan else ()
        if len(set(parties)) != len(parties):
            raise ValueError("split routes that revisit a party into separate steps")
        buckets = tuple(bucket for a, b in pairwise(parties)
                        for bucket in ((a, "upload"), (b, "download")))
        delay = len(buckets) // 2 * self._delay
        self._steps.append(_Step(tuple(dict.fromkeys(parents)), seconds + delay,
                                 size if buckets else 0, buckets))
        return len(self._steps) - 1

    def stream(self, after, *, size: float, path: tuple[str, ...], wan: bool = True) -> tuple[int, int]:
        """Return separate serialization and delivery dependencies for ordered writes."""
        serialized = self.add(after, size=size, path=path, wan=wan)
        step = self._steps[serialized]
        self._steps[serialized] = _Step(step.after, 0, step.size, step.buckets)
        return serialized, self.add((serialized,), seconds=step.seconds)

    def elapsed(self) -> float:
        """Estimated seconds until all steps complete."""
        followers = defaultdict(list)
        needs = [len(step.after) for step in self._steps]
        for index, step in enumerate(self._steps):
            for parent in step.after:
                followers[parent].append(index)
        now = 0.0
        pending, active = [], {}
        buckets = [step.buckets for step in self._steps]
        capacity = {(party, direction): getattr(self._conditions.access(party), direction + "_mbps")
                    * 1e6 / 8 for party, direction in set().union(*buckets)}

        def start(index):
            step = self._steps[index]
            if step.size:
                active[index] = step.size
            else:
                heappush(pending, (now + step.seconds, index))

        for index, count in enumerate(needs):
            if count == 0:
                start(index)
        while pending or active:
            while pending and pending[0][0] <= now:
                _, index = heappop(pending)
                for child in followers[index]:
                    needs[child] -= 1
                    if not needs[child]:
                        start(child)
            rates = _shared_rates(active, buckets, capacity)
            finish = min((active[i] / rate for i, rate in rates.items()), default=inf)
            interval = min(finish, pending[0][0] - now if pending else inf)
            if interval == inf:
                break
            now += interval
            for index, rate in rates.items():
                if active[index] / rate <= interval:
                    del active[index]
                    heappush(pending, (now + self._steps[index].seconds, index))
                else:
                    active[index] -= interval * rate
        return now


def _shared_rates(active, buckets, capacity):
    """Equal-weight max-min fluid allocation across shared party directions."""
    rates = dict.fromkeys(active, 0.0)
    open_flows = set(active)
    free = capacity.copy()
    while open_flows:
        users = defaultdict(set)
        for index in open_flows:
            for bucket in buckets[index]:
                users[bucket].add(index)
        share = min(free[bucket] / len(group) for bucket, group in users.items())
        full = [bucket for bucket, group in users.items() if free[bucket] / len(group) == share]
        for index in open_flows:
            rates[index] += share
        for bucket, group in users.items():
            free[bucket] -= share * len(group)
        open_flows.difference_update(*(users[bucket] for bucket in full))
    return rates
