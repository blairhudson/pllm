from collections.abc import Mapping, Sequence

from pllm.configuration import ComponentDescriptor, ComponentRef

class PlanPass(ComponentRef): ...

class KvCacheEviction(PlanPass):
    descriptor: ComponentDescriptor
    def __init__(
        self,
        *,
        implementation: str = "pllm/importance-kv-cache-eviction/v1",
        observation_window: tuple[int, int] | Mapping[str, int] = (1, 5),
        static_keep: tuple[int, int] | Mapping[str, int] = (3, 10),
        dynamic_keep: tuple[int, int] | Mapping[str, int] = (1, 4),
        alpha: tuple[int, int] | Mapping[str, int] = (3, 5),
        cluster_sizes: Sequence[int] = (32, 16),
        share_adjacent_layers: bool = True,
    ) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class CipherPruneTokenPruning(PlanPass):
    descriptor: ComponentDescriptor
    def __init__(self, *, threshold_q16: int = 8192, reduction_threshold_q16: int = 24576, backend: str = "half_gates", batch_size: int = 1) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
