from pllm.configuration import ComponentDescriptor, ComponentRef
from pllm.correlation._declarations import RaaMask as RaaMask
from pllm.correlation._declarations import ReplicatedPairwisePrss as ReplicatedPairwisePrss
from pllm.correlation._declarations import DistributedFerretOt as DistributedFerretOt

class CorrelationSource(ComponentRef): ...

class SeededExpansion(CorrelationSource):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class SecretReplicationPcf(CorrelationSource):
    descriptor: ComponentDescriptor
    def __init__(self, *, field: int = 257, encoding: str = "punctured") -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
