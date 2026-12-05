from pllm.configuration import ComponentDescriptor, ComponentRef
from pllm.state._declarations import InterleavedKVTransaction as InterleavedKVTransaction
from pllm.state._declarations import EncryptedKVTransaction as EncryptedKVTransaction
from pllm.state._declarations import SharedFullPrefixState as SharedFullPrefixState
from pllm.state._declarations import TentativeStateCommit as TentativeStateCommit
from pllm.state.public_prefix import PublicPrefixCapsule as PublicPrefixCapsule
from pllm.passes import KvCacheEviction
from typing import Any, Mapping
from pllm.runtime.semantic_hybrid import (
    BoundedDepthwiseCausalConvolution as BoundedDepthwiseCausalConvolution,
    BoundedGatedDeltaRecurrence as BoundedGatedDeltaRecurrence,
    OwnedGatedDeltaRecurrence as OwnedGatedDeltaRecurrence,
    HybridStateError as HybridStateError,
    bounded_gated_delta_decay as bounded_gated_delta_decay,
)

class StateProtocol(ComponentRef): ...

class FixedCountPrivatePrefix(StateProtocol):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ReplicatedPrivatePrefix(StateProtocol):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientLocalKv(StateProtocol):
    descriptor: ComponentDescriptor
    def __init__(self, *, retention: KvCacheEviction | Mapping[str, Any] | None = ...,
                 interleaved_ckks: Mapping[str, Any] | None = ...) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientPrefixReuse(ComponentRef):
    descriptor: ComponentDescriptor
    def __init__(self, *, max_bytes: int, fixed_input_tokens: int, generated_prefixes: bool = ..., decode: bool = ..., decode_max_bytes: int = ..., inflight: bool = ..., inflight_max_requests: int = ..., inflight_max_bytes: int = ...) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

from .checkpoint import CheckpointHead as CheckpointHead, CheckpointSession as CheckpointSession
from .conversation import ConversationCheckpoint as ConversationCheckpoint
from .decode import DecodeCache as DecodeCache, DecodeCacheHead as DecodeCacheHead
