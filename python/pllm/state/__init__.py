"""Public persistent-state protocol declarations."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

from pllm.configuration import ComponentDescriptor, ComponentRef, ConfigurationError
from pllm.state._declarations import TentativeStateCommit
from pllm.state._declarations import InterleavedKVTransaction, EncryptedKVTransaction, SharedFullPrefixState
from pllm.components._model_capabilities import PendingModelCapability, model_capability_stub
from .public_prefix import PublicPrefixCapsule

if TYPE_CHECKING:
    from .checkpoint import CheckpointHead, CheckpointSession
    from .conversation import ConversationCheckpoint
    from .decode import DecodeCache, DecodeCacheHead
    from pllm.runtime.semantic_hybrid import (
        BoundedDepthwiseCausalConvolution, BoundedGatedDeltaRecurrence, OwnedGatedDeltaRecurrence,
        HybridStateError, bounded_gated_delta_decay,
    )


def __getattr__(name: str) -> object:
    if name in {"DecodeCache", "DecodeCacheHead"}:
        from .decode import DecodeCache, DecodeCacheHead
        return {"DecodeCache": DecodeCache, "DecodeCacheHead": DecodeCacheHead}[name]
    if name == "ConversationCheckpoint":
        from .conversation import ConversationCheckpoint
        return ConversationCheckpoint
    if name in {"CheckpointHead", "CheckpointSession"}:
        from .checkpoint import CheckpointHead, CheckpointSession
        return {"CheckpointHead": CheckpointHead, "CheckpointSession": CheckpointSession}[name]
    if name in {
        "BoundedDepthwiseCausalConvolution", "BoundedGatedDeltaRecurrence", "OwnedGatedDeltaRecurrence",
        "HybridStateError", "bounded_gated_delta_decay",
    }:
        from pllm.runtime.semantic_hybrid import (
            BoundedDepthwiseCausalConvolution, BoundedGatedDeltaRecurrence, OwnedGatedDeltaRecurrence,
            HybridStateError, bounded_gated_delta_decay,
        )

        return {
            "BoundedDepthwiseCausalConvolution": BoundedDepthwiseCausalConvolution,
            "BoundedGatedDeltaRecurrence": BoundedGatedDeltaRecurrence,
            "OwnedGatedDeltaRecurrence": OwnedGatedDeltaRecurrence,
            "HybridStateError": HybridStateError,
            "bounded_gated_delta_decay": bounded_gated_delta_decay,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class StateProtocol(ComponentRef, ABC):
    __slots__ = ()

    @classmethod
    @abstractmethod
    def describe(cls) -> ComponentDescriptor: ...


class FixedCountPrivatePrefix(StateProtocol):
    """Complete-prefix recomputation, private feedback, final-only token IDs.

    Public generation count belongs to the execution budget. No KV caching,
    streaming, intermediate logits/token reveal, EOS exit or continuation.
    """

    __slots__ = ()
    descriptor = ComponentDescriptor(
        component="pllm/fixed-count-private-prefix/v1", provider="pllm", distribution="pllm.run",
        version="1", category="pllm/state-protocol", category_version="1", lifecycle_phase="online",
        parameter_schema={"type": "object", "additionalProperties": False},
        capabilities=("public-fixed-generation-count", "protected-full-prefix-recomputation",
                      "private-token-feedback", "lowest-index-protected-argmax", "final-only-token-ids",
                      "no-kv-cache", "no-eos-early-exit", "no-cross-request-continuation"),
        role_eligibility=("client", "worker_a", "worker_b"),
    )

    def __init__(self) -> None:
        super().__init__(self.descriptor.component)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {}

    @classmethod
    def describe(cls) -> ComponentDescriptor:
        return cls.descriptor


class ReplicatedPrivatePrefix(StateProtocol):
    """Private full-prefix recomputation and fixed-count final token-ID disclosure."""
    __slots__ = ()
    descriptor = ComponentDescriptor(
        component="pllm/replicated-private-prefix/v1", provider="pllm", distribution="pllm.run",
        version="1", category="pllm/state-protocol", category_version="1", lifecycle_phase="online",
        parameter_schema={"type": "object", "additionalProperties": False},
        capabilities=("protected-full-prefix-recomputation", "private-token-feedback"),
        role_eligibility=("worker_a", "worker_b", "worker_c"),
    )

    def __init__(self):
        super().__init__(self.descriptor.component)

    def get_params(self, deep=True):
        return {}

    @classmethod
    def describe(cls):
        return cls.descriptor


class ClientLocalKv(StateProtocol):
    """Client-owned KV with optional retention or a bounded encrypted attention slice."""
    __slots__ = ()
    descriptor = ComponentDescriptor(
        component="pllm/client-local-kv",
        provider="pllm",
        distribution="pllm.run",
        version="1",
        category="pllm/state-protocol",
        category_version="1",
        lifecycle_phase="online",
        parameter_schema={"type": "object", "properties": {
            "retention": {"type": "object"},
            "interleaved_ckks": {"type": "object", "required": ["query_heads", "feature_start"],
                                 "additionalProperties": False, "properties": {
                "query_heads": {"type": "array", "minItems": 2, "maxItems": 2, "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 0, "maximum": 255}},
                "feature_start": {"type": "integer", "minimum": 0, "maximum": 255},
            }},
        }, "additionalProperties": False},
        capabilities=("fixed-capacity-client-kv", "static-retained-client-kv", "interleaved-ckks-attention-slice"),
        role_eligibility=("client",),
    )

    def __init__(self, *, retention=None, interleaved_ckks: Mapping | None = None) -> None:
        from pllm.passes import KvCacheEviction
        if isinstance(retention, Mapping):
            if set(retention) != {"component", "params"} or retention["component"] != "pllm/kv-cache-eviction":
                raise ConfigurationError("retention requires a KV eviction component")
            retention = KvCacheEviction.from_params(retention["params"])
        if retention is not None:
            if type(retention) is not KvCacheEviction:
                raise ConfigurationError("retention must be KvCacheEviction")
            params = retention.params
            dynamic = params["dynamic_keep"]
            if (params["implementation"] != "pllm/importance-kv-cache-eviction/v1"
                    or dynamic["numerator"] != dynamic["denominator"] or params["share_adjacent_layers"]):
                raise ConfigurationError("client retention requires static selection without layer sharing")
        params = {} if retention is None else {"retention": retention.to_spec()}
        if interleaved_ckks is not None:
            if retention is not None or not isinstance(interleaved_ckks, Mapping) or set(interleaved_ckks) != {
                "query_heads", "feature_start"
            }:
                raise ConfigurationError("interleaved CKKS requires query_heads and feature_start without retention")
            heads, start = interleaved_ckks["query_heads"], interleaved_ckks["feature_start"]
            if (not isinstance(heads, (list, tuple)) or len(heads) != 2
                    or any(type(head) is not int or not 0 <= head <= 255 for head in heads)
                    or heads[0] >= heads[1] or type(start) is not int or not 0 <= start <= 255):
                raise ConfigurationError("interleaved CKKS needs two ascending query heads and a bounded feature start")
            params["interleaved_ckks"] = {"query_heads": list(heads), "feature_start": start}
        super().__init__(self.descriptor.component, params)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {key: value for key, value in super().get_params(deep).items() if key != "component"}

    @classmethod
    def describe(cls) -> ComponentDescriptor:
        return cls.descriptor


class ClientPrefixReuse(ComponentRef):
    """Trusted-client causal prefix reuse with optional exact decode reuse.

    Decode reuse requires generated prefixes and one-token prepared epochs.
    ``decode_max_bytes`` is an additional transient/metadata envelope, not a
    replacement for ordinary full-cap runtime state or the prefill cache.
    """

    __slots__ = ()
    descriptor = ComponentDescriptor(
        component="pllm/client-prefix-reuse/v1",
        provider="pllm",
        distribution="pllm.run",
        version="1",
        category="pllm/cache-optimization",
        category_version="1",
        lifecycle_phase="online",
        parameter_schema={
            "type": "object",
            "required": ["max_bytes", "fixed_input_tokens"],
            "properties": {
                "max_bytes": {"type": "integer", "minimum": 1048576, "maximum": 268435456, "multipleOf": 1048576},
                "fixed_input_tokens": {"type": "integer", "minimum": 2, "maximum": 4096},
                "generated_prefixes": {"type": "boolean"},
                "decode": {"type": "boolean", "const": True},
                "decode_max_bytes": {"type": "integer", "minimum": 8388608, "maximum": 268435456, "multipleOf": 1048576},
                "inflight": {"type": "boolean", "const": True},
                "inflight_max_requests": {"type": "integer", "minimum": 2, "maximum": 32},
                "inflight_max_bytes": {"type": "integer", "minimum": 1048576, "maximum": 268435456, "multipleOf": 1048576},
            },
            "additionalProperties": False,
            "dependentRequired": {
                "decode": ["generated_prefixes", "decode_max_bytes"],
                "decode_max_bytes": ["decode"],
                "inflight": ["inflight_max_requests", "inflight_max_bytes"],
                "inflight_max_requests": ["inflight"], "inflight_max_bytes": ["inflight"],
            },
            "allOf": [{"if": {"required": ["decode"]}, "then": {
                "properties": {"generated_prefixes": {"const": True}},
                "not": {"required": ["inflight"]},
            }}],
        },
        capabilities=("causal-prefix-kv-reuse", "client-only-state", "repeat-pattern-visible"),
        role_eligibility=("client",),
    )

    def __init__(self, *, max_bytes: int, fixed_input_tokens: int, generated_prefixes: bool = False,
                  decode: bool = False, decode_max_bytes: int = 128 << 20,
                 inflight: bool = False, inflight_max_requests: int = 8,
                 inflight_max_bytes: int = 64 << 20) -> None:
        if type(max_bytes) is not int or not 1 <= max_bytes >> 20 <= 256 or max_bytes % (1 << 20):
            raise ConfigurationError("client prefix cache max_bytes must be whole MiB in [1, 256]")
        if type(fixed_input_tokens) is not int or not 2 <= fixed_input_tokens <= 4096:
            raise ConfigurationError("client prefix fixed_input_tokens must be in [2, 4096]")
        if type(generated_prefixes) is not bool:
            raise ConfigurationError("generated_prefixes must be a boolean")
        if type(decode) is not bool:
            raise ConfigurationError("decode must be a boolean")
        if (type(decode_max_bytes) is not int or not 8 <= decode_max_bytes >> 20 <= 256
                or decode_max_bytes % (1 << 20)):
            raise ConfigurationError("decode_max_bytes must be whole MiB in [8, 256]")
        if not decode and decode_max_bytes != 128 << 20:
            raise ConfigurationError("non-default decode limits require decode=True")
        if decode and (not generated_prefixes or inflight):
            raise ConfigurationError("decode reuse requires generated_prefixes=True and inflight=False")
        if type(inflight) is not bool:
            raise ConfigurationError("inflight must be a boolean")
        if type(inflight_max_requests) is not int or not 2 <= inflight_max_requests <= 32:
            raise ConfigurationError("inflight_max_requests must be an integer in [2, 32]")
        if (type(inflight_max_bytes) is not int or not 1 <= inflight_max_bytes >> 20 <= 256
                or inflight_max_bytes % (1 << 20)):
            raise ConfigurationError("inflight_max_bytes must be whole MiB in [1, 256]")
        if not inflight and (inflight_max_requests != 8 or inflight_max_bytes != 64 << 20):
            raise ConfigurationError("non-default in-flight limits require inflight=True")
        super().__init__(
            self.descriptor.component,
            {"max_bytes": max_bytes, "fixed_input_tokens": fixed_input_tokens,
               **({"generated_prefixes": True} if generated_prefixes else {}),
               **({"decode": True, "decode_max_bytes": decode_max_bytes} if decode else {}),
              **({"inflight": True, "inflight_max_requests": inflight_max_requests,
                  "inflight_max_bytes": inflight_max_bytes} if inflight else {})},
        )

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {"generated_prefixes": False, "decode": False, "decode_max_bytes": 128 << 20,
                "inflight": False, "inflight_max_requests": 8,
                "inflight_max_bytes": 64 << 20, **self.params}

    @classmethod
    def describe(cls) -> ComponentDescriptor:
        return cls.descriptor

@model_capability_stub("gated-delta")
class GatedDeltaRecurrence(PendingModelCapability):
    pass


@model_capability_stub("causal-convolution")
class CausalConvolutionState(PendingModelCapability):
    pass


@model_capability_stub("latent-attention")
class LatentAttentionState(PendingModelCapability):
    pass


@model_capability_stub("longrope-cache-rerotation")
class LongRopeCacheRerotation(PendingModelCapability):
    pass


__all__ = [
    "InterleavedKVTransaction", "EncryptedKVTransaction", "SharedFullPrefixState",
    "TentativeStateCommit",
    "ReplicatedPrivatePrefix",
    "FixedCountPrivatePrefix",
    "DecodeCache", "DecodeCacheHead",
    "ConversationCheckpoint",
    "CheckpointHead", "CheckpointSession",
    "BoundedDepthwiseCausalConvolution", "BoundedGatedDeltaRecurrence", "OwnedGatedDeltaRecurrence", "HybridStateError",
    "bounded_gated_delta_decay",
    "ClientLocalKv", "ClientPrefixReuse", "PublicPrefixCapsule", "StateProtocol",
    "GatedDeltaRecurrence", "CausalConvolutionState", "LatentAttentionState", "LongRopeCacheRerotation",
]
