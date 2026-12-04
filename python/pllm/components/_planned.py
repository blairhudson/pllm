"""Reject reserved research IDs without loading the docs roadmap."""

from pllm.configuration import ConfigurationError

_PREFIX = "pllm/planned/"
_ROADMAP = "https://pllm.run/sdk/components/research-method-roadmap/"

# Migration hints only. These IDs remain rejected, never aliases for execution.
_RETIRED = {
    "carnival/v1": "pllm.assurance.PublicSubspaceMaskRegression",
    "cipherprune/v1": "pllm/cipherprune-token-pruning/v1",
    "compact/v1": "pllm/compact-piecewise-activation-q7/v1",
    "compact/gated-q12/v1": "pllm/compact-gated-multiply-q12/v1",
    "curl/v1": "pllm/curl-wavelet-encoded-table-q7/v1",
    "curl/gated-q9/v1": "pllm/curl-wavelet-gated-multiply-q9/v1",
    "fastquery/v1": "pllm/private-embedding-lookup/v1",
    "garbling-gadgets/crt-gated-multiply/v1": "pllm/r03-crt/v1",
    "logrow/v1": "pllm/logrow-garbled-lookup-q7/v1",
    "logrow/gated-q9/v1": "pllm/logrow-gated-multiply-q9/v1",
    "maverick/v1": "pllm/maverick-delegated-linear/v1",
    "mpcache/structural-kv-eviction/v1": "pllm/kv-cache-eviction",
    "open-weight-verifiable/v1": "pllm/open-weight-verifiable-outsourcing/v1",
    "pcf-secret-replication/v1": "pllm/secret-replication-pcf/v1",
    "puma/v1": "pllm/puma-three-party-decoder/v1",
    "puma/private-full-prefix/v1": "pllm/replicated-private-prefix/v1",
    "slalom/trusted-client-freivalds/v1": "pllm/freivalds-verify/v1",
    "smoothquant/v1": "pllm/public-per-channel-equalized/v1",
}


class NotYetImplementedError(ConfigurationError, NotImplementedError):
    """A reserved research identity cannot select an executable component."""

    def __init__(self, identity: str) -> None:
        self.identity = identity
        super().__init__(
            f"{identity} is a reserved planned component identity and is not executable. "
            f"See the research method roadmap: {_ROADMAP}"
        )


def require_implemented_identity(identity: str) -> None:
    """Reject reserved paper and model-capability IDs before component admission."""
    if identity.startswith("pllm/planned-model-capability/"):
        from pllm.components._model_capabilities import require_model_capability_identity

        require_model_capability_identity(identity)
    if identity.startswith(_PREFIX):
        replacement = _RETIRED.get(identity.removeprefix(_PREFIX))
        if replacement is not None:
            raise ConfigurationError(
                f"{identity} is a retired planned identity; see {replacement} for the scoped implementation."
            )
        raise NotYetImplementedError(identity)
