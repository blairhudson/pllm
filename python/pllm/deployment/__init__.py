"""Public deployment declarations."""

from pllm.configuration import Deployment
from pllm.deployment.wan import PartyAccess, WanConditions
from pllm.deployment.resources import ClientResources
from pllm.deployment.role_placement import (
    AttestationPolicy,
    PlacementAssessment,
    RoleDeployment,
    RolePlacement,
)
from pllm.deployment.network import (
    LinkConditions,
    LinkObservation,
    NetworkError,
    NetworkSnapshot,
    NetworkSpec,
    PartyOffer,
    LivePartyOffer,
    PartySpec,
    PartyTrust,
    discover,
    async_discover,
)

# Resource and placement declarations can be used without the live client.
_EXECUTION_EXPORTS = frozenset({
    "ExecutionBinding", "LiveExecutionBinding", "ExecutionLease",
    "open_execution", "async_open_execution",
})


def __getattr__(name):
    if name in _EXECUTION_EXPORTS:
        from pllm.deployment import execution

        value = getattr(execution, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(globals().keys() | _EXECUTION_EXPORTS)


__all__ = [
    "AttestationPolicy",
    "Deployment",
    "ClientResources",
    "PlacementAssessment",
    "RoleDeployment",
    "RolePlacement",
    "LinkObservation",
    "LinkConditions",
    "PartyAccess",
    "WanConditions",
    "NetworkError",
    "NetworkSnapshot",
    "NetworkSpec",
    "PartyOffer",
    "LivePartyOffer",
    "PartySpec",
    "PartyTrust",
    "discover",
    "async_discover",
    "ExecutionBinding",
    "LiveExecutionBinding",
    "ExecutionLease",
    "open_execution",
    "async_open_execution",
]
