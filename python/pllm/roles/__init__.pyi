from pllm.configuration import ComponentDescriptor, ComponentRef
from pllm.roles._declarations import (
    ClientKeyServerEvaluationRoles as ClientKeyServerEvaluationRoles,
    ClientSecretServerWeightSecretRoles as ClientSecretServerWeightSecretRoles,
    ClientKeyServerConfidentialWeightRoles as ClientKeyServerConfidentialWeightRoles,
    TwoOwnerPrivateInputPrivateModelRoles as TwoOwnerPrivateInputPrivateModelRoles,
)
from pllm.roles._declarations import ClientMaskSingleServerRoles as ClientMaskSingleServerRoles
from pllm.roles.topology import (
    Channel as Channel,
    Role as Role,
    RoleGraph as RoleGraph,
    client_only_reference_graph as client_only_reference_graph,
    two_online_delegation_graph as two_online_delegation_graph,
    two_online_reference_graph as two_online_reference_graph,
    trusted_dealer_two_share_graph as trusted_dealer_two_share_graph,
)

class InferenceRole(ComponentRef): ...

class Inference(InferenceRole):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class RoleTopology(ComponentRef): ...

class PreparedProviderRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientOnlyRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class TwoOnlineOffsetRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class TwoOnlineDelegationRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class TrustedDealerTwoShareRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ThreePartyReplicatedRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class BoundaryPlacement(ComponentRef):
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class PrivateLookupAndFullHead(BoundaryPlacement):
    descriptor: ComponentDescriptor
    def __init__(self, head_dispatch: str = "serial", head_output_encoding: str = "u32",
                 *, head_kernel: str = "existing", head_certificate: dict | None = None) -> None: ...
    @staticmethod
    def publish_head_certificate(experiment, path) -> dict: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class PreparedBoundaryRoles(RoleTopology):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class OutputHeadAtInference(BoundaryPlacement):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientPlacement(ComponentRef):
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientLinearRoles(ClientPlacement):
    roles: tuple[str, ...]
    layer_roles: tuple[tuple[int, str], ...]
    prefix_layers: int
    coded_reference_seed: str | None
    descriptor: ComponentDescriptor
    def __init__(self, roles: tuple[str, ...] | list[str] = (), *, prefix_layers: int = 0, layer_roles: tuple[tuple[int, str], ...] | list[tuple[int, str]] = (), coded_reference_seed: str | None = None) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientPrefixLayers(ClientPlacement):
    layers: int
    descriptor: ComponentDescriptor
    def __init__(self, layers: int) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, int]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
