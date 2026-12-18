"""Typed built-in pipeline profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pllm.configuration import ConfigurationError, Model, Pipeline
from pllm.kernels import AppleMetal, Cpu, KernelBackend
from pllm.numeric import SourceFloat32
from pllm.nonlinear import MaskedWireGatedMultiplyQ12, NonlinearProtocol
from pllm.preparation import ModelAwareCorrections, PreparationProvider, PreparedInventory
from pllm.quantization import (
    _ATTENTION_SOFTMAX,
    _ENCRYPTED_ATTENTION_SOFTMAX,
    PublicPerChannelEqualized,
    QuantizationScheme,
    SymmetricPerRow,
)
from pllm.protocols import (
    BlindedLinear,
    ClientBundleTransport,
    CleartextLinear,
    DirectFHE as DirectFHEMethod,
    GuardedLinear,
    MaskedLinear,
    OpenWeightVerifiableOutsourcing,
    PumaThreePartyDecoder,
    FuseFssSourceDecoder,
    ProtocolMethod,
    TwoOnlineOffsetLinear,
)
from pllm.roles import (
    BoundaryPlacement,
    ClientOnlyRoles,
    ClientPlacement,
    ClientLinearRoles,
    ClientPrefixLayers,
    Inference,
    InferenceRole,
    OutputHeadAtInference,
    PrivateLookupAndFullHead,
    PreparedBoundaryRoles,
    PreparedProviderRoles,
    RoleTopology,
    TwoOnlineOffsetRoles,
    TwoOnlineDelegationRoles,
    ThreePartyReplicatedRoles,
    TrustedDealerTwoShareRoles,
)
from pllm.sources import ModelSource
from pllm.schedulers import MlpPrefillTiling
from pllm.state import ClientLocalKv, ClientPrefixReuse, PublicPrefixCapsule, ReplicatedPrivatePrefix, StateProtocol, FixedCountPrivatePrefix
from pllm.tokenization import IndexedTokenizer
from pllm.verification import FreivaldsVerify, PublishedLinearVerify, VerificationScheme

_DEFAULT_MASKED = MaskedLinear()
_DEFAULT_CLEARTEXT = CleartextLinear()
_DEFAULT_GUARDED = GuardedLinear()
_DEFAULT_BLINDED = BlindedLinear()
_DEFAULT_DIRECT = DirectFHEMethod()
_DEFAULT_PREPARATION = ModelAwareCorrections()
_DEFAULT_INFERENCE = Inference()
_DEFAULT_CLIENT_ONLY = ClientOnlyRoles()
_DEFAULT_OFFSET_LINEAR = TwoOnlineOffsetLinear()
_DEFAULT_OFFSET_ROLES = TwoOnlineOffsetRoles()
_DEFAULT_KERNELS = Cpu()
_DEFAULT_FREIVALDS = FreivaldsVerify()
_DEFAULT_GKM_LINEAR = OpenWeightVerifiableOutsourcing()
_DEFAULT_GKM_VERIFICATION = PublishedLinearVerify()
_DEFAULT_GKM_ROLES = TwoOnlineDelegationRoles()
_DEFAULT_FULL_KV = ClientLocalKv()


def _model(value: ModelSource) -> Model:
    if not isinstance(value, ModelSource):
        raise ConfigurationError("model must satisfy the ModelSource contract")
    return value if isinstance(value, Model) else Model.from_spec(value.to_spec())


def _slot(name: str, value: Any, category: type, identity: str | None = None) -> Any:
    if not isinstance(value, category):
        raise ConfigurationError(f"{name} must be a {category.__name__}")
    if identity is not None and value.component != identity:
        raise ConfigurationError(f"{name} must be component {identity}")
    return value


class _TypedPipeline(Pipeline):
    __slots__ = ()
    SLOT_NAMES: tuple[str, ...] = ()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        values: dict[str, Any] = {"model": self.model}
        values.update({name: self.components.get(name) for name in self.SLOT_NAMES})
        if deep:
            for name, value in tuple(values.items()):
                if value is None:
                    continue
                for nested_name, nested_value in value.get_params(deep=True).items():
                    values[f"{name}__{nested_name}"] = nested_value
        return values

    def with_params(self, **changes: object) -> _TypedPipeline:
        paths = [name.split("__") for name in changes]
        if any(not path or any(not item for item in path) for path in paths):
            raise ConfigurationError("parameter paths must contain non-empty '__'-separated names")
        for index, path in enumerate(paths):
            for other in paths[index + 1 :]:
                shorter = min(len(path), len(other))
                if path[:shorter] == other[:shorter]:
                    raise ConfigurationError("overlapping parameter paths are not allowed")
        from pllm.configuration import _replace_paths

        values = _replace_paths(self.get_params(deep=False),
                                list(zip(paths, changes.values(), strict=True)))
        return type(self)(**values)


class MaskedLinearCpu(_TypedPipeline):
    PROFILE = "baseline.masked_linear_cpu"
    SLOT_NAMES = (
        "linear",
        "preparation",
        "inference",
        "kernels",
        "quantization",
        "cache",
        "boundary",
        "topology",
        "placement",
        "inventory",
        "delivery",
        "tokenizer", "public_prefix", "state", "scheduler",
    )
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_MASKED,
        preparation: PreparationProvider = _DEFAULT_PREPARATION,
        inference: InferenceRole = _DEFAULT_INFERENCE,
        kernels: KernelBackend = _DEFAULT_KERNELS,
        quantization: QuantizationScheme | None = None,
        cache: ClientPrefixReuse | None = None,
        boundary: BoundaryPlacement | None = None,
        topology: RoleTopology | None = None,
        placement: ClientPlacement | None = None,
        inventory: PreparedInventory | None = None,
        delivery: ClientBundleTransport | None = None,
        tokenizer: IndexedTokenizer | None = None,
        public_prefix: PublicPrefixCapsule | None = None,
        state: ClientLocalKv | None = None,
        scheduler: MlpPrefillTiling | None = None,
    ) -> None:
        if quantization is not None:
            _slot("quantization", quantization, QuantizationScheme)
            if quantization.component not in {
                SymmetricPerRow.descriptor.component,
                PublicPerChannelEqualized.descriptor.component,
            }:
                raise ConfigurationError(
                    "masked linear requires a supported quantization component"
                )
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot("linear", linear, ProtocolMethod),
                "preparation": _slot("preparation", preparation, PreparationProvider),
                "inference": _slot("inference", inference, InferenceRole),
                "kernels": _slot("kernels", kernels, KernelBackend),
                **({"quantization": quantization} if quantization is not None else {}),
                **(
                    {"cache": _slot("cache", cache, ClientPrefixReuse)} if cache is not None else {}
                ),
                **(
                    {"boundary": _slot("boundary", boundary, BoundaryPlacement)}
                    if boundary is not None
                    else {}
                ),
                **({"topology": _slot("topology", topology, RoleTopology)} if topology is not None else {}),
                **(
                    {"placement": _slot("placement", placement, ClientPlacement)}
                    if placement is not None
                    else {}
                ),
                **(
                    {"inventory": _slot("inventory", inventory, PreparedInventory)}
                    if inventory is not None
                    else {}
                ),
                **(
                    {"delivery": _slot("delivery", delivery, ClientBundleTransport)}
                    if delivery is not None
                    else {}
                ),
                **({"tokenizer": _slot("tokenizer", tokenizer, IndexedTokenizer)} if tokenizer is not None else {}),
                **({"public_prefix": _slot("public_prefix", public_prefix, PublicPrefixCapsule)} if public_prefix is not None else {}),
                **({"state": _slot("state", state, ClientLocalKv)} if state is not None else {}),
                **({"scheduler": _slot("scheduler", scheduler, MlpPrefillTiling)} if scheduler is not None else {}),
            },
        )

    @property
    def linear(self) -> ProtocolMethod:
        return self.components["linear"]

    @property
    def preparation(self) -> PreparationProvider:
        return self.components["preparation"]

    @property
    def inference(self) -> InferenceRole:
        return self.components["inference"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]

    @property
    def quantization(self) -> QuantizationScheme | None:
        return self.components.get("quantization")

    @property
    def cache(self) -> ClientPrefixReuse | None:
        return self.components.get("cache")

    @property
    def boundary(self) -> BoundaryPlacement | None:
        return self.components.get("boundary")

    @property
    def topology(self) -> RoleTopology | None:
        return self.components.get("topology")

    @property
    def placement(self) -> ClientPlacement | None:
        return self.components.get("placement")

    @property
    def inventory(self) -> PreparedInventory | None:
        return self.components.get("inventory")

    @property
    def delivery(self) -> ClientBundleTransport | None:
        return self.components.get("delivery")

    @property
    def tokenizer(self) -> IndexedTokenizer | None:
        return self.components.get("tokenizer")

    @property
    def public_prefix(self) -> PublicPrefixCapsule | None:
        return self.components.get("public_prefix")

    @property
    def state(self) -> ClientLocalKv | None:
        return self.components.get("state")

    @property
    def scheduler(self) -> MlpPrefillTiling | None:
        return self.components.get("scheduler")


class ClientOnlyCpu(_TypedPipeline):
    """Client-owned decoder with local quantized body linear stages."""

    PROFILE = "baseline.client_only_cpu"
    SLOT_NAMES = ("linear", "kernels", "quantization", "numeric", "topology", "state", "scheduler")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_CLEARTEXT,
        kernels: KernelBackend = _DEFAULT_KERNELS,
        quantization: QuantizationScheme | None = None,
        topology: RoleTopology = _DEFAULT_CLIENT_ONLY,
        state: ClientLocalKv | None = None,
        scheduler: MlpPrefillTiling | None = None,
        numeric: SourceFloat32 | None = None,
    ) -> None:
        if numeric is not None:
            _slot("numeric", numeric, SourceFloat32, SourceFloat32.descriptor.component)
            if quantization is not None:
                raise ConfigurationError("numeric and quantization are mutually exclusive")
        if quantization is not None:
            _slot("quantization", quantization, QuantizationScheme)
            if quantization.component not in {
                SymmetricPerRow.descriptor.component,
                PublicPerChannelEqualized.descriptor.component,
            }:
                raise ConfigurationError("client-only requires a supported quantization component")
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot(
                    "linear",
                    linear,
                    ProtocolMethod,
                    CleartextLinear.descriptor.component,
                ),
                "kernels": _slot("kernels", kernels, KernelBackend),
                "topology": _slot(
                    "topology",
                    topology,
                    RoleTopology,
                    ClientOnlyRoles.descriptor.component,
                ),
                **({"quantization": quantization} if quantization is not None else {}),
                **({"state": _slot("state", state, ClientLocalKv)} if state is not None else {}),
                **({"scheduler": _slot("scheduler", scheduler, MlpPrefillTiling)} if scheduler is not None else {}),
                **({"numeric": numeric} if numeric is not None else {}),
            },
        )

    @property
    def linear(self) -> CleartextLinear:
        return self.components["linear"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]

    @property
    def quantization(self) -> QuantizationScheme | None:
        return self.components.get("quantization")

    @property
    def topology(self) -> ClientOnlyRoles:
        return self.components["topology"]

    @property
    def numeric(self) -> SourceFloat32 | None:
        return self.components.get("numeric")

    @property
    def state(self) -> ClientLocalKv | None:
        return self.components.get("state")


class ClientOnlyMetal(ClientOnlyCpu):
    """Client-owned compiled decoder with Metal prefill and CPU decode."""

    PROFILE = "baseline.client_only_metal"
    SLOT_NAMES = ("linear", "kernels", "quantization", "topology", "state")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_CLEARTEXT,
        kernels: KernelBackend = AppleMetal(),
        quantization: QuantizationScheme | None = None,
        topology: RoleTopology = _DEFAULT_CLIENT_ONLY,
        state: ClientLocalKv | None = None,
    ) -> None:
        _slot("kernels", kernels, KernelBackend, AppleMetal.descriptor.component)
        super().__init__(
            model,
            linear=linear,
            kernels=kernels,
            quantization=quantization,
            topology=topology,
            state=state,
        )


class TwoOnlineOffsetCpu(_TypedPipeline):
    """Bounded two-public-worker additive offset comparator."""

    PROFILE = "baseline.two_online_offset_cpu"
    SLOT_NAMES = ("linear", "kernels", "quantization", "topology", "cache", "delivery", "nonlinear")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_OFFSET_LINEAR,
        kernels: KernelBackend = _DEFAULT_KERNELS,
        quantization: QuantizationScheme | None = None,
        topology: RoleTopology = _DEFAULT_OFFSET_ROLES,
        cache: ClientPrefixReuse | None = None,
        delivery: ClientBundleTransport | None = None,
        nonlinear: NonlinearProtocol | None = None,
    ) -> None:
        if quantization is not None:
            _slot(
                "quantization",
                quantization,
                QuantizationScheme,
                SymmetricPerRow.descriptor.component,
            )
        if cache is not None:
            _slot("cache", cache, ClientPrefixReuse, ClientPrefixReuse.descriptor.component)
        if delivery is not None:
            _slot("delivery", delivery, ClientBundleTransport, ClientBundleTransport.descriptor.component)
        if nonlinear is not None:
            _slot("nonlinear", nonlinear, NonlinearProtocol, MaskedWireGatedMultiplyQ12.descriptor.component)
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot(
                    "linear",
                    linear,
                    ProtocolMethod,
                    TwoOnlineOffsetLinear.descriptor.component,
                ),
                "kernels": _slot("kernels", kernels, KernelBackend),
                "topology": _slot(
                    "topology",
                    topology,
                    RoleTopology,
                    TwoOnlineOffsetRoles.descriptor.component,
                ),
                **({"quantization": quantization} if quantization is not None else {}),
                **({"cache": cache} if cache is not None else {}),
                **({"delivery": delivery} if delivery is not None else {}),
                **({"nonlinear": nonlinear} if nonlinear is not None else {}),
            },
        )

    @property
    def linear(self) -> TwoOnlineOffsetLinear:
        return self.components["linear"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]

    @property
    def quantization(self) -> SymmetricPerRow | None:
        return self.components.get("quantization")

    @property
    def topology(self) -> TwoOnlineOffsetRoles:
        return self.components["topology"]

    @property
    def cache(self) -> ClientPrefixReuse | None:
        return self.components.get("cache")

    @property
    def delivery(self) -> ClientBundleTransport | None:
        return self.components.get("delivery")

    @property
    def nonlinear(self) -> NonlinearProtocol | None:
        return self.components.get("nonlinear")


class FuseFssSourceCpu(_TypedPipeline):
    """Ring50/Q12 CPU configuration; resolution still requires native admission.

    Supply either an explicit numeric_profile or a configured linear component.
    Checked ranges require their distinct opt-in numeric identity.
    Dealer preprocessing is not client-owned model-aware preparation. This
    profile makes no malicious-result-verification or serving-availability claim.
    """

    PROFILE = "research.fusefss_source_cpu"
    SLOT_NAMES = ("linear", "topology", "state", "kernels")
    __slots__ = ()

    def __init__(self, model: ModelSource, *, linear: ProtocolMethod | None = None,
                   numeric_profile: Literal["fusefss.gpt2-complete-ring50-q12.v1",
                                            "fusefss.dense-rope-ring50-q12.v1",
                                            "fusefss.dense-rope-checked-ranges-ring50-q12.v1",
                                            "fusefss.dense-rope-checked-energy-ring50-q12.v1"] | None = None,
                  capacity: Literal["capsule", "decoder"] = "capsule",
                  material_delivery: Literal["single", "batch-v1"] = "single",
                  online_schedule: Literal["serial", "wavefront-v1", "tensor-v1", "tensor-rms-v1"] = "serial",
                 topology: RoleTopology = TrustedDealerTwoShareRoles(),
                 state: StateProtocol = FixedCountPrivatePrefix(),
                 kernels: KernelBackend = _DEFAULT_KERNELS) -> None:
        if linear is not None and numeric_profile is not None:
            raise ConfigurationError("FuseFSS numeric_profile belongs in linear or profile keywords, not both")
        if linear is not None and capacity != "capsule":
            raise ConfigurationError("FuseFSS capacity belongs in linear or profile keywords, not both")
        if linear is not None and material_delivery != "single":
            raise ConfigurationError("FuseFSS material_delivery belongs in linear or profile keywords, not both")
        if linear is not None and online_schedule != "serial":
            raise ConfigurationError("FuseFSS online_schedule belongs in linear or profile keywords, not both")
        if type(online_schedule) is not str or online_schedule not in FuseFssSourceDecoder.ONLINE_SCHEDULES:
            raise ConfigurationError(f"FuseFSS online_schedule must be one of {FuseFssSourceDecoder.ONLINE_SCHEDULES}")
        if type(capacity) is not str or capacity not in {"capsule", "decoder"}:
            raise ConfigurationError("FuseFSS capacity must be capsule or decoder")
        if type(material_delivery) is not str or material_delivery not in FuseFssSourceDecoder.MATERIAL_DELIVERIES:
            raise ConfigurationError("FuseFSS material_delivery must be single or batch-v1")
        if linear is None:
            if numeric_profile is None:
                raise ConfigurationError("FuseFSS requires an explicit numeric_profile")
            linear = FuseFssSourceDecoder(numeric_profile=numeric_profile, capacity=capacity,
                                         material_delivery=material_delivery, online_schedule=online_schedule)
        components = {
            "linear": _slot("linear", linear, ProtocolMethod, FuseFssSourceDecoder.descriptor.component),
            "topology": _slot("topology", topology, RoleTopology, TrustedDealerTwoShareRoles.descriptor.component),
            "state": _slot("state", state, StateProtocol, FixedCountPrivatePrefix.descriptor.component),
            "kernels": _slot("kernels", kernels, KernelBackend, Cpu.descriptor.component),
        }
        super().__init__(profile=self.PROFILE, model=_model(model), components=components)

    @property
    def linear(self) -> FuseFssSourceDecoder:
        return self.components["linear"]

    @property
    def topology(self) -> TrustedDealerTwoShareRoles:
        return self.components["topology"]

    @property
    def state(self) -> FixedCountPrivatePrefix:
        return self.components["state"]

    @property
    def kernels(self) -> Cpu:
        return self.components["kernels"]


class PumaThreePartyCpu(_TypedPipeline):
    """Bounded Q18 graph with final-only fixed-count stable greedy outputs.

    Public execution choices may be supplied here or in ``linear``. Selection
    tiling retains complete stable argmax and is independent of lookup tiling.
    """
    PROFILE = "research.puma_three_party_cpu"
    SLOT_NAMES = ("linear", "topology", "state", "kernels")
    __slots__ = ()

    def __init__(self, model: ModelSource, *, linear: ProtocolMethod | None = None,
                  topology: RoleTopology = ThreePartyReplicatedRoles(),
                  state: ReplicatedPrivatePrefix = ReplicatedPrivatePrefix(),
                  kernels: KernelBackend = _DEFAULT_KERNELS,
                  weights: Literal["private", "public"] = "private",
                  range_policy: Literal["static", "checked"] = "static", max_abs_activation: int = 256,
                  lookup: Literal["per_token", "tiled", "trie"] = "per_token",
                  selection: Literal["expanded", "tiled"] = "expanded",
                  peer_transport: Literal["http", "streams"] = "http") -> None:
        selected = PumaThreePartyDecoder(weights=weights, range_policy=range_policy,
            max_abs_activation=max_abs_activation, lookup=lookup, selection=selection, peer_transport=peer_transport)
        if linear is not None and selected.params:
            raise ConfigurationError("PUMA execution choices belong in linear or profile keywords, not both")
        if linear is None:
            linear = selected
        super().__init__(profile=self.PROFILE, model=_model(model), components={
            "linear": _slot("linear", linear, ProtocolMethod, PumaThreePartyDecoder.descriptor.component),
            "topology": _slot("topology", topology, RoleTopology, ThreePartyReplicatedRoles.descriptor.component),
            "state": _slot("state", state, StateProtocol, ReplicatedPrivatePrefix.descriptor.component),
            "kernels": _slot("kernels", kernels, KernelBackend, "pllm/cpu"),
        })

    @property
    def linear(self) -> PumaThreePartyDecoder:
        return self.components["linear"]

    @property
    def topology(self) -> ThreePartyReplicatedRoles:
        return self.components["topology"]

    @property
    def state(self) -> ReplicatedPrivatePrefix:
        return self.components["state"]

    @property
    def kernels(self) -> Cpu:
        return self.components["kernels"]


class OpenWeightVerifiableCpu(_TypedPipeline):
    """Bounded experimental GKM composition; native admission gates execution.

    Source arithmetic, full client KV, fixed-length greedy selection and final
    request acceptance are mandatory. Publication is trusted client-owned setup.
    """

    PROFILE = "research.open_weight_verifiable_cpu"
    SLOT_NAMES = ("linear", "kernels", "verification", "topology", "state")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_GKM_LINEAR,
        kernels: KernelBackend = _DEFAULT_KERNELS,
        verification: VerificationScheme = _DEFAULT_GKM_VERIFICATION,
        topology: RoleTopology = _DEFAULT_GKM_ROLES,
        state: ClientLocalKv = _DEFAULT_FULL_KV,
    ) -> None:
        components = {
            "linear": _slot("linear", linear, ProtocolMethod,
                            OpenWeightVerifiableOutsourcing.descriptor.component),
            "kernels": _slot("kernels", kernels, KernelBackend, Cpu.descriptor.component),
            "verification": _slot("verification", verification, VerificationScheme,
                                  PublishedLinearVerify.descriptor.component),
            "topology": _slot("topology", topology, RoleTopology,
                              TwoOnlineDelegationRoles.descriptor.component),
            "state": _slot("state", state, ClientLocalKv, ClientLocalKv.descriptor.component),
        }
        if kernels.params != {"threads": 1}:
            raise ConfigurationError("GKM kernels require Cpu(threads=1)")
        if state.params:
            raise ConfigurationError("GKM state requires full client KV without retention or reuse")
        super().__init__(profile=self.PROFILE, model=_model(model), components=components)

    @property
    def linear(self) -> OpenWeightVerifiableOutsourcing:
        return self.components["linear"]

    @property
    def kernels(self) -> Cpu:
        return self.components["kernels"]

    @property
    def verification(self) -> PublishedLinearVerify:
        return self.components["verification"]

    @property
    def topology(self) -> TwoOnlineDelegationRoles:
        return self.components["topology"]

    @property
    def state(self) -> ClientLocalKv:
        return self.components["state"]


class VerifiedMaskedLinearCpu(_TypedPipeline):
    PROFILE = "research.verified_masked_linear_cpu"
    SLOT_NAMES = (
        "linear",
        "preparation",
        "inference",
        "kernels",
        "verification",
        "quantization",
        "topology",
        "cache", "placement", "inventory", "delivery", "boundary",
    )
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: ProtocolMethod = _DEFAULT_MASKED,
        preparation: PreparationProvider = _DEFAULT_PREPARATION,
        inference: InferenceRole = _DEFAULT_INFERENCE,
        kernels: KernelBackend = _DEFAULT_KERNELS,
        verification: VerificationScheme = _DEFAULT_FREIVALDS,
        quantization: QuantizationScheme | None = None,
        topology: RoleTopology | None = None,
        cache: ClientPrefixReuse | None = None,
        placement: ClientPlacement | None = None,
        inventory: PreparedInventory | None = None,
        delivery: ClientBundleTransport | None = None,
        boundary: OutputHeadAtInference | None = None,
    ) -> None:
        if quantization is not None:
            _slot(
                "quantization",
                quantization,
                QuantizationScheme,
                SymmetricPerRow.descriptor.component,
            )
        baseline = MaskedLinearCpu(model, linear=linear, preparation=preparation, inference=inference,
            kernels=kernels, quantization=quantization, cache=cache,
            placement=placement, inventory=inventory, delivery=delivery, boundary=boundary)
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                **baseline.components,
                **({"topology": _slot("topology", topology, RoleTopology,
                    PreparedProviderRoles.descriptor.component)} if topology is not None else {}),
                "verification": _slot(
                    "verification", verification, VerificationScheme, "pllm/freivalds-verify/v1"
                ),
            },
        )

    @property
    def linear(self) -> ProtocolMethod:
        return self.components["linear"]

    @property
    def preparation(self) -> PreparationProvider:
        return self.components["preparation"]

    @property
    def inference(self) -> InferenceRole:
        return self.components["inference"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]

    @property
    def verification(self) -> FreivaldsVerify:
        return self.components["verification"]

    @property
    def quantization(self) -> SymmetricPerRow | None:
        return self.components.get("quantization")

    @property
    def topology(self) -> PreparedProviderRoles | None:
        return self.components.get("topology")

    @property
    def cache(self) -> ClientPrefixReuse | None:
        return self.components.get("cache")

    @property
    def placement(self) -> ClientPlacement | None:
        return self.components.get("placement")

    @property
    def inventory(self) -> PreparedInventory | None:
        return self.components.get("inventory")

    @property
    def delivery(self) -> ClientBundleTransport | None:
        return self.components.get("delivery")

    @property
    def boundary(self) -> OutputHeadAtInference | None:
        return self.components.get("boundary")


class ProprietaryGuarded(_TypedPipeline):
    PROFILE = "runtime.proprietary_guarded"
    SLOT_NAMES = ("linear", "inference", "kernels")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: GuardedLinear = _DEFAULT_GUARDED,
        inference: InferenceRole = _DEFAULT_INFERENCE,
        kernels: KernelBackend = _DEFAULT_KERNELS,
    ) -> None:
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot("linear", linear, ProtocolMethod, "pllm/guarded-linear/v1"),
                "inference": _slot("inference", inference, InferenceRole, "pllm/inference"),
                "kernels": _slot("kernels", kernels, KernelBackend, "pllm/cpu"),
            },
        )

    @property
    def linear(self) -> GuardedLinear:
        return self.components["linear"]

    @property
    def inference(self) -> InferenceRole:
        return self.components["inference"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]


class ProprietaryBlinded(_TypedPipeline):
    PROFILE = "runtime.proprietary_blinded"
    SLOT_NAMES = ("linear", "inference", "kernels")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: BlindedLinear = _DEFAULT_BLINDED,
        inference: InferenceRole = _DEFAULT_INFERENCE,
        kernels: KernelBackend = _DEFAULT_KERNELS,
    ) -> None:
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot("linear", linear, ProtocolMethod, "pllm/blinded-linear/v1"),
                "inference": _slot("inference", inference, InferenceRole, "pllm/inference"),
                "kernels": _slot("kernels", kernels, KernelBackend, "pllm/cpu"),
            },
        )

    @property
    def linear(self) -> BlindedLinear:
        return self.components["linear"]

    @property
    def inference(self) -> InferenceRole:
        return self.components["inference"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]


class DirectFHEProfile(_TypedPipeline):
    PROFILE = "runtime.direct_fhe"
    SLOT_NAMES = ("linear", "inference", "kernels")
    __slots__ = ()

    def __init__(
        self,
        model: ModelSource,
        *,
        linear: DirectFHEMethod = _DEFAULT_DIRECT,
        inference: InferenceRole = _DEFAULT_INFERENCE,
        kernels: KernelBackend = _DEFAULT_KERNELS,
    ) -> None:
        super().__init__(
            profile=self.PROFILE,
            model=_model(model),
            components={
                "linear": _slot("linear", linear, ProtocolMethod, "pllm/direct-fhe"),
                "inference": _slot("inference", inference, InferenceRole, "pllm/inference"),
                "kernels": _slot("kernels", kernels, KernelBackend, "pllm/cpu"),
            },
        )

    @property
    def linear(self) -> DirectFHEMethod:
        return self.components["linear"]

    @property
    def inference(self) -> InferenceRole:
        return self.components["inference"]

    @property
    def kernels(self) -> KernelBackend:
        return self.components["kernels"]


@dataclass(frozen=True, slots=True)
class ForwardRuntimeComposition:
    """Forward-only arithmetic contract; no decoder integer options."""

    runtime_kind: str = "client_only_source_f32"
    numeric_profile: str = SourceFloat32.NUMERIC_PROFILE
    threads: int = 1


def resolve_forward_runtime_composition(pipeline: Pipeline) -> ForwardRuntimeComposition:
    if not isinstance(pipeline, Pipeline):
        raise ConfigurationError("forward pipeline must be a Pipeline")
    expected = {
        "numeric": SourceFloat32.descriptor.component,
        "linear": CleartextLinear.descriptor.component,
        "kernels": Cpu.descriptor.component,
        "topology": ClientOnlyRoles.descriptor.component,
    }
    if {name: value.component for name, value in pipeline.components.items()} != expected:
        raise ConfigurationError("forward requires SourceFloat32, CPU, cleartext linear and client-only topology only")
    if any(pipeline.components[name].params for name in ("numeric", "linear", "topology")):
        raise ConfigurationError("forward numeric, linear and topology params must be empty")
    params = pipeline.components["kernels"].params
    if set(params) != {"threads"}:
        raise ConfigurationError("forward CPU requires exactly threads")
    kernels = Cpu.from_params(params)
    if kernels.params != params:
        raise ConfigurationError("forward CPU params are not canonical")
    if params["threads"] > (1 << 64) - 1:
        raise ConfigurationError("forward CPU threads exceeds uint64")
    return ForwardRuntimeComposition(threads=params["threads"])


def resolve_decoder_runtime_composition(pipeline: Pipeline) -> RuntimeComposition | None:
    if any(value.component == SourceFloat32.descriptor.component
           for value in pipeline.components.values()):
        raise ConfigurationError("SourceFloat32 is forward-only, not a decoder numeric mode")
    composition = _resolve_gkm_composition(pipeline)
    if composition is not None:
        return composition
    policy = _fss_components_policy(pipeline.model.kind, pipeline.components)
    if policy is not None and policy.selected:
        return resolve_runtime_composition(pipeline)
    if "numeric" in pipeline.components:
        raise ConfigurationError("SourceFloat32 is forward-only, not a decoder numeric mode")
    return resolve_runtime_composition(pipeline)


@dataclass(frozen=True, slots=True)
class RuntimeComposition:
    privacy_mode: str
    proprietary_protocol: str
    requires_preparation: bool
    correlation_mode: str
    client_runtime: str
    privacy_protocol: str | None
    guard_max_rows_per_request: int = 4096
    guard_max_rows_per_owner_stage: int = 16_384
    guard_max_requests_per_minute: int = 4096
    output_dither_bound: int = 0
    verification_component: str | None = None
    verification_target_failure_bits: int = 0
    weight_bits: int = 8
    activation_bits: int = 8
    public_equalization_digest: str | None = None
    prefix_cache_bytes: int = 0
    prefix_cache_bound_tokens: int | None = None
    remote_output_head: bool = False
    private_boundary: bool = False
    client_prefix_layers: int = 0
    client_linear_roles: tuple[str, ...] = ()
    client_linear_layer_roles: tuple[tuple[int, str], ...] = ()
    coded_reference_seed: str | None = None
    inventory_policy: str = "prewarm"
    prepared_inventory_rows: int = 64
    background_inventory_refill: bool = True
    inventory_refill: str | None = None
    preparation_decode_epoch_tokens: int | None = None
    preparation_decode_epoch_schedule: tuple[int, ...] | None = None
    decode: bool = False
    decode_max_bytes: int = 128 << 20
    inflight: bool = False
    inflight_max_requests: int = 8
    inflight_max_bytes: int = 64 << 20
    bundle_compression: str = "none"
    provider_artifact_cache_bytes: int = 0
    causal_reduction: str | None = None
    attention_softmax: str | None = None
    embedding_lookup: str | None = None
    gated_rescale: str | None = None
    prepared_output_encoding: str = "raw"
    preparation_storage: str = "resident"
    preparation_kernel: str = "native"
    preparation_min_rows: int = 64
    nonlinear_layout: str | None = None
    nonlinear_dispatch: str = "serial"
    runtime_kind: str | None = None
    numeric_profile: str | None = None
    local_numeric_profile: str | None = None
    sharing: str | None = None
    generation_policy: str | None = None
    verification_window: str | None = None
    setup_owner: str | None = None
    delegation_capacity: str = "capsule"


def _borrowed_component_records(components):
    """Small record views; never serialize/thaw caller-owned parameter maps."""
    from pllm.configuration import ComponentRef
    if not isinstance(components, Mapping):
        return None
    records = {}
    for name, value in components.items():
        if isinstance(value, ComponentRef):
            identity, params = value.component, value.params
        elif isinstance(value, Mapping) and set(value) == {"component", "params"}:
            identity, params = value["component"], value["params"]
        else:
            return None
        if type(name) is not str or type(identity) is not str or not isinstance(params, Mapping):
            return None
        records[name] = {"component": identity, "params": params}
    return records


def _closed_component_records_match(records, expected):
    if records is None or set(records) != set(expected):
        return False
    for name, declaration in expected.items():
        canonical = declaration.to_spec()
        actual = records[name]
        params = actual["params"]
        if actual["component"] != canonical["component"] or set(params) != set(canonical["params"]):
            return False
        if any(type(params[key]) is not type(value) or params[key] != value
               for key, value in canonical["params"].items()):
            return False
    return True


@dataclass(frozen=True)
class _FssPolicy:
    selected: bool
    numeric_profile: str
    capacity: str
    online_schedule: str
    material_delivery: str


def _fss_components_policy(model_kind, components):
    """Recognize exact legacy four or native selected twenty, not admission."""
    if not isinstance(components, Mapping) or len(components) not in {4, 20}:
        return None
    records = _borrowed_component_records(components)
    if records is None:
        return None
    if len(records) == 4:
        try:
            linear = FuseFssSourceDecoder.from_params(records["linear"]["params"])
            kernels = Cpu.from_params(records["kernels"]["params"])
        except (KeyError, TypeError, ValueError):
            return None
        expected = {"linear": linear, "kernels": kernels,
                    "topology": TrustedDealerTwoShareRoles(), "state": FixedCountPrivatePrefix()}
        if not _closed_component_records_match(records, expected):
            return None
        params = linear.params
        return _FssPolicy(False, params["numeric_profile"], params.get("capacity", "capsule"),
                          params.get("online_schedule", "serial"), params.get("material_delivery", "single"))
    if len(records) != 20 or type(model_kind) is not str or model_kind not in {"huggingface", "safetensors"}:
        return None
    from pllm.nonlinear import (FSSSignedFloorRescale, FSSSigned38InputSiLU,
        FSSSumSquaresTableRMSNorm, FSSProductFloorRotary, FSSSourceTableSoftmax)
    from pllm.numeric import Ring50Q12Edges
    from pllm.preparation import TrustedDealerOneUseFSSMaterial
    from pllm.protocols import (FSSPublicTableLookup, FSSPublicDot, FSSPrivateDot,
        FSSSecretMultiply, FSSAdd, FSSArgmax, FSSAuthenticatedRoleTransport)
    from pllm.schedulers import FSSOnlineSchedule
    from pllm.sources import FSSSourceBinding
    revision = "fusefss.dense-rope-ring50-q12.v1"
    expected = dict(embedding=FSSPublicTableLookup(), linear=FSSPublicDot(),
        rescale=FSSSignedFloorRescale(), activation=FSSSigned38InputSiLU(),
        normalization=FSSSumSquaresTableRMSNorm(), rotary=FSSProductFloorRotary(),
        private_dot=FSSPrivateDot(), softmax=FSSSourceTableSoftmax(),
        gated_multiply=FSSSecretMultiply(), residual=FSSAdd(),
        head=FSSPublicDot(capacity="full-vocabulary"), selection=FSSArgmax(),
        material=TrustedDealerOneUseFSSMaterial(material_delivery="single"),
        source=FSSSourceBinding(capacity="decoder"),
        numeric=Ring50Q12Edges(revision=revision, ranges="source-derived"),
        schedule=FSSOnlineSchedule(online_schedule="serial"),
        transport=FSSAuthenticatedRoleTransport(), topology=TrustedDealerTwoShareRoles(),
        state=FixedCountPrivatePrefix(), kernels=Cpu())
    if not _closed_component_records_match(records, expected):
        return None
    return _FssPolicy(True, revision, "decoder", "serial", "single")


def _fss_policy(pipeline):
    return _fss_components_policy(pipeline.model.kind, pipeline.components)


def _matches_gkm_components(
    model_kind: str, components: Mapping[str, Mapping[str, object]],
) -> bool:
    """Recognize complete canonical declarations, not native execution admission."""
    if not isinstance(components, Mapping) or len(components) not in {5, 9, 17}:
        return False
    components = _borrowed_component_records(components)
    if components is None:
        return False
    linear = components.get("linear")
    if linear is None:
        return False
    params = linear["params"]
    capacity = params.get("capacity", "capsule")
    sharing = params.get("sharing")
    execution = params.get("execution")
    if (type(capacity) is not str or type(sharing) is not str
            or capacity not in {"capsule", "decoder"} or sharing not in {"full", "seeded"}):
        return False
    if execution is not None and (
            type(execution) is not str
            or execution not in ("source_stage_batch_v1", "source_stage_batch_packed_v1")
            or execution == "source_stage_batch_packed_v1" and sharing != "seeded"):
        return False
    expected = {
        "linear": OpenWeightVerifiableOutsourcing(
            capacity=capacity, sharing=sharing, execution=execution),
        "kernels": _DEFAULT_KERNELS,
        "verification": _DEFAULT_GKM_VERIFICATION,
        "topology": _DEFAULT_GKM_ROLES,
        "state": _DEFAULT_FULL_KV,
    }
    if len(components) in {9, 17}:
        from pllm.numeric import Q11I16Ring64Boundary
        from pllm.protocols import TwoShareInput, VerifiedPublicF32Lookup

        expected.update(input=TwoShareInput(), lookup=VerifiedPublicF32Lookup(),
                        numeric=Q11I16Ring64Boundary())
    if len(components) == 9:
        from pllm.protocols import ClientF32DecoderRegions

        expected["regions"] = ClientF32DecoderRegions()
    elif len(components) == 17:
        if (type(model_kind) is not str or model_kind not in {"huggingface", "safetensors"}
                or capacity != "decoder" or sharing != "full" or execution is not None):
            return False
        from pllm.nonlinear import F32Activation
        from pllm.operators import (
            F32Add, F32AddBias, F32CausalAttention, F32Multiply, F32RmsNorm,
            F32Rotary, FullVocabularyHead, GreedySelection,
        )

        expected.update(
            rmsnorm=F32RmsNorm(), rotary=F32Rotary(), attention=F32CausalAttention(),
            activation=F32Activation(), multiply=F32Multiply(), bias=F32AddBias(),
            add=F32Add(), head=FullVocabularyHead(rows="last-prefill-and-each-decode"),
            selection=GreedySelection(logits="complete"),
        )
    # These bounded parameter maps contain only scalars. Type checks prevent
    # Python equality from accepting CPU threads=True or threads=1.0 as int 1.
    return _closed_component_records_match(components, expected)


def _resolve_gkm_composition(pipeline: Pipeline) -> RuntimeComposition | None:
    """Describe the exact bounded contract; native capability still gates execution."""
    components = _borrowed_component_records(pipeline.components)
    if components is None:
        return None
    if not _matches_gkm_components(pipeline.model.kind, components):
        return None
    params = components["linear"]["params"]
    capacity = params.get("capacity", "capsule")
    sharing = params["sharing"]
    return RuntimeComposition(
        privacy_mode="gkm_public",
        proprietary_protocol="none",
        requires_preparation=False,
        correlation_mode="none",
        client_runtime="compiled_gkm_v1",
        privacy_protocol="gkm_i16_q11_ring64",
        verification_component=PublishedLinearVerify.descriptor.component,
        weight_bits=16,
        # Ring storage width; the source Q11 input bound remains 2**31.
        activation_bits=64,
        inventory_policy="none",
        prepared_inventory_rows=0,
        background_inventory_refill=False,
        runtime_kind="gkm",
        numeric_profile=OpenWeightVerifiableOutsourcing.NUMERIC_PROFILE,
        local_numeric_profile=OpenWeightVerifiableOutsourcing.LOCAL_NUMERIC_PROFILE,
        sharing=sharing,
        generation_policy="fixed_length_greedy",
        verification_window="request_end",
        setup_owner="client",
        delegation_capacity=capacity,
    )


def resolve_runtime_composition(pipeline: Pipeline) -> RuntimeComposition | None:
    if any(value.component == SourceFloat32.descriptor.component for value in pipeline.components.values()):
        return None
    composition = _resolve_gkm_composition(pipeline)
    if composition is not None:
        return composition
    fss = _fss_policy(pipeline)
    if fss is not None:
        return RuntimeComposition(
            privacy_mode="fss_public", proprietary_protocol="none", requires_preparation=True,
            correlation_mode="trusted_dealer", client_runtime="compiled_fss_v1",
            privacy_protocol="fss_ring50_q12", weight_bits=FuseFssSourceDecoder.RING_BITS,
            activation_bits=FuseFssSourceDecoder.RING_BITS,
            inventory_policy="none", prepared_inventory_rows=0, background_inventory_refill=False,
            runtime_kind="fss", numeric_profile=fss.numeric_profile,
            sharing="additive_two_share", generation_policy="fixed_length_greedy", setup_owner="dealer",
            delegation_capacity=fss.capacity if fss.selected else "capsule")
    if "numeric" in pipeline.components:
        return None
    identities = {name: component.component for name, component in pipeline.components.items()}
    if set(identities.values()) & {
            FuseFssSourceDecoder.descriptor.component, TrustedDealerTwoShareRoles.descriptor.component,
            FixedCountPrivatePrefix.descriptor.component}:
        # Pure configuration recognition, never a substitute for resolve_experiment
        # or complete native source/model/dealer/channel/range admission.
        return None
    if set(identities.values()) & {PumaThreePartyDecoder.descriptor.component,
                                   ThreePartyReplicatedRoles.descriptor.component, ReplicatedPrivatePrefix.descriptor.component}:
        try:
            linear = PumaThreePartyDecoder.from_params(pipeline.components["linear"].params)
        except (KeyError, ValueError):
            return None
        if pipeline.components != PumaThreePartyCpu(pipeline.model, linear=linear).components:
            return None
        return RuntimeComposition(
            privacy_mode="replicated_public", proprietary_protocol="none", requires_preparation=False,
            correlation_mode="none", client_runtime="compiled_replicated_v1", privacy_protocol="replicated_q18",
            weight_bits=64, activation_bits=64, inventory_policy="none", prepared_inventory_rows=0,
            background_inventory_refill=False, runtime_kind="replicated",
            numeric_profile=(PumaThreePartyDecoder.CHECKED_NUMERIC_PROFILE
                if linear.params.get("range_policy") == "checked" else PumaThreePartyDecoder.PUBLIC_NUMERIC_PROFILE
                if linear.params.get("weights") == "public" else PumaThreePartyDecoder.NUMERIC_PROFILE), sharing="replicated",
            generation_policy="fixed_length_greedy", setup_owner="client",
        )
    if set(identities.values()) & {
        OpenWeightVerifiableOutsourcing.descriptor.component,
        PublishedLinearVerify.descriptor.component,
        TwoOnlineDelegationRoles.descriptor.component,
    }:
        return _resolve_gkm_composition(pipeline)
    private_boundary = identities.get("boundary") == PrivateLookupAndFullHead.descriptor.component
    if private_boundary:
        try:
            PrivateLookupAndFullHead.from_params(pipeline.components["boundary"].params)
        except ValueError:
            return None
        quantization = pipeline.components.get("quantization")
        inventory = pipeline.components.get("inventory")
        if (identities.get("topology") != PreparedBoundaryRoles.descriptor.component
                or identities.get("linear") != "pllm/masked-linear"
                or identities.get("preparation") != "pllm/model-aware-corrections"
                or identities.get("inference") != "pllm/inference"
                or identities.get("kernels") != "pllm/cpu"
                or pipeline.components["topology"].params
                or {"verification", "nonlinear", "scheduler", "state", "cache", "public_prefix", "placement"} & identities.keys()
                or quantization is not None and (
                    quantization.component != SymmetricPerRow.descriptor.component
                    or quantization.params.get("weight_bits") != 8
                    or quantization.params.get("activation_bits") != 8)
                or inventory is not None and {"decode_epoch_tokens", "decode_epoch_schedule"} & inventory.params.keys()):
            return None
    inventory = pipeline.components.get("inventory")
    cache = pipeline.components.get("cache")
    epochs = inventory is not None and bool({"decode_epoch_tokens", "decode_epoch_schedule"} & inventory.params.keys())
    inflight = cache is not None and cache.params.get("inflight") is True
    decode = cache is not None and bool({"decode", "decode_max_bytes"} & cache.params.keys())
    if epochs or inflight or decode:
        quantization = pipeline.components.get("quantization")
        if (identities.get("linear") != "pllm/masked-linear"
                or identities.get("preparation") != "pllm/model-aware-corrections"
                or quantization is None or quantization.component != SymmetricPerRow.descriptor.component
                or quantization.params.get("causal_reduction") != "prefix_f32"
                or {"verification", "state", "nonlinear", "scheduler", "public_prefix"} & identities.keys()
                or epochs and cache is None):
            return None
    if decode and (
            cache.params.get("decode") is not True or cache.params.get("generated_prefixes") is not True
            or inflight or identities.get("kernels") != "pllm/cpu"
            or inventory is None or inventory.params.get("decode_epoch_tokens") != 1
            or "decode_epoch_schedule" in inventory.params):
        return None
    scheduler = pipeline.components.get("scheduler")
    if scheduler is not None:
        if (scheduler.component != MlpPrefillTiling.descriptor.component
                or identities.get("linear") not in {"pllm/masked-linear", "pllm/cleartext-linear"}
                or identities.get("kernels") != "pllm/cpu"
                or {"verification", "nonlinear", "state"} & identities.keys()):
            return None
        try:
            MlpPrefillTiling.from_params(scheduler.params)
        except (ConfigurationError, TypeError, ValueError):
            return None
        del identities["scheduler"]
    state = pipeline.components.get("state")
    if state is not None:
        if (state.component != ClientLocalKv.descriptor.component
                or identities.get("linear") not in {"pllm/masked-linear", "pllm/cleartext-linear"}
                or {"cache", "public_prefix", "verification", "nonlinear"} & identities.keys()
                or pipeline.components.get("quantization") is not None
                and pipeline.components["quantization"].params.get("causal_reduction") is not None):
            return None
        try:
            ClientLocalKv.from_params(state.params)
        except (ConfigurationError, TypeError, ValueError):
            return None
        if ("interleaved_ckks" in state.params and
                (identities.get("linear") != "pllm/masked-linear" or "boundary" in pipeline.components)):
            return None
        del identities["state"]
    nonlinear = pipeline.components.get("nonlinear")
    nonlinear_layout = None
    nonlinear_dispatch = "serial"
    if nonlinear is not None:
        if (nonlinear.component != MaskedWireGatedMultiplyQ12.descriptor.component
            or identities.get("linear") != "pllm/two-online-offset-linear/v1"
            or identities.get("kernels") != "pllm/cpu" or "cache" in identities):
            return None
        try:
            parameters = MaskedWireGatedMultiplyQ12(**nonlinear.params).get_params()
            nonlinear_layout = parameters["layout"]
            nonlinear_dispatch = parameters["dispatch"]
        except (ValueError, TypeError):
            return None
        del identities["nonlinear"]
    for slot, cls in (("tokenizer", IndexedTokenizer), ("public_prefix", PublicPrefixCapsule)):
        component = pipeline.components.get(slot)
        if component is None:
            continue
        if (component.component != cls.descriptor.component
            or identities.get("linear") != "pllm/masked-linear" or "verification" in identities):
            return None
        try:
            cls(**component.params)
        except (ValueError, TypeError):
            return None
        if slot == "public_prefix" and (
            "cache" not in pipeline.components or "quantization" not in pipeline.components
            or pipeline.components["quantization"].params.get("causal_reduction") != "prefix_f32"):
            return None
        del identities[slot]
    transport_options: dict[str, Any] = {}
    preparation = pipeline.components.get("preparation")
    if preparation is not None:
        if preparation.params and not (
            preparation.component == ModelAwareCorrections.descriptor.component
            and identities.get("kernels") == "pllm/cpu"
            and "verification" not in identities
            and identities.get("linear") == "pllm/masked-linear"
        ):
            return None
        if preparation.component == ModelAwareCorrections.descriptor.component:
            try:
                ModelAwareCorrections(**preparation.params)
            except (ValueError, TypeError):
                return None
        transport_options["preparation_storage"] = preparation.params.get("storage", "resident")
        transport_options["preparation_kernel"] = preparation.params.get("kernel", "native")
        transport_options["preparation_min_rows"] = preparation.params.get("min_rows", 64)
    linear = pipeline.components.get("linear")
    if linear is not None and linear.component == "pllm/masked-linear":
        if (set(linear.params) - {"output_encoding", "prefill_chunk_rows", "request_encoding", "prefill_pruning"}
            or type(linear.params.get("prefill_pruning", "none")) is not str
            or linear.params.get("prefill_pruning", "none") not in {"none", "terminal"}
            or type(linear.params.get("request_encoding", "raw")) is not str
            or linear.params.get("request_encoding", "raw") not in {"raw", "compact", "stage_packed"}
            or (linear.params.get("request_encoding") == "stage_packed"
                and linear.params.get("output_encoding") != "row_residues")
            or type(linear.params.get("output_encoding", "raw")) is not str
            or linear.params.get("output_encoding", "raw") not in {"raw", "row_residues"}
            or type(linear.params.get("prefill_chunk_rows", 0)) is not int
            or linear.params.get("prefill_chunk_rows", 0) not in {0, 4, 8, 16, 32}):
            return None
        transport_options["prepared_output_encoding"] = linear.params.get("output_encoding", "raw")
    inventory = pipeline.components.get("inventory")
    delivery = pipeline.components.get("delivery")
    if inventory is not None:
        try:
            PreparedInventory(**inventory.params)
            if "decode_epoch_schedule" in inventory.params:
                from pllm.preparation import validate_decode_epoch_schedule
                validate_decode_epoch_schedule(inventory.params["decode_epoch_schedule"])
        except (ConfigurationError, TypeError, ValueError):
            return None
        if (
            inventory.component != PreparedInventory.descriptor.component
            or not {"policy", "rows"} <= set(inventory.params)
            or set(inventory.params) - {"policy", "rows", "refill", "stage_window", "stage_window_bytes", "allocation", "decode_epoch_tokens", "decode_epoch_schedule"}
            or ("decode_epoch_tokens" in inventory.params and (type(inventory.params["decode_epoch_tokens"]) is not int
                or not 1 <= inventory.params["decode_epoch_tokens"] <= 64
                or inventory.params.get("allocation") != "demand"))
            or ("allocation" in inventory.params and (
                inventory.params["allocation"] != "demand" or inventory.params.get("policy") != "request-sized"
                or inventory.params.get("rows") != 1 or inventory.params.get("refill") != "on-demand"))
            or type(inventory.params.get("stage_window", 1)) is not int
            or not 1 <= inventory.params.get("stage_window", 1) <= 4
            or type(inventory.params.get("stage_window_bytes", 16 << 20)) is not int
            or not 1 << 20 <= inventory.params.get("stage_window_bytes", 16 << 20) <= 64 << 20
            or (inventory.params.get("stage_window", 1) == 1 and "stage_window_bytes" in inventory.params)
            or inventory.params.get("refill", "idle") not in {"idle", "on-demand"}
            or inventory.params["policy"] not in {"prewarm", "request-sized"}
            or type(inventory.params["rows"]) is not int
            or not 1 <= inventory.params["rows"] <= 4096
            or identities.get("linear") != "pllm/masked-linear"
        ):
            return None
        transport_options.update(
            inventory_policy=inventory.params["policy"],
            prepared_inventory_rows=inventory.params["rows"],
            background_inventory_refill=inventory.params.get("refill", "idle") == "idle",
            inventory_refill=inventory.params.get("refill"),
            preparation_decode_epoch_tokens=inventory.params.get("decode_epoch_tokens"),
            preparation_decode_epoch_schedule=(tuple(inventory.params["decode_epoch_schedule"])
                if "decode_epoch_schedule" in inventory.params else None),
        )
        del identities["inventory"]
    if delivery is not None:
        if (
            delivery.component != ClientBundleTransport.descriptor.component
            or "encoding" not in delivery.params
            or set(delivery.params) - {"encoding", "compression", "batch_objects", "storage", "provider_cache_bytes"}
            or ("provider_cache_bytes" in delivery.params and (
                delivery.params["encoding"] != "artifacts" or delivery.params.get("compression") != "zlib"
                or type(delivery.params["provider_cache_bytes"]) is not int
                or not 1 << 20 <= delivery.params["provider_cache_bytes"] <= 2 << 30))
            or ("storage" in delivery.params and (
                delivery.params["storage"] != "paged" or delivery.params["encoding"] != "artifacts"
                or "placement" in identities and identities.get("kernels") == "pllm/apple-metal-int8/v1"))
            or delivery.params["encoding"] not in {"none", "zlib", "artifacts"}
            or ("compression" in delivery.params and (
                delivery.params["encoding"] != "artifacts" or delivery.params["compression"] != "zlib"))
            or ("batch_objects" in delivery.params and (
                delivery.params["encoding"] != "artifacts"
                or type(delivery.params["batch_objects"]) is not int
                or not 1 <= delivery.params["batch_objects"] <= 64))
            or identities.get("linear") not in {"pllm/masked-linear", "pllm/two-online-offset-linear/v1"}
        ):
            return None
        transport_options["bundle_compression"] = (
            "artifacts-zlib" if "compression" in delivery.params else delivery.params["encoding"]
        )
        transport_options["provider_artifact_cache_bytes"] = delivery.params.get("provider_cache_bytes", 0)
        del identities["delivery"]
    cache = pipeline.components.get("cache")
    cache_options: dict[str, Any] = {}
    if cache is not None:
        try:
            canonical_cache = ClientPrefixReuse.from_params(cache.params)
        except (ConfigurationError, TypeError, ValueError):
            return None
        if (
            cache.component != ClientPrefixReuse.descriptor.component
            or canonical_cache.params != cache.params
            or ("generated_prefixes" in cache.params and cache.params["generated_prefixes"] is not True)
            or (cache.params.get("generated_prefixes") and (
                pipeline.components.get("quantization") is None or
                pipeline.components["quantization"].params.get("causal_reduction") != "prefix_f32"))
            or type(cache.params["max_bytes"]) is not int
            or not 1 <= cache.params["max_bytes"] >> 20 <= 256
            or cache.params["max_bytes"] % (1 << 20)
            or type(cache.params["fixed_input_tokens"]) is not int
            or not 2 <= cache.params["fixed_input_tokens"] <= 4096
            or identities.get("linear") not in {"pllm/masked-linear", "pllm/two-online-offset-linear/v1"}
        ):
            return None
        cache_options = {
            "prefix_cache_bytes": cache.params["max_bytes"],
            "prefix_cache_bound_tokens": cache.params["fixed_input_tokens"],
            "decode": cache.params.get("decode", False),
            "decode_max_bytes": cache.params.get("decode_max_bytes", 128 << 20),
            "inflight": cache.params.get("inflight", False),
            "inflight_max_requests": cache.params.get("inflight_max_requests", 8),
            "inflight_max_bytes": cache.params.get("inflight_max_bytes", 64 << 20),
        }
        del identities["cache"]
    boundary = pipeline.components.get("boundary")
    if boundary is not None:
        if (
            boundary.component not in {OutputHeadAtInference.descriptor.component,
                                       PrivateLookupAndFullHead.descriptor.component}
            or (boundary.params and not private_boundary)
            or identities.get("linear") != "pllm/masked-linear"
        ):
            return None
        del identities["boundary"]
    placement = pipeline.components.get("placement")
    placement_options: dict[str, Any] = {}
    if placement is not None:
        prefix_valid = (
            placement.component == ClientPrefixLayers.descriptor.component
            and set(placement.params) == {"layers"}
            and type(placement.params["layers"]) is int
            and 1 <= placement.params["layers"] <= 8
        )
        roles = placement.params.get("roles")
        roles_valid = False
        if placement.component == ClientLinearRoles.descriptor.component:
            try:
                canonical = ClientLinearRoles(**dict(placement.params))
                roles_valid = canonical.params == placement.params
            except (TypeError, ValueError):
                pass
        if (
            not (prefix_valid or roles_valid)
            or identities.get("linear") != "pllm/masked-linear"
        ):
            return None
        placement_options = (
            {"client_prefix_layers": placement.params["layers"]}
            if prefix_valid
            else {"client_linear_roles": tuple(roles), "client_prefix_layers": placement.params.get("prefix_layers", 0),
                   "client_linear_layer_roles": tuple(tuple(pair) for pair in placement.params.get("layer_roles", ()))}
        )
        coded_seed = placement.params.get("coded_reference_seed")
        if coded_seed is not None:
            if {"boundary", "cache", "state", "verification", "nonlinear", "delivery"} & pipeline.components.keys():
                return None
            coded_quantization = pipeline.components.get("quantization")
            if coded_quantization is not None and (
                coded_quantization.component != SymmetricPerRow.descriptor.component
                or dict(coded_quantization.params) != {"weight_bits": 8, "activation_bits": 8}
            ):
                return None
            placement_options["coded_reference_seed"] = coded_seed
        del identities["placement"]
    quantization = pipeline.components.get("quantization")
    equalization_digest = None
    if quantization is not None:
        if quantization.component == PublicPerChannelEqualized.descriptor.component:
            if (
                set(quantization.params) != {"profile_digest"}
                or type(quantization.params["profile_digest"]) is not str
                or len(quantization.params["profile_digest"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in quantization.params["profile_digest"]
                )
                or identities.get("linear") not in {"pllm/masked-linear", "pllm/cleartext-linear"}
                or "verification" in identities
            ):
                return None
            equalization_digest = quantization.params["profile_digest"]
        elif (
            quantization.component != SymmetricPerRow.descriptor.component
            or set(quantization.params) not in ({"weight_bits", "activation_bits"},
                {"weight_bits", "activation_bits", "causal_reduction"},
                {"weight_bits", "activation_bits", "attention_softmax"},
                {"weight_bits", "activation_bits", "embedding_lookup"},
                {"weight_bits", "activation_bits", "gated_rescale"})
            or ("causal_reduction" in quantization.params
                and quantization.params["causal_reduction"] != "prefix_f32")
            or any(
                type(value) is not int or value not in {4, 8}
                for value in (quantization.params["weight_bits"], quantization.params["activation_bits"])
            )
            or identities.get("linear")
            not in {
                "pllm/masked-linear",
                "pllm/cleartext-linear",
                "pllm/two-online-offset-linear/v1",
            }
        ):
            return None
        if "attention_softmax" in quantization.params and (
            quantization.params["attention_softmax"] not in _ATTENTION_SOFTMAX
            or identities.get("linear") not in {"pllm/masked-linear", "pllm/cleartext-linear"}
            or {"boundary", "verification", "state", "nonlinear"} & pipeline.components.keys()
            or (quantization.params["attention_softmax"] in _ENCRYPTED_ATTENTION_SOFTMAX
                and ("cache" in pipeline.components or identities.get("linear") != "pllm/masked-linear"))
        ):
            return None
        if "embedding_lookup" in quantization.params and (
            quantization.params["embedding_lookup"] != "bfv_pack_lwes"
            or quantization.params["weight_bits"] != 8
            or identities.get("linear") != "pllm/masked-linear"
            or {"boundary", "cache", "state", "verification", "nonlinear"} & pipeline.components.keys()
        ):
            return None
        if "gated_rescale" in quantization.params and (
            quantization.params["gated_rescale"] != "shared_q24_to_q12"
            or (quantization.params["weight_bits"], quantization.params["activation_bits"]) != (8, 8)
            or identities.get("linear") != "pllm/masked-linear"
            or {"boundary", "cache", "state", "verification", "nonlinear", "delivery", "placement"}
            & pipeline.components.keys()
        ):
            return None
        del identities["quantization"]
    bits = (
        {
            "weight_bits": quantization.params["weight_bits"],
            "activation_bits": quantization.params["activation_bits"],
            "causal_reduction": quantization.params.get("causal_reduction"),
            "attention_softmax": quantization.params.get("attention_softmax"),
            "embedding_lookup": quantization.params.get("embedding_lookup"),
            "gated_rescale": quantization.params.get("gated_rescale"),
        }
        if quantization is not None and equalization_digest is None
        else {}
    )
    kernels = pipeline.components.get("kernels")
    kernels_valid = kernels is not None and set(kernels.params) == {"threads"}
    metal_valid = (
        kernels is not None
        and kernels.component == AppleMetal.descriptor.component
        and set(kernels.params) == {"min_rows"}
        and type(kernels.params["min_rows"]) is int
        and 2 <= kernels.params["min_rows"] <= 256
    )
    kernel_id = identities.get("kernels")
    public_kernel_valid = (kernel_id == "pllm/cpu" and kernels_valid) or metal_valid
    topology = pipeline.components.get("topology")
    if (
        identities
        == {
            "linear": "pllm/cleartext-linear",
            "kernels": identities.get("kernels"),
            "topology": "pllm/client-only/v1",
        }
        and public_kernel_valid
        and all(not pipeline.components[slot].params for slot in ("linear", "topology"))
    ):
        return RuntimeComposition(
            "client_only",
            "none",
            False,
            "none",
            "compiled_client_local_v1",
            f"local_clear_w{bits.get('weight_bits', 8)}a{bits.get('activation_bits', 8)}",
            public_equalization_digest=equalization_digest,
            **bits,
        )
    if (
        identities
        == {
            "linear": "pllm/two-online-offset-linear/v1",
            "kernels": kernel_id,
            "topology": "pllm/two-online-offset-workers/v1",
        }
        and public_kernel_valid
        and not pipeline.components["topology"].params
        and set(pipeline.components["linear"].params) <= {"input_encoding", "output_encoding", "dispatch"}
        and type(pipeline.components["linear"].params.get("input_encoding", "raw")) is str
        and pipeline.components["linear"].params.get("input_encoding", "raw") in {"raw", "seeded"}
        and type(pipeline.components["linear"].params.get("output_encoding", "raw")) is str
        and pipeline.components["linear"].params.get("output_encoding", "raw") in {"raw", "row_residues"}
        and pipeline.components["linear"].params.get("dispatch", "sequential") in {"sequential", "seed_first"}
        and (pipeline.components["linear"].params.get("dispatch") != "seed_first"
             or pipeline.components["linear"].params.get("input_encoding") == "seeded")
    ):
        return RuntimeComposition(
            "offset_public",
            "none",
            False,
            "none",
            "compiled_offset_v1",
            f"two_online_offset_w{bits.get('weight_bits', 8)}a{bits.get('activation_bits', 8)}",
            nonlinear_layout=nonlinear_layout,
            nonlinear_dispatch=nonlinear_dispatch,
            public_equalization_digest=equalization_digest,
            **bits,
            **cache_options,
            **transport_options,
        )
    if topology is not None:
        if (
            topology.component != (PreparedBoundaryRoles.descriptor.component if private_boundary
                                   else "pllm/one-online-provider-offline-preparation/v1")
            or topology.params
            or identities.get("linear") != "pllm/masked-linear"
            or identities.get("preparation") != "pllm/model-aware-corrections"
        ):
            return None
        del identities["topology"]
    if (
        identities
        == {
            "linear": "pllm/masked-linear",
            "preparation": "pllm/model-aware-corrections",
            "inference": "pllm/inference",
            "kernels": kernel_id,
            "verification": "pllm/freivalds-verify/v1",
        }
        and public_kernel_valid
    ):
        expected = {
            "linear": "pllm/masked-linear",
            "preparation": "pllm/model-aware-corrections",
            "inference": "pllm/inference",
            "kernels": kernel_id,
            "verification": "pllm/freivalds-verify/v1",
        }
        verification = pipeline.components["verification"]
        target_bits = verification.params.get("target_failure_bits")
        extra_bits = FreivaldsVerify._CACHE_LINEAGE_BITS if cache is not None else 0
        if (
            identities != expected
            or not public_kernel_valid
            or set(verification.params) != {"target_failure_bits"}
            or type(target_bits) is not int or not 1 <= target_bits <= 80 - extra_bits
        ):
            return None
        return RuntimeComposition(
            privacy_mode="public",
            proprietary_protocol="guarded",
            requires_preparation=True,
            correlation_mode="bfv",
            client_runtime="masked_transformer_v1",
            privacy_protocol=None,
            verification_component="pllm/freivalds-verify/v1",
            verification_target_failure_bits=target_bits + extra_bits,
            **bits,
            **cache_options,
            remote_output_head=boundary is not None and not private_boundary,
            private_boundary=private_boundary,
            **placement_options,
            **transport_options,
        )
    if (
        identities
        == {
            "linear": "pllm/masked-linear",
            "preparation": "pllm/model-aware-corrections",
            "inference": "pllm/inference",
            "kernels": kernel_id,
        }
        and public_kernel_valid
        and not pipeline.components["inference"].params
    ):
        return RuntimeComposition(
            "public",
            "guarded",
            True,
            "bfv",
            "masked_transformer_v1",
            None,
            public_equalization_digest=equalization_digest,
            **bits,
            **cache_options,
            remote_output_head=boundary is not None and not private_boundary,
            private_boundary=private_boundary,
            **placement_options,
            **transport_options,
        )
    if (
        identities
        == {
            "linear": "pllm/guarded-linear/v1",
            "inference": "pllm/inference",
            "kernels": "pllm/cpu",
        }
        and kernels_valid
        and not pipeline.components["inference"].params
    ):
        params = pipeline.components["linear"].params
        return RuntimeComposition(
            "proprietary",
            "guarded",
            False,
            "bfv",
            "guarded_blinded_transformer_v1",
            "guarded_blinded_w4a4",
            guard_max_rows_per_request=params["max_rows_per_request"],
            guard_max_rows_per_owner_stage=params["max_rows_per_owner_stage"],
            guard_max_requests_per_minute=params["max_requests_per_minute"],
            output_dither_bound=params["output_dither_bound"],
        )
    if (
        identities
        == {
            "linear": "pllm/blinded-linear/v1",
            "inference": "pllm/inference",
            "kernels": "pllm/cpu",
        }
        and kernels_valid
        and not pipeline.components["linear"].params
        and not pipeline.components["inference"].params
    ):
        return RuntimeComposition(
            "proprietary",
            "blinded",
            False,
            "bfv",
            "blinded_ole_transformer_v1",
            "blinded_ole_w4a4",
        )
    if (
        identities
        == {
            "linear": "pllm/direct-fhe",
            "inference": "pllm/inference",
            "kernels": "pllm/cpu",
        }
        and kernels_valid
        and not pipeline.components["linear"].params
        and not pipeline.components["inference"].params
    ):
        return RuntimeComposition(
            "proprietary",
            "direct",
            False,
            "bfv",
            "direct_fhe_transformer_v1",
            "direct_bfv_w4a4",
        )
    return None


__all__ = [
    "ForwardRuntimeComposition",
    "resolve_forward_runtime_composition",
    "resolve_decoder_runtime_composition",
    "ClientOnlyCpu",
    "ClientOnlyMetal",
    "TwoOnlineOffsetCpu",
    "OpenWeightVerifiableCpu",
    "PumaThreePartyCpu",
    "FuseFssSourceCpu",
    "DirectFHEProfile",
    "MaskedLinearCpu",
    "VerifiedMaskedLinearCpu",
    "ProprietaryBlinded",
    "ProprietaryGuarded",
]
