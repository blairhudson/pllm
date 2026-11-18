from pllm.protocols.base import ProtocolMethod as ProtocolMethod
from pllm.protocols._he_declarations import (
    CkksRectangularLinear as CkksRectangularLinear,
    InterleavedQK as InterleavedQK,
    InterleavedWeightedV as InterleavedWeightedV,
    RoutedGQA as RoutedGQA,
    HERotaryTransform as HERotaryTransform,
    PrivateTokenSelection as PrivateTokenSelection,
    PrivateTokenFeedback as PrivateTokenFeedback,
    HECoefficientCompression as HECoefficientCompression,
    HECommutableLinear as HECommutableLinear,
    HEColumnProduct as HEColumnProduct,
    HELayoutTransform as HELayoutTransform,
    HEAttentionValue as HEAttentionValue,
    HEFoldSelection as HEFoldSelection,
    HEBootstrap as HEBootstrap,
    HEResidualAdd as HEResidualAdd,
    HEPrivateEmbedding as HEPrivateEmbedding,
    ClassifierOutputPolicy as ClassifierOutputPolicy,
    HESourceEmbeddingPositionSegment as HESourceEmbeddingPositionSegment,
    HEAttentionProducts as HEAttentionProducts,
    HEHeadScaleMask as HEHeadScaleMask,
    HEPackedLinear as HEPackedLinear,
    HEClsPooler as HEClsPooler,
    HENspTwoLogitHead as HENspTwoLogitHead,
    NspLogitsOnlyOutputPolicy as NspLogitsOnlyOutputPolicy,
)
from pllm.protocols._conversion_declarations import (
    PrivateTokenShare as PrivateTokenShare,
    CoefficientPrivateLookup as CoefficientPrivateLookup,
    CoefficientObliviousLinearTransform as CoefficientObliviousLinearTransform,
    SimdBilinearOle as SimdBilinearOle,
    ArithmeticToHomomorphic as ArithmeticToHomomorphic,
    TraceInterleaveRepacking as TraceInterleaveRepacking,
    CoefficientHomomorphicToArithmetic as CoefficientHomomorphicToArithmetic,
    FloodedSimdHomomorphicToArithmetic as FloodedSimdHomomorphicToArithmetic,
    CrtRingConversion as CrtRingConversion,
    SignedRingExtension as SignedRingExtension,
    SourcePositionOperators as SourcePositionOperators,
    SharedStableArgmax as SharedStableArgmax,
    PrivateFullPrefixFeedback as PrivateFullPrefixFeedback,
)
from pllm.protocols._heterogeneous_declarations import (
    AuthenticatedClientInputExport as AuthenticatedClientInputExport,
    HEEncryptedMultiplyReduce as HEEncryptedMultiplyReduce,
    HESlotCoefficientTransform as HESlotCoefficientTransform,
    HERingSwitch as HERingSwitch,
    HECoefficientExtraction as HECoefficientExtraction,
    HEKeySwitch as HEKeySwitch,
    HEModulusRaise as HEModulusRaise,
    HECoefficientSlotTransform as HECoefficientSlotTransform,
)
from pllm.protocols._masked_declarations import (
    RingPublicCoefficientDot as RingPublicCoefficientDot,
    NegativeMaskMatrixProduct as NegativeMaskMatrixProduct,
    NegativeMaskElementwiseProduct as NegativeMaskElementwiseProduct,
    MaskedRingAddSubProduct as MaskedRingAddSubProduct,
    BoundedDpfPublicTable as BoundedDpfPublicTable,
    XorPredicateFiveWordSelect as XorPredicateFiveWordSelect,
    CausalMaxNexpReciprocalAttention as CausalMaxNexpReciprocalAttention,
    StablePrivateArgmaxEmbedding as StablePrivateArgmaxEmbedding,
    AuthenticatedNativeInput as AuthenticatedNativeInput,
    ConsumingShareToCommonMask as ConsumingShareToCommonMask,
)
from pllm.protocols._replicated_declarations import (
    ReplicatedPrivateTokenInput as ReplicatedPrivateTokenInput,
    ReplicatedCompleteTableLookup as ReplicatedCompleteTableLookup,
    ReplicatedPublicMatmulFullSum as ReplicatedPublicMatmulFullSum,
    ReplicatedSecretMultiply as ReplicatedSecretMultiply,
    ReplicatedRingAddBias as ReplicatedRingAddBias,
    ReplicatedArithmeticBooleanConversion as ReplicatedArithmeticBooleanConversion,
    ReplicatedCausalQkSoftmaxAv as ReplicatedCausalQkSoftmaxAv,
    ReplicatedCompleteStableArgmax as ReplicatedCompleteStableArgmax,
    ReplicatedFixedCountFinalTokenRelease as ReplicatedFixedCountFinalTokenRelease,
    AuthenticatedDirectedThreePartyTransport as AuthenticatedDirectedThreePartyTransport,
)
from pllm.protocols._fss_declarations import (
    FSSPublicTableLookup as FSSPublicTableLookup,
    FSSPublicDot as FSSPublicDot,
    FSSPrivateDot as FSSPrivateDot,
    FSSSecretMultiply as FSSSecretMultiply,
    FSSAdd as FSSAdd,
    FSSArgmax as FSSArgmax,
    FSSAuthenticatedRoleTransport as FSSAuthenticatedRoleTransport,
)
from pllm.protocols._float_declarations import PublicFieldMatvec as PublicFieldMatvec
from pllm.protocols._float_declarations import AuthenticatedConfidentialRoleTransport as AuthenticatedConfidentialRoleTransport
from pllm.protocols.bundle_transport import ClientBundleTransport as ClientBundleTransport
from pllm.protocols.masked_linear import MaskedLinear as MaskedLinear
from pllm.protocols.packed_encrypted import PackedEncryptedLinear as PackedEncryptedLinear
from pllm.protocols.runtime_arms import BlindedLinear as BlindedLinear
from pllm.protocols.runtime_arms import CleartextLinear as CleartextLinear
from pllm.protocols.runtime_arms import DirectFHE as DirectFHE
from pllm.protocols.runtime_arms import GuardedLinear as GuardedLinear
from pllm.protocols.runtime_arms import SecureLinear as SecureLinear
from pllm.protocols.runtime_arms import TwoOnlineOffsetLinear as TwoOnlineOffsetLinear
from pllm.components._planned import PendingComponent as PendingMethod
from typing import Literal
from collections.abc import Sequence
from pllm.configuration import ComponentDescriptor, ComponentRef

class TorusLweIdentityKeySwitch(ComponentRef):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class TwoShareInput(ComponentRef):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class VerifiedPublicF32Lookup(ComponentRef):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class ClientF32DecoderRegions(ComponentRef):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
from pllm._native import (
    CompactQ7Reference,
    LogRowQ7SessionReference,
    LogRowQ7TensorReference,
    ScaledSiluQ7Reference,
)
from pllm.modeling import ModelPlan

class LogRowQ7SessionEstimate:
    plan_digest: str
    profile_id: str
    profile_digest: bytes
    max_decode_steps: int
    prefill_elements: int
    decode_elements_per_step: int
    reserved_evaluator_material_bytes: int
    largest_tensor_material_bytes: int
    estimate_digest: str
    def __init__(
        self,
        plan_digest: str,
        profile_id: str,
        profile_digest: bytes,
        max_decode_steps: int,
        prefill_elements: int,
        decode_elements_per_step: int,
        reserved_evaluator_material_bytes: int,
        largest_tensor_material_bytes: int,
        estimate_digest: str,
    ) -> None: ...

def estimate_logrow_q7_session_reference(
    plan: ModelPlan,
    profile: CompactQ7Reference | ScaledSiluQ7Reference,
    *,
    max_elements: int,
    max_evaluator_material_bytes: int,
    max_decode_steps: int,
    max_session_evaluator_material_bytes: int,
) -> LogRowQ7SessionEstimate: ...
def prepare_logrow_q7_session_reference(
    plan: ModelPlan,
    profile: CompactQ7Reference | ScaledSiluQ7Reference,
    *,
    max_elements: int,
    max_evaluator_material_bytes: int,
    max_decode_steps: int,
    max_session_evaluator_material_bytes: int,
) -> LogRowQ7SessionReference: ...
def prepare_logrow_q7_tensor_reference(
    plan: ModelPlan,
    profile: CompactQ7Reference,
    *,
    mode: Literal["prefill", "decode"],
    operation_id: str,
    max_elements: int,
    max_evaluator_material_bytes: int,
) -> LogRowQ7TensorReference: ...

class ProjectiveLabelConversion(PendingMethod): ...
class MosaicMaskedGpuOutsourcing(PendingMethod): ...
class MaverickDelegatedLinear(ProtocolMethod):
    descriptor: ComponentDescriptor
    def __init__(self, *, public_code_seed: str = ...) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
class EncryptedSparseVectorCompression(PendingMethod): ...
class OpenWeightVerifiableOutsourcing(ProtocolMethod):
    NUMERIC_PROFILE: str
    LOCAL_NUMERIC_PROFILE: str
    descriptor: ComponentDescriptor
    def __init__(self, *, sharing: Literal["full", "seeded"] = "full",
                 generation: Literal["fixed_length_greedy"] = "fixed_length_greedy",
                 capacity: Literal["capsule", "decoder"] = "capsule",
                 execution: Literal["source_stage_batch_v1"] | None = None) -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
class BatchedIntervalLookup(PendingMethod): ...
class BumblebeeTwoPartyTransformer(PendingMethod): ...
class DashPreparedArithmeticGarbling(PendingMethod): ...
class SecretDualCodeMatVec(PendingMethod): ...
class MoaiNoninteractiveTransformer(PendingMethod): ...
class NexusNoninteractiveTransformer(PendingMethod): ...
class TrapdooredMatrixDelegation(PendingMethod): ...
class ActiveFssProtocol(PendingMethod): ...
class ThorHomomorphicTransformer(PendingMethod): ...
class BoltHybridTransformer(PendingMethod): ...
class PrivateEmbeddingLookup(ProtocolMethod):
    descriptor: ComponentDescriptor
    def __init__(self, *, vocabulary_size: int = 64,
                 precision: Literal["int8", "int4", "mixed_4_3_3"] = "mixed_4_3_3") -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
class LogRowGarbledLookup(ProtocolMethod):
    descriptor: ComponentDescriptor
    def __init__(self, *, max_pieces: int = 4,
                 public_calibration_counts: Sequence[int] | None = None) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
class NimbusTwoPartyTransformer(PendingMethod): ...
class OrcaFssGpuExecution(PendingMethod): ...
class SigmaFssDecoder(PendingMethod): ...
class CipherGptPrivateTokenSelection(PendingMethod): ...
class FlutePrivateLookup(PendingMethod): ...
class GrottoRingDpfProtocol(PendingMethod): ...
class FuseFssSourceDecoder(ProtocolMethod):
    descriptor: ComponentDescriptor
    GPT2_NUMERIC_PROFILE: str
    DENSE_ROPE_NUMERIC_PROFILE: str
    DENSE_ROPE_CHECKED_NUMERIC_PROFILE: str
    NUMERIC_PROFILES: tuple[str, ...]
    MATERIAL_DELIVERIES: tuple[str, ...]
    RING_BITS: int
    FRACTIONAL_BITS: int
    def __init__(self, *, numeric_profile: Literal["fusefss.gpt2-complete-ring50-q12.v1", "fusefss.dense-rope-ring50-q12.v1", "fusefss.dense-rope-checked-ranges-ring50-q12.v1"], weights: Literal["public"] = "public", capacity: Literal["capsule", "decoder"] = "capsule", material_delivery: Literal["single", "batch-v1"] = "single", online_schedule: Literal["serial", "wavefront-v1", "tensor-v1"] = "serial") -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class PumaThreePartyDecoder(ProtocolMethod):
    descriptor: ComponentDescriptor
    NUMERIC_PROFILE: str
    PUBLIC_NUMERIC_PROFILE: str
    CHECKED_NUMERIC_PROFILE: str
    def __init__(self, *, weights: Literal["private", "public"] = "private", range_policy: Literal["static", "checked"] = "static", max_abs_activation: int = 256, lookup: Literal["per_token", "tiled", "trie"] = "per_token", selection: Literal["expanded", "tiled"] = "expanded", peer_transport: Literal["http", "streams"] = "http") -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
class PrimerHomomorphicTransformer(PendingMethod): ...
class CheetahTwoPartyNeural(PendingMethod): ...
class IronTwoPartyTransformer(PendingMethod): ...
class PikaRingFssProtocol(PendingMethod): ...
class TheXHomomorphicTransformer(PendingMethod): ...
class Aby2ArithmeticBooleanConversion(PendingMethod): ...
class FssMixedFixedPointConversion(PendingMethod): ...
class CryptFlowTwoPartyNeural(PendingMethod): ...
class MixedArithmeticEdabitConversion(PendingMethod): ...
class SilentNiscCircuitSetup(PendingMethod): ...
class GarbledNeuralProtocol(PendingMethod): ...
class FssOfflinePreprocessing(PendingMethod): ...
class GazelleHybridHeGarbling(PendingMethod): ...
class CryptoNetsHomomorphicNeural(PendingMethod): ...
class ExtendedFssKeys(PendingMethod): ...
class CrtGarblingGadgetProtocol(PendingMethod): ...
class FunctionSecretSharingKeys(PendingMethod): ...
class HalfGatesCircuit(PendingMethod): ...
class ProtectedDecisionProgram(PendingMethod): ...
class BooleanProjectiveBridge(PendingMethod): ...
class CurlPrivateWaveletAccess(PendingMethod): ...
class EncformerEncryptedBoundary(PendingMethod): ...
class RosettaSchemeConversion(PendingMethod): ...
class HeMpcBoundaryConversion(PendingMethod): ...
class DomainCheckedCiphertextDecoding(PendingMethod): ...
class DashLabelTensor(PendingMethod): ...
class NexusCkksBootstrap(PendingMethod): ...
class MixedBinaryArithmeticBoundary(PendingMethod): ...
class FunctionShareEvaluator(PendingMethod): ...
class GazelleHeGcBoundary(PendingMethod): ...
