from typing import ClassVar, Literal

from pllm.configuration import ComponentDescriptor, ComponentRef
from pllm.verification._declarations import PerEdgeRangeWorkAdmission as PerEdgeRangeWorkAdmission
from pllm.verification._declarations import TwoLevelCodedBatchVerification as TwoLevelCodedBatchVerification
from pllm.verification._declarations import ValidatedMatrixCodePublication as ValidatedMatrixCodePublication
from pllm.verification._declarations import OriginalDotWindow as OriginalDotWindow
from pllm.runtime.linear_integrity import LinearCheckKey as LinearCheckKey
from pllm.runtime.linear_integrity import LinearCheckResult as LinearCheckResult
from pllm.runtime.linear_integrity import LinearIntegrityError as LinearIntegrityError
from pllm.runtime.linear_integrity import check_linear_result as check_linear_result
from pllm.runtime.linear_integrity import create_linear_check_key as create_linear_check_key

class VerificationScheme(ComponentRef): ...

class FreivaldsVerify(VerificationScheme):
    _CACHE_LINEAGE_BITS: ClassVar[int]
    _MAX_CACHE_LINEAGE: ClassVar[int]
    descriptor: ComponentDescriptor
    target_failure_bits: int
    def __init__(self, target_failure_bits: int = 40) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class LinearIntegrity(VerificationScheme):
    descriptor: ComponentDescriptor
    def __init__(self) -> None: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...

class PublishedLinearVerify(VerificationScheme):
    descriptor: ComponentDescriptor
    def __init__(self, *, acceptance: Literal["request"] = "request") -> None: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    @classmethod
    def describe(cls) -> ComponentDescriptor: ...
