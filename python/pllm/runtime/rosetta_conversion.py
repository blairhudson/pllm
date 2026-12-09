"""ROSETTA denominator boundary for the installed SEAL CKKS reference."""
from __future__ import annotations

from typing import Never

from .ckks_reference import Arithmetic


class DenominatorConversionUnavailable(RuntimeError):
    """Live CKKS slot → small-ring coefficient → target LWE is unavailable."""

    code = "rosetta-denominator-conversion-unavailable"
    missing_requirements = (
        "encrypted slot-to-coefficient transform and ring switch to a bound RLWE destination",
        "modulus switch and sample extraction to a bound LWE key and parameter set",
        "composed conversion error bound with certified endpoint and tie behavior",
    )

    def __init__(self, *, source_slot: int, remaining_levels: int, scale: float):
        super().__init__("SEAL CKKS cannot supply ROSETTA's live denominator conversion")
        self.source_slot = source_slot
        self.remaining_levels = remaining_levels
        self.scale = scale


def require_live_denominator_conversion(
    arithmetic: Arithmetic, denominator, *, source_slot: int,
) -> Never:
    """Refuse before selector setup; the installed evaluator has no conversion/key graph.

    Modulus switching within CKKS and NTT transforms do not change the message
    encoding to a bound coefficient/LWE destination. A decoded CKKS tolerance
    cannot certify quantized floor, endpoints, or ties for a prospective selector.
    """
    raise DenominatorConversionUnavailable(
        source_slot=source_slot,
        remaining_levels=arithmetic.level(denominator),
        scale=denominator.scale,
    )
