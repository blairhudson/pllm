"""Public integer admission estimate and independent slot oracle."""

from fractions import Fraction
import json
import math
from pathlib import Path


def contract():
    profile = json.loads(Path(__file__).with_name("contract.json").read_text())
    if profile["resources"]["owner_envelope_ceiling_bytes"] != 8 << 30:
        raise ValueError("owner ceiling drift")
    return profile


def key_lower_bound(profile):
    """Calculate key payload before any backend call or key allocation."""
    p = profile["parameters"]
    if ((p["ring_degree"], p["base2k"], p["rank"], p["input_k"], p["bootstrap_k"], p["output_k"])
            != (65536, 52, 1, 40, 1427, 600)):
        raise ValueError("unsupported profile")
    slots = p["slots"]
    rotations = set()
    for encode, schedule in ((True, p["c2s_schedule"]), (False, p["s2c_schedule"])):
        layer = 15
        for merged, giant in schedule:
            diagonals = {0}
            for _ in range(merged):
                shift = 1 << (layer - 1 if encode else 15 - layer)
                diagonals = {(d + s) % slots for d in diagonals for s in (0, shift, -shift)}
                layer -= 1
            rotations.update(d % giant for d in diagonals)
            rotations.update(d - d % giant for d in diagonals)
        if layer != 0:
            raise ValueError("incomplete DFT geometry")
    rotations.discard(0)
    if sorted(rotations) != profile["keys"]["rotation_shifts"]:
        raise ValueError("rotation inventory drift")

    count = len(rotations) + 1  # Conjugation is separate.
    h = p["high_key"]
    limbs = (h["dnum"] * h["dsize"] * p["base2k"] + h["k_aux"] + p["base2k"] - 1) // p["base2k"]
    elements = p["ring_degree"] * h["dnum"] * p["rank"] * (p["rank"] + 1) * limbs
    raw_one, prepared_one = elements * 8, elements * 32
    result = {
        "raw_word_bytes": 8,
        "prepared_word_bytes": 32,
        "one_raw_high_key_payload_bytes": raw_one,
        "one_prepared_high_key_payload_bytes": prepared_one,
        "raw_automorphism_payload_bytes": count * raw_one,
        "prepared_automorphism_payload_bytes": count * prepared_one,
        "automorphism_preparation_overlap_payload_bytes": count * (raw_one + prepared_one),
    }
    if result != profile["resources"]["known_lower_bounds"] or count != profile["keys"]["automorphism_count"]:
        raise ValueError("frozen payload lower bound drift")
    return result


def admission_blockers(profile):
    bounds = key_lower_bound(profile)
    resources = profile["resources"]
    blockers = []
    if bounds["prepared_automorphism_payload_bytes"] > resources["owner_envelope_ceiling_bytes"]:
        blockers.append("prepared_automorphism_payload_exceeds_8_gib")
    if resources["full_owner_bound_bytes"] is None:
        blockers.append("full_key_setup_context_copies_scratch_owner_bound_missing")
    qualification = profile["parameters"]["parameter_qualification"]
    if (qualification["lattice_estimator_receipt"] is None
            or qualification["whole_circuit_failure_probability_receipt"] is None):
        blockers.append("independent_parameter_qualification_missing")
    blockers.append("encrypted_pipeline_not_implemented_for_rejected_profile")
    return blockers


def fixture_slot(j):
    if not 0 <= j < 32768:
        raise ValueError("slot index")
    if j < 127:
        return Fraction((17 * j % 129) - 64, 1024), Fraction((29 * j % 129) - 64, 2048)
    return Fraction(0), Fraction(0)


def oracle_slot(checkpoint, j):
    """Closed-form oracle independent of encrypted implementation and encoding."""
    if checkpoint == "fresh":
        return fixture_slot(j)
    if checkpoint in {"affine_1", "refresh_1"}:
        real, imag = fixture_slot((j + 1) % 32768)
        return 2 * real + Fraction(1, 64), -2 * imag - Fraction(1, 128)
    if checkpoint in {"affine_2", "entry_2", "refresh_2"}:
        real, imag = fixture_slot((j + 9) % 32768)
        return 4 * real, 4 * imag + Fraction(1, 32)
    raise ValueError("unknown checkpoint")


def check_slots(checkpoint, real, imag, tolerance):
    if len(real) != 32768 or len(imag) != 32768:
        raise ValueError("full valid and padding vector required")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("error threshold")
    worst = 0.0
    for j, (real_value, imag_value) in enumerate(zip(real, imag)):
        expected = oracle_slot(checkpoint, j)
        for got, want in zip((real_value, imag_value), expected):
            if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isfinite(got):
                raise ValueError(f"non-finite/non-numeric slot {j}")
            error = abs(got - float(want))
            if error > tolerance:
                raise ValueError(f"slot {j} exceeds frozen error threshold")
            worst = max(worst, error)
    return {"components_checked": 65536, "max_absolute_error": worst}
