"""Check public geometry and the slot oracle without invoking the backend."""

from fractions import Fraction
from pathlib import Path
import runpy
import unittest

Q = runpy.run_path(str(Path(__file__).resolve().parents[1] / "refresh_profile.py"))


class AdmissionTests(unittest.TestCase):
    def test_eager_keys_alone_exceed_entire_owner_cap(self):
        profile = Q["contract"]()
        bounds = Q["key_lower_bound"](profile)
        self.assertEqual(bounds["prepared_automorphism_payload_bytes"], 31_973_179_392)
        self.assertEqual(bounds["automorphism_preparation_overlap_payload_bytes"], 39_966_474_240)
        self.assertGreater(bounds["prepared_automorphism_payload_bytes"], 8 << 30)
        self.assertIn("prepared_automorphism_payload_exceeds_8_gib", Q["admission_blockers"](profile))

    def test_drift_and_omitted_keys_do_not_lower_admission(self):
        profile = Q["contract"]()
        profile["keys"]["rotation_shifts"].pop()
        with self.assertRaises(ValueError):
            Q["key_lower_bound"](profile)
        profile = Q["contract"]()
        profile["parameters"]["base2k"] = 28
        with self.assertRaises(ValueError):
            Q["key_lower_bound"](profile)

    def test_filling_evidence_fields_cannot_enable_missing_pipeline(self):
        profile = Q["contract"]()
        profile["resources"]["full_owner_bound_bytes"] = 1
        qualification = profile["parameters"]["parameter_qualification"]
        qualification["lattice_estimator_receipt"] = "pretend"
        qualification["whole_circuit_failure_probability_receipt"] = "pretend"
        blockers = Q["admission_blockers"](profile)
        self.assertIn("encrypted_pipeline_not_implemented_for_rejected_profile", blockers)
        self.assertIn("prepared_automorphism_payload_exceeds_8_gib", blockers)


class OracleTests(unittest.TestCase):
    def test_binary_rational_composition_and_wrap(self):
        for j in (0, 118, 126, 127, 32758, 32759, 32767):
            a, b = Q["oracle_slot"]("affine_1", (j + 8) % 32768)
            independently_composed = 2 * a - Fraction(1, 32), -2 * b + Fraction(1, 64)
            self.assertEqual(Q["oracle_slot"]("refresh_2", j), independently_composed)
        self.assertEqual(Q["oracle_slot"]("refresh_2", 1000), (0, Fraction(1, 32)))

    def test_all_padding_checked_and_nonfinite_rejected(self):
        values = [Q["oracle_slot"]("refresh_2", j) for j in range(32768)]
        real, imag = [float(v[0]) for v in values], [float(v[1]) for v in values]
        self.assertEqual(Q["check_slots"]("refresh_2", real, imag, 2**-12)["components_checked"], 65536)
        imag[32758] += 0.01  # Padding immediately before wrap to valid.
        with self.assertRaisesRegex(ValueError, "slot 32758"):
            Q["check_slots"]("refresh_2", real, imag, 2**-12)
        imag[32758] -= 0.01
        real[17] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Q["check_slots"]("refresh_2", real, imag, 2**-12)
        with self.assertRaises(ValueError):
            Q["check_slots"]("refresh_2", real[:-1], imag, 2**-12)
