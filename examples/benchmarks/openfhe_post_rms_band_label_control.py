"""Test a request-independent band label at one fixed causal position."""

from fractions import Fraction
import json

from examples.benchmarks.openfhe_post_rms_mixed_control import _energy


def compare():
    # Same generated zero-logit model, two-token shape, row and current
    # token as the mixed control. Only the preceding token changes.
    current_value = Fraction(1, 4)
    skip = Fraction(1, 8) - current_value
    bands = [(scale / 64, scale * 5 / 16)
             for scale in (Fraction(1, 64), Fraction(1, 4), Fraction(4))]
    error = Fraction(1, 1000)
    labels = []
    for previous_value in (Fraction(0), -current_value):
        norm = abs(skip + (previous_value + current_value) / 2)
        lower = _energy(max(0, norm - error))
        upper = _energy(norm + error)
        labels.append([i for i, (a, b) in enumerate(bands) if a <= lower and upper <= b])
    assert labels == [[0], [1]]
    return {"scope": "generated, fixed phase/position/current token",
            "upstream_l2_stress": float(error), "admissible_band_indices": labels}


if __name__ == "__main__":
    print(json.dumps(compare()))
