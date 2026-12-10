"""Check public ROSETTA intermediate geometry; budget screen is conditional."""

import argparse
from fractions import Fraction as F
import sys

from .rosetta_public_encoder import ORDER, binary64, prime, profile, root, seek

VERSION = "pllm-rosetta-intermediate-v1"
MAX_BYTES = 8192
SETTINGS = {27: 135135233, 33: 8590983169, 34: 17180393473, 35: 34362359809}
HISTORICAL_27 = 132120577
Q25 = 1 << 25
DEGREE = ORDER // 2
FORWARD_NORM = 1000
LIMIT = 190
PBS_BOUND = 833
MARGIN = 1024


def intermediate(setting):
    first = seek(2**setting + 1, ORDER)
    modulus = seek(first + ORDER, ORDER)
    if modulus != SETTINGS[setting]:
        raise ValueError("predeclared intermediate modulus mismatch")
    return modulus, root(modulus)


def auxiliary(tower):
    first_aux = seek(2**60 + 1, ORDER)
    modulus = seek(first_aux - ORDER, -ORDER, (tower[0],))
    return modulus, root(modulus)


def hex64(value):
    mantissa, exponent = float(value).hex().split("p")
    return mantissa.rstrip("0").rstrip(".") + "p" + exponent


def row(label, *values):
    return " ".join(map(str, (label, *values)))


def bases(label, towers):
    return row(label, *(value for tower in towers for value in tower))


def geometry(q, aux, digits, scales, squared):
    moduli = {m for m, _ in q + aux}
    if len(moduli) != len(q) + len(aux) or any(
        m % ORDER != 1 or not prime(m) or pow(r, ORDER // 2, m) != m - 1
        for m, r in q + aux
    ):
        raise ValueError("invalid reference NTT basis")
    return [
        row("geometry", DEGREE, ORDER, 4, digits, (len(q) + digits - 1) // digits),
        bases("Q", q), bases("aux", aux), bases("QP", q + aux),
        row("scale1", *map(hex64, scales)), row("scale2", *map(hex64, squared)),
    ]


def expected_rows():
    q, aux, _ = profile()
    outer_moduli = [m for m, _ in q]
    scales = [F(outer_moduli[-1])]
    for drop in reversed(outer_moduli[1:]):
        scales.append(binary64(binary64(scales[-1] ** 2) / drop))
    squared = [binary64(s ** 2) for s in scales[:-1]]
    source = binary64(squared[3] / outer_moduli[-4])
    target = scales[-2]
    adjustment = binary64(binary64(target / source) * binary64(outer_moduli[2] / source))
    rescaled = binary64(binary64(source * scales[-3]) / outer_moduli[2])
    # BinFHE uses LastPrime(54, 4096) and the unchanged seven base-32 digits.
    ring_prime = seek(2**54 + 1 - 4096, -4096)
    result = [
        VERSION, row("switch-input", outer_moduli[0], DEGREE, 4, 40, 25),
        "outer", *geometry(q, aux, 2, scales, squared),
        row("carrier", 3, 2, 18, hex64(squared[3])),
        row("compressed", 18, 1, 3, hex64(source)),
        row("rescaled", 19, 1, 2, hex64(rescaled)),
        row("source-alignment", hex64(adjustment), hex64(target)),
        "public-rotation 4 1 0 4 1 2 3 4",
        row("binfhe", 25, 1305, 2048, 4096, ring_prime, 2**35, 32, 7),
    ]
    for setting in SETTINGS:
        tower = intermediate(setting)
        # HYBRID uses one 60-bit aux prime distinct from the sole Q prime.
        result.extend((row("setting", setting),
                       *geometry((tower,), (auxiliary(tower),), 1,
                                 (2**setting,), (2**(2 * setting),))))
    return result


def subtotal(modulus, aux):
    # Q25 codes. Keep the binary64 allowance for the first drop only.
    dense_drop = (F(1, 2) + F(modulus, 2**49)) * (DEGREE + 1) * Q25 / modulus
    hybrid = (F(39 * DEGREE * (modulus - 1), aux) + FORWARD_NORM + 1) * Q25 / modulus
    pad_noise = F(39 * Q25, modulus)
    return F("3.051") + dense_drop + hybrid + F("76.5") + pad_noise


def budget_fits(ingress):
    return 0 <= ingress <= LIMIT and ingress + PBS_BOUND < MARGIN


def screen():
    towers = [intermediate(setting) for setting in SETTINGS]
    bounds = [subtotal(tower[0], auxiliary(tower)[0]) for tower in towers]
    # Exact comparisons: no rounded display participates in a decision.
    if [budget_fits(x) for x in bounds] != [False, False, True, True]:
        raise ValueError("conditional budget endpoint mismatch")
    if not budget_fits(F(190)) or budget_fits(F(191)) or PBS_BOUND + 191 != MARGIN:
        raise ValueError("strict LUT endpoint mismatch")
    for bound in bounds[2:]:
        remaining = LIMIT - bound
        if not budget_fits(bound + remaining) or budget_fits(bound + remaining + F(1, 2**25)):
            raise ValueError("remaining budget endpoint mismatch")
    if budget_fits(F(FORWARD_NORM + 1, 2)):
        raise ValueError("deterministic rounding must refuse")


FAULTS = ("historical-27", "root", "aux", "digit", "scale", "level", "rotation", "order", "trailing")


def mutate(lines, fault):
    lines = lines.copy()
    index = lines.index("setting 27")
    if fault == "historical-27":
        # A valid NTT prime and primitive root are still the wrong provenance.
        old = (HISTORICAL_27, root(HISTORICAL_27))
        lines[index + 2] = bases("Q", (old,))
        lines[index + 4] = bases("QP", (old, auxiliary(intermediate(27))))
    elif fault == "root":
        lines[index + 2] = row("Q", SETTINGS[27], 1)
    elif fault == "aux":
        lines[index + 3] = row("aux", SETTINGS[27], 2413)
    elif fault == "digit":
        lines[index + 1] = "geometry 65536 131072 4 2 1"
    elif fault == "scale":
        lines[index + 5] = "scale1 0x1p+28"
    elif fault == "level":
        at = next(i for i, line in enumerate(lines) if line.startswith("rescaled "))
        lines[at] = lines[at].replace("rescaled 19", "rescaled 18")
    elif fault == "rotation":
        lines[lines.index("public-rotation 4 1 0 4 1 2 3 4")] = "public-rotation 4 1 0 4 1 2 3 5"
    elif fault == "order":
        lines[index + 4], lines[index + 3] = lines[index + 3], lines[index + 4]
    elif fault == "trailing":
        lines.append("unexpected")
    return lines


def verify(lines):
    expected = expected_rows()
    if len(lines) != len(expected):
        raise ValueError("artifact mismatch: row count")
    for number, (actual, reference) in enumerate(zip(lines, expected, strict=True), 1):
        if actual != reference:
            raise ValueError(f"artifact mismatch: row {number} ({reference.split()[0]})")
    screen()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-check", action="store_true")
    action.add_argument("--fault", choices=FAULTS)
    args = parser.parse_args()
    try:
        if args.self_check:
            lines = expected_rows()
            verify(lines)
            for fault in FAULTS:
                try:
                    verify(mutate(lines, fault))
                except ValueError as error:
                    if str(error).startswith("artifact mismatch:"):
                        continue
                    raise
                raise ValueError(f"fault unexpectedly passed: {fault}")
            print("intermediate reference passed: four profiles, strict endpoints, nine mutations")
        else:
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES or not raw.endswith(b"\n"):
                raise ValueError("artifact mismatch: framing")
            lines = raw.decode("ascii").split("\n")[:-1]
            verify(lines)
            if args.fault is not None:
                verify(mutate(lines, args.fault))
            print("intermediate public geometry matched; conditional budget screen only")
    except ValueError as error:
        print(f"intermediate profile check refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
