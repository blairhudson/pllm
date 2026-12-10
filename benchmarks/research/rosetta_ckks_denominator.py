"""Independent generated oracle and one-use launcher for the dense CKKS control."""

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
from math import factorial
from pathlib import Path
import re
import secrets
from select import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


SCORES = tuple(Fraction(-i, 4) for i in range(4))
FIXTURE = "public-query3-head0-scores-0--1/4--1/2--3/4"
RECIPE = "rosetta-dense-ckks-horner-rotate1-rotate2-mask/v1"
LAYOUT = (4, 0)
FILES = ("context", "source", "rotations", "multiply")
NATIVE_FAULTS = ("level", "key", "scale", "slots")
BINDING_FAULTS = ("fixture", "recipe", "request", "layout", "context", "malformed", "result")


def q12_oracle():
    shifted = [score - max(SCORES) for score in SCORES]
    weights = []
    for x in shifted:
        lower = sum(x**k / factorial(k) for k in range(18))
        upper = lower + x**18 / factorial(18)
        numerator = round(lower * 4096)
        if not numerator - Fraction(1, 2) < lower * 4096 <= upper * 4096 < numerator + Fraction(1, 2):
            raise ValueError("exponential interval overlaps a Q12 tie")
        weights.append(numerator)
    return tuple(weights), Fraction(sum(weights), 4096)


@dataclass(frozen=True)
class Binding:
    fixture: str
    recipe: str
    request: str
    layout: tuple[int, int]
    key: str
    bundle: tuple[str, ...]
    result: str = ""


class BindingRefusal(ValueError):
    pass


class ExpectedFault(ValueError):
    pass


def require_binding(expected, actual):
    if actual != expected:
        raise BindingRefusal("denominator provenance mismatch")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(directory, binding):
    return replace(binding, bundle=tuple(digest(directory / name) for name in FILES))


def substitute(binding, fault):
    if fault in ("fixture", "recipe", "request"):
        return replace(binding, **{fault: "wrong"})
    if fault == "layout":
        return replace(binding, layout=(4, 1))
    return binding


def check_reference():
    numerators, target = q12_oracle()
    assert numerators == (4096, 3190, 2484, 1935)
    assert target == Fraction(11705, 4096)
    c3, c2, c1 = Fraction(1376, 3 * 4096), Fraction(1944, 4096), Fraction(12244, 3 * 4096)
    assert tuple(4096 * (((c3 * s + c2) * s + c1) * s + 1) for s in SCORES) == numerators
    with TemporaryDirectory() as work:
        directory = Path(work)
        for name in (*FILES, "result"):
            (directory / name).write_text(name)
        binding = snapshot(directory, Binding(FIXTURE, RECIPE, "nonce", LAYOUT, "key", ()))
        require_binding(binding, snapshot(directory, binding))
        bound_output = replace(binding, result=digest(directory / "result"))
        for fault in BINDING_FAULTS:
            try:
                require_binding(bound_output, fault_binding(directory, bound_output, fault))
            except BindingRefusal as error:
                assert str(error) == "denominator provenance mismatch"
            else:
                raise AssertionError(f"expected refusal: {fault}")
            for name in (*FILES, "result"):
                (directory / name).write_text(name)
    print("generated CKKS denominator reference passed")


def fault_binding(directory, binding, fault):
    corrupted = {"context": "context", "malformed": "source", "result": "result"}.get(fault)
    if corrupted:
        (directory / corrupted).write_bytes(b"invalid frame")
    actual = snapshot(directory, substitute(binding, fault))
    if binding.result:
        actual = replace(actual, result=digest(directory / "result"))
    return actual


def check_arm_binding(directory, expected, fault):
    try:
        require_binding(expected, fault_binding(directory, expected, fault))
    except BindingRefusal:
        if fault != "none":
            raise ExpectedFault from None
        raise
    if fault != "none":
        raise ValueError("denominator substitution unexpectedly survived")


def run_native(probe, fault, work_root):
    deadline = monotonic() + 180

    def remaining():
        return max(0, deadline - monotonic())

    # Roles are locally trusted to follow this benchmark. The launcher attests
    # process/order/file provenance, not correctness of adversarial evaluation.
    with TemporaryDirectory(prefix="rosetta-ckks-denominator-", dir=work_root) as work:
        directory = Path(work)
        owner = subprocess.Popen([probe, "--ckks-denominator-owner", work],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            if not select([owner.stdout], [], [], remaining())[0]:
                raise ValueError("denominator owner readiness timeout")
            tag = owner.stdout.readline(65)
            if not re.fullmatch(rb"[0-9a-f]{32}\n", tag):
                raise ValueError("invalid denominator owner readiness")
            binding = snapshot(directory, Binding(FIXTURE, RECIPE, secrets.token_hex(32),
                                                  LAYOUT, tag[:-1].decode(), ()))
            pre_fault = fault if fault in BINDING_FAULTS and fault != "result" else "none"
            check_arm_binding(directory, binding, pre_fault)
            evaluator_fault = fault if fault in NATIVE_FAULTS else "none"
            evaluator = subprocess.run([probe, "--ckks-denominator-evaluator", work, binding.key, evaluator_fault],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=remaining())
            if evaluator_fault != "none" and evaluator.returncode == 42 and not (directory / "result").exists():
                raise ExpectedFault
            evaluator.check_returncode()
            # subprocess.run has reaped the evaluator before this barrier.
            require_binding(binding, snapshot(directory, binding))
            result = replace(binding, result=digest(directory / "result"))
            check_arm_binding(directory, result, fault if fault == "result" else "none")
            if fault != "none":
                raise ValueError("denominator fault unexpectedly survived validation")
            for name in FILES:
                (directory / name).unlink()
            if digest(directory / "result") != result.result:
                raise ValueError("denominator result changed before handoff")
            output, _ = owner.communicate(b"open\n", timeout=remaining())
            if owner.returncode or output:
                raise ValueError("denominator owner failed")
        finally:
            if owner.poll() is None:
                owner.kill()
            owner.wait()
            owner.stdout.close()
            owner.stdin.close()
    print("generated CKKS denominator diagnostic passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--fault", choices=("none", *NATIVE_FAULTS, *BINDING_FAULTS), default="none")
    args = parser.parse_args()
    if args.probe is None:
        check_reference()
    else:
        try:
            run_native(args.probe.resolve(), args.fault, args.work_root)
        except ExpectedFault:
            print("generated CKKS denominator diagnostic refused", file=sys.stderr)
            raise SystemExit(1) from None
        except (ValueError, OSError, subprocess.SubprocessError):
            # Keep this diagnostic fixed: subprocess exceptions may carry paths
            # and key identifiers.
            print("generated CKKS denominator packet failed", file=sys.stderr)
            raise SystemExit(2) from None
