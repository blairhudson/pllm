"""Generated Q54 fixtures for ``pllm benchmark check``."""
from collections import Counter
from struct import pack

from pllm.metrics import BenchmarkCheck, BenchmarkChecks, PythonModuleCheck

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream


def refined_candidate(rescale):
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True, rms_rescale=rescale,
    )
    return candidate, staged[1]


def refined_plan(candidate, rescale):
    manifest = {1: b"pllm/q54-refined-parser/v1\0", 4: b"pllm/q54-refined-parser-k4/v1\0"}
    parts = [manifest[rescale]]
    for phase, ((rows, prefix), (_, norm, _, attention, _)) in enumerate(zip(
        upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True,
    )):
        parts.extend((pack("<4H2I", phase, rows, prefix, prefix - rows, len(norm), len(attention)),
                      norm, attention))
    return b"".join(parts)


def _prepare(needed):
    if "provider.plan" in needed:
        provider, client, _ = upstream.generated_sealed_continuation()
        yield "provider.plan", provider
        if "client.fixture" in needed:
            yield "client.fixture", client
        del provider, client
    for name, scale in (("refined.plan", 1), ("refined_k4.plan", 4)):
        if name in needed:
            yield name, refined_plan(refined_candidate(scale)[0], scale)
    if "k4.plan" in needed:
        yield "k4.plan", upstream.generated_k4_sealed_continuation()[0]


def _k4_allocations(data):
    """Summarize the native fixture's independently charged scratch windows."""
    header, *windows, retirement = data.decode("ascii").splitlines()
    if (header != "Q54 K4 RMS allocation witness phases=3 public_synthetic=1 fixed_slots=103 "
            "fixed_bytes=3164172 audit_bytes=2113536 sites=43,45,73 accounting=independent "
            "arithmetic_cap_mib=416 hybrid_cap_mib=296"
            or retirement != "Q54 K4 RMS allocation retired_journal_rows=5270"):
        raise ValueError("unexpected allocation witness or retirement")
    product = ("align_clone", "align_lift", "align_drop", "evalmult_no_relin",
               "align_release", "stock_relinearize_in_place", "product_drop")
    addition = ("align_clone", "align_lift", "align_trim", "align_drop", "evaladd", "align_release")
    expected = [(ssa, op) for ssa, ops in ((43, product), (45, addition), (73, product)) for op in ops]
    peaks = {"arithmetic_upper_bytes": 0, "hybrid_upper_bytes": 0}
    for line, (ssa, op) in zip(windows, expected, strict=True):
        prefix = f"Q54 K4 RMS ssa={ssa} Q54 upstream k4_{op} "
        if not line.startswith(prefix):
            raise ValueError("unexpected allocation window")
        fields = dict(field.split("=") for field in line[len(prefix):].split())
        for key, cap in (("arithmetic_upper_bytes", 416 << 20), ("hybrid_upper_bytes", 296 << 20)):
            value = int(fields[key])
            if not 0 < value <= cap:
                raise ValueError("invalid scratch charge")
            peaks[key] = max(peaks[key], value)
    return {"windows": len(windows), "retired_journal_rows": 5270, **peaks}


def _parser(name, *inputs):
    return BenchmarkCheck(f"check_generated_q54_{name}", "q54-parser", inputs)


def _allocation(name, rows, peaks, inputs=("provider.plan",)):
    """Native checks enforce the schedules; publish peaks over a complete census."""
    def summarize(data):
        counts = Counter()
        samples = Counter()
        maxima = {}
        for line in data.decode("ascii").splitlines():
            label = next((key for key in rows if line.startswith(f"Q54 {key} ")), None)
            if label is None:
                raise ValueError("unexpected allocation record")
            counts[label] += 1
            seen = set()
            for token in line.split():
                key, _, raw = token.partition("=")
                if key not in peaks:
                    continue
                if key in seen or not raw.isdecimal():
                    raise ValueError("invalid allocation measurement")
                seen.add(key)
                samples[key] += 1
                maxima[key] = max(maxima.get(key, 0), int(raw))
        if counts != rows or samples != peaks:
            raise ValueError(f"incomplete {name} allocation census: {dict(counts)}, {dict(samples)}")
        return {"records": counts.total(), **maxima}

    return BenchmarkCheck(f"check_generated_q54_{name}_allocations", "q54-parser-allocations",
                          inputs, summarize)


checks = BenchmarkChecks(
    checks=(
        BenchmarkCheck("check_q54_generated_parser", "q54-parser", ("provider.plan", "client.fixture")),
        _parser("delayed_value_parser", "provider.plan", "client.fixture"),
        _parser("reordered_value_parser", "provider.plan", "client.fixture"),
        _parser("refined_parser", "refined.plan"),
        _parser("refined_k4_parser", "refined_k4.plan"),
        _parser("refined_k1_rms_alignment", "refined.plan"),
        _parser("refined_k4_rms_alignment", "refined_k4.plan"),
        _parser("k4_sealed_parser", "k4.plan"),
        _parser("k4_rms_rounding", "k4.plan"),
        BenchmarkCheck("check_generated_q54_k4_rms_allocations", "q54-parser-allocations",
                       ("k4.plan",), _k4_allocations),
        _allocation("ssa15", {"SSA15 allocation": 7}, {"split_peak": 6, "stock_peak": 6}),
        _allocation("modeled_rotation", {"joint rotation": 16, "rotation allocation": 51},
                    {"scratch": 16, "split_peak": 51, "stock_peak": 51}),
        _allocation("modeled_product", {"product allocation": 27, "scheduled drop allocation": 5,
                                        "aligned add allocation": 5}, {"joint_peak": 37}),
        _allocation("rms", {"RMS SSA7": 2, "RMS SSA56": 5, "upstream": 37},
                    {"arithmetic_upper_bytes": 40, "hybrid_upper_bytes": 40}),
        _allocation("raw_prefix", {"raw prefix": 4, "upstream": 23},
                    {"arithmetic_upper_bytes": 23, "hybrid_upper_bytes": 20, "key_import_bytes": 3}, ()),
        _allocation("registry", {"registry": 23},
                    {"arithmetic_upper_bytes": 19, "import_slot_bytes": 19, "measured_peak_bytes": 20}, ()),
        _allocation("tail", {"stock tail allocation": 366, "stock tail census": 6},
                    {"arithmetic_upper": 366, "shared_upper": 366}),
        _parser("rms_alignment", "provider.plan"),
        _parser("rms_rounding", "provider.plan"),
        _parser("public_centered_drop", "provider.plan"),
        _parser("ssa3_public_drop", "provider.plan"),
        _parser("ssa15_rotation", "provider.plan"),
        _parser("modeled_rotations", "provider.plan"),
        _parser("split_product", "provider.plan"),
        _parser("odd_root_bound"),
        _parser("prefix_boundaries"),
        _parser("tail_boundaries"),
        _parser("reply_retirement"),
        _parser("value_masks"),
        BenchmarkCheck("check_q54_ciphertext_custody", "q54-custody"),
    ),
    resource_policy=ckks.ckks_resource_policy({
        "launch_available_bytes": ckks.CONTINUATION_LAUNCH_FLOOR,
        "host_reserve_bytes": ckks.REFRESH_HOST_RESERVE,
    }),
    minimum_scratch_disk_bytes=ckks.TRAINED_LIVE_SCRATCH_FLOOR,
    prepare=_prepare,
)


post_rms = BenchmarkChecks(
    checks=tuple(
        PythonModuleCheck(name, f"examples.benchmarks.openfhe_post_rms_{name}")
        for name in (
            "domain_control", "replacement_control", "mixed_control", "single_distractor",
            "energy_bands", "band_label_control", "private_blend", "range_reduction", "gamma_order",
        )
    ),
    resource_policy=checks.resource_policy,
    minimum_scratch_disk_bytes=checks.minimum_scratch_disk_bytes,
)
