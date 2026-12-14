"""Sparse generated-only fixture for the protected resident context discriminator."""

from math import prod

import numpy as np

from examples.benchmarks import qwen_bumblebee_resident_qk as resident


CONTEXT_LAUNCH_BYTES = 3_398_187_968
CONTEXT_RESERVE_BYTES = 2 << 30


def fixture():
    key = resident.key
    rows = np.zeros((5, key.WIDTH), dtype=np.float32)
    rows[:, 0] = np.sqrt(key.WIDTH / 2) * np.array([1, -1, 0, -1, 1])
    rows[:, 1] = np.sqrt(key.WIDTH / 2)
    rows[2, 1] = np.sqrt(key.WIDTH)
    gamma = np.ones(key.WIDTH, dtype=np.float32)

    def projection(width, coefficient):
        matrix = np.zeros((width, key.WIDTH), dtype=np.float32)
        matrix[:, 0] = coefficient
        return matrix, np.zeros(width, dtype=np.float32)

    value = projection(key.CHANNELS, 2**-4)
    value[0][key.DIM::2, 0] *= -1
    return rows, gamma, projection(key.CHANNELS, 2**-7), value, projection(key.WIDTH, 3 * 2**-9)


def resource_quote(context, *, approved=False, pinned=False):
    """Estimated aggregate bytes through BFV, context and report retirement."""
    base = resident.resource_quote(pinned=pinned)
    mib = resident.key.MIB
    costs = context.element_estimate()
    masks = sum(8 * (3 + slot.bits) * prod(slot.shape) for slot in context.exact_slots())
    triples = 24 * (costs["estimated_carry_elements"] + costs["estimated_beaver_elements"])
    body = masks + triples
    # Charge both roles and one full working copy each while BFV is live.
    inventory = 4 * body
    # Two queues of depth two at the 1 MiB payload ceiling, with one
    # receive/send serialization copy per entry; headers fit the allowance.
    frames = 9 * mib
    # Runtime tensors (largest is 4,480 words), allocator/slot metadata,
    # integer and FP64 oracle work, and final report/staging in both arms.
    tensors = 2 * mib
    metadata = 8 * mib
    report_and_oracles = 4 * mib
    snapshot = proof_work = 0
    if approved:
        key = resident.key
        coefficients = (key.WIDTH + 2 * key.CHANNELS) * key.WIDTH
        units = key.WIDTH + 2 * key.CHANNELS
        biases = key.WIDTH + 2 * len(key.SCHEDULE) * key.CHANNELS
        # Old/new arrays and copy overlap; Python int/list conversion, limb
        # and validation temporaries charged across all producer words.
        snapshot = 3 * (4 * (coefficients + units) + 8 * biases)
        proof_work = 128 * coefficients + 4 * mib
    subtotal = (base["subtotal_bytes"] + inventory + frames + tensors + metadata + report_and_oracles
                + snapshot + proof_work)
    margin = (subtotal + 3) // 4
    reserve = base["reserve_bytes"]
    proof_costs = {"snapshot_overlap_bytes": snapshot, "proof_work_bytes": proof_work} if approved else {}
    return {**costs, **proof_costs, "source_backing_bytes": base["source_backing_bytes"],
            "base_score_subtotal_bytes": base["subtotal_bytes"],
            "downstream_bare_material_bytes_per_role": body, "inventory_with_copies_bytes": inventory,
            "frames_bytes": frames, "tensors_bytes": tensors, "metadata_bytes": metadata,
            "report_and_oracles_bytes": report_and_oracles, "subtotal_bytes": subtotal,
            "margin_bytes": margin, "reserve_bytes": reserve, "launch_available_bytes": subtotal + margin + reserve}


def approval_launch_quote(*, pinned):
    """Pre-read ceiling, including the largest supported logit floor (61 bits)."""
    from pllm.runtime.shared_context import ExactDecodeContext

    ceiling = ExactDecodeContext("quote", 1 << 78, ((0,) * 5,) * resident.QUERY_HEADS,
                                 tuple(map(str, range(5))), 1, ((0,) * resident.key.CHANNELS,) * 5)
    return resource_quote(ceiling, approved=True, pinned=pinned)


def approval_policy(*, pinned):
    quote = approval_launch_quote(pinned=pinned)
    return resident.key._priced_policy(quote["subtotal_bytes"] + quote["margin_bytes"], quote["reserve_bytes"])


def _observe_approval_quote(resources, quote, *, pinned, launch=False):
    if (not resources.monitor_started or resources.policy != approval_policy(pinned=pinned)
            or resources.policy.launch_available_bytes < quote["launch_available_bytes"]
            or resources.policy.ongoing_available_bytes != quote["reserve_bytes"]):
        raise ValueError("context approval exceeds monitored resource policy")
    resources.observe(launch=launch)
