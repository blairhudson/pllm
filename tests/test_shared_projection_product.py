from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pllm.metrics.shared_gate_fusion_probe import _measure, integer_mlp_oracle
from pllm.metrics.shared_projection_product_probe import _mixed_quote
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_mlp import SharedMLPWeights, network_mlp_schedule
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
from pllm.runtime.shared_projection_reuse import GateProjectionReuse


@pytest.mark.parametrize(("decisions", "elements"), [(48, 11_245), (64, 16_509)])
def test_mixed_binary_graph_retains_exact_cross_lane_schedule(decisions, elements):
    quote = _mixed_quote(decisions)
    assert quote["identical_schedules"]
    assert quote["floor_elements"] == elements
    assert quote["fused_product_slots"] == 0
    assert quote["fallback_slots"] == decisions
    assert quote["raw_vector_fallback_slots"] == decisions // 2


def test_raw_product_matches_exhaustive_signed_floors_and_binds_projections():
    gate = PublicQuantizedMatrix(np.array([[2, -4], [0, 3], [1, 1], [0, 0]]), np.array([3, 1, 1, 1]), 8)
    up = PublicQuantizedMatrix(np.array([[-3, 6], [0, 6], [0, 0], [1, -1]]), np.array([1, 5, 1, 1]), 4)
    args = dict(hidden_bound=9, scale=32, prefix="mlp")
    reuse = GateProjectionReuse.compile_product(gate, up, (2, 3, 2), **args)
    assert reuse is not None and reuse.fused_product and reuse.raw_matrix is not None
    assert reuse.up_lanes == (0, 1, 2, 3)
    assert reuse.slot.shape == (6, 1, 4, 1)
    assert reuse.slot.additional_columns == ()
    weights = SharedMLPWeights(
        gate.coefficients, up.coefficients, np.eye(4, dtype=np.int8)[:2],
        gate.row_multipliers, up.row_multipliers, gate_scale=gate.scale, up_scale=up.scale,
    )
    signed_results = set()
    for x, y in product(range(-9, 10), repeat=2):
        raw = (x - 2 * y, y, 0, 0)
        found = [table.values[value - table.origin] for value, table in zip(raw, reuse.slot.rows, strict=True)]
        assert found[:2] == integer_mlp_oracle(np.array([[x, y]]), weights, 32)[0].tolist()
        assert found[2:] == [0, 0]
        signed_results.update(found)
    assert min(signed_results) < 0 < max(signed_results)
    equivalent = PublicQuantizedMatrix(2 * gate.coefficients, gate.row_multipliers, 2 * gate.scale)
    other = GateProjectionReuse.compile_product(equivalent, up, (2, 3, 2), **args)
    assert other is not None and other.slot.rows == reuse.slot.rows
    assert other.slot.fingerprint != reuse.slot.fingerprint


def test_product_projection_preserves_domain_and_calibration_limits():
    gate = PublicQuantizedMatrix(np.array([[1, 1]]), np.array([1]), 16)
    up = PublicQuantizedMatrix(np.array([[1, 1]]), np.array([3]), 16)
    args = dict(hidden_bound=400, scale=64, prefix="mlp")
    reuse = GateProjectionReuse.compile_product(gate, up, (1, 2), **args)
    assert reuse is not None and reuse.raw_matrix is None
    (table,) = reuse.slot.rows
    assert (table.origin, len(table.values)) == (-150, 301)
    for raw in range(-800, 801):
        g, u = raw // 16, 3 * raw // 16
        assert table.values[u - table.origin] == ((g**2 + 128 * g) // 256) * u // 64

    coarse_up = PublicQuantizedMatrix(up.coefficients, np.array([2]), 64)
    assert GateProjectionReuse.compile_product(gate, coarse_up, (1, 2), **args) is None
    wide_up = PublicQuantizedMatrix(up.coefficients, np.array([16]), 16)
    assert GateProjectionReuse.compile_product(gate, wide_up, (1, 2), **args) is None
    with pytest.raises(SharedMPCError, match="calibrated"):
        GateProjectionReuse.compile_product(gate, up, (1, 2), **(args | {"scale": 32}))
    with pytest.raises(SharedMPCError, match="signed truncation range"):
        GateProjectionReuse.compile_product(
            gate, PublicQuantizedMatrix(up.coefficients, np.array([1 << 62]), 16), (1, 2), **args,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("relation", "baseline"), [
    ("same_lane", "projection_vector"),
    ("permuted", "projection_vector"),
    ("unrelated", None),
])
async def test_product_projection_schedule_matches_one_use_party_execution(relation, baseline):
    layer = sustained_fixture(decisions=2)[0].feedback.layers[0]
    gate = np.array([
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0],
    ], dtype=np.int8)
    up = 4 * (gate if relation == "same_lane" else np.roll(gate, 1, axis=0))
    if relation == "unrelated":
        up[0] = (4, -4, 0, 0)
    layer = replace(layer, mlp=SharedMLPWeights(gate, up, layer.mlp.down, gate_scale=16, up_scale=16, down_scale=128))
    rows = np.array([[[-263, 263, 7, -7], [8, -8, 15, -15], [0, -1, -17, 31]]])
    args = dict(hidden_bound=layer.bounds[-1], scale=layer.attention.scale, prefix="mlp", batch_gate_up=True)
    shifts, core, lookup = network_mlp_schedule(layer.mlp, rows.shape, **args, gate_fusion="projection_product")
    controls = network_mlp_schedule(layer.mlp, rows.shape, **args, gate_fusion=baseline)
    if relation == "same_lane":
        assert lookup is not None and lookup.operation_id == "mlp.gate_product_lookup"
        assert not core and [stage[0] for stage in shifts] == ["mlp.down_quantize.truncate"]
    else:
        assert (shifts, core, lookup) == controls

    expected = [[integer_mlp_oracle(rows, layer.mlp, layer.attention.scale)]]
    control, arm = [await _measure((layer,), [(rows,)], expected, method) for method in (baseline, "projection_product")]
    assert control["outputs_sha256"] == arm["outputs_sha256"]
    if relation == "same_lane":
        assert control["floor_and_lookup_elements"] - arm["floor_and_lookup_elements"] == 18
        assert control["peer_exchanges"] - arm["peer_exchanges"] == 2
    else:
        for metric in ("floor_and_lookup_elements", "opened_ring_elements_per_party", "peer_exchanges"):
            assert control[metric] == arm[metric]
