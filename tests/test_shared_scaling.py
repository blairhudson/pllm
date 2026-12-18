from dataclasses import asdict, replace

import numpy as np
import pytest

from pllm.metrics import shared_scaling_probe
from pllm.metrics.shared_layer_probe import _oracle
from pllm.metrics.shared_scaling_probe import run_shared_scaling_probe, scaling_fixture
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_mpc import ReferenceDealer


@pytest.mark.parametrize("decisions", [2, 16])
def test_scaling_baseline_preserves_sustained_fixture(decisions):
    reference, reference_prompt = sustained_fixture(decisions=decisions, score_method="zero_square")
    plan, prompt = scaling_fixture(width=4, depth=2, decisions=decisions)
    np.testing.assert_equal(asdict(plan), asdict(reference))
    np.testing.assert_array_equal(prompt, reference_prompt)
    assert plan.schedule() == reference.schedule()


@pytest.mark.parametrize(("width", "depth"), [(8, 2), (16, 2), (4, 4), (4, 8)])
def test_scaling_fixture_exercises_attention_mlp_and_kv(width, depth):
    plan, prompt = scaling_fixture(width=width, depth=depth)
    # Evaluate the supplied prompt and both candidate embeddings in a causal prefix.
    hidden = np.concatenate((prompt, plan.feedback.embeddings[None]), axis=1)
    for layer in plan.feedback.layers:
        assert layer.attention.width == width // 2
        assert layer.attention.kv_heads == 1
        assert layer.mlp.gate.shape == (3 * width // 2, width)
        skip_only = replace(layer, mlp=replace(layer.mlp, down=np.zeros_like(layer.mlp.down)))
        residual, _, _ = _oracle(skip_only, hidden, check_decode=False)
        updated, key, value = _oracle(layer, hidden, check_decode=False)
        assert np.any(residual != hidden)  # Actual quantized attention delta.
        assert np.any(updated != residual)  # Actual quantized MLP delta.
        assert np.any(key[:, :, 1:] != key[:, :, :1])
        assert np.any(value[:, :, 1:] != value[:, :, :1])
        hidden = updated


@pytest.mark.asyncio
@pytest.mark.parametrize("quotes_only", [True, False])
async def test_scaling_sweep_preflights_both_horizons_before_material(monkeypatch, quotes_only):
    measured = []

    def fail_issue(*args, **kwargs):
        pytest.fail("stock quote issued material")

    async def measure(link, plan, prompt, *, truncation, native_threads):
        assert plan.decisions == 2
        assert plan.lookahead and truncation == "budgeted" and native_threads == 4
        assert link.latency_ms == 15
        measured.append((prompt.shape[-1], len(plan.feedback.layers)))
        return {"checked": True}

    monkeypatch.setattr(ReferenceDealer, "split", fail_issue)
    monkeypatch.setattr(ReferenceDealer, "fss_truncation_masks", fail_issue)
    monkeypatch.setattr(ReferenceDealer, "multiplication_triples", fail_issue)
    monkeypatch.setattr(shared_scaling_probe, "measure_sustained_arm", measure)
    report = await run_shared_scaling_probe(quotes_only=quotes_only)
    cases = {(row["width"], row["depth"]): row["quotes"] for row in report["cases"]}
    admitted_pairs = [(4, 2), (8, 2), (16, 2), (4, 4), (4, 8)]
    assert measured == ([] if quotes_only else admitted_pairs)
    assert list(cases) == [(4, 2), (8, 2), (16, 2), (32, 2), (64, 2), (128, 2), (4, 4), (4, 8)]
    assert cases[4, 2]["16"]["status"] == "stock_admitted"
    for shape in admitted_pairs[1:]:
        quote = cases[shape]["16"]
        assert quote["status"] == "refused"
        assert quote["floor_elements"] > 16_384
        assert quote["reason"] == "exact session aggregate opening budget exceeded"
    for width in (32, 64, 128):
        for quote in cases[width, 2].values():
            assert quote["status"] == "refused"
            assert quote["reason"].endswith("RMSNorm staircase sum exceeds its supported domain")
