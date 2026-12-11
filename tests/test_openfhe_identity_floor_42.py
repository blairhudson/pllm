import hashlib

import numpy as np
import pytest

from examples.benchmarks import openfhe_identity_floor_42 as identity, openfhe_post_mlp_42 as composed
from examples.benchmarks import openfhe_refresh_roles as roles


def test_identity_fixture_matches_frozen_residual_and_clear_rms_slots():
    _, operands = identity.fixture()
    data, plan, expected, _ = composed.fixture()
    assert hashlib.sha256(data).hexdigest() == "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
    assert hashlib.sha256(plan).hexdigest() == "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"
    assert np.stack([phase[0] for phase in operands]).astype("<f8").tobytes() == data
    assert np.array_equal(np.stack([phase[1] for phase in operands]), expected[:, 0])
    assert [hashlib.blake2b(phase.tobytes(), digest_size=32).hexdigest() for phase in operands] == [
        "ac778963e0d11e6196db7d74bc69c2dea4565877318ca0eaa404c02bae687eb1",
        "d74804f2fda843259109fe8891b46ec5a6de1f5b7639225696b9f27dc069696a",
    ]


def test_identity_error_components_separate_parallel_orthogonal_and_padding():
    expected = np.zeros((identity.WIDTH, identity.STRIDE))
    expected[0, :identity.ROWS] = 2
    actual = expected.copy()
    actual[0, 0] = 1
    actual[1, 1] = 2
    actual[2, identity.ROWS] = -4
    stats = identity.error_components(actual, expected)
    assert stats["signed_parallel_per_row"] == [-0.5, 0, 0, 0]
    assert stats["orthogonal_relative_l2_per_row"] == [0, 1, 0, 0]
    assert stats["relative_l2_per_row"] == [0.5, 1, 0, 0]
    assert stats["padding_max_abs"] == 4
    assert stats["padding_rms"] == pytest.approx(4 / np.sqrt(identity.WIDTH * (identity.STRIDE - identity.ROWS)))


def test_identity_rejects_nonfinite_and_truncated_outputs():
    gamma, (expected, _) = identity.fixture()
    with pytest.raises(ValueError):
        identity.compare(expected.tobytes()[:-8], expected, gamma)
    actual = expected.copy()
    actual[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        identity.compare(actual.tobytes(), expected, gamma)


@pytest.mark.parametrize("option", [{"packed_plan": b""}, {"post_mlp_42": True}, {"reduced": True}, {"unary": True}])
def test_identity_mode_refuses_composed_flags_before_launch(monkeypatch, option):
    monkeypatch.setattr(roles.sys, "platform", "darwin")
    with pytest.raises(ValueError):
        roles.run_roles(
            None, b"", identity_floor_42=True, resources=object(), continuation_evaluator_threads=1, **option,
        )


def test_live_identity_preserves_each_fresh_role_pair(monkeypatch):
    calls = []
    resource_scope = object()

    def launch(probe, payload, **settings):
        calls.append(hashlib.sha256(payload).hexdigest())
        assert settings["identity_floor_42"] and settings["resources"] is resource_scope
        assert "packed_plan" not in settings
        return payload

    def supervise(measure, quote, *, stage_report):
        assert quote["estimated_peak_bytes"] < roles.REFRESH_RSS_CAP
        assert quote["evaluation_keys"] == 0
        return measure(resource_scope)

    monkeypatch.setattr(identity, "run_roles", launch)
    monkeypatch.setattr(identity, "supervise_ckks_control", supervise)
    report = identity.live(None)
    assert calls == [r["fixture_sha256"] for r in report["runs"]]
    assert calls[:2] == calls[2:] and calls[0] != calls[1]
    assert [(r["replicate"], r["fixture_phase"]) for r in report["runs"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(r["clear_rms_at_terminal"]["relative_l2_per_row"] == [0, 0, 0, 0] for r in report["runs"])
