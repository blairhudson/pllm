from fractions import Fraction as F
from math import ceil, prod

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_repack as repack


@pytest.fixture(scope="module")
def pilot():
    return repack.replay()


def test_physical_and_metadata_scales(pilot):
    profile, _ = pilot
    public = repack.parameters.public_profile()
    a44, a25, a24 = (public.scale(n) for n in (44, 25, 24))
    state = profile.transition
    assert (profile.source_scale, profile.mask_scale, profile.product_scale) == (a44, a25, a44 * a25)
    assert (state.before, state.after) == ((25, 2, 2), (24, 1, 2))
    assert state.big_scale == public.big(25) != profile.product_scale
    assert state.divided_metadata_scale == state.output_scale == a24
    assert profile.correction == F(2251815755279565, 2251799813685248)
    assert -F("1.23e-16") < profile.gain - 1 < -F("1.21e-16")
    assert (profile.moduli[0], profile.moduli[-1]) == tuple(
        prod(prime for prime, _ in public.q[:n]) for n in (24, 44)
    )
    assert state.digits[1] == F(
        25 * 39 * repack.N**2 * prod(prime for prime, _ in public.q[:25]),
        prod(prime for prime, _ in public.p),
    )
    with pytest.raises(ValueError, match="basis/root digest"):
        repack._profile(public._replace(p=public.p[::-1]))


def test_generated_conditional_budget_and_wrap(pilot):
    profile, phases = pilot
    assert [phase.live_slots for phase in phases] == [32768, 40960, 49152]
    assert [phase.rotations for phase in phases] == [(12, 8, 2, 1), (6, 6, 2, 1), (6, 5, 2, 1)]
    assert [phase.pinned_rotations for phase in phases] == [(13, 1), (11, 1), (10, 1)]
    assert [phase.adds for phase in phases] == [7, 5, 5]
    assert [phase.masks for phase in phases] == [7, 4, 4]
    assert [tuple(ceil(x * 10**9) for x in p.magnitudes) for p in phases] == [
        (2081442410, 758471251, 758471251),
        (1275488760, 648339813, 758471251),
        (1587067394, 586662536, 758471251),
    ]
    last = phases[-1].charges
    assert last.live == profile.gain * repack.PILOT
    assert last.drift == abs(profile.gain - 1)
    assert last.leakage == 30 * repack.MASK_ERROR * (repack.KV_CAP + repack.PILOT) * profile.normalized
    denominator = profile.transition.dropped_prime * profile.transition.output_scale
    assert last.switches == 101 * profile.switch_numerator / denominator
    assert last.drops == 3 * F(65536 + 4096 * 500, profile.transition.output_scale)
    assert [ceil(p.charges.total * 10**15) for p in phases] == [8935303175, 9447137083, 9958970991]
    assert last.total < F("9.959e-6") < repack.GATE
    for p, checks in zip(phases, (91, 66, 64), strict=True):
        assert len(p.trace) == checks
        assert [c.towers for c in p.trace[:20]] == list(range(44, 24, -1))
        assert [c.towers for c in p.trace[-3:]] == [25, 24, 24]
        assert min(c.headroom for c in p.trace) == 983


def test_tagged_repeat_wraps_across_physical_replicas():
    term, *_ = repack._repack(4, 4, 0, lambda *_: None)
    assert tuple(term.tags[[0, repack.HALF, repack.ORBIT - repack.HALF]]) == (
        5, repack.PERIOD + 5, 5,
    )
    padded = np.arange(repack.ORBIT) % repack.PERIOD % repack.STRIDE == 16
    assert not term.tags[padded].any()
    with pytest.raises(ValueError, match="overlap|tagged V append"):
        repack._repack(4, 4, 0, lambda *_: None, baby_step=-1)


def test_larger_source_radius_and_stale_gain_fail_gate():
    _, phases = repack.replay(F("8.5e-6"))
    assert phases[1].charges.total < repack.GATE < phases[2].charges.total
    _, stale = repack.replay(compensate=False)
    assert stale[-1].charges.drift > F("7e-6")
    assert stale[-1].charges.total > repack.GATE
    with pytest.raises(ValueError, match="exact nonnegative"):
        repack.replay(8.4e-6)
