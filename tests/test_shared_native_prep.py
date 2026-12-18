from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from pllm._native import _POINT_PREFIX_MAX_BATCH_KEYS, _PointPrefixExecutor
from pllm.runtime import shared_dpf_native
from pllm.runtime.shared_dpf import DpfReferenceError, PointKeyDealer, PointKeyShare
from pllm.runtime.shared_dpf_native import native_point_preparation, prepare_point_keys


@pytest.mark.parametrize("threads", [1, 4])
def test_native_prefix_matches_same_python_keys_at_every_width(threads):
    dealer = PointKeyDealer("parity")
    cases = [
        (point, dealer.issue(f"{bits}:{point}", point, bits=bits))
        for bits in range(1, 11)
        for point in sorted({0, (1 << bits) // 2, (1 << bits) - 1})
    ]
    expected = [[key._expand_prefix() for key in pair] for _, pair in cases]
    with native_point_preparation(threads=threads):
        for party in (0, 1):
            prepare_point_keys(tuple(pair[party] for _, pair in cases))
    for i, (point, (left, right)) in enumerate(cases):
        assert [left._prefix, right._prefix] == expected[i]
        query = max(0, point - i % 2)
        assert left.less_than_share(query) ^ right.less_than_share(query) == int(query < point)
        for key in (left, right):
            assert key.expanded_bytes == 0
            with pytest.raises(DpfReferenceError, match="consumed"):
                key.less_than_share(query)


def test_opt_in_is_scoped_and_batches_split(monkeypatch):
    dealer = PointKeyDealer("batch")
    keys = tuple(dealer.issue(str(i), i % 4, bits=2)[0]
                 for i in range(_POINT_PREFIX_MAX_BATCH_KEYS + 1))
    expected = [key._expand_prefix() for key in keys]

    def fail_python(_key):
        pytest.fail("native scope called the Python expander")

    with monkeypatch.context() as patch, native_point_preparation():
        patch.setattr(PointKeyShare, "_expand_prefix", fail_python)
        prepare_point_keys(keys)
    assert [key._prefix for key in keys] == expected
    fresh = dealer.issue("default", 1, bits=2)[0]
    with monkeypatch.context() as patch:
        patch.setattr(PointKeyShare, "_expand_prefix", lambda _: bytearray(b"\x05"))
        prepare_point_keys((fresh,))
    assert fresh._prefix == bytearray(b"\x05")


def test_native_parser_refuses_malformed_and_cross_role_records():
    native = _PointPrefixExecutor(2)
    valid = bytes((0, 1, 1)) + b"\xaa" * 32 + b"\x03"
    assert len(native.expand((valid,))[0]) == 1
    bad_batches = (
        (), (valid,) * (_POINT_PREFIX_MAX_BATCH_KEYS + 1),
        (b"\x00",), (valid[:-1],), (valid + b"\x00",), (b"\x02" + valid[1:],),
        (valid[:1] + b"\x00" + valid[2:],), (valid[:1] + b"\x0b" + valid[2:],),
        (valid[:2] + b"\x02" + valid[3:],), (valid[:-1] + b"\x04",),
        (valid, b"\x01" + valid[1:]),
    )
    for batch in bad_batches:
        with pytest.raises(ValueError):
            native.expand(batch)
    with pytest.raises(TypeError):
        native.expand((bytearray(valid),))
    for threads in (0, 9):
        with pytest.raises(ValueError, match="threads"):
            _PointPrefixExecutor(threads)


def test_failed_batch_burns_keys_and_discards_prepared_prefixes():
    dealer = PointKeyDealer("failure")
    keys = tuple(dealer.issue(str(i), 1, bits=1)[0]
                 for i in range(_POINT_PREFIX_MAX_BATCH_KEYS + 1))
    keys[-1]._seed = b"truncated"
    with native_point_preparation(), pytest.raises(DpfReferenceError, match="expansion failed"):
        prepare_point_keys(keys)
    for key in keys:
        assert key.expanded_bytes == 0
        with pytest.raises(DpfReferenceError, match="consumed"):
            key.prepare()


def test_cancel_during_native_preparation_does_not_publish(monkeypatch):
    started, resume = Event(), Event()
    real_executor = _PointPrefixExecutor(1)
    left, _ = PointKeyDealer("cancel").issue("key", 3, bits=3)

    class PausedExecutor:
        def expand(self, records):
            started.set()
            assert resume.wait(5)
            return real_executor.expand(records)

    monkeypatch.setattr(
        shared_dpf_native._NativePointPreparation, "__init__",
        lambda self, _: vars(self).update(_executor=PausedExecutor(), _batch_keys=1),
    )

    def prepare():
        with native_point_preparation():
            prepare_point_keys((left,))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare)
        try:
            assert started.wait(5)
            with pytest.raises(DpfReferenceError, match="being prepared"):
                left.less_than_share(0)
            with pytest.raises(DpfReferenceError, match="already prepared or consumed"):
                left.prepare()
            left.cancel()
        finally:
            resume.set()
        with pytest.raises(DpfReferenceError, match="consumed"):
            future.result(timeout=5)
    assert left.expanded_bytes == 0
    with pytest.raises(DpfReferenceError, match="consumed"):
        left.less_than_share(0)


def test_invalid_identity_does_not_claim_keys_and_failed_query_consumes():
    left, right = PointKeyDealer("role").issue("point", 4, bits=3)
    other, _ = PointKeyDealer("other").issue("point", 2, bits=3)
    with native_point_preparation():
        for second in (right, other):
            with pytest.raises(DpfReferenceError, match="single party and session"):
                prepare_point_keys((left, second))
        prepare_point_keys((left,))
    with pytest.raises(DpfReferenceError, match="out of range"):
        left.less_than_share(8)
    assert left.expanded_bytes == 0
    with pytest.raises(DpfReferenceError, match="consumed"):
        left.less_than_share(0)
