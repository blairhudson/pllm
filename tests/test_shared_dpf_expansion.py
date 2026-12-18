import pytest

from pllm.runtime import shared_dpf
from pllm.runtime.shared_dpf import DpfReferenceError, PointKeyDealer, pack_bit_shares


@pytest.mark.parametrize("bits", [1, 2, 4, 5, 8, 9, 10])
def test_tree_preserves_every_packed_suffix_bit_for_each_party(bits: int) -> None:
    size = 1 << bits
    dealer = PointKeyDealer("packed-parity")
    for point in sorted({0, size // 2, size - 1}):
        for key in dealer.issue(str(point), point, bits=bits):
            suffix = [0] * size
            running = 0
            for index in reversed(range(size)):
                running ^= key._eval_leaf(index)
                suffix[index] = running
            key.prepare()
            assert key._prefix == pack_bit_shares(tuple(suffix))
            query = max(0, point - 1)
            assert key.less_than_share(query) == suffix[query + 1]
            assert key.expanded_bytes == 0


@pytest.mark.parametrize("bits", [1, 8, 10])
def test_tree_stretches_each_internal_node_once_and_online_uses_no_prg(
    monkeypatch: pytest.MonkeyPatch, bits: int,
) -> None:
    size = 1 << bits
    keys = PointKeyDealer("work-count").issue("compare", size - 1, bits=bits)
    stretch, leaf = shared_dpf._stretch, shared_dpf._leaf
    stretches = leaves = 0

    def count_stretch(seed):
        nonlocal stretches
        stretches += 1
        return stretch(seed)

    def count_leaf(seed):
        nonlocal leaves
        leaves += 1
        return leaf(seed)

    monkeypatch.setattr(shared_dpf, "_stretch", count_stretch)
    monkeypatch.setattr(shared_dpf, "_leaf", count_leaf)
    for party, key in enumerate(keys, start=1):
        key.prepare()
        assert (stretches, leaves) == (party * (size - 1), party * size)
        with pytest.raises(DpfReferenceError, match="already prepared"):
            key.prepare()
    assert keys[0].less_than_share(size - 2) ^ keys[1].less_than_share(size - 2) == 1
    assert (stretches, leaves) == (2 * (size - 1), 2 * size)


def test_partial_expansion_failure_burns_only_failed_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = PointKeyDealer("fault").issue("compare", 3, bits=4)
    leaf = shared_dpf._leaf
    calls = 0

    def fail_third_leaf(seed):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("injected expansion failure")
        return leaf(seed)

    with monkeypatch.context() as patch:
        patch.setattr(shared_dpf, "_leaf", fail_third_leaf)
        with pytest.raises(RuntimeError, match="injected expansion failure"):
            first.prepare()
    assert calls == 3
    assert first.expanded_bytes == 0
    with pytest.raises(DpfReferenceError, match="already prepared or consumed"):
        first.prepare()
    with pytest.raises(DpfReferenceError, match="already consumed"):
        first.less_than_share(0)
    second.prepare()
    assert second.expanded_bytes == 2
    second.cancel()
    assert second.expanded_bytes == 0


def test_cancel_during_expansion_prevents_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = PointKeyDealer("cancel").issue("compare", 3, bits=4)
    stretch = shared_dpf._stretch

    def cancel_on_stretch(seed):
        assert key.expanded_bytes == 0
        key.cancel()
        return stretch(seed)

    monkeypatch.setattr(shared_dpf, "_stretch", cancel_on_stretch)
    with pytest.raises(DpfReferenceError, match="already consumed"):
        key.prepare()
    assert key.expanded_bytes == 0
    with pytest.raises(DpfReferenceError, match="already consumed"):
        key.less_than_share(0)


def test_invalid_query_after_prepare_retires_expansion() -> None:
    key, _ = PointKeyDealer("bad-query").issue("compare", 3, bits=4)
    key.prepare()
    with pytest.raises(DpfReferenceError, match="out of range"):
        key.less_than_share(16)
    assert key.expanded_bytes == 0
    with pytest.raises(DpfReferenceError, match="already consumed"):
        key.less_than_share(0)
