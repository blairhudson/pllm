import pytest

from examples.benchmarks.qwen_sigma_masked_projection import validate_round_batch_report


@pytest.mark.parametrize(
    ("rows", "lanes", "sizes", "exchanges", "waits"),
    [(7, 513, [19, 2], 231, 22), (1, 4864, [19], 209, 11)],
    ids=["prefill-cross-row-tail", "decode"],
)
def test_trained_probe_requires_requested_batch_and_observed_waits(
    rows, lanes, sizes, exchanges, waits
):
    report = {
        "execution": "local_separate_process_round_batch",
        "projection_batch_width": 19,
        "projection_batch_sizes": sizes,
        "projection_logical_exchanges": exchanges,
        "projection_sequential_waits": waits,
        "peer_rounds": waits + 1,
    }
    validate_round_batch_report(report, 19, rows, lanes)
    for field, incorrect in (
        ("projection_batch_width", 8),
        ("projection_batch_sizes", [sum(sizes) - 1, 1]),
        ("projection_logical_exchanges", waits),
        ("projection_sequential_waits", exchanges),
        ("peer_rounds", waits),
    ):
        with pytest.raises(RuntimeError, match="unexpected projection schedule or observed waits"):
            validate_round_batch_report({**report, field: incorrect}, 19, rows, lanes)
