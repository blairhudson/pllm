"""Resource policies shared by FuseFSS benchmark and generated qualification."""

from dataclasses import replace

from pllm._benchmark_contract import BenchmarkResourcePolicy, RESOURCE_AVAILABILITY


def trained_resource_policy():
    return BenchmarkResourcePolicy(
        launch_available_bytes=24 << 30, ongoing_available_bytes=16 << 30,
        aggregate_rss_bytes=8 << 30, allowed_swap_growth_bytes=0,
        interval_seconds=0.1, availability_identity=RESOURCE_AVAILABILITY,
    )


def estimated_continuation_resource_policy():
    """Workload-priced floors for the pinned literal 1+2 benchmark."""
    # The native 25%-margined topology estimate is 4,107,871,120 bytes.
    # Fund the 256 MiB oracle and round up to 5 GiB (~0.92 GiB extra).
    # The oracle retires before the topology starts. A 1 GiB ongoing floor
    # independently covers the native 821,574,224-byte margin (~0.24 GiB extra).
    return replace(trained_resource_policy(),
                   launch_available_bytes=5 << 30, ongoing_available_bytes=1 << 30)
