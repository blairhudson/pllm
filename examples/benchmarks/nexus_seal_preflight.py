"""Preliminary NEXUS host gate, before starting the monitored controller."""

from shutil import disk_usage
from tempfile import gettempdir
from time import sleep


FLOOR = 11_272_057_760
SERIAL_FLOOR = 11_291_728_800


def check(quote, read_scratch_free, snapshot, wait, *, serial_heads=False):
    floor = SERIAL_FLOOR if serial_heads else FLOOR
    if quote["launch_available_bytes"] != floor:
        raise SystemExit("NEXUS preliminary refusal: reason=quote")
    scratch_floor = quote["temporary_frame_cache_and_disk_bytes"]
    scratch_free = read_scratch_free()
    if scratch_free < scratch_floor:
        raise SystemExit(f"NEXUS preliminary refusal: reason=scratch free_bytes={scratch_free} "
                         f"required_bytes={scratch_floor}")
    baseline = snapshot()
    for index in range(1, 6):
        sample = snapshot()
        # host_snapshot validates the pressure enum and unsigned 64-bit counters.
        pressure = sample["pressure"]
        available = sample["available_estimate_bytes"]
        swap_delta = sample["swap_used_bytes"] - baseline["swap_used_bytes"]
        swapout_delta = sample["swapout_pages"] - baseline["swapout_pages"]
        reasons = [name for name, refused in (
            ("pressure", pressure != "normal"),
            ("available", available < floor),
            ("swap_used_growth", swap_delta > 0),
            ("swapouts_changed", swapout_delta != 0),
        ) if refused]
        if reasons:
            raise SystemExit(f"NEXUS preliminary refusal: reason={','.join(reasons)} sample={index} "
                             f"available_bytes={available} required_bytes={floor} pressure={pressure} "
                             f"swap_used_delta_bytes={swap_delta} swapout_delta_pages={swapout_delta}")
        wait(0.25)


if __name__ == "__main__":
    import argparse

    from examples.benchmarks.qwen_thor_diagonal_attention import nexus_resource_quote
    from pllm.runtime.host_swap import host_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-heads", action="store_true")
    args = parser.parse_args()
    check(nexus_resource_quote(serial_heads=args.serial_heads),
          lambda: disk_usage(gettempdir()).free, host_snapshot, sleep, serial_heads=args.serial_heads)
