"""Verify exact-wheel provenance for the generated quote runbook."""

import argparse
import json
import sys
from importlib.metadata import distribution
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("environment", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--darwin-telemetry", action="store_true")
    args = parser.parse_args()
    fixture = args.fixture.resolve(strict=True)
    environment = args.environment.resolve(strict=True)
    archive = args.archive.resolve(strict=True)
    if (Path(sys.prefix).resolve() != environment
            or Path(sys.executable) != environment / "bin/python"):
        parser.error("Python is not the requested isolated interpreter")
    sys.path[0] = str(fixture)

    import numpy
    import pllm
    import psutil
    import run_supervised_quote
    import supervised_quote
    from pllm import _native
    from pllm.runtime import _authenticated_safetensors, benchmark_memory, benchmark_resources

    wheel = distribution("pllm.run")
    if json.loads(wheel.read_text("direct_url.json"))["url"] != archive.as_uri():
        parser.error("PLLM distribution was not installed from the requested wheel")
    installed = {wheel.locate_file(entry).resolve() for entry in wheel.files}
    for module in (pllm, _native, _authenticated_safetensors, benchmark_memory, benchmark_resources):
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(environment) or origin not in installed:
            parser.error(f"{module.__name__} is not from the installed wheel: {origin}")
        print(origin)
    for module in (run_supervised_quote, supervised_quote):
        if Path(module.__file__).resolve().parent != fixture:
            parser.error(f"{module.__name__} is not from the frozen fixture directory")

    policy = supervised_quote.estimated_continuation_resource_policy()
    limits = (policy.launch_available_bytes, policy.ongoing_available_bytes,
              policy.aggregate_rss_bytes, policy.allowed_swap_growth_bytes)
    if limits != (5 << 30, 1 << 30, 8 << 30, 0):
        parser.error("unexpected generated quote resource limits")
    if args.darwin_telemetry:
        sample = benchmark_memory.host_memory()
        if sample.availability_source != "macos_mach_dispatch_v2" or sample.pressure != "normal":
            parser.error("live Darwin memory preflight failed")
        print(numpy.__version__, psutil.__version__, policy, sample)
    print(f"Verified wheel origins: {environment}")


if __name__ == "__main__":
    main()
