"""Local synthetic serial/batch comparison over FuseFSS and PUMA peer sockets."""

import argparse
import json
import subprocess


def run(binary, count, byte_limit, *, admission_error=None):
    command = [binary, "--process-round-batch", str(count), str(byte_limit)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    if admission_error is not None:
        expected = f'Error: "{admission_error}"'
        if result.returncode != 1 or result.stdout or result.stderr.strip() != expected:
            raise RuntimeError(
                f"{command}: expected {expected!r} and no stdout; "
                f"got exit {result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
            )
        return None
    if result.returncode:
        raise RuntimeError(f"{command}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def compare(binary, tile_key, output_key, round_key, bytes_key, admission_error):
    ceiling = 8 << 20
    serial = run(binary, 1, ceiling)
    unit = serial["singleton_live_quote_bytes"]
    counted = run(binary, 2, ceiling)
    byte_limited = run(binary, 5, 2 * unit)
    run(binary, 5, unit - 1, admission_error=admission_error)
    if serial[tile_key] != [1] * 5:
        raise RuntimeError(f"serial geometry: {serial}")
    for report in (counted, byte_limited):
        if report[tile_key] != [2, 2, 1] or report[output_key] != serial[output_key]:
            raise RuntimeError(f"geometry or exact output differs: {report}")
        if not (report[round_key] < serial[round_key] and report[bytes_key] < serial[bytes_key]):
            raise RuntimeError(f"rounds or bytes did not fall: {report}")
    return {"serial": serial, "count_limited": counted, "byte_limited": byte_limited}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusefss", required=True, help="path to fusefss_silu example executable")
    parser.add_argument("--puma", required=True, help="path to puma_softmax_probe example executable")
    args = parser.parse_args()
    fusefss = compare(
        args.fusefss,
        "gates_per_batch",
        "outputs",
        "peer_rounds",
        "peer_frame_bytes",
        "FuseFSS batch cannot admit one gate",
    )
    puma = compare(
        args.puma,
        "rows_per_batch",
        "output",
        "mesh_exchanges_including_setup_and_barriers",
        "peer_socket_bytes",
        "PUMA batch cannot admit one row",
    )
    print(json.dumps({"link": "local Unix sockets", "fusefss": fusefss, "puma": puma}, indent=2))


if __name__ == "__main__":
    main()
