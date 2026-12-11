"""Checkpoint-free provenance check for the NEXUS SEAL worker and evaluator."""

from hashlib import sha256
from importlib.machinery import ExtensionFileLoader, SourceFileLoader
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys
from sysconfig import get_path


SERIAL_PROVIDER_SHA256 = "a30911ea061460fa8e9ce86c32fbd6641a04354795d8bfe9fe446a3ad368cee6"


def verify(module, path, digest, loader_type):
    spec = find_spec(module)
    if (spec is None or spec.origin != str(path) or type(spec.loader) is not loader_type
            or spec.loader.path != str(path) or spec.loader.name != module):
        raise ValueError(f"wrong origin or loader for {module}")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong content for {module}")


def check(role, site, *, serial_heads=False):
    source = Path.cwd() / "python"
    base, provider_hash = {
        "controller": (source, "93511a97d4840d777256cc75c9503e7f187f1af899a1444a61c53c50a1de0c89"),
        "evaluator": (site, "8373cfce75cf9ff47cb01ab2f59220952e40cbdac7425c36f156a6eb3e39efb4"),
    }[role]
    if serial_heads:
        provider_hash = SERIAL_PROVIDER_SHA256
        if version("tenseal") != "0.3.17":
            raise ValueError("wrong TenSEAL version")
    if (sys.flags.isolated != (role == "evaluator") or not sys.dont_write_bytecode
            or sys.pycache_prefix != "/dev/null" or not Path("/dev/null").is_char_device()):
        raise ValueError("wrong role or bytecode-cache mode")
    verify("pllm.runtime.ckks_provider", base / "pllm/runtime/ckks_provider.py",
           provider_hash, SourceFileLoader)
    verify("pllm._native", base / "pllm/_native.abi3.so",
           "3c85c3f22afbc3dc6734fc771b0a0fc781d38eb5e61badeefb3295d59a00659f", ExtensionFileLoader)
    verify("_sealapi_cpp", site / "_sealapi_cpp.cpython-313-darwin.so",
           "218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14", ExtensionFileLoader)
    for helper in ("ckks_reference", "ckks_diagonal_attention", "ckks_diagonal_chain",
                   "ckks_interleaved_cache", "ckks_softmax", "framing", "seal_frames"):
        relative = Path("pllm/runtime") / (helper + ".py")
        verify("pllm.runtime." + helper, base / relative,
               sha256((source / relative).read_bytes()).hexdigest(), SourceFileLoader)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serial-evaluator":
        check("evaluator", Path(get_path("purelib")), serial_heads=True)
        from pllm.runtime.ckks_provider import _main

        raise SystemExit(_main(int(sys.argv[2])))
    if len(sys.argv) != 3 and sys.argv[3:] != ["--serial-heads"]:
        raise SystemExit("expected ROLE SITE [--serial-heads] or --serial-evaluator FD")
    check(sys.argv[1], Path(sys.argv[2]), serial_heads=sys.argv[3:] == ["--serial-heads"])
