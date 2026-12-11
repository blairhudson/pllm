"""Checkpoint-free scalar import probe; run under the retained Python -IBS."""

import os
import runpy
import sys
from pathlib import Path


def main():
    launcher, wheel, executable = (Path(value).resolve(strict=True) for value in sys.argv[1:])
    directory = launcher.parent
    runtime = Path(sys.executable).parent.parent
    scalar = runpy.run_path(str(launcher))
    modules = scalar["SCALAR_FIXTURES"]
    assert not modules.intersection(sys.modules)
    assert "site" not in sys.modules and "pytest" not in sys.modules
    scalar["_load_runtime"]("--scalar-controller", str(runtime), str(wheel),
                            scalar["SCALAR_WHEEL"], script=True)

    # Reach the actual lazy import statements before either path can select
    # or read checkpoint data. /dev/null cannot contain an attestation.
    try:
        scalar["_read_attestation"](Path(os.devnull) / "absent")
    except NotADirectoryError:
        pass
    else:
        raise AssertionError("expected nonexistent attestation")
    try:
        scalar["_bind"](())
    except ValueError as error:
        assert str(error) == "qualification attested shape/dtype differs from reviewed semantics"
    else:
        raise AssertionError("expected invalid generated storage input")
    scalar["_scalar_commands"](runtime, wheel, scalar["SCALAR_WHEEL"],
                               executable, scalar["SCALAR_LIBTEST"])

    assert all(Path(sys.modules[name].__file__) == directory / (name + ".py")
               for name in modules)
    assert directory not in {Path(path).resolve() for path in sys.path}
    assert "site" not in sys.modules and "pytest" not in sys.modules
    assert sys.pycache_prefix == "/dev/null"
    print("Verified isolated scalar fixture import closure: " + ", ".join(sorted(modules)))


if __name__ == "__main__":
    main()
