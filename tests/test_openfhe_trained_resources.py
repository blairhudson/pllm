import errno
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from pllm.runtime._fss_resource_policy import trained_resource_policy
from pllm.runtime.benchmark_resources import supervise_benchmark
from test_openfhe_trained_admission import tiny_generated_shape
from test_qwen_bumblebee_trained_key import admitted_darwin


_FIXTURE_EVALUATOR = """
import os
import sys

scratch = int(sys.argv[1])
spool = os.open("fixture-spool", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=scratch)
os.unlink("fixture-spool", dir_fd=scratch)
os.write(spool, b"fixture ciphertext")
assert os.fstat(spool).st_nlink == 0
os.write(1, b"R")
assert os.read(0, 1) == b"D"
os.close(spool)
"""


def test_trained_k4_disk_check_uses_available_blocks_on_scratch_fd(tmp_path, tiny_generated_shape, monkeypatch):
    from examples.benchmarks.openfhe_trained_admission import trained_k4_admission_quote

    floor = trained_k4_admission_quote(tiny_generated_shape)["scratch"]["minimum_free_bytes_after_staging"]
    resources = SimpleNamespace()
    with roles._generated_q54_scratch(tmp_path, resources) as fd:
        block = 4096
        space = SimpleNamespace(f_frsize=block, f_bsize=block * 4, f_bavail=floor // block,
                                f_bfree=floor // block + 100)

        def snapshot(observed_fd):
            assert observed_fd == fd
            return space

        monkeypatch.setattr(roles.os, "fstatvfs", snapshot)
        roles._check_generated_q54_disk(fd, floor)
        space.f_bavail -= 1
        with pytest.raises(ValueError, match="insufficient temporary disk"):
            roles._check_generated_q54_disk(fd, floor)


@pytest.mark.parametrize("dirty", [False, True], ids=["exact-exit", "abort-reap"])
def test_trained_k4_fixture_scratch_retires_after_owned_role(tmp_path, admitted_darwin, dirty):
    sentinel = tmp_path / "not-owned"
    sentinel.write_bytes(b"keep")
    deadline = time.monotonic() + 60
    published = []

    # Same lifetime ordering as benchmark_check: keep private storage alive
    # until the supervisor finishes exact exit or abort/reap.
    with TemporaryDirectory(dir=tmp_path, prefix="trained-k4-fixture-") as work:
        workspace = Path(work)
        scratch = workspace / "scratch"
        scratch.mkdir(mode=0o700)
        plan = workspace / "provider"
        plan.write_bytes(b"fixture provider")
        release_read, release_write = os.pipe()
        ready_read, ready_write = os.pipe()

        def measure(resources):
            nonlocal child, scratch_fd
            work_deadline = resources.work_deadline(deadline)
            with roles._generated_q54_scratch(scratch, resources) as scratch_fd:
                assert stat.S_IMODE(os.fstat(scratch_fd).st_mode) == 0o700
                assert os.fstat(scratch_fd).st_ino == scratch.stat().st_ino
                upstream._require_empty_q54_scratch(scratch_fd, "trained fixture")
                child = resources.launch(
                    subprocess.Popen, [sys.executable, "-S", "-c", _FIXTURE_EVALUATOR, str(scratch_fd)],
                    stdin=release_read, stdout=ready_write, stderr=subprocess.DEVNULL,
                    pass_fds=(scratch_fd,), exact_exit_deadline=work_deadline,
                )
                assert select.select([ready_read], [], [], resources.remaining(work_deadline))[0]
                assert os.read(ready_read, 1) == b"R"
                # Listing is empty even while the child owns an unlinked spool.
                upstream._require_empty_q54_scratch(scratch_fd, "trained fixture")
                assert resources.acknowledge_child_exit(child, deadline=work_deadline) is None
                if dirty:
                    (scratch / "partial-spool").write_bytes(b"fixture partial write")
                    upstream._require_empty_q54_scratch(scratch_fd, "trained fixture")
                os.write(release_write, b"D")
                while (exit_code := resources.acknowledge_child_exit(child, deadline=work_deadline)) is None:
                    resources.check(deadline=work_deadline)
                    time.sleep(min(0.01, resources.remaining(work_deadline)))
                assert exit_code == 0
                upstream._require_empty_q54_scratch(scratch_fd, "trained fixture")
            return {"retired": True}

        child = scratch_fd = None
        try:
            def run():
                return supervise_benchmark(
                    measure, trained_resource_policy(), quote={}, deadline=deadline,
                    stage_report=lambda report: published.append(report["retired"]) or report,
                )

            if dirty:
                with pytest.raises(ValueError, match="scratch is not empty"):
                    run()
                assert child.returncode in (-signal.SIGTERM, -signal.SIGKILL)
                assert (scratch / "partial-spool").is_file()
                assert not published
            else:
                assert run()["retired"]
                assert child.returncode == 0
                assert published == [True]
            assert plan.is_file()
            with pytest.raises(OSError) as closed:
                os.fstat(scratch_fd)
            assert closed.value.errno == errno.EBADF
        finally:
            for fd in (release_read, release_write, ready_read, ready_write):
                os.close(fd)

    assert not workspace.exists()
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"keep"
