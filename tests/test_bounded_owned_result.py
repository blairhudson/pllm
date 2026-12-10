"""Real child and pipe custody with deterministic host observations."""
import subprocess
import sys
import threading

import psutil
import pytest

from pllm.runtime import benchmark_resources as resources
from test_benchmark_resource_policy import _install_registry_domain, observation, policy


@pytest.mark.parametrize(("source", "expected"), [
    ("os.write(1, b'x' * 4096)", None),
    ("os.write(1, b'x' * 4097); time.sleep(60)", "exceeds byte limit"),
    ("os.write(1, b'x'); time.sleep(60)", "deadline expired"),
    ("os.close(1); time.sleep(60)", "deadline expired"),
    ("os.write(1, b'x' * 4096); sys.exit(3)", "child failed"),
    ("os.write(1, b'x' * 4096)", "observation failed"),
    ("os.write(1, b'x' * 4096)", "owned retirement uncertain"),
])
def test_bounded_owned_result(monkeypatch, source, expected):
    domain = _install_registry_domain(monkeypatch)
    child = None
    communicate_calls = []
    read_sizes = []

    def snapshot():
        if (expected == "observation failed" and child is not None
                and child.stdout.closed and threading.current_thread() is threading.main_thread()):
            return observation(pressure="critical")
        return observation()

    # No successful or failing bounded path may reach Popen.communicate.
    def unexpected(*args, **kwargs):
        communicate_calls.append(True)
        pytest.fail("unbounded capture attempted")

    readv = resources.os.readv

    def read(fd, buffers):
        size = readv(fd, buffers)
        read_sizes.append(size)
        return size

    monkeypatch.setattr(subprocess.Popen, "communicate", unexpected)
    monkeypatch.setattr(resources.os, "readv", read)
    if expected == "owned retirement uncertain":
        close_pipe = resources._LaunchEpisode._close_pipe

        def unconfirmed(owner, index):
            if index == 1:
                owner.pipes[index].close()
                raise OSError("missing close acknowledgement")
            return close_pipe(owner, index)

        monkeypatch.setattr(resources._LaunchEpisode, "_close_pipe", unconfirmed)

    scope = resources.ExecutionResourceScope(policy(), snapshot=snapshot)
    entry = scope._scopefull
    try:
        scope.start()
        child = scope.launch(subprocess.Popen, [
            sys.executable, "-c", "import os, sys, time; " + source,
        ], result_limit=4096)
        owner = entry.launches
        assert owner.birth[0] == child.pid and owner.records["adopt"].action_ack
        assert child.stdin is child.stderr is None
        with pytest.raises(resources.ResourcePolicyViolation, match="requires collect_bounded_result"):
            scope.communicate(child, timeout=1)
        if expected is None:
            assert scope.collect_bounded_result(child, timeout=2) == b"x" * 4096
            with pytest.raises(resources.ResourcePolicyViolation, match="fresh adopted child"):
                scope.collect_bounded_result(child, timeout=2)
            scope._action(entry.records["result"], lambda: None)
            scope.finish()
            scope._success_handoff()
        else:
            timeout = 0.25 if expected == "deadline expired" else 2
            with pytest.raises(resources.ResourcePolicyViolation, match=expected) as failure:
                scope.collect_bounded_result(child, timeout=timeout)
            scope._failure_handoff(failure.value, failure.value)
        assert owner.records["wait"].action_ack
        assert not communicate_calls
        assert sum(read_sizes) <= 4097
        if expected == "exceeds byte limit":
            assert sum(read_sizes) == 4097
        assert child.stdout.closed and not psutil.pid_exists(child.pid)
        assert scope.monitor_joined
        if expected == "owned retirement uncertain":
            assert not owner.physical_complete()
            assert domain["_CONTROLLED_ENTRY"] is entry and entry.state == "QUARANTINED"
        else:
            assert owner.physical_complete()
            assert domain["_CONTROLLED_ENTRY"] is None
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        if scope.thread is not None and scope.thread.is_alive():
            scope.stop_event.set()
            scope.wake_event.set()
            scope.thread.join(timeout=2)
