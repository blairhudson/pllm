"""Real SQLite definitions for the dormant trusted-local withdrawal core.

These tests cover private same-process topology debit custody, not deployment
custody, rollback protection, cross-exec transfer, funded ingress or activation.
"""
import copy
import os
import pickle
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import threading

import pytest

from pllm.runtime import _operator_source_work as work


def _fixture(tmp_path, initial=20):
    path = tmp_path / "account.sqlite"
    identity = work._provision_account(path, initial)
    return path, identity, work._OperatorController(path, identity)


def _pending(controller, amount=7, lengths=(3, 8)):
    parent = object()
    launch = controller.launch(parent, lengths)
    approval = controller.approve(launch, parent, lengths, amount)
    return launch, parent, approval, lengths, amount


def _issue(controller, pending):
    launch, parent, approval, lengths, amount = pending
    return controller.issue(launch, parent, approval, lengths, amount)


def _consume(controller, seat, pending):
    launch, parent, _, lengths, amount = pending
    return controller.consume(seat, launch, parent, lengths, amount)


def _row(path):
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT * FROM account").fetchall()
    finally:
        connection.close()


def test_finite_account_chosen_work_and_one_use(tmp_path):
    path, identity, controller = _fixture(tmp_path)
    assert len(identity) == 64
    assert os.stat(path).st_mode & 0o777 == 0o600
    pending = _pending(controller, amount=7, lengths=(100, 200))
    seat = _issue(controller, pending)
    assert _row(path) == [(1, identity, 20, 13, 1)]
    assert _consume(controller, seat, pending) == 7  # Not 100, 200, or a cap.
    with pytest.raises(work._SourceWorkError):
        _consume(controller, seat, pending)
    with pytest.raises(work._SourceWorkError):
        _issue(controller, pending)
    assert _row(path) == [(1, identity, 20, 13, 1)]


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.0, float("inf"),
                                   float("nan"), "7", None, 1 << 63])
def test_initial_and_chosen_work_require_exact_finite_positive_int(tmp_path, bad):
    with pytest.raises(work._SourceWorkError):
        work._provision_account(tmp_path / "bad.sqlite", bad)
    assert not (tmp_path / "bad.sqlite").exists()
    path, _, controller = _fixture(tmp_path)
    parent = object()
    launch = controller.launch(parent, (3,))
    with pytest.raises(work._SourceWorkError):
        controller.approve(launch, parent, (3,), bad)
    assert _row(path)[0][3:] == (20, 0)


@pytest.mark.parametrize("lengths", [(), [], [3], (True,), (0,), (-1,), (1.0,),
                                        (1 << 63,), (3, 3), tuple(range(1, 1026))])
def test_lengths_require_exact_finite_bounded_tuple(tmp_path, lengths):
    _, _, controller = _fixture(tmp_path)
    with pytest.raises(work._SourceWorkError):
        controller.launch(object(), lengths)


def test_provisioning_is_explicit_exclusive_random_and_existing_only(tmp_path):
    path, identity, _ = _fixture(tmp_path)
    with pytest.raises(FileExistsError):
        work._provision_account(path, 500)
    other_id = work._provision_account(tmp_path / "other.sqlite", 20)
    assert other_id != identity
    with pytest.raises(work._SourceWorkError):
        work._OperatorController(path, other_id)
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        work._OperatorController(missing, identity)
    assert not missing.exists()


def test_issue_never_recreates_deleted_account(tmp_path):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    path.unlink()
    with pytest.raises(sqlite3.OperationalError):
        _issue(controller, pending)
    assert not path.exists()
    with pytest.raises(work._SourceWorkError):
        _issue(controller, pending)


@pytest.mark.parametrize("field,replacement", [
    (0, object.__new__(work._Launch)), (1, object()),
    (2, object.__new__(work._Approval)), (3, (8, 3)), (4, 8), (4, True),
])
def test_impersonation_or_changed_binding_burns_both_before_sql(
        tmp_path, monkeypatch, field, replacement):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    changed = list(pending)
    changed[field] = replacement

    def forbidden(*args):
        raise AssertionError("SQL reached before exact binding refusal")

    with monkeypatch.context() as scoped:
        scoped.setattr(work, "_connect", forbidden)
        with pytest.raises(work._SourceWorkError):
            _issue(controller, changed)
        with pytest.raises(work._SourceWorkError):
            _issue(controller, pending)
    assert _row(path)[0][3:] == (20, 0)


def test_only_one_pending_and_no_actor_or_cap_authority(tmp_path):
    _, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    launch, parent, _, lengths, amount = pending
    with pytest.raises(work._SourceWorkError, match="pending"):
        controller.approve(launch, parent, lengths, amount)
    with pytest.raises(work._SourceWorkError, match="live"):
        controller.launch(object(), lengths)
    with pytest.raises(TypeError):
        controller.approve(launch, parent, lengths, amount, actor="operator")
    with pytest.raises(TypeError):
        controller.issue(launch, parent, pending[2], lengths, cap=amount)
    with pytest.raises(TypeError):
        work._Seat()


def test_foreign_controller_and_restart_cannot_recover_seat(tmp_path):
    path, identity, controller = _fixture(tmp_path)
    pending = _pending(controller)
    seat = _issue(controller, pending)
    foreign = work._OperatorController(path, identity)
    with pytest.raises(work._SourceWorkError):
        _consume(foreign, seat, pending)
    with pytest.raises(work._SourceWorkError):
        _consume(controller, object.__new__(work._Seat), pending)
    controller.close()
    with pytest.raises(work._SourceWorkError):
        _consume(controller, seat, pending)
    assert _row(path)[0][3:] == (13, 1)


def test_objects_neither_copy_nor_serialize(tmp_path):
    _, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    seat = _issue(controller, pending)
    for value in (controller, pending[0], pending[2], seat):
        for operation in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                operation(value)


def test_pid_checked_before_any_inherited_lock(tmp_path, monkeypatch):
    _, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    seat = _issue(controller, pending)

    class PoisonLock:
        def __enter__(self):
            raise AssertionError("inherited lock reached")

    controller._lock = PoisonLock()
    monkeypatch.setattr(work.os, "getpid", lambda: controller._pid + 1)
    for operation in (lambda: controller.launch(object(), (3,)),
                      lambda: controller.approve(pending[0], pending[1], (3, 8), 7),
                      lambda: _issue(controller, pending),
                      lambda: _consume(controller, seat, pending), controller.close):
        with pytest.raises(work._SourceWorkError, match="process"):
            operation()


def test_two_real_connections_race_same_generation_exactly_one_debit(tmp_path):
    path, identity, left = _fixture(tmp_path)
    right = work._OperatorController(path, identity)
    requests = [(left, _pending(left)), (right, _pending(right))]
    barrier = threading.Barrier(2)

    def withdraw(pair):
        controller, pending = pair
        barrier.wait(timeout=5)
        try:
            return _issue(controller, pending)
        except work._SourceWorkError as exc:
            assert "stale" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(withdraw, requests))
    assert sum(result is not None for result in results) == 1
    assert _row(path) == [(1, identity, 20, 13, 1)]
    for controller, pending in requests:
        with pytest.raises(work._SourceWorkError):
            _issue(controller, pending)


def test_insufficient_and_exact_exhaustion_no_refund(tmp_path):
    path, identity, controller = _fixture(tmp_path, initial=7)
    pending = _pending(controller, amount=8)
    with pytest.raises(work._SourceWorkError, match="insufficient"):
        _issue(controller, pending)
    with pytest.raises(work._SourceWorkError):
        _issue(controller, pending)
    seat = _issue(controller, _pending(controller, amount=7))
    del seat  # Abandonment does not replenish the account.
    controller.close()
    restarted = work._OperatorController(path, identity)
    with pytest.raises(work._SourceWorkError, match="insufficient"):
        _issue(restarted, _pending(restarted, amount=1))
    assert _row(path) == [(1, identity, 7, 0, 1)]


def test_failed_seat_consumption_is_terminal_without_refund(tmp_path):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    seat = _issue(controller, pending)
    changed = list(pending)
    changed[1] = object()
    with pytest.raises(work._SourceWorkError):
        _consume(controller, seat, changed)
    with pytest.raises(work._SourceWorkError):
        _consume(controller, seat, pending)
    assert _row(path)[0][3:] == (13, 1)


def test_singleton_schema_and_corrupt_extra_row_refusal(tmp_path):
    path, identity, controller = _fixture(tmp_path)
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO account VALUES (2, ?, 20, 20, 0)",
                               ("b" * 64,))
        pending = _pending(controller)
        # Trusted-local schema tampering is not a supported custody model, but
        # the reader still refuses multiple rows rather than picking one.
        connection.execute("PRAGMA ignore_check_constraints=ON")
        connection.execute("INSERT INTO account VALUES (2, ?, 20, 20, 0)",
                           ("b" * 64,))
        with pytest.raises(work._SourceWorkError, match="exactly one"):
            _issue(controller, pending)
    finally:
        connection.close()
    assert _row(path)[0] == (1, identity, 20, 20, 0)


@pytest.mark.parametrize("committed", [False, True])
def test_ambiguous_commit_real_sqlite_no_retry_delivery_or_refund(
        tmp_path, monkeypatch, committed):
    path, identity, controller = _fixture(tmp_path)
    pending = _pending(controller)
    connect = work._connect
    commits = []

    class CommitFault:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, parameters=()):
            if sql == "COMMIT":
                commits.append(sql)
                if committed:
                    self.connection.execute(sql)
                raise sqlite3.OperationalError("lost commit acknowledgement")
            return self.connection.execute(sql, parameters)

        @property
        def in_transaction(self):
            return self.connection.in_transaction

        def close(self):
            self.connection.close()

    with monkeypatch.context() as scoped:
        scoped.setattr(work, "_connect", lambda path: CommitFault(connect(path)))
        with pytest.raises(sqlite3.OperationalError, match="acknowledgement"):
            _issue(controller, pending)
        with pytest.raises(work._SourceWorkError):
            _issue(controller, pending)
    assert commits == ["COMMIT"]
    assert not controller._seats
    assert _row(path) == [(1, identity, 20, 13 if committed else 20,
                           1 if committed else 0)]


def test_precommit_sql_failure_rolls_back_but_burns_attempt(tmp_path):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TRIGGER refuse_debit BEFORE UPDATE ON account "
                           "BEGIN SELECT RAISE(ABORT, 'debit refused'); END")
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(sqlite3.IntegrityError, match="debit refused"):
        _issue(controller, pending)
    with pytest.raises(work._SourceWorkError):
        _issue(controller, pending)
    assert _row(path)[0][3:] == (20, 0)


def test_real_sqlite_zero_row_compare_and_debit_never_delivers(tmp_path):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TRIGGER ignore_debit BEFORE UPDATE ON account "
                           "BEGIN SELECT RAISE(IGNORE); END")
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(work._SourceWorkError, match="compare-and-debit"):
        _issue(controller, pending)
    assert not controller._seats
    assert _row(path)[0][3:] == (20, 0)


@pytest.mark.parametrize("mutation,match", [
    ("DELETE FROM account", "exactly one"),
    ("UPDATE account SET account_id = '" + "a" * 64 + "'", "identity"),
    ("UPDATE account SET initial = 21", "initial"),
    ("UPDATE account SET generation = generation + 1", "stale"),
    ("UPDATE account SET remaining = remaining - 1", "stale"),
])
def test_approval_binds_account_initial_generation_and_balance(
        tmp_path, mutation, match):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    connection = sqlite3.connect(path)
    try:
        connection.execute(mutation)
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(work._SourceWorkError, match=match):
        _issue(controller, pending)
    assert not controller._seats


def test_generation_exhaustion_refuses_sqlite_integer_overflow(tmp_path):
    path, _, controller = _fixture(tmp_path)
    connection = sqlite3.connect(path)
    try:
        connection.execute("UPDATE account SET generation = ?", ((1 << 63) - 1,))
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(work._SourceWorkError, match="exhausted generation"):
        _issue(controller, _pending(controller))
    assert _row(path)[0][3:] == (20, (1 << 63) - 1)


def test_database_rollback_is_explicitly_not_qualified(tmp_path):
    path, identity, controller = _fixture(tmp_path, initial=7)
    backup = tmp_path / "rollback.sqlite"
    source = sqlite3.connect(path)
    target = sqlite3.connect(backup)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    _issue(controller, _pending(controller, amount=7))
    controller.close()
    # Deliberate operator-controlled offline rollback. This demonstrates the
    # limit, not an anti-rollback claim: restored generation can spend again.
    path.write_bytes(backup.read_bytes())
    restarted = work._OperatorController(path, identity)
    pending = _pending(restarted, amount=7)
    assert _consume(restarted, _issue(restarted, pending), pending) == 7
    assert _row(path) == [(1, identity, 7, 0, 1)]


def _declaration(tmp_path, **linear_options):
    from pllm import Deployment, ExecutionBudget, Experiment, Model, Pipeline
    from pllm.profiles import PumaThreePartyCpu
    from pllm.protocols import PumaThreePartyDecoder

    options = dict(weights="public", range_policy="checked", storage="compact")
    options.update(linear_options)
    pipeline = PumaThreePartyCpu(Model.path(str(tmp_path / "never-open")),
                                 linear=PumaThreePartyDecoder(**options))
    return Experiment("source-free", Pipeline.from_spec(pipeline.to_spec()),
                      Deployment.local(root=str(tmp_path / "roles")), ExecutionBudget(1, 8, 2))


def _topology(tmp_path):
    from pllm.runtime.servers import LocalTopology

    # Real constructor, nonexistent source, no model resolution or observation.
    experiment = _declaration(tmp_path)
    return LocalTopology(
        experiment.pipeline.model, model_id="source-free",
        experiment=experiment, engine_threads=1, weight_bits=64, activation_bits=64,
        correlation_mode="local-test", privacy_mode="replicated_public",
        proprietary_protocol="guarded", role_ids=("worker_a", "worker_b", "worker_c"),
        requires_preparation=False, guard_max_rows_per_request=1,
        guard_max_rows_per_owner_stage=1, guard_max_requests_per_minute=1,
        guard_output_dither=0, verification_component=None,
        verification_target_failure_bits=0, public_equalization_digest=None,
        remote_output_head=False, client_prefix_layers=0, client_linear_roles=(),
        client_linear_layer_roles=(), tenseal_path=None, hf_cache_dir=None,
        reserved_ports=(), rendezvous_capacity=1, rendezvous_max_bytes=1,
        log_dir=None, telemetry_endpoint=None, telemetry_token=None,
        credential_prefix="source-free", startup_timeout=1, progress=None)


@pytest.fixture
def no_source_or_spawn(monkeypatch):
    from pllm.runtime import benchmark_memory, replicated_source, servers
    from pllm import Experiment, model_loader

    def forbidden(*args, **kwargs):
        raise AssertionError("source observation/admission or spawn reached")

    monkeypatch.setattr(replicated_source, "admit_source", forbidden)
    monkeypatch.setattr(Experiment, "resolve", forbidden)
    monkeypatch.setattr(model_loader, "resolve_model", forbidden)
    monkeypatch.setattr(benchmark_memory, "host_memory", forbidden)
    monkeypatch.setattr(servers.LocalTopology, "_spawn", forbidden)
    monkeypatch.setattr(servers, "_spawn_role_process", forbidden)
    monkeypatch.setattr(servers.LocalTopology, "_startup_step", forbidden)


def _topology_approval(topology, controller, amount=7, lengths=(3, 8)):
    launch, parent = topology._prepare_source_work(controller, allowed_lengths=lengths)
    approval = controller.approve(launch, parent, lengths, amount)
    return launch, parent, approval


def test_topology_operator_debit_custody_fail_closed_no_refund(
        tmp_path, monkeypatch, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, identity, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    launch, parent, approval = _topology_approval(topology, controller)
    assert _row(path) == [(1, identity, 20, 20, 0)]

    def forbidden(*args, **kwargs):
        pytest.fail("topology used the standalone seat path")

    monkeypatch.setattr(work._OperatorController, "issue", forbidden)
    monkeypatch.setattr(work._OperatorController, "consume", forbidden)
    assert topology._accept_source_work(approval, chosen_work=7) is None
    binding = topology._operator_source_work
    assert binding.topology is topology and binding.controller is controller
    assert binding.parent is parent and binding.launch is launch
    assert binding.allowed_lengths == (3, 8)
    assert binding.experiment is topology._experiment
    assert binding.experiment_bytes == topology._experiment.canonical_bytes()
    from pllm.protocols import PumaThreePartyDecoder
    assert binding.numeric_profile == PumaThreePartyDecoder.CHECKED_NUMERIC_PROFILE
    assert binding.chosen_work == binding.consumed_work == 7
    assert binding.phase == "consumed" and not controller._seats
    assert _row(path) == [(1, identity, 20, 13, 1)]
    for operation in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError):
            operation(binding)
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="fresh unstarted"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert topology.closed and not topology.started
    topology.close()
    assert topology._operator_source_work is binding
    with pytest.raises(TopologyError):
        topology.start()
    controller.close()
    assert _row(path) == [(1, identity, 20, 13, 1)]


@pytest.mark.parametrize("substitution", ["foreign", "integer", "amount", "lengths"])
def test_topology_operator_foreign_or_changed_approval_terminal(
        tmp_path, no_source_or_spawn, substitution):
    from pllm.runtime.servers import TopologyError

    path, identity, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    launch, parent, approval = _topology_approval(topology, controller)
    submitted, amount = approval, 7
    if substitution == "foreign":
        foreign = work._OperatorController(path, identity)
        other = _topology(tmp_path)
        _, _, submitted = _topology_approval(other, foreign)
    elif substitution == "integer":
        submitted = 7  # A chosen count is not a bearer approval.
    elif substitution == "amount":
        amount = 8
    else:
        # Caller cannot approve even a reordered length envelope.
        with pytest.raises(work._SourceWorkError, match="exact parent launch and lengths"):
            controller.approve(launch, parent, (8, 3), 7)
        submitted = object()
    with pytest.raises(work._SourceWorkError):
        topology._accept_source_work(submitted, chosen_work=amount)
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="fresh unstarted"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert topology._operator_source_work.phase == "attempted"
    assert not controller._seats
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert _row(path) == [(1, identity, 20, 20, 0)]


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit", "close"])
def test_topology_operator_ambiguous_commit_terminal_no_delivery(
        tmp_path, monkeypatch, no_source_or_spawn, boundary):
    from pllm.runtime.servers import TopologyError

    path, identity, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    connect, commits = work._connect, []
    retire = work._OperatorController._retire_slot
    slots = []

    class CommitFault:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, parameters=()):
            if sql == "COMMIT":
                commits.append(sql)
                if boundary == "after_commit":
                    self.connection.execute(sql)
                if boundary != "close":
                    raise sqlite3.OperationalError("lost commit acknowledgement")
            return self.connection.execute(sql, parameters)

        @property
        def in_transaction(self):
            return self.connection.in_transaction

        def close(self):
            self.connection.close()
            if boundary == "close":
                raise sqlite3.OperationalError("lost close acknowledgement")

    def check_vacant(self, slot, owner):
        assert slot._seat is None
        slots.append(slot)
        return retire(self, slot, owner)

    monkeypatch.setattr(work, "_connect", lambda path: CommitFault(connect(path)))
    monkeypatch.setattr(work._OperatorController, "_retire_slot", check_vacant)
    with pytest.raises(sqlite3.OperationalError, match="acknowledgement"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)
    assert commits == ["COMMIT"] and not controller._seats
    assert len(slots) == 1 and slots[0]._seat is work._RETIRED
    assert topology._operator_source_work.consumed_work is None
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    topology.close()
    committed = boundary != "before_commit"
    assert _row(path) == [(1, identity, 20, 13 if committed else 20,
                           1 if committed else 0)]


@pytest.mark.parametrize("used", ["started", "starting", "closed", "stopped", "retired"])
def test_topology_operator_requires_unused_topology(tmp_path, no_source_or_spawn, used):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    if used == "stopped":
        topology.request_stop()
    elif used == "retired":
        topology._retirement_generation = 1
    else:
        setattr(topology, "_" + used, True)
    with pytest.raises(TopologyError, match="fresh unstarted"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert topology._operator_source_work is None
    assert controller._launch is None
    assert _row(path)[0][3:] == (20, 0)


def test_topology_operator_binding_cannot_move_to_throwaway(tmp_path, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    other = _topology(tmp_path)
    other._operator_source_work = topology._operator_source_work
    with pytest.raises(TopologyError, match="exact same-process topology binding"):
        other._accept_source_work(approval, chosen_work=7)
    topology._accept_source_work(approval, chosen_work=7)
    for owner in (topology, other):
        with pytest.raises(TopologyError, match="funded ingress is unavailable"):
            owner.start()
    assert _row(path)[0][3:] == (13, 1)


def test_topology_operator_pending_or_failed_prepare_never_falls_back(
        tmp_path, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    failed = _topology(tmp_path)
    with pytest.raises(work._SourceWorkError):
        failed._prepare_source_work(controller, allowed_lengths=())
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        failed.start()
    assert _row(path)[0][3:] == (20, 0)


def test_topology_no_operator_opt_in_keeps_ordinary_start(tmp_path, monkeypatch):
    from pllm.runtime.servers import LocalTopology

    topology = _topology(tmp_path)
    reached = []

    class OrdinaryStartReached(RuntimeError):
        pass

    def stop_before_source(self, phase, role=None):
        reached.append(phase)
        raise OrdinaryStartReached

    monkeypatch.setattr(LocalTopology, "_startup_step", stop_before_source)
    with pytest.raises(OrdinaryStartReached):
        topology.start()
    assert reached == ["source_inspection"]
    assert topology._operator_source_work is None


@pytest.mark.parametrize("boundary", ["_issue_into", "_retire_slot"])
def test_topology_operator_lost_delivery_after_genuine_debit_is_terminal(
        tmp_path, monkeypatch, no_source_or_spawn, boundary):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    unrelated = _pending(controller, amount=2)
    other_seat = _issue(controller, unrelated)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    original = getattr(work._OperatorController, boundary)
    slots, newer = [], []

    def lost_delivery(self, slot, owner, *args):
        assert owner is topology._operator_source_work and owner.phase == "attempted"
        slots.append(slot)
        if boundary == "_issue_into":
            assert slot._seat is None
            assert original(self, slot, owner, *args) is None
            assert type(slot._seat) is work._Seat
        else:
            assert original(self, slot, owner, *args) is True
        assert set(controller._seats) == {other_seat}
        newer.append(_pending(controller))
        raise RuntimeError("lost handoff acknowledgement")

    monkeypatch.setattr(work._OperatorController, boundary, lost_delivery)
    with pytest.raises(RuntimeError, match="lost handoff"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert len(slots) == 1 and slots[0]._seat is work._RETIRED
    assert topology._operator_source_work.phase == "attempted"
    assert topology._operator_source_work.consumed_work is None
    assert set(controller._seats) == {other_seat}
    assert controller._launch[0] is newer[0][0] and controller._pending[0] is newer[0][2]
    assert _consume(controller, other_seat, unrelated) == 2
    assert controller.cancel(newer[0][0], newer[0][1], newer[0][3])
    controller.close()
    assert _row(path)[0][3:] == (11, 2)


def test_topology_operator_slot_requires_exact_owner_controller_and_pid(
        tmp_path, monkeypatch, no_source_or_spawn):
    from pllm.runtime import servers

    path, identity, controller = _fixture(tmp_path)
    foreign = work._OperatorController(path, identity)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    issue = work._OperatorController._issue_into
    retire = work._OperatorController._retire_slot
    reserved = topology._operator_source_work.seat_slot
    impostor = work._SourceWorkSeatSlot(controller)

    class PoisonLock:
        def __enter__(self):
            pytest.fail("inherited controller lock reached")

    def forbidden_sql(*args):
        pytest.fail("invalid issuance or slot retirement reached SQLite")

    def check_designated(self, slot, owner, approval):
        assert slot is reserved and owner.seat_slot is reserved
        impostor._owner = owner  # Same controller and owner, but not their reserved slot.
        with monkeypatch.context() as scoped:
            scoped.setattr(work, "_connect", forbidden_sql)
            with pytest.raises(work._SourceWorkError, match="exact vacant seat slot"):
                issue(self, impostor, owner, approval)
        assert impostor._seat is None and slot._seat is None
        return issue(self, slot, owner, approval)

    def check_exact(self, slot, owner):
        assert self is controller and owner is topology._operator_source_work
        seat = slot._seat
        assert type(seat) is work._Seat
        for copy_slot in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                copy_slot(slot)
        with monkeypatch.context() as scoped:
            scoped.setattr(work, "_connect", forbidden_sql)
            with scoped.context() as forked:
                forked.setattr(controller, "_lock", PoisonLock())
                forked.setattr(work.os, "getpid", lambda: controller._pid + 1)
                with pytest.raises(work._SourceWorkError, match="another process"):
                    retire(controller, slot, owner)
            assert retire(controller, slot, replace(owner)) is False
            assert retire(foreign, slot, owner) is False
            assert retire(controller, impostor, owner) is False
            assert impostor._seat is None and impostor._owner is owner
            assert slot._seat is seat
            assert retire(controller, slot, owner) is True
            assert slot._seat is work._RETIRED
            assert retire(controller, slot, owner) is False
        return True

    def no_late_slot(*args):
        pytest.fail("accept allocated a new slot after approval")

    monkeypatch.setattr(servers, "_SourceWorkSeatSlot", no_late_slot)
    monkeypatch.setattr(work._OperatorController, "_issue_into", check_designated)
    monkeypatch.setattr(work._OperatorController, "_retire_slot", check_exact)
    topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work.phase == "consumed"
    assert not controller._seats
    assert _row(path)[0][3:] == (13, 1)


def test_topology_operator_exact_types_and_pid_before_topology_lock(
        tmp_path, monkeypatch, no_source_or_spawn):
    from pllm.runtime.servers import LocalTopology, TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    with pytest.raises(TopologyError, match="exact local topology and operator controller"):
        topology._prepare_source_work(object(), allowed_lengths=(3, 8))
    assert topology._operator_source_work is None

    class ForeignTopology(LocalTopology):
        pass

    with pytest.raises(TopologyError, match="exact local topology and operator controller"):
        ForeignTopology._prepare_source_work(
            object.__new__(ForeignTopology), controller, allowed_lengths=(3, 8))

    class PoisonLock:
        def __enter__(self):
            raise AssertionError("inherited topology lock reached")

    _, _, approval = _topology_approval(topology, controller)
    binding = topology._operator_source_work
    topology._process_lock = PoisonLock()
    monkeypatch.setattr(work.os, "getpid", lambda: controller._pid + 1)
    with pytest.raises(TopologyError, match="same-process topology"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    with pytest.raises(TopologyError, match="same-process topology binding"):
        topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work is binding
    assert _row(path)[0][3:] == (20, 0)


@pytest.mark.parametrize("bad", ["missing", "structural", "private", "static", "expanded",
                                  "profile", "components", "model", "lengths", "budget"])
def test_topology_operator_declaration_cut_before_launch_or_debit(
        tmp_path, no_source_or_spawn, bad):
    from dataclasses import replace
    from types import SimpleNamespace
    from pllm import ExecutionBudget, Model
    from pllm.kernels import Cpu
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    experiment = topology._experiment
    lengths = (3, 8)
    if bad == "missing":
        topology._experiment = None
    elif bad == "structural":
        topology._experiment = SimpleNamespace(**experiment.to_spec())
    elif bad == "private":
        topology._experiment = _declaration(tmp_path, weights="private", range_policy="static",
                                            storage="expanded")
    elif bad == "static":
        topology._experiment = _declaration(tmp_path, range_policy="static", storage="expanded")
    elif bad == "expanded":
        topology._experiment = _declaration(tmp_path, storage="expanded")
    elif bad == "profile":
        topology._experiment = replace(experiment, pipeline=replace(experiment.pipeline,
                                                                   profile="unrecognized-profile"))
    elif bad == "components":
        components = dict(experiment.pipeline.components)
        components["kernels"] = Cpu(threads=2)
        topology._experiment = replace(experiment, pipeline=replace(experiment.pipeline,
                                                                   components=components))
    elif bad == "model":
        topology._model = Model.path(str(tmp_path / "different-never-open"))
    elif bad == "lengths":
        lengths = (3, 9)
    else:
        topology._experiment = replace(experiment, budget=ExecutionBudget(1, 8, 1 << 63))
    with pytest.raises(TopologyError):
        topology._prepare_source_work(controller, allowed_lengths=lengths)
    assert controller._launch is None and controller._pending is None
    assert _row(path)[0][3:] == (20, 0)
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()


@pytest.mark.parametrize("change", ["name", "length_ceiling", "profile", "unsupported", "equal_copy"])
def test_topology_operator_changed_declaration_abandons_approval_before_debit(
        tmp_path, no_source_or_spawn, change):
    from dataclasses import replace
    from pllm import ExecutionBudget, Experiment
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    experiment = topology._experiment
    if change == "name":
        topology._experiment = replace(experiment, name="changed")
    elif change == "length_ceiling":
        topology._experiment = replace(experiment, budget=ExecutionBudget(1, 7, 2))
    elif change == "profile":
        topology._experiment = replace(experiment, pipeline=replace(experiment.pipeline,
                                                                   profile="unrecognized-profile"))
    elif change == "unsupported":
        topology._experiment = _declaration(tmp_path, storage="expanded")
    else:
        topology._experiment = Experiment.from_spec(experiment.to_spec())
    with pytest.raises(TopologyError):
        topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work.phase == "aborted"
    assert controller._launch is None and controller._pending is None
    assert _row(path)[0][3:] == (20, 0)
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)


def test_operator_cancel_exact_launch_does_not_cancel_foreign_or_newer(tmp_path):
    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    launch, parent, approval, lengths, amount = pending
    assert not controller.cancel(object.__new__(work._Launch), parent, lengths)
    assert not controller.cancel(launch, object(), lengths)
    assert not controller.cancel(launch, parent, tuple(reversed(lengths)))
    assert controller._pending[0] is approval
    assert controller.cancel(launch, parent, lengths)
    assert not controller.cancel(launch, parent, lengths)
    newer = _pending(controller)
    assert not controller.cancel(launch, parent, lengths)
    assert controller._pending[0] is newer[2]
    seat = _issue(controller, newer)
    assert _consume(controller, seat, newer) == amount
    assert not controller.cancel(newer[0], newer[1], newer[3])
    assert _row(path)[0][3:] == (13, 1)


@pytest.mark.parametrize("escape", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_topology_operator_structured_scope_abandons_callback_escape(
        tmp_path, no_source_or_spawn, escape):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    with pytest.raises(escape):
        with topology._source_work_approval(controller, allowed_lengths=(3, 8)) as (launch, parent):
            approval = controller.approve(launch, parent, (3, 8), 7)
            raise escape("operator callback escaped")
    assert topology._operator_source_work.phase == "aborted"
    assert controller._pending is None and controller._launch is None
    with pytest.raises(TopologyError, match="handoff unavailable"):
        topology._accept_source_work(approval, chosen_work=7)
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert _row(path)[0][3:] == (20, 0)


@pytest.mark.parametrize("boundary", ["parent", "binding"])
@pytest.mark.parametrize("unrelated_owner", [False, True])
def test_topology_operator_prebinding_allocation_failure_keeps_opt_in(
        tmp_path, monkeypatch, no_source_or_spawn, boundary, unrelated_owner):
    from pllm.runtime import servers

    path, identity, controller = _fixture(tmp_path)
    pending = _pending(controller) if unrelated_owner else None
    live, approval = controller._launch, controller._pending
    topology = _topology(tmp_path)
    allocations = []

    def fail_allocation(*args, **kwargs):
        assert topology._operator_source_work is servers._SOURCE_WORK_PREPARING
        allocations.append(boundary)
        raise MemoryError("prebinding allocation failed")

    def forbidden(*args, **kwargs):
        raise AssertionError("controller touched before launch exists")

    with monkeypatch.context() as scoped:
        target = "object" if boundary == "parent" else "_TopologySourceWork"
        scoped.setattr(servers, target, fail_allocation, raising=boundary != "parent")
        for name in ("launch", "cancel", "_abandon_preparation", "_abandon_launch", "issue", "consume",
                     "_issue_into", "_retire_slot"):
            scoped.setattr(work._OperatorController, name, forbidden)
        with pytest.raises(MemoryError, match="prebinding allocation failed"):
            with topology._source_work_approval(controller, allowed_lengths=(3, 8)):
                pytest.fail("failed preparation reached approval callback")
        assert allocations == [boundary]
        assert topology._operator_source_work is servers._SOURCE_WORK_PREPARING
        with pytest.raises(servers.TopologyError, match="fresh unstarted"):
            topology._prepare_source_work(controller, allowed_lengths=(3, 8))
        with pytest.raises(servers.TopologyError, match="exact same-process topology binding"):
            topology._accept_source_work(object(), chosen_work=7)
        with pytest.raises(servers.TopologyError, match="exact same-process topology binding"):
            topology._abort_source_work()
        with pytest.raises(servers.TopologyError, match="funded ingress is unavailable"):
            topology.start()
        assert topology.closed and not topology.started
        assert controller._launch is live and controller._pending is approval
        assert not controller._seats
        assert _row(path) == [(1, identity, 20, 20, 0)]
    if pending is not None:
        assert controller.cancel(pending[0], pending[1], pending[3])


@pytest.mark.parametrize("escape", [MemoryError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("boundary", ["slot", "publish"])
def test_topology_operator_pending_publication_failure_retires_actual_launch(
        tmp_path, monkeypatch, no_source_or_spawn, escape, boundary):
    from pllm.runtime import servers

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    original_replace = servers.replace
    launched = []

    def fail_slot(issuer):
        assert issuer is controller
        live = controller._launch
        assert live is not None and live[1] is topology._operator_source_work.parent
        assert controller._pending is None
        launched.append(live)
        raise escape("seat slot allocation failed")

    def fail_pending(binding, **changes):
        if changes.get("phase") == "pending":
            live = controller._launch
            assert live is not None and live[0] is changes["launch"]
            assert live[1] is binding.parent
            launched.append(live)
            raise escape("pending publication failed")
        return original_replace(binding, **changes)

    with monkeypatch.context() as scoped:
        if boundary == "slot":
            scoped.setattr(servers, "_SourceWorkSeatSlot", fail_slot)
        else:
            scoped.setattr(servers, "replace", fail_pending)
        with pytest.raises(escape, match="failed"):
            with topology._source_work_approval(controller, allowed_lengths=(3, 8)):
                pytest.fail("failed preparation reached approval callback")
    assert len(launched) == 1
    assert controller._launch is None and controller._pending is None
    assert topology._operator_source_work.launch is None
    assert topology._operator_source_work.phase == "preparing"
    with pytest.raises(servers.TopologyError, match="handoff unavailable"):
        topology._accept_source_work(object(), chosen_work=7)
    with pytest.raises(servers.TopologyError, match="fresh unstarted"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    other = _topology(tmp_path)
    launch, parent = other._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert launch is not launched[0][0] and parent is not launched[0][1]
    # Failed topology's later cleanup must not touch the distinct live owner.
    with pytest.raises(servers.TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert topology.closed and not topology.started
    assert controller._launch[0] is launch and controller._launch[1] is parent
    assert other._abort_source_work()
    assert _row(path)[0][3:] == (20, 0)


def test_topology_operator_launch_delivery_escape_retires_exact_parent(
        tmp_path, monkeypatch, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    original_launch = work._OperatorController.launch
    launched = []

    def lost_launch(self, parent, lengths):
        launched.append(original_launch(self, parent, lengths))
        raise MemoryError("launch delivery failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(work._OperatorController, "launch", lost_launch)
        with pytest.raises(MemoryError, match="launch delivery failed"):
            topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert len(launched) == 1 and controller._launch is None
    assert controller._pending is None
    pending = _pending(controller)
    assert not controller._abandon_preparation(topology._operator_source_work.parent)
    assert controller._launch[0] is pending[0] and controller._pending[0] is pending[2]
    assert controller.cancel(pending[0], pending[1], pending[3])
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert _row(path)[0][3:] == (20, 0)


def test_topology_operator_failed_launch_does_not_abandon_unrelated_owner(
        tmp_path, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    pending = _pending(controller)
    topology = _topology(tmp_path)
    with pytest.raises(work._SourceWorkError, match="launch already live"):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert controller._launch[0] is pending[0] and controller._pending[0] is pending[2]
    with pytest.raises(TopologyError, match="funded ingress is unavailable"):
        topology.start()
    assert controller._launch[0] is pending[0] and controller._pending[0] is pending[2]
    assert controller.cancel(pending[0], pending[1], pending[3])
    assert _row(path)[0][3:] == (20, 0)


def test_topology_operator_scope_reentry_cannot_abort_existing_approval(
        tmp_path, no_source_or_spawn):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    with topology._source_work_approval(controller, allowed_lengths=(3, 8)) as (launch, parent):
        approval = controller.approve(launch, parent, (3, 8), 7)
        with pytest.raises(TopologyError, match="fresh unstarted"):
            with topology._source_work_approval(controller, allowed_lengths=(3, 8)):
                pytest.fail("nested prepare unexpectedly succeeded")
        assert topology._operator_source_work.phase == "pending"
        topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work.phase == "consumed"
    assert _row(path)[0][3:] == (13, 1)


@pytest.mark.parametrize("exit_mode", ["abort", "scope_exit"])
@pytest.mark.parametrize("allocation_failure", [False, True])
def test_topology_operator_stale_abort_preserves_new_launch_with_same_parent(
        tmp_path, monkeypatch, no_source_or_spawn, exit_mode, allocation_failure):
    from pllm.runtime import servers

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    original_replace = servers.replace
    lengths = (3, 8)

    def fail_aborted(binding, **changes):
        if changes.get("phase") == "aborted":
            raise MemoryError("abort binding allocation failed")
        return original_replace(binding, **changes)

    def forbidden_lengths(*args):
        pytest.fail("known-launch abort validated lengths")

    result = (pytest.raises(MemoryError, match="abort binding allocation failed")
              if allocation_failure else nullcontext())
    with monkeypatch.context() as scoped, result:
        with topology._source_work_approval(controller, allowed_lengths=lengths) as (old, parent):
            old_approval = controller.approve(old, parent, lengths, 7)
            assert controller.cancel(old, parent, lengths)
            newer = controller.launch(parent, lengths)
            new_approval = controller.approve(newer, parent, lengths, 7)
            scoped.setattr(work, "_lengths", forbidden_lengths)
            if allocation_failure:
                scoped.setattr(servers, "replace", fail_aborted)
            if exit_mode == "abort":
                assert topology._abort_source_work()

    binding = topology._operator_source_work
    if allocation_failure:
        assert binding is servers._SOURCE_WORK_ABORTED
    else:
        assert binding.phase == "aborted"
    with pytest.raises(servers.TopologyError):
        topology._accept_source_work(old_approval, chosen_work=7)
    assert controller._launch[0] is newer and controller._pending[0] is new_approval
    assert _row(path)[0][3:] == (20, 0)
    pending = (newer, parent, new_approval, lengths, 7)
    seat = _issue(controller, pending)
    assert _consume(controller, seat, pending) == 7
    assert _row(path)[0][3:] == (13, 1)


@pytest.mark.parametrize("first", ["stop", "abort"])
def test_topology_operator_cancellation_wins_before_issue_claim(
        tmp_path, no_source_or_spawn, first):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    if first == "stop":
        topology.request_stop()
    else:
        assert topology._abort_source_work()
    with pytest.raises(TopologyError):
        topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work.phase == "aborted"
    assert controller._launch is None and controller._pending is None
    assert _row(path)[0][3:] == (20, 0)


@pytest.mark.parametrize("boundary", ["attempted", "declaration", "stop", "abort"])
def test_topology_operator_caught_binding_allocation_failure_cannot_replay(
        tmp_path, monkeypatch, no_source_or_spawn, boundary):
    from pllm.runtime import servers

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    original_replace = servers.replace
    fault_phase = "attempted" if boundary == "attempted" else "aborted"

    def fail_binding(binding, **changes):
        if changes.get("phase") == fault_phase:
            raise MemoryError("binding allocation failed")
        return original_replace(binding, **changes)

    def refuse_declaration(*args):
        raise servers.TopologyError("test declaration refusal")

    def forbidden_sql(*args):
        pytest.fail("preclaim failure or retry reached SQLite")

    with topology._source_work_approval(controller, allowed_lengths=(3, 8)) as (launch, parent):
        approval = controller.approve(launch, parent, (3, 8), 7)
        with monkeypatch.context() as scoped:
            scoped.setattr(work, "_connect", forbidden_sql)
            with scoped.context() as fault:
                fault.setattr(servers, "replace", fail_binding)
                if boundary == "declaration":
                    fault.setattr(servers, "_source_work_declaration", refuse_declaration)
                elif boundary == "stop":
                    topology.request_stop()
                with pytest.raises(MemoryError, match="binding allocation failed"):
                    if boundary == "abort":
                        topology._abort_source_work()
                    else:
                        topology._accept_source_work(approval, chosen_work=7)

            assert controller._launch is None and controller._pending is None
            binding = topology._operator_source_work
            if boundary == "attempted":
                assert binding.phase == "aborted"
                error = "handoff unavailable"
            else:
                assert binding is servers._SOURCE_WORK_ABORTED
                error = "exact same-process topology binding"
            with pytest.raises(servers.TopologyError, match=error):
                topology._accept_source_work(approval, chosen_work=7)
            with pytest.raises(work._SourceWorkError, match="exact pending approval"):
                controller.issue(launch, parent, approval, (3, 8), 7)

    assert not controller._seats and _row(path)[0][3:] == (20, 0)
    with pytest.raises(servers.TopologyError, match="funded ingress is unavailable"):
        topology.start()


@pytest.mark.parametrize("boundary", ["before_sql", "commit"])
@pytest.mark.parametrize("stop", ["request_stop", "close"])
def test_topology_operator_issue_claim_wins_stop_does_not_interrupt_sqlite(
        tmp_path, monkeypatch, no_source_or_spawn, boundary, stop):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    entered, release = threading.Event(), threading.Event()
    original_issue, connect = work._OperatorController._issue_into, work._connect

    def pause():
        entered.set()
        assert release.wait(5), "test did not release real withdrawal"

    def held_issue(self, *args):
        pause()
        return original_issue(self, *args)

    class HeldCommit:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, parameters=()):
            if sql == "COMMIT":
                pause()
            return self.connection.execute(sql, parameters)

        @property
        def in_transaction(self):
            return self.connection.in_transaction

        def close(self):
            self.connection.close()

    if boundary == "before_sql":
        monkeypatch.setattr(work._OperatorController, "_issue_into", held_issue)
    else:
        monkeypatch.setattr(work, "_connect", lambda path: HeldCommit(connect(path)))
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(topology._accept_source_work, approval, chosen_work=7)
        try:
            assert entered.wait(5)
            assert topology._operator_source_work.phase == "attempted"
            getattr(topology, stop)()  # Must return while genuine SQL/issue is held.
            assert not topology._abort_source_work()  # Already claimed, not cancelled.
            assert topology._stopping.is_set() and not future.done()
            with pytest.raises(TopologyError, match="handoff unavailable"):
                topology._accept_source_work(approval, chosen_work=7)
        finally:
            release.set()
        future.result(timeout=5)
    assert topology._operator_source_work.phase == "consumed"
    assert not controller._seats and _row(path)[0][3:] == (13, 1)
    error = "cannot be started again" if stop == "close" else "funded ingress is unavailable"
    with pytest.raises(TopologyError, match=error):
        topology.start()
    assert _row(path)[0][3:] == (13, 1)


def test_topology_operator_stale_issue_does_not_burn_replacement_launch(
        tmp_path, monkeypatch, no_source_or_spawn):
    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    launch, parent, approval = _topology_approval(topology, controller)
    issue = work._OperatorController._issue_into
    newer = []

    def replace_launch(self, slot, owner, approval):
        assert self.cancel(launch, parent, owner.allowed_lengths)
        newer.append(_pending(self))
        return issue(self, slot, owner, approval)

    monkeypatch.setattr(work._OperatorController, "_issue_into", replace_launch)
    with pytest.raises(work._SourceWorkError, match="exact live launch"):
        topology._accept_source_work(approval, chosen_work=7)
    assert topology._operator_source_work.phase == "attempted"
    assert not controller._seats and _row(path)[0][3:] == (20, 0)
    seat = _issue(controller, newer[0])
    assert _consume(controller, seat, newer[0]) == 7
    assert _row(path)[0][3:] == (13, 1)


@pytest.mark.parametrize("boundary", ["before_issue", "after_install"])
def test_topology_operator_controller_close_fails_closed(
        tmp_path, monkeypatch, no_source_or_spawn, boundary):
    from pllm.runtime.servers import TopologyError

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    _, _, approval = _topology_approval(topology, controller)
    issue = work._OperatorController._issue_into
    slots = []

    def close_at_boundary(self, slot, owner, approval):
        slots.append(slot)
        if boundary == "before_issue":
            self.close()
        issue(self, slot, owner, approval)
        assert type(slot._seat) is work._Seat
        self.close()

    monkeypatch.setattr(work._OperatorController, "_issue_into", close_at_boundary)
    if boundary == "before_issue":
        with pytest.raises(work._SourceWorkError, match="controller is closed"):
            topology._accept_source_work(approval, chosen_work=7)
        assert _row(path)[0][3:] == (20, 0)
    else:
        with pytest.raises(TopologyError, match="seat unavailable"):
            topology._accept_source_work(approval, chosen_work=7)
        assert _row(path)[0][3:] == (13, 1)
    assert len(slots) == 1 and slots[0]._seat is work._RETIRED
    assert topology._operator_source_work.phase == "attempted"
    assert topology._operator_source_work.consumed_work is None
    assert not controller._seats


@pytest.mark.parametrize("lineage", ["bundle", "pinned_hf"])
def test_topology_operator_exact_supported_local_model_lineages(
        tmp_path, no_source_or_spawn, lineage):
    from dataclasses import replace
    from pllm import Experiment, Model
    from pllm.protocols import PumaThreePartyDecoder
    from pllm.sources import BundleModel

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    if lineage == "pinned_hf":
        # Same constructor lineage and independent declaration pin as the
        # production exact_token_recipe; no checkpoint or live identity claimed.
        model = Model.hf(str(tmp_path / "absent-snapshot"),
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            revision="7ae557604adf67be50417f59c2c2f167def9a775",
            expected_checkpoint_digest="f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
            local_files_only=True)
        experiment = replace(topology._experiment,
                             pipeline=replace(topology._experiment.pipeline, model=model))
        topology._experiment = Experiment.from_spec(experiment.to_spec())
        topology._model = topology._experiment.pipeline.model
        assert type(topology._model) is Model
        assert topology._model.revision == model.revision
        assert topology._model.expected_checkpoint_digest == model.expected_checkpoint_digest
    else:
        assert type(topology._model) is BundleModel
    _, _, approval = _topology_approval(topology, controller)
    assert topology._operator_source_work.numeric_profile == PumaThreePartyDecoder.CHECKED_NUMERIC_PROFILE
    topology._accept_source_work(approval, chosen_work=7)
    assert _row(path)[0][3:] == (13, 1)


@pytest.mark.parametrize("unsupported", ["model_subclass", "bundle_subclass", "tiny", "gguf", "remote"])
def test_topology_operator_model_allowlist_is_exact_and_format_limited(
        tmp_path, no_source_or_spawn, unsupported):
    from dataclasses import replace
    from pllm import Model
    from pllm.sources import BundleModel
    from pllm.runtime.servers import TopologyError

    class ForeignModel(Model):
        __slots__ = ()

    class ForeignBundle(BundleModel):
        __slots__ = ()

    path, _, controller = _fixture(tmp_path)
    topology = _topology(tmp_path)
    locator = str(tmp_path / "unsupported-never-open")
    model = {
        "model_subclass": lambda: ForeignModel(locator, local_files_only=True),
        "bundle_subclass": lambda: ForeignBundle(locator),
        "tiny": Model.tiny,
        "gguf": lambda: BundleModel(locator, format="gguf"),
        "remote": lambda: Model.hf("not-a-local-source"),
    }[unsupported]()
    topology._experiment = replace(topology._experiment,
                                   pipeline=replace(topology._experiment.pipeline, model=model))
    topology._model = model
    with pytest.raises(TopologyError):
        topology._prepare_source_work(controller, allowed_lengths=(3, 8))
    assert controller._launch is None and controller._pending is None
    assert _row(path)[0][3:] == (20, 0)
