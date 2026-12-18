"""ASGI protocol controls with explicit native/source doubles, real encrypted tape.

No installed-worker, model, numerical/security or serving qualification evidence.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, contextmanager, nullcontext
import gc
import threading
from types import SimpleNamespace
import weakref

import httpx
import pytest
import pytest_asyncio
from starlette.requests import Request

from pllm import Deployment, ExecutionBudget, Model
from pllm.configuration import Experiment
from pllm.deployment import resources
from pllm.profiles import FuseFssSourceCpu
from pllm.runtime import fss_worker as worker, fss_protocol as p
from pllm.runtime import delegated_worker, fss_tape

HTTPClient = httpx.AsyncClient
PROFILE = "fusefss.gpt2-complete-ring50-q12.v1"
ORIGINS = {r: f"http://127.0.0.1:{7300+i}" for i, r in enumerate(p.ROLES)}


def configuration(capacity="capsule"):
    return Experiment(name="protocol-only-fss", pipeline=FuseFssSourceCpu(
        Model.path("/generated/protocol-only"), numeric_profile=PROFILE, capacity=capacity),
        deployment=Deployment.local(root="local://protocol-only"),
        budget=ExecutionBudget(requests=8, max_input_tokens=3, max_new_tokens=3))


def key(sender, recipient):
    return f"{sender}-to-{recipient}-secret-123456789"


def client_key(role):
    return key("client", role)


def connections(role):
    peers = p.HOLDERS if role == "dealer" else tuple(r for r in p.HOLDERS if r != role)
    return {r: (ORIGINS[r], key(role, r)) for r in peers}


def credentials(role):
    return {} if role == "dealer" else {r: key(r, role) for r in p.ROLES if r != role}


def contract(rows=3, outputs=3, capacity="capsule"):
    return p.canonical({"rows": rows, "outputs": outputs, "profile": PROFILE, "numeric_profile": PROFILE,
                        **({"capacity": capacity, "source_disk_bytes": 4096,
                            "source_float32_bytes": 4096, "source_q12_value_bytes": 8192,
                             "source_resident_bound_bytes": 1024} if capacity != "capsule" else {})})


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("entry", ["worker", "transport"])
@pytest.mark.parametrize("field,value", [
    ("numeric_profile", "different-revision"), ("capacity", "opposite"),
    ("online_schedule", "wavefront-v1"), ("material_delivery", "batch-v1"),
])
def test_complete_source_policy_mismatch_precedes_worker_or_transport_owners(
        monkeypatch, selected, entry, field, value):
    """Configuration/orchestration refusals only; no claimed native admission."""
    from pathlib import Path
    from test_fss_source import selected_experiment
    from pllm.runtime import fss_transport as transport
    exp = selected_experiment(Path("unused")) if selected else configuration()
    policy = worker._policy(exp)
    record = {"numeric_profile": policy.numeric_profile, "capacity": policy.capacity,
              "online_schedule": policy.online_schedule, "material_delivery": policy.material_delivery,
              "vocabulary": 4}
    record[field] = ("capsule" if selected else "decoder") if field == "capacity" else value
    frozen = SimpleNamespace(contract=record)
    forbidden = lambda *args, **kwargs: pytest.fail("mismatched policy acquired productive owner")
    monkeypatch.setattr(worker, "reserve_incremental_memory", forbidden)
    monkeypatch.setattr(transport, "reserve_incremental_memory", forbidden)
    monkeypatch.setattr(worker, "resolve_client_source", lambda *args, **kwargs: frozen)
    monkeypatch.setattr(worker, "_channels", lambda *args: ({}, {}))
    with pytest.raises(ValueError, match="policy differs from configuration"):
        if entry == "worker":
            worker.create_fss_worker_app(exp, "dealer", client_key("dealer"),
                peer_connections=connections("dealer"), peer_credentials=credentials("dealer"), ttl=1)
        else:
            transport.execute_request(exp, frozen, (1,), 1, {}, 1, lambda: False)


class Frozen:
    source_lock_digest = "a"*64
    tokenizer_digest = "b"*64
    snapshot_pins = {"source_lock": "a"*64, "tokenizer": "b"*64,
                     "checkpoint": "c"*64, "config": "d"*64}

    def __init__(self, role, capacity="capsule"):
        self.role = role
        self.contract = {"vocabulary": 32, "numeric_profile": PROFILE,
                         **({"capacity": capacity} if capacity != "capsule" else {})}

    def runtime_contract(self, experiment, rows, outputs):
        return contract(rows, outputs, self.contract.get("capacity", "capsule"))


class Loaded:
    def __init__(self, role, rows, outputs, capacity="capsule"):
        self.native_program = self
        self.role, self.closed = role, False
        self.contract_bytes = contract(rows, outputs, capacity)
        self.manifest_bytes = p.canonical({"schema": "pllm.fss.channel.program.v1",
            "program": "e"*64, "profile": PROFILE, "initial": rows, "selections": outputs})

    def close(self):
        self.closed = True

    def disk_backing(self):
        if self.closed:
            raise ValueError("native source double is closed")
        # This source double creates no files. Its public price is not evidence
        # of allocated backing; the real lease must keep all bytes pending.
        return []


def callback_metadata(request_id, kind, role, kernel=0):
    meta = {"schema": "pllm.fss.callback.v1", "kind": kind, "role": role,
        "kernel": {"context": {"plan": "e"*64, "session": request_id,
            "operation": "f"*64, "first_tensor_index": 0},
            "plan_digest": "a"*64, "ordinal": kernel}}
    meta.update({"pc": 3, "packet_bytes_bound": 64} if kind == "material"
                else {"frame": 0, "frame_bytes": len(f"peer{role}-{kernel}".encode())})
    return p.canonical(meta)


@pytest.fixture
def double(monkeypatch):
    class Double:
        making_role = None
        reservations = []
        loaded = []
        natives = []
        native_threads = []
        sealed_roles = set()
        calls = []
        load_fail = False
        load_wait = False
        bad_admission = False
        kernels = 2
        admission_changes = {}
        capacity = "capsule"
        storage_reservations = []
        disk_threads = {}
        hold_role = None
        entered = threading.Event()
        exited = threading.Event()
        release = threading.Event()
        load_entered = threading.Event()
        load_release = threading.Event()
        load_cancelled = []
        peer_transform = None
        rpc_log = []

        @classmethod
        def memory_held(cls):
            return any(not row["closed"] for row in cls.reservations)

    @contextmanager
    def reserve(size):
        assert size == p.ROLE_MEMORY
        row = {"closed": False, "role": Double.making_role}
        Double.reservations.append(row)
        try:
            yield
        finally:
            assert not row["closed"]
            row["closed"] = True

    def metadata(experiment, *, expected_pins=None):
        if expected_pins is not None and expected_pins != Frozen.snapshot_pins:
            raise ValueError("wrong startup pins")
        return Frozen(Double.making_role, Double.capacity)

    def load(experiment, *, expected_pins, source, input_rows, outputs, cancelled):
        assert expected_pins == source.snapshot_pins
        assert Double.memory_held()
        if Double.capacity == "decoder":
            row = next(r for r in reversed(Double.storage_reservations)
                       if r["thread"] == threading.get_ident() and not r["closed"])
            row["role"] = source.role
        Double.load_entered.set()
        if Double.load_wait:
            assert Double.load_release.wait(5)
        Double.load_cancelled.append(cancelled())
        if Double.capacity == "decoder":
            assert any(r["role"] == source.role and not r["closed"] for r in Double.storage_reservations)
        owner = Loaded(source.role, input_rows, outputs, Double.capacity)
        Double.loaded.append(owner)
        if Double.load_fail:
            owner.close()  # loader owns its unpublished partial owner
            raise ValueError("injected private partial import detail")
        return owner

    class Native:
        def __init__(self, program, contract_bytes, request, role):
            assert not program.closed and contract_bytes == program.contract_bytes
            assert request.startswith(b"request:")
            self.request_id = request[8:].decode()
            self.role, self.closed = role, False
            Double.disk_threads[threading.get_ident()] = p.ROLES[role]
            self.stop = threading.Event()
            self.callbacks = None
            self.running = False
            Double.natives.append(self)

        def metadata(self):
            return p.canonical({"schema": "pllm.fss.role_admission.v1",
                "role": True if Double.bad_admission else self.role,
                "context": {"plan": "e"*64, "session": self.request_id,
                    "operation": "f"*64, "first_tensor_index": 0},
                "kernels": Double.kernels, "primitive_requests_per_party": Double.kernels,
                "frames_per_party": Double.kernels,
                "largest_packet_bytes": 64, "cumulative_packet_bytes_per_party_bound": 64 * Double.kernels,
                "guard_capacity": 10, "combined_reservation_bytes": 64 << 20,
                "peer_frame_bytes_bound": 64, "callback_metadata_bytes_bound": 1024,
                "input_frame_bytes": 272, "output_frame_bytes": 272,
                **({"capacity": "decoder", "guard_disk_bytes": 8192, "guard_reservation_bytes": 4096}
                   if Double.capacity == "decoder" else {}), **Double.admission_changes})

        def run(self, frame, callbacks):
            self.callbacks, self.running = callbacks, True
            Double.native_threads.append(threading.get_ident())
            try:
                if self.role == 2:
                    assert frame is None
                    for kernel in range(Double.kernels):
                        for holder in (0, 1):
                            callbacks.deliver(callback_metadata(self.request_id, "material", holder, kernel),
                                              f"material-{holder}-{kernel}".encode())
                else:
                    assert frame == f"input-{self.role}".encode()
                    assert Double.sealed_roles == set(p.HOLDERS)
                    Double.entered.set()
                    if Double.hold_role == p.ROLES[self.role]:
                        assert Double.release.wait(5)
                    for kernel in range(Double.kernels):
                        if self.stop.is_set():
                            raise ValueError("native cancellation")
                        Double.calls.append((self.role, "material"))
                        packet = callbacks.material(callback_metadata(self.request_id, "material", self.role, kernel))
                        assert packet == f"material-{self.role}-{kernel}".encode()
                        other = callbacks.exchange(callback_metadata(self.request_id, "peer", self.role, kernel),
                                                   f"peer{self.role}-{kernel}".encode())
                        assert other == f"peer{1-self.role}-{kernel}".encode()
                callbacks.finish()
                return None if self.role == 2 else f"final-{self.role}".encode()
            finally:
                self.running = False
                if self.role != 2:
                    Double.exited.set()

        def cancel(self):
            self.stop.set()
            if self.callbacks is not None:
                self.callbacks.cancel()

        def close(self):
            assert not self.running
            self.closed = True

    real_seal = worker.MaterialTape.seal
    def seal(tape):
        result = real_seal(tape)
        # Tape identity intentionally has no public role getter. Record at append
        # using canonical metadata, without reading its encrypted backing file.
        Double.sealed_roles.add(tape._test_role)
        return result
    real_append = worker.MaterialTape._append_locked
    def append(tape, meta, packet, window):
        tape._test_role = p.HOLDERS[p.metadata(meta)["role"]]
        return real_append(tape, meta, packet, window)

    monkeypatch.setattr(worker, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(worker, "resolve_client_source", metadata)
    monkeypatch.setattr(worker, "load_role_source", load)
    monkeypatch.setattr(worker._native, "FssRoleRequest", Native, raising=False)
    monkeypatch.setattr(worker.MaterialTape, "seal", seal)
    monkeypatch.setattr(worker.MaterialTape, "_append_locked", append)
    real_disk = worker.reserve_incremental_disk
    @contextmanager
    def reserve_storage(amount, *, directory):
        thread = threading.get_ident()
        row = {"role": Double.disk_threads.get(thread), "closed": False, "directory": directory,
               "amount": amount, "thread": thread}
        with real_disk(amount, directory=directory) as observation:
            row["lease"] = observation
            Double.storage_reservations.append(row)
            try:
                yield observation
            finally:
                assert all(n.closed for n in Double.natives if p.ROLES[n.role] == row["role"])
                assert all(n.closed for n in Double.loaded if n.role == row["role"])
                row["closed"] = True
    monkeypatch.setattr(worker, "reserve_incremental_disk", reserve_storage)
    return Double


class Routing(httpx.AsyncBaseTransport):
    def __init__(self, apps, double):
        self.apps, self.double = apps, double

    async def handle_async_request(self, request):
        role = next(r for r in p.ROLES if request.url.port == 7300+p.ROLES.index(r))
        if self.double.peer_transform is not None:
            request = self.double.peer_transform(request)
        response = await httpx.ASGITransport(app=self.apps[role]).handle_async_request(request)
        sender=next(r for r in p.ROLES if request.headers['authorization']==f'Bearer {key(r,role)}')
        phase='online' if request.url.path.endswith('/peer') else 'setup'
        self.double.rpc_log.append((sender,role,phase,len(request.content),int(response.headers['content-length'])))
        return response


@pytest_asyncio.fixture
async def cluster(double, monkeypatch, request):
    apps = {}
    options = getattr(request, "param", 300)
    options = options if type(options) is dict else {"ttl": options}
    double.capacity = options.get("capacity", "capsule")
    def outbound(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        assert kwargs["limits"].max_connections == 1
        return HTTPClient(transport=Routing(apps, double), **kwargs)
    monkeypatch.setattr(worker.httpx, "AsyncClient", outbound)
    async with AsyncExitStack() as stack:
        clients = {}
        exp = configuration(double.capacity)
        for role in p.ROLES:
            double.making_role = role
            apps[role] = worker.create_fss_worker_app(exp, role, client_key(role),
                peer_connections=connections(role), peer_credentials=credentials(role),
                ttl=options.get("ttl", 300))
            await stack.enter_async_context(apps[role].router.lifespan_context(apps[role]))
            clients[role] = await stack.enter_async_context(HTTPClient(
                transport=httpx.ASGITransport(app=apps[role]), base_url=ORIGINS[role],
                headers={"authorization": f"Bearer {client_key(role)}"}))

        class Cluster:
            request_id = "1"*64
            epochs = None

            async def manifests(self):
                values = {r: p.unpack((await clients[r].get('/v1/fss/manifest')).content) for r in p.ROLES}
                self.epochs = {r: m["epoch"] for r, m in values.items()}
                return values

            async def admit(self, roles=p.ROLES, request_id=None, **changes):
                if request_id:
                    self.request_id = request_id
                if self.epochs is None:
                    await self.manifests()
                results = {}
                for r in roles:
                    value = {"request": self.request_id, "epoch": self.epochs[r], "epochs": self.epochs,
                             "rows": 3, "outputs": 3, "contract": contract(capacity=double.capacity),
                             **({"remaining_seconds": options.get("remaining_seconds", 300)}
                                if double.capacity == "decoder" else {}), **changes}
                    results[r] = await clients[r].post('/v1/fss/admit', content=p.pack(value, limit=p.ADMISSION_LIMIT))
                return results

            async def post(self, role, action, value=None, *, raw=None, request_id=None, credential=None):
                return await clients[role].post(f'/v1/fss/{request_id or self.request_id}/{action}',
                    content=raw if raw is not None else (b'' if value is None else p.pack(value, limit=p.FRAME_LIMIT)),
                    headers={} if credential is None else {"authorization": f"Bearer {credential}"})

            async def bind(self, roles=p.ROLES):
                for r in roles:
                    response = await self.post(r, 'bind', {"request_frame": b'request:'+self.request_id.encode()})
                    assert response.status_code == 200, response.content

            async def ready(self):
                assert all(r.status_code == 200 for r in (await self.admit()).values())
                await self.bind()

            async def prepare(self, timeout=5):
                response = await asyncio.wait_for(self.post('dealer', 'prepare'), timeout)
                assert response.status_code == 200, response.content
                assert p.unpack(response.content) == {"prepared": True}

            async def inputs(self):
                for i,r in enumerate(p.HOLDERS):
                    assert (await self.post(r,'input',raw=f'input-{i}'.encode())).status_code == 200

            async def metrics(self, role):
                return (await clients[role].get('/v1/fss/metrics')).json()

        c = Cluster()
        c.clients, c.apps, c.double = clients, apps, double
        yield c
        double.release.set()
        double.load_release.set()
    assert all(r["closed"] for r in double.reservations)
    assert all(x.closed for x in double.loaded)
    assert all(x.closed for x in double.natives)
    assert all(r["closed"] for r in double.storage_reservations)


@pytest.mark.asyncio
@pytest.mark.parametrize('first',p.HOLDERS)
async def test_offline_barrier_then_direct_holder_execution_and_exact_counters(cluster, first):
    manifests = await cluster.manifests()
    assert all(m['schema']=='pllm.fss.worker.v1' and m['transport']==p.TRANSPORT for m in manifests.values())
    await cluster.ready()
    assert not cluster.double.calls
    await cluster.prepare()  # no input/native holder run needed to acknowledge all material
    assert cluster.double.sealed_roles == set(p.HOLDERS)
    dealer = p.unpack((await cluster.post('dealer','finish')).content)
    assert dealer['frame'] == b'' and dealer['storage'] == {}
    assert (await cluster.metrics('dealer'))['active_sessions']==0
    await cluster.inputs()
    assert (await cluster.post(first,'start')).status_code==200
    await asyncio.sleep(.02)  # first incoming frame may arrive before recipient starts
    other = next(r for r in p.HOLDERS if r!=first)
    assert (await cluster.post(other,'start')).status_code==200
    replies = await asyncio.wait_for(asyncio.gather(*(cluster.post(r,'finish') for r in p.HOLDERS)),5)
    assert all(r.status_code==200 for r in replies)
    values = [p.unpack(r.content) for r in replies]
    from pllm.runtime.fss_transport import _receipt
    for i,value in enumerate(values):
        timing = (await cluster.metrics(p.HOLDERS[i]))["phase_timing"]
        assert timing["peer_sends"] == cluster.double.kernels
        assert 0 < timing["exchange_callback_ns"] <= timing["online_ns"]
        assert value['frame']==f'final-{i}'.encode()
        assert value['storage']['state']=='finished'
        assert value['storage']['records_written']==value['storage']['records_read']==2
        assert _receipt(replies[i].content, p.HOLDERS[i])[2] == value['storage']
        assert value['peer_bytes']['dealer']==dict.fromkeys(value['peer_bytes']['dealer'],0)
    totals = dict.fromkeys(p.PEER_COUNTERS,0)
    for r,value in zip(p.ROLES,[*values,dealer]):
        expected=p.peer_bytes()
        for sender,recipient,phase,upload,download in cluster.double.rpc_log:
            if sender==r:
                expected[recipient][f'{phase}_upload_bytes']+=upload
                expected[recipient][f'{phase}_download_bytes']+=download
        assert value['peer_bytes']==expected
        for name,count in p.collect_peer_bytes(value['peer_bytes'],r).items():
            totals[name]+=count
    assert totals['peer_link.dealer.worker_a.setup_bytes']>0
    assert totals['peer_link.worker_a.dealer.setup_bytes']>0  # ACKs counted by dealer only
    assert totals['peer_link.worker_a.worker_b.online_bytes']>0
    assert all(totals[f'peer_link.dealer.{r}.online_bytes']==0 for r in p.HOLDERS)
    assert all(t!=threading.get_ident() for t in cluster.double.native_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize('role,action', [('worker_a','input'),('worker_a','start'),('dealer','input')])
async def test_early_or_dealer_input_burns_attempt(cluster,role,action):
    await cluster.ready()
    response=await cluster.post(role,action,raw=b'private' if action=='input' else b'')
    assert response.status_code==400
    assert (await cluster.metrics(role))['active_sessions']==0
    assert not cluster.double.calls


@pytest.mark.asyncio
async def test_auth_stale_session_and_no_dealer_incoming_channels(cluster):
    await cluster.ready()
    assert (await cluster.post('worker_a','material',{},credential=client_key('worker_a'))).status_code==401
    assert (await cluster.post('dealer','peer',{},credential=key('worker_a','dealer'))).status_code==401
    assert (await cluster.post('worker_a','peer',{},request_id='9'*64,
        credential=key('worker_b','worker_a'))).status_code==409
    assert (await cluster.metrics('worker_a'))['active_sessions']==1
    # Authenticated but wrong direction cannot act as dealer.
    assert (await cluster.post('worker_a','material',{},credential=key('worker_b','worker_a'))).status_code==400
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
async def test_partial_source_failure_burns_session_and_rolls_back_only_local_role(cluster):
    assert (await cluster.admit(roles=('dealer',)))['dealer'].status_code==200
    cluster.double.load_fail=True
    assert (await cluster.admit(roles=('worker_a',)))['worker_a'].status_code==400
    assert (await cluster.metrics('dealer'))['active_sessions']==1
    assert (await cluster.metrics('worker_a'))['active_sessions']==0
    cluster.double.load_fail=False
    assert (await cluster.admit(roles=('worker_a',)))['worker_a'].status_code==400
    assert (await cluster.admit(roles=('worker_a',),request_id='2'*64))['worker_a'].status_code==200
    assert (await cluster.post('dealer','cancel',request_id='1'*64)).status_code==200


@pytest.mark.asyncio
@pytest.mark.parametrize('change',['epoch','contract','bool_rows','same_epochs'])
async def test_admission_checks_before_payload_load(cluster,change):
    await cluster.manifests()
    changes={'epoch':'f'*64} if change=='epoch' else {'contract':b'wrong'} if change=='contract' else (
        {'rows':True} if change=='bool_rows' else {'epochs':dict.fromkeys(p.ROLES,cluster.epochs['worker_a'])})
    response=(await cluster.admit(roles=('worker_a',),**changes))['worker_a']
    assert response.status_code==400
    assert not cluster.double.loaded
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
async def test_native_admission_before_tape_and_second_bind_burns(cluster):
    await cluster.admit()
    cluster.double.bad_admission=True
    reply=await cluster.post('worker_a','bind',{'request_frame':b'request:'+cluster.request_id.encode()})
    assert reply.status_code==400
    assert cluster.double.natives[-1].closed
    cluster.double.bad_admission=False
    await cluster.bind(roles=('dealer',))
    assert (await cluster.post('dealer','bind',{'request_frame':b'request:'+cluster.request_id.encode()})).status_code==400
    assert (await cluster.metrics('dealer'))['active_sessions']==0


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation',['sequence','role','epoch','metadata','seal_early'])
async def test_authenticated_material_errors_burn_complete_owner(cluster,mutation):
    await cluster.ready()
    message={'sender':'dealer','sender_epoch':cluster.epochs['dealer'],
        'recipient_epoch':cluster.epochs['worker_a'],'sequence':0,
        'metadata':callback_metadata(cluster.request_id,'material',0),'packet':b'packet'}
    action='material'
    if mutation=='sequence': message['sequence']=1
    elif mutation=='role': message['metadata']=callback_metadata(cluster.request_id,'material',1)
    elif mutation=='epoch': message['sender_epoch']='f'*64
    elif mutation=='metadata': message['metadata']=message['metadata']+b' '
    else:
        action='seal'; del message['metadata']; del message['packet']
    assert (await cluster.post('worker_a',action,message,credential=key('dealer','worker_a'))).status_code==400
    assert (await cluster.metrics('worker_a'))['active_sessions']==0
    assert next(x for x in cluster.double.loaded if x.role=='worker_a').closed


@pytest.mark.asyncio
async def test_material_replay_and_no_material_after_seal(cluster):
    await cluster.ready()
    message={'sender':'dealer','sender_epoch':cluster.epochs['dealer'],
        'recipient_epoch':cluster.epochs['worker_a'],'sequence':0,
        'metadata':callback_metadata(cluster.request_id,'material',0),'packet':b'packet'}
    assert (await cluster.post('worker_a','material',message,credential=key('dealer','worker_a'))).status_code==200
    assert (await cluster.post('worker_a','material',message,credential=key('dealer','worker_a'))).status_code==400


@pytest.mark.asyncio
async def test_material_after_seal_is_forbidden(cluster):
    await cluster.ready(); await cluster.prepare()
    assert (await cluster.post('worker_a','material',{},credential=key('dealer','worker_a'))).status_code==400
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
async def test_tape_creation_failure_closes_already_admitted_native_owner(cluster,monkeypatch):
    await cluster.admit()
    real=worker.MaterialTape
    class BrokenTape:
        price=staticmethod(real.price)
        def __init__(self,*args,**kwargs): raise ValueError('disk unavailable')
    monkeypatch.setattr(worker,'MaterialTape',BrokenTape)
    response=await cluster.post('worker_a','bind',{'request_frame':b'request:'+cluster.request_id.encode()})
    assert response.status_code==400
    assert cluster.double.natives[-1].closed
    assert not cluster.double.calls
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
@pytest.mark.parametrize("role", p.HOLDERS)
@pytest.mark.parametrize("retirement", [
    "normal", "cancel", "append", "constructor", "before_close", "after_close",
    "disk_exit", "memory_exit", "append_memory_exit", "send_and_memory_exit",
    "send_clear", "send_clear_failure", "endpoint_clear", "endpoint_clear_failure",
])
async def test_holder_tape_settlement_owns_original_charges(double, monkeypatch, role, retirement):
    request = "1" * 64
    double.making_role = role
    memory, disk = resources._ClientCapacity(), resources._DiskCapacity()
    monkeypatch.setattr(resources, "_capacity", memory)
    monkeypatch.setattr(resources, "_disk_capacity", disk)
    monkeypatch.setattr(memory, "observe", lambda: SimpleNamespace(headroom_bytes=4 * p.ROLE_MEMORY))
    monkeypatch.setattr(worker, "reserve_incremental_memory", resources.reserve_incremental_memory)
    monkeypatch.setattr(double, "memory_held", lambda: bool(memory._owners))
    app = worker.create_fss_worker_app(configuration(), role, client_key(role),
        peer_connections=connections(role), peer_credentials=credentials(role))
    normal = retirement in {"normal", "send_clear", "endpoint_clear"}
    frame_cleanup = retirement in {
        "send_clear", "send_clear_failure", "endpoint_clear", "endpoint_clear_failure",
    }
    clear_failed = retirement in {"send_clear_failure", "endpoint_clear_failure"}
    memory_exit = retirement in {"memory_exit", "append_memory_exit", "send_and_memory_exit"}
    file_refuses = retirement in {"cancel", "append", "constructor"}
    real_file = fss_tape.tempfile.TemporaryFile
    handles, proxies, close_calls = [], [], []
    original_disk = {}

    class TapeFile:
        def __init__(self, **kwargs):
            original_disk.update(disk._owners)
            self.handle = real_file(**kwargs)
            handles.append(self.handle)
            proxies.append(weakref.ref(self))

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def close(self):
            close_calls.append(True)
            if file_refuses:
                raise OSError("injected close refusal")
            self.handle.close()

    def fail_operation(*_, **__):
        raise fss_tape.MaterialTapeError("injected tape operation failure")

    native_call = worker.native_call

    async def fail_cleanup_call(function, *args, **kwargs):
        is_tape_close = (isinstance(getattr(function, "__self__", None), fss_tape.MaterialTape)
                         and function.__name__ == "close")
        if is_tape_close and retirement == "before_close":
            raise OSError("injected submission refusal")
        if function.__name__ == "__exit__" and retirement == "disk_exit":
            raise OSError("injected disk reservation exit refusal")
        result = await native_call(function, *args, **kwargs)
        if is_tape_close and retirement == "after_close":
            raise OSError("injected result loss")
        return result

    monkeypatch.setattr(worker, "native_call", fail_cleanup_call)
    shutdown = nullcontext() if normal or memory_exit or frame_cleanup else pytest.raises(worker._RetirementFailed)
    try:
        with shutdown:
            async with app.router.lifespan_context(app), HTTPClient(
                    transport=httpx.ASGITransport(app), base_url=ORIGINS[role],
                    headers={"authorization": f"Bearer {client_key(role)}"}) as client:
                manifest = p.unpack((await client.get("/v1/fss/manifest")).content)
                epoch = manifest["epoch"]
                epochs = {"worker_a": "1" * 64, "worker_b": "2" * 64, "dealer": "3" * 64, role: epoch}
                admission = {"request": request, "epoch": epoch, "epochs": epochs,
                             "rows": 3, "outputs": 3, "contract": contract()}
                assert (await client.post("/v1/fss/admit", content=p.pack(admission))).status_code == 200
                observe_retirement = app.state.retirement_observer(request)
                original = dict(memory._owners)
                retained = next(iter(original)).retained
                assert retained.pending_retirement
                custody = retained._failed[0]
                with pytest.raises(worker._RetirementFailed):
                    retained.drain_failed()  # Live attempt cannot authorize release.
                backend_exits = []
                if memory_exit:
                    manager = retained._manager

                    class ExitFails:
                        def __exit__(self, *exc):
                            backend_exits.append(True)
                            manager.__exit__(*exc)
                            raise OSError("injected reservation exit failure")

                    monkeypatch.setattr(retained, "_manager", ExitFails())

                path = f"/v1/fss/{request}"
                with monkeypatch.context() as patch:
                    patch.setattr(fss_tape.tempfile, "TemporaryFile", TapeFile)
                    if retirement == "constructor":
                        patch.setattr(fss_tape.AESGCM, "generate_key", fail_operation)
                    bound = await client.post(f"{path}/bind", content=p.pack(
                        {"request_frame": b"request:" + request.encode()}))

                if retirement == "constructor":
                    assert bound.status_code == 400 and not bound.content
                else:
                    assert bound.status_code == 200
                    if retirement in {"cancel", "before_close", "after_close", "disk_exit"}:
                        with pytest.raises(worker._RetirementFailed):
                            await client.post(f"{path}/cancel")
                    elif retirement == "memory_exit":
                        with pytest.raises(OSError, match="injected reservation exit failure"):
                            await client.post(f"{path}/cancel")
                    elif retirement == "send_and_memory_exit":
                        primary = OSError("injected send failure")

                        async def fail_send(message):
                            if message["type"] == "http.response.body":
                                raise primary

                        with pytest.raises(OSError) as caught:
                            await app(post_scope(role, request, "cancel"), empty_request, fail_send)
                        assert caught.value is primary
                    elif frame_cleanup:
                        primary = OSError("injected payload failure")
                        is_send = retirement.startswith("send_")
                        clear_owner = delegated_worker if is_send else p
                        clear_name = "_clear_failure_frames" if is_send else "clear_failure_frames"
                        clear_frames = getattr(clear_owner, clear_name)
                        payload = b"retained endpoint input"
                        cleared = []

                        async def fail_send(message):
                            if message["type"] == "http.response.body":
                                raise primary

                        async def fail_receive():
                            message = {"body": payload}
                            if message["body"]:
                                raise primary

                        async def send_rejection(message):
                            if message["type"] == "http.response.start":
                                assert message["status"] == (500 if clear_failed else 400)

                        def clear(error):
                            assert error is primary
                            assert memory._owners == original
                            with pytest.raises(worker._RetirementFailed):
                                retained.drain_failed()
                            cleared.append(error)
                            if clear_failed:
                                raise RuntimeError("injected traceback cleanup refusal")
                            clear_frames(error)

                        with monkeypatch.context() as patch:
                            patch.setattr(clear_owner, clear_name, clear)
                            scope = post_scope(role, request, "cancel")
                            if is_send or clear_failed:
                                with pytest.raises(OSError) as caught:
                                    await app(scope, empty_request if is_send else fail_receive,
                                              fail_send if is_send else send_rejection)
                                assert caught.value is primary
                            else:
                                await app(scope, fail_receive, send_rejection)
                        assert cleared == [primary]
                        tb = primary.__traceback__
                        failure_function = fail_send if is_send else fail_receive
                        while tb is not None and tb.tb_frame.f_code is not failure_function.__code__:
                            tb = tb.tb_next
                        assert tb is not None
                        retained_body = tb.tb_frame.f_locals.get("message", {}).get("body")
                        expected_body = p.pack({"retired": True}) if is_send else payload
                        assert retained_body == (expected_body if clear_failed else None)
                        if clear_failed:
                            # Even later cleanup of the same traceback is not
                            # refund authority for the abandoned reservation.
                            clear_frames(primary)
                    elif retirement in {"append", "append_memory_exit"}:
                        monkeypatch.setattr(fss_tape.MaterialTape, "_append_locked", fail_operation)
                        material = {"sender": "dealer", "sender_epoch": epochs["dealer"],
                                    "recipient_epoch": epoch, "sequence": 0,
                                    "metadata": callback_metadata(request, "material", 0), "packet": b"packet"}
                        rejected = await client.post(f"{path}/material", content=p.pack(material),
                            headers={"authorization": f"Bearer {key('dealer', role)}"})
                        assert rejected.status_code == 400 and not rejected.content
                    else:
                        retired = await client.post(f"{path}/cancel")
                        assert p.unpack(retired.content) == {"retired": True}

                expected_disk = {} if normal or memory_exit or frame_cleanup else original_disk
                assert original_disk and disk._owners == expected_disk
                assert all(n.closed for n in (*double.natives, *double.loaded))
                assert await asyncio.wait_for(observe_retirement(), 1) is normal
                if normal:
                    assert not memory._owners and not disk._owners and handles[0].closed
                    assert (await client.post(f"{path}/cancel")).status_code == 200
                else:
                    assert memory._owners == original
                    assert handles[0].closed == (
                        memory_exit or frame_cleanup or retirement in {"after_close", "disk_exit"})
                    if not (memory_exit or frame_cleanup):
                        assert all(not row["closed"] for row in double.storage_reservations)
                        for _ in range(2):
                            assert (await client.post(f"{path}/cancel")).status_code == 400
                        assert (await client.post("/v1/fss/admit", content=p.pack(admission))).status_code == 409
                    assert retained.pending_retirement

        expected_closes = [] if retirement == "before_close" else [True]
        assert close_calls == expected_closes
        if not normal:
            # The failed shutdown cannot refund either charge. Verify custody
            # through the process ledger, independent of the app's active slot.
            del app, client, shutdown
            gc.collect()
            assert next(iter(memory._owners)).retained is retained
            assert retained._failed == (custody,) and custody.tape is not None
            if not handles[0].closed:
                assert custody.tape._file is proxies[0]() and proxies[0]() is not None
            for _ in range(2):
                with pytest.raises((worker._RetirementFailed, resources.NetworkError)):
                    retained.drain_failed()
            assert close_calls == expected_closes
            assert disk._owners == expected_disk and memory._owners == original
            assert backend_exits == ([True] if memory_exit else [])
    finally:
        for handle in handles:
            handle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", p.HOLDERS)
@pytest.mark.parametrize("published", [False, True])
async def test_holder_refuses_work_if_custody_publication_raises(double, monkeypatch, role, published):
    double.making_role = role
    memory = resources._ClientCapacity()
    monkeypatch.setattr(resources, "_capacity", memory)
    monkeypatch.setattr(memory, "observe", lambda: SimpleNamespace(headroom_bytes=4 * p.ROLE_MEMORY))
    monkeypatch.setattr(worker, "reserve_incremental_memory", resources.reserve_incremental_memory)
    publish = resources._MemoryReservation.retain_failed
    primary = asyncio.CancelledError("injected publication refusal")

    def refuse(manager, owners):
        if published:
            publish(manager, owners)
        raise primary

    monkeypatch.setattr(resources._MemoryReservation, "retain_failed", refuse)
    app = worker.create_fss_worker_app(configuration(), role, client_key(role),
        peer_connections=connections(role), peer_credentials=credentials(role))
    async with app.router.lifespan_context(app), HTTPClient(
            transport=httpx.ASGITransport(app), base_url=ORIGINS[role],
            headers={"authorization": f"Bearer {client_key(role)}"}) as client:
        with pytest.raises(asyncio.CancelledError) as caught:
            await client.post("/v1/fss/admit", content=b"")
        assert caught.value is primary
        assert not memory._owners and not double.loaded and not double.natives


@pytest.mark.asyncio
async def test_cancel_waits_for_native_thread_before_refund(cluster):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    cluster.double.hold_role='worker_a'
    assert (await cluster.post('worker_a','start')).status_code==200
    assert await asyncio.to_thread(cluster.double.entered.wait,2)
    loaded=next(x for x in cluster.double.loaded if x.role=='worker_a')
    before=[r for r in cluster.double.reservations if not r['closed']]
    cancel=asyncio.create_task(cluster.post('worker_a','cancel'))
    await asyncio.sleep(.03)
    assert not cancel.done() and not loaded.closed
    assert all(not r['closed'] for r in before)
    cluster.double.release.set()
    assert (await asyncio.wait_for(cancel,3)).status_code==200
    assert loaded.closed and cluster.double.exited.is_set()
    assert (await cluster.metrics('worker_a'))['active_sessions']==0
    assert (await cluster.post('worker_a','cancel')).status_code==200


@pytest.mark.asyncio
async def test_two_cancel_callers_join_same_cleanup_without_self_join(cluster):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    cluster.double.hold_role='worker_a'
    assert (await cluster.post('worker_a','start')).status_code==200
    assert await asyncio.to_thread(cluster.double.entered.wait,2)
    first=asyncio.create_task(cluster.post('worker_a','cancel'))
    await asyncio.sleep(.01)
    second=asyncio.create_task(cluster.post('worker_a','cancel'))
    await asyncio.sleep(.01)
    assert not first.done() and not second.done()
    cluster.double.release.set()
    assert all(r.status_code==200 for r in await asyncio.wait_for(asyncio.gather(first,second),3))


@pytest.mark.asyncio
async def test_cancelled_source_import_drains_late_returned_owner(cluster):
    cluster.double.load_wait=True
    task=asyncio.create_task(cluster.admit(roles=('worker_a',)))
    assert await asyncio.to_thread(cluster.double.load_entered.wait,2)
    held=next(r for r in reversed(cluster.double.reservations) if not r['closed'])
    task.cancel(); await asyncio.sleep(.02); task.cancel()
    assert not task.done() and not held['closed']
    cluster.double.load_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task,3)
    assert held['closed'] and cluster.double.loaded[-1].closed
    assert cluster.double.load_cancelled[-1] is True
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
async def test_seen_ledger_saved_request_bound_and_no_retry(cluster):
    for n in range(1,9):
        response=(await cluster.admit(roles=('worker_a',),request_id=f'{n:064x}',contract=b'wrong'))['worker_a']
        assert response.status_code==400
    assert (await cluster.admit(roles=('worker_a',),request_id='f'*64))['worker_a'].status_code==409
    assert (await cluster.metrics('worker_a'))['seen_requests']==8


@pytest.mark.asyncio
async def test_peer_out_of_order_burns_but_ready_mailbox_accepts_one(cluster):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    message={'sender':'worker_b','epochs':cluster.epochs,'sequence':1,
        'metadata':callback_metadata(cluster.request_id,'peer',1),'frame':b'peer1-0'}
    assert (await cluster.post('worker_a','peer',message,credential=key('worker_b','worker_a'))).status_code==400
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
async def test_peer_matching_rejects_other_plan_before_native_reply(cluster):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    def mutate(request):
        if request.url.path.endswith('/peer'):
            value=p.unpack(request.content,limit=p.FRAME_LIMIT)
            meta=p.metadata(value['metadata'])
            meta['kernel']['plan_digest']='d'*64
            value['metadata']=p.canonical(meta)
            return httpx.Request(request.method,request.url,headers=request.headers,content=p.pack(value,limit=p.FRAME_LIMIT))
        return request
    cluster.double.peer_transform=mutate
    for role in p.HOLDERS:
        assert (await cluster.post(role,'start')).status_code==200
    for _ in range(200):
        a=await cluster.metrics('worker_a'); b=await cluster.metrics('worker_b')
        if a['active_sessions']==b['active_sessions']==0: break
        await asyncio.sleep(.005)
    assert a['active_sessions']==b['active_sessions']==0
    assert all(n.closed for n in cluster.double.natives if n.role in (0,1))


@pytest.mark.asyncio
async def test_mailbox_backpressure_reads_no_second_body_and_cancel_drains(cluster,monkeypatch):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    def message(sequence):
        return {'sender':'worker_b','epochs':cluster.epochs,'sequence':sequence,
            'metadata':callback_metadata(cluster.request_id,'peer',1,sequence),'frame':f'peer1-{sequence}'.encode()}
    assert (await cluster.post('worker_a','peer',message(0),credential=key('worker_b','worker_a'))).status_code==200
    reads=[]
    old_body=worker._body
    async def body(request,limit):
        if request.path_params.get('action')=='peer': reads.append(True)
        return await old_body(request,limit)
    monkeypatch.setattr(worker,'_body',body)
    waiting=asyncio.create_task(cluster.post('worker_a','peer',message(1),credential=key('worker_b','worker_a')))
    await asyncio.sleep(.02)
    assert not waiting.done() and not reads
    assert (await asyncio.wait_for(cluster.post('worker_a','cancel'),2)).status_code==200
    await asyncio.gather(waiting,return_exceptions=True)
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


@pytest.mark.asyncio
@pytest.mark.parametrize('cluster',[.5],indirect=True)
async def test_ttl_retires_bound_source_and_tape_without_timer_self_join(cluster):
    await cluster.ready()
    await asyncio.sleep(.65)
    assert all(x.closed for x in cluster.double.loaded)
    assert all(x.closed for x in cluster.double.natives)
    assert (await cluster.metrics('dealer'))['active_sessions']==0


@pytest.mark.asyncio
async def test_shutdown_joins_blocked_native_before_owner_refund(cluster):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    cluster.double.hold_role='worker_a'
    assert (await cluster.post('worker_a','start')).status_code==200
    assert await asyncio.to_thread(cluster.double.entered.wait,2)
    loaded=next(x for x in cluster.double.loaded if x.role=='worker_a')
    # The lifespan has no startup mutation; nested exit directly exercises the
    # same real shutdown path while the fixture retains final cleanup ownership.
    context=cluster.apps['worker_a'].router.lifespan_context(cluster.apps['worker_a'])
    await context.__aenter__()
    shutdown=asyncio.create_task(context.__aexit__(None,None,None))
    await asyncio.sleep(.02)
    assert not shutdown.done() and not loaded.closed
    cluster.double.release.set()
    await asyncio.wait_for(shutdown,3)
    assert loaded.closed


@pytest.mark.asyncio
async def test_single_active_and_bounded_body_before_import(cluster):
    await cluster.ready()
    assert (await cluster.clients['dealer'].post('/v1/fss/admit',content=b'bad')).status_code==409
    response=await cluster.clients['worker_a'].post(f'/v1/fss/{cluster.request_id}/input',content=b'bad',
        headers={'content-length':str(273)})
    assert response.status_code==400
    assert (await cluster.metrics('worker_a'))['active_sessions']==0


def post_scope(role, request, action):
    return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": f"/v1/fss/{request}/{action}", "raw_path": b"/",
            "query_string": b"", "root_path": "", "server": ("127.0.0.1", 7300 + p.ROLES.index(role)),
            "client": ("127.0.0.1", 1),
            "headers": [(b"authorization", f"Bearer {client_key(role)}".encode()), (b"content-length", b"0")]}


async def empty_request():
    return {"type": "http.request", "body": b"", "more_body": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("role", p.HOLDERS)
@pytest.mark.parametrize("failure", [
    "clean", "refused", "cancelled_native", "cancelled_base_exception", "shutdown_native", "translated_callback",
])
async def test_detached_holder_run_frame_custody(cluster, monkeypatch, role, failure):
    memory = resources._ClientCapacity()
    monkeypatch.setattr(resources, "_capacity", memory)
    monkeypatch.setattr(memory, "observe", lambda: SimpleNamespace(headroom_bytes=8 * p.ROLE_MEMORY))
    monkeypatch.setattr(worker, "reserve_incremental_memory", resources.reserve_incremental_memory)
    monkeypatch.setattr(cluster.double, "memory_held", lambda: bool(memory._owners))
    assert (await cluster.admit(roles=(role,)))[role].status_code == 200
    token, = memory._owners
    amount = memory._owners[token]
    retained = token.retained
    observe = cluster.apps[role].state.retirement_observer(cluster.request_id)
    assert all(r.status_code == 200 for r in (
        await cluster.admit(roles=tuple(other for other in p.ROLES if other != role))).values())
    await cluster.bind()
    await cluster.prepare()
    await cluster.inputs()

    native = next(n for n in cluster.double.natives if p.ROLES[n.role] == role)
    jobs = []
    entered = asyncio.Event()
    retiring = asyncio.Event()
    draining = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    class NativeUnwind(BaseException):
        pass

    primary = (NativeUnwind if failure == "cancelled_base_exception" else OSError)("injected native run failure")
    callback_failures, cleared = [], []
    clear_frames = p.clear_failure_frames

    def fail_run(frame, callbacks):
        jobs.append(callbacks.attempt.job)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        if failure == "translated_callback":
            try:
                callbacks.exchange(None, frame)
            except ValueError as error:
                assert callback_failures == [error]
            # Like PyO3, surface a distinct error without the callback context.
            raise ValueError("translated native error")
        raise primary

    def clear(error):
        if (failure == "translated_callback" and threading.get_ident() != loop_thread
                and str(error) == "FuseFSS callback metadata exceeds admission"):
            callback_failures.append(error)
            raise RuntimeError("injected callback clear refusal")
        if error is primary:
            cleared.append(error)
            if failure != "clean":
                raise RuntimeError("injected native clear refusal")
        clear_frames(error)

    monkeypatch.setattr(native, "run", fail_run)
    monkeypatch.setattr(p, "clear_failure_frames", clear)
    cancel = native.cancel
    cancellation_at_release = []

    def release_on_loop():
        cancellation_at_release.append(jobs[0].cancelling())
        release.set()
        retiring.set()

    def release_on_cancel():
        cancel()
        loop.call_soon_threadsafe(release_on_loop)

    monkeypatch.setattr(native, "cancel", release_on_cancel)
    try:
        assert (await cluster.post(role, "start")).status_code == 200
        await asyncio.wait_for(entered.wait(), 2)
        job, = jobs
        if failure == "cancelled_base_exception":
            import sys

            cancellations, native_tasks = [], []
            # The cancel hook is captured when run starts. Intercept the
            # second shield to release native only after the join is armed.
            shield = asyncio.shield

            def observe_join(task):
                future = shield(task)
                if asyncio.current_task() is job:
                    native_tasks.append(task)
                    cancellations.append(sys.exception())
                    assert isinstance(cancellations[-1], asyncio.CancelledError)
                    assert not task.done()
                    draining.set()
                return future

            monkeypatch.setattr(asyncio, "shield", observe_join)
            job.cancel("original holder cancellation")
            await asyncio.wait_for(draining.wait(), 2)
            assert not job.done() and not cleared and memory._owners[token] == amount
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await job
            original, = cancellations
            native_task, = native_tasks
            assert original is caught.value and original.args == ("original holder cancellation",)
            assert native_task.done() and native_task.exception() is primary
            assert caught.value.__notes__ == ["cancelled native cleanup: NativeUnwind"]
            assert cleared == [primary]
            assert (await cluster.post(role, "cancel")).status_code == 200
        elif failure in {"cancelled_native", "shutdown_native"}:
            if failure == "cancelled_native":
                # Cancel the attempt-owned run while native still owns bytes;
                # the ordinary cancel endpoint owns the retirement join.
                job.cancel()
                assert (await cluster.post(role, "cancel")).status_code == 200
            else:
                app = cluster.apps[role]
                async with app.router.lifespan_context(app):
                    pass
                assert cancellation_at_release == [1]
            with pytest.raises(asyncio.CancelledError):
                await job
        else:
            release.set()
            error_type = ValueError if failure == "translated_callback" else OSError
            with pytest.raises(error_type) as caught:
                await asyncio.wait_for(asyncio.shield(job), 2)
            if failure != "translated_callback":
                assert caught.value is primary
            else:
                assert str(caught.value) == "translated native error"
            await asyncio.wait_for(retiring.wait(), 2)
            assert (await cluster.post(role, "cancel")).status_code == 200
        assert await asyncio.wait_for(observe(), 2) is (failure == "clean")
        assert native.closed
        if failure != "translated_callback":
            assert cleared and all(error is primary for error in cleared)
            held = primary
            code = fail_run.__code__
        else:
            held, = callback_failures
            code = next(tb.tb_frame.f_code for tb in traceback_chain(held)
                        if tb.tb_frame.f_code.co_name == "exchange" and "self" in tb.tb_frame.f_locals)
        frame, = (tb.tb_frame for tb in traceback_chain(held) if tb.tb_frame.f_code is code)
        if failure == "clean":
            assert "frame" not in frame.f_locals and token not in memory._owners
        else:
            assert frame.f_locals["frame"] == f"input-{native.role}".encode()
            assert memory._owners[token] == amount and token.retained is retained
            assert retained.pending_retirement
            for _ in range(2):
                with pytest.raises(worker._RetirementFailed):
                    retained.drain_failed()
                assert memory._owners[token] == amount
    finally:
        release.set()


def traceback_chain(error):
    trace = error.__traceback__
    while trace is not None:
        yield trace
        trace = trace.tb_next


@pytest.mark.asyncio
async def test_finish_response_retains_reservation_through_blocked_send(cluster):
    await cluster.ready(); await cluster.prepare()
    held=[r for r in cluster.double.reservations if not r['closed']]
    sending, release=asyncio.Event(),asyncio.Event()
    messages=[]
    async def send(message):
        messages.append(message)
        if message['type']=='http.response.body':
            sending.set(); await release.wait()
    task=asyncio.create_task(cluster.apps["dealer"](
        post_scope("dealer", cluster.request_id, "finish"), empty_request, send))
    try:
        await asyncio.wait_for(sending.wait(),2)
        assert all(not r['closed'] for r in held)
        assert next(x for x in cluster.double.loaded if x.role=='dealer').closed
    finally:
        release.set(); await asyncio.wait_for(task,2)
    assert sum(r['closed'] for r in held)==1
    assert next(m for m in messages if m['type']=='http.response.start')['status']==200


@pytest.mark.asyncio
@pytest.mark.parametrize("role", p.HOLDERS)
@pytest.mark.parametrize("outcome", ["sent", "send_error", "disconnect"])
async def test_holder_retirement_observer_joins_final_finish_send(cluster, role, outcome):
    await cluster.ready()
    await cluster.prepare()
    await cluster.inputs()
    for holder in p.HOLDERS:
        assert (await cluster.post(holder, "start")).status_code == 200
    app = cluster.apps[role]
    request = cluster.request_id
    observe = app.state.retirement_observer(request)
    assert app.state.retirement_observer("wrong request") is None
    assert cluster.apps["dealer"].state.retirement_observer(request) is None
    assert await asyncio.to_thread(app.state.retirement_observer, request) is None
    with pytest.raises(RuntimeError, match="owning loop"):
        await asyncio.to_thread(lambda: asyncio.run(observe()))
    held = [row for row in cluster.double.reservations if not row["closed"]]
    sending, release = asyncio.Event(), asyncio.Event()
    sent = []

    async def send(message):
        if message["type"] == "http.response.body":
            # Reentrant duplicate cancel must never wait for this write.
            retired = await cluster.post(role, "cancel")
            assert p.unpack(retired.content) == {"retired": True}
            sending.set()
            await release.wait()
            if outcome == "send_error":
                raise OSError("injected send failure")
            sent.append(p.unpack(message["body"]))

    task = asyncio.create_task(app(post_scope(role, request, "finish"), empty_request, send))
    first, second, third = (asyncio.create_task(observe()) for _ in range(3))
    try:
        await asyncio.wait_for(sending.wait(), 2)
        assert next(n for n in cluster.double.loaded if n.role == role).closed
        assert next(n for n in cluster.double.natives if p.ROLES[n.role] == role).closed
        assert all(not row["closed"] for row in held)
        assert not any(waiter.done() for waiter in (first, second, third))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done() and not third.done()
        if outcome == "disconnect":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "send_error":
            release.set()
            with pytest.raises(OSError, match="injected send failure"):
                await asyncio.wait_for(task, 2)
        else:
            release.set()
            await asyncio.wait_for(task, 2)
            assert sent[0]["frame"] == f"final-{p.HOLDERS.index(role)}".encode()
        assert await asyncio.wait_for(second, 2) is True
        assert await asyncio.wait_for(third, 2) is True
        assert await observe() is True
        assert sum(row["closed"] for row in held) == 1
    finally:
        release.set()
        for pending in (task, first, second, third):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, first, second, third, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", p.HOLDERS)
@pytest.mark.parametrize("release", ["close", "drop", "unreturned", "duplicate_send"])
async def test_holder_retirement_observer_unsent_reply(cluster, monkeypatch, role, release):
    await cluster.ready()
    app = cluster.apps[role]
    request = cluster.request_id
    observe = app.state.retirement_observer(request)
    route = next(route for route in app.routes if route.path.endswith("/{action}"))
    scope = post_scope(role, request, "cancel")
    scope["path_params"] = {"request_id": request, "action": "cancel"}
    if release == "unreturned":
        retained = []
        response_type = worker._PayloadResponse
        close_attempt = worker._Attempt.close
        primary = asyncio.CancelledError("cancelled after retirement")

        class CapturedResponse(response_type):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                retained.append(self)

        async def interrupt(attempt):
            await close_attempt(attempt)
            raise primary

        with monkeypatch.context() as patch:
            patch.setattr(worker, "_PayloadResponse", CapturedResponse)
            patch.setattr(worker._Attempt, "close", interrupt)
            with pytest.raises(asyncio.CancelledError) as caught:
                await route.endpoint(Request(scope, empty_request))
            assert caught.value is primary
        assert retained[0].body == b"" and retained[0]._lease is None
    else:
        response = await route.endpoint(Request(scope, empty_request))
        assert response.body
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(observe(), .01)
        if release == "close":
            response.close()
            response.close()
        elif release == "duplicate_send":
            sending, resume = asyncio.Event(), asyncio.Event()

            async def send(message):
                if message["type"] == "http.response.body":
                    sending.set()
                    await resume.wait()

            task = asyncio.create_task(response(scope, empty_request, send))
            try:
                await asyncio.wait_for(sending.wait(), 2)
                assert response.body
                response.close()
                assert response.body
                with pytest.raises(RuntimeError, match="already sending"):
                    await response(scope, empty_request, send)
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(observe(), .01)
            finally:
                resume.set()
                await asyncio.wait_for(task, 2)
        else:
            ref = weakref.ref(response)
            del response
            gc.collect()
            assert ref() is None
    assert await asyncio.wait_for(observe(), 2) is True


@pytest.mark.parametrize('change',['duplicate_key','dns','remote_http','extra_incoming','extra_outgoing'])
def test_channels_fail_closed_before_source_and_reservation(double,change):
    c,credentials_map=connections('dealer'),credentials('dealer')
    if change=='duplicate_key': c['worker_a']=(ORIGINS['worker_a'],client_key('dealer'))
    elif change=='dns': c['worker_a']=('https://example.com',key('dealer','worker_a'))
    elif change=='remote_http': c['worker_a']=('http://192.0.2.1',key('dealer','worker_a'))
    elif change=='extra_incoming': credentials_map['worker_a']=key('worker_a','dealer')
    else: c['dealer']=('http://127.0.0.1:7309',key('dealer','dealer'))
    with pytest.raises(ValueError):
        worker.create_fss_worker_app(configuration(),'dealer',client_key('dealer'),
            peer_connections=c,peer_credentials=credentials_map)
    assert not double.reservations


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"kernels": True}, {"kernels": -1}, {"kernels": 1 << 64},
    {"primitive_requests_per_party": True}, {"primitive_requests_per_party": 1 << 64},
    {"frames_per_party": -1}, {"frames_per_party": 1 << 64}, {"guard_capacity": True},
    {"largest_packet_bytes": (16 << 20) + 1},
    {"cumulative_packet_bytes_per_party_bound": (256 << 20) + 1},
    {"primitive_requests_per_party": ((1 << 30) - (256 << 20)) // (4096 + 40) + 1,
     "largest_packet_bytes": 16 << 20, "cumulative_packet_bytes_per_party_bound": 256 << 20},
    {"peer_frame_bytes_bound": (16 << 20) + 1},
    {"callback_metadata_bytes_bound": 4097}, {"combined_reservation_bytes": (64 << 20) + 1},
])
async def test_native_count_and_byte_preflight_before_tape_or_run(cluster, monkeypatch, changes):
    await cluster.admit(roles=("worker_a",))
    cluster.double.admission_changes = changes
    def forbidden(*args, **kwargs):
        pytest.fail("invalid native admission reached tape/file/key")
    monkeypatch.setattr(worker.MaterialTape, "__init__", forbidden)
    response = await cluster.post("worker_a", "bind", {"request_frame": b"request:" + cluster.request_id.encode()})
    assert response.status_code == 400
    assert not cluster.double.native_threads
    assert cluster.double.natives[-1].closed and cluster.double.loaded[-1].closed
    assert (await cluster.metrics("worker_a"))["active_sessions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("ordinal", [2, True, -1, 1 << 64])
async def test_material_kernel_ordinal_uses_exact_native_count(cluster, ordinal):
    await cluster.ready()
    message = {"sender": "dealer", "sender_epoch": cluster.epochs["dealer"],
        "recipient_epoch": cluster.epochs["worker_a"], "sequence": 0,
        "metadata": callback_metadata(cluster.request_id, "material", 0, ordinal), "packet": b"packet"}
    assert (await cluster.post("worker_a", "material", message,
        credential=key("dealer", "worker_a"))).status_code == 400
    assert (await cluster.metrics("worker_a"))["active_sessions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("frame", 2), ("frame", True), ("frame", -1),
                                         ("frame", 1 << 64), ("kernel", 2), ("frame_bytes", 65)])
async def test_peer_callback_uses_native_kernel_frame_and_payload_maxima(cluster, field, value):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    meta = p.metadata(callback_metadata(cluster.request_id, "peer", 1))
    if field == "kernel": meta["kernel"]["ordinal"] = value
    else: meta[field] = value
    message = {"sender": "worker_b", "epochs": cluster.epochs, "sequence": 0,
               "metadata": p.canonical(meta), "frame": b"peer1-0"}
    assert (await cluster.post("worker_a", "peer", message,
        credential=key("worker_b", "worker_a"))).status_code == 400
    assert (await cluster.metrics("worker_a"))["active_sessions"] == 0


@pytest.mark.asyncio
async def test_callback_metadata_cannot_exceed_native_admitted_bytes(cluster):
    cluster.double.admission_changes = {"callback_metadata_bytes_bound": 32}
    await cluster.ready()
    message = {"sender": "dealer", "sender_epoch": cluster.epochs["dealer"],
        "recipient_epoch": cluster.epochs["worker_a"], "sequence": 0,
        "metadata": callback_metadata(cluster.request_id, "material", 0), "packet": b"packet"}
    assert (await cluster.post("worker_a", "material", message,
        credential=key("dealer", "worker_a"))).status_code == 400
    assert not cluster.double.native_threads


@pytest.mark.asyncio
async def test_bind_frame_replay_stays_bounded_by_burned_session_ledger(cluster):
    await cluster.admit(roles=("worker_a",))
    await cluster.bind(roles=("worker_a",))
    original = b"request:" + cluster.request_id.encode()
    assert (await cluster.post("worker_a", "cancel")).status_code == 200
    for number in range(2, 9):
        assert (await cluster.admit(roles=("worker_a",), request_id=f"{number:064x}"))["worker_a"].status_code == 200
        # One bind per burned session. A replay is rejected before constructing
        # another native owner, even with a fresh authenticated outer request ID.
        assert (await cluster.post("worker_a", "bind", {"request_frame": original})).status_code == 400
        assert len(cluster.double.natives) == 1
    assert (await cluster.metrics("worker_a"))["seen_requests"] == 8
    assert (await cluster.admit(roles=("worker_a",), request_id="9" * 64))["worker_a"].status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_delivery", [False, True])
async def test_preparation_wall_clock_partition_survives_retirement(cluster, monkeypatch, fail_delivery):
    from pllm.runtime.benchmark_delegated import FSS_PHASE_COUNTERS, fss_phase_timing_delta

    # Controlled wall clock, not a performance assertion. Four material RPCs
    # cost one second each; both seal RPCs cost three each. Native work outside
    # callbacks costs 2+5 seconds, independently of callback count.
    clock = SimpleNamespace(ns=0)
    monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: clock.ns)
    original = worker._native.FssRoleRequest.run
    def native_run(self, frame, callbacks):
        clock.ns += 2_000_000_000
        try:
            return original(self, frame, callbacks)
        finally:
            clock.ns += 5_000_000_000
    monkeypatch.setattr(worker._native.FssRoleRequest, "run", native_run)
    def delivery(request):
        clock.ns += 3_000_000_000 if request.url.path.endswith("/seal") else 1_000_000_000
        if fail_delivery:
            raise RuntimeError("private callback detail")
        return request
    cluster.double.peer_transform = delivery
    await cluster.ready()
    before = (await cluster.metrics("dealer"))["phase_timing"]
    assert before == dict.fromkeys(FSS_PHASE_COUNTERS, 0)
    clock.ns += 1_000_000_000_000  # Admission/control time is outside the native call.
    response = await cluster.post("dealer", "prepare")
    assert response.status_code == (400 if fail_delivery else 200)
    expected = {"preparation_calls": 1, "preparation_ns": (8 if fail_delivery else 17) * 10**9,
        "delivery_callback_ns": (1 if fail_delivery else 4) * 10**9,
        "seal_callback_ns": 0 if fail_delivery else 6 * 10**9, "online_calls": 0, "online_ns": 0,
        "peer_sends": 0, "exchange_callback_ns": 0}
    after = (await cluster.metrics("dealer"))["phase_timing"]
    assert after == expected
    assert fss_phase_timing_delta(before, after) == expected
    if not fail_delivery:
        reply = await cluster.post("dealer", "finish")
        assert set(p.unpack(reply.content)) == {"frame", "peer_bytes", "storage"}
    assert (await cluster.metrics("dealer"))["phase_timing"] == expected
    assert (await cluster.metrics("dealer"))["active_sessions"] == 0
    assert all(native.closed for native in cluster.double.natives if native.role == 2)


@pytest.mark.asyncio
async def test_cancelled_online_call_is_measured_once_after_native_drain(cluster, monkeypatch):
    await cluster.ready(); await cluster.prepare(); await cluster.inputs()
    clock = SimpleNamespace(ns=0)
    monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: clock.ns)
    cluster.double.hold_role = "worker_a"
    assert (await cluster.post("worker_a", "start")).status_code == 200
    assert await asyncio.to_thread(cluster.double.entered.wait, 2)
    clock.ns = 5_000_000_000
    cancel = asyncio.create_task(cluster.post("worker_a", "cancel"))
    await asyncio.sleep(.02)
    assert not cancel.done()
    assert (await cluster.metrics("worker_a"))["phase_timing"]["online_calls"] == 0
    clock.ns = 12_000_000_000
    cluster.double.release.set()
    assert (await asyncio.wait_for(cancel, 3)).status_code == 200
    after = (await cluster.metrics("worker_a"))["phase_timing"]
    assert after == {"preparation_calls": 0, "preparation_ns": 0, "delivery_callback_ns": 0,
        "seal_callback_ns": 0, "online_calls": 1, "online_ns": 12_000_000_000,
        "peer_sends": 0, "exchange_callback_ns": 0}
    assert (await cluster.post("worker_a", "cancel")).status_code == 200
    assert (await cluster.metrics("worker_a"))["phase_timing"] == after
