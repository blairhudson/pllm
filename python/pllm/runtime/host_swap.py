"""Opt-in Darwin resource readings. Import performs no host probes.

Mach swapouts are page-equivalent compressor swap activity, NOT psutil's Darwin
``sout`` (pageouts), and not physical disk I/O. Swap-used is a separate reading.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import sys
from threading import Lock

from pllm._benchmark_contract import RESOURCE_AVAILABILITY

AVAILABLE_SOURCE = RESOURCE_AVAILABILITY
FREE_SOURCE = "darwin.HOST_VM_INFO64.rev1.free_count-speculative_count"
PAGE_SOURCE = "darwin.host_page_size"
COUNTER_SOURCE = "darwin.HOST_VM_INFO64.rev1.swapouts"
ABI = "darwin.vm_statistics64.rev1.size152.words38.padding0"


class _VmStatisticsRev1(ctypes.Structure):
    _fields_ = [
        *[(name, ctypes.c_uint32) for name in
          ("free_count", "active_count", "inactive_count", "wire_count")],
        *[(name, ctypes.c_uint64) for name in
          ("zero_fill_count", "reactivations", "pageins", "pageouts", "faults",
           "cow_faults", "lookups", "hits", "purges")],
        ("purgeable_count", ctypes.c_uint32), ("speculative_count", ctypes.c_uint32),
        *[(name, ctypes.c_uint64) for name in
          ("decompressions", "compressions", "swapins", "swapouts")],
        *[(name, ctypes.c_uint32) for name in
          ("compressor_page_count", "throttled_count", "external_page_count", "internal_page_count")],
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


_SWAP_FIELDS = [("xsu_total", ctypes.c_uint64), ("xsu_avail", ctypes.c_uint64),
                ("xsu_used", ctypes.c_uint64), ("xsu_pagesize", ctypes.c_uint32),
                ("xsu_encrypted", ctypes.c_int)]


class _SwapUsage(ctypes.Structure):
    _fields_ = _SWAP_FIELDS


def _validate_swap_layout():
    if (_SwapUsage._fields_ != _SWAP_FIELDS or ctypes.sizeof(_SwapUsage) != 32
            or ctypes.alignment(_SwapUsage) != 8
            or sum(ctypes.sizeof(kind) for _, kind in _SwapUsage._fields_) != 32
            or any(getattr(_SwapUsage, name).offset != offset for (name, _), offset in
                   zip(_SWAP_FIELDS, (0, 8, 16, 24, 28)))):
        raise RuntimeError("unsupported Darwin xsw_usage ABI/padding")


@lru_cache(maxsize=1)
def _libsystem():
    offsets = {"free_count": 0, "inactive_count": 8, "pageouts": 40,
               "speculative_count": 92, "swapouts": 120,
               "total_uncompressed_pages_in_compressor": 144}
    # mach_init.h takes vm_size_t *, NOT natural_t *. On supported Darwin
    # LP64, vm_size_t is uintptr_t: both the binding and output allocation must
    # be eight bytes. Reject unsupported widths before loading/calling native
    # code; host_t/mach_port_t remain uint32_t.
    if (sys.platform != "darwin"
            or any(ctypes.sizeof(kind) != 8 for kind in
                   (ctypes.c_size_t, ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64))
            or ctypes.sizeof(ctypes.c_uint32) != 4 or ctypes.sizeof(ctypes.c_int) != 4):
        raise RuntimeError("unsupported Darwin LP64 vm_size_t/host ABI")
    if (ctypes.sizeof(_VmStatisticsRev1) != 152
            or ctypes.alignment(_VmStatisticsRev1) != 8
            or any(getattr(_VmStatisticsRev1, k).offset != v for k, v in offsets.items())
            or sum(ctypes.sizeof(t) for _, t in _VmStatisticsRev1._fields_) != 152):
        raise RuntimeError("unsupported Darwin VM statistics ABI/padding")
    _validate_swap_layout()
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_host_self.argtypes = []
    lib.mach_host_self.restype = ctypes.c_uint32
    lib.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(_VmStatisticsRev1), ctypes.POINTER(ctypes.c_uint32)]
    lib.host_statistics64.restype = ctypes.c_int
    lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
    lib.host_page_size.restype = ctypes.c_int
    lib.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
    lib.sysctlbyname.restype = ctypes.c_int
    lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.mach_port_deallocate.restype = ctypes.c_int
    return lib, ctypes.c_uint32.in_dll(lib, "mach_task_self_").value


def _uint(value, bits=64):
    return type(value) is int and 0 <= value < 1 << bits


def validate_observation(row):
    """Validate every sample, including injected/read-back telemetry."""
    identities = {"schema": "pllm.host_swap_observation.v1", "abi": ABI,
        "counter_source": COUNTER_SOURCE, "available_estimate_source": AVAILABLE_SOURCE,
        "free_source": FREE_SOURCE, "page_size_source": PAGE_SOURCE,
        "headroom_metric": "available_estimate_bytes"}
    if any(row.get(k) != v for k, v in identities.items()):
        raise RuntimeError("unknown Darwin resource identity")
    page = row.get("page_bytes")
    if type(page) is not int or page not in (4096, 16384, 65536):
        raise RuntimeError("unsupported Mach page size")
    free, spec, inactive = (row.get(k) for k in
        ("free_count_including_speculative", "speculative_count", "inactive_count"))
    if not all(_uint(n, 32) for n in (free, spec, inactive)) or spec > free:
        raise RuntimeError("invalid free/speculative/inactive counters")
    for key in ("free_bytes", "available_estimate_bytes", "physical_total_bytes",
                "swap_used_bytes", "swapout_pages", "swapout_bytes"):
        if not _uint(row.get(key)):
            raise RuntimeError("invalid resource byte/counter reading")
    if (row["physical_total_bytes"] <= 0
            or row["physical_total_bytes"] % page
            or row["free_bytes"] != (free - spec) * page
            or row["available_estimate_bytes"] != (free + inactive) * page
            or not row["free_bytes"] <= row["available_estimate_bytes"] <= row["physical_total_bytes"]
            or row["swapout_bytes"] != row["swapout_pages"] * page):
        raise RuntimeError("invalid resource formula/physical bounds")
    if row.get("pressure") not in {"normal", "warning", "critical"}:
        raise RuntimeError("missing/unknown memory pressure")
    return row


def validate_counter_identity(current, previous):
    validate_observation(current)
    validate_observation(previous)
    keys = ("schema", "abi", "counter_source", "page_bytes", "page_size_source",
            "available_estimate_source", "free_source", "physical_total_bytes")
    if any(current[k] != previous[k] for k in keys):
        raise RuntimeError("resource telemetry identity changed")
    if current["swapout_bytes"] < previous["swapout_bytes"]:
        raise RuntimeError("absolute swapouts counter regressed")


def _sysctl_fill(sysctlbyname, name, value, size=None):
    size = ctypes.c_size_t(ctypes.sizeof(value)) if size is None else size
    if (sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) != 0
            or size.value != ctypes.sizeof(value)):
        raise RuntimeError("missing/malformed resource sysctl")
    return value


def _sysctl(sysctlbyname, name, value, size=None):
    _sysctl_fill(sysctlbyname, name, value, size)
    return value.value


class _HostReadOwner:
    """Fixed local custody for at most one possible host send-right obligation."""

    def __init__(self):
        self.stats, self.count, self.page = _VmStatisticsRev1(), ctypes.c_uint32(38), ctypes.c_size_t()
        self.stats_ref, self.count_ref, self.page_ref = (
            ctypes.byref(self.stats), ctypes.byref(self.count), ctypes.byref(self.page))
        self.total, self.pressure, self.swap = ctypes.c_uint64(), ctypes.c_int(), _SwapUsage()
        self.total_size = ctypes.c_size_t(ctypes.sizeof(self.total))
        self.pressure_size = ctypes.c_size_t(ctypes.sizeof(self.pressure))
        self.swap_size = ctypes.c_size_t(ctypes.sizeof(self.swap))
        self.acquire_failure = RuntimeError("mach_host_self failed or returned an unknown port")
        self.statistics_failure = RuntimeError("invalid HOST_VM_INFO64 revision/field count")
        self.page_failure = RuntimeError("host_page_size failed")
        self.release_failure = RuntimeError("mach_port_deallocate failed")
        self.acquire_attempted = self.acquire_ack = False
        self.release_attempted = self.release_ack = False
        self.acquire_raw = self.release_raw = self.port = None
        self.statistics_raw = self.page_raw = None
        self.primary = self.release_error = None

    def store_acquire(self, raw):
        self.acquire_raw = raw

    def ack_acquire(self):
        raw = self.acquire_raw
        if not _uint(raw, 32) or raw == (1 << 32) - 1:
            raise self.acquire_failure  # Malformed/dead port is NOT known absence.
        self.port = raw
        self.acquire_ack = True

    def store_release(self, raw):
        self.release_raw = raw

    def ack_release(self):
        if type(self.release_raw) is not int or self.release_raw != 0:
            raise self.release_failure
        self.release_ack = True

    @property
    def outstanding_rights(self):
        if (not self.acquire_attempted or self.release_ack
                or self.acquire_ack and self.port == 0):
            return 0
        return 1  # Includes attempted acquisition with no interpreted return ACK.


class _HostReader:
    """One serialized domain, bounded active/last owners; no recovery or finalizer.

    Ordinary process/library integrity is assumed. The Python records conservatively
    charge result-delivery/ACK gaps; they do not prove physical ctypes outcomes or
    bound the memory reachable through exception tracebacks.
    """

    def __init__(self, backend=None, *, owner_factory=_HostReadOwner):
        self._lock = Lock()
        self._source, self._backend = backend, None
        self._owner_factory = owner_factory
        self.active = self.last = None

    def _capture_backend(self):
        if self._backend is None:
            lib, task = _libsystem() if self._source is None else self._source
            self._backend = (lib, task, lib.mach_host_self, lib.host_statistics64,
                             lib.host_page_size, lib.mach_port_deallocate, lib.sysctlbyname)
        return self._backend

    def _mach(self, owner, backend):
        _, task, acquire, statistics, page_size, release, _ = backend
        try:
            owner.acquire_attempted = True  # BEFORE the foreign call/result gap.
            owner.store_acquire(acquire())
            owner.ack_acquire()
            if not owner.acquire_ack or owner.port == 0:
                raise owner.acquire_failure
            owner.statistics_raw = statistics(owner.port, 4, owner.stats_ref, owner.count_ref)
            if owner.statistics_raw != 0 or owner.count.value != 38:
                raise owner.statistics_failure
            owner.page_raw = page_size(owner.port, owner.page_ref)
            if owner.page_raw != 0:
                raise owner.page_failure
        except BaseException as exc:
            owner.primary = exc
            raise
        finally:
            if owner.acquire_ack and owner.port and not owner.release_attempted:
                try:
                    owner.release_attempted = True  # Never retry an UNKNOWN release.
                    owner.store_release(release(task, owner.port))
                    owner.ack_release()
                    if not owner.release_ack:
                        raise owner.release_failure
                except BaseException as exc:
                    owner.release_error = exc
                    if owner.primary is None:
                        owner.primary = exc
                        raise

    def read(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("host reader busy")
        try:
            if self.active is not None:
                raise RuntimeError("host reader has an unresolved owner")
            _validate_swap_layout()
            backend = self._capture_backend()  # Lazy production load is serialized too.
            owner = self._owner_factory()  # Buffers, fixed state and errors BEFORE acquire.
            self.active = owner
            try:
                self._mach(owner, backend)
                sysctl = backend[-1]
                total = _sysctl(sysctl, b"hw.memsize", owner.total, owner.total_size)
                pressure = _sysctl(sysctl, b"kern.memorystatus_vm_pressure_level",
                                   owner.pressure, owner.pressure_size)
                swap = _sysctl_fill(sysctl, b"vm.swapusage", owner.swap, owner.swap_size)
                stats, page = owner.stats, owner.page.value
                row = {"schema": "pllm.host_swap_observation.v1", "abi": ABI,
                    "counter_source": COUNTER_SOURCE, "page_size_source": PAGE_SOURCE,
                    "available_estimate_source": AVAILABLE_SOURCE, "free_source": FREE_SOURCE,
                    "headroom_metric": "available_estimate_bytes", "page_bytes": page,
                    "free_count_including_speculative": stats.free_count,
                    "speculative_count": stats.speculative_count, "inactive_count": stats.inactive_count,
                    "free_bytes": (stats.free_count - stats.speculative_count) * page,
                    "available_estimate_bytes": (stats.free_count + stats.inactive_count) * page,
                    "physical_total_bytes": total, "swap_used_bytes": swap.xsu_used,
                    "swapout_pages": stats.swapouts, "swapout_bytes": stats.swapouts * page,
                    "pageout_bytes_diagnostic": stats.pageouts * page,
                    "pressure": {1: "normal", 2: "warning", 4: "critical"}.get(pressure)}
                return validate_observation(row)
            except BaseException as exc:
                if owner.primary is None:
                    owner.primary = exc
                raise
            finally:
                if owner.outstanding_rights == 0:
                    self.last = owner
                    self.active = None
        finally:
            self._lock.release()


_HOST_READER = _HostReader()  # Eager domain, lazy native backend; never reset/drained.


def host_snapshot():
    """One checked Mach VM sample, then typed sysctl swap-used/pressure readings."""
    return _HOST_READER.read()
