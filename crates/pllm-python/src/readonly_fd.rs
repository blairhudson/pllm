//! Physical descriptor custody only, not source admission or authentication.
//!
//! The caller MUST durably publish the inert owner into funded custody before
//! opening it, and enforce its source-byte cap before passing path bytes here.
//! SourceStorageCustody/OwnedModelSource insertion binding is still missing.
//! Constructing this private object proves neither publication nor funding.
//! Rust 1.85.1 and PyO3 0.26.0 are externally verified build assumptions, not
//! runtime facts. The interpreter guard does not prove build provenance.
//!
//! Directory O_NOFOLLOW checks only the final component. Absolute open is NOT
//! ancestor proof; a future bounded root producer must walk from '/' using
//! directory open_at operations. Regular symlinks are deliberately permitted
//! for cache blobs, but SourceLock/hash authentication is still missing.
//! Existing source/root/parser/copy admission guards remain unchanged/refused.
//!
//! There is deliberately no Drop close: dropping OPEN violates caller custody;
//! dropping UNKNOWN must not close a potentially reused number. No destructor
//! can settle funding. Borrowed fileno users must retain the owner and prevent
//! close for the ENTIRE alias lifetime, never close the alias or use closefd=True.
//! The GIL does not protect that later lifetime; an adapter is still required.
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyBytes, PyInt, PyString};
use pllm_core::fd_close_once::{CloseFailure, CloseState, UnixCloseOnceFd};
use std::ffi::{c_char, CStr};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State { Inert = 0, Open = 1, OpenFailed = 2, OpenError = 3, CloseActive = 4, Closed = 5, Unknown = 6 }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind { Unspecified = 0, Regular = 1, Directory = 2 }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation { None = 0, Open = 1, OpenAt = 2 }

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrimaryError { None = 0, Open = 1, Fstat = 2, Type = 3 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure { Eligibility, Open, Fstat, Type, Close, Alias, Parent }

impl Failure {
    fn message(self) -> &'static str {
        match self {
            Self::Eligibility => "descriptor operation is not allowed in this state",
            Self::Open => "descriptor open failed",
            Self::Fstat => "descriptor inspection failed",
            Self::Type => "descriptor kind does not match",
            Self::Close => "descriptor close outcome is unknown",
            Self::Alias => "descriptor alias requires validated OPEN owner",
            Self::Parent => "parent requires validated OPEN directory owner",
        }
    }

    fn python(self, py: Python<'_>) -> PyErr {
        let message = self.message();
        // Py_GetVersion lends static storage; gate before specialized calls.
        let version = unsafe { CStr::from_ptr(ffi::Py_GetVersion()) }.to_bytes();
        if !normalized_error_runtime_supported(version) {
            return PyRuntimeError::new_err(message);
        }
        unsafe {
            let runtime_error = ffi::PyExc_RuntimeError.cast::<ffi::PyTypeObject>();
            let slot = ffi::PyType_GetSlot(runtime_error, ffi::Py_tp_new);
            if slot.is_null() {
                ffi::PyErr_Clear();
                return PyRuntimeError::new_err(message);
            }
            // Immutable built-in RuntimeError's tp_new has exactly newfunc's ABI.
            let new: ffi::newfunc = std::mem::transmute(slot);
            let text = ffi::PyUnicode_FromStringAndSize(message.as_ptr().cast(),
                message.len() as ffi::Py_ssize_t);
            if text.is_null() { return normalized_allocation_error(py, message); }
            let args = ffi::PyTuple_New(1);
            if args.is_null() {
                ffi::Py_DECREF(text);
                return normalized_allocation_error(py, message);
            }
            // SetItem steals text even on failure; only args remains ours.
            if ffi::PyTuple_SetItem(args, 0, text) != 0 {
                ffi::Py_DECREF(args);
                return normalized_allocation_error(py, message);
            }
            // CPython 3.13.15 BaseException_new initializes every field and
            // retains args. BaseException_init(NULL kwargs) only re-refs args.
            // Bypass generic type_call and its recursion-error normalization.
            let fresh = new(runtime_error, args, std::ptr::null_mut());
            ffi::Py_DECREF(args);
            if fresh.is_null() { return normalized_allocation_error(py, message); }

            let mut handled_type = std::ptr::null_mut();
            let mut handled = std::ptr::null_mut();
            let mut traceback = std::ptr::null_mut();
            ffi::PyErr_GetExcInfo(&mut handled_type, &mut handled, &mut traceback);
            // GetExcInfo returns owners. Fresh is unpublished, so cannot occur
            // in the old handled chain; no cycle walk or cause mutation needed.
            if !handled.is_null() && handled != ffi::Py_None() {
                ffi::PyException_SetContext(fresh, handled); // steals handled
            } else {
                ffi::Py_XDECREF(handled);
            }
            ffi::Py_XDECREF(handled_type);
            ffi::Py_XDECREF(traceback);
            // Nonnull known BaseException takes PyO3's normalized branch.
            PyErr::from_value(Bound::<PyAny>::from_owned_ptr(py, fresh))
        }
    }
}

fn normalized_error_runtime_supported(version: &[u8]) -> bool {
    version.starts_with(b"3.13.15 ")
}

/// Only the selected CPython source profile supplies normalized allocation
/// errors here. This is not an OOM recovery guarantee or a pricing contract:
/// future qualification must bind this route AND a trusted C profile, not
/// sys.version_info. Defensive and other-runtime fallbacks remain unbounded.
unsafe fn normalized_allocation_error(py: Python<'_>, message: &'static str) -> PyErr {
    let mut error_type = std::ptr::null_mut();
    let mut value = std::ptr::null_mut();
    let mut traceback = std::ptr::null_mut();
    // C Fetch transfers owners without PyO3's PanicException initialization
    // or the Python 3.12-only GetRaisedException ABI symbol.
    unsafe {
        ffi::PyErr_Fetch(&mut error_type, &mut value, &mut traceback);
        ffi::Py_XDECREF(error_type);
        ffi::Py_XDECREF(traceback);
        if value.is_null() {
            ffi::PyErr_Clear();
            return PyRuntimeError::new_err(message);
        }
        // No implicit-context attachment on allocation-error replacement handoff.
        PyErr::from_value(Bound::<PyAny>::from_owned_ptr(py, value))
    }
}

/// No instance dict, weakrefs, subclassing, pathname, registry, or funding field.
/// Payload facts below EXCLUDE PyO3 cell/header, input/error owners, frames and
/// fixed stat workspace. They are not total-owner bytes, RSS or source security
/// qualification, and do not mint any budget.
#[pyclass(name = "_ReadonlyFD", module = "pllm._native")]
struct ReadonlyFD {
    state: State,
    custody: UnixCloseOnceFd,
    primary_operation: Operation,
    primary_error: PrimaryError,
    primary_errno: libc::c_int,
    kind: Kind,
}

/// Private, per-call seam. Implementations must not invoke Python or allocate
/// between acquisition and return/adoption. Error numbers are captured at the
/// failing syscall, never reconstructed later. No retry, including EINTR.
trait SyscallOps {
    fn open(&mut self, parent: Option<libc::c_int>, path: *const c_char, flags: libc::c_int)
        -> (libc::c_int, libc::c_int);
    fn inspect(&mut self, fd: libc::c_int) -> Result<Kind, libc::c_int>;
}

struct NativeOps;

#[cfg(target_os = "macos")]
impl SyscallOps for NativeOps {
    fn open(&mut self, parent: Option<libc::c_int>, path: *const c_char, flags: libc::c_int)
        -> (libc::c_int, libc::c_int) {
        let fd = unsafe {
            match parent {
                Some(parent) => libc::openat(parent, path, flags),
                None => libc::open(path, flags),
            }
        };
        if fd < 0 { (fd, unsafe { *libc::__error() }) } else { (fd, 0) }
    }

    fn inspect(&mut self, fd: libc::c_int) -> Result<Kind, libc::c_int> {
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        let rc = unsafe { libc::fstat(fd, stat.as_mut_ptr()) };
        if rc != 0 { return Err(unsafe { *libc::__error() }); }
        let mode = unsafe { stat.assume_init() }.st_mode & libc::S_IFMT;
        Ok(if mode == libc::S_IFREG { Kind::Regular }
            else if mode == libc::S_IFDIR { Kind::Directory }
            else { Kind::Unspecified })
    }

}

// The public entry guard refuses these targets before invoking this seam.
#[cfg(not(target_os = "macos"))]
impl SyscallOps for NativeOps {
    fn open(&mut self, _: Option<libc::c_int>, _: *const c_char, _: libc::c_int)
        -> (libc::c_int, libc::c_int) { (-1, libc::ENOSYS) }
    fn inspect(&mut self, _: libc::c_int) -> Result<Kind, libc::c_int> { Err(libc::ENOSYS) }
}

fn profile_supported(macos: bool, version: &[u8], implementation: &str, flags: &str,
    gil: bool, debug: bool) -> bool {
    macos && version.split(|b| b.is_ascii_whitespace()).next() == Some(b"3.13.15".as_slice())
        && implementation == "cpython" && flags.is_empty() && gil && !debug
}

/// Unlike forward's broad publication ABI helper, this checks the narrow
/// interpreter profile at each I/O entry. Startup metadata is trusted, not a
/// hostile-interpreter attestation. All Python activity finishes BEFORE open.
fn require_profile(py: Python<'_>) -> PyResult<()> {
    const MESSAGE: &str = "readonly fd requires macOS GIL CPython 3.13.15 release profile";
    if !cfg!(target_os = "macos") { return Err(PyRuntimeError::new_err(MESSAGE)); }
    let version = unsafe { CStr::from_ptr(pyo3::ffi::Py_GetVersion()) }.to_bytes();
    let sys = py.import("sys")?;
    let implementation = sys.getattr("implementation")?.getattr("name")?;
    let flags = sys.getattr("abiflags")?;
    let gil = sys.getattr("_is_gil_enabled")?.call0()?;
    let supported = profile_supported(true, version,
        implementation.cast_exact::<PyString>()?.to_str()?,
        flags.cast_exact::<PyString>()?.to_str()?,
        gil.cast_exact::<PyBool>()?.is_true(),
        sys.hasattr("gettotalrefcount")? || sys.hasattr("getobjects")?);
    if supported { Ok(()) } else { Err(PyRuntimeError::new_err(MESSAGE)) }
}

fn requested_kind(value: &Bound<'_, PyAny>) -> PyResult<Kind> {
    let integer = value.cast_exact::<PyInt>()
        .map_err(|_| PyTypeError::new_err("kind must be exact int"))?;
    match integer.extract::<u8>() {
        Ok(1) => Ok(Kind::Regular),
        Ok(2) => Ok(Kind::Directory),
        _ => Err(PyValueError::new_err("kind must be REGULAR or DIRECTORY")),
    }
}

/// The Bound keeps CPython's immutable exact-bytes backing alive. Its trailing
/// NUL is guaranteed by CPython; length and embedded NUL are checked explicitly.
/// No path copy, decoding, buffer protocol or __fspath__ dispatch occurs.
fn path_pointer(value: &Bound<'_, PyAny>, absolute: bool) -> PyResult<*const c_char> {
    let bytes = value.cast_exact::<PyBytes>()
        .map_err(|_| PyTypeError::new_err("path must be exact bytes"))?;
    let mut data: *mut c_char = std::ptr::null_mut();
    let mut length: pyo3::ffi::Py_ssize_t = 0;
    let rc = unsafe { pyo3::ffi::PyBytes_AsStringAndSize(bytes.as_ptr(), &mut data, &mut length) };
    if rc != 0 { return Err(PyErr::fetch(value.py())); }
    let length = usize::try_from(length)
        .ok().filter(|n| *n > 0 && *n <= isize::MAX as usize - 1)
        .ok_or_else(|| PyValueError::new_err("path length is invalid"))?;
    if data.is_null() { return Err(PyValueError::new_err("path backing is invalid")); }
    let path = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), length) };
    if path.contains(&0) { return Err(PyValueError::new_err("path contains NUL")); }
    if absolute {
        if path[0] != b'/' { return Err(PyValueError::new_err("path must be absolute")); }
    } else if path.contains(&b'/') || path == b"." || path == b".." {
        return Err(PyValueError::new_err("basename must be one non-dot component"));
    }
    Ok(data.cast_const())
}

fn open_flags(kind: Kind) -> libc::c_int {
    match kind {
        Kind::Directory => libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
        _ => libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK,
    }
}

impl ReadonlyFD {
    // Acquisition status is separate from the shared close-only lifecycle.
    // No Python field duplicates Core's close transition or errno storage.
    fn status_for(&self, close: CloseState) -> State {
        match close {
            CloseState::Vacant | CloseState::Open => self.state,
            CloseState::CloseActive => State::CloseActive,
            CloseState::Closed => State::Closed,
            CloseState::Unknown => State::Unknown,
        }
    }

    fn status(&self) -> State { self.status_for(self.custody.state()) }

    fn eligible(&self) -> Result<(), Failure> {
        if self.state == State::Inert && self.custody.state() == CloseState::Vacant {
            Ok(())
        } else { Err(Failure::Eligibility) }
    }

    fn parent_fd(&self) -> Result<libc::c_int, Failure> {
        if self.status() == State::Open && self.kind == Kind::Directory {
            self.custody.descriptor().map(|fd| fd.as_raw_fd()).ok_or(Failure::Parent)
        }
        else { Err(Failure::Parent) }
    }

    fn alias(&self) -> Result<libc::c_int, Failure> {
        if self.status() == State::Open {
            self.custody.descriptor().map(|fd| fd.as_raw_fd()).ok_or(Failure::Alias)
        } else { Err(Failure::Alias) }
    }

    fn acquire(&mut self, ops: &mut impl SyscallOps, parent: Option<libc::c_int>,
        path: *const c_char, kind: Kind) -> Result<(), Failure> {
        self.eligible()?;
        self.kind = kind;
        self.primary_operation = if parent.is_some() { Operation::OpenAt } else { Operation::Open };
        let (fd, errno) = ops.open(parent, path, open_flags(kind));
        if fd < 0 {
            self.primary_errno = errno;
            self.primary_error = PrimaryError::Open;
            self.state = State::OpenError;
            return Err(Failure::Open);
        }
        // FIRST adoption after the one open attempt, before fstat, any further
        // libc/Python call or fallible result conversion. No allow_threads.
        // eligible() established Vacant before open; this exclusive receiver
        // and the private acquisition seam cannot change custody meanwhile.
        // The successful raw descriptor transfers immediately, before inspect.
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        if let Err(owned) = self.custody.adopt(owned) {
            // Unreachable under the exclusive Vacant precondition. Even an
            // invariant violation must not implicitly close without acknowledgment.
            let _ = owned.into_raw_fd();
            unreachable!("exclusive vacant descriptor custody changed during open");
        }
        self.state = State::Open;
        match ops.inspect(fd) {
            Ok(actual) if actual == kind => Ok(()),
            Ok(_) => {
                self.primary_error = PrimaryError::Type;
                self.state = State::OpenFailed;
                Err(Failure::Type)
            }
            Err(errno) => {
                self.primary_errno = errno;
                self.primary_error = PrimaryError::Fstat;
                self.state = State::OpenFailed;
                Err(Failure::Fstat)
            }
        }
    }

    fn close_owned(&mut self) -> Result<(), Failure> {
        match self.status() {
            State::Closed => return Ok(()),
            State::Open | State::OpenFailed => (),
            _ => return Err(Failure::Eligibility),
        }
        self.custody.close().map_err(close_failure)
    }
}

fn close_failure(failure: CloseFailure) -> Failure {
    match failure {
        CloseFailure::Eligibility => Failure::Eligibility,
        CloseFailure::Unknown => Failure::Close,
    }
}

#[pymethods]
impl ReadonlyFD {
    #[new]
    fn new() -> Self {
        Self { state: State::Inert, custody: UnixCloseOnceFd::new(), primary_operation: Operation::None,
            primary_error: PrimaryError::None, primary_errno: 0,
            kind: Kind::Unspecified }
    }

    #[classattr] const LAYOUT_VERSION: u8 = 1;
    #[classattr] const STATUS_VERSION: u8 = 1;
    #[classattr] const RUST_PAYLOAD_SIZE: usize = std::mem::size_of::<Self>();
    #[classattr] const RUST_PAYLOAD_ALIGN: usize = std::mem::align_of::<Self>();
    #[classattr] const INERT: u8 = State::Inert as u8;
    #[classattr] const OPEN: u8 = State::Open as u8;
    #[classattr] const OPEN_FAILED: u8 = State::OpenFailed as u8;
    #[classattr] const OPEN_ERROR: u8 = State::OpenError as u8;
    #[classattr] const CLOSE_ACTIVE: u8 = State::CloseActive as u8;
    #[classattr] const CLOSED: u8 = State::Closed as u8;
    #[classattr] const UNKNOWN: u8 = State::Unknown as u8;
    #[classattr] const KIND_UNSPECIFIED: u8 = Kind::Unspecified as u8;
    #[classattr] const REGULAR: u8 = Kind::Regular as u8;
    #[classattr] const DIRECTORY: u8 = Kind::Directory as u8;
    #[classattr] const OP_NONE: u8 = Operation::None as u8;
    #[classattr] const OP_OPEN: u8 = Operation::Open as u8;
    #[classattr] const OP_OPEN_AT: u8 = Operation::OpenAt as u8;
    #[classattr] const ERROR_NONE: u8 = PrimaryError::None as u8;
    #[classattr] const ERROR_OPEN: u8 = PrimaryError::Open as u8;
    #[classattr] const ERROR_FSTAT: u8 = PrimaryError::Fstat as u8;
    #[classattr] const ERROR_TYPE: u8 = PrimaryError::Type as u8;

    fn open_absolute(&mut self, py: Python<'_>, path: &Bound<'_, PyAny>,
        kind: &Bound<'_, PyAny>) -> PyResult<()> {
        self.eligible().map_err(|failure| failure.python(py))?;
        let kind = requested_kind(kind)?;
        let path = path_pointer(path, true)?;
        require_profile(py)?;
        self.acquire(&mut NativeOps, None, path, kind).map_err(|failure| failure.python(py))
    }

    fn open_at(&mut self, py: Python<'_>, parent: &Bound<'_, PyAny>,
        basename: &Bound<'_, PyAny>, kind: &Bound<'_, PyAny>) -> PyResult<()> {
        self.eligible().map_err(|failure| failure.python(py))?;
        let parent = parent.cast_exact::<ReadonlyFD>()
            .map_err(|_| PyTypeError::new_err("parent must be exact _ReadonlyFD"))?;
        // A self-parent already has this method's exclusive receiver borrow,
        // so try_borrow refuses it. Keep this shared borrow through openat.
        let parent = parent.try_borrow()
            .map_err(|_| PyRuntimeError::new_err("parent descriptor is already borrowed"))?;
        let parent_fd = parent.parent_fd().map_err(|failure| failure.python(py))?;
        let kind = requested_kind(kind)?;
        let path = path_pointer(basename, false)?;
        require_profile(py)?;
        let result = self.acquire(&mut NativeOps, Some(parent_fd), path, kind);
        drop(parent);
        result.map_err(|failure| failure.python(py))
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        match self.status() {
            State::Closed => return Ok(()),
            State::Open | State::OpenFailed => (),
            _ => return Err(Failure::Eligibility.python(py)),
        }
        require_profile(py)?;
        self.close_owned().map_err(|failure| failure.python(py))
    }

    /// Borrowed alias only. Python boxing failure never transfers ownership.
    fn fileno(&self, py: Python<'_>) -> PyResult<libc::c_int> {
        self.alias().map_err(|failure| failure.python(py))
    }

    #[getter] fn state(&self) -> u8 { self.status() as u8 }
    #[getter] fn kind(&self) -> u8 { self.kind as u8 }
    #[getter] fn primary_operation(&self) -> u8 { self.primary_operation as u8 }
    #[getter] fn primary_error(&self) -> u8 { self.primary_error as u8 }
    #[getter] fn primary_errno(&self) -> libc::c_int { self.primary_errno }
    #[getter] fn close_errno(&self) -> libc::c_int { self.custody.close_errno() }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ReadonlyFD>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;

    struct MockOps {
        opened: (libc::c_int, libc::c_int),
        inspected: Result<Kind, libc::c_int>,
        // Open/inspect counts; the removed Python close-seam slot stays zero.
        calls: [usize; 3],
        parent: Option<libc::c_int>,
        flags: libc::c_int,
    }

    impl MockOps {
        fn regular() -> Self {
            Self { opened: (-1, 0), inspected: Ok(Kind::Regular),
                calls: [0; 3], parent: None, flags: 0 }
        }
    }

    impl SyscallOps for MockOps {
        fn open(&mut self, parent: Option<libc::c_int>, _: *const c_char, flags: libc::c_int)
            -> (libc::c_int, libc::c_int) {
            self.calls[0] += 1;
            self.parent = parent;
            self.flags = flags;
            if self.opened.1 == 0 {
                // Successful mock acquisition transfers a REAL owned descriptor.
                // Fake descriptor numbers never enter the native Core closer.
                self.opened.0 = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
            }
            self.opened
        }
        fn inspect(&mut self, fd: libc::c_int) -> Result<Kind, libc::c_int> {
            assert_eq!(fd, self.opened.0);
            self.calls[1] += 1;
            self.inspected
        }
    }

    fn record(owner: &ReadonlyFD) -> (State, libc::c_int, Operation, PrimaryError,
        libc::c_int, libc::c_int, Kind) {
        (owner.status(), owner.custody.descriptor().map(|fd| fd.as_raw_fd()).unwrap_or(-1),
            owner.primary_operation, owner.primary_error,
            owner.primary_errno, owner.custody.close_errno(), owner.kind)
    }

    fn acquire(owner: &mut ReadonlyFD, ops: &mut MockOps) -> Result<(), Failure> {
        owner.acquire(ops, None, c"/unused".as_ptr(), Kind::Regular)
    }

    #[test]
    fn failure_messages_are_fixed() {
        let mut maximum = 0;
        for (failure, message) in [
            (Failure::Eligibility, "descriptor operation is not allowed in this state"),
            (Failure::Open, "descriptor open failed"),
            (Failure::Fstat, "descriptor inspection failed"),
            (Failure::Type, "descriptor kind does not match"),
            (Failure::Close, "descriptor close outcome is unknown"),
            (Failure::Alias, "descriptor alias requires validated OPEN owner"),
            (Failure::Parent, "parent requires validated OPEN directory owner"),
        ] {
            assert_eq!(failure.message(), message);
            assert!(message.is_ascii());
            maximum = maximum.max(message.len());
        }
        assert_eq!(maximum, 49);
    }

    #[test]
    fn normalized_error_runtime_gate_is_exact() {
        assert!(normalized_error_runtime_supported(b"3.13.15 (main, release) [Clang]"));
        for version in [b"3.13.15".as_slice(), b"3.13.150", b"3.13.150 (main)",
            b"3.13.15rc1", b"3.13.15rc1 (main)", b"3.13.15+", b"3.13.15+ (main)",
            b"3.13.15\t(main)",
            b"3.13.14 (main)", b"3.14.0 (main)", b"3.11.15 (main)", b""] {
            assert!(!normalized_error_runtime_supported(version));
        }
    }

    #[test]
    fn inert_constructor_and_no_resource_close_never_acknowledge() {
        let mut ops = MockOps::regular();
        let mut owner = ReadonlyFD::new();
        assert_eq!(record(&owner), (State::Inert, -1, Operation::None,
            PrimaryError::None, 0, 0, Kind::Unspecified));
        assert_eq!(owner.close_owned(), Err(Failure::Eligibility));
        assert_eq!(owner.state, State::Inert);
        ops.opened = (-1, libc::EINTR);
        assert_eq!(acquire(&mut owner, &mut ops), Err(Failure::Open));
        assert_eq!(record(&owner), (State::OpenError, -1, Operation::Open,
            PrimaryError::Open, libc::EINTR, 0, Kind::Regular));
        let before = record(&owner);
        assert_eq!(owner.close_owned(), Err(Failure::Eligibility));
        assert_eq!(acquire(&mut owner, &mut ops), Err(Failure::Eligibility));
        assert!(owner.alias().is_err());
        assert_eq!(record(&owner), before);
        assert_eq!(ops.calls, [1, 0, 0]);
    }

    #[test]
    fn single_open_fstat_success_and_explicit_close_ack() {
        let mut owner = ReadonlyFD::new();
        let mut ops = MockOps::regular();
        acquire(&mut owner, &mut ops).unwrap();
        assert_eq!(owner.state, State::Open);
        assert_eq!(owner.alias().unwrap(), ops.opened.0);
        assert_eq!(owner.parent_fd(), Err(Failure::Parent));
        assert_eq!(ops.flags, libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK);
        assert_eq!(ops.calls, [1, 1, 0]);
        owner.close_owned().unwrap();
        assert_eq!((owner.status(), record(&owner).1), (State::Closed, -1));
        owner.close_owned().unwrap();
        assert!(owner.alias().is_err());
        assert_eq!(ops.calls, [1, 1, 0]); // Core owns physical close, not SyscallOps.
    }

    #[test]
    fn fstat_and_type_failures_keep_descriptor_close_only() {
        for inspected in [Err(libc::EIO), Ok(Kind::Directory), Ok(Kind::Unspecified)] {
            let mut owner = ReadonlyFD::new();
            let mut ops = MockOps::regular();
            ops.inspected = inspected;
            let expected = if inspected.is_err() { Failure::Fstat } else { Failure::Type };
            assert_eq!(acquire(&mut owner, &mut ops), Err(expected));
            assert_eq!((owner.status(), record(&owner).1), (State::OpenFailed, ops.opened.0));
            assert_eq!(owner.custody.state(), CloseState::Open);
            assert_eq!(owner.primary_errno, if inspected.is_err() { libc::EIO } else { 0 });
            assert_eq!(owner.primary_error,
                if inspected.is_err() { PrimaryError::Fstat } else { PrimaryError::Type });
            assert!(owner.alias().is_err());
            assert_eq!(owner.parent_fd(), Err(Failure::Parent));
            let before = record(&owner);
            assert_eq!(acquire(&mut owner, &mut ops), Err(Failure::Eligibility));
            assert_eq!(record(&owner), before);
            assert_eq!(ops.calls, [1, 1, 0]);
            owner.close_owned().unwrap();
            assert_eq!(owner.primary_error, before.3);
            assert_eq!(owner.primary_errno, before.4);
            assert_eq!(ops.calls, [1, 1, 0]);
        }
    }

    #[test]
    fn close_eintr_and_other_errors_become_unknown_without_retry() {
        // Core's private injected tests own EINTR/EBADF/EIO transitions and
        // no-retry assertions. This adapter tests their unchanged status/error
        // mapping without exporting a Core state setter or injected closer.
        for state in [State::Open, State::OpenFailed] {
            let mut owner = ReadonlyFD::new();
            owner.state = state;
            assert_eq!(owner.status_for(CloseState::Unknown), State::Unknown);
            assert_eq!(owner.status_for(CloseState::CloseActive), State::CloseActive);
            assert_eq!(owner.status_for(CloseState::Closed), State::Closed);
            assert_eq!(close_failure(CloseFailure::Unknown), Failure::Close);
            assert_eq!(close_failure(CloseFailure::Eligibility), Failure::Eligibility);
            owner.state = State::Unknown; // Adapter-only refusal, no fake fd.
            assert_eq!(owner.close_owned(), Err(Failure::Eligibility));
            assert!(owner.alias().is_err());
            assert_eq!(owner.parent_fd(), Err(Failure::Parent));
        }
    }

    #[test]
    fn every_noninert_state_refuses_acquisition_without_overwriting_records() {
        for state in [State::Open, State::OpenFailed, State::OpenError,
            State::CloseActive, State::Closed, State::Unknown] {
            let mut owner = ReadonlyFD::new();
            owner.state = state;
            owner.primary_operation = Operation::OpenAt;
            owner.primary_error = PrimaryError::Fstat;
            owner.primary_errno = libc::EIO;
            owner.kind = Kind::Directory;
            let before = record(&owner);
            let mut ops = MockOps::regular();
            assert_eq!(acquire(&mut owner, &mut ops), Err(Failure::Eligibility));
            assert_eq!(record(&owner), before);
            assert_eq!(ops.calls, [0; 3]);
            if !matches!(state, State::Open | State::OpenFailed) {
                let result = owner.close_owned();
                assert_eq!(result, if state == State::Closed { Ok(()) } else { Err(Failure::Eligibility) });
                assert_eq!(record(&owner), before);
                assert_eq!(ops.calls, [0; 3]);
            }
        }
    }

    #[test]
    fn directory_openat_flags_parent_and_drop_have_no_implicit_close() {
        let mut ops = MockOps::regular();
        ops.inspected = Ok(Kind::Directory);
        let mut owner = ReadonlyFD::new();
        owner.acquire(&mut ops, Some(11), c"child".as_ptr(), Kind::Directory).unwrap();
        assert_eq!(owner.parent_fd(), Ok(ops.opened.0));
        assert_eq!(owner.primary_operation, Operation::OpenAt);
        assert_eq!(ops.parent, Some(11));
        assert_eq!(ops.flags, libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW);
        drop(owner);
        assert!(unsafe { libc::fcntl(ops.opened.0, libc::F_GETFD) } >= 0);
        // Only this still-open real test descriptor is recovered for RAII cleanup.
        drop(unsafe { OwnedFd::from_raw_fd(ops.opened.0) });
        assert_eq!(ops.calls, [1, 1, 0]);
        for state in [State::OpenFailed, State::Unknown] {
            let mut owner = ReadonlyFD::new();
            owner.state = state;
            drop(owner);
            assert_eq!(ops.calls, [1, 1, 0]);
        }
    }

    #[test]
    fn profile_classifier_refuses_other_platform_versions_and_modes() {
        assert!(profile_supported(true, b"3.13.15 (main)", "cpython", "", true, false));
        assert!(!profile_supported(false, b"3.13.15", "cpython", "", true, false));
        for version in [b"3.13.14".as_slice(), b"3.13.15+", b"3.13.15rc1", b"3.14.0", b"3.11.15"] {
            assert!(!profile_supported(true, version, "cpython", "", true, false));
        }
        assert!(!profile_supported(true, b"3.13.15", "pypy", "", true, false));
        assert!(!profile_supported(true, b"3.13.15", "cpython", "t", true, false));
        assert!(!profile_supported(true, b"3.13.15", "cpython", "d", true, false));
        assert!(!profile_supported(true, b"3.13.15", "cpython", "", false, false));
        assert!(!profile_supported(true, b"3.13.15", "cpython", "", true, true));
    }

    #[test]
    fn exact_bytes_kind_and_path_validation_never_dispatch_conversion() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(py, c"class Bytes(bytes): pass\nclass Int(int): pass\nclass Index:\n    def __index__(self): raise AssertionError('index called')\n    def __fspath__(self): raise AssertionError('fspath called')\nvalues = [Bytes(b'/x'), bytearray(b'/x'), memoryview(b'/x'), '/x', Index()]\nkinds = [True, Int(1), Index(), 'regular', b'regular', None]\n",
                c"readonly_fd_test", c"readonly_fd_test").unwrap();
            for value in module.getattr("values").unwrap().try_iter().unwrap() {
                assert!(path_pointer(&value.unwrap(), true).is_err());
            }
            for value in module.getattr("kinds").unwrap().try_iter().unwrap() {
                assert!(requested_kind(&value.unwrap()).is_err());
            }
            for path in [b"".as_slice(), b"relative", b"/a\0b"] {
                assert!(path_pointer(PyBytes::new(py, path).as_any(), true).is_err());
            }
            for path in [b"".as_slice(), b".", b"..", b"a/b", b"/a", b"a\0b"] {
                assert!(path_pointer(PyBytes::new(py, path).as_any(), false).is_err());
            }
            for kind in [-1, 0, 3, 256] {
                assert!(requested_kind(PyInt::new(py, kind).as_any()).is_err());
            }
            assert_eq!(requested_kind(PyInt::new(py, 1).as_any()).unwrap(), Kind::Regular);
            assert_eq!(requested_kind(PyInt::new(py, 2).as_any()).unwrap(), Kind::Directory);
            let bytes = PyBytes::new(py, b"/unchanged");
            let pointer = path_pointer(bytes.as_any(), true).unwrap();
            assert_eq!(pointer.cast::<u8>(), bytes.as_bytes().as_ptr());
            assert_eq!(unsafe { *pointer.add(bytes.as_bytes().len()) }, 0);
            assert!(path_pointer(PyBytes::new(py, b"blob").as_any(), false).is_ok());
        });
    }

    #[test]
    fn python_borrows_self_parent_and_private_shape_refuse_before_io() {
        Python::initialize();
        Python::attach(|py| {
            let owner = Bound::new(py, ReadonlyFD::new()).unwrap();
            let parent = Bound::new(py, ReadonlyFD::new()).unwrap();
            let name = PyBytes::new(py, b"blob");
            assert!(owner.call_method1("open_at", (&owner, &name, 1)).is_err());
            assert!(owner.call_method1("open_at", (42, &name, 1)).is_err());
            assert!(owner.call_method1("open_at", (&parent, &name, 1)).is_err());
            // Synthetic parent state tests borrowing, not source authority.
            { let mut parent = parent.borrow_mut();
                let mut ops = MockOps::regular();
                ops.inspected = Ok(Kind::Directory);
                parent.acquire(&mut ops, None, c"/unused".as_ptr(), Kind::Directory).unwrap(); }
            let parent_exclusive = parent.borrow_mut();
            assert!(owner.call_method1("open_at", (&parent, &name, 1)).is_err());
            drop(parent_exclusive);
            let receiver_shared = owner.borrow();
            assert!(owner.call_method1("open_absolute", (PyBytes::new(py, b"/unused"), 1)).is_err());
            drop(receiver_shared);
            assert_eq!(owner.borrow().state, State::Inert);
            assert!(owner.getattr("__dict__").is_err());
            assert!(owner.setattr("path", name).is_err());
            let module = PyModule::from_code(py, c"import weakref\ndef weak(value): return weakref.ref(value)\ndef subclass(base):\n    class Child(base): pass\n    return Child\n",
                c"readonly_fd_shape", c"readonly_fd_shape").unwrap();
            assert!(module.getattr("weak").unwrap().call1((&owner,)).is_err());
            assert!(module.getattr("subclass").unwrap().call1((owner.get_type(),)).is_err());
            assert_eq!(ReadonlyFD::LAYOUT_VERSION, 1);
            assert_eq!(ReadonlyFD::STATUS_VERSION, 1);
            assert_eq!(ReadonlyFD::RUST_PAYLOAD_SIZE, std::mem::size_of::<ReadonlyFD>());
            assert_eq!(ReadonlyFD::RUST_PAYLOAD_ALIGN, std::mem::align_of::<ReadonlyFD>());
            parent.borrow_mut().close_owned().unwrap();
        });
    }

    #[test]
    fn modeled_result_allocation_failure_preserves_scalar_owner() {
        // This models a failed result/error boundary, not CPython allocator
        // fault injection. No public callbacks or process-global hooks exist.
        Python::initialize();
        Python::attach(|py| {
            let mut ops = MockOps::regular();
            let mut owner = ReadonlyFD::new();
            acquire(&mut owner, &mut ops).unwrap();
            let before = record(&owner);
            let alias = owner.fileno(py).unwrap();
            let failed_boxing: PyResult<()> = Err(PyMemoryError::new_err("modeled allocation failure"));
            assert!(failed_boxing.is_err());
            assert_eq!(alias, ops.opened.0);
            assert_eq!(record(&owner), before);
            // Error normalization stays in Python; actual injected close-error
            // transitions are covered privately in Core.
            owner.close_owned().unwrap();
            let failure = close_failure(CloseFailure::Unknown);
            let before = record(&owner);
            let _fixed_error = failure.python(py);
            let failed_error_result: PyResult<()> = Err(PyMemoryError::new_err("modeled allocation failure"));
            assert!(failed_error_result.is_err());
            assert_eq!(record(&owner), before);
            assert_eq!(ops.calls, [1, 1, 0]);
        });
    }

    #[test]
    fn runtime_profile_refusal_keeps_owner_inert() {
        Python::initialize();
        Python::attach(|py| {
            if require_profile(py).is_ok() { return; }
            let mut owner = ReadonlyFD::new();
            let before = record(&owner);
            assert!(owner.open_absolute(py, PyBytes::new(py, b"/unused").as_any(),
                PyInt::new(py, 1).as_any()).is_err());
            assert_eq!(record(&owner), before);
        });
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn real_absolute_openat_and_symlinks_are_physical_only() {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::symlink;
        Python::initialize();
        Python::attach(|py| {
            require_profile(py).unwrap();
            // All artifacts remain under ignored target/. No tempfile crate,
            // environment dump, archive, driver, or external source tree.
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/readonly-fd-tests");
            std::fs::create_dir_all(&root).unwrap();
            let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().as_nanos();
            let root = root.join(format!("{}-{unique}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir(root.join("directory")).unwrap();
            std::fs::write(root.join("blob"), b"physical bytes, not authenticated").unwrap();
            symlink("blob", root.join("blob-link")).unwrap();
            symlink("directory", root.join("directory-link")).unwrap();
            let parent = Bound::new(py, ReadonlyFD::new()).unwrap();
            let root_bytes = PyBytes::new(py, root.as_os_str().as_bytes());
            parent.call_method1("open_absolute", (&root_bytes, 2)).unwrap();
            let regular = PyInt::new(py, 1);
            let directory = PyInt::new(py, 2);
            for basename in [b"blob".as_slice(), b"blob-link"] {
                let path = root.join(std::ffi::OsStr::from_bytes(basename));
                let mut absolute = ReadonlyFD::new();
                absolute.open_absolute(py, PyBytes::new(py, path.as_os_str().as_bytes()).as_any(), regular.as_any()).unwrap();
                assert!(absolute.fileno(py).unwrap() >= 0);
                absolute.close(py).unwrap();
                let mut child = ReadonlyFD::new();
                child.open_at(py, parent.as_any(), PyBytes::new(py, basename).as_any(), regular.as_any()).unwrap();
                child.close(py).unwrap();
            }
            let mut child_directory = ReadonlyFD::new();
            child_directory.open_at(py, parent.as_any(), PyBytes::new(py, b"directory").as_any(), directory.as_any()).unwrap();
            child_directory.close(py).unwrap();
            let mut link = ReadonlyFD::new();
            assert!(link.open_at(py, parent.as_any(), PyBytes::new(py, b"directory-link").as_any(), directory.as_any()).is_err());
            assert_eq!(link.state, State::OpenError);
            assert!(link.custody.descriptor().is_none());
            let mut absolute_link = ReadonlyFD::new();
            let path = root.join("directory-link");
            assert!(absolute_link.open_absolute(py, PyBytes::new(py, path.as_os_str().as_bytes()).as_any(), directory.as_any()).is_err());
            assert_eq!(absolute_link.state, State::OpenError);
            let mut wrong_kind = ReadonlyFD::new();
            assert!(wrong_kind.open_at(py, parent.as_any(), PyBytes::new(py, b"directory").as_any(), regular.as_any()).is_err());
            assert_eq!(wrong_kind.state, State::OpenFailed);
            assert!(wrong_kind.fileno(py).is_err());
            wrong_kind.close(py).unwrap();
            parent.call_method0("close").unwrap();
            parent.call_method0("close").unwrap();
        });
    }
}
