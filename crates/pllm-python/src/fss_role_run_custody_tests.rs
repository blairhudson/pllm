use super::{
    constructor_custody_tests::{fixture, open_backing, WAIT},
    *,
};
use std::{cell::RefCell, sync::mpsc, thread};

type DrainObserver = Box<dyn FnOnce(&Owner, &Control)>;
thread_local! {
    static BEFORE_CANCEL_DRAIN: RefCell<Option<DrainObserver>> = RefCell::new(None);
}

pub(super) fn before_cancel_drain(owner: &Owner, control: &Control) {
    if let Some(observe) = BEFORE_CANCEL_DRAIN.with(|slot| slot.borrow_mut().take()) {
        observe(owner, control);
    }
}

struct Gate {
    entered: mpsc::SyncSender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl Gate {
    fn new() -> (Self, mpsc::Receiver<()>, mpsc::SyncSender<()>) {
        let (entered, entry) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        (
            Self {
                entered,
                release: Mutex::new(released),
            },
            entry,
            release,
        )
    }

    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.entered.send(()).map_err(|_| invalid())?;
            self.release
                .lock()
                .unwrap()
                .recv_timeout(WAIT)
                .map_err(|_| invalid())
        })
    }
}

#[pyclass(weakref)]
struct GatedTransport {
    material: Gate,
    cancel: Gate,
}

#[pymethods]
impl GatedTransport {
    fn material<'py>(
        &self,
        py: Python<'py>,
        metadata: &Bound<'_, PyBytes>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let metadata: Value = serde_json::from_slice(metadata.as_bytes()).unwrap();
        assert_eq!(metadata["kind"], "material");
        self.material.wait(py)?;
        // Bridge must observe cancellation before copying/importing this reply.
        Ok(PyBytes::new(py, &[1]))
    }

    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        self.cancel.wait(py)
    }
}

fn interrupted_run(role: u8) {
    Python::initialize();
    let (material, material_entered, release_material) = Gate::new();
    let (cancel, cancel_entered, release_cancel) = Gate::new();
    let (drain_tx, drain) = mpsc::sync_channel(1);
    let (native, source, backing, control, callback, weak_callback, input) = Python::attach(|py| {
        let (program, contract, mut client) = fixture(py);
        let native = py
            .get_type::<NativeRoleRequest>()
            .call1((
                program.bind(py),
                PyBytes::new(py, &contract),
                PyBytes::new(py, client.manifest_bytes()),
                role,
            ))
            .unwrap()
            .cast_into::<NativeRoleRequest>()
            .unwrap()
            .unbind();
        let (source, backing) = {
            let wrapper = native.bind(py).borrow();
            let owner = wrapper.owner.lock().unwrap();
            let owner = owner.as_ref().unwrap();
            assert!(owner.admission.guard_disk_bytes() > 0);
            (
                Arc::downgrade(&owner.program),
                owner.program.disk_backing().unwrap(),
            )
        };
        assert!(!backing.is_empty());
        let control = Arc::downgrade(&native.bind(py).borrow().control);
        program.bind(py).call_method0("close").unwrap();
        let callback = Py::new(py, GatedTransport { material, cancel }).unwrap();
        let weak_callback = py
            .import("weakref")
            .unwrap()
            .getattr("ref")
            .unwrap()
            .call1((callback.bind(py),))
            .unwrap()
            .unbind();
        let input = client.take_input(role).unwrap();
        (
            native,
            source,
            backing,
            control,
            callback,
            weak_callback,
            input,
        )
    });
    let worker_native = Python::attach(|py| native.clone_ref(py));
    let worker_source = source.clone();
    let run = thread::spawn(move || {
        Python::attach(|py| {
            BEFORE_CANCEL_DRAIN.with(|slot| {
                slot.replace(Some(Box::new(move |owner, control| {
                    assert_eq!(owner.role, role);
                    assert!(worker_source.ptr_eq(&Arc::downgrade(&owner.program)));
                    assert!(control.active.lock().unwrap().is_none());
                    assert!(control.notified.load(Ordering::Acquire));
                    assert!(!*control.cancel_done.lock().unwrap());
                    drain_tx.send(()).unwrap();
                })));
            });
            worker_native
                .bind(py)
                .call_method1("run", (PyBytes::new(py, &input), callback.into_bound(py)))
                .map(Bound::unbind)
        })
    });

    material_entered.recv_timeout(WAIT).unwrap();
    Python::attach(|py| {
        let wrapper = native.bind(py).borrow();
        assert!(wrapper.owner.lock().unwrap().is_none());
        let active = wrapper.control.active.lock().unwrap();
        assert!(active
            .as_ref()
            .unwrap()
            .bind(py)
            .is(weak_callback.bind(py).call0().unwrap()));
    });
    assert_eq!(control.strong_count(), 2, "wrapper and live Bridge");
    assert_eq!(
        source.strong_count(),
        1,
        "sole program owner is the taken Owner"
    );
    let identities = backing
        .iter()
        .map(|file| (file.device, file.file))
        .collect();
    assert_eq!(open_backing(&backing), identities);

    let cancel_native = Python::attach(|py| native.clone_ref(py));
    let cancel = thread::spawn(move || {
        Python::attach(|py| {
            assert!(cancel_native
                .bind(py)
                .call_method0("cancel")
                .unwrap()
                .is_none());
        })
    });
    cancel_entered.recv_timeout(WAIT).unwrap();
    release_material.send(()).unwrap();
    drain.recv_timeout(WAIT).unwrap();
    assert_eq!(
        control.strong_count(),
        1,
        "Bridge dropped before cancellation drains"
    );
    assert_eq!(source.strong_count(), 1);
    assert_eq!(open_backing(&backing), identities);
    Python::attach(|py| assert!(!weak_callback.bind(py).call0().unwrap().is_none()));

    release_cancel.send(()).unwrap();
    cancel.join().unwrap();
    let Err(error) = run.join().unwrap() else {
        panic!("cancelled run published a result");
    };
    Python::attach(|py| {
        assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert_eq!(
            error.value(py).str().unwrap().to_str().unwrap(),
            "FuseFSS role request rejected"
        );
        assert!(weak_callback.bind(py).call0().unwrap().is_none());
        {
            let wrapper = native.bind(py).borrow();
            assert!(*wrapper.control.cancel_done.lock().unwrap());
            assert!(!wrapper.control.cancel_failed.load(Ordering::Acquire));
        }
        drop(native.into_bound(py));
    });
    assert_eq!(control.strong_count(), 0);
    assert_eq!(source.strong_count(), 0);
    assert!(open_backing(&backing).is_empty());
}

#[test]
fn interrupted_run_holds_taken_owner_until_cancel_callback_drains() {
    for role in [0, 1] {
        interrupted_run(role);
    }
}
