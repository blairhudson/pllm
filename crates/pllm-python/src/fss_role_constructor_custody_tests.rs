use super::*;
use crate::fss_source;
use pllm_core::public_file::FileBacking;
use std::{
    cell::RefCell,
    collections::BTreeSet,
    sync::{mpsc, Weak},
    thread,
    time::Duration,
};

// Per constructor thread, so concurrent tests and other constructors cannot
// consume the fault. The hook only borrows the fully assembled local owner.
type Hook = Box<dyn FnOnce(Python<'_>, &NativeRoleRequest) -> PyResult<()>>;
thread_local! {
    static BEFORE_RETURN: RefCell<Option<Hook>> = RefCell::new(None);
}

pub(super) fn before_return(py: Python<'_>, role: &NativeRoleRequest) -> PyResult<()> {
    let hook = BEFORE_RETURN.with(|hook| hook.borrow_mut().take());
    match hook {
        Some(hook) => hook(py, role),
        None => Ok(()),
    }
}

pub(super) const WAIT: Duration = Duration::from_secs(30);

// Same tiny Qwen2 Decoder geometry and zero/unit F32 weights as the compiler's
// import_tests.rs. Decoder capacity owns real anonymous table files.
pub(super) fn fixture(py: Python<'_>) -> (Py<NativeProgram>, Vec<u8>, channel::ClientRequest) {
    let config = canonical_bytes(&json!({
        "model_type":"qwen2", "hidden_size":2, "intermediate_size":2,
        "num_hidden_layers":1, "num_attention_heads":1, "num_key_value_heads":1,
        "vocab_size":3, "max_position_embeddings":4, "hidden_act":"silu",
        "rms_norm_eps":0.000001, "rope_theta":10000, "tie_word_embeddings":true
    }));
    let experiment = canonical_bytes(&json!({
        "schema":"pllm.experiment.v2", "name":"generated-native-transport",
        "pipeline":{"model":{"source":"generated/fss-native-fixture"},"components":{
            "linear":{"component":sdk::PROTOCOL,"params":{
                "numeric_profile":sdk::DENSE_ROPE_NUMERIC,"capacity":"decoder"}},
            "topology":{"component":sdk::TOPOLOGY,"params":{}},
            "state":{"component":sdk::STATE,"params":{}},
            "kernels":{"component":"pllm/cpu","params":{"threads":1}}
        }},
        "deployment":{"kind":"local","root":"local://fss-native-fixture"},
        "budget":{"requests":1,"max_input_tokens":1,"max_new_tokens":2}
    }));
    let contract = sdk::source_contract(
        &experiment,
        &config,
        1,
        2,
        &"01".repeat(32),
        &"02".repeat(32),
    )
    .unwrap();
    let module = PyModule::new(py, "generated_fss_constructor").unwrap();
    fss_source::register(&module).unwrap();
    let kwargs = PyDict::new(py);
    kwargs.set_item("capacity", "decoder").unwrap();
    let builder = module
        .getattr("FssSourceBuilder")
        .unwrap()
        .call(
            (PyBytes::new(py, &config), 1, 2, sdk::DENSE_ROPE_NUMERIC),
            Some(&kwargs),
        )
        .unwrap();
    let metadata = builder.call_method0("metadata").unwrap();
    let metadata: Value =
        serde_json::from_slice(metadata.cast::<PyBytes>().unwrap().as_bytes()).unwrap();
    for (name, shape) in metadata["source_shapes"].as_object().unwrap() {
        let shape: Vec<usize> = serde_json::from_value(shape.clone()).unwrap();
        let gamma = name.ends_with("layernorm.weight") || name == "model.norm.weight";
        let value = if gamma { 1.0f32 } else { 0.0f32 };
        let payload = value.to_le_bytes().repeat(shape.iter().product());
        builder
            .call_method1("append", (name, "F32", 0, PyBytes::new(py, &payload)))
            .unwrap();
    }
    for (name, shape) in metadata["rotary_shapes"].as_object().unwrap() {
        let shape: Vec<usize> = serde_json::from_value(shape.clone()).unwrap();
        let count = shape.iter().product();
        let cosine = 1.0f32.to_le_bytes().repeat(count);
        let sine = 0.0f32.to_le_bytes().repeat(count);
        builder
            .call_method1(
                "append_rotary",
                (name, 0, PyBytes::new(py, &cosine), PyBytes::new(py, &sine)),
            )
            .unwrap();
    }
    let program = builder.call_method0("seal").unwrap();
    let program = program.cast::<NativeProgram>().unwrap();
    let client = {
        let program = program.borrow();
        let digest = program.checked_contract_digest(&contract).unwrap();
        let manifest =
            Manifest::new(digest, program.input_digest, program.borrow().unwrap()).unwrap();
        channel::ClientRequest::new(digest, [7; 32], [manifest.as_bytes(); 3], &[0]).unwrap()
    };
    (program.clone().unbind(), contract, client)
}

pub(super) fn open_backing(backing: &[FileBacking]) -> BTreeSet<(u64, u64)> {
    #[cfg(target_os = "macos")]
    let dir = "/dev/fd";
    #[cfg(target_os = "linux")]
    let dir = "/proc/self/fd";
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let Some(fd) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse().ok())
        else {
            continue;
        };
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // fstat checks identity without duplicating or keeping the FD open.
        if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } == 0 {
            let stat = unsafe { stat.assume_init() };
            let identity = (stat.st_dev as u64, stat.st_ino as u64);
            if backing
                .iter()
                .any(|file| identity == (file.device, file.file))
            {
                found.insert(identity);
            }
        }
    }
    found
}

fn constructor_custody(role: u8, refuse: bool) {
    Python::initialize();
    let (program, contract, client) = Python::attach(fixture);
    let request = client.manifest_bytes().to_vec();
    let worker_program = Python::attach(|py| program.clone_ref(py));
    let (entered_tx, entered) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    let job = thread::spawn(move || {
        Python::attach(|py| {
            BEFORE_RETURN.with(|hook| {
                hook.replace(Some(Box::new(move |py, native| {
                    let owner = native.owner.lock().unwrap();
                    let owner = owner.as_ref().unwrap();
                    assert_eq!(owner.role, role);
                    assert!(!owner.request.is_consumed());
                    assert!(owner.admission.guard_disk_bytes() > 0);
                    assert!(native.control.active.lock().unwrap().is_none());
                    entered_tx
                        .send((
                            Arc::downgrade(&owner.program),
                            owner.program.disk_backing().unwrap(),
                            Arc::downgrade(&native.control),
                        ))
                        .unwrap();
                    py.detach(move || released.recv_timeout(WAIT)).unwrap();
                    if refuse {
                        Err(invalid())
                    } else {
                        Ok(())
                    }
                })));
            });
            py.get_type::<NativeRoleRequest>()
                .call1((
                    worker_program.bind(py),
                    PyBytes::new(py, &contract),
                    PyBytes::new(py, &request),
                    role,
                ))
                .and_then(|value| Ok(value.cast_into::<NativeRoleRequest>()?.unbind()))
        })
    });
    let (source, backing, control): (Weak<Program>, Vec<FileBacking>, Weak<Control>) =
        entered.recv_timeout(WAIT).unwrap();
    Python::attach(|py| assert!(program.bind(py).call_method0("close").unwrap().is_none()));
    assert_eq!(
        source.strong_count(),
        1,
        "sole source owner is the native local"
    );
    assert_eq!(control.strong_count(), 1);
    assert!(!backing.is_empty());
    let identities: BTreeSet<_> = backing
        .iter()
        .map(|file| (file.device, file.file))
        .collect();
    assert_eq!(open_backing(&backing), identities);
    release.send(()).unwrap();
    let result = job.join().unwrap();
    if refuse {
        let Err(error) = result else {
            panic!("constructor published despite injected refusal");
        };
        Python::attach(|py| {
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert_eq!(
                error.value(py).str().unwrap().to_str().unwrap(),
                "FuseFSS role request rejected"
            );
        });
    } else {
        let native = result.unwrap();
        assert_eq!(source.strong_count(), 1);
        assert_eq!(control.strong_count(), 1);
        assert_eq!(open_backing(&backing), identities);
        Python::attach(|py| {
            native.bind(py).call_method0("metadata").unwrap();
            native.bind(py).call_method0("close").unwrap();
        });
        assert_eq!(source.strong_count(), 0);
        assert!(open_backing(&backing).is_empty());
        assert_eq!(
            control.strong_count(),
            1,
            "closed wrapper still owns control"
        );
        Python::attach(|py| drop(native.into_bound(py)));
    }
    assert_eq!(source.strong_count(), 0);
    assert_eq!(control.strong_count(), 0);
    assert!(open_backing(&backing).is_empty());
}

#[test]
fn prepublication_refusal_drops_native_holder_and_backing() {
    for role in [0, 1] {
        constructor_custody(role, true);
    }
}

#[test]
fn successful_construction_keeps_native_holder_until_close() {
    for role in [0, 1] {
        constructor_custody(role, false);
    }
}
