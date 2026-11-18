//! Tiny explicit OPERATOR fixtures. Authored only; no production manifest,
//! candidate checksum adoption, producer, inference or BF16 qualification.
use super::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{cell::Cell, io::Cursor};

const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
fn fixture() -> Value {
    json!({"version":1,"approved_lock_digest":hex(&[2;32]),
        "config_sha256":hex(&Sha256::digest(CONFIG)),"semantic_digest":hex(&[5;32]),"recipe":"D31",
        "files":[{"name":"config.json","size":CONFIG.len(),"sha256":hex(&Sha256::digest(CONFIG))},
                 {"name":"model.safetensors.index.json","size":16,"sha256":hex(&[3;32])},
                 {"name":"synthetic.safetensors","size":1024,"sha256":hex(&[4;32])}],
        "tensors":[{"name":"x.weight","file":2,"dtype":"BF16","shape":[2,2],"begin":0,"end":8,"scale":null}]})
}
fn parse(bytes: &[u8]) -> Result<Startup, Error> {
    let mut state = Startup::new(host_limit()?)?;
    let source = read_source(&state.root, &mut Cursor::new(bytes), bytes.len())?;
    state.parse(source)?;
    Ok(state)
}
fn operator(value: &Value) -> Startup { parse(&serde_json::to_vec(value).unwrap()).unwrap() }
#[test]
fn absent_startup_is_once_only_unavailable_without_capture_reload() {
    let cell = OnceLock::new();
    let captures = Cell::new(0);
    initialize(&cell, || { captures.set(captures.get()+1); None }).unwrap();
    initialize(&cell, || panic!("startup environment read twice")).unwrap();
    assert_eq!(captures.get(), 1);
    let state = cell.get().unwrap().as_ref().unwrap();
    assert!(state.config.is_none() && state.failure.is_none());
    assert!(state.root.budget().used_bytes() >= control_bytes().unwrap());
}

#[test]
fn strict_json_duplicate_unknown_version_recipe_and_digest_refusals() {
    for bytes in [b"{".as_slice(), b"null", b"[]", b"{}", b"{\"version\":1,\"version\":1}"] {
        assert!(parse(bytes).is_err());
    }
    let original = serde_json::to_string(&fixture()).unwrap();
    let duplicate = original.replacen("{", "{\"version\":1,", 1);
    assert!(parse(duplicate.as_bytes()).is_err());
    let escaped = original.replacen("{", "{\"vers\\u0069on\":1,", 1);
    assert!(parse(escaped.as_bytes()).is_err());
    for (key, bad) in [("version",json!(2)),("recipe",json!("D99")),
        ("approved_lock_digest",json!("00".repeat(32))),
        ("semantic_digest",json!("AA".repeat(32))), ("config_sha256",json!("g".repeat(64))),
        ("revision",json!("labels-never-authority"))] {
        let mut value = fixture(); value[key] = bad;
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err(), "{key}");
    }
    for location in ["file", "tensor"] {
        let mut value = fixture();
        if location == "file" { value["files"][0]["extra"] = json!(1); }
        else { value["tensors"][0]["extra"] = json!(1); }
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    }
}

#[test]
fn strict_inventory_names_sizes_dtypes_shapes_offsets_and_scales() {
    for (key, bad) in [("name",json!("../x")),("file",json!(1)),("dtype",json!("F64")),
        ("shape",json!([])),("shape",json!([1,1,1])),("shape",json!([0])),
        ("shape",json!([u64::MAX,2])),("begin",json!(u64::MAX)),("end",json!(7)),
        ("end",json!(2048)),("scale",json!("missing_scale"))] {
        let mut value = fixture(); value["tensors"][0][key] = bad;
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err(), "{key}");
    }
    for size in [0_u64, 4_412_140_424] {
        let mut value = fixture(); value["files"][2]["size"] = json!(size);
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    }
    assert_eq!(public_file::MAX_BYTES, 4_294_967_296);
    let mut value = fixture(); value["files"][0]["sha256"] = json!(hex(&[9;32]));
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = fixture(); value["files"][2]["name"] = json!("config.json");
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = fixture();
    let duplicate = value["tensors"][0].clone();
    value["tensors"].as_array_mut().unwrap().push(duplicate);
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = fixture(); value["recipe"] = json!("D32");
    value["tensors"][0]["dtype"] = json!("F8_E4M3");
    value["tensors"][0]["end"] = json!(4);
    value["tensors"][0]["scale"] = json!("missing_scale");
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn block128_scale_geometry_and_bf16_mapping_use_existing_raw_contract() {
    let mut value = fixture();
    value["recipe"] = json!("D32");
    value["files"][2]["size"] = json!(18000);
    value["tensors"][0] = json!({"name":"x.weight","file":2,"dtype":"F8_E4M3",
        "shape":[128,128],"begin":0,"end":16384,"scale":"x.scale"});
    value["tensors"].as_array_mut().unwrap().push(json!({"name":"x.scale","file":2,
        "dtype":"BF16","shape":[1,1],"begin":16384,"end":16386,"scale":null}));
    // Inventory/relationship only: the operator still owes actual D32 config and
    // semantics. This does not qualify a request or any candidate/producer.
    operator(&value);
    let mut wrong = value.clone(); wrong["tensors"][1]["shape"] = json!([2,1]);
    wrong["tensors"][1]["end"] = json!(16388);
    assert!(parse(&serde_json::to_vec(&wrong).unwrap()).is_err());
    let mut wrong = value.clone(); wrong["tensors"][1]["dtype"] = json!("F32");
    wrong["tensors"][1]["end"] = json!(16388);
    assert!(parse(&serde_json::to_vec(&wrong).unwrap()).is_err());
    let mut wrong = value; wrong["tensors"][0]["scale"] = json!("missing.scale");
    assert!(parse(&serde_json::to_vec(&wrong).unwrap()).is_err());
}

#[test]
fn strict_depth_count_string_and_aggregate_shape_bounds() {
    let mut nested = b"0".to_vec();
    for _ in 0..17 { nested = [b"[".as_slice(), &nested, b"]"].concat(); }
    assert!(parse(&nested).is_err());
    let mut value = fixture(); value["tensors"][0]["name"] = json!("a".repeat(NAME+1));
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    let nodes = format!("[{}]", "0,".repeat(DESCRIPTORS) + "0");
    assert!(parse(nodes.as_bytes()).is_err());
    assert!(parse(&vec![b' '; JSON_BYTES+1]).is_err());
    let mut value = fixture(); value["tensors"][0]["shape"] = json!([1<<30,1<<30]);
    assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn exact_and_one_short_read_baseline_admit_before_buffer_or_reader() {
    struct Trap;
    impl Read for Trap { fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("reader before admission"); } }
    let n = 8usize;
    let required = OwnedBudget::resources().unwrap().initial_reserved_bytes + n + 1 + size_of::<OwnedCharged<Vec<u8>>>();
    let root = OwnedBudget::new(required-1).unwrap();
    assert!(read_source(&root, &mut Trap, n).is_err());
    assert_eq!(root.budget().used_bytes(), OwnedBudget::resources().unwrap().initial_reserved_bytes);
    let root = OwnedBudget::new(required).unwrap();
    let original = read_source(&root, &mut Cursor::new(b"12345678"), n).unwrap();
    assert_eq!(root.budget().used_bytes(), required);
    assert_eq!(original.payload(), b"12345678");
    drop(original);
    assert_eq!(root.budget().used_bytes(), OwnedBudget::resources().unwrap().initial_reserved_bytes);
    let root = OwnedBudget::new(host_limit().unwrap()).unwrap();
    assert!(read_source(&root, &mut Trap, JSON_BYTES+1).is_err());
}

#[test]
fn exact_and_one_short_controls_and_owned_storage_quotes() {
    let controls = OwnedBudget::resources().unwrap().initial_reserved_bytes
        + control_bytes().unwrap() + size_of::<OwnedExternalCharge>();
    assert!(Startup::new(controls-1).is_err());
    assert!(Startup::new(controls).is_ok());
    let storage = storage_bytes(3,1,256).unwrap();
    let scratch = scratch_bytes(3,1).unwrap();
    let total = OwnedBudget::resources().unwrap().initial_reserved_bytes + storage + scratch
        + 2*size_of::<OwnedExternalCharge>();
    let root = OwnedBudget::new(total-1).unwrap();
    let first = root.charge_external(storage).unwrap();
    assert!(root.charge_external(scratch).is_err()); // before ANY view/inventory factory
    drop(first);
    let root = OwnedBudget::new(total).unwrap();
    let first = root.charge_external(storage).unwrap();
    let second = root.charge_external(scratch).unwrap();
    assert_eq!(root.budget().used_bytes(),total);
    drop((first,second));
    assert!(host_limit().unwrap() <= MAX_ALLOCATION_BYTES);
}

#[test]
fn transient_read_parser_and_partial_inventory_retire_but_actual_owner_survives() {
    let state = operator(&fixture());
    let config = state.config.as_ref().unwrap().lock().unwrap();
    let steady = OwnedBudget::resources().unwrap().initial_reserved_bytes
        + state._controls.charged_bytes() + config._storage.charged_bytes() + config._scratch.charged_bytes();
    assert_eq!(state.root.budget().used_bytes(), steady);
    assert!(config.files.iter().all(|file| file.name.capacity() == file.name.len()));
    assert!(config.tensors.iter().all(|tensor| tensor.name.capacity() == tensor.name.len()));
    drop(config);

    let mut state = Startup::new(host_limit().unwrap()).unwrap();
    let before = state.root.budget().used_bytes();
    let bytes = serde_json::to_vec(&fixture()).unwrap();
    let source = read_source(&state.root, &mut Cursor::new(&bytes), bytes.len()).unwrap();
    state.work_left = PARSER_WORK - 1;
    assert!(state.parse(source).is_err()); // before scanner/parser construction
    assert_eq!(state.root.budget().used_bytes(),before);

    let mut bad = fixture(); bad["tensors"][0]["end"] = json!(7);
    let bytes = serde_json::to_vec(&bad).unwrap();
    state.work_left = work_limit().unwrap();
    let source = read_source(&state.root, &mut Cursor::new(&bytes), bytes.len()).unwrap();
    assert!(state.parse(source).is_err());
    assert_eq!(state.root.budget().used_bytes(),before);
}

#[test]
fn oversize_growth_and_truncation_during_read_are_closed() {
    let root = OwnedBudget::new(host_limit().unwrap()).unwrap();
    assert!(read_source(&root, &mut Cursor::new(b"123456789"), 8).is_err());
    assert!(read_source(&root, &mut Cursor::new(b"1234567"), 8).is_err());
    let input = vec![b' '; JSON_BYTES+1];
    assert!(read_source(&root, &mut Cursor::new(input), JSON_BYTES).is_err());
}

#[test]
fn relative_missing_dangling_nonregular_and_oversized_paths_fail_startup_closed() {
    let directory = tempfile::tempdir().unwrap();
    let missing = directory.path().join("missing.json");
    let oversized = directory.path().join("oversized.json");
    File::create(&oversized).unwrap().set_len((JSON_BYTES+1) as u64).unwrap();
    let malformed = directory.path().join("malformed.json");
    std::fs::write(&malformed,b"{").unwrap();
    let empty = directory.path().join("empty.json");
    std::fs::write(&empty,b"").unwrap();
    for path in [OsString::from("relative.json"), missing.into_os_string(),
        directory.path().as_os_str().to_owned(), oversized.into_os_string(), malformed.into_os_string(),
        empty.into_os_string(), OsString::from("/a\0b"), OsString::from("/".to_owned()+&"a".repeat(PATH_BYTES))] {
        let cell = OnceLock::new();
        assert!(initialize(&cell, || Some(path)).is_err());
        initialize(&cell, || panic!("failed startup recaptured environment")).unwrap_err();
        let state = cell.get().unwrap().as_ref().unwrap();
        assert!(state.config.is_none() && state.failure.is_some());
        let retained_path = state.path.as_ref().map_or(0, OwnedCharged::charged_bytes);
        assert_eq!(state.root.budget().used_bytes(),
            OwnedBudget::resources().unwrap().initial_reserved_bytes + state._controls.charged_bytes() + retained_path);
    }
    #[cfg(unix)] {
        let link = directory.path().join("dangling.json");
        std::os::unix::fs::symlink(directory.path().join("absent"), &link).unwrap();
        assert!(initialize(&OnceLock::new(), || Some(link.into_os_string())).is_err());
    }
}

#[test]
fn initialized_inventory_ignores_later_environment_capture_file_and_candidate_changes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("operator.json");
    std::fs::write(&path, serde_json::to_vec(&fixture()).unwrap()).unwrap();
    let cell = OnceLock::new();
    initialize(&cell, || Some(path.clone().into_os_string())).unwrap();
    std::fs::write(&path, b"malformed replacement").unwrap();
    // Pure capture substitution models env mutation WITHOUT mutating process env.
    initialize(&cell, || panic!("environment re-read/reload attempted")).unwrap();
    let state = cell.get().unwrap().as_ref().unwrap();
    let config = state.config.as_ref().unwrap().lock().unwrap();
    config.with_expected([2;32], |expected| { assert!(expected.is_some()); Ok(()) }).unwrap();
    let candidate = serde_json::to_vec(&json!({"approved_lock_digest":hex(&[7;32]),"config_sha256":hex(&[9;32])})).unwrap();
    config.with_expected(Sha256::digest(&candidate).into(), |expected| {
        assert!(expected.is_none()); // self-consistent candidate is not an operator entry
        Ok(())
    }).unwrap();
    assert_eq!(config.approved_lock_digest,[2;32]);
    assert_eq!(config.config_sha256, <[u8;32]>::from(Sha256::digest(CONFIG)));
}
