//! Synthetic in-memory definitions ONLY. Authored, not execution evidence.
#[path = "../replicated_decoder/raw_first_norm_tests.rs"]
mod first_bf16_norm;
use super::*;
use super::raw_fixture::{experiment, Fixture, Tensor, CONFIG};
use crate::original_import::test_support as observations;

fn cover(host:&RawHost)->usize {observations::collection_cover(&host.root)}
fn failed(host:&RawHost)->bool {observations::reader_failed(&host.root)}
fn state(host:&RawHost)->[usize;14] {observations::state_observation(&host.root)}
fn tensor_count(host:&RawHost)->usize {observations::tensor_count(&host.root)}
fn custody_live(root:&std::sync::Weak<LegacyRoot>)->bool {observations::custody_present(root)}

mod startup_integration {
    use super::super::*;
    use crate::original_import::{LocalStartup, LocalRecordGuard, local_validation_work,
        local_validation_prefix, local_scratch_bytes, DESCRIPTORS};
    use serde_json::{json, Value};

    const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
    pub(super) fn fixture() -> Value {
        json!({"version":1,"approved_lock_digest":hex(&[2;32]),
            "config_sha256":hex(&Sha256::digest(CONFIG)),"semantic_digest":hex(&[5;32]),"recipe":"D31",
            "files":[{"name":"config.json","size":CONFIG.len(),"sha256":hex(&Sha256::digest(CONFIG))},
                     {"name":"model.safetensors.index.json","size":16,"sha256":hex(&[3;32])},
                     {"name":"synthetic.safetensors","size":1024,"sha256":hex(&[4;32])}],
            "tensors":[{"name":"x.weight","file":2,"dtype":"BF16","shape":[2,2],"begin":0,"end":8,"scale":null}]})
    }
    fn operator(value: &Value) -> LocalStartup {
        let mut state = LocalStartup::new().unwrap();
        state.parse_into(&serde_json::to_vec(value).unwrap()).unwrap();
        state
    }
    fn experiment() -> Vec<u8> {
        serde_json::to_vec(&json!({"schema":"pllm.experiment.v1","name":"operator-fixture",
            "pipeline":{"model":{"source":"synthetic-original"},"components":{"linear":{
                "component":crate::replicated_decoder::sdk::PROTOCOL,"params":{
                    "weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},
            "deployment":{"kind":"local","root":"."},"budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}})).unwrap()
    }
    // Same factory/canonical owners, never a fixture-issued producer or lock.
    fn header_fixture() -> Value {
        use pllm_models::{bounded_canonical as canonical, DecoderExpansionBudget, DecoderWorkload};
        use pllm_types::bounded_canonical::{StreamFrame, StreamLimits};
        let plan = pllm_models::lower_model_json_with_budget(CONFIG,
            DecoderWorkload { batch:1, max_input_tokens:4, max_new_tokens:2 },
            DecoderExpansionBudget { max_layers:8, max_feature_width:128, max_attention_heads:8,
                max_vocabulary:128, max_tensor_elements:32768 }).unwrap();
        let semantic = canonical::bounded_plan_digest(&plan, canonical::Limits {
            canonical: StreamLimits { max_nodes:1<<20, max_depth:16, max_bytes:1<<24,
                max_string_bytes:NAME, max_key_bytes:NAME, max_total_string_bytes:1<<20,
                max_work:1<<28, max_stack_bytes:size_of::<[StreamFrame<'_>;16]>() },
            max_operations:DESCRIPTORS*2, max_states:DESCRIPTORS*4, max_inputs:DESCRIPTORS*16,
            max_rank:5, max_transformations:0, max_domain_bytes:pllm_models::DECODER_PLAN_SCHEMA_VERSION.len(),
        }, &mut [StreamFrame::empty();16]).unwrap();
        let (shapes, _) = crate::replicated_decoder::program::source_shapes_from_plan(
            &plan, crate::replicated_decoder::WeightMode::Public).unwrap();
        let mut end = 0u64;
        let tensors: Vec<_> = shapes.into_iter().map(|(name, shape)| {
            let begin = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            json!({"name":name,"file":2,"dtype":"BF16","shape":shape,"begin":begin,"end":end,"scale":null})
        }).collect();
        let mut value = fixture();
        value["semantic_digest"] = json!(hex(&semantic));
        value["tensors"] = json!(tensors);
        value["files"][2]["size"] = json!(end + 1024);
        value
    }
    fn request(state: &LocalStartup, config: &[u8]) -> Result<(), String> {
        let guard = state.lock().unwrap();
        let retained = state.stats().used_bytes;
        guard.with_expected([2;32], |expected| {
            let pending = SourceHeaderEntry::begin_raw_host(&experiment(), config, 4, 2,
                [1;32], [2;32], [3;32], expected).map_err(|error| error.to_string())?;
            assert_eq!(state.stats().used_bytes, retained);
            drop(pending);
            Ok(())
        })
    }

    #[test]
    fn exact_identity_selects_same_retained_inventory_foreign_source_never_factory() {
        let state = operator(&fixture());
        let config = state.lock().unwrap();
        let before = state.stats().used_bytes;
        let actual = config.observation().unwrap();
        let views = config.view_addresses().unwrap();
        assert_eq!(views[0], actual.file_name);
        assert_eq!(views[1], actual.tensor_name);
        assert_eq!(views[2], actual.shape);
        assert!(actual.scratch_payload >= local_scratch_bytes(3,1).unwrap());
        config.with_expected([2;32], |expected| { assert!(expected.is_some()); Ok(()) }).unwrap();
        for source in [[0;32],[3;32],Sha256::digest(b"self-consistent-candidate").into()] {
            config.with_expected(source, |expected| {
                if expected.is_some() { panic!("factory/candidate read reached without approved exact identity"); }
                assert!(SourceHeaderEntry::begin_raw_host(b"not parsed", b"not parsed", 4, 2,
                    [1;32],source,[3;32],expected).is_err());
                Ok(())
            }).unwrap();
        }
        assert_eq!(state.stats().used_bytes, before);
    }

    #[test]
    fn exact_header_and_actual_configuration_semantics_recipe_inventory_checks() {
        let value = header_fixture();
        let state = operator(&value);
        request(&state, CONFIG).unwrap();
        let changed = [CONFIG, b" "].concat();
        assert!(request(&state, &changed).is_err());
        let mut bad = value.clone(); bad["semantic_digest"] = json!(hex(&[9;32]));
        assert!(request(&operator(&bad), CONFIG).is_err());
        let mut bad = value.clone(); bad["recipe"] = json!("D32");
        assert!(request(&operator(&bad), CONFIG).is_err());
        let mut bad = value;
        bad["tensors"][0]["name"] = json!("unrelated.weight");
        assert!(request(&operator(&bad), CONFIG).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn approved_entry_does_not_turn_candidate_content_into_approved_content() {
        use std::os::unix::fs::MetadataExt;
        struct Retire(RawHost);
        impl Drop for Retire {
            fn drop(&mut self) {
                if self.0.retire().is_ok() { self.0.release_final_charges().unwrap(); }
            }
        }
        let state = operator(&header_fixture());
        let guard = state.lock().unwrap();
        let host = Retire(guard.with_expected([2;32], |expected| {
            let header = SourceHeaderEntry::begin_raw_host(&experiment(), CONFIG, 4, 2,
                [1;32], [2;32], [3;32], expected).map_err(|error| error.to_string())?;
            RawHost::prepare(header).map_err(|error| error.to_string())
        }).unwrap());
        let device = host.0.disk_directory().unwrap().metadata().unwrap().dev();
        host.0.start(device).unwrap();
        let mut candidate = CONFIG.to_vec(); candidate[0] ^= 1;
        assert!(host.0.append(0,0,&candidate).is_err());
        assert_eq!(guard.observation().unwrap().configuration, <[u8;32]>::from(Sha256::digest(CONFIG)));
    }

    #[test]
    fn count_quoted_validation_work_exact_and_one_short_on_original_startup_meter() {
        let manifest = header_fixture();
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let validation = local_validation_work(manifest["files"].as_array().unwrap().len(),
            manifest["tensors"].as_array().unwrap().len()).unwrap();
        let prefix = local_validation_prefix();
        let required = prefix + validation;
        for short in [false, true] {
            let mut state = LocalStartup::new().unwrap();
            let before = state.stats().used_bytes;
            let original = state.stats().work_left;
            assert!(required <= original);
            state.pay(original - required + u128::from(short)).unwrap();
            let admitted = state.stats().work_left;
            assert_eq!(admitted, required - u128::from(short));
            let output = state.parse_into(&bytes);
            if short {
                assert_eq!(output, Err("host logical work exhausted"));
                assert_eq!(admitted - state.stats().work_left, prefix);
                assert_eq!(state.stats().work_left, validation - 1);
                assert_eq!(state.stats().builds, 0);
                assert!(!state.stats().config_present);
                assert_eq!(state.stats().used_bytes, before);
            } else {
                output.unwrap();
                assert_eq!(admitted - state.stats().work_left, required);
                assert_eq!(state.stats().work_left, 0);
                assert_eq!(state.stats().builds, 1);
                assert!(state.stats().config_present);
                request(&state, CONFIG).unwrap();
                state.clear_config();
                assert_eq!(state.stats().used_bytes, before);
            }
        }
    }

    #[test]
    fn concurrent_borrowed_callbacks_serialize_same_entry_and_keep_permanent_charges() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc, TryLockError};
        let mut state = operator(&header_fixture());
        let observation = state.lock().unwrap().observation().unwrap();
        let (storage, scratch) = (observation.storage, observation.scratch);
        let steady = state.stats().used_bytes;
        assert_eq!(steady, OwnedBudget::resources().unwrap().initial_reserved_bytes
            + state.stats().controls + storage + scratch);
        let check_owner = |guard: &LocalRecordGuard<'_>| {
            let actual = guard.observation().unwrap();
            assert_eq!(actual.identity, observation.identity);
            assert_eq!(actual.approved_lock, [2;32]);
            assert_eq!(actual.file_name, observation.file_name);
            assert_eq!(actual.tensor_name, observation.tensor_name);
            assert_eq!(actual.shape, observation.shape);
            assert_eq!(actual.storage, storage);
            assert_eq!(actual.scratch, scratch);
            assert_eq!(state.stats().used_bytes, steady);
        };
        let phase = AtomicUsize::new(0);
        let (entered_tx, entered_rx) = mpsc::sync_channel(0);
        let (blocked_tx, blocked_rx) = mpsc::sync_channel(0);
        let (first, second) = std::thread::scope(|scope| {
            let check_owner = &check_owner;
            let phase = &phase;
            let state = &state;
            let first = scope.spawn(move || {
                let guard = state.lock().unwrap();
                let result: Result<(), String> = guard.with_expected([2;32], |expected| {
                    check_owner(&guard);
                    assert!(expected.is_some());
                    assert_eq!(phase.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst), Ok(0));
                    entered_tx.send(()).unwrap();
                    blocked_rx.recv().unwrap();
                    let pending = SourceHeaderEntry::begin_raw_host(&experiment(), CONFIG, 4, 2,
                        [1;32], [2;32], [3;32], expected).unwrap();
                    check_owner(&guard);
                    assert_eq!(phase.compare_exchange(1, 2, Ordering::SeqCst, Ordering::SeqCst), Ok(1));
                    drop(pending);
                    Err("intentional callback refusal".to_owned())
                });
                check_owner(&guard);
                drop(guard);
                result
            });
            let second = scope.spawn(move || {
                entered_rx.recv().unwrap();
                assert!(matches!(state.try_lock(), Err(TryLockError::WouldBlock)));
                assert_eq!(phase.load(Ordering::SeqCst), 1);
                blocked_tx.send(()).unwrap();
                let guard = state.lock().unwrap();
                guard.with_expected([2;32], |expected| {
                    assert_eq!(phase.compare_exchange(2, 3, Ordering::SeqCst, Ordering::SeqCst), Ok(2));
                    check_owner(&guard);
                    let pending = SourceHeaderEntry::begin_raw_host(&experiment(), CONFIG, 4, 2,
                        [1;32], [2;32], [3;32], expected).unwrap();
                    check_owner(&guard);
                    drop(pending);
                    Ok(())
                })
            });
            (first.join(), second.join())
        });
        assert_eq!(first.unwrap(), Err("intentional callback refusal".to_owned()));
        assert_eq!(second.unwrap(), Ok(()));
        assert_eq!(phase.load(Ordering::SeqCst), 3);
        check_owner(&state.lock().unwrap());
        state.clear_config();
        assert_eq!(state.stats().used_bytes, steady - storage - scratch);
    }
}
impl Fixture {
    fn started(self) -> TestHost {
        let host=TestHost(RawHost::prepare(self.header()).unwrap());
        host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
        host
    }
    fn collect(self,chunk:usize) -> Result<TestHost,Error> {
        let registration=self.started();
        registration.ingest_fixture(chunk)?;
        Ok(registration)
    }
    // Only format-negative fixtures repin deliberately malformed SYNTHETIC
    // bytes as host premises, so the format check, not the whole hash, is tested.
    fn repin(&mut self,file:usize) {
        self.sizes[file]=self.files[file].1.len() as u64;
        self.hashes[file]=Sha256::digest(&self.files[file].1).into();
    }
    fn rewrite_header(&mut self,edit:impl FnOnce(&mut serde_json::Value)) {
        let old=u64::from_le_bytes(self.files[2].1[..8].try_into().unwrap()) as usize;
        let mut json:serde_json::Value=serde_json::from_slice(&self.files[2].1[8..8+old]).unwrap();
        edit(&mut json);
        let json=serde_json::to_vec(&json).unwrap();
        let mut bytes=(json.len() as u64).to_le_bytes().to_vec(); bytes.extend(json);
        bytes.extend_from_slice(&self.files[2].1[8+old..]); self.files[2].1=bytes; self.repin(2);
    }
    fn data(&self) -> usize { 8+u64::from_le_bytes(self.files[2].1[..8].try_into().unwrap()) as usize }

    fn d32() -> Self {
        let mut config:serde_json::Value=serde_json::from_slice(CONFIG).unwrap();
        config["quantization_config"]=serde_json::json!({"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]});
        let mut fixture=Self::from_config(&serde_json::to_vec(&config).unwrap());
        let body_cap=fixture.tensors.last().unwrap().begin as usize+16384+2;
        fixture.reserve_edit(fixture.tensors.len()+1,body_cap).unwrap();
        fixture.recipe="D32".into();
        let data=fixture.data();
        let unused=fixture.tensors.last_mut().unwrap();
        let mut body=exact_vec(body_cap).unwrap();
        body.extend_from_slice(&fixture.files[2].1[data..data+unused.begin as usize]);
        unused.shape=vec![128,128]; unused.dtype="F8_E4M3".into();
        unused.end=unused.begin+16384;
        unused.scale=Some("zz_unused.weight_scale_inv".into());
        body.extend(std::iter::repeat_n(0x38,16384)); // independent synthetic FP8 ones
        let begin=unused.end;
        fixture.tensors.push(Tensor {name:"zz_unused.weight_scale_inv".into(),shape:vec![1,1],
            dtype:"BF16".into(),begin,end:begin+2,scale:None});
        body.extend_from_slice(&0x3f80u16.to_le_bytes());
        fixture.reemit(body).unwrap();
        fixture
    }
}
fn counts() -> (usize,usize) { (HEADER_FACTORIES.with(|c|c.get()),WRITER_FACTORIES.with(|c|c.get())) }

// RawSnapshotDirectory::parent_device/check_file currently require Unix.
// Core hook itself is portable; no Windows native-EOF coverage claimed here.
#[cfg(unix)]
#[test]
fn genuine_snapshot_payload_eof_retains_old_window() {
    let fixture=Fixture::new(); // independently owned SYNTHETIC source only
    let counter=fixture.seed.as_ref().unwrap().root.try_clone().unwrap();
    let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let key=repair_key(&host);
    let reader=host.claim_reader().unwrap();
    let tensor=reader.weight(RawGraph::Prefill,key.operation).unwrap();
    let without_window=counter.budget().used_bytes();
    let older=tensor.read(2,2).unwrap();
    assert_eq!(older.bytes(),[0,0x40]); // independent synthetic BF16 2.0
    let window_charge=independent_window_bytes()+size_of::<OwnedExternalCharge>();
    let live=counter.budget().used_bytes();
    assert_eq!(live,without_window+window_charge);
    // Leave EXACT independently priced read bootstrap + full demand work.
    // This sibling shares the original ledger; no cap/sentinel is changed.
    let sibling=leave_reader_work(&host,1+8*4096+1024+256+4,false);
    let live=counter.budget().used_bytes(); // sibling's own controls included
    let cover=cover(&host);
    let offset=0u64;
    let len=2usize;
    {
        // Resolve ONLY the selected genuine snapshot under its actual host lock.
        let inspection=host.root.inspect_host().unwrap();
        let r=inspection.parts();
        let expected=&r.physical.inventory.tensors[tensor.tensor];
        let backing=&r.physical.files[expected.file];
        let file=backing.file.as_ref().unwrap();
        assert!(Arc::ptr_eq(&backing.original.upgrade().unwrap(),file));
        let start=data_start(file).unwrap();
        let b=start.checked_add(expected.begin).unwrap().checked_add(offset).unwrap();
        assert!(len>=2 && len<=4096);
        assert!(offset+len as u64<=expected.end-expected.begin);
        assert!(b>=start && b+len as u64<=file.size());
        let sealed_size=file.size(); let sealed_digest=file.digest();
        // Non-shorter lengths refuse before any set_len; cached geometry stays.
        for rejected in [sealed_size,sealed_size+1] {
            assert_eq!(file.truncate_snapshot_for_tests(rejected).unwrap_err().kind(),
                std::io::ErrorKind::InvalidInput);
        }
        file.truncate_snapshot_for_tests(b+1).unwrap();
        assert!(b+2<sealed_size);
        for rejected in [b+1,b+2] {
            assert_eq!(file.truncate_snapshot_for_tests(rejected).unwrap_err().kind(),
                std::io::ErrorKind::InvalidInput);
        }
        assert_eq!(file.size(),sealed_size); assert_eq!(file.digest(),sealed_digest);
        assert_eq!(data_start(file).unwrap(),start); // header still intact
    } // release host mutex BEFORE tensor.read: no recursive lock acquisition
    assert_eq!(READER_IO_FAULT.with(|n|n.get()),None);
    reset_repair_probes(); WINDOW_DROP.with(|n|n.set(None));
    let factories=WINDOW_FACTORIES.with(|n|n.get());
    // Cached bounds pass. Native positional read gets one byte (0x80), then EOF.
    // Failure itself uses neither injected read fault nor synthetic error path.
    let failed=tensor.read(offset,len);
    assert!(matches!(failed,Err(Error::Binding)));
    assert_eq!(WINDOW_FACTORIES.with(|n|n.get()),factories+1);
    assert_eq!(repair_probes()[3],1); assert_eq!(repair_probes()[4],1);
    assert_eq!(WINDOW_DROP.with(|n|n.get()),Some((true,live+window_charge)));
    // Existing observer checks ALL FRAME bytes while failed window still charged.
    assert_eq!(counter.budget().used_bytes(),live);
    assert_eq!(older.bytes(),[0,0x40]); // old data/charge survive failed read
    drop(failed);
    assert_eq!(counter.budget().used_bytes(),live);
    assert!(self::failed(&host));
    reset_repair_probes();
    assert!(matches!(tensor.read(0,2),Err(Error::Retired)));
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0;7]);
    assert_eq!(counter.budget().used_bytes(),live);
    assert_eq!(older.bytes(),[0,0x40]);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    assert_eq!(self::cover(&host),cover);
    pay_sibling(&host,&sibling,0).unwrap();
    drop(older);
    assert_eq!(counter.budget().used_bytes(),live-window_charge);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    drop(tensor); drop(reader);
    let retained=counter.budget().used_bytes();
    assert_eq!(retained,live-window_charge-independent_tensor_bytes()-size_of::<OwnedExternalCharge>());
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert_eq!(self::cover(&host),cover);
    host.retire().unwrap();
    assert_eq!(counter.budget().used_bytes(),retained);
    {
        assert_eq!(self::cover(&host),cover);
        // Full failed-read work stayed spent through owner Drop and retirement.
        pay_sibling(&host,&sibling,0).unwrap();
        assert!(pay_sibling(&host,&sibling,1).is_err());
    }
    host.release_final_charges().unwrap();
    assert!(counter.budget().used_bytes()<retained);
    drop(host); drop(sibling);
    assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes);
}

#[test]
fn consuming_fixture_ingestion_keeps_actual_factory_source_counter_and_ledger() {
    let fixture=Fixture::new();
    let seed=fixture.seed.as_ref().unwrap(); let plan=seed.original.plan() as *const _;
    let counter=seed.root.try_clone().unwrap();
    let bootstrap=seed.original.lower_bootstrap_bytes(seed.limits).unwrap();
    let sibling=seed.original.lower(seed.root.charge_external(bootstrap).unwrap(),seed.original.workload(),seed.limits).unwrap();
    let before=sibling.resources().prepaid_work;
    let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    {
        let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        let custody=r.final_custody;let limits=r.companion.limits;
        assert!(std::ptr::eq(counter.budget(),custody.original.budget()));
        assert!(std::ptr::eq(plan,custody.original.plan())); assert!(sibling.same_origin(&custody.original));
        let capture=r.companion.fixture.as_ref().unwrap(); assert!(capture.seed.is_none());
        assert_eq!(capture.files.len(),3); assert_eq!(r.physical.files.len(),3);
        let bootstrap=custody.original.lower_bootstrap_bytes(limits).unwrap();
        let after=custody.original.lower(custody.root.charge_external(bootstrap).unwrap(),custody.original.workload(),limits).unwrap();
        assert!(after.resources().prepaid_work>before);
    }
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap(); drop(host); drop(sibling);
    assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes);
}

// Test-only explicit cleanup, never production Drop-based retirement. Failed
// retire deliberately leaves the native retention roots intact.
struct TestHost(RawHost);
impl std::ops::Deref for TestHost {
    type Target=RawHost;
    fn deref(&self) -> &RawHost { &self.0 }
}
impl RawHost {
    // Narrow ingestion helpers only. The original append gate holds its mutex
    // across every payload borrow; concurrent retirement cannot release cover.
    fn ingest_fixture(&self,chunk:usize) -> Result<(),Error> {
        let files={let inspection=self.root.inspect_host()?;inspection.parts().companion.fixture.as_ref().ok_or(Error::Binding)?.files.len()};
        for file in 0..files {
            let len={let inspection=self.root.inspect_host()?;inspection.parts().companion.fixture.as_ref().ok_or(Error::Binding)?.files[file].1.len()};
            for offset in (0..len).step_by(chunk) {
                self.append_fixture(file,offset as u64,offset..offset.saturating_add(chunk).min(len))?;
            }
        }
        Ok(())
    }
    fn append_fixture(&self,file:usize,offset:u64,range:std::ops::Range<usize>) -> Result<(),Error> {
        assert_eq!(offset,u64::try_from(range.start).unwrap());
        self.append_fixture_slice(file,range.start,range.end.checked_sub(range.start).ok_or(Error::Bounds)?)
    }
    fn append_fixture_file(&self,file:usize) -> Result<(),Error> {
        let len={let inspection=self.root.inspect_host()?;inspection.parts().companion.fixture.as_ref().ok_or(Error::Binding)?.files[file].1.len()};
        self.append_fixture(file,0,0..len)
    }
}
impl Drop for TestHost {
    fn drop(&mut self) {
        if self.0.retire().is_ok() { self.0.release_final_charges().unwrap(); }
    }
}

#[cfg(feature = "lifecycle-test-support")]
#[test]
fn generated_maverick_tile_requires_approval_and_seal_and_retires_after_late_fault() {
    assert!(matches!(RawHost::test_maverick_fixture([0; 32]), Err(Error::Binding)));
    assert!(matches!(RawHost::test_maverick_fixture([3; 32]), Err(Error::Binding)));
    let selected = [2; 32];
    // A sealed host issues one reader, even if tile approval fails after claim.
    for (tile_lock, late_fault) in [([3; 32], true), (selected, false), (selected, true)] {
        let host = TestHost(RawHost::test_maverick_fixture(selected).unwrap());
        host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
        assert!(host.test_maverick_tile(selected, late_fault).is_err());
        host.ingest_fixture(public_file::MAX_CHUNK_BYTES).unwrap();
        host.finish().unwrap();
        let result = host.test_maverick_tile(tile_lock, late_fault);
        if tile_lock != selected {
            assert!(matches!(result, Err(Error::Binding)));
            assert!(matches!(host.test_maverick_tile(selected, false), Err(Error::Retired)));
        } else if late_fault {
            assert!(matches!(result, Ok(None)));
        } else {
            let weights = [256i64, 512, 1024, 2048, 128, 64];
            let inputs = [[-3, -2, -1, 0, 1, 2, 3], [-2, 1, -3, 0, 3, -1, 2]];
            for (pattern, dots) in inputs.iter().zip(result.unwrap().unwrap()) {
                for (row, observed) in dots.into_iter().enumerate() {
                    let expected: i64 = (0..64)
                        .map(|column| weights[(row * 64 + column) % 6] * pattern[column % 7])
                        .sum();
                    assert_eq!(observed, expected);
                }
            }
        }
        assert!(host.begin_retire().unwrap().is_ready());
        host.retire().unwrap();
        host.release_final_charges().unwrap();
        assert_eq!(host.test_snapshot().unwrap(), [5, 0, 0, 0, 0, 0, 0, 1, 0, 0]);
    }
}

#[test]
fn missing_authority_before_factories() {
    let before=counts();
    assert!(SourceHeaderEntry::begin_raw_host(b"not parsed",b"not parsed",4,2,[1;32],[2;32],[3;32],None).is_err());
    assert_eq!(counts(),before);
    let legacy=SourceHeaderEntry::begin_mode(&experiment(),CONFIG,4,2,[1;32],[2;32],[3;32],true,false).unwrap();
    // A test can forge the private capsule, but a legacy header has no premise.
    let mut legacy=legacy;
    let before=counts(); assert!(legacy.check_original_preparation().is_err()); assert_eq!(counts(),before);
}
#[test]
fn over_4gib_before_factories() {
    assert_eq!(public_file::MAX_BYTES,4_294_967_296);
    let mut record=startup_integration::fixture();
    record["files"][2]["size"]=serde_json::json!(4_412_140_424u64);
    let bytes=serde_json::to_vec(&record).unwrap();
    let mut startup=crate::original_import::LocalStartup::new().unwrap();
    let before=counts();
    assert!(startup.parse_into(&bytes).is_err());
    assert_eq!(counts(),before);
}
#[test]
fn oversized_descriptor_count_before_factories() {
    let mut record=startup_integration::fixture();
    record["files"]=serde_json::Value::Array(vec![record["files"][0].clone();source_policy::DESCRIPTORS+1]);
    let bytes=serde_json::to_vec(&record).unwrap();
    let mut startup=crate::original_import::LocalStartup::new().unwrap();
    let before=counts();
    assert!(startup.parse_into(&bytes).is_err());
    assert_eq!(counts(),before);
}
#[test]
fn mixed_original_owners_rejected() {
    let mut a=Fixture::new().header(); let mut b=Fixture::new().header();
    // Deliberately bypass the inaccessible immutable capsule in this child test.
    std::mem::swap(&mut a.preparation.final_custody.original,&mut b.preparation.final_custody.original);
    let before=counts(); assert!(a.check().is_err()); assert_eq!(counts(),before);
    // Restore only for teardown; keep both actual charged preparations alive.
    std::mem::swap(&mut a.preparation.final_custody.original,&mut b.preparation.final_custody.original);
}
#[test]
fn substituted_header_rejected() {
    let registration=Fixture::new().collect(17).unwrap();
    // Whole replacement header is individually valid, same config/plan/pins.
    // Registration's ORIGINAL private identity must still reject this join.
    let other=Fixture::new().collect(19).unwrap();
    let fault=observations::swap_originals(&registration.root,&other.root);
    assert!(registration.finish().is_err());
    drop(fault);
    let registration=Fixture::new().started();
    let other=Fixture::new().started();
    let fault=observations::swap_originals(&registration.root,&other.root);
    assert!(registration.append_fixture_file(0).is_err());
    drop(fault);
}
#[test]
fn payload_cannot_replace_premise() {
    let mut fixture=Fixture::new();
    let mut index:serde_json::Value=serde_json::from_slice(&fixture.files[1].1).unwrap();
    index["expected_files"]=serde_json::json!({"synthetic-00001.safetensors":"attacker pin"});
    fixture.files[1].1=serde_json::to_vec(&index).unwrap(); fixture.repin(1);
    assert!(fixture.collect(31).unwrap().finish().is_err());
}
#[test]
fn unselected_corruption_rejected() {
    let mut fixture=Fixture::new();
    assert_eq!(fixture.tensors.last().unwrap().name,"zz_unused.weight");
    *fixture.files[2].1.last_mut().unwrap()^=1;
    assert!(fixture.collect(7).is_err()); // complete-file hash, before finish/ranges
}
#[test]
fn selected_corruption_rejected() {
    let mut fixture=Fixture::new(); let offset=fixture.data()+fixture.tensors[0].begin as usize;
    fixture.files[2].1[offset]^=1;
    assert!(fixture.collect(19).is_err());
}
#[test]
fn substituted_backing_rejected() {
    let fixture=Fixture::new(); let registration=fixture.collect(13).unwrap();
    // Independently completed SAME bytes/hash/length, even same directory. No
    // digest equality or fstat observation may replace private original backing.
    let other=Fixture::new().collect(19).unwrap();
    let fault=observations::swap_backing_files(&registration.root,&other.root,0);
    assert!(registration.finish().is_err());
    drop(fault);
}
#[test]
fn failed_append_retains_registration_and_refuses_retry() {
    let fixture=Fixture::new(); let registration=fixture.started();
    let (directory,counter)={
        let inspection=registration.root.inspect_host().unwrap();let r=inspection.parts();
        (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap())
    };
    let live=counter.budget().used_bytes();
    let _:fn(&RawHost,usize,u64,&[u8])->Result<(),Error>=RawHost::append;
    let _:fn(&RawHost)->Result<(),Error>=RawHost::finish;
    assert!(registration.append(0,1,b"x").is_err());
    assert!(registration.append_fixture_file(0).is_err());
    assert!(registration.finish().is_err());
    assert!(directory.upgrade().is_some()); assert_eq!(counter.budget().used_bytes(),live);
    registration.retire().unwrap();
    assert_eq!(counter.budget().used_bytes(),live); // future outer lease still live
    registration.release_final_charges().unwrap();
    assert!(directory.upgrade().is_none()); assert!(counter.budget().used_bytes()<live);
}
#[test]
fn backing_drops_before_charge() {
    let fixture=Fixture::new(); let registration=fixture.collect(23).unwrap();
    let cover={
        let inspection=registration.root.inspect_host().unwrap();let r=inspection.parts();
        assert!(r.companion.fixture.as_ref().unwrap().seed.is_none());
        assert_eq!(r.physical.files.len(),3);
        r.final_custody.collection_charge.charged_bytes()
    };
    BACKING_DROP.with(|s|s.set(None));
    assert!(registration.append(3,0,b"trailing").is_err());
    assert!(BACKING_DROP.with(|s|s.get()).is_none());
    // The fixture seed was consumed during prepare. No foreign owner/fault,
    // activation or reader is live. Isolate ONE target companion teardown.
    assert!(observations::collection_probes_empty(&registration.root));
    struct ArmedRetirement;
    impl Drop for ArmedRetirement {
        fn drop(&mut self) {let _=observations::disarm_retirement_events();}
    }
    observations::arm_retirement_events();let arm=ArmedRetirement;
    registration.retire().unwrap();
    let covered_after_files=observations::used_bytes(&registration.root);
    let expected=observations::collection_charged(&registration.root);
    registration.release_final_charges().unwrap();
    let events=observations::disarm_retirement_events();drop(arm);
    let closed=!events.backing_any_live;
    let used=covered_after_files;
    assert!(closed); assert_eq!(expected,cover); assert!(used>=cover);
    assert!(covered_after_files>=cover);
    assert!(!events.invalid);
    assert_eq!(events.backing_count,3);
    assert_eq!((events.companion_count,events.before_count,events.after_count),(1,1,1));
    assert!(events.backing_at<events.companion_at && events.companion_at<events.before_at && events.before_at<events.after_at);
    // Backing hook proves final file liveness/coverage, not destruction of the
    // whole physical container. RetiringPayload declares physical, companion,
    // collection in that order; tail sentinel proves completed companion fields,
    // not container deallocation or final release of arbitrary Arc referents.
    // Genuine guard charge captured above, independently of any quote total.
    assert_eq!(events.before_used.checked_sub(events.after_used),Some(cover));
    assert_eq!(observations::outer_used(&registration.root),events.after_used);
    assert!(observations::outer_cover(&registration.root)>size_of::<OwnedBudget>());
    assert_eq!(state(&registration)[13],1);
    assert!(observations::outer_used(&registration.root)<cover);
}
#[test]
fn exact_one_short_phase_bytes_before_writer() {
    for short in [true,false] {
        let mut owned=Fixture::new().into_collector().unwrap();
        let SourceCollector {payload,header}=&mut owned;
        let fixture=payload.as_ref().unwrap();
        let generation=header.collection_charge.payload_bytes();
        let phase=independent_phase_bytes(header,fixture.files.len(),fixture.tensors.len());
        let mut outside=header.root.charge_external(0).unwrap();
        // The independent premise identity is live alongside the full phase
        // charge. Its try_clone reserves an additional inline OwnedBudget slot.
        let exact=MAX_PROGRAM_BYTES-header.root.budget().used_bytes()-(phase-generation)-size_of::<OwnedBudget>();
        outside.resize_payload(exact+usize::from(short)).unwrap();
        let before=counts();
        let result=fixture.with_expected(|e|TrustedRawPremise::provision(header,e)).and_then(|result|result);
        assert_eq!(result.is_err(),short);
        assert_eq!(counts(),before);
        if short {
            assert!(header.failed); assert!(header.collection_charge.payload_bytes()<phase);
        } else {
            assert_eq!(header.collection_charge.payload_bytes(),phase);
            assert_eq!(header.root.budget().used_bytes(),MAX_PROGRAM_BYTES);
        }
        drop(result); drop(outside);
    }
}
#[test]
fn preparation_charges_both_late_shared_scale_searches_on_original_ledger() {
    fn enlarged() -> Fixture {
    let mut fixture=Fixture::d32();
    fixture.tensors.truncate(fixture.tensors.len()-2);
    let base=fixture.tensors.len();
    let count=256usize;
    fixture.reserve_edit(base+count+1,0).unwrap(); // metadata-only; no larger body
    let prefix="x".repeat(NAME-4);
    let scale=format!("{prefix}ffff");
    let mut end=fixture.tensors.last().unwrap().end;
    for i in 0..count {
        let begin=end; end+=16384;
        fixture.tensors.push(Tensor {name:format!("{prefix}{i:04x}"),shape:vec![128,128],
            dtype:"F8_E4M3".into(),begin,end,scale:Some(scale.clone())});
    }
    let begin=end; end+=2;
    fixture.tensors.push(Tensor {name:scale,shape:vec![1,1],dtype:"BF16".into(),begin,end,scale:None});
    // Metadata-only host expectations. Never construct/write the larger shard.
    fixture.sizes[2]=fixture.data() as u64+end;
    fixture
    }
    let fixture=enlarged();
    let count=256usize; let base=fixture.tensors.len()-count-1;
    let t=fixture.tensors.len();
    let f=fixture.files.len();
    let seed=fixture.seed.as_ref().unwrap();
    let ops=seed.original.plan().prefill.operations.len();
    // Independent observed-loop lower bound: new-name dedup alone visits the
    // earlier long names; BOTH scale searches reach the final shared scale.
    // Count only their guaranteed common-prefix bytes, ignoring all other work.
    let long_dedup=count*(count+1)/2;
    let scale_searches=2*count*(count+1);
    assert!((long_dedup+scale_searches)*(NAME-4)>(f+t+ops)*(f+t+ops)*NAME);
    // Independent closed-form preparation debit, including the unchanged
    // bootstrap/copy allowance and the later configuration parser's full cap.
    // These are declared logical debits, NOT measured comparison/CPU work.
    let metadata=f*(size_of::<ExpectedFile>()+NAME)+t*(size_of::<ExpectedTensor>()+2*NAME);
    let shapes=ops*(source_registry::tree_entry_bytes::<(String,Vec<usize>)>().unwrap()
        +source_registry::tree_entry_bytes::<(String,usize)>().unwrap()+2*NAME+2*size_of::<usize>());
    let controls=3*size_of::<TrustedRawPremise>()+size_of::<OwnedBudget>()+3*size_of::<HostRawExpectations<'_>>();
    let initial=seed.collection_charge.payload_bytes()+independent_registration_reader_io_bootstrap_bytes()
        +size_of::<crate::original_import::InventoryItems>()+size_of::<[u8;32]>()
        +2*source_policy::CONFIG_BYTES+2*metadata+2*shapes+controls
        +canonical::resources::<std::io::Sink>(16).unwrap().hash_workspace_bytes;
    let baseline=2*CANONICAL_WORK+(f+t+ops)*(f+t+ops)*NAME+initial
        +4*source_policy::CONFIG_BYTES+1_000_000_000;
    let scale_passes=2*t*t*NAME;
    let required=u64::try_from(baseline+scale_passes).unwrap();
    assert!(baseline>=2*CANONICAL_WORK+1_000_000_000);
    let directories=snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    for short in [true,false] {
        let mut owned=enlarged().into_collector().unwrap();
        let SourceCollector {payload,header}=&mut owned;
        let fixture=payload.as_ref().unwrap();
        let factories=counts();
        let bootstrap=header.original.lower_bootstrap_bytes(header.limits).unwrap();
        let sibling=header.original.lower(header.root.charge_external(bootstrap).unwrap(),header.original.workload(),header.limits).unwrap();
        assert!(sibling.same_origin(&header.original));
        let remaining=required.checked_sub(u64::from(short)).unwrap();
        let fill=header.limits.max_work.checked_sub(sibling.resources().prepaid_work).unwrap()
            .checked_sub(remaining).unwrap();
        header.original.prepay_compiler_metadata(&header.controller,fill).unwrap();
        let result=fixture.with_expected(|e|TrustedRawPremise::provision(header,e)).and_then(|result|result);
        if short {
            // OLD pays only baseline: remaining-baseline=scale_passes-1>0,
            // so it admits this case and fails this assertion. NEW reaches the
            // configuration prepay with its entire 1e9 cap funded except ONE.
            assert!(scale_passes>1); assert!(result.is_err());
            assert!(header.failed);
            assert_eq!(header.collection_charge.payload_bytes(),initial);
            assert!(sibling.prepay_compiler_metadata(&header.controller,0).is_err());
        } else {
            let premise=result.unwrap();
            assert_eq!(premise.tensors.len(),base+count+1);
            for tensor in &premise.tensors[base..base+count] {
                assert_eq!(tensor.scale_index,Some(t-1));
            }
            assert!(std::ptr::eq(premise.identity.budget(),header.original.budget()));
            // Exact cumulative debit exhausts the SAME original quota. OLD
            // leaves scale_passes unused and wrongly accepts the extra unit.
            sibling.prepay_compiler_metadata(&header.controller,0).unwrap();
            assert!(sibling.prepay_compiler_metadata(&header.controller,1).is_err());
        }
        assert_eq!(counts(),factories);
    }
    // Quota boundary is logical preparation work, not an ingestion/FS factory.
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),directories);
}

#[test]
fn exact_one_short_original_work_and_failed_attempt_burns_siblings() {
    for case in ["ONE-SHORT","EXACT","ONE-ABOVE"] {
        let short=case=="ONE-SHORT";
        let fixture=Fixture::new(); let header=fixture.header();
        // Actual original-source sibling, not a copied plan or fresh ledger.
        // Its resource summary records the shared cumulative used total at lower.
        let limits=header.preparation.companion.limits;
        let custody=&header.preparation.final_custody;
        let bootstrap=custody.original.lower_bootstrap_bytes(limits).unwrap();
        let sibling=custody.original.lower(custody.root.charge_external(bootstrap).unwrap(),custody.original.workload(),limits).unwrap();
        assert!(sibling.same_origin(&custody.original));
        assert!(std::ptr::eq(sibling.budget(),custody.root.budget()));
        let control=custody.root.charge_external(OriginalSourcePlan::compiler_metadata_control_bytes().unwrap()).unwrap();
        // Separate future RawSnapshotDirectory preparation debit, before payload
        // work; this is an existing debit, not a new tariff or Source exception.
        let directory_prepare_work=64u64;
        let required=header.preparation.companion.work.checked_add(directory_prepare_work).unwrap();
        let remaining=match case {
            "ONE-SHORT"=>required.checked_sub(1).unwrap(),
            "EXACT"=>required,
            "ONE-ABOVE"=>required.checked_add(1).unwrap(),
            _=>unreachable!(),
        };
        let fill=limits.max_work.checked_sub(sibling.resources().prepaid_work).unwrap()
            .checked_sub(remaining).unwrap();
        custody.original.prepay_compiler_metadata(&control,fill).unwrap();
        let before=WRITER_FACTORIES.with(|n|n.get());
        let result=RawHost::prepare(header);
        assert_eq!(result.is_err(),short);
        assert_eq!(WRITER_FACTORIES.with(|n|n.get()),before); // preparation stays FS-free
        for _ in 0..3 { assert_eq!(sibling.prepay_compiler_metadata(&control,0).is_err(),short); }
        if let Ok(host)=&result {
            {
                let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
                assert!(sibling.same_origin(&r.final_custody.original));
                assert!(std::ptr::eq(sibling.budget(),r.final_custody.root.budget()));
                assert!(std::ptr::eq(r.companion.identity.budget(),r.final_custody.original.budget()));
                assert_eq!(r.final_custody.collection_charge.payload_bytes(),r.companion.phase_bytes);
                assert!(r.physical.writer.is_none()); assert!(r.physical.files.is_empty());
                assert_eq!(r.companion.concrete_directory.as_ref().unwrap().retention_for_tests(),(false,false,false));
            }
            // Only ONE-ABOVE can spend one more unit. Probe terminal exhaustion
            // after checking the prepared owner and its unchanged custody.
            if case=="ONE-ABOVE" { sibling.prepay_compiler_metadata(&control,1).unwrap(); }
            assert!(sibling.prepay_compiler_metadata(&control,1).is_err());
            for _ in 0..3 { assert!(sibling.prepay_compiler_metadata(&control,0).is_err()); }
        }
        drop(result);
    }
}
#[test]
fn exact_chunk_inventory_boundaries_replay_and_exhaustion() {
    for chunk in [1,2,7,4096,public_file::MAX_CHUNK_BYTES] {
        let owner=Fixture::new().collect(chunk).unwrap(); owner.finish().unwrap();
        {
            let inspection=owner.root.inspect_host().unwrap();let r=inspection.parts();
            assert_eq!(r.physical.files.len(),3);
            check_legacy_parts(r.physical,r.companion,r.final_custody).unwrap();
            assert!(!r.physical.inventory.tensors.is_empty());
            assert_eq!(r.physical.files[2].digest(),r.companion.fixture.as_ref().unwrap().hashes[2]);
        }
        assert!(owner.finish().is_err()); // no repeated inventory pass
    }
    for (file,offset,bytes) in [(1,0,b"x".as_slice()),(0,0,b"".as_slice()),(0,u64::MAX,b"x".as_slice())] {
        assert!(Fixture::new().started().append(file,offset,bytes).is_err());
    }
    let registration=Fixture::new().started(); registration.append_fixture(0,0,0..1).unwrap();
    assert!(registration.append_fixture(0,0,0..1).is_err());
    assert!(Fixture::new().started().finish().is_err());
    let too_large=vec![0;public_file::MAX_CHUNK_BYTES+1];
    assert!(Fixture::new().started().append(0,0,&too_large).is_err());
}
#[test]
fn inventory_duplicates_overlap_reordering_missing_and_binding_refuse() {
    for case in 0..6 {
        let mut fixture=Fixture::new();
        match case {
            0=>fixture.tensors[1].name=fixture.tensors[0].name.clone(),
            1=>fixture.tensors[1].begin-=1,
            2=>fixture.tensors.swap(0,1),
            3=>{ fixture.tensors.pop(); },
            4=>fixture.semantic[0]^=1,
            _=>fixture.hashes[0][0]^=1,
        }
        if case==3 { assert!(fixture.collect(11).unwrap().finish().is_err()); }
        else { let before=WRITER_FACTORIES.with(|n|n.get()); assert!(fixture.header_result().is_err()); assert_eq!(WRITER_FACTORIES.with(|n|n.get()),before); }
    }
}
#[test]
fn verified_header_dtype_shape_offsets_duplicates_and_trailing_refuse() {
    for case in 0..6 {
        let mut fixture=Fixture::new(); let name=fixture.tensors[0].name.clone();
        match case {
            0=>fixture.rewrite_header(|v|v[&name]["dtype"]=serde_json::json!("F16")),
            1=>fixture.rewrite_header(|v|v[&name]["shape"]=serde_json::json!([999,2])),
            2=>fixture.rewrite_header(|v|v[&name]["data_offsets"]=serde_json::json!([u64::MAX,0])),
            3=>{fixture.files[2].1.push(0);fixture.repin(2);},
            4=>{
                let old=fixture.data(); let header=std::str::from_utf8(&fixture.files[2].1[8..old]).unwrap();
                let mut h=header[..header.len()-1].to_owned();
                h.push(',');h.push_str(&serde_json::to_string(&name).unwrap());h.push(':');
                let parsed:serde_json::Value=serde_json::from_str(header).unwrap(); h.push_str(&serde_json::to_string(&parsed[&name]).unwrap());h.push('}');
                let mut bytes=(h.len() as u64).to_le_bytes().to_vec();bytes.extend(h.as_bytes());bytes.extend_from_slice(&fixture.files[2].1[old..]);fixture.files[2].1=bytes;fixture.repin(2);
            },
            _=>{fixture.files[2].1[..8].copy_from_slice(&u64::MAX.to_le_bytes());fixture.repin(2);},
        }
        assert!(fixture.collect(29).unwrap().finish().is_err());
    }
}
#[test]
fn finite_head_tie_and_index_same_verified_bytes() {
    for case in 0..4 {
        let mut fixture=Fixture::new();
        if case==3 {
            let mut index:serde_json::Value=serde_json::from_slice(&fixture.files[1].1).unwrap();
            index["weight_map"][&fixture.tensors[0].name]=serde_json::json!("foreign.safetensors");
            fixture.files[1].1=serde_json::to_vec(&index).unwrap(); fixture.repin(1);
        } else {
            let name=if case==2 { semantic_weight(fixture.seed.as_ref().unwrap(),pllm_models::ModelOperator::OutputHead).unwrap().to_owned() } else {"zz_unused.weight".into()};
            let tensor=fixture.tensors.iter().find(|t|t.name==name).unwrap();
            let offset=fixture.data()+tensor.begin as usize;
            let bits=match case {0=>0x7f80u16,1=>0x7fc1,_=>0x4000};
            fixture.files[2].1[offset..offset+2].copy_from_slice(&bits.to_le_bytes()); fixture.repin(2);
        }
        assert!(fixture.collect(37).unwrap().finish().is_err());
    }
}
#[test]
fn scale_relationships_before_writer_no_bf16_to_fp8_conversion() {
    for case in 0..4 {
        let mut fixture=Fixture::new();
        let t=fixture.tensors.last_mut().unwrap();
        match case {
            0=>t.scale=Some("missing.weight_scale_inv".into()),
            1=>t.dtype="F8_E4M3".into(), // D31 may not silently adopt D32
            2=>{ t.dtype="F16".into(); },
            _=>{fixture.recipe="D32".into();}, // missing exact FP8 config
        }
        let before=WRITER_FACTORIES.with(|n|n.get());
        assert!(fixture.header_result().is_err()); assert_eq!(WRITER_FACTORIES.with(|n|n.get()),before);
    }
}
#[test]
fn raw_header_cannot_enter_legacy_collection_or_q18_import() {
    fn prepared_header_for_negative_test() -> SourceHeaderEntry {
        // Exercise the genuine intact preparation BEFORE its consuming split;
        // never reconstruct a Header from the shared physical/final owners.
        let mut collector=Fixture::new().into_collector().unwrap();
        let SourceCollector {payload,header}=&mut collector;
        payload.as_ref().unwrap().with_expected(|expected|header.prepare_raw_host(expected)).unwrap().unwrap();
        let SourceCollector {payload,header}=collector;drop(payload);header
    }
    assert!(prepared_header_for_negative_test().collect(0,0,0,|_,_| -> Result<(),Error> {panic!("raw header entered legacy factory")}).is_err());
    assert!(prepared_header_for_negative_test().into_compact_import().is_err());
}
#[test]
fn duplicate_counter_includes_escaped_and_nested_keys() {
    // The same member-count invariant is applied only AFTER the existing C9
    // parser validated syntax. These constants independently exercise its logic.
    for bytes in [br#"{"x":1,"x":2}"#.as_slice(),br#"{"x":[{"y":0,"\u0079":1}]}"#,br#"{"x":{"a":1},"x":0}"#] {
        let parsed:serde_json::Value=serde_json::from_slice(bytes).unwrap();
        assert!(source_members(bytes)>retained_members(&parsed));
    }
    let bytes=br#"{"x":"escaped\\\" colon: not a member","y":[{"z":3}]}"#;
    let parsed:serde_json::Value=serde_json::from_slice(bytes).unwrap();
    assert_eq!(source_members(bytes),retained_members(&parsed));
}

#[test]
fn pending_and_host_preparation_are_filesystem_free_and_fully_charged() {
    let fixture=Fixture::new();
    let directories=snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    let writers=WRITER_FACTORIES.with(|n|n.get());
    let pending=fixture.header();
    assert!(pending.preparation.companion.concrete_directory.is_none());
    let phase=pending.preparation.companion.phase_bytes;
    assert_eq!(pending.collection_charge.payload_bytes(),phase);
    assert!(std::ptr::eq(pending.preparation.companion.identity.budget(),pending.original.budget()));
    let host=TestHost(RawHost::prepare(pending).unwrap());
    {
        let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        assert_eq!(r.final_custody.collection_charge.payload_bytes(),phase);
        assert!(r.physical.writer.is_none()); assert!(r.physical.files.is_empty());
        assert_eq!(r.companion.concrete_directory.as_ref().unwrap().retention_for_tests(),(false,false,false));
    }
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),directories);
    assert_eq!(WRITER_FACTORIES.with(|n|n.get()),writers);
}

#[test]
fn pending_retire_and_external_drop_retain_until_explicit_release() {
    let fixture=Fixture::new();
    let directories=snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    let writers=WRITER_FACTORIES.with(|n|n.get());
    let host=RawHost::prepare(fixture.header()).unwrap();
    let header=Arc::downgrade(&host.root);
    let (directory,counter)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap())};
    let live=counter.budget().used_bytes();
    let root=Arc::downgrade(&host.root);
    assert!(host.release_final_charges().is_err());
    host.retire().unwrap(); host.retire().unwrap(); // successful retirement is idempotent
    drop(host);
    assert!(root.upgrade().is_some()); assert!(custody_live(&header));
    assert!(directory.upgrade().is_some()); assert_eq!(counter.budget().used_bytes(),live);
    // Recover only after dropping the sole external handle: no strong test root
    // may mask missing native retention. No real lease exists in this test.
    let host=RawHost {root:root.upgrade().unwrap()};
    host.retire().unwrap();
    assert_eq!(counter.budget().used_bytes(),live);
    host.release_final_charges().unwrap();
    assert!(!custody_live(&header)); assert!(directory.upgrade().is_none());
    assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes+observations::outer_cover(&host.root));
    assert!(host.release_final_charges().is_err()); assert!(host.retire().is_err());
    drop(host); assert!(root.upgrade().is_none());
    assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes);
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),directories);
    assert_eq!(WRITER_FACTORIES.with(|n|n.get()),writers);
}

#[test]
fn ingestion_before_start_and_external_drop_retain_until_explicit_release() {
    let directories=snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    let writers=WRITER_FACTORIES.with(|n|n.get());
    for finish in [false,true] {
        let host=RawHost::prepare(Fixture::new().header()).unwrap();
        let header=Arc::downgrade(&host.root);
        let (directory,counter)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
            (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap())};
        let live=counter.budget().used_bytes();
        let root=Arc::downgrade(&host.root);
        if finish { assert!(host.finish().is_err()); }
        else { assert!(host.append(0,0,b"x").is_err()); }
        assert!(host.append(0,0,b"x").is_err()); assert!(host.finish().is_err());
        assert!(host.release_final_charges().is_err());
        drop(host);
        assert!(root.upgrade().is_some()); assert!(custody_live(&header));
        assert!(directory.upgrade().is_some()); assert_eq!(counter.budget().used_bytes(),live);
        let host=RawHost {root:root.upgrade().unwrap()};
        host.retire().unwrap();
        assert!(custody_live(&header)); assert!(directory.upgrade().is_some());
        assert_eq!(counter.budget().used_bytes(),live);
        host.release_final_charges().unwrap();
        assert!(!custody_live(&header)); assert!(directory.upgrade().is_none());
        assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes+observations::outer_cover(&host.root));
        assert!(host.release_final_charges().is_err()); assert!(host.retire().is_err());
        drop(host); assert!(root.upgrade().is_none());
        assert_eq!(counter.budget().used_bytes(),OwnedBudget::resources().unwrap().initial_reserved_bytes);
    }
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),directories);
    assert_eq!(WRITER_FACTORIES.with(|n|n.get()),writers);
}

#[test]
fn incomplete_finish_latches_without_losing_completed_file_or_final_charges() {
    let fixture=Fixture::new(); let host=fixture.started();
    host.append_fixture_file(0).unwrap();
    let header=Arc::downgrade(&host.root);
    let (file,counter)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.physical.files[0].original.clone(),r.final_custody.root.try_clone().unwrap())};
    let live=counter.budget().used_bytes();
    assert!(host.finish().is_err());
    assert!(host.finish().is_err());
    assert!(host.append_fixture_file(1).is_err());
    assert!(file.upgrade().is_some()); assert!(custody_live(&header));
    assert_eq!(counter.budget().used_bytes(),live);
    host.retire().unwrap();
    assert!(file.upgrade().is_none()); assert!(custody_live(&header));
    assert_eq!(counter.budget().used_bytes(),live);
    host.release_final_charges().unwrap();
    assert!(!custody_live(&header)); assert!(counter.budget().used_bytes()<live);
}

#[test]
fn failed_hash_and_external_handle_drop_do_not_retire_rooted_host() {
    let fixture=Fixture::new();
    let host=RawHost::prepare(fixture.header()).unwrap();
    host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
    host.append_fixture_file(0).unwrap();
    let header=Arc::downgrade(&host.root);
    let (file,counter,path)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.physical.files[0].original.clone(),r.final_custody.root.try_clone().unwrap(),r.physical.location.path().to_path_buf())};
    let mut bad={let inspection=host.root.inspect_host().unwrap();inspection.parts().companion.fixture.as_ref().unwrap().files[1].1.clone()}; bad[0]^=1;
    let live=counter.budget().used_bytes();
    assert!(host.append(1,0,&bad).is_err()); // consuming core finish burns candidate
    assert_eq!((state(&host)[8],state(&host)[7]),(0,1));
    let factories=WRITER_FACTORIES.with(|n|n.get());
    assert!(host.append_fixture_file(1).is_err());
    assert!(host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).is_err());
    assert_eq!(WRITER_FACTORIES.with(|n|n.get()),factories);
    let root=Arc::downgrade(&host.root); drop(host);
    assert!(path.is_dir()); assert!(file.upgrade().is_some()); assert!(custody_live(&header));
    assert_eq!(counter.budget().used_bytes(),live);
    // Test-only recovery of the exact original root, NOT a production constructor.
    let host=RawHost {root:root.upgrade().unwrap()};
    host.retire().unwrap(); assert!(!path.exists());
    assert!(custody_live(&header)); assert_eq!(counter.budget().used_bytes(),live);
    host.release_final_charges().unwrap(); drop(host);
    assert!(root.upgrade().is_none()); assert!(!custody_live(&header));
}

#[test]
fn failed_start_is_sticky_and_keeps_pending_custody() {
    let fixture=Fixture::new(); let host=TestHost(RawHost::prepare(fixture.header()).unwrap());
    let actual=snapshot_directory::RawSnapshotDirectory::parent_device().unwrap();
    let factories=counts();
    assert!(host.start(actual^1).is_err());
    assert!(host.start(actual).is_err()); assert!(host.append(0,0,b"x").is_err());
    assert_eq!(counts(),factories);
    {let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        check_legacy_parts(r.physical,r.companion,r.final_custody).unwrap();assert!(r.physical.writer.is_none());}
    assert!(host.release_final_charges().is_err());
    host.retire().unwrap(); // no directory was created; explicit retirement still required
}

#[test]
fn failed_directory_retire_keeps_anchor_root_charges_and_refuses_retry() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let header=Arc::downgrade(&host.root);
    let (directory,counter,path)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap(),r.physical.location.path().to_path_buf())};
    let blocker=path.join("synthetic-leftover"); std::fs::write(&blocker,b"leftover").unwrap();
    let live=counter.budget().used_bytes();
    assert!(host.retire().is_err());
    assert_eq!(directory.upgrade().unwrap().retention_for_tests(),(true,true,true));
    assert_eq!((state(&host)[7],state(&host)[8]),(0,0));
    assert!(host.release_final_charges().is_err());
    std::fs::remove_file(blocker).unwrap(); // remove test blocker, NOT retry retirement
    assert!(host.retire().is_err());
    drop(host); // test helper also cannot retry or release this failed root
    assert!(path.is_dir()); assert!(custody_live(&header));
    assert_eq!(counter.budget().used_bytes(),live);
    assert_eq!(directory.upgrade().unwrap().retention_for_tests(),(true,true,true));
    // Intentional failure retention lasts through process lifetime. Neither a
    // TempDir destructor nor an invented receipt is used to clean/refund it.
}

#[test]
fn d32_full_finite_geometry_and_scale_header_two_reads_ten_bytes_per_element() {
    let fixture=Fixture::d32(); let pending=fixture.header();
    let premise=&pending.preparation.inventory;
    let head=pending.original.plan().prefill.operations.iter().find(|op|op.operator==pllm_models::ModelOperator::OutputHead).unwrap().attributes["weight"].as_str().unwrap();
    let head=premise.tensors.iter().find(|t|t.name==head).unwrap();
    let config_len=pending.preparation.companion.fixture.as_ref().unwrap().files[0].1.len();
    let ledger=PassLedger::quote(&premise.files,&premise.tensors,config_len,head.end-head.begin).unwrap();
    // Independently expand the unscaled pass census from actual scalar counts;
    // do not copy/rewrite the approved inventory to manufacture another premise.
    let shards=premise.files.len()-2;
    let elements=premise.tensors.iter().map(|tensor|tensor.elements().unwrap()).sum::<usize>();
    let bytes=premise.tensors.iter().map(|tensor|tensor.elements().unwrap()*tensor.width() as usize).sum::<usize>();
    let head_bytes=usize::try_from(head.end-head.begin).unwrap();
    let json_bytes=usize::try_from(premise.files[1].size).unwrap()+shards*JSON_BYTES;
    let head_chunks=head_bytes/FRAME+usize::from(head_bytes%FRAME!=0);
    let config_chunks=config_len/FRAME+usize::from(config_len%FRAME!=0);
    let without_reads=config_chunks+1+2*shards+premise.tensors.len()+elements+2+2*head_chunks;
    let without_read_bytes=config_len+json_bytes+8*shards+8*premise.tensors.len()+bytes+16+2*head_bytes;
    let without_decodes=2*elements;
    assert_eq!(ledger.reads-without_reads,2*16384);
    assert_eq!(ledger.read_bytes-without_read_bytes,10*16384);
    assert_eq!(ledger.decodes-without_decodes,3*16384);
    let host=TestHost(RawHost::prepare(pending).unwrap());
    host.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
    host.ingest_fixture(4096).unwrap(); host.finish().unwrap();
}

#[test]
fn d32_invalid_scale_or_nonfinite_unused_element_is_terminal() {
    for scale in [false,true] {
        let mut fixture=Fixture::d32();
        let name=if scale {"zz_unused.weight_scale_inv"} else {"zz_unused.weight"};
        let tensor=fixture.tensors.iter().find(|t|t.name==name).unwrap();
        let offset=fixture.data()+tensor.begin as usize;
        if scale { fixture.files[2].1[offset..offset+2].copy_from_slice(&0u16.to_le_bytes()); }
        else { fixture.files[2].1[offset]=0x7f; }
        fixture.repin(2);
        let host=fixture.collect(4096).unwrap();
        assert!(host.finish().is_err()); assert!(host.finish().is_err());
        assert_eq!(state(&host)[7],3);
    }
}

#[test]
fn unscaled_scan_reads_one_frame_at_a_time_and_checks_unused_tail() {
    for (dtype, width) in [("BF16", 2), ("F32", 4)] {
        // Positive and negative fixtures share the same complete inventory.
        for invalid in [None, Some(f32::INFINITY), Some(f32::MAX)] {
            let mut fixture = Fixture::new();
            let begin = fixture.tensors.last().unwrap().begin as usize;
            let end = begin + FRAME + width;
            let preceding_reads = fixture.tensors[..fixture.tensors.len() - 1]
                .iter()
                .map(|tensor| ((tensor.end - tensor.begin) as usize).div_ceil(FRAME))
                .sum::<usize>();
            fixture.reserve_edit(fixture.tensors.capacity(), end).unwrap();
            let unused = fixture.tensors.last_mut().unwrap();
            assert_eq!(unused.name, "zz_unused.weight");
            unused.dtype = dtype.into();
            unused.shape = vec![FRAME / width + 1];
            unused.end = end as u64;
            let data = fixture.data();
            let mut body = exact_vec(end).unwrap();
            body.extend_from_slice(&fixture.files[2].1[data..data + begin]);
            body.resize(end, 0);
            if let Some(value) = invalid {
                let bytes = value.to_bits().to_le_bytes();
                body[end - width..].copy_from_slice(&bytes[4 - width..]);
            }
            fixture.reemit(body).unwrap();
            let host = fixture.collect(4096).unwrap();
            UNSCALED_SCAN_READS.with(|reads| reads.set(0));
            let result = host.finish();
            assert_eq!(UNSCALED_SCAN_READS.with(|reads| reads.get()), preceding_reads + 2);
            if invalid.is_some() {
                assert!(matches!(result, Err(Error::Binding)));
                assert!(host.finish().is_err());
                assert!(host.claim_reader().is_err());
            } else {
                result.unwrap();
                drop(host.claim_reader().unwrap());
            }
            host.retire().unwrap();
            host.release_final_charges().unwrap();
        }
    }
}

// Stage 1 genuine raw-reader custody. Definitions only; not execution evidence.
fn lookup_index(host: &RawHost) -> usize {
    let inspection=host.root.inspect_host().unwrap();
    inspection.parts().final_custody.original.plan().prefill.operations.iter()
        .position(|op| op.operator == pllm_models::ModelOperator::TokenLookup).unwrap()
}

#[test]
fn reader_requires_seal_and_claims_once_without_ingestion_reclassification() {
    let fixture=Fixture::new(); let pending=TestHost(RawHost::prepare(fixture.header()).unwrap());
    assert!(pending.claim_reader().is_err());
    assert_eq!(state(&pending)[4],0);
    pending.start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap()).unwrap();
    pending.ingest_fixture(17).unwrap(); let host=pending; host.finish().unwrap();
    let reader=host.claim_reader().unwrap();
    assert!(host.claim_reader().is_err());
    assert_eq!(state(&host)[0],2);
    drop(reader);
    assert!(host.claim_reader().is_err()); // no reissue after last descendant
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn semantic_window_uses_original_operation_extent_and_pins_retirement() {
    let fixture=Fixture::new(); let host=fixture.collect(19).unwrap(); host.finish().unwrap();
    let operation=lookup_index(&host);
    let reader=host.claim_reader().unwrap();
    let tensor=reader.weight(RawGraph::Prefill,operation).unwrap();
    assert_eq!(tensor.shape(),[3,2]);
    let window=tensor.read(2,4).unwrap();
    assert_eq!(window.bytes(),[0x00,0x40,0x80,0x40]);
    let (file,counter)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.physical.files[2].original.clone(),r.final_custody.root.try_clone().unwrap())};
    let live=counter.budget().used_bytes();
    assert!(host.retire().is_err());
    assert_eq!(state(&host)[2],0);
    assert!(file.upgrade().is_some()); assert_eq!(counter.budget().used_bytes(),live);
    assert!(host.release_final_charges().is_err());
    drop(window); drop(tensor); // Rust borrow keeps reader alive through both
    assert!(host.retire().is_err());
    drop(reader);
    host.retire().unwrap(); assert!(file.upgrade().is_none());
    host.release_final_charges().unwrap();
}

#[test]
fn semantic_reader_survives_caller_drop_without_losing_retention_root() {
    let fixture=Fixture::new(); let host=fixture.collect(23).unwrap(); host.finish().unwrap();
    let operation=lookup_index(&host);
    let root=Arc::downgrade(&host.root);
    let reader=host.claim_reader().unwrap(); drop(host);
    let tensor=reader.weight(RawGraph::Prefill,operation).unwrap();
    assert_eq!(tensor.read(0,2).unwrap().bytes(),[0x80,0x3f]);
    let host=RawHost {root:root.upgrade().unwrap()};
    assert!(host.retire().is_err());
    drop(tensor); drop(reader); drop(host);
    // Reader Drop never performs cleanup or releases original host charges.
    let host=RawHost {root:root.upgrade().unwrap()};
    host.retire().unwrap(); host.release_final_charges().unwrap(); drop(host);
    assert!(root.upgrade().is_none());
}

#[test]
fn matching_bytes_and_labels_do_not_replace_original_backing_after_seal() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let operation=lookup_index(&host);
    let reader=host.claim_reader().unwrap();
    let tensor=reader.weight(RawGraph::Prefill,operation).unwrap();
    let other=Fixture::new().collect(19).unwrap();other.finish().unwrap();
    let fault=observations::swap_backing_files(&host.root,&other.root,2);
    assert!(tensor.read(0,2).is_err());
    assert!(tensor.read(0,2).is_err()); // late failure terminal, no partial window
    drop(fault);
}

#[test]
fn substituted_equal_header_and_foreign_operation_cannot_supply_semantics() {
    for header_swap in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let operation=lookup_index(&host);
        let reader=host.claim_reader().unwrap();
        if header_swap {
            let other=Fixture::new().collect(19).unwrap();other.finish().unwrap();
            let fault=observations::swap_originals(&host.root,&other.root);
            assert!(reader.weight(RawGraph::Prefill,operation).is_err());
            drop(fault);
        } else {
            assert!(reader.weight(RawGraph::Prefill,usize::MAX).is_err());
            assert!(reader.weight(RawGraph::Prefill,operation).is_err());
        }
    }
}

#[test]
fn window_rejects_empty_oversize_and_last_byte_overrun_without_publication() {
    for (offset,len) in [(0,0),(0,FRAME+1),(11,2),(u64::MAX,2)] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap();
        let tensor=reader.weight(RawGraph::Prefill,lookup_index(&host)).unwrap();
        assert!(tensor.read(offset,len).is_err());
        assert!(tensor.read(0,2).is_err());
    }
}

#[test]
fn reader_claim_exact_byte_boundary_precedes_factory_and_consumes_attempt() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let required=independent_reader_bytes()+size_of::<OwnedExternalCharge>();
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-required+usize::from(short)).unwrap();
        let before=READER_FACTORIES.with(|n|n.get());
        let result=host.claim_reader();
        assert_eq!(result.is_err(),short);
        assert_eq!(READER_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        assert!(host.claim_reader().is_err());
        if !short { assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES); }
        drop(result); drop(outside);
    }
}

#[test]
fn reader_claim_exact_work_boundary_shares_original_ledger_before_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let sibling=leave_reader_work(&host,1+READER_CLAIM_WORK,short);
        let before=READER_FACTORIES.with(|n|n.get());
        let result=host.claim_reader();
        assert_eq!(result.is_err(),short);
        assert_eq!(READER_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
        drop(result);
    }
}

#[test]
fn retained_windows_pay_overlap_and_wipe_before_scratch_refund() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap();
    let tensor=reader.weight(RawGraph::Prefill,lookup_index(&host)).unwrap();
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()};
    let baseline=counter.budget().used_bytes();
    let first=tensor.read(0,2).unwrap();
    let one=counter.budget().used_bytes();
    let second=tensor.read(2,2).unwrap();
    let both=counter.budget().used_bytes();
    assert_eq!(one-baseline,independent_window_bytes()+size_of::<OwnedExternalCharge>());
    assert_eq!(both-one,one-baseline);
    assert_eq!(first.bytes(),[0x80,0x3f]); assert_eq!(second.bytes(),[0,0x40]);
    WINDOW_DROP.with(|s|s.set(None));
    drop(second);
    assert_eq!(WINDOW_DROP.with(|s|s.get()),Some((true,both)));
    assert_eq!(counter.budget().used_bytes(),one);
    drop(first);
    assert_eq!(WINDOW_DROP.with(|s|s.get()),Some((true,one)));
    assert_eq!(counter.budget().used_bytes(),baseline);
}

#[test]
fn window_exact_byte_boundary_admits_old_new_overlap_before_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap();
        let tensor=reader.weight(RawGraph::Prefill,lookup_index(&host)).unwrap();
        let first=tensor.read(0,2).unwrap();
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let required=independent_window_bytes()+size_of::<OwnedExternalCharge>();
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-required+usize::from(short)).unwrap();
        let before=WINDOW_FACTORIES.with(|n|n.get());
        let result=tensor.read(2,2);
        assert_eq!(result.is_err(),short);
        assert_eq!(WINDOW_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        assert_eq!(first.bytes(),[0x80,0x3f]);
        if !short { assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES); }
        drop(result); drop(outside);
    }
}

#[test]
fn last_window_work_short_burns_same_ledger_and_publishes_no_window() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap();
        let tensor=reader.weight(RawGraph::Prefill,lookup_index(&host)).unwrap();
        let first=tensor.read(0,10).unwrap();
        let sibling=leave_reader_work(&host,1+RAW_WINDOW_WORK,short);
        let before=WINDOW_FACTORIES.with(|n|n.get());
        let last=tensor.read(10,2);
        assert_eq!(last.is_err(),short);
        assert_eq!(WINDOW_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        assert_eq!(first.bytes().len(),10);
        drop(last); // no logical work refund after a successful final window
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
    }
}

#[test]
fn busy_retire_does_not_start_cleanup_but_actual_cleanup_failure_stays_sticky() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap();
    let (directory,counter,path)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap(),r.physical.location.path().to_path_buf())};
    let blocker=path.join("stage-one-cleanup-blocker"); std::fs::write(&blocker,b"leftover").unwrap();
    let live=counter.budget().used_bytes();
    assert!(host.retire().is_err());
    assert_eq!(directory.upgrade().unwrap().retention_for_tests(),(true,true,false));
    assert_eq!(state(&host)[2],0);
    drop(reader);
    assert_eq!(counter.budget().used_bytes(),live); // reader controls remain rooted
    assert!(host.retire().is_err());
    assert_eq!(state(&host)[2],1);
    assert_eq!(directory.upgrade().unwrap().retention_for_tests(),(true,true,true));
    std::fs::remove_file(blocker).unwrap();
    assert!(host.retire().is_err()); assert!(host.release_final_charges().is_err());
    assert_eq!(counter.budget().used_bytes(),live);
}

// Stage 2 definitions: genuine sealed raw host -> original owned token request
// -> exact BF16 lookup. No fixture can construct the activation directly.
#[test]
fn genuine_lookup_owns_complete_ordered_immutable_tokens_and_all_rows() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let mut tokens=vec![2,0,1,2];
    let input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&tokens).unwrap();
    tokens.fill(u64::MAX); drop(tokens);
    let output=PrivateSourceInstance::new(input).token_lookup().unwrap();
    assert_eq!(output.shape(),[1,4,2]);
    assert_eq!(output.tokens_for_tests(),[2,0,1,2]);
    assert_eq!(output.words(),[0x3f00,0x3e80,0x3f80,0x4000,0x4080,0x4100,0x3f00,0x3e80]);
    output.check_source(&host).unwrap();
    assert!(host.claim_reader().is_err());
    assert!(host.retire().is_err());
    assert_eq!(state(&host)[2],0);
    drop(output);
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn equal_raw_bytes_labels_and_tokens_do_not_substitute_foreign_original_source() {
    let fixture=Fixture::new();
    let a=fixture.collect(17).unwrap(); a.finish().unwrap();
    let b=Fixture::new().collect(19).unwrap(); b.finish().unwrap();
    let make=|host:&RawHost| PrivateSourceInstance::new(host.claim_reader().unwrap()
        .admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap()).token_lookup().unwrap();
    let left=make(&a); let right=make(&b);
    assert_eq!(left.words(),right.words());
    assert_eq!(left.tokens_for_tests(),right.tokens_for_tests());
    left.check_source(&a).unwrap(); right.check_source(&b).unwrap();
    assert!(left.check_source(&b).is_err()); assert!(right.check_source(&a).is_err());
    // Neither request nor instance nor activation is Clone. No constructor takes
    // an existing activation/slice plus a replacement request, label or source.
    assert!(a.claim_reader().is_err()); assert!(b.claim_reader().is_err());
}

#[test]
fn lookup_output_survives_all_callers_drop_and_preserves_retirement_retry() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let root=Arc::downgrade(&host.root);
    let output=PrivateSourceInstance::new(host.claim_reader().unwrap()
        .admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap()).token_lookup().unwrap();
    drop(host);
    assert_eq!(output.words()[..2],[0x3f80,0x4000]);
    let host=RawHost {root:root.upgrade().unwrap()};
    assert!(host.retire().is_err()); assert!(host.release_final_charges().is_err());
    drop(output);
    host.retire().unwrap(); host.release_final_charges().unwrap(); drop(host);
    assert!(root.upgrade().is_none());
}

#[test]
fn original_prefill_and_decode_shapes_reject_flattening_and_out_of_domain_ids() {
    for tokens in [vec![],vec![0],vec![0,1,2],vec![0;8],vec![0,1,2,3],vec![0,1,2,u64::MAX]] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let before=raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get());
        assert!(host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&tokens).is_err());
        assert_eq!(raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get()),before);
        assert!(host.claim_reader().is_err());
        assert_eq!(state(&host)[3],0);
    }
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let output=PrivateSourceInstance::new(host.claim_reader().unwrap()
        .admit_tokens(RawGraph::Decode,&[1]).unwrap()).token_lookup().unwrap();
    assert_eq!(output.shape(),[1,1,2]); assert_eq!(output.words(),[0x4080,0x4100]);
}

#[test]
fn late_final_lookup_row_failure_wipes_partial_output_and_consumes_request() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap();
    let (_,work)=raw_clear_producer::lookup_quote_for_tests(&input);
    let sibling=leave_reader_work(&host,work,false); // EXACT final-fault work, no spare unit
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()};
    let live=counter.budget().used_bytes();
    raw_clear_producer::LOOKUP_DROP.with(|n|n.set(None));
    raw_clear_producer::FAIL_ROW.with(|n|n.set(Some(3)));
    let result=PrivateSourceInstance::new(input).token_lookup();
    raw_clear_producer::FAIL_ROW.with(|n|n.set(None));
    assert!(result.is_err());
    let (wiped,covered)=raw_clear_producer::LOOKUP_DROP.with(|n|n.get()).unwrap();
    assert!(wiped); assert!(covered>live);
    assert!(counter.budget().used_bytes()<live); // request/output gone, original host retained
    assert!(host.claim_reader().is_err());
    assert_eq!(state(&host)[3],0);
    pay_sibling(&host,&sibling,0).unwrap();
    assert!(pay_sibling(&host,&sibling,1).is_err());
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn lookup_rechecks_exact_original_backing_after_request_admission() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap();
    let other=Fixture::new().collect(19).unwrap();other.finish().unwrap();
    let fault=observations::swap_backing_files(&host.root,&other.root,2);
    let before=raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get());
    assert!(PrivateSourceInstance::new(input).token_lookup().is_err());
    assert_eq!(raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get()),before);
    drop(fault);
}

// Reservation quotes exclude entry prefixes. Ordinary reservation has only the
// primitive prefix; norm-spec/full norm also prepay their length-only inventory.
fn leave_primitive_work(host: &RawHost, work: u64, short: bool) -> OriginalSourcePlan {
    leave_reader_work(host,work.checked_add(24).unwrap(),short)
}
fn leave_norm_spec_work(host:&RawHost,work:u64,short:bool)->OriginalSourcePlan {
    let prefix=independent_norm_prefix(false);
    leave_reader_work(host,work.checked_add(prefix).unwrap(),short)
}
fn leave_full_norm_work(host:&RawHost,work:u64,short:bool)->OriginalSourcePlan {
    let prefix=independent_norm_prefix(true);
    leave_reader_work(host,work.checked_add(prefix).unwrap(),short)
}
fn independent_norm_prefix(full:bool)->u64 {
    // Old payment boundary is 2*BASE_BYTES+11. ScalarDirectDestinationV1
    // separately pays WQ=197+PQ; repeated operand reads are not priced by 2*SQ.
    // Full actual enums, no production bootstrap constants/query outputs.
    let query_work=[197,50usize.checked_mul(size_of::<usize>()).unwrap(),
        12usize.checked_mul(size_of::<bool>()).unwrap(),
        16usize.checked_mul(size_of::<Option<usize>>()).unwrap(),
        12usize.checked_mul(size_of::<pllm_core::puma::Error>()).unwrap(),
        12usize.checked_mul(size_of::<Result<PrimitiveQuote,pllm_core::puma::Error>>()).unwrap()]
        .into_iter().try_fold(0usize,usize::checked_add).unwrap();
    let norm=independent_norm_bootstrap_base_bytes().checked_mul(2).unwrap()
        .checked_add(11).unwrap().checked_add(query_work).unwrap().checked_add(24).unwrap();
    let bytes=if full {
        norm.checked_add(independent_execution_bootstrap_bytes().checked_mul(2).unwrap()).unwrap()
            .checked_add(8).unwrap()
    } else {norm};
    u64::try_from(bytes).unwrap()
}
pub(super) fn leave_reader_work(host: &RawHost, work: u64, short: bool) -> OriginalSourcePlan {
    let inspection=host.root.inspect_host().unwrap();
    let parts=inspection.parts();
    let custody=parts.final_custody;
    let limits=parts.companion.limits;
    let bootstrap=custody.original.lower_bootstrap_bytes(limits).unwrap();
    let sibling=custody.original.lower(custody.root.charge_external(bootstrap).unwrap(),
        custody.original.workload(),limits).unwrap();
    // lower() records the cumulative actual attempt.debit total, including ALL
    // earlier debits (explicit 7, claim/read/primitive/norm bootstraps and demand).
    // No work-bearing action occurs between this fresh snapshot and the filler:
    // post-snapshot debt is zero, not historical prepaid_work from an old plan.
    let post_snapshot_debt=0u64;
    let fill=limits.max_work.checked_sub(sibling.resources().prepaid_work).unwrap()
        .checked_sub(post_snapshot_debt).unwrap().checked_sub(work).unwrap()
        .checked_add(u64::from(short)).unwrap();
    custody.original.prepay_primitive_work(&custody.controller,fill).unwrap();
    sibling
}

fn host_used_bytes(host:&RawHost)->usize {
    crate::original_import::test_support::used_bytes(&host.root)
}
pub(super) fn pay_sibling(host:&RawHost,sibling:&OriginalSourcePlan,work:u64)->Result<(),original_source::Error> {
    crate::original_import::test_support::pay_original_sibling(&host.root,sibling,work)
}

#[test]
fn request_token_capacity_exact_and_one_byte_short_before_copy_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap();
        let (bytes,_)=raw_clear_producer::input_quote_for_tests(&host,RawGraph::Prefill,4);
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-bytes-size_of::<OwnedExternalCharge>()+usize::from(short)).unwrap();
        let before=raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get());
        let input=reader.admit_tokens(RawGraph::Prefill,&[0,1,2,0]);
        assert_eq!(input.is_err(),short);
        assert_eq!(raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        if !short { assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES); }
        assert!(host.claim_reader().is_err());
        drop(input); drop(outside);
    }
}

#[test]
fn request_work_exact_and_one_short_debit_original_ledger_before_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap();
        let (_,work)=raw_clear_producer::input_quote_for_tests(&host,RawGraph::Prefill,4);
        let sibling=leave_reader_work(&host,work,short);
        let before=raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get());
        let result=reader.admit_tokens(RawGraph::Prefill,&[0,1,2,0]);
        assert_eq!(result.is_err(),short);
        assert_eq!(raw_clear_producer::TOKEN_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        drop(result);
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
    }
}

#[test]
fn lookup_capacity_exact_and_one_byte_short_before_any_output_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap();
        let (bytes,_)=raw_clear_producer::lookup_quote_for_tests(&input);
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-bytes-size_of::<OwnedExternalCharge>()+usize::from(short)).unwrap();
        let before=raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get());
        let output=PrivateSourceInstance::new(input).token_lookup();
        assert_eq!(output.is_err(),short);
        assert_eq!(raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        if !short { assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES); }
        drop(output); drop(outside);
    }
}

#[test]
fn lookup_work_exact_and_one_short_prepay_all_rows_before_output_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap();
        let (_,work)=raw_clear_producer::lookup_quote_for_tests(&input);
        let sibling=leave_reader_work(&host,work,short);
        let before=raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get());
        let output=PrivateSourceInstance::new(input).token_lookup();
        assert_eq!(output.is_err(),short);
        assert_eq!(raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        drop(output);
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
    }
}

#[test]
fn forged_operation_or_equal_foreign_request_reader_cannot_publish_lookup() {
    for foreign in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let other=Fixture::new().collect(19).unwrap(); other.finish().unwrap();
        let mut input=host.claim_reader().unwrap().admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap();
        if foreign {
            raw_clear_producer::replace_reader_for_tests(&mut input,other.claim_reader().unwrap());
        } else {
            raw_clear_producer::replace_operation_for_tests(&mut input,usize::MAX);
        }
        let before=raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get());
        assert!(PrivateSourceInstance::new(input).token_lookup().is_err());
        assert_eq!(raw_clear_producer::LOOKUP_FACTORIES.with(|n|n.get()),before);
        assert!(host.claim_reader().is_err());
    }
}

#[test]
fn exact_bf16_lookup_preserves_signed_zero_subnormal_and_wipes_before_refund() {
    let mut fixture=Fixture::new();
    let start=fixture.data();
    // Repin BOTH original head and embedding in this synthetic source. Genuine
    // registration still checks complete inventory, finite/Q8 contract and tie.
    for tensor in &fixture.tensors {
        if tensor.name=="model.embed_tokens.weight" || tensor.name=="lm_head.weight" {
            let begin=start+tensor.begin as usize;
            fixture.files[2].1[begin..begin+4].copy_from_slice(&[0x00,0x80,0x01,0x00]);
        }
    }
    fixture.repin(2);
    let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()};
    let baseline=counter.budget().used_bytes();
    let output=PrivateSourceInstance::new(host.claim_reader().unwrap()
        .admit_tokens(RawGraph::Prefill,&[0,0,0,0]).unwrap()).token_lookup().unwrap();
    assert_eq!(output.words(),[0x8000,0x0001,0x8000,0x0001,0x8000,0x0001,0x8000,0x0001]);
    let live=counter.budget().used_bytes();
    raw_clear_producer::LOOKUP_DROP.with(|n|n.set(None));
    raw_clear_producer::TOKEN_DROP.with(|n|n.set(None));
    drop(output);
    assert_eq!(raw_clear_producer::LOOKUP_DROP.with(|n|n.get()),Some((true,live)));
    let (wiped,covered)=raw_clear_producer::TOKEN_DROP.with(|n|n.get()).unwrap();
    assert!(wiped); assert!(covered<live); assert!(covered>baseline);
    // Reader control charge, header and disk pins survive until explicit final release.
    assert!(counter.budget().used_bytes()>baseline);
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

// Native retirement reservation regressions. Definitions only, UNRUN.
#[test]
fn begin_retire_claim_first_busy_preserves_exact_custody_then_retries() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap();
    let tensor=reader.weight(RawGraph::Prefill,lookup_index(&host)).unwrap();
    let window=tensor.read(0,2).unwrap();
    let snapshot=|| {let inspection=host.root.inspect_host().unwrap();
        let directory=inspection.parts().companion.concrete_directory.as_ref().unwrap().retention_for_tests();
        drop(inspection);(state(&host),directory)};
    let before=snapshot();
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    assert!(before==snapshot());
    assert_eq!(window.bytes(),[0x80,0x3f]);
    drop(window); drop(tensor);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    drop(reader);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert!(host.release_final_charges().is_err());
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn begin_retire_reservation_first_blocks_claim_ingestion_reads_and_second_begin() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let (file,counter)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.physical.files[2].original.clone(),r.final_custody.root.try_clone().unwrap())};
    let covered=counter.budget().used_bytes();
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert!(host.claim_reader().is_err());
    assert!(host.start(0).is_err());
    assert!(host.append(0,0,&[1]).is_err());
    assert!(host.finish().is_err());
    assert!(host.begin_retire().is_err());
    assert!(host.release_final_charges().is_err());
    {
        let observed=state(&host);
        assert_eq!(observed[1],1); assert_eq!(observed[2],0);
        assert_eq!(observed[0],3); assert!(observations::reader_state_refused(&host.root));
        assert_eq!(observed[6],Arc::as_ptr(&host.root) as usize);
    }
    assert!(file.upgrade().is_some()); assert_eq!(counter.budget().used_bytes(),covered);
    host.retire().unwrap(); assert!(file.upgrade().is_none());
    assert_eq!(state(&host)[1],0);
    assert!(host.begin_retire().is_err());
    host.retire().unwrap(); // historical direct-native successful-retire idempotence
    host.release_final_charges().unwrap();
    assert!(host.begin_retire().is_err()); assert!(host.retire().is_err());
}

#[test]
fn begin_retire_pending_reservation_roots_caller_drop_until_explicit_release() {
    let fixture=Fixture::new(); let host=RawHost::prepare(fixture.header()).unwrap();
    let root=Arc::downgrade(&host.root);
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()};
    let covered=counter.budget().used_bytes();
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert!(host.start(0).is_err()); drop(host);
    let host=RawHost {root:root.upgrade().unwrap()};
    assert_eq!(counter.budget().used_bytes(),covered);
    assert!(host.release_final_charges().is_err());
    host.retire().unwrap(); assert_eq!(counter.budget().used_bytes(),covered);
    host.release_final_charges().unwrap(); drop(host);
    assert!(root.upgrade().is_none());
}

#[test]
fn begin_retire_bounded_claim_reservation_race_has_exactly_one_winner() {
    for _ in 0..8 {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let start=std::sync::Barrier::new(3);
        let completed=std::sync::Barrier::new(3);
        let (reader,readiness)=std::thread::scope(|scope| {
            let claiming=scope.spawn(|| {
                start.wait();
                let reader=host.claim_reader();
                completed.wait(); // keep successful reader live through both attempts
                reader
            });
            let retiring=scope.spawn(|| {
                start.wait();
                let readiness=host.begin_retire();
                completed.wait();
                readiness
            });
            start.wait(); completed.wait();
            (claiming.join().unwrap(),retiring.join().unwrap())
        });
        let readiness=readiness.unwrap();
        assert!(matches!((&reader,readiness),
            (Ok(_),RetirementReadiness::Busy)|(Err(_),RetirementReadiness::Ready)));
        drop(reader);
        if readiness==RetirementReadiness::Busy {
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        }
        assert!(host.claim_reader().is_err());
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn begin_retire_consumed_cleanup_failure_remains_sticky_and_rooted() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let (directory,counter,path)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        (r.companion.directory_identity.clone(),r.final_custody.root.try_clone().unwrap(),r.physical.location.path().to_path_buf())};
    let blocker=path.join("reserved-cleanup-blocker"); std::fs::write(&blocker,b"leftover").unwrap();
    let covered=counter.budget().used_bytes();
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert!(host.retire().is_err());
    {
        let observed=state(&host);
        assert_eq!(observed[1],0); assert_eq!(observed[2],1);
        assert_eq!(observed[6],Arc::as_ptr(&host.root) as usize);
    }
    assert_eq!(directory.upgrade().unwrap().retention_for_tests(),(true,true,true));
    std::fs::remove_file(blocker).unwrap();
    assert!(host.begin_retire().is_err()); assert!(host.retire().is_err());
    assert!(host.release_final_charges().is_err()); assert!(host.claim_reader().is_err());
    assert_eq!(counter.budget().used_bytes(),covered);
}

// OriginalReservation slice: genuine owners and original admission, UNRUN.
fn genuine_reservation_input(host: &RawHost) -> RawLookupActivation {
    PrivateSourceInstance::new(host.claim_reader().unwrap()
        .admit_tokens(RawGraph::Prefill,&[0,1,2,0]).unwrap()).token_lookup().unwrap()
}
fn consuming_original_reservation(output: RawLookupActivation, demand: PrimitiveQuote)
    -> Result<raw_clear_producer::OriginalReservation<RawLookupActivation>,Error> {
    // Returned owner has NO borrow into this local output or any local buffer.
    output.reserve_original(demand)
}

#[test]
fn original_reservation_returned_owner_retains_genuine_reader_and_all_tokens() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let root=Arc::downgrade(&host.root);
    let reserved=consuming_original_reservation(genuine_reservation_input(&host),
        PrimitiveQuote::checked(64,0).unwrap()).unwrap();
    drop(host);
    let host=RawHost {root:root.upgrade().unwrap()};
    assert_eq!(reserved.tokens_for_tests(),[0,1,2,0]);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    assert!(host.claim_reader().is_err());
    drop(reserved);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap(); drop(host);
    assert!(root.upgrade().is_none());
}

#[test]
fn original_reservation_exact_bytes_and_one_short_precede_destination_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let output=genuine_reservation_input(&host);
        let quote=raw_clear_producer::reservation_quote_for_tests(&output,raw_clear_producer::reserved_test_demand());
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-quote.resident_bytes-size_of::<OwnedExternalCharge>()+usize::from(short)).unwrap();
        let before=raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get());
        let result=raw_clear_producer::reserved_test_factory(output,false);
        assert_eq!(result.is_err(),short);
        assert_eq!(raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        if let Ok(owner)=&result {
            assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES);
            let (shape,words,capacity)=owner.retained_for_tests();
            assert_eq!(shape,[1,4,2]); assert_eq!(capacity,32);
            assert_eq!(words,[0x3f80,0x4000,0x4080,0x4100,0x3f00,0x3e80,0x3f80,0x4000]);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
        }
        drop(result); drop(outside);
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn original_reservation_exact_work_and_one_short_precede_destination_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let output=genuine_reservation_input(&host);
        let quote=raw_clear_producer::reservation_quote_for_tests(&output,raw_clear_producer::reserved_test_demand());
        let sibling=leave_primitive_work(&host,quote.work,short);
        let before=raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get());
        let result=raw_clear_producer::reserved_test_factory(output,false);
        assert_eq!(result.is_err(),short);
        assert_eq!(raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get()),before+usize::from(!short));
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
        drop(result);
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn original_reservation_and_real_sibling_phase_share_cumulative_original_meter() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let output=genuine_reservation_input(&host);
    let quote=raw_clear_producer::reservation_quote_for_tests(&output,raw_clear_producer::reserved_test_demand());
    let sibling=leave_primitive_work(&host,quote.work.checked_add(2).unwrap(),false);
    pay_sibling(&host,&sibling,1).unwrap();
    let result=raw_clear_producer::reserved_test_factory(output,false).unwrap();
    pay_sibling(&host,&sibling,1).unwrap();
    assert!(pay_sibling(&host,&sibling,1).is_err());
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    drop(result);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn original_reservation_late_factory_error_wipes_full_capacity_and_spends_exact_work() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let output=genuine_reservation_input(&host);
    let quote=raw_clear_producer::reservation_quote_for_tests(&output,raw_clear_producer::reserved_test_demand());
    let sibling=leave_primitive_work(&host,quote.work,false);
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()};
    let live=counter.budget().used_bytes();
    let before=raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get());
    raw_clear_producer::RESERVED_DROP.with(|n|n.set(None));
    assert!(raw_clear_producer::reserved_test_factory(output,true).is_err());
    assert_eq!(raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get()),before+1);
    let (wiped_freed_covered,covered)=raw_clear_producer::RESERVED_DROP.with(|n|n.get()).unwrap();
    assert!(wiped_freed_covered); assert!(covered>live);
    assert!(counter.budget().used_bytes()<live);
    pay_sibling(&host,&sibling,0).unwrap();
    assert!(pay_sibling(&host,&sibling,1).is_err());
    // Consumed producer was not returned and no source/request can replay it.
    assert!(host.claim_reader().is_err());
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn original_reservation_refuses_forged_key_and_valid_but_different_original_operation() {
    for case in 0..4 {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let output=genuine_reservation_input(&host);
        let (graph,operation,tensor)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
            let graph=if case==2 {RawGraph::Decode} else {RawGraph::Prefill};
            let plan=r.final_custody.original.plan();
            let operations=match graph {RawGraph::Prefill=>&plan.prefill.operations,RawGraph::Decode=>&plan.decode.operations};
            let kind=if case==3 {pllm_models::ModelOperator::Linear} else {pllm_models::ModelOperator::TokenLookup};
            let op=operations.iter().position(|op|op.operator==kind).unwrap();
            let name=original_weight(&r,graph,op).unwrap();
            let tensor=r.physical.inventory.tensors.iter().position(|t|t.name==name).unwrap();
            (graph,if case==0 {usize::MAX} else {op},if case==1 {usize::MAX} else {tensor})
        };
        let visits=raw_clear_producer::LOOKUP_SPEC_VISITS.with(|n|n.get());
        assert!(raw_clear_producer::reserve_forged_key_for_tests(output,PrimitiveQuote::checked(64,0).unwrap(),
            graph,operation,tensor).is_err());
        // Wrong graph (case 2) must fail BEFORE any concrete lookup_spec call,
        // irrespective of graph sizes. Valid same-graph Linear (case 3) reaches
        // the observer, then fails operation binding; proves observer is live.
        assert_eq!(raw_clear_producer::LOOKUP_SPEC_VISITS.with(|n|n.get())-visits,usize::from(case==3));
        assert!(host.claim_reader().is_err());
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn original_reservation_refuses_equal_content_foreign_root_header_and_backing() {
    for case in 0..3 {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let mut output=genuine_reservation_input(&host);
        let other=Fixture::new().collect(19).unwrap(); other.finish().unwrap();
        if case==0 {raw_clear_producer::replace_activation_reader_for_tests(&mut output,other.claim_reader().unwrap());}
        let owner_fault=if case==1 {Some(observations::swap_originals(&host.root,&other.root))} else {None};
        let backing_fault=if case==2 {Some(observations::swap_backing_files(&host.root,&other.root,2))} else {None};
        let before=raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get());
        assert!(raw_clear_producer::reserved_test_factory(output,false).is_err());
        assert_eq!(raw_clear_producer::RESERVED_FACTORIES.with(|n|n.get()),before);
        assert!(host.claim_reader().is_err());
        drop(backing_fault);drop(owner_fault);
    }
}

#[test]
fn original_reservation_demand_is_checked_not_independent_budget_or_authority() {
    assert!(PrimitiveQuote::checked(0,usize::MAX).is_err());
    assert!(PrimitiveQuote::checked(u64::MAX,0).unwrap().include(1,0).is_err());
    assert!(PrimitiveQuote::checked(0,MAX_PROGRAM_BYTES).unwrap().include(0,1).is_err());
    // No extraction/reattachment or second-reservation API exists. Exhaustion is
    // exercised with the real original sibling phase, not a fabricated replay.
}

// Norm SPEC/gamma only. Definitions UNRUN; no norm output/kernel is exercised.
fn genuine_norm_input(host: &RawHost, graph: RawGraph) -> RawLookupActivation {
    let tokens:&[u64]=match graph {RawGraph::Prefill=>&[0,1,2,0],RawGraph::Decode=>&[2]};
    PrivateSourceInstance::new(host.claim_reader().unwrap().admit_tokens(graph,tokens).unwrap()).token_lookup().unwrap()
}
fn norm_counts() -> (usize,usize) {
    (raw_clear_producer::NORM_READS.with(|n|n.get()),raw_clear_producer::NORM_FACTORIES.with(|n|n.get()))
}
fn corrupt_gamma_metadata_after_seal(host: &RawHost, case:usize)->observations::TensorFaultRestore<'_,LegacyCompanion> {
    let tensor={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        let ops=&r.final_custody.original.plan().prefill.operations;
        let lookup=ops.iter().find(|op|op.operator==pllm_models::ModelOperator::TokenLookup).unwrap();
        let norm=ops.iter().find(|op|op.operator==pllm_models::ModelOperator::RmsNorm && op.inputs==[lookup.id.clone()]).unwrap();
        let name=norm.attributes["weight"].as_str().unwrap();
        r.physical.inventory.tensors.iter().position(|t|t.name==name).unwrap()};
    let fault=match case {0=>observations::TensorFault::Rank,1=>observations::TensorFault::Dtype,
        2=>observations::TensorFault::Scale,3=>observations::TensorFault::ScaleIndex,
        4=>observations::TensorFault::Begin,5=>observations::TensorFault::End,6=>observations::TensorFault::Shape,
        _=>panic!("unknown closed gamma fault")};
    observations::fault_tensor_field(&host.root,tensor,fault)
}

#[test]
fn norm_spec_prefill_decode_original_custody() {
    for graph in [RawGraph::Prefill,RawGraph::Decode] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let norm=genuine_norm_input(&host,graph).admit_input_norm_spec().unwrap();
        let root=Arc::downgrade(&host.root); drop(host);
        let host=RawHost {root:root.upgrade().unwrap()};
        let (shape,epsilon,lookup,operation,tensor,offset,extent,gamma)=norm.snapshot_for_tests();
        assert_eq!(shape,match graph {RawGraph::Prefill=>[1,4,2],RawGraph::Decode=>[1,1,2]});
        assert_eq!(epsilon,0x358637bd); assert_eq!(offset,0); assert_eq!(extent[1]-extent[0],4);
        assert_eq!(gamma,[0x3f80,0x4000]);
        {let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
            let plan=r.final_custody.original.plan();
            let ops=match graph {RawGraph::Prefill=>&plan.prefill.operations,RawGraph::Decode=>&plan.decode.operations};
            assert_eq!(ops[operation].operator,pllm_models::ModelOperator::RmsNorm);
            assert_eq!(ops[operation].inputs,[ops[lookup].id.clone()]);
            assert_eq!(r.physical.inventory.tensors[tensor].name,ops[operation].attributes["weight"].as_str().unwrap());
        }
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
        assert!(host.claim_reader().is_err());
        drop(norm);
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap(); drop(host);
        assert!(root.upgrade().is_none());
    }
}

#[test]
fn norm_spec_exact_work_one_short_before_reads_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=genuine_norm_input(&host,RawGraph::Prefill);
        let quote=raw_clear_producer::norm_quote_for_tests(&input);
        let sibling=leave_norm_spec_work(&host,quote.work,short);
        let before=norm_counts(); let result=input.admit_input_norm_spec();
        assert_eq!(result.is_err(),short);
        if short { assert_eq!(norm_counts(),before); }
        else { assert_eq!(norm_counts(),(before.0+2,before.1+1)); }
        assert_eq!(pay_sibling(&host,&sibling,0).is_err(),short);
        if !short { assert!(pay_sibling(&host,&sibling,1).is_err()); }
        drop(result);
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn norm_spec_exact_bytes_one_short_before_reads_factory() {
    for short in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=genuine_norm_input(&host,RawGraph::Prefill);
        let quote=raw_clear_producer::norm_quote_for_tests(&input);
        let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
        let used=outside.budget().used_bytes();
        outside.resize_payload(MAX_PROGRAM_BYTES-used-quote.resident_bytes-size_of::<OwnedExternalCharge>()+usize::from(short)).unwrap();
        let before=norm_counts(); let result=input.admit_input_norm_spec();
        assert_eq!(result.is_err(),short);
        if short { assert_eq!(norm_counts(),before); }
        else { assert_eq!(outside.budget().used_bytes(),MAX_PROGRAM_BYTES); }
        drop(result); drop(outside);
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn norm_spec_exhausted_shared_work() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let input=genuine_norm_input(&host,RawGraph::Prefill);
    let quote=raw_clear_producer::norm_quote_for_tests(&input);
    let sibling=leave_norm_spec_work(&host,quote.work,false);
    pay_sibling(&host,&sibling,1).unwrap();
    let before=norm_counts(); assert!(input.admit_input_norm_spec().is_err());
    assert_eq!(norm_counts(),before);
    assert!(pay_sibling(&host,&sibling,0).is_err());
    assert!(host.claim_reader().is_err());
}

#[test]
fn norm_spec_epsilon_exact_decimal_component() {
    for epsilon in ["0.000001","1e-6","+1E-0006",".000001","1.e-6","000100e-8","0.0000010000"] {
        assert_eq!(raw_clear_producer::norm_epsilon_for_tests(epsilon).unwrap(),0x358637bd);
    }
    for epsilon in ["","-0.000001","0","-0","1e-5","1e-7","0.0000010000000000000001",
        "1e","1e+","1e--6","1.0.0e-6"," 1e-6","1e-6 ","NaN","inf","1e-99999","1/1000000"] {
        assert!(raw_clear_producer::norm_epsilon_for_tests(epsilon).is_err(),"{epsilon}");
    }
    assert!(raw_clear_producer::norm_epsilon_for_tests(&"0".repeat(NAME+1)).is_err());
    let epsilon=format!("1e-{}6","0".repeat(NAME-5));
    assert_eq!(epsilon.len(),NAME-1);
    assert!(raw_clear_producer::norm_epsilon_for_tests(&epsilon).is_ok());
}

#[test]
fn norm_spec_original_epsilon_equivalents_and_adjacent_rejection() {
    for (epsilon,accepted) in [("+1e-6",true),("0.000001000",true),("1e-5",false),("0.0000010000000000000001",false)] {
        // Independently provision varied ORIGINAL configuration/semantic metadata
        // before candidate ingest, not candidate-derived expected epsilon.
        let mut config:serde_json::Value=serde_json::from_slice(CONFIG).unwrap();
        config["rms_norm_eps"]=serde_json::Value::String(epsilon.into());
        let fixture=Fixture::from_config(&serde_json::to_vec(&config).unwrap());
        let host=fixture.collect(17).unwrap(); host.finish().unwrap();
        let input=genuine_norm_input(&host,RawGraph::Prefill); let before=norm_counts();
        let result=input.admit_input_norm_spec(); assert_eq!(result.is_ok(),accepted);
        if !accepted { assert_eq!(norm_counts(),before); }
        drop(result);
    }
}

#[test]
fn norm_spec_ambiguous_wrongedge_shape_component_only() {
    // OriginalSourcePlan is immutable; this selector-only test cannot mint a
    // capability or pretend a mutated graph is the genuine retained original.
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let (original,lookup)={let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        let ops=r.final_custody.original.plan().prefill.operations.clone();
        let lookup=ops.iter().position(|op|op.operator==pllm_models::ModelOperator::TokenLookup).unwrap(); (ops,lookup)
    };
    let norm=raw_clear_producer::norm_operation_for_tests(&original,lookup,[1,4,2]).unwrap();
    for case in 0..4 {
        let mut ops=original.clone();
        match case {0=>{ops.remove(norm);},1=>{ops.push(ops[norm].clone());},
            2=>ops[norm].inputs=vec!["not.original.lookup".into()],_=>ops[norm].output_shape[2]+=1}
        assert!(raw_clear_producer::norm_operation_for_tests(&ops,lookup,[1,4,2]).is_err());
    }
}

#[test]
fn norm_spec_weight_offset_component_only() {
    assert_eq!(raw_clear_producer::norm_offset_for_tests(Some(&serde_json::json!(0))).unwrap(),0);
    for offset in [serde_json::json!(1),serde_json::json!(-1),serde_json::json!(0.0),serde_json::json!("0"),serde_json::Value::Null] {
        assert!(raw_clear_producer::norm_offset_for_tests(Some(&offset)).is_err());
    }
    assert!(raw_clear_producer::norm_offset_for_tests(None).is_err());
}

#[test]
fn norm_spec_postseal_gamma_metadata_faults() {
    for case in 0..7 {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=genuine_norm_input(&host,RawGraph::Prefill);
        let fault=corrupt_gamma_metadata_after_seal(&host,case);
        let before=norm_counts(); assert!(input.admit_input_norm_spec().is_err());
        assert_eq!(norm_counts(),before); assert!(host.claim_reader().is_err());
        drop(fault);
    }
}

#[test]
fn norm_spec_foreign_root_header_equalcontent_backing() {
    for case in 0..3 {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let mut input=genuine_norm_input(&host,RawGraph::Prefill);
        let other=Fixture::new().collect(19).unwrap(); other.finish().unwrap();
        if case==0 {raw_clear_producer::replace_activation_reader_for_tests(&mut input,other.claim_reader().unwrap());}
        let owner_fault=if case==1 {Some(observations::swap_originals(&host.root,&other.root))} else {None};
        let backing_fault=if case==2 {Some(observations::swap_backing_files(&host.root,&other.root,2))} else {None};
        let before=norm_counts(); assert!(input.admit_input_norm_spec().is_err()); assert_eq!(norm_counts(),before);
        drop(backing_fault);drop(owner_fault);
    }
}

#[test]
fn norm_spec_nonfinite_and_late_read_fault_wipe_burn() {
    for nonfinite in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let input=genuine_norm_input(&host,RawGraph::Prefill);
        let quote=raw_clear_producer::norm_quote_for_tests(&input);
        let sibling=leave_norm_spec_work(&host,quote.work,false);
        let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()}; let live=counter.budget().used_bytes();
        raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.set(None));
        raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.set(None));
        // Both faults are injected AFTER genuine registration, lookup and actual
        // original gamma read. Nonfinite second word exercises partial gamma;
        // final-window I/O fault exercises nonzero scratch and empty full capacity.
        raw_clear_producer::NORM_FAIL_READ.with(|n|n.set(if nonfinite {None} else {Some(0)}));
        raw_clear_producer::NORM_NONFINITE_AT.with(|n|n.set(if nonfinite {Some(1)} else {None}));
        let result=input.admit_input_norm_spec();
        raw_clear_producer::NORM_FAIL_READ.with(|n|n.set(None));
        raw_clear_producer::NORM_NONFINITE_AT.with(|n|n.set(None));
        assert!(result.is_err());
        let (wiped,covered)=raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.get()).unwrap();
        let (scratch_wiped,scratch_covered)=raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.get()).unwrap();
        assert!(wiped && scratch_wiped); assert!(covered>live); assert_eq!(covered,scratch_covered);
        assert!(counter.budget().used_bytes()<live);
        pay_sibling(&host,&sibling,0).unwrap();
        assert!(pay_sibling(&host,&sibling,1).is_err());
        assert!(host.claim_reader().is_err());
        assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
        host.retire().unwrap(); host.release_final_charges().unwrap();
    }
}

#[test]
fn norm_spec_multiwindow_second_window_fault_wipes_burns() {
    // Provision geometry BEFORE candidate ingestion; only hidden_size differs.
    // Actual successful construction/ingestion/finish/lookup is REQUIRED below,
    // not a claim that this UNRUN definition passes existing 64MiB/work caps.
    let mut config:serde_json::Value=serde_json::from_slice(CONFIG).unwrap();
    config["hidden_size"]=serde_json::json!(2050);
    let fixture=Fixture::from_config(&serde_json::to_vec(&config).unwrap());
    let host=fixture.collect(FRAME).expect("wide original fixture must ingest under unchanged caps");
    host.finish().expect("wide original fixture must seal under unchanged caps");
    let input=genuine_norm_input(&host,RawGraph::Prefill);
    assert_eq!(FRAME,4096); assert_eq!(input.shape(),[1,4,2050]); assert_eq!(input.words().len(),8200);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    let quote=raw_clear_producer::norm_quote_for_tests(&input);
    let sibling=leave_norm_spec_work(&host,quote.work,false);
    let counter={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.try_clone().unwrap()}; let live=counter.budget().used_bytes();
    let before=norm_counts();
    raw_clear_producer::NORM_GAMMA_PREWIPE.with(|n|n.set(None));
    raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.set(None));
    raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.set(None));
    raw_clear_producer::NORM_READ_FAULT_FIRED.with(|n|n.set(None));
    // AFTER second SUCCESSFUL provider read, before decoding its final 4 bytes.
    // This is a late fault simulation, NOT coverage of a provider I/O error.
    raw_clear_producer::NORM_FAIL_READ.with(|n|n.set(Some(1)));
    let result=input.admit_input_norm_spec();
    raw_clear_producer::NORM_FAIL_READ.with(|n|n.set(None));
    assert!(result.is_err()); assert_eq!(norm_counts(),(before.0+3,before.1+1));
    assert_eq!(raw_clear_producer::NORM_READ_FAULT_FIRED.with(|n|n.get()),Some(1));
    assert_eq!(raw_clear_producer::NORM_GAMMA_PREWIPE.with(|n|n.get()),Some((2048,2050)));
    let (wiped_freed,covered)=raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.get()).unwrap();
    let (scratch_wiped,scratch_covered)=raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.get()).unwrap();
    assert!(wiped_freed && scratch_wiped); assert!(covered>live); assert_eq!(covered,scratch_covered);
    assert!(counter.budget().used_bytes()<live);
    assert!(host.claim_reader().is_err());
    // Shared meter evidence BEFORE Ready prevents any fresh admission.
    pay_sibling(&host,&sibling,0).unwrap();
    assert!(pay_sibling(&host,&sibling,1).is_err());
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap();
}

#[test]
fn norm_spec_byte_one_short_burns_original_work() {
    let fixture=Fixture::new(); let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let input=genuine_norm_input(&host,RawGraph::Prefill);
    let quote=raw_clear_producer::norm_quote_for_tests(&input);
    let sibling=leave_norm_spec_work(&host,quote.work,false);
    let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
    let used=outside.budget().used_bytes();
    outside.resize_payload(MAX_PROGRAM_BYTES-used-quote.resident_bytes-size_of::<OwnedExternalCharge>()+1).unwrap();
    let (old_lookup_payload,live)=input.lookup_charge_for_tests();
    assert!(old_lookup_payload>0); assert_eq!(live,outside.budget().used_bytes());
    let before=norm_counts(); let visits=raw_clear_producer::LOOKUP_SPEC_VISITS.with(|n|n.get());
    raw_clear_producer::ORIGINAL_REFUSAL.with(|n|n.set(None));
    raw_clear_producer::NORM_GAMMA_PREWIPE.with(|n|n.set(None));
    raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.set(None));
    raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.set(None));
    raw_clear_producer::LOOKUP_DROP.with(|n|n.set(None));
    assert!(input.admit_input_norm_spec().is_err());
    assert_eq!(norm_counts(),before);
    assert_eq!(raw_clear_producer::LOOKUP_SPEC_VISITS.with(|n|n.get()),visits);
    // Snapshot AT refusal, before consumed producer cleanup. Actual old charge,
    // not historical resources() or an invented sum, remains fully retained.
    assert_eq!(raw_clear_producer::ORIGINAL_REFUSAL.with(|n|n.get()),Some((8,8,old_lookup_payload,live)));
    assert_eq!(raw_clear_producer::LOOKUP_DROP.with(|n|n.get()),Some((true,live)));
    assert!(outside.budget().used_bytes()<live);
    assert!(raw_clear_producer::NORM_GAMMA_PREWIPE.with(|n|n.get()).is_none());
    assert!(raw_clear_producer::NORM_GAMMA_DROP.with(|n|n.get()).is_none());
    assert!(raw_clear_producer::NORM_SCRATCH_DROP.with(|n|n.get()).is_none());
    pay_sibling(&host,&sibling,0).unwrap();
    assert!(pay_sibling(&host,&sibling,1).is_err());
    assert!(host.claim_reader().is_err());
    drop(outside);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    host.retire().unwrap(); host.release_final_charges().unwrap();
    // Quote-derived boundary/debit test, NOT independent quote completeness proof.
}


// Bootstrap repair regressions: source definitions only, UNRUN. All arithmetic
// below is independent of production layout/quote helpers. size_of uses actual
// target layouts, not a hardcoded 64-bit host ABI. Original budget/ledger is
// created ONCE by Fixture::new BEFORE construction; fillers debit that same
// ledger irreversibly, never reset/reissue it or adopt a fresh counter.
fn independent_reader_bytes() -> usize {
    3*size_of::<RawReader>()+2*size_of::<Result<RawReader,Error>>()
        +2*observations::guard_layout::<LegacyCompanion>().0
        +size_of::<OwnedExternalCharge>()
}
fn independent_tensor_bytes() -> usize {
    3*size_of::<RawTensor<'_>>()+2*size_of::<Result<RawTensor<'_>,Error>>()
}
fn independent_window_bytes() -> usize {
    3*size_of::<RawWindow<'_,'_>>()+2*size_of::<Result<RawWindow<'_,'_>,Error>>()
        +observations::guard_layout::<LegacyCompanion>().0+8
        +2*size_of::<Arc<PublicFile>>()+4*size_of::<u64>()
        // Actual concrete layouts, independently inventoried multiplicities;
        // no production quote/helper as arithmetic oracle.
        +2*size_of::<LockedReadArgs<'_,'_,'_>>()
        +size_of::<Result<RawWindow<'_,'_>,Error>>()
}
fn independent_primitive_controls() -> usize {
    2*observations::guard_layout::<LegacyCompanion>().0
        +2*size_of::<OriginalOperationKey>()+3*size_of::<PrimitiveQuote>()
        +2*size_of::<OwnedExternalCharge>()+4*size_of::<Arc<PublicFile>>()
        +2*size_of::<Arc<RootedRawHost>>()+16*size_of::<u64>()
}
// Fully expanded target formulas, never the production quote as prediction.
fn independent_typed_io_controls() -> usize {
    use std::mem::size_of as s;
    use public_file::PublicReadError as E;
    use std::io::Error as I;
    let b=s::<&PublicFile>()+s::<u64>()+s::<&mut [u8]>();
    let k=s::<&std::fs::File>()+s::<&mut [u8]>()+s::<u64>();
    #[cfg(unix)]
    let platform=s::<Result<(),I>>();
    #[cfg(windows)]
    let platform=s::<Result<usize,I>>()+5*s::<usize>()+s::<std::ops::RangeFrom<usize>>()
        +2*s::<u64>()+2*s::<bool>();
    2*b+3*k+s::<usize>()+s::<Option<u64>>()+4*s::<u64>()+4*s::<bool>()
        +3*s::<Result<(),E>>()+s::<E>()+s::<I>()+platform
}
fn independent_raw_shared_io_controls() -> usize {
    use std::mem::size_of as s;
    use public_file::PublicReadError as E;
    use std::io::Error as I;
    // Extra legacy method call transfer/parameters, not typed method's own 2B.
    let b=s::<&PublicFile>()+s::<u64>()+s::<&mut [u8]>();
    independent_typed_io_controls()+2*b+6*s::<E>()+3*s::<I>()+s::<&I>()
        +8*s::<String>()+2*s::<Result<(),String>>()
}
fn independent_registration_reader_io_bootstrap_bytes() -> usize {
    // Entry lock/result + guards; all authority is borrowed, never reconstructed.
    let entry=observations::lock_result_layout::<LegacyCompanion>().0
        +size_of::<Result<LegacyReaderInspection<'_>,Error>>()
        +2*observations::guard_layout::<LegacyCompanion>().0
        +size_of::<&RawHost>()+size_of::<&RawReader>()+size_of::<&RawTensor<'_>>()
        +2*size_of::<&RawRegistration>()+size_of::<Result<&RawRegistration,Error>>()
        +size_of::<&RawPending>()+size_of::<&SourceHeaderEntry>()+size_of::<&OriginalSourcePlan>()
        +size_of::<&OwnedExternalCharge>();
    let quotation=size_of::<RawGraph>()+size_of::<OriginalOperationKey>()
        +size_of::<&OriginalOperationKey>()+size_of::<&pllm_models::DecoderPlan>()
        +size_of::<&TrustedRawPremise>()+size_of::<Result<&TrustedRawPremise,Error>>()
        +3*size_of::<PrimitiveQuote>()+2*size_of::<Result<PrimitiveQuote,Error>>()
        +3*size_of::<usize>()+4*size_of::<usize>()
        +size_of::<std::array::IntoIter<usize,4>>();
    let arithmetic=16*(size_of::<usize>()+size_of::<Option<usize>>()
        +size_of::<Result<usize,Error>>())
        +4*(size_of::<u64>()+size_of::<Option<u64>>()+size_of::<Result<u64,Error>>())
        +size_of::<Result<u64,std::num::TryFromIntError>>();
    let admission=2*size_of::<Result<(),Error>>()
        +2*(size_of::<OwnedExternalCharge>()+size_of::<Result<OwnedExternalCharge,Error>>());
    let returns=size_of::<Result<RawReader,Error>>()
        +size_of::<Result<RawTensor<'_>,Error>>()
        // Helper Err and wrapper Err outlive the released demand charge.
        +2*size_of::<Result<RawWindow<'_,'_>,Error>>();
    entry+quotation+arithmetic+admission+returns+independent_raw_shared_io_controls()
        +independent_norm_bootstrap_bytes()
}
fn independent_norm_bootstrap_bytes()->usize {
    // Four query operation slot classes plus the old-byte bridge:
    // SQ=13n+4b+4o+4e+4r. Initial registration already retains this inventory
    // through reader descendants; do not add another phase/demand allocation.
    let query_bytes=[13usize.checked_mul(size_of::<usize>()).unwrap(),
        4usize.checked_mul(size_of::<bool>()).unwrap(),
        4usize.checked_mul(size_of::<Option<usize>>()).unwrap(),
        4usize.checked_mul(size_of::<pllm_core::puma::Error>()).unwrap(),
        4usize.checked_mul(size_of::<Result<PrimitiveQuote,pllm_core::puma::Error>>()).unwrap()]
        .into_iter().try_fold(0usize,usize::checked_add).unwrap();
    independent_norm_bootstrap_base_bytes().checked_add(query_bytes).unwrap()
}
fn independent_norm_bootstrap_base_bytes()->usize {
    // Separate length-only norm-spec and execution entry inventories. Actual
    // component layouts; neither NORM_BOOTSTRAP_BYTES nor its execution aggregate
    // supplies an expected value. Registration retains these once, not per call.
    size_of::<&RawLookupActivation>()+size_of::<PrimitiveQuote>()+size_of::<Result<PrimitiveQuote,Error>>()
        +size_of::<LegacyReaderInspection<'_>>()+size_of::<Result<LegacyReaderInspection<'_>,Error>>()
        +size_of::<RawRegistration<'_>>()+size_of::<[usize;3]>()+size_of::<std::array::IntoIter<usize,3>>()
        +size_of::<[usize;9]>()+size_of::<std::array::IntoIter<usize,9>>()
        +size_of::<[usize;4]>()+size_of::<std::array::IntoIter<usize,4>>()
        +12*(size_of::<usize>()+size_of::<Option<usize>>()+size_of::<Result<usize,Error>>())
        +size_of::<Result<u64,std::num::TryFromIntError>>()+independent_execution_bootstrap_bytes()
}
fn independent_execution_bootstrap_bytes()->usize {
    [size_of::<[usize;3]>(),size_of::<PrimitiveQuote>(),size_of::<Result<PrimitiveQuote,Error>>(),
        size_of::<[usize;4]>(),size_of::<std::array::IntoIter<usize,4>>(),
        size_of::<[usize;5]>(),size_of::<std::array::IntoIter<usize,5>>(),
        10usize.checked_mul(size_of::<usize>()).unwrap(),
        10usize.checked_mul(size_of::<Option<usize>>()).unwrap(),
        10usize.checked_mul(size_of::<Result<usize,Error>>()).unwrap(),
        size_of::<Result<u64,std::num::TryFromIntError>>(),
        size_of::<Result<(),Error>>(),size_of::<pllm_models::source_work::SourceControlQuote>()]
        .into_iter().try_fold(0usize,usize::checked_add).unwrap()
}
fn independent_arc_bytes<T>() -> usize {
    let (layout,_)=std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize;2]>()
        .extend(std::alloc::Layout::new::<T>()).unwrap();
    layout.pad_to_align().size()
}
fn independent_phase_bytes(h: &SourceHeaderEntry, f: usize, t: usize) -> usize {
    let ops=h.original.plan().prefill.operations.len();
    let metadata=f*(size_of::<ExpectedFile>()+NAME)+t*(size_of::<ExpectedTensor>()+2*NAME);
    let shapes=ops*(source_registry::tree_entry_bytes::<(String,Vec<usize>)>().unwrap()
        +source_registry::tree_entry_bytes::<(String,usize)>().unwrap()+2*NAME+2*size_of::<usize>());
    let initial=h.collection_charge.payload_bytes()+independent_registration_reader_io_bootstrap_bytes()
        +size_of::<crate::original_import::InventoryItems>()+size_of::<[u8;32]>()
        +2*source_policy::CONFIG_BYTES+2*metadata+2*shapes+3*size_of::<TrustedRawPremise>()
        +size_of::<OwnedBudget>()+3*size_of::<HostRawExpectations<'_>>()
        +canonical::resources::<std::io::Sink>(16).unwrap().hash_workspace_bytes;
    let host_controls=2*(size_of::<LegacyPayload>()+observations::state_layout::<LegacyCompanion>().0
        +size_of::<RawHost>()+size_of::<RawPending>()
        +observations::guard_layout::<LegacyCompanion>().0
        +size_of::<Result<RetirementReadiness,Error>>())
        +independent_arc_bytes::<RootedRawHost>();
    let phase=initial+f*(size_of::<RawBacking>()+independent_arc_bytes::<PublicFile>()
        +public_file::backing_bytes().unwrap())+public_file::writer_creation_bytes().unwrap()
        +host_controls+public_file::MAX_CHUNK_BYTES+2*JSON_BYTES+json::bootstrap_bytes().unwrap()
        +2*FRAME+size_of::<SourceDecodeWorkspace>()+4*size_of::<Sha256>();
    #[cfg(feature="lifecycle-test-support")]
    let phase={
        use crate::replicated_decoder::source::Publisher;
        phase+3*std::alloc::Layout::new::<Publisher>().pad_to_align().size()
            +2*std::alloc::Layout::new::<Option<Publisher>>().pad_to_align().size()
            +2*size_of::<Result<Publisher,String>>()+4*size_of::<[usize;10]>()
            +2*size_of::<Result<[usize;10],Error>>()
            +3*(size_of::<(String,Vec<u8>)>()+NAME+JSON_BYTES)
            +3*size_of::<Vec<(String,Vec<u8>)>>()+3*size_of::<[u8;17]>()
            +2*size_of::<Result<([u8;17],usize),Error>>()
            +3*size_of::<(u64,[u8;32],usize)>()+2*size_of::<Result<(u64,[u8;32],usize),Error>>()
    };
    phase
}
fn repair_probes() -> [usize;7] { READER_PROBES.with(|n|n.get()) }
fn reset_repair_probes() { READER_PROBES.with(|n|n.set([0;7])); }
fn independent_primitive_work(host: &RawHost, demand: u64) -> u64 {
    {
        let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        let o=r.final_custody.original.plan().prefill.operations.len() as u64;
        let t=r.physical.inventory.tensors.len() as u64;
        let f=r.physical.files.len() as u64;
        demand+2*(o*(4*1024+64)+t*(1024+1)+64*f+1024)
            +independent_primitive_controls() as u64
    }
}
fn repair_key(host: &RawHost) -> OriginalOperationKey {
    {
        let inspection=host.root.inspect_host().unwrap();let r=inspection.parts();
        let operation=r.final_custody.original.plan().prefill.operations.iter()
            .position(|op|op.operator==pllm_models::ModelOperator::TokenLookup).unwrap();
        let name=r.final_custody.original.plan().prefill.operations[operation].attributes["weight"].as_str().unwrap();
        let tensor=r.physical.inventory.tensors.iter().position(|t|t.name==name).unwrap();
        OriginalOperationKey {graph:RawGraph::Prefill,operation,tensor}
    }
}

#[test]
fn raw_shared_typed_io_controls_are_initial_only_without_demand_surcharge() {
    assert_eq!(public_file::READ_UNFORMATTED_CONTROL_BYTES,independent_typed_io_controls());
    assert_eq!(RAW_SHARED_IO_CONTROL_BYTES,independent_raw_shared_io_controls());
    assert_eq!(REGISTRATION_READER_IO_BOOTSTRAP_BYTES,independent_registration_reader_io_bootstrap_bytes());
    // No shared I/O surcharge in claim/tensor/primitive/window demands. Their
    // original independently reconstructed exact/one-short tests remain intact.
    assert_eq!(reader_control_bytes().unwrap(),independent_reader_bytes());
    assert_eq!(TENSOR_CONTROL_BYTES,independent_tensor_bytes());
    assert_eq!(PRIMITIVE_CONTROL_BYTES,independent_primitive_controls());
    assert_eq!(raw_window_bytes().unwrap(),independent_window_bytes());
    assert_eq!(RAW_WINDOW_WORK,(8*4096+1024+256+4) as u64);
    assert_eq!((PRIMITIVE_BOOTSTRAP_WORK,WEIGHT_BOOTSTRAP_WORK,CLAIM_BOOTSTRAP_WORK,READ_BOOTSTRAP_WORK),(24,7,1,1));
    assert_eq!(READER_CLAIM_WORK,64);
}

#[test]
fn raw_bootstrap_const_layouts_and_retained_initial_inventory_are_independent() {
    // Actual cfg(test) layouts only: neither production-layout equality nor RSS.
    assert_eq!(size_of::<CompanionFieldsDropped>(),0);
    assert_eq!(std::mem::align_of::<CompanionFieldsDropped>(),1);
    assert_eq!(observations::root_layout::<LegacyCompanion>(),
        (size_of::<LegacyRoot>(),std::mem::align_of::<LegacyRoot>()));
    assert_eq!(size_of::<LegacyPayload>(),size_of::<crate::original_import::ImportPayload<LegacyCompanion>>());
    assert_eq!(size_of::<LegacyPreparation>(),size_of::<crate::original_import::ImportPreparation<LegacyCompanion>>());
    // All component paddings are rustc's actual layout, including companion,
    // physical owner and final custody. No enclosing equality inferred from ZST.
    let (retiring_size,retiring_alignment)=observations::retiring_layout::<LegacyCompanion>();
    let components=[std::alloc::Layout::new::<LegacyCompanion>(),
        std::alloc::Layout::new::<crate::original_import::ImportPhysical>(),
        std::alloc::Layout::new::<crate::original_import::RootFinalCustody>(),
        std::alloc::Layout::new::<LegacyPreparation>(),std::alloc::Layout::new::<LegacyPayload>(),
        std::alloc::Layout::new::<LegacyReaderInspection<'_>>(),
        std::alloc::Layout::from_size_align(retiring_size,retiring_alignment).unwrap()];
    for component in components {assert_eq!(component.size()%component.align(),0);}
    assert_eq!(reader_control_bytes().unwrap(),independent_reader_bytes());
    assert_eq!(TENSOR_CONTROL_BYTES,independent_tensor_bytes());
    assert_eq!(raw_window_bytes().unwrap(),independent_window_bytes());
    assert_eq!(PRIMITIVE_CONTROL_BYTES,independent_primitive_controls());
    assert_eq!(PRIMITIVE_CONTROL_WORK,independent_primitive_controls() as u64);
    assert_eq!(REGISTRATION_READER_IO_BOOTSTRAP_BYTES,independent_registration_reader_io_bootstrap_bytes());
    let mut owned=Fixture::new().into_collector().unwrap();
    let SourceCollector {payload,header}=&mut owned;
    let fixture=payload.as_ref().unwrap();
    let expected=independent_phase_bytes(header,fixture.files.len(),fixture.tensors.len());
    let premise=fixture.with_expected(|e|TrustedRawPremise::provision(header,e)).unwrap().unwrap();
    assert_eq!(premise.phase_bytes,expected);
    assert_eq!(header.collection_charge.payload_bytes(),expected);
    // This original charge survives freeze, reader failure and reader Drop;
    // existing Busy/custody/wipe regressions cover its eventual release ordering.
}

#[test]
fn raw_bootstrap_four_boundaries_distinguish_quote_from_original_demand() {
    // Paths: claim, weight, primitive, read. The constants here are independently
    // approved event prices, not values fetched from the implementation.
    for path in 0..4 {
        for boundary in 0..4 {
            let fixture=Fixture::new();
            let seed=fixture.seed.as_ref().unwrap();
            let counter=seed.root.try_clone().unwrap(); // identity before construction
            let host=fixture.collect(17).unwrap(); host.finish().unwrap();
            {let inspection=host.root.inspect_host().unwrap();
                assert!(std::ptr::eq(counter.budget(),inspection.parts().final_custody.original.budget()));}
            let key=repair_key(&host);
            let reader=if path==0 {None} else {Some(host.claim_reader().unwrap())};
            let tensor=if path==3 {Some(reader.as_ref().unwrap().weight(RawGraph::Prefill,key.operation).unwrap())} else {None};
            let b=[1,7,24,1][path];
            let w=match path {
                0=>64,
                1=>observations::tensor_count(&host.root) as u64*1025+128,
                2=>independent_primitive_work(&host,19),
                _=>8*4096+1024+256+4,
            };
            let remaining=[b-1,b,b+w-1,b+w][boundary];
            // U is the SAME original cumulative consumption after construction,
            // claim/tensor preparation and sibling lowering. No ledger reset.
            let sibling=leave_reader_work(&host,remaining,false);
            reset_repair_probes();
            let factories=(READER_FACTORIES.with(|n|n.get()),WINDOW_FACTORIES.with(|n|n.get()));
            let allocation_trap=RepairAllocationTrap::new();
            let success=match path {
                0=>host.claim_reader().is_ok(),
                1=>reader.as_ref().unwrap().weight(RawGraph::Prefill,key.operation).is_ok(),
                2=>admit_primitive(reader.as_ref().unwrap(),&key,PrimitiveQuote::checked(19,0).unwrap()).is_ok(),
                _=>tensor.as_ref().unwrap().read(0,2).is_ok(),
            };
            assert_eq!(success,boundary==3);
            drop(allocation_trap);
            let probes=repair_probes();
            assert_eq!(probes[5],0);
            if boundary==0 { assert_eq!(probes,[0;7]); }
            else {
                assert_eq!(probes[0],usize::from(path==2));
                assert_eq!(probes[1],usize::from(path==1));
                if boundary<3 { assert_eq!(&probes[2..],&[0;5]); }
            }
            if boundary<3 {
                assert_eq!(READER_FACTORIES.with(|n|n.get()),factories.0);
                assert_eq!(WINDOW_FACTORIES.with(|n|n.get()),factories.1);
                // Preexisting failure/claim cannot be reset or charged again.
                let before=repair_probes();
                if path==0 { assert!(host.claim_reader().is_err()); }
                else { assert!(reader.as_ref().unwrap().weight(RawGraph::Prefill,key.operation).is_err()); }
                assert_eq!(repair_probes(),before);
            }
            // Bj-1 burns at bootstrap; Bj and Bj+Wj-1 burn at demand.
            // Exact U+Bj+Wj succeeds and remains fully spent after Drop.
            assert_eq!(pay_sibling(&host,&sibling,0).is_err(),boundary<3);
            if boundary==3 { assert!(pay_sibling(&host,&sibling,1).is_err()); }
            drop(tensor); drop(reader);
        }
    }
}

#[test]
fn raw_bootstrap_second_success_is_cumulative_then_exhaustion_is_terminal() {
    for primitive in [false,true] {
        let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
        let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
        let work=if primitive {24+independent_primitive_work(&host,11)} else {1+8*4096+1024+256+4};
        let tensor=if primitive {None} else {Some(reader.weight(RawGraph::Prefill,key.operation).unwrap())};
        let sibling=leave_reader_work(&host,2*work,false);
        for _ in 0..2 {
            if primitive { drop(admit_primitive(&reader,&key,PrimitiveQuote::checked(11,0).unwrap()).unwrap()); }
            else { drop(tensor.as_ref().unwrap().read(0,2).unwrap()); }
        }
        // Zero query proves unburned at exact cumulative U+2*(B+W), after Drop.
        pay_sibling(&host,&sibling,0).unwrap();
        if primitive { assert!(admit_primitive(&reader,&key,PrimitiveQuote::checked(11,0).unwrap()).is_err()); }
        else { assert!(tensor.as_ref().unwrap().read(0,2).is_err()); }
        assert!(observations::reader_failed(&host.root));
        reset_repair_probes();
        assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
        assert_eq!(repair_probes(),[0;7]);
        assert!(pay_sibling(&host,&sibling,0).is_err());
    }
}

#[test]
fn raw_bootstrap_late_io_callsite_faults_keep_debit_latch_and_wipe_custody() {
    for primitive in [false,true] {
        for fault in 0..if primitive {1} else {2} {
            let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
            let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
            let tensor=if primitive {None} else {Some(reader.weight(RawGraph::Prefill,key.operation).unwrap())};
            let work=if primitive {24+independent_primitive_work(&host,17)} else {1+8*4096+1024+256+4};
            let sibling=leave_reader_work(&host,work,false);
            let (cover,used)=(observations::collection_cover(&host.root),observations::used_bytes(&host.root));
            reset_repair_probes(); WINDOW_DROP.with(|n|n.set(None));
            // Test-only faults AT actual I/O call sites, not success publication.
            READER_IO_FAULT.with(|n|n.set(Some(fault)));
            if primitive { assert!(admit_primitive(&reader,&key,PrimitiveQuote::checked(17,0).unwrap()).is_err()); }
            else {
                let result=tensor.as_ref().unwrap().read(0,2);
                assert!(result.is_err());
                // Actual helper -> wrapper error return: demand charge is gone,
                // yet full result forwarding remains covered by the ORIGINAL
                // retained bootstrap frame (two R slots), not released demand.
                assert_eq!(observations::used_bytes(&host.root),used);
                assert_eq!(observations::collection_cover(&host.root),cover);
                assert!(cover>=independent_registration_reader_io_bootstrap_bytes());
                drop(result);
                assert_eq!(observations::used_bytes(&host.root),used);
                assert_eq!(observations::collection_cover(&host.root),cover);
            }
            READER_IO_FAULT.with(|n|n.set(None));
            assert_eq!(repair_probes()[3],1);
            assert_eq!(repair_probes()[4],usize::from(fault==1));
            if fault==1 {
                let (wiped,covered)=WINDOW_DROP.with(|n|n.get()).unwrap();
                assert!(wiped); assert_eq!(covered,used+independent_window_bytes()+size_of::<OwnedExternalCharge>());
            } else { assert!(WINDOW_DROP.with(|n|n.get()).is_none()); }
            assert!(observations::reader_failed(&host.root));
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
            assert_eq!(observations::collection_cover(&host.root),cover);
            assert_eq!(observations::used_bytes(&host.root),used);
            pay_sibling(&host,&sibling,0).unwrap();
            reset_repair_probes(); assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
            assert_eq!(repair_probes(),[0;7]);
            drop(tensor); drop(reader);
            assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
            host.retire().unwrap();
            assert_eq!(observations::collection_cover(&host.root),cover);
            assert!(pay_sibling(&host,&sibling,1).is_err());
            host.release_final_charges().unwrap();
        }
    }
}

#[test]
fn raw_bootstrap_quote_failure_is_reader_local_and_does_not_abandon_source() {
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let sibling=leave_reader_work(&host,24+5,false);
    reset_repair_probes();
    assert!(admit_primitive(&reader,&key,PrimitiveQuote::checked(u64::MAX,0).unwrap()).is_err());
    assert_eq!(repair_probes(),[1,0,0,0,0,0,0]);
    assert!(observations::reader_failed(&host.root));
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    // Only bootstrap spent: full demand never admitted, source not abandoned.
    pay_sibling(&host,&sibling,5).unwrap();
    pay_sibling(&host,&sibling,0).unwrap();
    drop(reader);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
}


#[test]
fn raw_bootstrap_independent_exact_storage_all_paths_and_old_window_peak() {
    for path in 0..4 {
        for short in [false,true] {
            let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
            let key=repair_key(&host);
            let reader=if path==0 {None} else {Some(host.claim_reader().unwrap())};
            let tensor=if path==3 {Some(reader.as_ref().unwrap().weight(RawGraph::Prefill,key.operation).unwrap())} else {None};
            let old=if path==3 {Some(tensor.as_ref().unwrap().read(0,2).unwrap())} else {None};
            let work=match path {
                0=>1+64,
                1=>7+observations::tensor_count(&host.root) as u64*1025+128,
                2=>24+independent_primitive_work(&host,23),
                _=>1+8*4096+1024+256+4,
            };
            let sibling=leave_reader_work(&host,work,false);
            let bytes=match path {
                0=>independent_reader_bytes(),1=>independent_tensor_bytes(),
                2=>independent_primitive_controls()+37,_=>independent_window_bytes(),
            }+size_of::<OwnedExternalCharge>();
            let mut outside={let inspection=host.root.inspect_host().unwrap();inspection.parts().final_custody.root.charge_external(0).unwrap()};
            let before=outside.budget().used_bytes();
            outside.resize_payload(MAX_PROGRAM_BYTES-before-bytes+usize::from(short)).unwrap();
            let baseline=outside.budget().used_bytes();
            let counts=norm_counts(); reset_repair_probes();
            // Each result remains alive while checking the independently
            // reconstructed actual counter peak, not merely a quote return.
            macro_rules! check_peak {
                ($result:expr)=>{{
                    let result=$result;
                    assert_eq!(result.is_err(),short);
                    assert_eq!(outside.budget().used_bytes(),if short {baseline} else {MAX_PROGRAM_BYTES});
                    drop(result);
                }};
            }
            match path {
                0=>check_peak!(host.claim_reader()),
                1=>check_peak!(reader.as_ref().unwrap().weight(RawGraph::Prefill,key.operation)),
                2=>check_peak!(admit_primitive(reader.as_ref().unwrap(),&key,PrimitiveQuote::checked(23,37).unwrap())),
                _=>check_peak!(tensor.as_ref().unwrap().read(2,2)),
            }
            // Reader controls deliberately remain in reader_charge after
            // reader Drop; tensor/window/reservation charges are per-call.
            assert_eq!(outside.budget().used_bytes(),
                if path==0 && !short {MAX_PROGRAM_BYTES} else {baseline});
            if short {
                assert_eq!(norm_counts(),counts);
                assert_eq!(&repair_probes()[2..],&[0;5]);
            }
            if let Some(old)=old.as_ref() { assert_eq!(old.bytes(),[0x80,0x3f]); }
            // Storage refusal does not refund the successful B+W debits,
            // nor does it burn the source as an abandoned PrimitiveAttempt.
            pay_sibling(&host,&sibling,0).unwrap();
            assert!(pay_sibling(&host,&sibling,1).is_err());
            drop(outside); drop(old); drop(tensor); drop(reader);
        }
    }
}

#[test]
fn raw_bootstrap_weight_quote_failure_spends_only_bootstrap_and_latches() {
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let sibling=leave_reader_work(&host,7+3,false);
    // Preserve the actual mandatory inventory. Fail at the quotation boundary,
    // not an earlier custody check, under the real reader operation token.
    struct QuoteFault;
    impl Drop for QuoteFault {
        fn drop(&mut self) {WEIGHT_QUOTE_FAULT.with(|fault|fault.set(false));}
    }
    WEIGHT_QUOTE_FAULT.with(|fault|fault.set(true));
    let fault=QuoteFault;
    reset_repair_probes();
    assert!(matches!(reader.weight(RawGraph::Prefill,key.operation),Err(Error::Bounds)));
    drop(fault);
    assert_eq!(repair_probes(),[0,1,0,0,0,0,0]);
    assert!(crate::original_import::test_support::reader_failed(&host.root));
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0,1,0,0,0,0,0]);
    drop(reader);
    crate::original_import::test_support::pay_original_sibling(&host.root,&sibling,3).unwrap();
    crate::original_import::test_support::pay_original_sibling(&host.root,&sibling,0).unwrap();
    assert!(crate::original_import::test_support::pay_original_sibling(&host.root,&sibling,1).is_err());
}

#[test]
fn raw_bootstrap_controller_precondition_failure_is_not_a_ledger_burn() {
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let sibling=leave_reader_work(&host,9,false);
    let capacity_fault=observations::empty_controller(&host.root);
    reset_repair_probes();
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0;7]);
    assert!(observations::reader_failed(&host.root));
    drop(capacity_fault);
    // Restoring only test-corrupted storage cannot reset the failed reader.
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0;7]);
    pay_sibling(&host,&sibling,9).unwrap();
    pay_sibling(&host,&sibling,0).unwrap();
}


// Test-only allocation factory trap; restore even during assertion unwind.
struct RepairAllocationTrap;
impl RepairAllocationTrap {
    fn new() -> Self { READER_ALLOC_FAULT.with(|n|n.set(true)); Self }
}
impl Drop for RepairAllocationTrap {
    fn drop(&mut self) { READER_ALLOC_FAULT.with(|n|n.set(false)); }
}

#[test]
fn raw_bootstrap_weight_second_success_then_cumulative_exhaustion() {
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let work=7+observations::tensor_count(&host.root) as u64*1025+128;
    let sibling=leave_reader_work(&host,2*work,false);
    for _ in 0..2 { drop(reader.weight(RawGraph::Prefill,key.operation).unwrap()); }
    pay_sibling(&host,&sibling,0).unwrap();
    reset_repair_probes();
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0;7]); // bootstrap exhausted before quotation
    assert!(observations::reader_failed(&host.root));
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert_eq!(repair_probes(),[0;7]);
    drop(reader);
    assert!(pay_sibling(&host,&sibling,0).is_err());
}

#[test]
fn raw_bootstrap_poisoned_host_lock_never_debits_or_quotes() {
    let host=Fixture::new().collect(17).unwrap(); host.finish().unwrap();
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let sibling=leave_reader_work(&host,13,false);
    assert!(observations::poison_lock(&host.root));
    reset_repair_probes();
    assert!(reader.weight(RawGraph::Prefill,key.operation).is_err());
    assert!(admit_primitive(&reader,&key,PrimitiveQuote::checked(1,0).unwrap()).is_err());
    assert!(host.claim_reader().is_err());
    assert_eq!(repair_probes(),[0;7]);
    assert!(observations::lock_poisoned(&host.root));
    pay_sibling(&host,&sibling,13).unwrap();
    pay_sibling(&host,&sibling,0).unwrap();
}

#[test]
fn raw_bootstrap_registration_cover_survives_freeze_busy_retirement_and_reader_drop() {
    let fixture=Fixture::new();
    let counter=fixture.seed.as_ref().unwrap().root.try_clone().unwrap();
    let host=fixture.collect(17).unwrap(); host.finish().unwrap();
    let cover=observations::collection_cover(&host.root);
    assert!(cover>=independent_registration_reader_io_bootstrap_bytes());
    let reader=host.claim_reader().unwrap(); let key=repair_key(&host);
    let tensor=reader.weight(RawGraph::Prefill,key.operation).unwrap();
    let window=tensor.read(0,2).unwrap();
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    assert_eq!(observations::collection_cover(&host.root),cover);
    let root=Arc::downgrade(&host.root); drop(host);
    let host=RawHost {root:root.upgrade().unwrap()};
    assert_eq!(observations::collection_cover(&host.root),cover);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Busy);
    drop(window); drop(tensor); drop(reader);
    assert_eq!(host.begin_retire().unwrap(),RetirementReadiness::Ready);
    assert_eq!(observations::collection_cover(&host.root),cover);
    host.retire().unwrap();
    let covered=counter.budget().used_bytes();
    host.release_final_charges().unwrap();
    assert!(counter.budget().used_bytes()<covered);
    drop(host); assert!(root.upgrade().is_none());
}
