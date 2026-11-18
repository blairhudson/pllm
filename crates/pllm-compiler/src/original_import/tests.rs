use super::*;

#[test]
fn moved_tensor_extent_arithmetic_preserves_scalar_widths_and_overflow() {
    let mut tensor = ExpectedTensor {
        name: "weight".to_owned(), file: 2, dtype: raw::RawScalarType::Bf16Le,
        shape: [2, 3], rank: 2, begin: 0, end: 12, scale: None, scale_index: None,
    };
    assert_eq!(tensor.elements(), Ok(6));
    assert_eq!(tensor.width(), 2);
    tensor.dtype = raw::RawScalarType::F32Le;
    assert_eq!(tensor.width(), 4);
    tensor.dtype = raw::RawScalarType::E4m3Fn;
    assert_eq!(tensor.width(), 1);
    tensor.shape = [usize::MAX, 2];
    assert_eq!(tensor.elements(), Err(ImportError::Bounds));
}

// These independent physical-owner tests use the real JSON/original factory and
// real startup validator. The tiny operator record is not a Legacy execution
// premise: its single unused tensor deliberately does not cover the whole plan.
#[cfg(unix)]
mod custody {
    use super::*;
    use std::{os::unix::fs::MetadataExt,panic::{catch_unwind,AssertUnwindSafe}};
    const CONFIG:&[u8]=br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    struct Location(tempfile::TempDir);
    impl SnapshotDirectory for Location {
        fn path(&self)->&std::path::Path {self.0.path()}
        fn check_file(&self,file:pllm_core::public_file::FileBacking)->Result<(),String> {
            let metadata=std::fs::metadata(self.path()).map_err(|error|error.to_string())?;
            if !metadata.is_dir() || metadata.dev()!=file.device {return Err("foreign physical location".into());} Ok(())
        }
    }
    fn bounds()->PhysicalJsonBounds {
        PhysicalJsonBounds {limits:json::Limits {max_source_bytes:32768,max_nodes:512,max_depth:16,
            max_string_bytes:16384,max_number_bytes:64,max_number_work:1_000_000,max_work:100_000_000,
            max_payload_bytes:4<<20},max_program_bytes:pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES,
            max_window_bytes:32768}
    }
    fn original(root:&OwnedBudget)->OriginalSourcePlan {
        let source=root.charge_external(CONFIG.len()).unwrap().try_build(|_|Ok(CONFIG.to_vec())).unwrap();
        let source=json::quote(source,root.charge_external(json::bootstrap_bytes().unwrap()).unwrap(),bounds().limits)
            .unwrap().construct().unwrap();
        let limits=crate::original_source::Limits {
            expansion:pllm_models::DecoderExpansionBudget {max_layers:8,max_feature_width:128,max_attention_heads:8,
                max_vocabulary:128,max_tensor_elements:32768},
            factory:pllm_models::ConfigLowererLimits {max_operations_per_phase:256,max_string_bytes:1024,
                max_attribute_nodes:32768,max_retained_strings:1<<20,max_factory_bytes:64<<20},
            max_work:1_000_000_000_000,max_working_payload:128<<20,
        };
        let bootstrap=crate::original_source::bootstrap_bytes(&source,limits).unwrap();
        crate::original_source::quote(source,root.charge_external(bootstrap).unwrap(),
            pllm_models::DecoderWorkload {batch:1,max_input_tokens:4,max_new_tokens:2},limits).unwrap().construct().unwrap()
    }
    fn hex(bytes:&[u8])->String {bytes.iter().map(|byte|format!("{byte:02x}")).collect()}
    fn prepared()->(ImportPayload<Arc<Location>>,Vec<Vec<u8>>,OwnedBudget) {
        let root=OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
        let monitor=root.try_clone().unwrap();
        let original=original(&root);
        let controller=root.charge_external(OriginalSourcePlan::compiler_metadata_control_bytes().unwrap()).unwrap();
        let collection=root.charge_external(4<<20).unwrap();
        let index=br#"{"weight_map":{"unused":"physical.safetensors"}}"#.to_vec();
        let header=br#"{"unused":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut shard=(header.len() as u64).to_le_bytes().to_vec();shard.extend(header);shard.extend(1.0f32.to_le_bytes());
        let bytes=vec![CONFIG.to_vec(),index,shard];
        let names=["config.json","model.safetensors.index.json","physical.safetensors"];
        let files:Vec<_>=bytes.iter().zip(names).map(|(bytes,name)|serde_json::json!({
            "name":name,"size":bytes.len(),"sha256":hex(&Sha256::digest(bytes))})).collect();
        let record=serde_json::json!({"version":1,"approved_lock_digest":hex(&[2;32]),
            "config_sha256":hex(&Sha256::digest(CONFIG)),"semantic_digest":hex(&semantic_identity(original.plan()).unwrap()),
            "recipe":"D31","files":files,"tensors":[{"name":"unused","file":2,"dtype":"F32", "shape":[1],
                "begin":0,"end":4,"scale":null}]});
        let mut startup=LocalStartup::new().unwrap();startup.parse_into(&serde_json::to_vec(&record).unwrap()).unwrap();
        let inventory=startup.lock().unwrap().with_expected([2;32],|selected| {
            CheckedInventory::from_approved(&selected.ok_or_else(||"missing local selection".to_string())?,
                &original,&controller,&collection,&root,32768).map_err(|error|format!("{error:?}"))
        }).unwrap();
        let location=Arc::new(Location(tempfile::Builder::new().prefix("physical-owner-").tempdir().unwrap()));
        let canonical:Arc<dyn SnapshotDirectory>=Arc::clone(&location) as Arc<dyn SnapshotDirectory>;
        let files=reserve_files(&inventory).unwrap();
        let physical=ImportPhysical::assemble(inventory,files,canonical,bounds());
        (ImportPayload {physical,companion:location,final_custody:RootFinalCustody {original,
            collection_drop_probe:None,collection_charge:collection,collection_after_drop_probe:None,controller,root}},bytes,monitor)
    }
    fn collecting()->(Arc<ImportRoot<Arc<Location>>>,Vec<Vec<u8>>,OwnedBudget) {
        let (payload,bytes,monitor)=prepared();let root=ImportRoot::publish(payload);
        root.begin_start().unwrap().commit_started().unwrap();(root,bytes,monitor)
    }
    fn complete()->(Arc<ImportRoot<Arc<Location>>>,OwnedBudget) {
        let (root,bytes,monitor)=collecting();
        for (file,bytes) in bytes.iter().enumerate() {root.append(file,0,bytes).unwrap();}
        root.finish_physical().unwrap().commit_physical();(root,monitor)
    }
    fn retire(root:&Arc<ImportRoot<Arc<Location>>>) {
        assert!(root.begin_retire().unwrap());
        let RetirementAttempt::Active(mut inspection)=root.inspect_retirement().unwrap() else {panic!("already retired");};
        std::fs::remove_dir(inspection.companion().path()).unwrap();inspection.commit_retired();
        root.release_final_charges().unwrap();
    }
    #[test]
    fn incomplete_physical_finish_is_sticky_and_keeps_selected_lock_and_genuine_guards() {
        let (root,_,monitor)=collecting();let live=monitor.budget().used_bytes();
        assert!(matches!(root.finish_physical(),Err(ImportError::Binding)));
        assert!(matches!(root.finish_physical(),Err(ImportError::Retired)));
        let state=root.state.lock().unwrap();let payload=state.payload.as_ref().unwrap();
        assert_eq!(payload.physical.inventory.approved_lock(),[2;32]);
        assert!(payload.final_custody.controller.is_for(payload.final_custody.original.budget()));
        assert!(std::ptr::eq(monitor.budget(),payload.final_custody.original.budget()));
        assert_eq!(monitor.budget().used_bytes(),live);drop(state);retire(&root);
    }
    #[test]
    fn dropping_successful_physical_inspection_never_commits_ready() {
        let (root,bytes,_)=collecting();
        for (file,bytes) in bytes.iter().enumerate() {root.append(file,0,bytes).unwrap();}
        drop(root.finish_physical().unwrap());assert!(root.inspect_claim().is_err());retire(&root);
    }
    #[test]
    fn unacknowledged_operation_poison_survives_failed_begin_and_prevents_idle_views() {
        let (root,_)=complete();let reader=root.inspect_claim().unwrap().begin_admission().claim();
        let operation=reader.begin_operation().unwrap();assert!(reader.begin_operation().is_err());
        assert!(operation.inspect().is_ok());drop(operation);
        assert!(reader.inspect_idle().is_err());assert!(reader.begin_operation().is_err());
        assert!(root.state.lock().unwrap().reader_poison);drop(reader);retire(&root);
    }
    #[test]
    fn acknowledged_operation_clears_only_its_active_latch_and_reader_keeps_retirement_busy() {
        let (root,_)=complete();let reader=root.inspect_claim().unwrap().begin_admission().claim();
        let operation=reader.begin_operation().unwrap();let inspection=operation.inspect().unwrap();
        assert_eq!(inspection.parts().physical.inventory.approved_lock(),[2;32]);drop(inspection);
        operation.commit().unwrap();assert!(reader.inspect_idle().is_ok());assert!(!root.begin_retire().unwrap());
        drop(reader);retire(&root);
    }
    #[test]
    fn unwinding_operation_poison_persists_without_mutex_poison_or_early_payload_release() {
        let (root,monitor)=complete();let reader=root.inspect_claim().unwrap().begin_admission().claim();let live=monitor.budget().used_bytes();
        let result=catch_unwind(AssertUnwindSafe(|| {let _operation=reader.begin_operation().unwrap();panic!("operation unwind");}));
        assert!(result.is_err());assert!(!root.state.is_poisoned());assert!(reader.inspect_idle().is_err());
        assert_eq!(monitor.budget().used_bytes(),live);drop(reader);retire(&root);
    }
    #[test]
    fn independent_poison_cannot_be_cleared_by_successful_operation_commit() {
        let (root,_)=complete();let reader=root.inspect_claim().unwrap().begin_admission().claim();let operation=reader.begin_operation().unwrap();
        root.state.lock().unwrap().reader_poison=true;
        assert!(operation.commit().is_err());let state=root.state.lock().unwrap();
        assert!(state.reader_poison);assert!(!state.reader_active);drop(state);drop(reader);retire(&root);
    }
}
