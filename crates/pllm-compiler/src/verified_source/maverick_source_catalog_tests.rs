use super::super::raw_fixture::Fixture;
use super::*;

struct Host(RawHost);

impl Drop for Host {
    fn drop(&mut self) {
        if self.0.retire().is_ok() {
            self.0.release_final_charges().unwrap();
        }
    }
}

fn sealed() -> (Host, Vec<usize>) {
    // Qwen3 lowers to bias-free projections. Qwen2 has Q/K/V biases even
    // when the fixture config sets attention_bias to false.
    let config = br#"{
        "model_type":"qwen3","hidden_size":256,"intermediate_size":128,
        "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":128,"vocab_size":256,"max_position_embeddings":16,
        "rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":true,
        "attention_bias":false,"rope_theta":10000.0,"attention_dropout":0.0,
        "use_cache":true,"use_sliding_window":false,"max_window_layers":1,
        "layer_types":["full_attention"]
    }"#;
    seal(config)
}

fn seal(config: &[u8]) -> (Host, Vec<usize>) {
    let mut fixture = Fixture::from_config(config);
    let mut experiment: serde_json::Value = serde_json::from_slice(fixture.experiment).unwrap();
    experiment["budget"]["max_input_tokens"] = 8.into();
    let experiment = serde_json::to_vec(&experiment).unwrap();
    let header =
        SourceHeaderEntry::begin_raw_entry(&experiment, config, 8, 2, [1; 32], [2; 32], [3; 32])
            .unwrap();
    fixture.semantic = semantic_identity(header.original.plan()).unwrap();
    let ordinals = header
        .original
        .plan()
        .prefill
        .operations
        .iter()
        .enumerate()
        .filter_map(|(index, op)| {
            matches!(
                op.operator,
                ModelOperator::Linear | ModelOperator::OutputHead
            )
            .then_some(index)
        })
        .collect();
    let pending = fixture
        .with_expected(|expected| header.into_raw_host(expected))
        .unwrap()
        .unwrap();
    let host = Host(RawHost::prepare(pending).unwrap());
    host.0
        .start(snapshot_directory::RawSnapshotDirectory::parent_device().unwrap())
        .unwrap();
    for (index, (_, bytes)) in fixture.files.iter().enumerate() {
        for (chunk, bytes) in bytes.chunks(public_file::MAX_CHUNK_BYTES).enumerate() {
            host.0
                .append(index, (chunk * public_file::MAX_CHUNK_BYTES) as u64, bytes)
                .unwrap();
        }
    }
    host.0.finish().unwrap();
    (host, ordinals)
}

#[test]
fn sealed_catalog_refuses_a_biased_original() {
    let mut config: serde_json::Value =
        serde_json::from_slice(super::super::raw_fixture::CONFIG).unwrap();
    config["hidden_size"] = 256.into();
    config["intermediate_size"] = 128.into();
    config["vocab_size"] = 256.into();
    let (host, ordinals) = seal(&serde_json::to_vec(&config).unwrap());
    let reader = host.0.claim_reader().unwrap();
    assert!(matches!(usage(&reader, ordinals[0]), Err(Error::Binding)));
    assert!(matches!(
        join(&reader, [2; 32], &ordinals),
        Err(JoinError::Source(Error::Binding))
    ));
}

#[test]
fn sealed_catalog_refuses_omission_reorder_and_wrong_pin_then_binds_all_originals() {
    let (host, ordinals) = sealed();
    assert_eq!(ordinals.len(), 8);
    let reader = host.0.claim_reader().unwrap();
    let before = host
        .0
        .root
        .inspect_host()
        .unwrap()
        .parts()
        .final_custody
        .root
        .budget()
        .used_bytes();
    let mut reordered = ordinals.clone();
    reordered.swap(0, 1);
    for (pin, proposal) in [
        ([2; 32], &ordinals[..7]),
        ([2; 32], reordered.as_slice()),
        ([3; 32], ordinals.as_slice()),
    ] {
        assert!(matches!(
            join(&reader, pin, proposal),
            Err(JoinError::Source(Error::Binding))
        ));
        assert_eq!(
            host.0
                .root
                .inspect_host()
                .unwrap()
                .parts()
                .final_custody
                .root
                .budget()
                .used_bytes(),
            before
        );
    }
    let catalog = join(&reader, [2; 32], &ordinals).unwrap();
    assert_eq!(catalog.summary().originals, 8);
    assert_eq!(catalog.summary().unpartitioned_claims, 57);
    assert!(catalog.matrices[..7]
        .iter()
        .all(|matrix| matrix.usage == Use::EightPositions));
    assert_eq!(catalog.matrices[7].usage, Use::FinalPosition);
}

#[test]
fn sealed_generated_layer_catalog_has_no_native_publication_geometry() {
    use pllm_core::maverick_batch::{
        AllocationPlan, Error as CapsuleError, ALLOCATION_CEILING, BATCH_SIZE,
    };

    let (host, ordinals) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let catalog = join(&reader, [2; 32], &ordinals).unwrap();
    let (head, layer) = catalog.matrices.split_last().unwrap();
    assert_eq!(head.usage, Use::FinalPosition);
    assert_eq!(layer.len(), 7);
    for (original, shape) in layer.iter().zip([
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 256),
        (128, 256),
        (128, 256),
        (256, 128),
    ]) {
        assert_eq!(original.usage, Use::EightPositions);
        assert_eq!((original.rows, original.columns), shape);
        assert_eq!(
            AllocationPlan::for_shape(
                shape.0 as usize,
                shape.1 as usize,
                BATCH_SIZE,
                ALLOCATION_CEILING,
            )
            .err(),
            Some(CapsuleError::Shape)
        );
    }
}

#[test]
fn exact_original_work_publishes_all_one_short_releases_staging() {
    for short in [false, true] {
        let (host, ordinals) = sealed();
        let reader = host.0.claim_reader().unwrap();
        let inspection = host.0.root.inspect_host().unwrap();
        let parts = inspection.parts();
        let original = &parts.final_custody.original;
        let limits = parts.companion.limits;
        let root = &parts.final_custody.root;
        let tensors = parts.physical.inventory.tensors.len() as u64;
        let (_, body_work) = demand(original.plan().prefill.operations.len()).unwrap();
        let weight_work = 7 + tensors * 1025 + 128;
        let required = ENTRY_WORK + body_work + ordinals.len() as u64 * weight_work;
        let bootstrap = original.lower_bootstrap_bytes(limits).unwrap();
        let sibling = original
            .lower(
                root.charge_external(bootstrap).unwrap(),
                original.workload(),
                limits,
            )
            .unwrap();
        let fill = limits.max_work - sibling.resources().prepaid_work - required + u64::from(short);
        original
            .prepay_primitive_work(&parts.final_custody.controller, fill)
            .unwrap();
        let before = root.budget().used_bytes();
        drop(inspection);

        let result = join(&reader, [2; 32], &ordinals);
        if short {
            assert!(matches!(result, Err(JoinError::Source(Error::Bounds))));
        } else {
            assert_eq!(result.unwrap().summary().originals, 8);
        }
        assert_eq!(
            host.0
                .root
                .inspect_host()
                .unwrap()
                .parts()
                .final_custody
                .root
                .budget()
                .used_bytes(),
            before
        );
    }
}

#[test]
fn equal_pins_do_not_substitute_readers_and_tied_weight_keeps_operation_identity() {
    let (host, ordinals) = sealed();
    let (other, _) = sealed();
    let reader = host.0.claim_reader().unwrap();
    let foreign = other.0.claim_reader().unwrap();
    let head = reader.weight(RawGraph::Prefill, ordinals[7]).unwrap();
    assert!(matches!(
        bind_tensor(&foreign, &head, [1; 32], Use::FinalPosition),
        Err(Error::Binding)
    ));

    let lookup = {
        let inspection = reader.inspect_idle().unwrap();
        inspection
            .parts()
            .final_custody
            .original
            .plan()
            .prefill
            .operations
            .iter()
            .position(|op| op.operator == ModelOperator::TokenLookup)
            .unwrap()
    };
    let embedding = reader.weight(RawGraph::Prefill, lookup).unwrap();
    assert_eq!(head.tensor, embedding.tensor);
    assert_ne!(
        operation_digest([1; 32], head.operation),
        operation_digest([1; 32], embedding.operation)
    );
    assert!(matches!(
        bind_tensor(&reader, &embedding, [1; 32], Use::FinalPosition),
        Err(Error::Binding)
    ));
}

#[test]
fn wrong_scale_with_identical_shape_and_extent_refuses() {
    let dtype = raw::RawScalarType::Bf16Le;
    let mut scale = ExpectedTensor {
        name: "decoy".into(),
        file: 2,
        dtype,
        shape: [2, 1],
        rank: 2,
        begin: 0,
        end: 4,
        scale: None,
        scale_index: None,
    };
    let weight = ExpectedTensor {
        name: "weight".into(),
        file: 2,
        dtype: raw::RawScalarType::E4m3Fn,
        shape: [256, 128],
        rank: 2,
        begin: 4,
        end: 32772,
        scale: Some("approved".into()),
        scale_index: Some(0),
    };
    assert!(matches!(check_scale(&weight, &scale), Err(Error::Binding)));
    scale.name = "approved".into();
    check_scale(&weight, &scale).unwrap();
}
