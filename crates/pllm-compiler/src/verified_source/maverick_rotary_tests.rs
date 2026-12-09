use super::super::super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::super::super::tests::{
    accepted_norm, identity_codes, seal_distinct_norm_fixture, used, ACCEPTED_TOKENS,
};
use super::super::tests::check_singleton_o;
use super::*;
use serde_json::json;

#[test]
fn sealed_rotary_matches_independent_bits_and_withholds_output_on_final_pair_faults() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let o = catalog.fp8_projection(ordinals[3]).unwrap();
    let origins = sources.each_ref().map(|source| source.tile_pin(0, 0));
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let spec = RotarySpec::generated_prefill();
    let admit = |spec| RotaryRequest::admit(sources.each_ref(), origins, pins, codes, &norm, spec);
    let baseline = used(&host.0);

    let mut swapped_positions = spec;
    swapped_positions.positions.swap(1, 2);
    for invalid in [
        swapped_positions,
        RotarySpec {
            positions: ACCEPTED_TOKENS,
            ..spec
        },
        RotarySpec {
            layout: "batch_sequence_heads_feature",
            ..spec
        },
        RotarySpec {
            numeric_profile: SEMANTIC_PROFILE,
            ..spec
        },
        RotarySpec {
            table_pin: [0; 32],
            ..spec
        },
    ] {
        assert!(matches!(
            admit(invalid),
            Err(PairError::Source(Error::Binding))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    let mut substituted_table = COEFFICIENTS;
    substituted_table[7][1][63] ^= 1;
    assert!(matches!(
        check_table(spec, &substituted_table),
        Err(Error::Binding)
    ));

    let (foreign, foreign_ordinals) = seal_distinct_norm_fixture(true);
    let foreign_norm = accepted_norm(&foreign);
    let foreign_catalog =
        join_layer(foreign_norm.reader(), [2; 32], 0, &foreign_ordinals[..7]).unwrap();
    let foreign_k = foreign_catalog.fp8_projection(foreign_ordinals[1]).unwrap();
    assert_eq!(origins[1], foreign_k.tile_pin(0, 0));
    let [q, _, v] = sources.each_ref();
    assert!(matches!(
        RotaryRequest::admit([q, &foreign_k, v], origins, pins, codes, &norm, spec),
        Err(PairError::Source(Error::Binding))
    ));

    let blocker = {
        let inspection = norm.reader().inspect_idle().unwrap();
        let parts = inspection.parts();
        let pad =
            MAX_PROGRAM_BYTES + 1 - baseline - SCRATCH_BYTES - 2 * size_of::<OwnedExternalCharge>();
        parts.final_custody.root.charge_external(pad).unwrap()
    };
    assert!(matches!(admit(spec), Err(PairError::Source(Error::Bounds))));
    drop(blocker);
    assert_eq!(used(&host.0), baseline);

    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        let mut request = admit(spec).unwrap();
        assert_eq!(request.prefix.horizon.limit, 128);
        request.prefix.final_fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert_eq!(used(&host.0), baseline);
    }

    let request = admit(spec).unwrap();
    let prefix_charge = request.prefix.charge.charged_bytes();
    assert_eq!(
        used(&host.0),
        baseline + prefix_charge + SCRATCH_BYTES + size_of::<OwnedExternalCharge>(),
    );
    let output = request.run().unwrap();
    assert_eq!(
        used(&host.0),
        baseline
            + prefix_charge
            + size_of::<RotaryBinding<'_>>()
            + size_of::<OwnedExternalCharge>(),
    );
    assert_eq!(output.binding.spec, spec);
    assert_ne!(
        output.binding.rotary_operations[0],
        output.binding.rotary_operations[1]
    );
    assert!(std::ptr::eq(output.binding.reader, norm.reader()));

    // Independent Python oracle hashes all ordered little-endian BF16 words
    // (heads, then absolute positions, then lanes). It does not read the table
    // from Rust or call any of the native kernels.
    assert_eq!(
        word_digest(output.query()),
        "a352edabd4f483a0a9b41b4a4895cb768989a17b81d1f11b2b95cba20fee4371"
    );
    assert_eq!(
        word_digest(output.key()),
        "b5f8ca08c80563476e7bd7ebe3f43dc81e4636fd0dc5b5056e805b196e4185d1"
    );
    assert_eq!(
        word_digest(output.value()),
        "334f7ae44c7f889047dd0249ecf9e926b9de810c02cc656a2f004fbf1f9de2aa"
    );
    assert!(matches!(
        check_singleton_o(output.words, &o),
        Err(PairError::NoWrap)
    ));
    drop(output._charge);
    assert_eq!(used(&host.0), baseline);
}

fn word_digest<const HEADS: usize>(words: &HeadWords<HEADS>) -> String {
    let mut hash = Sha256::new();
    for word in words.iter().flatten().flatten() {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

#[test]
fn rotary_rejects_substituted_head_edges_and_shared_semantic_descriptor() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let sources = sources.each_ref().map(|source| &source.0);
    let inspection = reader.inspect_idle().unwrap();
    let parts = inspection.parts();
    let graph = &parts.final_custody.original.plan().prefill;
    let heads = bind_heads(&graph.operations, sources).unwrap();
    let [query, key] = operation_indices(&graph.operations, heads.rotary).unwrap();
    let check = |graph: &DecoderGraph| {
        let heads = bind_heads(&graph.operations, sources)?;
        bind_rotary(reader, graph, heads).map(|_| ())
    };
    assert!(check(graph).is_ok());
    for (attribute, value) in [
        ("theta", json!(1_000_000)),
        ("input_layout", json!("batch_sequence_heads_feature")),
        ("output_layout", json!("batch_sequence_heads_feature")),
        ("coefficient_profile", json!(D32_PROFILE)),
        ("pairing", json!("interleaved")),
        ("position_policy", json!("relative")),
        ("rotary_dimensions", json!(64)),
        ("tail_policy", json!("zero")),
        ("frequency_scaling", json!({"factor": 2})),
    ] {
        let mut different = graph.clone();
        // Equality between the descriptors cannot approve a shared substitute.
        for index in [query, key] {
            different.operations[index].attributes[attribute] = value.clone();
        }
        assert!(
            matches!(check(&different), Err(Error::Binding)),
            "{attribute}"
        );
    }
    for index in [query, key] {
        for slot in [0, 1] {
            let mut different = graph.clone();
            different.operations[index].inputs[slot] = "input.tokens".into();
            assert!(matches!(check(&different), Err(Error::Binding)));
        }
    }
}
