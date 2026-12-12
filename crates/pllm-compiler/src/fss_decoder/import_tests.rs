use super::*;
use pllm_types::canonical_bytes;
use serde_json::json;

fn builder(rotary: bool) -> SourceBuilder {
    builder_with_capacity(rotary, Capacity::Capsule)
}
fn config(rotary: bool) -> serde_json::Value {
    if rotary {
        json!({"model_type":"qwen2","hidden_size":2,"intermediate_size":2,
            "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
            "vocab_size":3,"max_position_embeddings":4,"hidden_act":"silu",
            "rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true})
    } else {
        json!({"model_type":"gpt2","n_embd":2,"n_head":1,"n_layer":1,
            "n_positions":4,"vocab_size":3,"n_inner":2})
    }
}
fn builder_with_capacity(rotary: bool, capacity: Capacity) -> SourceBuilder {
    SourceBuilder::new_with_capacity(
        &canonical_bytes(&config(rotary)),
        1,
        2,
        if rotary {
            sdk::DENSE_ROPE_NUMERIC
        } else {
            sdk::GPT2_NUMERIC
        },
        capacity,
    )
    .unwrap()
}

#[test]
fn decoder_file_import_preserves_original_and_canonical_source_identities() {
    for is_rotary in [false, true] {
        for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
            let mut resident = builder(is_rotary);
            let mut paged = builder_with_capacity(is_rotary, Capacity::Decoder);
            let disk_estimate = paged.admitted().unwrap().source_disk_bytes;
            let resident_estimate = paged.admitted().unwrap().source_resident_bound_bytes;
            fill(&mut resident, dtype, 2);
            fill(&mut paged, dtype, 3);
            rotary(&mut resident, 2);
            rotary(&mut paged, 3);
            let resident = resident.seal_source().unwrap();
            let paged = paged.seal_source().unwrap();
            assert_eq!(resident.input_digest, paged.input_digest);
            assert_eq!(resident.source.digest(), paged.source.digest());
            assert_eq!(paged.source.capacity(), Capacity::Decoder);
            assert_eq!(paged.source.disk_bytes(), disk_estimate);
            assert!(paged.source.reservation_bytes() <= resident_estimate);
            for tensor in paged.source.tensors() {
                assert_eq!(tensor.is_file_backed(), tensor.shape().len() == 2);
            }
        }
    }
}

// Independent fixture references: tests/fixtures/fss_decoder/.
const IEEE: &str = "c1a3fe59c1124a174a4864d2a69bc69eebf9de564d309f015781f800dfb25df6";
const Q12: &str = "15982cb0ad1e19d65de4f8f7036c4974bf7e86b1f19b5491e6af68cbe3edc963";
const SEMANTIC_PLAN: &str = "f064ff8ee1153f7047635c01c0993aaae79fea5414c388ce9e09419c31a38728";
const GROUPED_SEMANTIC_PLAN: &str =
    "b7190a09c50a610347adcf5b00f742f1ea13dfdd60c07f5354ad630973f39aad";
const BASE_EMBEDDING: u32 = 0x3e00_0000;
const BASE_COSINE: u32 = 0x3f0a_5140;

fn mixed_ieee_1_plus_2_builder(embedding: u32, key_cosine: u32, chunk: usize) -> SourceBuilder {
    mixed_gate_builder(embedding, key_cosine, chunk, 0xb800)
}

#[path = "tensor_tape_census_tests.rs"]
mod tensor_tape_census;

fn mixed_gate_builder(embedding: u32, key_cosine: u32, chunk: usize, gate: u32) -> SourceBuilder {
    mixed_projection_builder(embedding, key_cosine, chunk, gate, false, None)
}

fn mixed_projection_builder(
    embedding: u32,
    key_cosine: u32,
    chunk: usize,
    gate: u32,
    grouped: bool,
    tied_head: Option<(usize, &str)>,
) -> SourceBuilder {
    use WeightDtype::{Bf16, F16, F32};
    let mut config = config(true);
    let expected_plan = if let Some((height, semantic)) = tied_head {
        config["vocab_size"] = json!(height);
        semantic
    } else if grouped {
        config["hidden_size"] = json!(4);
        config["num_attention_heads"] = json!(2);
        GROUPED_SEMANTIC_PLAN
    } else {
        SEMANTIC_PLAN
    };
    let mut builder = SourceBuilder::new_with_capacity(
        &canonical_bytes(&config),
        1,
        2,
        sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC,
        Capacity::Decoder,
    )
    .unwrap();
    let tensors: [(&str, WeightDtype, &[usize], &[u32]); 14] = [
        (
            "model.embed_tokens.weight",
            F32,
            &[3, 2],
            &[
                embedding,
                0xbe80_0000,
                0x3e80_0000,
                0x3ec0_0000,
                0xbf00_0000,
                0x3f20_0000,
            ],
        ),
        (
            "model.layers.0.input_layernorm.weight",
            Bf16,
            &[2],
            &[0x3f81, 0x3f80],
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            F16,
            &[2, 2],
            &[0x3000, 0xb400, 0x3800, 0x3400],
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            F16,
            &[2, 2],
            &[0xb000, 0x3400, 0x3000, gate],
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            Bf16,
            &[2, 2],
            &[0x3e00, 0x3e80, 0xbe00, 0x3f00],
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            F16,
            &[2],
            &[0x3c00, 0x3c10],
        ),
        (
            "model.layers.0.self_attn.k_proj.bias",
            F32,
            &[2],
            &[0x3c80_0000, 0xbc00_0000],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            Bf16,
            &[2, 2],
            &[0x3e80, 0xbf00, 0x3e00, 0xbe80],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            F16,
            &[2, 2],
            &[0x3400, 0x3800, 0xb400, 0x3000],
        ),
        (
            "model.layers.0.self_attn.q_proj.bias",
            F16,
            &[2],
            &[0x2400, 0xa000],
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            F32,
            &[2, 2],
            &[0x3e80_0000, 0xbe00_0000, 0x3f00_0000, 0xbec0_0000],
        ),
        (
            "model.layers.0.self_attn.v_proj.bias",
            Bf16,
            &[2],
            &[0xbc00, 0x3d00],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            Bf16,
            &[2, 2],
            &[0xbe80, 0x3e00, 0x3f00, 0x3e80],
        ),
        ("model.norm.weight", Bf16, &[2], &[0x3f80, 0x3f82]),
    ];
    let operations = [
        ("layer.0.rope_k", key_cosine),
        ("layer.0.rope_q", BASE_COSINE),
    ];
    let admitted = builder.admitted().unwrap();
    assert_eq!(admitted.plan.digest().as_str(), expected_plan);
    assert_eq!(
        admitted
            .source_shapes
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>(),
        tensors.map(|(name, _, _, _)| name),
    );
    assert_eq!(
        admitted
            .rotary_shapes
            .iter()
            .map(|(name, shape)| (name.as_str(), shape.as_slice()))
            .collect::<Vec<_>>(),
        operations.map(|(name, _)| (name, &[2, 2][..])),
    );

    for (name, dtype, shape, words) in tensors {
        let width = if matches!(dtype, F32) { 4 } else { 2 };
        let mut shape = shape.to_vec();
        let mut words = words.to_vec();
        if let Some((height, _)) = tied_head.filter(|_| name == "model.embed_tokens.weight") {
            shape[0] = height;
            let row = |codes: [i32; 2]| codes.map(|code| (code as f32 / 4096.0).to_bits());
            let first = row([5121, -8193]);
            let middle = row([17, -29]);
            let last = row([-10241, 3073]);
            words.clear();
            words.extend(first);
            words.extend((0..height - 2).flat_map(|_| middle));
            words.extend(last);
        }
        if grouped {
            if name.ends_with("down_proj.weight") {
                shape[0] *= 2;
                words.extend_from_within(..);
            } else if shape.len() == 2 {
                shape[1] *= 2;
                let sign = 1 << (width * 8 - 1);
                words = words
                    .chunks_exact(2)
                    .flat_map(|row| [row[0], row[1], row[1] ^ sign, row[0]])
                    .collect();
                if name.ends_with("q_proj.weight") || name.ends_with("o_proj.weight") {
                    shape[0] *= 2;
                    words.extend_from_within(..);
                }
            } else if name.ends_with("norm.weight") || name.ends_with("q_proj.bias") {
                shape[0] *= 2;
                words.extend_from_within(..);
            }
        }
        let admitted = builder.admitted().unwrap();
        assert_eq!(admitted.source_shapes[name], shape);
        assert_eq!(words.len(), admitted.capacity.source_elements(&shape).unwrap());
        for (frame, words) in words.chunks(chunk).enumerate() {
            let mut payload = Vec::with_capacity(width * words.len());
            for word in words {
                payload.extend_from_slice(&word.to_le_bytes()[..width]);
            }
            builder
                .append(name, dtype, frame * chunk, &payload)
                .unwrap();
        }
    }
    for (operation, cosine) in operations {
        let cosine = [0x3f80_0000, 0x3f80_0000, cosine, cosine].map(u32::to_le_bytes);
        let sine = [0u32, 0, 0x3f57_6aa4, 0x3f57_6aa4].map(u32::to_le_bytes);
        for (frame, (cosine, sine)) in cosine.chunks(chunk).zip(sine.chunks(chunk)).enumerate() {
            builder
                .append_rotary(
                    operation,
                    frame * chunk,
                    cosine.as_flattened(),
                    sine.as_flattened(),
                )
                .unwrap();
        }
    }
    builder
}

#[test]
fn mixed_ieee_1_plus_2_matches_independent_source_pins() {
    use pllm_types::Digest;

    let import = |embedding, key_cosine, chunk| {
        let imported = mixed_ieee_1_plus_2_builder(embedding, key_cosine, chunk)
            .seal_source()
            .unwrap();
        (
            Digest::from_sha256(imported.input_digest),
            Digest::from_sha256(imported.source.digest()),
        )
    };

    for chunk in [1, 6] {
        let (ieee, q12) = import(BASE_EMBEDDING, BASE_COSINE, chunk);
        assert_eq!((ieee.as_str(), q12.as_str()), (IEEE, Q12));
    }

    let (ieee, q12) = import(0x3e00_0001, BASE_COSINE, 1); // One IEEE bit, still Q12 512.
    assert_ne!(ieee.as_str(), IEEE);
    assert_eq!(q12.as_str(), Q12);

    let (ieee, q12) = import(0x3e00_4000, BASE_COSINE, 1); // Crosses into Q12 513.
    assert_ne!(ieee.as_str(), IEEE);
    assert_ne!(q12.as_str(), Q12);

    let (ieee, q12) = import(BASE_EMBEDDING, 0x3f0a_5141, 1); // Rotary binds raw F32 too.
    assert_ne!(ieee.as_str(), IEEE);
    assert_ne!(q12.as_str(), Q12);
}

#[test]
fn mixed_ieee_1_plus_2_matches_independent_program_pin() {
    use super::super::OnlineSchedule;
    use pllm_types::Digest;

    const PROGRAM: &str = "c7c6c88cab1a431a80aa970dfa499762ba2d6dfe5690a25920cba74b772d8110";
    const AFFINE_ONLY_NEGATIVE: &str =
        "3a5dbb2e0d3c5c18cf54b7554bffc6cdac311a45882126058ba388ac3d0d8b3f";

    let builder = mixed_ieee_1_plus_2_builder(BASE_EMBEDDING, BASE_COSINE, 6);
    let semantic = builder.admitted().unwrap().plan.digest();
    assert_eq!(semantic.as_str(), SEMANTIC_PLAN);
    let imported = builder
        .seal_with_schedule(OnlineSchedule::TensorV1)
        .unwrap();
    let ieee = Digest::from_sha256(imported.input_digest);
    let q12 = Digest::from_sha256(imported.program.source_digest());
    let program = Digest::from_sha256(imported.program.digest());

    let identities = (
        ieee.as_str(),
        q12.as_str(),
        semantic.as_str(),
        program.as_str(),
    );
    assert_eq!(identities, (IEEE, Q12, SEMANTIC_PLAN, PROGRAM));
    // Same genuine import; only the independent expected program pin changes.
    assert_ne!(identities, (IEEE, Q12, SEMANTIC_PLAN, AFFINE_ONLY_NEGATIVE));
}

#[test]
fn mixed_ieee_grouped_1_plus_2_matches_independent_program_pin() {
    use super::super::OnlineSchedule;
    use pllm_types::Digest;

    // Independent file-backed coefficient replay in test_program_pin_reference.py.
    const IEEE: &str = "d56789277fb9d40e5dd3c02388708112a9469919e30ed9351caeb3b766e81884";
    const Q12: &str = "75f9638cab8099400cc6b6054bfc810215c59f0a838fd113d305f2037a146460";
    const LEDGER: &str = "780f18a190ba6606f302dd3b2aa508f7a9b01db44bf35bcd9e4718f5b534b271";
    const PROGRAM: &str = "0d26343516542dc8d1d6980aeae0533e9d6433701caa1b82d609c94f52d5b00b";

    let builder = mixed_projection_builder(BASE_EMBEDDING, BASE_COSINE, 3, 0xb800, true, None);
    assert_eq!(
        builder.admitted().unwrap().plan.digest().as_str(),
        GROUPED_SEMANTIC_PLAN
    );
    let imported = builder
        .seal_with_schedule(OnlineSchedule::TensorV1)
        .unwrap();
    assert_eq!(Digest::from_sha256(imported.input_digest).as_str(), IEEE);
    let program = imported.program;
    assert_eq!(Digest::from_sha256(program.source_digest()).as_str(), Q12);
    let key = &program.source.tensors()[7];
    assert!(key.is_file_backed());
    assert_eq!(key.shape(), [2, 4]);
    assert_eq!(program.nodes[19].shape, [1, 2, 4]); // Grouped head merge.
    assert_eq!(
        Digest::from_sha256(program.energy.as_ref().unwrap().digest()).as_str(),
        LEDGER
    );
    assert_eq!(Digest::from_sha256(program.digest()).as_str(), PROGRAM);
}

#[test]
fn mixed_ieee_tied_head_matches_independent_program_pins_at_matrix_cap() {
    use super::super::{program::Code, OnlineSchedule};
    use pllm_types::Digest as PinnedDigest;

    #[derive(serde::Deserialize)]
    struct Pin {
        height: usize,
        ieee: String,
        source: String,
        semantic: String,
        lookup_seal: String,
        head_seal: String,
        ordered_seals: String,
        ledger: String,
        program: String,
    }

    let pins: [Pin; 2] = serde_json::from_str(include_str!(
        "../../tests/fixtures/fss_decoder/tied_head_program_pins.json"
    ))
    .unwrap();
    let cap = pllm_core::integer_bounds::MAX_ROWS;
    assert_eq!(pins.each_ref().map(|pin| pin.height), [cap, cap + 1]);
    let hex = |digest| PinnedDigest::from_sha256(digest).as_str().to_owned();
    for pin in pins {
        let builder = mixed_projection_builder(
            BASE_EMBEDDING,
            BASE_COSINE,
            1023,
            0xb800,
            false,
            Some((pin.height, &pin.semantic)),
        );
        let imported = builder.seal_source().unwrap();
        assert_eq!(hex(imported.input_digest), pin.ieee);
        // Compare the ordinary identity at construction, before tape admission.
        let program = Program::construct_for_program_pin(
            &imported.plan,
            imported.source,
            imported.outputs,
            OnlineSchedule::TensorV1,
        )
        .unwrap();
        let source = program.source_digest();
        assert_eq!(hex(source), pin.source);
        let lookup = &program.nodes[0];
        let head = &program.nodes[31];
        let Code::Embedding {
            weight,
            positions: false,
        } = lookup.code
        else {
            panic!("expected token embedding");
        };
        assert!(matches!(head.code, Code::Linear {
            input: 30, weight: tied, bias: None, input_output: false,
        } if tied == weight));
        let embedding = &program.source.tensors()[weight];
        assert!(embedding.is_file_backed());
        assert_eq!(embedding.shape(), [pin.height, 2]);
        assert_eq!(embedding.maximum_row_energy().unwrap(), Some(114_321_410));
        assert_eq!(
            embedding.matrix_certificate().unwrap().is_some(),
            pin.height == cap
        );
        for (row, minimum, maximum) in [(0, -8193, 5121), (pin.height - 1, -10241, 3073)] {
            let stats = embedding.row_statistics(row).unwrap();
            assert_eq!((stats.minimum, stats.maximum), (minimum, maximum));
            assert_eq!(stats.positive_sum, i128::from(maximum));
            assert_eq!(stats.negative_sum, i128::from(minimum));
        }
        assert_eq!((head.range.lo, head.range.hi), (-15428, 15427));
        let ledger = program.energy.as_ref().unwrap();
        let squared = ledger.row(source, 31, head).unwrap();
        if pin.height > cap {
            assert_eq!(squared, pin.height as u128 * 15428u128.pow(2));
        } else {
            assert_eq!(squared, 476_461_584);
        }
        assert_eq!(hex(ledger.node_seals().next().unwrap()), pin.lookup_seal);
        assert_eq!(hex(ledger.node_seals().nth(31).unwrap()), pin.head_seal);
        let mut seals = Sha256::new();
        for seal in ledger.node_seals() {
            seals.update(seal);
        }
        assert_eq!(hex(seals.finalize().into()), pin.ordered_seals);
        assert_eq!(hex(ledger.digest()), pin.ledger);
        assert_eq!(hex(program.digest()), pin.program);
    }
}

#[test]
fn grouped_width64_attention_matches_independent_program_pin() {
    use super::super::{program::Code, OnlineSchedule};
    use pllm_types::Digest as PinnedDigest;

    #[derive(serde::Deserialize)]
    struct Pin {
        ieee: String,
        source: String,
        semantic: String,
        ordered_seals: String,
        ledger: String,
        program: String,
    }

    // Independent generated BF16 rows and signed F32 tables; see
    // test_grouped_attention_program_pin.py for the replay and literal pins.
    let pin: Pin = serde_json::from_str(include_str!(
        "../../tests/fixtures/fss_decoder/grouped_attention_program_pins.json"
    ))
    .unwrap();
    let mut config = config(true);
    config["hidden_size"] = json!(896);
    config["intermediate_size"] = json!(8);
    config["num_attention_heads"] = json!(14);
    config["num_key_value_heads"] = json!(2);
    let mut builder = SourceBuilder::new_with_capacity(
        &canonical_bytes(&config),
        1,
        2,
        sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC,
        Capacity::Decoder,
    )
    .unwrap();
    let admitted = builder.admitted().unwrap();
    assert_eq!(admitted.plan.digest().as_str(), pin.semantic);
    for (name, shape) in admitted.source_shapes.clone() {
        if let &[height, width] = shape.as_slice() {
            for row in 0..height {
                let mut payload = vec![0; 2 * width];
                let pivot = 2 * (row % width);
                let weight = if row % 2 == 0 { 0x3d80u16 } else { 0xbd80 };
                payload[pivot..pivot + 2].copy_from_slice(&weight.to_le_bytes());
                builder
                    .append(&name, WeightDtype::Bf16, row * width, &payload)
                    .unwrap();
            }
        } else {
            let payload: Vec<_> = (0..shape[0])
                .flat_map(|i| {
                    let word = if name.ends_with("norm.weight") {
                        0x3f80u16
                    } else if i % 2 == 0 {
                        0x3b80
                    } else {
                        0xbb80
                    };
                    word.to_le_bytes()
                })
                .collect();
            builder
                .append(&name, WeightDtype::Bf16, 0, &payload)
                .unwrap();
        }
    }
    for (shift, operation) in ["layer.0.rope_k", "layer.0.rope_q"].into_iter().enumerate() {
        let words = |pattern: [i32; 4], identity: f32| {
            (0..64)
                .flat_map(|_| identity.to_le_bytes())
                .chain((0..64).flat_map(|i| {
                    (pattern[(i % 32 + shift) % 4] as f32 / 8192.0).to_le_bytes()
                }))
                .collect::<Vec<_>>()
        };
        builder
            .append_rotary(
                operation,
                0,
                &words([6145, -3071, 1235, -2001], 1.0),
                &words([-6657, 2049, 4095, -1251], 0.0),
            )
            .unwrap();
    }
    let hex = |digest| PinnedDigest::from_sha256(digest).as_str().to_owned();
    let imported = builder.seal_source().unwrap();
    assert_eq!(hex(imported.input_digest), pin.ieee);
    let program = Program::construct_for_program_pin(
        &imported.plan,
        imported.source,
        imported.outputs,
        OnlineSchedule::TensorV1,
    )
    .unwrap();
    let source = program.source_digest();
    assert_eq!(hex(source), pin.source);
    let ledger = program.energy.as_ref().unwrap();
    let nodes = &program.nodes;
    assert!(matches!(nodes[14].code, Code::Scores { group: 7, .. }));
    assert!(matches!(nodes[15].code, Code::Scale { coefficient: 512, .. }));
    assert!(matches!(nodes[18].code, Code::Values { group: 7, .. }));
    let scores = ledger.dot(source, 14, &nodes[14]).unwrap().unwrap();
    let values = ledger.dot(source, 18, &nodes[18]).unwrap().unwrap();
    assert_eq!(
        (scores.inner, values.inner, values.right),
        (64, 2, 118_857_362)
    );
    assert_eq!(nodes[19].shape, [1, 2, 896]);
    assert_eq!(
        ledger.row(source, 19, &nodes[19]).unwrap(),
        14 * ledger.row(source, 18, &nodes[18]).unwrap()
    );
    let mut seals = Sha256::new();
    for seal in ledger.node_seals() {
        seals.update(seal);
    }
    assert_eq!(hex(seals.finalize().into()), pin.ordered_seals);
    assert_eq!(hex(ledger.digest()), pin.ledger);
    assert_eq!(hex(program.digest()), pin.program);
}

#[test]
fn partial_decoder_file_and_bad_ieee_retire_the_entire_import() {
    let mut builder = builder_with_capacity(true, Capacity::Decoder);
    let name = builder
        .admitted()
        .unwrap()
        .source_shapes
        .first_key_value()
        .unwrap()
        .0
        .clone();
    builder
        .append(&name, WeightDtype::F32, 0, &1f32.to_le_bytes())
        .unwrap();
    assert_eq!(
        builder.append(&name, WeightDtype::F32, 1, &f32::NAN.to_le_bytes()),
        Err(Error::Domain)
    );
    assert!(matches!(builder.admitted(), Err(Error::Consumed)));
    assert!(matches!(builder.seal_source(), Err(Error::Consumed)));
    assert!(matches!(
        builder_with_capacity(true, Capacity::Decoder).seal_source(),
        Err(Error::Context)
    ));
}

#[test]
fn checked_profile_import_binds_policy_without_changing_original_or_q12_source() {
    let config = json!({"model_type":"qwen2","hidden_size":2,"intermediate_size":2,
        "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
        "vocab_size":3,"max_position_embeddings":4,"hidden_act":"silu",
        "rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true});
    for capacity in [Capacity::Capsule, Capacity::Decoder] {
        let mut ordinary = builder_with_capacity(true, capacity);
        let mut checked = SourceBuilder::new_with_capacity(
            &canonical_bytes(&config),
            1,
            2,
            sdk::DENSE_ROPE_CHECKED_NUMERIC,
            capacity,
        )
        .unwrap();
        assert_eq!(
            ordinary.admitted().unwrap().source_shapes,
            checked.admitted().unwrap().source_shapes
        );
        fill(&mut ordinary, WeightDtype::F32, 3);
        fill(&mut checked, WeightDtype::F32, 2);
        rotary(&mut ordinary, 3);
        rotary(&mut checked, 2);
        let ordinary = ordinary.seal().unwrap();
        let checked = checked.seal().unwrap();
        assert_eq!(ordinary.input_digest, checked.input_digest);
        assert_eq!(
            ordinary.program.source_digest(),
            checked.program.source_digest()
        );
        assert!(!ordinary.program.checked_ranges());
        assert!(checked.program.checked_ranges());
        assert_eq!(checked.program.profile(), sdk::DENSE_ROPE_CHECKED_NUMERIC);
        assert_ne!(ordinary.program.digest(), checked.program.digest());
        assert!(checked.program.resources().kernels > ordinary.program.resources().kernels);
    }
}

fn fill(builder: &mut SourceBuilder, dtype: WeightDtype, chunk: usize) {
    let shapes = builder.admitted().unwrap().source_shapes.clone();
    for (name, shape) in shapes {
        let n = elements(&shape).unwrap();
        let gamma = name.ends_with("ln_1.weight")
            || name.ends_with("ln_2.weight")
            || name.ends_with("ln_f.weight")
            || name.ends_with("layernorm.weight")
            || name.ends_with("model.norm.weight");
        let bytes = match dtype {
            WeightDtype::F32 => (if gamma { 1f32 } else { 0f32 }).to_le_bytes().to_vec(),
            WeightDtype::F16 => (if gamma { 0x3c00u16 } else { 0 }).to_le_bytes().to_vec(),
            WeightDtype::Bf16 => (if gamma { 0x3f80u16 } else { 0 }).to_le_bytes().to_vec(),
        };
        for offset in (0..n).step_by(chunk) {
            builder
                .append(&name, dtype, offset, &bytes.repeat(chunk.min(n - offset)))
                .unwrap();
        }
    }
}

fn rotary(builder: &mut SourceBuilder, chunk: usize) {
    let shapes = builder.admitted().unwrap().rotary_shapes.clone();
    for (name, shape) in shapes {
        let n = elements(&shape).unwrap();
        for offset in (0..n).step_by(chunk) {
            let count = chunk.min(n - offset);
            builder
                .append_rotary(
                    &name,
                    offset,
                    &1f32.to_le_bytes().repeat(count),
                    &0f32.to_le_bytes().repeat(count),
                )
                .unwrap();
        }
    }
}

#[test]
fn source_stream_chunks_preserve_original_bytes_and_program_identity() {
    for is_rotary in [false, true] {
        let mut first = builder(is_rotary);
        let mut second = builder(is_rotary);
        fill(&mut first, WeightDtype::F32, 32768);
        fill(&mut second, WeightDtype::F32, 1);
        rotary(&mut first, 32768);
        rotary(&mut second, 1);
        let a = first.seal().unwrap();
        let b = second.seal().unwrap();
        assert_eq!(a.input_digest, b.input_digest);
        assert_eq!(a.program.digest(), b.program.digest());
        assert_eq!(a.program.source_digest(), b.program.source_digest());
        let cap = pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES;
        assert!(a.ownership.phases.serialization_peak_bound <= cap);
        assert!(a.ownership.phases.ingestion_peak_bound <= cap);
        assert!(a.ownership.phases.compile_prepare_peak_bound <= cap);
        assert!(a.ownership.schedule_metadata_credit_floor <= a.program.resources().metadata_bytes);
        assert!(
            a.ownership.schedule_retained_owner_bound
                <= 3 * a.ownership.schedule_metadata_credit_floor
        );
        assert!(a.program.resources().combined_reservation_bytes <= cap);
    }
}

#[test]
fn external_dtype_identity_remains_separate_from_equal_quantized_source() {
    let mut outputs = Vec::new();
    for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
        let mut pending = builder(false);
        fill(&mut pending, dtype, 2);
        outputs.push(pending.seal().unwrap());
    }
    for pair in outputs.windows(2) {
        assert_eq!(pair[0].program.digest(), pair[1].program.digest());
        assert_ne!(pair[0].input_digest, pair[1].input_digest);
    }
}

#[test]
fn malformed_offsets_dtype_names_frames_and_values_burn_pending_source() {
    for fault in 0..7 {
        let mut pending = builder(false);
        let (name, shape) = pending
            .admitted()
            .unwrap()
            .source_shapes
            .first_key_value()
            .map(|(n, s)| (n.clone(), s.clone()))
            .unwrap();
        let n = elements(&shape).unwrap();
        let result = match fault {
            0 => pending.append("wrong", WeightDtype::F32, 0, &[0; 4]),
            1 => pending.append(&name, WeightDtype::F32, 1, &[0; 4]),
            2 => pending.append(&name, WeightDtype::F32, 0, &[0; 3]),
            3 => pending.append(&name, WeightDtype::F32, 0, &[]),
            4 => pending.append(&name, WeightDtype::F32, 0, &vec![0; MAX_FRAME_BYTES + 4]),
            5 => pending.append(
                &name,
                WeightDtype::F32,
                0,
                &f32::NAN.to_le_bytes().repeat(n),
            ),
            _ => {
                assert!(n > 1);
                pending.append(&name, WeightDtype::F32, 0, &[0; 4]).unwrap();
                pending.append(&name, WeightDtype::F16, 1, &[0; 2])
            }
        };
        assert!(result.is_err(), "fault {fault}");
        assert!(matches!(pending.admitted(), Err(Error::Consumed)));
        assert_eq!(
            pending.append(&name, WeightDtype::F32, 0, &[0; 4]),
            Err(Error::Consumed)
        );
        assert!(matches!(pending.seal(), Err(Error::Consumed)));
    }
}

#[test]
fn partial_cancelled_and_malformed_rotary_owners_cannot_seal() {
    assert!(matches!(builder(false).seal(), Err(Error::Context)));
    let mut cancelled = builder(false);
    cancelled.cancel();
    cancelled.cancel();
    assert!(matches!(cancelled.seal(), Err(Error::Consumed)));
    let mut pending = builder(true);
    fill(&mut pending, WeightDtype::F32, 32768);
    let (name, shape) = pending
        .admitted()
        .unwrap()
        .rotary_shapes
        .first_key_value()
        .map(|(n, s)| (n.clone(), s.clone()))
        .unwrap();
    let n = elements(&shape).unwrap();
    assert_eq!(
        pending.append_rotary(
            &name,
            0,
            &0f32.to_le_bytes().repeat(n),
            &0f32.to_le_bytes().repeat(n)
        ),
        Err(Error::Domain)
    );
    assert!(matches!(pending.admitted(), Err(Error::Consumed)));
}

#[test]
fn source_geometry_rejection_precedes_payload_acceptance() {
    let config = json!({"model_type":"gpt2","n_embd":768,"n_head":12,"n_layer":12,
        "n_positions":1024,"vocab_size":50257});
    assert!(SourceBuilder::new(&canonical_bytes(&config), 1, 1, sdk::GPT2_NUMERIC).is_err());
    assert!(SourceBuilder::new(b"{}", 1, 1, sdk::GPT2_NUMERIC).is_err());
}

#[test]
fn invalid_first_partial_ieee_word_burns_before_tensor_completion() {
    for (dtype, payload) in [
        (WeightDtype::F32, f32::NAN.to_le_bytes().to_vec()),
        (WeightDtype::F32, (2f32.powi(37)).to_le_bytes().to_vec()),
        (WeightDtype::F32, f32::INFINITY.to_le_bytes().to_vec()),
        (WeightDtype::F16, 0x7e00u16.to_le_bytes().to_vec()),
        (WeightDtype::Bf16, 0x7fc0u16.to_le_bytes().to_vec()),
    ] {
        let mut pending = builder(false);
        let (name, shape) = pending
            .admitted()
            .unwrap()
            .source_shapes
            .first_key_value()
            .map(|(n, s)| (n.clone(), s.clone()))
            .unwrap();
        assert!(elements(&shape).unwrap() > 1);
        assert_eq!(
            pending.append(&name, dtype, 0, &payload),
            Err(Error::Domain)
        );
        assert!(matches!(pending.admitted(), Err(Error::Consumed)));
    }
}

#[test]
fn early_word_domain_check_agrees_with_authoritative_converter_boundaries() {
    for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
        let values: &[u32] = match dtype {
            WeightDtype::F32 => &[
                0, 0x80000000, 1, 0x3f800000, 0x51ffffff, 0x52000000, 0xd2000000, 0xd2000001,
                0x7f800000, 0x7fc00000,
            ],
            WeightDtype::F16 => &[0, 0x8000, 1, 0x3c00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00],
            WeightDtype::Bf16 => &[
                0, 0x8000, 1, 0x3f80, 0x51ff, 0x5200, 0xd200, 0xd201, 0x7f80, 0x7fc0,
            ],
        };
        for &bits in values {
            assert_eq!(
                validate_word(dtype, bits).is_ok(),
                Tensor::from_ieee("word", &[1], dtype, &[bits]).is_ok(),
                "{dtype:?} {bits:x}"
            );
        }
    }
}

#[test]
fn aggregate_compile_owner_admission_rejects_before_numeric_schedule() {
    let pending = builder(false);
    let admitted = pending.admitted().unwrap();
    let source = Source::new(vec![Tensor::from_ieee(
        "fixture",
        &[1],
        WeightDtype::F32,
        &[0],
    )
    .unwrap()])
    .unwrap();
    let mut phase = admitted.phase_admission;
    phase.compile_external_bytes = pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES;
    assert!(matches!(
        compile_ownership(&admitted.plan, &source, phase),
        Err(Error::Resource)
    ));
    phase = admitted.phase_admission;
    phase.compile_prepare_peak_bound = pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES + 1;
    assert!(matches!(
        compile_ownership(&admitted.plan, &source, phase),
        Err(Error::Resource)
    ));
}

#[test]
fn invalid_partial_rotary_values_and_first_row_burn_immediately() {
    for value in [f32::NAN, f32::INFINITY, 1.5, 0.0] {
        let mut pending = builder(true);
        fill(&mut pending, WeightDtype::F32, 32768);
        let name = pending
            .admitted()
            .unwrap()
            .rotary_shapes
            .first_key_value()
            .unwrap()
            .0
            .clone();
        assert_eq!(
            pending.append_rotary(&name, 0, &value.to_le_bytes(), &0f32.to_le_bytes()),
            Err(Error::Domain)
        );
        assert!(matches!(pending.admitted(), Err(Error::Consumed)));
    }
}
