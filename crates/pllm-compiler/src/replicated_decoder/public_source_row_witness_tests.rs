//! Dormant importer arithmetic witness. No production/seal routing.
use super::*;

const M: u128 = 1 << 40;

#[cfg(unix)]
pub(super) use super::append_row_witness_exact;

const CONFIG: &[u8] = br#"{"model_type":"llama","hidden_size":4,"intermediate_size":4,
    "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
    "vocab_size":3,"max_position_embeddings":64,"rope_theta":10000,
    "rms_norm_eps":0.000001,"tie_word_embeddings":false,"hidden_act":"silu",
    "attention_bias":false,"head_dim":4,"attention_dropout":0.0,"use_cache":true}"#;

fn descriptor(shape: Vec<usize>) -> SourceTensor {
    SourceTensor { shape, lower: -(M as i64), upper: M as i64,
        digest: [0; 32], public_q18: None, row_l1: Some(0),
        row_squared_norm: Some(0), row_l1_squared_sum: Some(0) }
}

fn values(n: usize) -> Vec<i64> {
    (0..n).map(|i| match i % 5 {
        0 => M as i64, 1 => -(M as i64), 2 => 0, 3 => 1 << 18, _ => -(1 << 19),
    }).collect()
}

fn manifest(mask: u8) -> Manifest {
    let execution = ExecutionPolicy::default();
    let shapes = Program::source_shapes_with_policy(CONFIG, 1, 1, WeightMode::Public, execution).unwrap();
    let tensors = shapes.into_iter().map(|(key, shape)| {
        let v = values(shape.iter().product());
        let mut tensor = descriptor(shape);
        tensor.digest = Sha256::digest(v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>()).into();
        if tensor.shape.len() == 2 {
            let sums: Vec<u128> = v.chunks(tensor.shape[1])
                .map(|row| row.iter().map(|n| u128::from(n.unsigned_abs())).sum()).collect();
            let squares = v.chunks(tensor.shape[1]).map(|row| row.iter()
                .map(|n| u128::from(n.unsigned_abs()).pow(2)).sum::<u128>()).max().unwrap();
            tensor.row_l1 = (mask & 1 != 0).then(|| *sums.iter().max().unwrap() as u64);
            tensor.row_squared_norm = (mask & 2 != 0).then_some(squares);
            tensor.row_l1_squared_sum = (mask & 4 != 0).then(|| sums.iter().map(|n| n * n).sum());
        } else {
            tensor.row_l1 = None;
            tensor.row_squared_norm = None;
            tensor.row_l1_squared_sum = None;
        }
        // Inline avoids filesystem I/O in this arithmetic-only fixture.
        tensor.public_q18 = Some(v);
        (key, tensor)
    }).collect();
    Manifest { schema: "pllm.replicated-decoder.manifest.v1".into(),
        weights: WeightMode::Public, execution, config: CONFIG.to_vec(), rows: 1, outputs: 1,
        source: [1; 32], composition: [2; 32], session: [3; 32], tensors,
        norms: SourceNorms::new(), program: [0; 32] }
}

fn state(importer: &PublicSourceImport) -> Option<(usize, usize, u64, u64, u128, u128, u128, [u8; 32])> {
    importer.0.as_ref().map(|p| (p.cursor, p.offset, p.row_sum, p.row_l1,
        p.row_square_sum, p.row_squared_norm, p.row_l1_squared_sum, p.hash.clone().finalize().into()))
}

fn frame(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|n| (*n as f32 / ONE as f32).to_le_bytes()).collect()
}

#[test]
fn ordinary_proven_cutoff_negatives_split_rows_partial_and_no_claims() {
    for mask in 0..8 {
        let manifest = manifest(mask);
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut proven = PublicSourceImport::new(&manifest).unwrap();
        let mut split_row = false;
        for (key, tensor) in &manifest.tensors {
            let v = tensor.public_q18.as_ref().unwrap();
            for (index, chunk) in v.chunks(5).enumerate() {
                let offset = index * 5;
                let bytes = frame(chunk);
                assert_eq!(ordinary.append(key, offset, &bytes), Ok(()));
                assert_eq!(proven.append_row_witness(key, offset, &bytes), Ok(()));
                assert_eq!(state(&ordinary), state(&proven));
                if mask != 0 && tensor.shape.len() == 2 && offset + chunk.len() < v.len()
                    && (offset + chunk.len()) % tensor.shape[1] != 0 {
                    split_row = true;
                    assert!(proven.0.as_ref().unwrap().row_sum > 0);
                }
                if mask == 0 {
                    let p = proven.0.as_ref().unwrap();
                    assert_eq!((p.row_sum, p.row_l1, p.row_square_sum,
                        p.row_squared_norm, p.row_l1_squared_sum), (0, 0, 0, 0, 0));
                }
            }
        }
        assert_eq!(split_row, mask != 0);
        assert!(ordinary.finish().is_ok());
        assert!(proven.finish().is_ok());
    }
}

#[test]
fn final_cert_digest_coefficient_failures_and_sticky_retirement() {
    for (mode, expected) in [(0, "public source row bound differs"),
        (1, "public source digest differs"), (2, "public source coefficient/range differs")] {
        let mut manifest = manifest(7);
        let key = manifest.tensors.iter().find(|(_, t)| t.shape.len() == 2).unwrap().0.clone();
        let tensor = manifest.tensors.get_mut(&key).unwrap();
        match mode {
            0 => tensor.row_l1 = Some(tensor.row_l1.unwrap() + 1),
            1 => tensor.digest[0] ^= 1,
            _ => tensor.upper = 0,
        }
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut proven = PublicSourceImport::new(&manifest).unwrap();
        for (name, tensor) in &manifest.tensors {
            let bytes = frame(tensor.public_q18.as_ref().unwrap());
            let a = ordinary.append(name, 0, &bytes);
            let b = proven.append_row_witness(name, 0, &bytes);
            assert_eq!(a, b);
            if name == &key {
                assert_eq!(a, Err(expected.into()));
                assert_eq!(state(&ordinary), None);
                assert_eq!(state(&proven), None);
                assert_eq!(ordinary.append(name, 0, &bytes), Err("public source importer is retired".into()));
                assert_eq!(proven.append_row_witness(name, 0, &bytes), Err("public source importer is retired".into()));
                break;
            }
            assert_eq!(a, Ok(()));
        }
    }
}

#[cfg(unix)]
#[test]
fn file_backed_success_matches_binding_and_independent_bytes_across_split_row() {
    let mut manifest = manifest(7);
    let key = manifest.tensors.iter().find(|(_, t)| {
        t.shape.len() == 2 && t.shape[0] > 1 && t.shape[1] > 1
    }).unwrap().0.clone();
    let tensor = manifest.tensors.get_mut(&key).unwrap();
    let coefficients = tensor.public_q18.take().unwrap();
    let split = tensor.shape[1] + 1;
    assert!(split < coefficients.len());
    assert_ne!(split % tensor.shape[1], 0);
    // Independent integer-to-LE oracle, not importer encoder/output reuse.
    let expected: Vec<u8> = coefficients.iter().flat_map(|n| n.to_le_bytes()).collect();
    let digest: [u8; 32] = Sha256::digest(&expected).into();
    assert_eq!(tensor.digest, digest);
    let binding = program::source_binding_with_norms(&manifest.tensors, &manifest.norms);
    // Ordinary anonymous-directory semantics; only this matrix needs a writer.
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut proven = PublicSourceImport::new(&manifest).unwrap();
    for (name, tensor) in &manifest.tensors {
        let v = if name == &key { &coefficients } else { tensor.public_q18.as_ref().unwrap() };
        let chunk_size = if name == &key { split } else { v.len() };
        for (index, chunk) in v.chunks(chunk_size).enumerate() {
            let offset = index * chunk_size;
            let bytes = frame(chunk);
            if name == &key {
                let p = proven.0.as_ref().unwrap();
                assert!(RowProof::classify(&p.tensors[p.cursor].1, &p.cursor).is_some());
            }
            ordinary.append(name, offset, &bytes).unwrap();
            proven.append_row_witness(name, offset, &bytes).unwrap();
            assert_eq!(state(&ordinary), state(&proven));
            if name == &key && index == 0 {
                for importer in [&ordinary, &proven] {
                    let p = importer.0.as_ref().unwrap();
                    assert!(p.writer.is_some());
                    assert!(p.directory.is_none());
                    assert!(p.row_sum > 0);
                }
            }
        }
    }
    let ordinary = ordinary.finish().unwrap();
    let proven = proven.finish().unwrap();
    assert_eq!(ordinary.binding, binding);
    assert_eq!(proven.binding, binding);
    assert!(ordinary.directory.is_none() && proven.directory.is_none());
    for source in [&ordinary, &proven] {
        assert_eq!(source.files.len(), 1);
        let file = source.files.get(&key).unwrap();
        assert_eq!(file.size(), expected.len() as u64);
        assert_eq!(file.digest(), digest);
        let mut actual = vec![0; expected.len()];
        file.read(0, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(<[u8; 32]>::from(Sha256::digest(&actual)), digest);
    }
}

#[test]
fn classifier_boundaries_without_tensor_allocations() {
    let cursor = 0;
    for (shape, expected) in [
        (vec![1, 1], true), (vec![1 << 11, 1 << 18], true),
        (vec![1 << 29, 1], true), (vec![1, 1 << 18], true),
        (vec![1, (1 << 18) + 1], false), (vec![(1 << 29) + 1, 1], false),
        (vec![(1 << 11) + 1, 1 << 18], false),
        (vec![usize::MAX, 2], false), (vec![0, 1], false),
        (vec![1, 0], false), (vec![4], false), (vec![1, 1, 1], false),
    ] {
        let tensor = descriptor(shape);
        let proof = RowProof::classify(&tensor, &cursor);
        assert_eq!(proof.is_some(), expected, "{:?}", tensor.shape);
        if let Some(proof) = proof {
            assert!(std::ptr::eq(proof._tensor, &tensor));
            assert!(std::ptr::eq(proof._cursor, &cursor));
        }
    }
    // Mathematical expected oracle at the simultaneous cutoff, not injected
    // impossible accumulator state classified as an input error.
    let c = 1u128 << 18;
    let r = 1u128 << 11;
    assert_eq!(c * M, 1 << 58);
    assert_eq!(c * M * M, 1 << 98);
    assert_eq!(r * (c * M).pow(2), 1 << 127);
    for mask in 0..8 {
        let mut tensor = descriptor(vec![2, 4]);
        tensor.row_l1 = (mask & 1 != 0).then_some(0);
        tensor.row_squared_norm = (mask & 2 != 0).then_some(0);
        tensor.row_l1_squared_sum = (mask & 4 != 0).then_some(0);
        assert_eq!(RowProof::classify(&tensor, &cursor).is_some(), mask != 0);
    }
    for name in ["model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_proj.bias"] {
        let mut tensor = descriptor(vec![4]);
        tensor.row_l1 = None;
        tensor.row_squared_norm = None;
        tensor.row_l1_squared_sum = None;
        assert!(RowProof::classify(&tensor, &cursor).is_none(), "{name}");
    }
}

#[test]
fn pinned_qwen_metadata_classifier_with_modeled_claims() {
    const REPLAY_WORDS: usize = 4096;
    let config = include_bytes!("../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let (shapes, _) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    let (mut matrices, mut matrix_words, mut matrix_frames, mut completed_rows) = (0, 0, 0, 0);
    let mut rank_one_fallback_frames = 0;
    for (cursor, (key, shape)) in shapes.into_iter().enumerate() {
        // Model only claim presence: the collector passes columns for rank two,
        // Scan.finish maps columns to each row statistic, and publication copies
        // those options into SourceTensor. Zero placeholders are not trained
        // statistics; no coefficients, collection, replay or authentication.
        let mut tensor = descriptor(shape);
        if tensor.shape.len() == 1 {
            tensor.row_l1 = None;
            tensor.row_squared_norm = None;
            tensor.row_l1_squared_sum = None;
        }
        let proof = RowProof::classify(&tensor, &cursor);
        // Replay framing restarts per tensor; count rows that would complete.
        match tensor.shape.as_slice() {
            &[rows, columns] => {
                assert!(proof.is_some(), "{key}");
                let words = rows.checked_mul(columns).unwrap();
                matrices += 1;
                matrix_words += words;
                matrix_frames += words.div_ceil(REPLAY_WORDS);
                completed_rows += rows;
            }
            &[words] => {
                assert!(proof.is_none(), "{key}");
                rank_one_fallback_frames += words.div_ceil(REPLAY_WORDS);
            }
            shape => panic!("unexpected source rank for {key}: {shape:?}"),
        }
    }
    assert_eq!(matrices, 169);
    assert_eq!(matrix_words, 493_961_216);
    assert_eq!(matrix_frames, 120_596);
    assert_eq!(completed_rows, 456_064);
    assert_eq!(rank_one_fallback_frames, 121);
}

#[cfg(unix)]
#[test]
fn claimed_width_above_proof_updates_checked_row_prefix() {
    use pllm_models::{DecoderGraph, DecoderMode, ModelOperation, ModelOperator};

    const WIDTH: usize = (1 << 18) + 1;
    const KEY: &str = "table.weight";
    // Config lowering limits feature widths to 8192. Use the same validated
    // descriptor seam as the exact-file tests, with a synthetic tied table
    // (one vocabulary row), not a lowered or admitted execution program.
    let op = |id: &str, operator, input: &str, output_shape| ModelOperation {
        id: id.into(), operator, layer: None, state_kind: None,
        inputs: vec![input.into()], output_shape,
        attributes: serde_json::json!({"weight": KEY}),
    };
    let graph = DecoderGraph {
        mode: DecoderMode::Prefill, batch: 1, query_sequence: 1, maximum_key_sequence: 1,
        operations: vec![
            op("lookup", ModelOperator::TokenLookup, "tokens", vec![1, WIDTH as u64]),
            op("head", ModelOperator::OutputHead, "lookup", vec![1, 1]),
        ],
        state_inputs: vec![], state_outputs: vec![], output: "head".into(),
    };
    // Commit to three nonzero words followed by zeros without materializing the
    // row. Only the nonzero prefix will be appended, across two frames.
    let prefix = [ONE, -2 * ONE, 3 * ONE];
    let mut hash = Sha256::new();
    for value in prefix { hash.update(value.to_le_bytes()); }
    let zeros = [0u8; 4096];
    let zero_bytes = (WIDTH - prefix.len()) * 8;
    for _ in 0..zero_bytes / zeros.len() { hash.update(zeros); }
    hash.update(&zeros[..zero_bytes % zeros.len()]);
    let unit = ONE as u128;
    let shape = vec![1, WIDTH];
    let shapes = BTreeMap::from([(KEY.into(), shape.clone())]);
    let records = BTreeMap::from([(KEY.into(), SourceTensor {
        shape, lower: -2 * ONE, upper: 3 * ONE, digest: hash.finalize().into(),
        public_q18: None, row_l1: Some(6 * ONE as u64),
        row_squared_norm: Some(14 * unit.pow(2)), row_l1_squared_sum: Some(36 * unit.pow(2)),
    })]);
    let norms = SourceNorms::new();
    let validated = program::validate_source_records(
        &graph, &shapes, &records, WeightMode::Public, ExecutionPolicy::default(), &norms,
    ).unwrap();
    let registry = SourceRegistry::from_validated(validated).unwrap();
    let mut checked = PublicSourceImport::new_checked(&registry, 0, MAX_PROGRAM_BYTES).unwrap();
    let mut witness = PublicSourceImport::new_checked(&registry, 0, MAX_PROGRAM_BYTES).unwrap();

    for (offset, words, l1, square) in [(0, &prefix[..1], 1, 1), (1, &prefix[1..], 6, 14)] {
        let p = witness.0.as_ref().unwrap();
        let tensor = &p.tensors[p.cursor].1;
        assert_eq!(tensor.shape, [1, WIDTH]);
        assert_eq!(tensor.row_l1, Some(6 * ONE as u64));
        assert!(RowProof::classify(tensor, &p.cursor).is_none());
        let bytes = frame(words);
        checked.append(KEY, offset, &bytes).unwrap();
        witness.append_row_witness(KEY, offset, &bytes).unwrap();
        assert_eq!(state(&checked), state(&witness));
        let (cursor, next, sum, max, squared, square_max, energy, _) = state(&witness).unwrap();
        assert_eq!((cursor, next), (0, offset + words.len()));
        assert_eq!((sum, max, squared, square_max, energy), (l1 * ONE as u64, 0, square * unit.pow(2), 0, 0));
    }
    let bad = frame(&[4 * ONE]);
    let retired = Err("public source importer is retired".into());
    assert_eq!(checked.append(KEY, prefix.len(), &bad), Err("public source coefficient/range differs".into()));
    assert_eq!(witness.append_row_witness(KEY, prefix.len(), &bad), Err("public source coefficient/range differs".into()));
    assert_eq!(state(&witness), None);
    assert_eq!(witness.append_row_witness(KEY, prefix.len(), &frame(&[0])), retired);
}

#[test]
fn block_certificate_failure_precedes_row_and_digest_and_retires() {
    let mut manifest = manifest(7);
    manifest.execution.range_policy = RangePolicy::Checked;
    let plan = program::lower_with_weights(CONFIG, 1, 1, WeightMode::Public).unwrap();
    for (key, (rows, columns, block_rows)) in source_norms::requests(&plan.prefill).unwrap() {
        let mut scan = source_norms::BlockScan::new(rows, columns, block_rows).unwrap();
        scan.append(0, &vec![0; rows * columns]).unwrap();
        manifest.norms.insert(key, scan.finish().unwrap());
    }
    let key = manifest.norms.keys().next().unwrap().clone();
    let tensor = manifest.tensors.get_mut(&key).unwrap();
    if let Some(l1) = tensor.row_l1.as_mut() { *l1 += 1; }
    tensor.digest[0] ^= 1;
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut proven = PublicSourceImport::new(&manifest).unwrap();
    for (name, tensor) in &manifest.tensors {
        let bytes = frame(tensor.public_q18.as_ref().unwrap());
        let a = ordinary.append(name, 0, &bytes);
        let b = proven.append_row_witness(name, 0, &bytes);
        assert_eq!(a, b);
        if name == &key {
            assert_eq!(a, Err("public source block norm certificate differs".into()));
            assert_eq!(state(&ordinary), None);
            assert_eq!(state(&proven), None);
            assert_eq!(proven.append_row_witness(name, 0, &bytes), Err("public source importer is retired".into()));
            return;
        }
        assert_eq!(a, Ok(()));
    }
    panic!("certificate tensor not visited");
}

#[test]
fn proof_dispatch_uses_one_word_template_and_checked_fallback() {
    // Whitespace/comment normalization only; expressions and literals remain
    // intact. The existing whole-function frozen oracle independently guards
    // the ordinary body after its exact checked-leaf expansion.
    fn lexical(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        let mut quoted = false;
        while let Some(c) = chars.next() {
            if quoted {
                out.push(c);
                if c == '\\' { out.push(chars.next().unwrap()); }
                else if c == '"' { quoted = false; }
            } else if c == '"' { quoted = true; out.push(c); }
            else if c == '/' && chars.peek() == Some(&'/') {
                for c in chars.by_ref() { if c == '\n' { break; } }
            } else if !c.is_whitespace() { out.push(c); }
        }
        out
    }
    fn body(text: &str, signature: &str) -> String {
        let rest = text.split_once(signature).unwrap().1;
        let open = rest.find('{').unwrap();
        let mut depth = 0;
        for (i, c) in rest[open..].char_indices() {
            if c == '{' { depth += 1; }
            if c == '}' {
                depth -= 1;
                if depth == 0 { return lexical(&rest[open..open + i + 1]); }
            }
        }
        panic!("unterminated append");
    }
    let ordinary = body(&ordinary_append_source(include_str!("public_source.rs")), "pub fn append(");
    assert_eq!(ordinary.matches("row_add!(checked,").count(), 3);
    let source = include_str!("public_source.rs");
    let words = body(source, "macro_rules! append_frame_word_loop");
    let frame = body(source, "macro_rules! append_frame {");
    let proof = body(source, "    (proof, $observe:ident;");
    assert_eq!(proof.matches("RowProof::classify(").count(), 1);
    assert_eq!(lexical(source).matches("append_frame_word_loop!(plain;").count(), 1);
    assert!(proof.contains(concat!("matchRowProof::classify($tensor,&$pending.cursor){",
        "Some(_proof)=>{$observe(InstalledRowPath::Proven);",
        "append_frame_word_loop!(plain;$pending,$tensor,$encoded,$offset,$bytes);}",
        "None=>{$observe(InstalledRowPath::Fallback);",
        "append_frame_word_loop!(checked;$pending,$tensor,$encoded,$offset,$bytes);}}")));
    assert!(words.contains("append_frame_row_effects!($arithmetic;$pending,$tensor,$offset,$i,value);"));
    assert_eq!(body(source, "macro_rules! append_frame_row_effects")
        .matches("row_add!($arithmetic,").count(), 3);
    assert!(!words.contains("proof"));
    assert!(frame.contains(concat!("letmutencoded=vec_zero::<u8>($bytes.len()*2).map_err(|e|e.to_string())?;",
        "#[cfg(test)]replay_frame_scratch_quote::observe($pending.cursor,$offset,$bytes.len(),&encoded);",
        "append_frame_words!($($arithmetic)+;$pending,tensor,encoded,$offset,$bytes);")));
    assert!(body(source, "fn append_row_witness(")
        .contains("append_frame!([proof,observe],[map],pending,key,offset,bytes);"));
    assert!(body(source, "fn append_row_witness_exact(")
        .contains("append_frame!([proof,observe],[exact,files],pending,key,offset,bytes);"));
}
