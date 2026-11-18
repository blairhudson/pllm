//! Dormant importer arithmetic witness. No production/seal routing.
use super::*;
use super::super::source::encode_and_append_norm as word_prefix;

const M: u128 = 1 << 40;

struct RowProof<'a> {
    // Borrow the actual immutable pending descriptor and its actual cursor.
    // Neither a caller token nor a cloned descriptor can authorize arithmetic.
    _tensor: &'a SourceTensor,
    _cursor: &'a usize,
}

impl<'a> RowProof<'a> {
    fn classify(tensor: &'a SourceTensor, cursor: &'a usize) -> Option<Self> {
        if tensor.row_l1.is_none() && tensor.row_squared_norm.is_none()
            && tensor.row_l1_squared_sum.is_none() { return None; }
        let [rows, columns] = tensor.shape.as_slice() else { return None; };
        if *rows == 0 || *columns == 0 { return None; }
        // Conservatively recheck the genuine descriptor product rather than
        // borrowing a shape-admission claim from an unrelated inventory.
        let n = rows.checked_mul(*columns)?;
        if n > 1 << 29 || *columns > 1 << 18 { return None; }
        let c = u128::try_from(*columns).ok()?;
        let r = u128::try_from(*rows).ok()?;
        let l1 = c.checked_mul(M)?;
        let squares = c.checked_mul(M.checked_mul(M)?)?;
        let energy = r.checked_mul(l1.checked_mul(l1)?)?;
        if l1 > 1 << 58 || squares > 1 << 98 || energy > 1 << 127 {
            return None;
        }
        // Encoder admits |v| <= M, equality included. Every accumulated term
        // is nonnegative: any row prefix <= C*M, square prefix <= C*M^2,
        // and any completed-row prefix <= R*(C*M)^2 = N*C*M^2.
        // Thus every addition and both original pow(2) operations fit, including
        // cross-frame carry. Fresh import/reset supplies zero initial state;
        // this method cannot inject state, skip words, or change the cursor.
        Some(Self { _tensor: tensor, _cursor: cursor })
    }
}

impl PublicSourceImport {
    // Independent dormant body: no forwarding to ordinary append. Only its
    // three additions differ, through the same lexical arithmetic leaf.
    fn append_row_witness(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String> {
        let mut pending = self.0.take().ok_or("public source importer is retired")?;
        #[cfg(test)]
        KEY_APPEND_UNWIND.with(|flag| {
            if flag.replace(false) { panic!("candidate append retirement unwind"); }
        });
        let (name, tensor) = pending
            .tensors
            .get(pending.cursor)
            .ok_or("public source import is complete")?;
        let count = tensor.shape.iter().product::<usize>();
        let proof = RowProof::classify(tensor, &pending.cursor);
        if key != name
            || offset != pending.offset
            || bytes.is_empty()
            || bytes.len() > 16384
            || bytes.len() % 4 != 0
            || offset
                .checked_add(bytes.len() / 4)
                .is_none_or(|end| end > count)
        {
            return Err("invalid ordered public source frame".into());
        }
        if offset == 0 && tensor.public_q18.is_none() {
            pending.writer = Some(match &pending.directory {
                Some(directory) => PublicFileWriter::new_in(
                    count as u64 * 8,
                    tensor.digest,
                    Arc::clone(directory),
                )?,
                None => PublicFileWriter::new(count as u64 * 8, tensor.digest)?,
            });
        }
        if offset == 0 {
            pending.norm_scan = pending
                .norm_state.norms.map()
                .get(key)
                .map(|norms| {
                    let (rows, columns, block_rows) = norms.geometry();
                    source_norms::BlockScan::new(rows, columns, block_rows)
                })
                .transpose()
                .map_err(|e| e.to_string())?;
        }
        let mut encoded = vec_zero::<u8>(bytes.len() * 2).map_err(|e| e.to_string())?;
        for (i, (raw, out)) in bytes
            .chunks_exact(4)
            .zip(encoded.chunks_exact_mut(8))
            .enumerate()
        {
            word_prefix!(value, raw, super::super::source::encode_q18,
                scan, &mut pending.norm_scan, offset, i, append, |e| e.to_string());
            if value < tensor.lower
                || value > tensor.upper
                || tensor
                    .public_q18
                    .as_ref()
                    .is_some_and(|values| values.get(offset + i) != Some(&value))
            {
                return Err("public source coefficient/range differs".into());
            }
            out.copy_from_slice(&value.to_le_bytes());
            if tensor.row_l1.is_some()
                || tensor.row_squared_norm.is_some()
                || tensor.row_l1_squared_sum.is_some()
            {
                pending.row_sum = row_add!(proven, proof, pending.row_sum,
                    value.unsigned_abs(), "public row bound overflow");
                pending.row_square_sum = row_add!(proven, proof, pending.row_square_sum,
                    u128::from(value.unsigned_abs()).pow(2), "public row square bound overflow");
                if (offset + i + 1) % tensor.shape[1] == 0 {
                    pending.row_l1 = pending.row_l1.max(pending.row_sum);
                    pending.row_l1_squared_sum = row_add!(proven, proof, pending.row_l1_squared_sum,
                        u128::from(pending.row_sum).pow(2), "public row energy overflow");
                    pending.row_sum = 0;
                    pending.row_squared_norm = pending.row_squared_norm.max(pending.row_square_sum);
                    pending.row_square_sum = 0;
                }
            }
        }
        pending.hash.update(&encoded);
        if let Some(writer) = &mut pending.writer {
            writer.write(&encoded)?;
        }
        pending.offset += bytes.len() / 4;
        if pending.offset == count {
            if let Some(scan) = pending.norm_scan.take() {
                let actual = scan.finish().map_err(|e| e.to_string())?;
                if pending.norm_state.norms.map().get(key) != Some(&actual) {
                    return Err("public source block norm certificate differs".into());
                }
            }
            if tensor.row_l1.is_some_and(|sum| sum != pending.row_l1)
                || tensor
                    .row_squared_norm
                    .is_some_and(|sum| sum != pending.row_squared_norm)
                || tensor
                    .row_l1_squared_sum
                    .is_some_and(|sum| sum != pending.row_l1_squared_sum)
                || pending.row_sum != 0
                || pending.row_square_sum != 0
            {
                return Err("public source row bound differs".into());
            }
            if <[u8; 32]>::from(std::mem::take(&mut pending.hash).finalize()) != tensor.digest {
                return Err("public source digest differs".into());
            }
            if let Some((writer, completed_key)) = prepare_completed_key(
                &mut pending.norm_state, &mut pending.writer, name,
            )? {
                pending.files.insert(completed_key, writer.finish()?);
                #[cfg(test)]
                KEY_FILE_PUBLICATIONS.with(|n| n.set(n.get() + 1));
            }
            pending.cursor += 1;
            pending.offset = 0;
            pending.row_l1 = 0;
            pending.row_squared_norm = 0;
            pending.row_l1_squared_sum = 0;
        }
        self.0 = Some(pending);
        Ok(())
    }
}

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
fn candidate_whole_body_matches_ordinary_except_exact_proof_leaves() {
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
    let ordinary = body(include_str!("public_source.rs"), "pub fn append(");
    let candidate = body(include_str!("public_source_row_witness_tests.rs"), "fn append_row_witness(");
    let classification = "letproof=RowProof::classify(tensor,&pending.cursor);";
    assert_eq!(candidate.matches(classification).count(), 1);
    assert_eq!(candidate.matches("row_add!(proven,proof,").count(), 3);
    assert_eq!(ordinary.matches("row_add!(checked,").count(), 3);
    assert_eq!(candidate.matches("word_prefix!(").count(), 1);
    let candidate = candidate.replace(classification, "")
        .replace("row_add!(proven,proof,", "row_add!(checked,")
        .replace("word_prefix!(value,raw,super::super::source::encode_q18,",
            "super::source::encode_and_append_norm!(value,raw,super::source::encode_q18,");
    assert_eq!(candidate, ordinary);
}
