//! Private compiler-consumer experiment. No production routing or work claim.
use super::*;
use super::super::norm_bounds::Window;
use super::super::source::encode_q18;
use pllm_models::ModelOperator as Op;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    // Fault site is outside F's captures; never an instrumentation counter.
    static PANIC_AT_WORD: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[derive(Debug, PartialEq, Eq)]
struct IntendedWordPanic;

/// Owns a genuinely constructed importer; only one chosen norm-bearing tensor
/// uses segments. Ordinary append handles all surrounding tensors.
struct SegmentImport {
    importer: PublicSourceImport,
    scan: Option<source_norms::FrameBlockScan>,
    capture_layout: Option<(usize, usize)>,
}

// Measures the actual lexical F, without adding observation state to F.
fn measured_identity<F>(f: F) -> (F, (usize, usize))
where
    F: for<'w> FnOnce(usize, &mut Window<'w>) -> Result<i64, String>,
{
    (f, (size_of::<F>(), std::mem::align_of::<F>()))
}

struct CheckedRows<'a> {
    sum: &'a mut u64,
    l1: &'a mut u64,
    squares: &'a mut u128,
    squared_norm: &'a mut u128,
    energy: &'a mut u128,
}

impl CheckedRows<'_> {
    fn word(&mut self, tensor: &SourceTensor, ordinal: usize, value: i64) -> Result<(), String> {
        if tensor.row_l1.is_some() || tensor.row_squared_norm.is_some()
            || tensor.row_l1_squared_sum.is_some()
        {
            *self.sum = self.sum.checked_add(value.unsigned_abs()).ok_or("public row bound overflow")?;
            *self.squares = self.squares.checked_add(u128::from(value.unsigned_abs()).pow(2))
                .ok_or("public row square bound overflow")?;
            if (ordinal + 1) % tensor.shape[1] == 0 {
                *self.l1 = (*self.l1).max(*self.sum);
                *self.energy = self.energy.checked_add(u128::from(*self.sum).pow(2))
                    .ok_or("public row energy overflow")?;
                *self.sum = 0;
                *self.squared_norm = (*self.squared_norm).max(*self.squares);
                *self.squares = 0;
            }
        }
        Ok(())
    }
}

fn word_effects(
    tensor: &SourceTensor, ordinal: usize, index: usize, value: i64,
    encoded: &mut [u8], rows: &mut CheckedRows<'_>,
) -> Result<(), String> {
    PANIC_AT_WORD.with(|flag| {
        if flag.get() == Some(ordinal) {
            flag.set(None);
            std::panic::panic_any(IntendedWordPanic);
        }
    });
    if value < tensor.lower || value > tensor.upper || tensor.public_q18.as_ref()
        .is_some_and(|values| values.get(ordinal) != Some(&value))
    {
        return Err("public source coefficient/range differs".into());
    }
    encoded[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
    rows.word(tensor, ordinal, value)
}

impl SegmentImport {
    fn new(manifest: &Manifest) -> Self {
        Self { importer: PublicSourceImport::new(manifest).unwrap(), scan: None, capture_layout: None }
    }

    fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String> {
        // Both affine owners leave their slots before any validation or injected
        // unwind. Every ?/panic drops locals, never restores a partial importer.
        let mut pending = self.importer.0.take().ok_or("public source importer is retired")?;
        let mut scan = self.scan.take();
        KEY_APPEND_UNWIND.with(|flag| {
            if flag.replace(false) { panic!("candidate append retirement unwind"); }
        });
        let (name, tensor) = pending.tensors.get(pending.cursor)
            .ok_or("public source import is complete")?;
        let count = tensor.shape.iter().product::<usize>();
        if key != name || offset != pending.offset || bytes.is_empty() || bytes.len() > 16384
            || bytes.len() % 4 != 0
            || offset.checked_add(bytes.len() / 4).is_none_or(|end| end > count)
        {
            return Err("invalid ordered public source frame".into());
        }
        if offset == 0 && tensor.public_q18.is_none() {
            pending.writer = Some(match &pending.directory {
                Some(directory) => PublicFileWriter::new_in(count as u64 * 8, tensor.digest, Arc::clone(directory))?,
                None => PublicFileWriter::new(count as u64 * 8, tensor.digest)?,
            });
        }
        if offset == 0 {
            // Certificate is the actual Pending map, descriptor is the actual
            // current tensor. No caller geometry/proof or manufactured token.
            let norms = pending.norm_state.norms.map().get(key)
                .ok_or("segment experiment requires a norm-bearing tensor")?;
            let (r, c, b) = norms.geometry();
            assert!(tensor.shape == [r, c] || (c == 1 && tensor.shape == [r]));
            scan = Some(source_norms::FrameBlockScan::new(r, c, b).map_err(|e| e.to_string())?);
        }
        assert!(pending.norm_scan.is_none());
        let scan_ref = scan.as_mut().ok_or("segment experiment has no scan")?;
        let mut encoded = vec_zero::<u8>(bytes.len() * 2).map_err(|e| e.to_string())?;
        let mut rows = CheckedRows {
            sum: &mut pending.row_sum, l1: &mut pending.row_l1,
            squares: &mut pending.row_square_sum, squared_norm: &mut pending.row_squared_norm,
            energy: &mut pending.row_l1_squared_sum,
        };
        let frame_end = offset + bytes.len() / 4;
        let mut i = 0;
        while offset + i < frame_end {
            // Encode first word before each scan entry, never a later segment.
            let first = encode_q18(&bytes[i * 4..i * 4 + 4])?;
            let (f, layout) = measured_identity(|n, window: &mut Window<'_>| -> Result<i64, String> {
                let mut value = first;
                for local in 0..n {
                    window.push(value).map_err(|e| e.to_string())?;
                    // Final word waits for scan record/successor completion.
                    if local + 1 == n { return Ok(value); }
                    let index = i + local;
                    word_effects(tensor, offset + index, index, value, &mut encoded, &mut rows)?;
                    value = encode_q18(&bytes[(index + 1) * 4..(index + 2) * 4])?;
                }
                unreachable!("nonempty bounded segment")
            });
            self.capture_layout = Some(layout);
            let (n, last) = scan_ref.with_frame_segment(offset + i, frame_end, f).map_err(|e| match e {
                source_norms::FrameSegmentError::Scan(e) => e.to_string(),
                source_norms::FrameSegmentError::Effect(e) => e,
            })?;
            let index = i + n - 1;
            word_effects(tensor, offset + index, index, last, &mut encoded, &mut rows)?;
            i += n;
        }
        drop(rows);
        // Exactly one hash update/write per full encoded frame, not per segment.
        pending.hash.update(&encoded);
        if let Some(writer) = &mut pending.writer { writer.write(&encoded)?; }
        pending.offset += bytes.len() / 4;
        if pending.offset == count {
            let actual = scan.take().unwrap().finish().map_err(|e| e.to_string())?;
            if pending.norm_state.norms.map().get(key) != Some(&actual) {
                return Err("public source block norm certificate differs".into());
            }
            if tensor.row_l1.is_some_and(|sum| sum != pending.row_l1)
                || tensor.row_squared_norm.is_some_and(|sum| sum != pending.row_squared_norm)
                || tensor.row_l1_squared_sum.is_some_and(|sum| sum != pending.row_l1_squared_sum)
                || pending.row_sum != 0 || pending.row_square_sum != 0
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
                KEY_FILE_PUBLICATIONS.with(|n| n.set(n.get() + 1));
            }
            pending.cursor += 1;
            pending.offset = 0;
            pending.row_l1 = 0;
            pending.row_squared_norm = 0;
            pending.row_l1_squared_sum = 0;
        }
        self.scan = scan;
        self.importer.0 = Some(pending);
        Ok(())
    }
}

const CONFIG: &[u8] = br#"{"model_type":"llama","hidden_size":12,"intermediate_size":12,
    "num_hidden_layers":1,"num_attention_heads":3,"num_key_value_heads":3,
    "vocab_size":3,"max_position_embeddings":64,"rope_theta":10000,
    "rms_norm_eps":0.000001,"tie_word_embeddings":false,"hidden_act":"silu",
    "attention_bias":false,"head_dim":4,"attention_dropout":0.0,"use_cache":true}"#;

fn fixture(mask: u8, file_backed: bool) -> (Manifest, BTreeMap<String, Vec<i64>>, String) {
    let mut execution = ExecutionPolicy::default();
    execution.range_policy = RangePolicy::Checked;
    let shapes = Program::source_shapes_with_policy(CONFIG, 1, 1, WeightMode::Public, execution).unwrap();
    let mut values = BTreeMap::new();
    let tensors = shapes.into_iter().map(|(key, shape)| {
        let v: Vec<i64> = (0..shape.iter().product::<usize>()).map(|i| match i % 7 {
            0 => 1 << 40, 1 => -(1 << 40), 2 => 0, 3 => 1 << 18,
            4 => -(1 << 19), 5 => 1, _ => -3,
        }).collect();
        let digest = Sha256::digest(v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).into();
        let (l1, squared_norm, energy) = if shape.len() == 2 {
            let sums: Vec<u64> = v.chunks(shape[1]).map(|row| row.iter().map(|v| v.unsigned_abs()).sum()).collect();
            let squares = v.chunks(shape[1]).map(|row| row.iter()
                .map(|v| u128::from(v.unsigned_abs()).pow(2)).sum::<u128>()).max().unwrap();
            ((mask & 1 != 0).then(|| *sums.iter().max().unwrap()),
                (mask & 2 != 0).then_some(squares),
                (mask & 4 != 0).then(|| sums.iter().map(|s| u128::from(*s).pow(2)).sum()))
        } else { (None, None, None) };
        values.insert(key.clone(), v.clone());
        (key, SourceTensor { shape, lower: -(1 << 40), upper: 1 << 40, digest,
            public_q18: Some(v), row_l1: l1, row_squared_norm: squared_norm,
            row_l1_squared_sum: energy })
    }).collect();
    let plan = program::lower_with_weights(CONFIG, 1, 1, WeightMode::Public).unwrap();
    let mut norms = SourceNorms::new();
    for (key, (r, c, b)) in source_norms::requests(&plan.prefill).unwrap() {
        let mut scan = source_norms::BlockScan::new(r, c, b).unwrap();
        scan.append(0, &values[&key]).unwrap();
        norms.insert(key, scan.finish().unwrap());
    }
    let key = norms.keys().next().unwrap().clone();
    let mut manifest = Manifest { schema: "pllm.replicated-decoder.manifest.v1".into(),
        weights: WeightMode::Public, execution, config: CONFIG.to_vec(), rows: 1, outputs: 1,
        source: [1; 32], composition: [2; 32], session: [3; 32], tensors, norms, program: [0; 32] };
    if file_backed { manifest.tensors.get_mut(&key).unwrap().public_q18 = None; }
    (manifest, values, key)
}

fn frame(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect()
}

fn state(importer: &PublicSourceImport) -> Option<(usize, usize, u64, u64, u128, u128, u128, [u8; 32], usize)> {
    importer.0.as_ref().map(|p| (p.cursor, p.offset, p.row_sum, p.row_l1, p.row_square_sum,
        p.row_squared_norm, p.row_l1_squared_sum, p.hash.clone().finalize().into(), p.files.len()))
}

fn before_chosen(
    manifest: &Manifest, values: &BTreeMap<String, Vec<i64>>, chosen: &str,
    ordinary: &mut PublicSourceImport, joined: &mut SegmentImport,
) {
    for key in manifest.tensors.keys().take_while(|key| key.as_str() != chosen) {
        let bytes = frame(&values[key]);
        ordinary.append(key, 0, &bytes).unwrap();
        joined.importer.append(key, 0, &bytes).unwrap();
    }
    assert_eq!(state(ordinary), state(&joined.importer));
}

fn retired(joined: &mut SegmentImport, key: &str) {
    assert!(joined.importer.0.is_none());
    assert!(joined.scan.is_none());
    assert_eq!(joined.append(key, 0, &[0; 4]), Err("public source importer is retired".into()));
    assert_eq!(joined.importer.append(key, 0, &[0; 4]), Err("public source importer is retired".into()));
}

#[test]
fn segment_join_actual_typed_endpoint_layouts() {
    fn layout<T>() -> [usize; 2] { [size_of::<T>(), std::mem::align_of::<T>()] }
    let (manifest, values, chosen) = fixture(7, false);
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut joined = SegmentImport::new(&manifest);
    before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
    // One genuine importer entry, one segment, with a partial row retained.
    let bytes = frame(&values[&chosen][..5]);
    ordinary.append(&chosen, 0, &bytes).unwrap();
    let (result, endpoints) = source_norms::observe_frame_endpoints(|| joined.append(&chosen, 0, &bytes));
    result.unwrap();
    assert_eq!(state(&ordinary), state(&joined.importer));
    assert!(joined.scan.is_some());
    assert_eq!(endpoints.iter().map(|row| row.key).collect::<Vec<_>>(), [
        "importer->wrapper", "wrapper->inner", "inner->norm-adapter",
        "norm-adapter->Core", "Core->G", "G->F",
    ]);
    let (f_size, f_align) = joined.capture_layout.unwrap();
    let f = [f_size, f_align];
    let g = endpoints[2].inputs[3].1; // Measured lexical G; never inferred from F.
    let word = layout::<usize>();
    let window = layout::<&mut Window<'_>>();
    let wrapper_inputs = vec![
        ("receiver", layout::<&mut source_norms::FrameBlockScan>()),
        ("offset", word), ("frame_end", word), ("F", f),
    ];
    assert_eq!(endpoints[0].inputs, wrapper_inputs);
    let mut inner_inputs = wrapper_inputs.clone();
    // Real no-op successor callable is measured, not substituted with a pointer
    // or a made-up generic capture width. Its zero extent adds no input bytes.
    inner_inputs.push(("before_successor", [0, 1]));
    assert_eq!(endpoints[1].inputs, inner_inputs);
    assert_eq!(endpoints[2].inputs, vec![
        ("receiver", layout::<&mut super::super::norm_bounds::BoundedMatrixScan>()),
        ("local", word), ("count", word), ("G", g),
    ]);
    assert_eq!(endpoints[3].inputs, vec![
        ("receiver", layout::<&mut pllm_core::integer_bounds::segment_test_support::BoundedMatrixScan>()),
        ("local", word), ("count", word), ("G", g),
    ]);
    assert_eq!(endpoints[4].inputs, vec![("G", g), ("window", window)]);
    assert_eq!(endpoints[5].inputs, vec![("F", f), ("count", word), ("window", window)]);
    let wrapper_output = layout::<Result<(usize, i64), source_norms::FrameSegmentError<String>>>();
    let scan_output = layout::<Result<i64, super::super::norm_bounds::SegmentError<String>>>();
    let effect_output = layout::<Result<i64, String>>();
    assert_eq!(endpoints.iter().map(|row| row.output).collect::<Vec<_>>(), [
        wrapper_output, wrapper_output, scan_output, scan_output, effect_output, effect_output,
    ]);
    assert_eq!(endpoints[0].inputs.iter().map(|(_, l)| l[0]).sum::<usize>(),
        endpoints[1].inputs.iter().map(|(_, l)| l[0]).sum::<usize>());
    for row in &endpoints {
        // Component sum is deliberately NOT size_of::<(receiver, args, ...)>.
        // No aligned existing rate helper prices this additive census. Leave
        // rate explicitly unpriced rather than inventing work/funding authority.
        let width: usize = row.inputs.iter().map(|(_, l)| l[0]).sum();
        eprintln!("segment_endpoint={} input_width={} output_width={} output_align={} rate=unpriced_extent_only",
            row.key, width, row.output[0], row.output[1]);
        for (name, [width, align]) in &row.inputs {
            assert!(align.is_power_of_two());
            assert_eq!(width % align, 0);
            eprintln!("segment_endpoint={} component={} width={} align={}", row.key, name, width, align);
        }
        assert!(row.output[1].is_power_of_two());
        assert_eq!(row.output[0] % row.output[1], 0);
    }
    // Complete the same join after observing, checking certificate/digest/rows
    // and retirement parity without widening the observation's single entry.
    let tail = frame(&values[&chosen][5..]);
    ordinary.append(&chosen, 5, &tail).unwrap();
    joined.append(&chosen, 5, &tail).unwrap();
    assert_eq!(state(&ordinary), state(&joined.importer));
    assert!(joined.scan.is_none());
}

fn successful_segment_frame_endpoints(words: usize) -> Vec<source_norms::FrameEndpointLayout> {
    let (manifest, values, chosen) = fixture(7, false);
    assert_eq!(manifest.norms[&chosen].geometry(), (12, 12, 4));
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut joined = SegmentImport::new(&manifest);
    before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
    let bytes = frame(&values[&chosen][..words]);
    ordinary.append(&chosen, 0, &bytes).unwrap();
    let (result, endpoints) = source_norms::observe_frame_endpoints(|| joined.append(&chosen, 0, &bytes));
    result.unwrap();
    assert_eq!(state(&ordinary), state(&joined.importer));
    assert_eq!(joined.scan.is_some(), words < values[&chosen].len());
    endpoints
}

#[test]
fn segment_join_successor_endpoint_cadence() {
    const INTERSECTION: [&str; 6] = [
        "importer->wrapper", "wrapper->inner", "inner->norm-adapter",
        "norm-adapter->Core", "Core->G", "G->F",
    ];
    const SUCCESSOR: &str = "inner->H";
    fn layout<T>() -> [usize; 2] { [size_of::<T>(), std::mem::align_of::<T>()] }

    // The planned adapter rows count intersections here only because both
    // fixtures succeed. 47 words stop one word short of a completed block.
    let prefix = successful_segment_frame_endpoints(47);
    assert_eq!(prefix.iter().map(|row| row.key).collect::<Vec<_>>(), INTERSECTION);

    let complete = successful_segment_frame_endpoints(144);
    let expected = [&INTERSECTION[..], &[SUCCESSOR], &INTERSECTION, &[SUCCESSOR], &INTERSECTION].concat();
    assert_eq!(complete.iter().map(|row| row.key).collect::<Vec<_>>(), expected);
    // Two nonfinal blocks call H; final block completes without calling H.
    for index in [6, 13] {
        let h = &complete[index];
        let actual_h = complete[index - 5].inputs[4].1;
        assert_eq!(actual_h, [0, 1]);
        // Block is private to source_norms; compare against slice reference
        // extent here, while the observer measures the actual &[Block].
        assert_eq!(h.inputs, [("H", actual_h), ("blocks", layout::<&[()]>())]);
        assert_eq!(h.output, layout::<Result<(), pllm_core::puma::Error>>());
    }
}

#[test]
fn segment_join_checked_nominal_endpoint_subtotal() {
    use source_norms::{frame_endpoint_nominal_subtotal, FrameEndpointLayout};

    let complete = successful_segment_frame_endpoints(144);
    let intersection = &complete[..6];
    let successor = &complete[6];
    assert_eq!(successor.key, "inner->H");
    let rate = |row: &FrameEndpointLayout| {
        let a = row.inputs.iter().map(|(_, [size, _])| *size as u128).sum::<u128>();
        let r = row.output[0] as u128;
        1 + 2 * (a + 2 * r)
    };
    for (intersections, successors) in [(3u64, 2u64), (1, 0)] {
        let expected = u128::from(intersections) * intersection.iter().map(rate).sum::<u128>()
            + u128::from(successors) * rate(successor);
        let terms = intersection.iter().map(|row| (row, intersections))
            .chain(std::iter::once((successor, successors)));
        assert_eq!(frame_endpoint_nominal_subtotal(terms), Ok(u64::try_from(expected).unwrap()));
    }
    let bounds = pllm_core::puma::Error::Bounds;
    assert_eq!(frame_endpoint_nominal_subtotal([(successor, u64::MAX)]), Err(bounds));
    let fitting = u64::MAX / u64::try_from(rate(successor)).unwrap();
    assert_eq!(frame_endpoint_nominal_subtotal([(successor, fitting), (successor, 1)]), Err(bounds));
}

#[test]
fn segment_join_split_rows_multi_blocks_frame_tails_and_checked_claim_masks() {
    for mask in 0..8 {
        for chunk_size in [1, 5, 47, 100, 144] {
            let (manifest, values, chosen) = fixture(mask, false);
            let geometry = manifest.norms[&chosen].geometry();
            assert_eq!(geometry, (12, 12, 4));
            let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
            let mut joined = SegmentImport::new(&manifest);
            let mut before = 0;
            let mut after = 0;
            for key in manifest.tensors.keys() {
                for (index, chunk) in values[key].chunks(chunk_size).enumerate() {
                    let offset = index * chunk_size;
                    let bytes = frame(chunk);
                    ordinary.append(key, offset, &bytes).unwrap();
                    if key == &chosen { joined.append(key, offset, &bytes).unwrap(); }
                    else {
                        assert!(joined.scan.is_none());
                        joined.importer.append(key, offset, &bytes).unwrap();
                        if key < &chosen { before += 1; } else { after += 1; }
                    }
                    assert_eq!(state(&ordinary), state(&joined.importer));
                    if key == &chosen {
                        assert_eq!(joined.scan.is_some(), offset + chunk.len() != values[key].len());
                    }
                }
            }
            assert!(before > 0 && after > 0);
            let (size, align) = joined.capture_layout.unwrap();
            assert!(size > 0 && align.is_power_of_two());
            assert_eq!(size % align, 0);
            assert!(joined.scan.is_none());
            let a = ordinary.finish().unwrap();
            let b = joined.importer.finish().unwrap();
            assert_eq!(a.binding, b.binding);
            assert_eq!(b.binding, program::source_binding_with_norms(&manifest.tensors, &manifest.norms));
        }
    }
}

#[cfg(unix)]
#[test]
fn segment_join_genuine_file_digest_binding_and_certificate_parity() {
    KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
    let (mut manifest, values, chosen) = fixture(7, true);
    // Unlike the legacy importer's broader inline coefficient fixtures, this
    // case follows the compiler's semantic inline/file ownership contract.
    let plan = program::lower_with_weights(CONFIG, 1, 1, WeightMode::Public).unwrap();
    let inline: std::collections::BTreeSet<_> = plan.prefill.operations.iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes.get("weight").unwrap().as_str().unwrap()).collect();
    for (key, tensor) in &mut manifest.tensors {
        if !inline.contains(key.as_str()) { tensor.public_q18 = None; }
    }
    let registry = SourceRegistry::from_manifest(&manifest).unwrap();
    let file_count = manifest.tensors.values().filter(|t| t.public_q18.is_none()).count();
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut joined = SegmentImport::new(&manifest);
    for key in manifest.tensors.keys() {
        for (index, chunk) in values[key].chunks(100).enumerate() {
            let bytes = frame(chunk);
            ordinary.append(key, index * 100, &bytes).unwrap();
            if key == &chosen { joined.append(key, index * 100, &bytes).unwrap(); }
            else { joined.importer.append(key, index * 100, &bytes).unwrap(); }
            assert_eq!(state(&ordinary), state(&joined.importer));
        }
    }
    assert!(joined.scan.is_none());
    KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), 2 * file_count));
    let ordinary = ordinary.finish().unwrap();
    let joined = joined.importer.finish().unwrap();
    let binding = program::source_binding_with_norms(&manifest.tensors, &manifest.norms);
    for source in [&ordinary, &joined] {
        assert_eq!(source.binding, binding);
        assert_eq!(source.files.len(), file_count);
        assert_eq!(source.check_registry(&registry), Ok(()));
        for (key, tensor) in manifest.tensors.iter().filter(|(_, t)| t.public_q18.is_none()) {
            let expected: Vec<u8> = values[key].iter().flat_map(|v| v.to_le_bytes()).collect();
            let digest: [u8; 32] = Sha256::digest(&expected).into();
            assert_eq!(tensor.digest, digest);
            let file = &source.files[key];
            assert_eq!(file.size(), expected.len() as u64);
            assert_eq!(file.digest(), digest);
            let mut actual = vec![0; expected.len()];
            file.read(0, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(<[u8; 32]>::from(Sha256::digest(&actual)), digest);
        }
        let mut wrong_binding = binding;
        wrong_binding[0] ^= 1;
        assert_eq!(source.check_files(wrong_binding, std::iter::empty()), Err(Error::Binding));
    }
}

#[test]
fn segment_join_terminal_norm_then_row_then_digest_and_retirement() {
    for mode in 0..3 {
        let (mut manifest, values, chosen) = fixture(7, true);
        if mode == 0 {
            let (r, c, b) = manifest.norms[&chosen].geometry();
            let mut zero = source_norms::BlockScan::new(r, c, b).unwrap();
            zero.append(0, &vec![0; r * c]).unwrap();
            manifest.norms.insert(chosen.clone(), zero.finish().unwrap());
        }
        let tensor = manifest.tensors.get_mut(&chosen).unwrap();
        if mode <= 1 { tensor.row_l1 = Some(tensor.row_l1.unwrap() + 1); }
        tensor.digest[0] ^= 1;
        let expected = ["public source block norm certificate differs",
            "public source row bound differs", "public source digest differs"][mode];
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut joined = SegmentImport::new(&manifest);
        before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
        KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
        let bytes = frame(&values[&chosen]);
        assert_eq!(ordinary.append(&chosen, 0, &bytes), Err(expected.into()));
        assert_eq!(joined.append(&chosen, 0, &bytes), Err(expected.into()));
        KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), 0));
        assert!(ordinary.0.is_none());
        retired(&mut joined, &chosen);
    }
}

#[test]
fn segment_join_mismatch_precedes_next_invalid_float_inside_and_between_segments() {
    // 0: ordinary nonfinal word; 47: final word of first block; 48:
    // first word of second segment. No later NaN may mask coefficient error.
    for mismatch in [0, 47, 48] {
        for inline_mismatch in [false, true] {
            let (mut manifest, values, chosen) = fixture(7, false);
            if !inline_mismatch { manifest.tensors.get_mut(&chosen).unwrap().upper = (1 << 40) - 1; }
            let mut bytes = frame(&values[&chosen]);
            // Ensure no earlier range failure in the range-only variant.
            if !inline_mismatch {
                let mut changed = values[&chosen].clone();
                for v in &mut changed[..mismatch] { if *v == 1 << 40 { *v = 0; } }
                changed[mismatch] = 1 << 40;
                let tensor = manifest.tensors.get_mut(&chosen).unwrap();
                tensor.public_q18 = None;
                bytes = frame(&changed);
            } else {
                bytes[mismatch * 4..(mismatch + 1) * 4].copy_from_slice(&0.5f32.to_le_bytes());
            }
            bytes[(mismatch + 1) * 4..(mismatch + 2) * 4].copy_from_slice(&f32::NAN.to_le_bytes());
            let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
            let mut joined = SegmentImport::new(&manifest);
            before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
            let expected = Err("public source coefficient/range differs".into());
            assert_eq!(ordinary.append(&chosen, 0, &bytes), expected);
            assert_eq!(joined.append(&chosen, 0, &bytes), expected);
            retired(&mut joined, &chosen);
        }
    }
}

#[test]
fn segment_join_active_scan_invalid_frame_and_callback_unwind_retire_both_owners() {
    for mode in 0..4 {
        let (manifest, values, chosen) = fixture(7, false);
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut joined = SegmentImport::new(&manifest);
        before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
        let prefix = frame(&values[&chosen][..5]);
        ordinary.append(&chosen, 0, &prefix).unwrap();
        joined.append(&chosen, 0, &prefix).unwrap();
        assert!(joined.scan.is_some());
        let bytes = frame(&values[&chosen][5..]);
        if mode == 0 {
            assert_eq!(ordinary.append(&chosen, 6, &bytes), Err("invalid ordered public source frame".into()));
            assert_eq!(joined.append(&chosen, 6, &bytes), Err("invalid ordered public source frame".into()));
        } else if mode == 1 {
            // Existing importer hook: panic immediately after taking both owners.
            PublicSourceImport::unwind_next_append_for_tests();
            let panic = catch_unwind(AssertUnwindSafe(|| joined.append(&chosen, 5, &bytes)))
                .expect_err("must reach append retirement unwind");
            assert_eq!(panic.downcast_ref::<&str>(), Some(&"candidate append retirement unwind"));
        } else {
            // Nonfinal callback effect vs delayed final-word effect, respectively.
            PANIC_AT_WORD.with(|flag| flag.set(Some(if mode == 2 { 6 } else { 47 })));
            let panic = catch_unwind(AssertUnwindSafe(|| joined.append(&chosen, 5, &bytes)))
                .expect_err("must reach chosen word panic");
            assert_eq!(panic.downcast_ref::<IntendedWordPanic>(), Some(&IntendedWordPanic));
            PANIC_AT_WORD.with(|flag| assert_eq!(flag.get(), None));
        }
        retired(&mut joined, &chosen);
    }
}

#[test]
fn segment_join_frame_and_encoder_refusals_match_ordinary_without_widened_acceptance() {
    for mode in 0..9 {
        let (manifest, values, chosen) = fixture(7, false);
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut joined = SegmentImport::new(&manifest);
        before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
        let mut bytes = frame(&values[&chosen]);
        let mut key = chosen.as_str();
        let mut offset = 0;
        let expected = if mode <= 5 { "invalid ordered public source frame" }
            else { "replicated Q18 source range" };
        match mode {
            0 => key = "not-the-pending-key",
            1 => offset = 1,
            2 => bytes.clear(),
            3 => { bytes.pop(); },
            4 => bytes.resize(16388, 0),
            5 => bytes.extend_from_slice(&[0; 4]),
            6 => bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
            7 => bytes[..4].copy_from_slice(&f32::INFINITY.to_le_bytes()),
            _ => bytes[..4].copy_from_slice(&(2f32.powi(23)).to_le_bytes()),
        }
        assert_eq!(ordinary.append(key, offset, &bytes), Err(expected.into()));
        assert_eq!(joined.append(key, offset, &bytes), Err(expected.into()));
        assert!(ordinary.0.is_none());
        retired(&mut joined, &chosen);
    }
}

#[cfg(unix)]
#[test]
fn segment_join_writer_finish_refusal_after_valid_terminal_checks_retires() {
    let (manifest, values, chosen) = fixture(7, true);
    let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
    let mut joined = SegmentImport::new(&manifest);
    before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
    let prefix = frame(&values[&chosen][..5]);
    ordinary.append(&chosen, 0, &prefix).unwrap();
    joined.append(&chosen, 0, &prefix).unwrap();
    ordinary.replace_incomplete_writer_for_tests();
    joined.importer.replace_incomplete_writer_for_tests();
    KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
    let rest = frame(&values[&chosen][5..]);
    let expected = ordinary.append(&chosen, 5, &rest);
    assert_eq!(expected, Err("public snapshot digest or size differs".into()));
    assert_eq!(joined.append(&chosen, 5, &rest), expected);
    KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), 0));
    assert!(ordinary.0.is_none());
    retired(&mut joined, &chosen);
}
