//! Private compiler-consumer experiment. No production routing or work claim.
use super::*;
use super::super::norm_bounds::Window;
use super::super::source::encode_q18_word;
use pllm_models::ModelOperator as Op;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    // Fault site is outside F's captures; never an instrumentation counter.
    static PANIC_AT_WORD: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[derive(Debug, PartialEq, Eq)]
struct IntendedWordPanic;

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileAppend {
    Legacy,
    TakeExact,
    Borrowed,
}

#[cfg(unix)]
const EXACT_FILE_APPENDS: [FileAppend; 2] = [FileAppend::TakeExact, FileAppend::Borrowed];

/// Owns a genuinely constructed importer; only one chosen norm-bearing tensor
/// uses segments. Ordinary append handles all surrounding tensors.
struct SegmentImport {
    importer: PublicSourceImport,
    scan: Option<source_norms::FrameBlockScan>,
    capture_layout: Option<(usize, usize)>,
    #[cfg(unix)]
    file_append: FileAppend,
    #[cfg(unix)]
    observed_file_append: Option<(FileAppend, usize)>,
    #[cfg(unix)]
    file_append_calls: [usize; 3],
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
        Self {
            importer: PublicSourceImport::new(manifest).unwrap(),
            scan: None,
            capture_layout: None,
            #[cfg(unix)]
            file_append: FileAppend::Legacy,
            #[cfg(unix)]
            observed_file_append: None,
            #[cfg(unix)]
            file_append_calls: [0; 3],
        }
    }

    #[cfg(unix)]
    fn with_file_append(manifest: &Manifest, file_append: FileAppend) -> Self {
        Self { file_append, ..Self::new(manifest) }
    }

    #[cfg(unix)]
    fn count_file_append_call(&mut self, arm: FileAppend) {
        let count = &mut self.file_append_calls[arm as usize];
        *count = count.checked_add(1).expect("candidate writer call count overflow");
    }

    #[cfg(unix)]
    fn assert_file_append(&mut self, expected: Option<(FileAppend, usize)>) {
        let mut expected_calls = [0; 3];
        if let Some((arm, _)) = expected {
            expected_calls[arm as usize] = 1;
        }
        assert_eq!(std::mem::take(&mut self.file_append_calls), expected_calls);
        assert_eq!(self.observed_file_append.take(), expected);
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
            let first = encode_q18_word!(&bytes[i * 4..i * 4 + 4],
                "invalid float32 source word", "replicated Q18 source range".into());
            let (f, layout) = measured_identity(|n, window: &mut Window<'_>| -> Result<i64, String> {
                let mut value = first;
                for local in 0..n {
                    window.push(value).map_err(|e| e.to_string())?;
                    // Final word waits for scan record/successor completion.
                    if local + 1 == n { return Ok(value); }
                    let index = i + local;
                    word_effects(tensor, offset + index, index, value, &mut encoded, &mut rows)?;
                    value = encode_q18_word!(&bytes[(index + 1) * 4..(index + 2) * 4],
                        "invalid float32 source word", "replicated Q18 source range".into());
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
        if let Some(writer) = &mut pending.writer {
            #[cfg(unix)]
            {
                // Observe the branch that calls the writer, not the requested
                // mode. No observation inside either frozen writer body.
                let (selected, result) = match self.file_append {
                    FileAppend::Legacy => {
                        self.count_file_append_call(FileAppend::Legacy);
                        (FileAppend::Legacy, writer.write(&encoded))
                    }
                    FileAppend::TakeExact => {
                        self.count_file_append_call(FileAppend::TakeExact);
                        (FileAppend::TakeExact, writer.write_block_stat_for_tests(&encoded))
                    }
                    FileAppend::Borrowed => {
                        self.count_file_append_call(FileAppend::Borrowed);
                        (FileAppend::Borrowed, writer.write_in_place_witness(&encoded))
                    }
                };
                self.observed_file_append = Some((selected, encoded.len()));
                result?;
            }
            #[cfg(not(unix))]
            writer.write(&encoded)?;
        }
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

#[test]
fn segment_join_later_encoder_refusal_precedes_mismatch_and_retires_active_scan() {
    // Ordinal 6 is inside the resumed segment; 48 starts its successor.
    for invalid in [6, 48] {
        let (manifest, values, chosen) = fixture(7, false);
        let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
        let mut joined = SegmentImport::new(&manifest);
        before_chosen(&manifest, &values, &chosen, &mut ordinary, &mut joined);
        let offset = 5;
        let prefix = frame(&values[&chosen][..offset]);
        ordinary.append(&chosen, 0, &prefix).unwrap();
        joined.append(&chosen, 0, &prefix).unwrap();
        assert!(joined.scan.is_some());

        let mut bytes = frame(&values[&chosen][offset..]);
        let at = (invalid - offset) * 4;
        bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&0.5f32.to_le_bytes());
        let expected = Err("replicated Q18 source range".into());
        assert_eq!(ordinary.append(&chosen, offset, &bytes), expected);
        assert_eq!(joined.append(&chosen, offset, &bytes), expected);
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

#[test]
fn segment_join_finish_caller_exposed_endpoint_census() {
    use pllm_core::public_file::PublicFileLogicalWork;
    use std::{alloc::Layout, convert::Infallible, ops::ControlFlow};

    // Static census, not an observed trace. Pin both untouched source tails;
    // the existing file parity and finish-refusal tests exercise these arms.
    fn compact(source: &str) -> String {
        source.split_whitespace().collect()
    }
    const START: &str = "if let Some((writer, completed_key)) = prepare_completed_key(
        &mut pending.norm_state, &mut pending.writer, name,
    )? {
        pending.files.insert(completed_key, writer.finish()?);";
    const AFTER_INSERT: &str = "KEY_FILE_PUBLICATIONS.with(|n| n.set(n.get() + 1));
    }
    pending.cursor += 1;
    pending.offset = 0;
    pending.row_l1 = 0;
    pending.row_squared_norm = 0;
    pending.row_l1_squared_sum = 0;
    }";
    let ordinary = ordinary_append_source(include_str!("public_source.rs"));
    for (source, signature, publication_cfg, restore) in [
        (ordinary.as_str(), "pub fn append(", "#[cfg(test)]",
            "self.0 = Some(pending); Ok(())"),
        (include_str!("public_source_segment_join_tests.rs"), "fn append(", "",
            "self.scan = scan; self.importer.0 = Some(pending); Ok(())"),
    ] {
        let after_signature = source.split_once(signature).unwrap().1;
        let append = compact(after_signature.split_once("\n    }").unwrap().0);
        let start = compact(START);
        assert_eq!(append.matches(start.as_str()).count(), 1);
        assert_eq!(append.split_once(start.as_str()).unwrap().1,
            compact(&[publication_cfg, AFTER_INSERT, restore].concat()));
    }

    type Files = BTreeMap<String, PublicFile>;
    type Finished = Result<PublicFile, String>;
    type Residual = Result<Infallible, String>;
    type Flow = ControlFlow<Residual, PublicFile>;
    type Appended = Result<(), String>;
    type InsertActual<'a> = (&'a mut Files, String, PublicFile);
    type Inserted = Option<PublicFile>;
    let _: fn(PublicFileWriter) -> Finished = PublicFileWriter::finish;
    let _: fn(&mut Files, String, PublicFile) -> Inserted = Files::insert;
    let _: fn(String) -> String = <String as From<String>>::from;
    let _: fn(&mut PublicSourceImport, &str, usize, &[u8]) -> Appended = PublicSourceImport::append;
    let _: fn(&mut SegmentImport, &str, usize, &[u8]) -> Appended = SegmentImport::append;

    type Endpoint = (&'static str, u64, Layout);
    macro_rules! endpoint {
        ($name:literal, $count:literal, $t:ty) => { ($name, $count, Layout::new::<$t>()) };
    }
    fn checked(rows: &[Endpoint], expected: &[Endpoint], calls: u64, expected_calls: &[&str])
        -> Option<PublicFileLogicalWork>
    {
        // Exact named rows, not just equal aggregate bytes. Reject duplicate
        // keys even if the expectation were accidentally edited to match.
        if rows != expected || rows.iter().enumerate().any(|(i, r)| rows[..i].iter().any(|p| p.0 == r.0)) {
            return None;
        }
        if calls != u64::try_from(expected_calls.len()).ok()?
            || expected_calls.iter().enumerate().any(|(i, key)| {
                expected_calls[..i].contains(key) || !expected.iter().any(|row| row.0 == *key)
            })
        {
            return None;
        }
        let (n, b) = rows.iter().try_fold((0u64, 0usize), |(n, b), (_, count, layout)| {
            Some((n.checked_add(*count)?,
                b.checked_add(usize::try_from(*count).ok()?.checked_mul(layout.size())?)?))
        })?;
        PublicFileLogicalWork::checked_source_union(n, calls, b, 0)
    }
    let pin = |name, rows: &[Endpoint], expected: &[Endpoint], n: u64, calls, expected_calls: &[&str]| {
        let q = checked(rows, expected, calls, expected_calls)
            .unwrap_or_else(|| panic!("endpoint census: {name}"));
        let k = expected_calls.len() as u64;
        let visits = n + 2 * k;
        let b = expected.iter().map(|(_, count, layout)| u128::from(*count) * layout.size() as u128)
            .sum::<u128>();
        let bytes = 2 * b * u128::from(visits + 1);
        assert_eq!(q.control_bytes as u128, b);
        assert_eq!((q.helper_calls, q.visits, u128::from(q.potential_bytes)), (k, visits, bytes));
        assert_eq!(u128::from(q.total_work().unwrap()), u128::from(k + visits) + bytes);
        eprintln!("finish caller {name}: N={n} K={k} B={} work={}", q.control_bytes, q.total_work().unwrap());
    };

    // Core already counts finish return AND receipt. Start at Try's new
    // argument; don't count the writer, finish receipt, or key preparation.
    let dispatch = [endpoint!("Try actual/formal", 2, (Finished,)),
        endpoint!("flow return/receipt", 2, Flow)];
    let l = Layout::new::<ControlFlow<Result<Infallible, String>, PublicFile>>();
    pin("dispatch (either arm)", &dispatch, &[
        ("Try actual/formal", 2, Layout::new::<(Result<PublicFile, String>,)>()),
        ("flow return/receipt", 2, l),
    ], 4, 1, &["Try actual/formal"]);

    // The receiver and key were evaluated before finish; the insert tuple
    // completes only on Continue. The Option carrier is independent of its
    // discriminant. No claim about replacement, tree body, heap or drop body.
    let success = [endpoint!("Continue construction", 1, Flow),
        endpoint!("insert actual/formal", 2, InsertActual<'_>),
        endpoint!("insert return/receipt", 2, Inserted),
        endpoint!("discard Option", 1, &mut Inserted)];
    let success_expected = [
        ("Continue construction", 1, l),
        ("insert actual/formal", 2, Layout::new::<(&mut BTreeMap<String, PublicFile>, String, PublicFile)>()),
        ("insert return/receipt", 2, Layout::new::<Option<PublicFile>>()),
        ("discard Option", 1, Layout::new::<&mut Option<PublicFile>>()),
    ];
    let success_calls = ["insert actual/formal", "discard Option"];
    pin("ready -> insert/discard", &success, &success_expected, 6, 2, &success_calls);

    // As in Core's Try census, residual Err construction includes its payload;
    // count the outer Break separately. FromResidual delegates to identity
    // From. The pending key is retired shallowly, not passed to insert.
    let refusal = [endpoint!("residual Err construction", 1, Residual),
        endpoint!("Break construction", 1, Flow),
        endpoint!("FromResidual actual/formal", 2, (Residual,)),
        endpoint!("identity From actual/formal", 2, (String,)),
        endpoint!("identity From return/Err payload", 2, String),
        endpoint!("FromResidual Err construction/return/receipt", 3, Appended),
        endpoint!("unpassed key retirement", 1, &mut String),
        endpoint!("append Err return/receipt", 2, Appended)];
    let string = Layout::new::<String>();
    let appended = Layout::new::<Result<(), String>>();
    let refusal_expected = [
        ("residual Err construction", 1, Layout::new::<Result<Infallible, String>>()),
        ("Break construction", 1, l),
        ("FromResidual actual/formal", 2, Layout::new::<(Result<Infallible, String>,)>()),
        ("identity From actual/formal", 2, Layout::new::<(String,)>()),
        ("identity From return/Err payload", 2, string),
        ("FromResidual Err construction/return/receipt", 3, appended),
        ("unpassed key retirement", 1, Layout::new::<&mut String>()),
        ("append Err return/receipt", 2, appended),
    ];
    let refusal_calls = ["FromResidual actual/formal", "identity From actual/formal", "unpassed key retirement"];
    pin("refusal -> append Err", &refusal, &refusal_expected, 14, 3, &refusal_calls);
    // Endpoint rows still match, but omitting the key-retirement call is wrong.
    assert_eq!(checked(&refusal, &refusal_expected, 2, &refusal_calls), None);
    let mut missing = refusal.to_vec();
    missing.retain(|row| row.0 != "unpassed key retirement");
    assert_eq!(checked(&missing, &refusal_expected, 3, &refusal_calls), None);
    let mut duplicate = success;
    duplicate[3] = success[2];
    assert_eq!(checked(&duplicate, &success_expected, 2, &success_calls), None);
    assert_eq!(checked(&duplicate, &duplicate, 2, &success_calls), None);
    let mut wrong = success;
    // Same extent, wrong alignment: byte-only aggregates would accept this.
    const INSERT_WIDTH: usize = size_of::<InsertActual<'static>>();
    wrong[1].2 = Layout::new::<[u8; INSERT_WIDTH]>();
    assert_ne!(wrong[1].2, success[1].2);
    assert_eq!(checked(&wrong, &success_expected, 2, &success_calls), None);

    // Subsequent success only, not part of insert or a refusal reserve. Count
    // primitive source operands/destinations, not implicit compiler temporaries.
    let reset = [endpoint!("cursor read/literal/store", 3, usize),
        endpoint!("offset literal/store", 2, usize),
        endpoint!("row_l1 literal/store", 2, u64),
        endpoint!("row_squared_norm literal/store", 2, u128),
        endpoint!("row_l1_squared_sum literal/store", 2, u128)];
    pin("post-insert reset", &reset, &[
        ("cursor read/literal/store", 3, Layout::new::<usize>()),
        ("offset literal/store", 2, Layout::new::<usize>()),
        ("row_l1 literal/store", 2, Layout::new::<u64>()),
        ("row_squared_norm literal/store", 2, Layout::new::<u128>()),
        ("row_l1_squared_sum literal/store", 2, Layout::new::<u128>()),
    ], 11, 0, &[]);
    let restore = [endpoint!("Pending into Some", 1, Pending),
        endpoint!("Some construction/slot store", 2, Option<Pending>),
        endpoint!("append Ok construction/return/receipt", 3, Appended)];
    pin("common Pending restore and Ok", &restore, &[
        ("Pending into Some", 1, Layout::new::<Pending>()),
        ("Some construction/slot store", 2, Layout::new::<Option<Pending>>()),
        ("append Ok construction/return/receipt", 3, appended),
    ], 6, 0, &[]);
    let scan = [endpoint!("scan move/slot store", 2, Option<source_norms::FrameBlockScan>)];
    pin("witness-only scan slot restore", &scan, &[
        ("scan move/slot store", 2, Layout::new::<Option<source_norms::FrameBlockScan>>()),
    ], 2, 0, &[]);

    // Not a live/peak census: the actual BlockNorms Vec in ordinary append
    // drops at the end of the norm check, but in the witness it remains live
    // through insertion/reset (or until early return). Its retirement/backing,
    // encoded-buffer cleanup and Pending retirement on failure are outside
    // these exposed endpoints. No funding or native-work claim.
}

#[cfg(unix)]
const WRITER_FRAME_WORDS: usize = 4096;
#[cfg(unix)]
const WRITER_TENSOR: &str = "model.layers.0.self_attn.k_proj.weight";

#[cfg(unix)]
fn exact_writer_fixture() -> (Manifest, BTreeMap<String, Vec<i64>>) {
    // CONFIG's 12x12 norm tensor cannot reach the frame cap. Four KV heads
    // of width 16 give K projection 64x128, with two norm blocks per frame.
    let config = br#"{"model_type":"llama","hidden_size":128,"intermediate_size":128,
        "num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":4,
        "vocab_size":3,"max_position_embeddings":64,"rope_theta":10000,
        "rms_norm_eps":0.000001,"tie_word_embeddings":false,"hidden_act":"silu",
        "attention_bias":false,"head_dim":16,"attention_dropout":0.0,"use_cache":true}"#;
    let mut execution = ExecutionPolicy::default();
    execution.range_policy = RangePolicy::Checked;
    let shapes = Program::source_shapes_with_policy(config, 1, 1, WeightMode::Public, execution).unwrap();
    let plan = program::lower_with_weights(config, 1, 1, WeightMode::Public).unwrap();
    let inline: std::collections::BTreeSet<_> = plan.prefill.operations.iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes.get("weight").unwrap().as_str().unwrap()).collect();
    let mut values = BTreeMap::new();
    let tensors = shapes.into_iter().map(|(key, shape)| {
        let chosen = key == WRITER_TENSOR;
        let mut v = vec![0i64; shape.iter().product::<usize>()];
        if chosen {
            assert_eq!(shape, [64, 128]);
            assert_eq!(v.len(), 2 * WRITER_FRAME_WORDS);
            v[WRITER_FRAME_WORDS - 1] = 128;
            v[WRITER_FRAME_WORDS] = 37;
        }
        let encoded: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = SourceTensor { shape, lower: 0, upper: 128,
            digest: Sha256::digest(&encoded).into(),
            public_q18: inline.contains(key.as_str()).then(|| v.clone()),
            row_l1: chosen.then_some(128), row_squared_norm: chosen.then_some(128 * 128),
            row_l1_squared_sum: chosen.then_some(128 * 128 + 37 * 37) };
        values.insert(key.clone(), v);
        (key, tensor)
    }).collect::<BTreeMap<_, _>>();
    assert!(tensors[WRITER_TENSOR].public_q18.is_none());
    let mut norms = SourceNorms::new();
    for (key, (r, c, b)) in source_norms::requests(&plan.prefill).unwrap() {
        let mut scan = source_norms::BlockScan::new(r, c, b).unwrap();
        scan.append(0, &values[&key]).unwrap();
        norms.insert(key, scan.finish().unwrap());
    }
    assert_eq!(norms[WRITER_TENSOR].geometry(), (64, 128, 16));
    let manifest = Manifest { schema: "pllm.replicated-decoder.manifest.v1".into(),
        weights: WeightMode::Public, execution, config: config.to_vec(), rows: 1, outputs: 1,
        source: [1; 32], composition: [2; 32], session: [3; 32], tensors, norms, program: [0; 32] };
    (manifest, values)
}

#[cfg(unix)]
fn append_writer_fixture_tensor(
    key: &str, values: &[i64], ordinary: &mut PublicSourceImport, exact: &mut SegmentImport,
) {
    assert_ne!(key, WRITER_TENSOR);
    for (index, chunk) in values.chunks(WRITER_FRAME_WORDS).enumerate() {
        let offset = index * WRITER_FRAME_WORDS;
        let bytes = frame(chunk);
        ordinary.append(key, offset, &bytes).unwrap();
        exact.importer.append(key, offset, &bytes).unwrap();
        assert_eq!(state(ordinary), state(&exact.importer));
    }
}

#[cfg(unix)]
#[test]
fn segment_join_exact_file_writer_two_full_frames_match_ordinary() {
    let (manifest, values) = exact_writer_fixture();
    let registry = SourceRegistry::from_manifest(&manifest).unwrap();
    for file_append in EXACT_FILE_APPENDS {
        compare_two_full_writer_frames(&manifest, &values, &registry, file_append);
    }
}

#[cfg(unix)]
fn compare_two_full_writer_frames(
    manifest: &Manifest, values: &BTreeMap<String, Vec<i64>>, registry: &SourceRegistry<'_>,
    file_append: FileAppend,
) {
    let file_count = manifest.tensors.values().filter(|t| t.public_q18.is_none()).count();
    let mut ordinary = PublicSourceImport::new(manifest).unwrap();
    let mut exact = SegmentImport::with_file_append(manifest, file_append);
    KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
    for (key, words) in values {
        if key != WRITER_TENSOR {
            append_writer_fixture_tensor(key, words, &mut ordinary, &mut exact);
            continue;
        }
        let published_before = KEY_FILE_PUBLICATIONS.with(|n| n.get());
        for (index, chunk) in words.chunks(WRITER_FRAME_WORDS).enumerate() {
            let offset = index * WRITER_FRAME_WORDS;
            let raw = frame(chunk);
            assert_eq!(raw.len(), 16384);
            ordinary.append(key, offset, &raw).unwrap();
            exact.append(key, offset, &raw).unwrap();
            exact.assert_file_append(Some((file_append, WRITER_FRAME_WORDS * 8)));
            assert_eq!(state(&ordinary), state(&exact.importer));
            let pending = exact.importer.0.as_ref().unwrap();
            assert_eq!(exact.scan.is_some(), index == 0);
            assert_eq!(pending.writer.is_some(), index == 0);
            assert_eq!(pending.files.contains_key(key), index == 1);
            KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), published_before + 2 * index));
        }
    }
    KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), 2 * file_count));

    // Build the byte oracle without the import encoder or either writer.
    let frame_bytes = WRITER_FRAME_WORDS * 8;
    let mut expected = vec![0; 2 * frame_bytes];
    expected[frame_bytes - 8] = 0x80;
    expected[frame_bytes] = 37;
    let digest: [u8; 32] = Sha256::digest(&expected).into();
    assert_eq!(manifest.tensors[WRITER_TENSOR].digest, digest);
    let ordinary = ordinary.finish().unwrap();
    let exact = exact.importer.finish().unwrap();
    let max = |bytes: &[u8]| bytes.iter().map(|&b| u32::from((b as i8).unsigned_abs())).max().unwrap();
    for source in [&ordinary, &exact] {
        assert_eq!(source.binding, registry.binding());
        assert_eq!(source.check_registry(registry), Ok(()));
        assert_eq!(source.files.len(), file_count);
        let file = &source.files[WRITER_TENSOR];
        assert_eq!(file.size(), expected.len() as u64);
        let mut actual = vec![0; expected.len()];
        file.read(0, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(<[u8; 32]>::from(Sha256::digest(&actual)), digest);
        assert_eq!(file.digest(), digest);
        assert_eq!(max(&actual[..frame_bytes]), 128);
        assert_eq!(max(&actual[frame_bytes..]), 37);
        assert_eq!(file.max_i8_for_tests(), max(&actual));
    }
    let backing = |source: &PublicSource| {
        let id = source.files[WRITER_TENSOR].backing().unwrap().unwrap();
        (id.device, id.file)
    };
    assert_ne!(backing(&ordinary), backing(&exact));
}

#[cfg(unix)]
#[test]
fn segment_join_exact_file_writer_refusal_preserves_precedence_and_retires() {
    for refusal in ["finish", "word", "certificate", "row", "digest"] {
        let (mut manifest, values) = exact_writer_fixture();
        let words = &values[WRITER_TENSOR];
        let (r, c, b) = manifest.norms[WRITER_TENSOR].geometry();
        let mut tail = frame(&words[WRITER_FRAME_WORDS..]);
        let expected = match refusal {
            "word" => {
                tail[..4].copy_from_slice(&f32::NAN.to_le_bytes());
                "replicated Q18 source range"
            }
            "certificate" => {
                let mut zero = source_norms::BlockScan::new(r, c, b).unwrap();
                zero.append(0, &vec![0; r * c]).unwrap();
                manifest.norms.insert(WRITER_TENSOR.into(), zero.finish().unwrap());
                "public source block norm certificate differs"
            }
            "row" => {
                manifest.tensors.get_mut(WRITER_TENSOR).unwrap().row_l1 = Some(129);
                "public source row bound differs"
            }
            "digest" => {
                manifest.tensors.get_mut(WRITER_TENSOR).unwrap().digest[0] ^= 1;
                "public source digest differs"
            }
            _ => "public snapshot digest or size differs",
        };
        let prefix = frame(&words[..WRITER_FRAME_WORDS]);
        for file_append in EXACT_FILE_APPENDS {
            let mut ordinary = PublicSourceImport::new(&manifest).unwrap();
            let mut exact = SegmentImport::with_file_append(&manifest, file_append);
            for (key, words) in values.iter().take_while(|(key, _)| key.as_str() != WRITER_TENSOR) {
                append_writer_fixture_tensor(key, words, &mut ordinary, &mut exact);
            }
            KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
            ordinary.append(WRITER_TENSOR, 0, &prefix).unwrap();
            exact.append(WRITER_TENSOR, 0, &prefix).unwrap();
            let full_write = Some((file_append, WRITER_FRAME_WORDS * 8));
            exact.assert_file_append(full_write);
            assert!(exact.scan.is_some());
            // The replacement still accepts frame two but cannot finish without
            // frame one. Earlier source refusals must not be masked by that error.
            ordinary.replace_incomplete_writer_for_tests();
            exact.importer.replace_incomplete_writer_for_tests();
            assert_eq!(ordinary.append(WRITER_TENSOR, WRITER_FRAME_WORDS, &tail), Err(expected.into()));
            assert_eq!(exact.append(WRITER_TENSOR, WRITER_FRAME_WORDS, &tail), Err(expected.into()));
            exact.assert_file_append(if refusal == "word" { None } else { full_write });
            KEY_FILE_PUBLICATIONS.with(|n| assert_eq!(n.get(), 0));
            assert!(ordinary.0.is_none());
            retired(&mut exact, WRITER_TENSOR);
            for importer in [ordinary, exact.importer] {
                assert_eq!(importer.finish().err().as_deref(), Some("public source importer is retired"));
            }
        }
    }
}
