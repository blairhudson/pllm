//! Dormant exact file-table ownership witness; no production routing or quote.
#![cfg(unix)] // The fixture uses explicit-directory file observation.

use super::*;
use super::row_witness_tests::append_row_witness_exact;
use pllm_core::exact_buffer::{layout_bytes, ExactBuffer};
use pllm_core::public_file::FileBacking;
use pllm_models::{DecoderGraph, DecoderMode, ModelOperation, ModelOperator};
use std::{os::unix::fs::MetadataExt, path::Path};

type FilePair = (String, PublicFile);

struct ExactSourceImport(Option<ExactPending>);

struct ExactPending {
    // Retire the initialized prefix before pending's directory and sponsors.
    files: ExactBuffer<FilePair>,
    pending: Pending,
}

struct ExactPublicFiles {
    files: Box<[FilePair]>,
    directory: Option<Arc<dyn SnapshotDirectory>>,
    binding: [u8; 32],
}

impl ExactSourceImport {
    fn new(registry: &SourceRegistry<'_>, directory: Arc<dyn SnapshotDirectory>)
        -> Result<Self, Error>
    {
        let mut import = PublicSourceImport::new_checked_location(
            registry, 0, MAX_PROGRAM_BYTES, Some(directory),
        )?;
        let pending = import.0.take().ok_or(Error::Retired)?;
        // Extra filtered traversal over authenticated records; no savings claim
        // or change to the ordinary import admission arithmetic.
        let count = registry.source_records().values().filter(|t| t.public_q18.is_none()).count();
        let files = ExactBuffer::new(count).map_err(|_| Error::Allocation)?;
        Ok(Self(Some(ExactPending { files, pending })))
    }

    fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String> {
        let mut owned = self.0.take().ok_or("public source importer is retired")?;
        append_row_witness_exact(&mut owned.pending, &mut owned.files, key, offset, bytes)?;
        self.0 = Some(owned);
        Ok(())
    }

    fn finish(mut self) -> Result<ExactPublicFiles, String> {
        let owned = self.0.take().ok_or("public source importer is retired")?;
        let pending = &owned.pending;
        if pending.cursor != pending.tensors.len()
            || pending.offset != 0
            || pending.writer.is_some()
        {
            return Err("incomplete public source import".into());
        }
        Ok(ExactPublicFiles {
            files: owned.files.finish().map_err(|_| "incomplete exact file table")?,
            directory: owned.pending.directory,
            binding: owned.pending.binding,
        })
    }
}

impl ExactPublicFiles {
    fn check_registry(&self, registry: &SourceRegistry<'_>) -> Result<(), Error> {
        if self.binding != registry.binding() {
            return Err(Error::Binding);
        }
        let mut actual = self.files.iter();
        let mut expected = registry.files();
        loop {
            match (actual.next(), expected.next()) {
                (Some((key, file)), Some(descriptor))
                    if key.as_str() == descriptor.key
                        && file.digest() == descriptor.digest
                        && file.size() == descriptor.lanes as u64 * 8 => {}
                (None, None) if !self.files.is_empty() => return Ok(()),
                _ => return Err(Error::Binding),
            }
        }
    }

    fn file(&self, key: &str) -> Result<&PublicFile, Error> {
        let index = self.files.binary_search_by(|(name, _)| name.as_str().cmp(key))
            .map_err(|_| Error::Binding)?;
        Ok(&self.files[index].1)
    }
}

struct Directory(tempfile::TempDir);

impl SnapshotDirectory for Directory {
    fn path(&self) -> &Path { self.0.path() }

    fn check_file(&self, backing: FileBacking) -> Result<(), String> {
        let device = self.path().metadata().map_err(|e| e.to_string())?.dev();
        if device == backing.device { Ok(()) } else { Err("fixture device differs".into()) }
    }
}

fn directory() -> Arc<dyn SnapshotDirectory> {
    Arc::new(Directory(tempfile::tempdir().unwrap()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault { None, Norm, Row, Digest, Extent }

fn fixture(with_files: bool, fault: Fault, run: impl FnOnce(&SourceRegistry<'_>)) {
    let op = |id: &str, operator, input: &str, output_shape, weight: &str| ModelOperation {
        id: id.into(), operator, layer: None, state_kind: None,
        inputs: vec![input.into()], output_shape,
        attributes: serde_json::json!({"weight": weight}),
    };
    let last_rows: usize = if fault == Fault::Extent { 6 } else { 4 };
    let mut graph = DecoderGraph {
        mode: DecoderMode::Prefill, batch: 1, query_sequence: 1, maximum_key_sequence: 1,
        operations: vec![op("rms", ModelOperator::RmsNorm, "input", vec![1, 2], "m.gamma")],
        state_inputs: vec![], state_outputs: vec![], output: "last_rms".into(),
    };
    if with_files {
        graph.operations.extend([
            op("a", ModelOperator::Linear, "rms", vec![1, 2], "a.matrix"),
            op("a.rot", ModelOperator::RotaryEmbedding, "a", vec![1, 1, 1, 2], ""),
            op("z", ModelOperator::Linear, "rms", vec![1, last_rows as u64], "z.matrix"),
            op("z.rot", ModelOperator::RotaryEmbedding, "z", vec![1, 1, 1, 2], ""),
        ]);
    }
    graph.operations.push(op("last_rms", ModelOperator::RmsNorm, "rms", vec![1, 2], "zz.gamma"));
    let mut records = BTreeMap::<String, SourceTensor>::new();
    let mut shapes = BTreeMap::new();
    // Out-of-order insertion; inline gamma both between and after sorted files.
    for (key, shape, inline, value) in [
        ("z.matrix", vec![last_rows, 2], false, 3 * ONE),
        ("zz.gamma", vec![2], true, 4 * ONE),
        ("m.gamma", vec![2], true, 2 * ONE),
        ("a.matrix", vec![2, 2], false, ONE),
    ] {
        if !with_files && !inline { continue; }
        let lanes = shape.iter().product::<usize>();
        let last_file = key == "z.matrix";
        let digest_lanes = if last_file && fault == Fault::Extent { 8 } else { lanes };
        let mut digest: [u8; 32] = Sha256::digest(value.to_le_bytes().repeat(digest_lanes)).into();
        if last_file && matches!(fault, Fault::Norm | Fault::Row | Fault::Digest) {
            digest[0] ^= 1;
        }
        let row_l1 = (2 * value) as u64;
        let square = 2 * (value as u128).pow(2);
        shapes.insert(key.into(), shape.clone());
        records.insert(key.into(), SourceTensor {
            shape, lower: 0, upper: value,
            digest,
            public_q18: inline.then(|| vec![value; lanes]),
            row_l1: (!inline).then_some(row_l1),
            row_squared_norm: (!inline).then_some(if last_file && matches!(fault, Fault::Norm | Fault::Row) {
                square - 1
            } else { square }),
            row_l1_squared_sum: (!inline).then_some((lanes / 2) as u128 * u128::from(row_l1).pow(2)),
        });
    }
    let mut norms = SourceNorms::new();
    for (key, (rows, columns, block_rows)) in source_norms::requests(&graph).unwrap() {
        let value = if fault == Fault::Norm && key == "z.matrix" { 0 } else { records[&key].upper };
        let mut scan = source_norms::BlockScan::new(rows, columns, block_rows).unwrap();
        scan.append(0, &vec![value; rows * columns]).unwrap();
        norms.insert(key, scan.finish().unwrap());
    }
    let mut execution = ExecutionPolicy::default();
    execution.range_policy = RangePolicy::Checked;
    let validated = program::validate_source_records(
        &graph, &shapes, &records, WeightMode::Public, execution, &norms,
    ).unwrap();
    run(&SourceRegistry::from_validated(validated).unwrap());
}

fn frame(tensor: &SourceTensor, lanes: usize) -> Vec<u8> {
    ((tensor.upper / ONE) as f32).to_le_bytes().repeat(lanes)
}

fn ordinary(registry: &SourceRegistry<'_>, location: &Arc<dyn SnapshotDirectory>) -> PublicSourceImport {
    PublicSourceImport::new_checked_location(registry, 0, MAX_PROGRAM_BYTES, Some(Arc::clone(location))).unwrap()
}

fn append_both(
    ordinary: &mut PublicSourceImport, exact: &mut ExactSourceImport,
    key: &str, offset: usize, bytes: &[u8],
) -> Result<(), String> {
    let baseline = ordinary.append(key, offset, bytes);
    assert_eq!(exact.append(key, offset, bytes), baseline);
    if baseline.is_ok() {
        let a = ordinary.0.as_ref().unwrap();
        let b = &exact.0.as_ref().unwrap().pending;
        assert!(b.files.is_empty());
        assert_eq!((b.cursor, b.offset, b.writer.is_some(), b.norm_scan.is_some()),
            (a.cursor, a.offset, a.writer.is_some(), a.norm_scan.is_some()));
        assert_eq!((b.row_sum, b.row_l1, b.row_square_sum, b.row_squared_norm, b.row_l1_squared_sum),
            (a.row_sum, a.row_l1, a.row_square_sum, a.row_squared_norm, a.row_l1_squared_sum));
    } else {
        assert!(ordinary.0.is_none() && exact.0.is_none());
    }
    baseline
}

#[test]
fn exact_files_match_ordinary_import_in_registry_order() {
    for with_files in [true, false] {
        fixture(with_files, Fault::None, |registry| {
            let location = directory();
            let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
            let mut ordinary = ordinary(registry, &location);
            let publications = PublicSourceImport::key_file_publications_for_tests();
            for (key, tensor) in registry.source_records() {
                let lanes = tensor.shape.iter().product::<usize>();
                append_both(&mut ordinary, &mut exact, key, 0, &frame(tensor, 1)).unwrap();
                if tensor.public_q18.is_none() {
                    let p = &exact.0.as_ref().unwrap().pending;
                    assert!(p.norm_scan.is_some() && p.writer.is_some() && p.row_sum > 0);
                }
                append_both(&mut ordinary, &mut exact, key, 1, &frame(tensor, lanes - 1)).unwrap();
            }
            let exact = exact.finish().unwrap();
            let ordinary = ordinary.finish().unwrap();
            let count = if with_files { 2 } else { 0 };
            assert_eq!(PublicSourceImport::key_file_publications_for_tests() - publications, 2 * count);
            assert_eq!(exact.files.len(), count);
            assert_eq!(ordinary.files.len(), count);
            assert_eq!(layout_bytes::<FilePair>(count).unwrap(), std::mem::size_of_val(&*exact.files));
            assert_eq!(exact.binding, registry.binding());
            assert_eq!(exact.binding, ordinary.binding);
            assert!(Arc::ptr_eq(&location, exact.directory.as_ref().unwrap()));
            assert!(Arc::ptr_eq(&location, ordinary.directory.as_ref().unwrap()));
            assert_eq!(Arc::strong_count(&location), 3 + 2 * count);
            assert_eq!(ordinary.check_registry(registry).is_ok(), with_files);
            assert_eq!(exact.check_registry(registry).is_ok(), with_files);
            assert!(exact.files.windows(2).all(|w| w[0].0 < w[1].0));
            for (ordinal, key, tensor, norm) in registry.records() {
                assert!(norm.is_some());
                let (stored, file) = &exact.files[ordinal];
                assert_eq!(stored.as_str(), key);
                assert!(std::ptr::eq(file, exact.file(key).unwrap()));
                let baseline = ordinary.file(key).unwrap();
                assert_eq!(file.digest(), tensor.digest);
                assert_eq!(file.digest(), baseline.digest());
                assert_eq!(file.size(), baseline.size());
                let expected = tensor.upper.to_le_bytes().repeat(tensor.shape.iter().product());
                assert_eq!(file.size(), expected.len() as u64);
                for file in [file, baseline] {
                    let mut bytes = vec![0; expected.len()];
                    file.read(0, &mut bytes).unwrap();
                    assert_eq!(bytes, expected);
                }
            }
            for missing in ["m.gamma", "zz.gamma", "missing"] {
                assert!(matches!(exact.file(missing), Err(Error::Binding)));
                assert!(matches!(ordinary.file(missing), Err(Error::Binding)));
            }
            let alias = with_files.then(|| exact.file("a.matrix").unwrap().clone());
            drop(exact);
            assert_eq!(Arc::strong_count(&location), 2 + count + with_files as usize);
            let path = location.path().to_owned();
            drop(ordinary);
            drop(location);
            assert_eq!(path.exists(), with_files);
            drop(alias);
            assert!(!path.exists());
        });
    }
}

fn prefix(registry: &SourceRegistry<'_>, ordinary: &mut PublicSourceImport, exact: &mut ExactSourceImport) {
    for key in ["a.matrix", "m.gamma"] {
        let tensor = &registry.source_records()[key];
        append_both(ordinary, exact, key, 0, &frame(tensor, tensor.shape.iter().product())).unwrap();
    }
}

#[test]
fn exact_append_refusals_match_ordinary_and_retire_prefix() {
    for (fault, key, offset, expected) in [
        (Fault::None, "a.matrix", 1, "invalid ordered public source frame"),
        (Fault::None, "z.matrix", 0, "invalid ordered public source frame"),
        (Fault::Norm, "z.matrix", 1, "public source block norm certificate differs"),
        (Fault::Row, "z.matrix", 1, "public source row bound differs"),
        (Fault::Digest, "z.matrix", 1, "public source digest differs"),
    ] {
        fixture(true, fault, |registry| {
            let location = directory();
            let mut ordinary = ordinary(registry, &location);
            let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
            prefix(registry, &mut ordinary, &mut exact);
            let z = &registry.source_records()["z.matrix"];
            append_both(&mut ordinary, &mut exact, "z.matrix", 0, &frame(z, 1)).unwrap();
            assert_eq!(Arc::strong_count(&location), 7); // two owners, prefixes and writers, plus caller
            let publications = PublicSourceImport::key_file_publications_for_tests();
            assert_eq!(append_both(&mut ordinary, &mut exact, key, offset, &frame(z, 7)), Err(expected.into()));
            assert_eq!(PublicSourceImport::key_file_publications_for_tests(), publications);
            assert_eq!(Arc::strong_count(&location), 1);
            assert_eq!(append_both(&mut ordinary, &mut exact, "z.matrix", 1, &frame(z, 7)),
                Err("public source importer is retired".into()));
            assert_eq!(exact.finish().err().as_deref(), Some("public source importer is retired"));
        });
    }
}

#[test]
fn exact_writer_finish_refusal_and_append_unwind_are_sticky() {
    fixture(true, Fault::None, |registry| {
        for unwind in [false, true] {
            let location = directory();
            let mut ordinary = ordinary(registry, &location);
            let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
            prefix(registry, &mut ordinary, &mut exact);
            let z = &registry.source_records()["z.matrix"];
            append_both(&mut ordinary, &mut exact, "z.matrix", 0, &frame(z, 1)).unwrap();
            let tail = frame(z, 7);
            let publications = PublicSourceImport::key_file_publications_for_tests();
            assert_eq!(Arc::strong_count(&location), 7);
            if unwind {
                use std::panic::{catch_unwind, AssertUnwindSafe};
                PublicSourceImport::unwind_next_append_for_tests();
                assert!(catch_unwind(AssertUnwindSafe(|| ordinary.append("z.matrix", 1, &tail))).is_err());
                assert_eq!(Arc::strong_count(&location), 4);
                PublicSourceImport::unwind_next_append_for_tests();
                assert!(catch_unwind(AssertUnwindSafe(|| exact.append("z.matrix", 1, &tail))).is_err());
            } else {
                ordinary.replace_incomplete_writer_for_tests();
                let ExactPending { files, pending } = exact.0.take().unwrap();
                let mut import = PublicSourceImport(Some(pending));
                import.replace_incomplete_writer_for_tests();
                exact.0 = Some(ExactPending { files, pending: import.0.take().unwrap() });
                assert_eq!(append_both(&mut ordinary, &mut exact, "z.matrix", 1, &tail),
                    Err("public snapshot digest or size differs".into()));
            }
            assert_eq!(Arc::strong_count(&location), 1);
            assert_eq!(PublicSourceImport::key_file_publications_for_tests(), publications);
            assert_eq!(append_both(&mut ordinary, &mut exact, "z.matrix", 1, &tail),
                Err("public source importer is retired".into()));
        }
    });
}

#[test]
fn exact_inline_refusal_after_all_files_retires_full_prefix() {
    fixture(true, Fault::None, |registry| {
        let location = directory();
        let mut ordinary = ordinary(registry, &location);
        let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
        prefix(registry, &mut ordinary, &mut exact);
        append_both(&mut ordinary, &mut exact, "z.matrix", 0,
            &frame(&registry.source_records()["z.matrix"], 8)).unwrap();
        assert_eq!(Arc::strong_count(&location), 7);
        // Zero is in range but disagrees with the trailing inline coefficient.
        assert_eq!(append_both(&mut ordinary, &mut exact, "zz.gamma", 0, &0f32.to_le_bytes()),
            Err("public source coefficient/range differs".into()));
        assert_eq!(Arc::strong_count(&location), 1);
    });
}

#[test]
fn exact_slot_faults_retire_prefix_without_bypassing_import_gates() {
    fixture(true, Fault::None, |registry| {
        for capacity in [1, 3] {
            let location = directory();
            let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
            // Fault injection only: real exact construction counts both files.
            exact.0.as_mut().unwrap().files = ExactBuffer::new(capacity).unwrap();
            for (key, tensor) in registry.source_records() {
                let publications = PublicSourceImport::key_file_publications_for_tests();
                let result = exact.append(key, 0, &frame(tensor, tensor.shape.iter().product()));
                if capacity == 1 && key == "z.matrix" {
                    assert_eq!(result, Err("exact file table full".into()));
                    assert_eq!(PublicSourceImport::key_file_publications_for_tests(), publications);
                    assert!(exact.0.is_none());
                    break;
                }
                result.unwrap();
            }
            if capacity == 3 {
                assert_eq!(Arc::strong_count(&location), 4);
                assert_eq!(exact.finish().err().as_deref(), Some("incomplete exact file table"));
            }
            assert_eq!(Arc::strong_count(&location), 1);
        }
    });
}

#[test]
fn exact_borrowed_registry_rejects_binding_keys_digest_extent_and_exhaustion() {
    fixture(true, Fault::None, |registry| {
        let mut exact = ExactSourceImport::new(registry, directory()).unwrap();
        for (key, tensor) in registry.source_records() {
            exact.append(key, 0, &frame(tensor, tensor.shape.iter().product())).unwrap();
        }
        let mut exact = exact.finish().unwrap();
        assert!(exact.check_registry(registry).is_ok());
        exact.files.swap(0, 1);
        assert!(matches!(exact.check_registry(registry), Err(Error::Binding)));
        exact.files.swap(0, 1);
        assert!(exact.check_registry(registry).is_ok());
        for fault in [Fault::Digest, Fault::Extent] {
            fixture(true, fault, |other| {
                assert_ne!(exact.binding, other.binding());
                assert!(matches!(exact.check_registry(other), Err(Error::Binding)));
                let descriptor = other.files().last().unwrap();
                let file = exact.file(descriptor.key).unwrap();
                assert_eq!(file.digest() == descriptor.digest, fault == Fault::Extent);
                assert_eq!(file.size() == descriptor.lanes as u64 * 8, fault == Fault::Digest);
                // Force an equal binding only in this negative test, to exercise
                // independently the changed digest or the changed extent.
                exact.binding = other.binding();
                assert!(matches!(exact.check_registry(other), Err(Error::Binding)));
                exact.binding = registry.binding();
            });
        }
        let key = std::mem::replace(&mut exact.files[0].0, "b.matrix".into());
        assert!(matches!(exact.check_registry(registry), Err(Error::Binding)));
        exact.files[0].0 = key;

        let mut pairs = std::mem::take(&mut exact.files).into_vec();
        let last = pairs.pop().unwrap();
        exact.files = pairs.into_boxed_slice();
        assert!(matches!(exact.check_registry(registry), Err(Error::Binding)));
        let mut pairs = std::mem::take(&mut exact.files).into_vec();
        pairs.push(("zzz.extra".into(), last.1.clone()));
        pairs.insert(1, last);
        exact.files = pairs.into_boxed_slice();
        assert!(matches!(exact.check_registry(registry), Err(Error::Binding)));

        fixture(false, Fault::None, |empty| {
            exact.files = Box::new([]);
            exact.binding = empty.binding();
            assert!(matches!(exact.check_registry(empty), Err(Error::Binding)));
        });
    });
}

#[test]
fn exact_finish_requires_trailing_inline_and_retires_prefix() {
    fixture(true, Fault::None, |registry| {
        for lanes in [1, 8] {
            let location = directory();
            let mut ordinary = ordinary(registry, &location);
            let mut exact = ExactSourceImport::new(registry, Arc::clone(&location)).unwrap();
            prefix(registry, &mut ordinary, &mut exact);
            let z = &registry.source_records()["z.matrix"];
            append_both(&mut ordinary, &mut exact, "z.matrix", 0, &frame(z, lanes)).unwrap();
            assert_eq!(Arc::strong_count(&location), 7);
            assert_eq!(ordinary.finish().err().as_deref(), Some("incomplete public source import"));
            assert_eq!(exact.finish().err().as_deref(), Some("incomplete public source import"));
            assert_eq!(Arc::strong_count(&location), 1);
        }
    });
}
