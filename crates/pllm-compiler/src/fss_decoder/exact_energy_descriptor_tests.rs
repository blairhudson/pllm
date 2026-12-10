//! Generated only: authenticated reader process -> private native quote consumer.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Cursor, Read},
    path::Path,
    process::{Command, Stdio},
};

const LIMIT: usize = 16 << 10;
// Entire generated pipe stream (payload + frame metadata + terminal marker)
// fits 32 KiB. The Python reader quote needs <= 3*LIMIT+32 raw payload bytes;
// reserve another whole stream for Python buffering and LIMIT for Rust.
const BRIDGE_PAYLOAD_BOUND: usize = 3 * LIMIT + 32 + 2 * (32 << 10) + LIMIT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    Funding,
    Reader,
    Frame,
    Append,
    Quote,
}

pub(super) fn import_frames(
    stream: &mut impl Read,
    builder: &mut SourceBuilder,
    inventory: &[(String, Vec<usize>)],
) -> Result<(), Refusal> {
    for (ordinal, (name, shape)) in inventory.iter().enumerate() {
        // The toy packet is F32, one ordered frame per tensor. Expected length
        // comes from the native inventory, never from the child.
        let bytes = Capacity::Decoder
            .source_elements(shape)
            .ok()
            .and_then(|count| count.checked_mul(4))
            .filter(|&count| count <= LIMIT)
            .ok_or(Refusal::Frame)?;
        let mut header = [0; 12];
        stream
            .read_exact(&mut header)
            .map_err(|_| Refusal::Reader)?;
        let field = |start: usize| {
            u32::from_le_bytes(header[start..start + 4].try_into().unwrap()) as usize
        };
        if (field(0), field(4), field(8)) != (ordinal, 0, bytes) {
            return Err(Refusal::Frame);
        }
        let mut frame = zeroize::Zeroizing::new(vec![0; bytes]);
        stream.read_exact(&mut frame).map_err(|_| Refusal::Reader)?;
        builder
            .append(name, WeightDtype::F32, 0, &frame)
            .map_err(|_| Refusal::Append)?;
    }
    let mut marker = [0; 4];
    stream
        .read_exact(&mut marker)
        .map_err(|_| Refusal::Reader)?;
    if &marker != b"done" || stream.read(&mut [0]).map_err(|_| Refusal::Reader)? != 0 {
        return Err(Refusal::Frame);
    }
    Ok(())
}

pub(super) fn fixture_shard(
    path: &Path,
    inventory: &[(String, Vec<usize>)],
    bad_value: bool,
) -> [u8; 32] {
    fixture_shard_with_dtypes(path, inventory, bad_value, |_| "F32")
}

pub(super) fn fixture_shard_with_dtypes(
    path: &Path,
    inventory: &[(String, Vec<usize>)],
    bad_value: bool,
    dtype: impl Fn(&[usize]) -> &'static str,
) -> [u8; 32] {
    let (_, source) = file_source(false, SourceCase::NonzeroBody);
    let mut header = serde_json::Map::new();
    let mut weights = Vec::new();
    // Deliberately put physical ranges in reverse native append order.
    for (ordinal, (name, shape)) in inventory.iter().enumerate().rev() {
        let tensor = &source.tensors[source.find(name, shape).unwrap()];
        let mut values = vec![0; tensor.len()];
        tensor.read_range(0, &mut values).unwrap();
        let start = weights.len();
        let wire_dtype = dtype(shape);
        for (index, code) in values.into_iter().enumerate() {
            let value = if bad_value && ordinal == 1 && index == 0 {
                f32::NAN // Authenticated source bytes; native IEEE refusal.
            } else {
                code as f32 / 4096.0
            };
            if wire_dtype == "BF16" {
                assert_eq!(value.to_bits() & 0xffff, 0);
                weights.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            } else {
                assert_eq!(wire_dtype, "F32");
                weights.extend_from_slice(&value.to_le_bytes());
            }
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": wire_dtype, "shape": shape, "data_offsets": [start, weights.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(weights);
    assert!(bytes.len() <= LIMIT);
    fs::write(path, &bytes).unwrap();
    Sha256::digest(bytes).into()
}

fn bridge(
    path: &Path,
    fault: &str,
    funded_payload: usize,
) -> Result<ImportedCandidatePrice, Refusal> {
    let (config, _, _) = dense_fixture();
    let mut builder = SourceBuilder::new_with_capacity(
        &serde_json::to_vec(&config).unwrap(),
        1,
        2,
        crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
        Capacity::Decoder,
    )
    .unwrap();
    let admitted = builder.admitted().unwrap();
    let ingestion = admitted
        .phase_admission
        .ingestion_peak_bound
        .checked_add(BRIDGE_PAYLOAD_BOUND)
        .ok_or(Refusal::Funding)?;
    if ingestion.max(admitted.phase_admission.compile_prepare_peak_bound) > funded_payload {
        return Err(Refusal::Funding);
    }
    let inventory: Vec<_> = admitted.source_shapes.clone().into_iter().collect();
    assert!(Capacity::Decoder.file_backed(&inventory[0].1));
    assert!(inventory.len() < LIMIT / 12);
    let shapes = serde_json::to_string(&admitted.source_shapes).unwrap();
    assert!(shapes.len() <= LIMIT);
    let mut digest = fixture_shard(path, &inventory, fault == "append");
    if fault == "digest" {
        digest[0] ^= 1;
    }
    let digest: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut reader = Command::new(std::env::var_os("PLLM_GENERATED_BRIDGE_PYTHON").unwrap())
        .arg(manifest.join("tests/fixtures/fss_decoder/authenticated_shard_bridge.py"))
        .arg(path)
        .arg(digest)
        .arg(shapes)
        .arg(fault)
        .env("PYTHONPATH", manifest.join("../../python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = reader.stdout.take().unwrap();
    let imported = import_frames(&mut pipe, &mut builder, &inventory);
    drop(pipe);
    drop(inventory);
    if let Err(refusal) = imported {
        // Drop completed and partial backing before child retirement; a failed
        // native append itself consumes Pending. No path can enter the terminal.
        drop(builder);
        if refusal != Refusal::Reader {
            let _ = reader.kill();
        }
        reader.wait().unwrap();
        return Err(refusal);
    }
    if !reader.wait().unwrap().success() {
        return Err(Refusal::Reader);
    }
    append_fixture_rotary(&mut builder);
    scan_imported_candidate(builder).map_err(|_| Refusal::Quote)
}

#[test]
#[ignore = "requires the checkout's Python dependencies and an explicit generated bridge run"]
fn exact_energy_generated_descriptor_bridge() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch
        .path()
        .canonicalize()
        .unwrap()
        .join("generated.safetensors");
    let count_fds = || fs::read_dir("/dev/fd").unwrap().count();
    let fds = count_fds();
    let price = bridge(&path, "none", MAX_ALLOCATION_BYTES).unwrap();
    assert_eq!(count_fds(), fds); // Sealed backing, pipe and child all retired.
    assert_ne!(price.input_digest, [0; 32]);
    let (_, direct) = file_source(false, SourceCase::NonzeroBody);
    assert_eq!(price.binding.source, direct.digest());
    drop(direct);
    assert_fixture_price(&price);
    assert!(!std::mem::needs_drop::<ImportedCandidatePrice>());
    for (fault, expected) in [
        ("digest", Refusal::Reader),
        ("truncate", Refusal::Reader),
        ("frame", Refusal::Frame),
        ("append", Refusal::Append),
    ] {
        assert_eq!(
            bridge(&path, fault, MAX_ALLOCATION_BYTES).err(),
            Some(expected)
        );
        assert_eq!(count_fds(), fds);
    }
    assert_eq!(bridge(&path, "none", 1).err(), Some(Refusal::Funding));
    // EOF and surplus data are separately refused even when no builder append
    // is pending (all tensor iteration is complete).
    let (config, _, _) = dense_fixture();
    let mut builder = SourceBuilder::new_with_capacity(
        &serde_json::to_vec(&config).unwrap(),
        1,
        2,
        crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
        Capacity::Decoder,
    )
    .unwrap();
    assert_eq!(
        import_frames(&mut Cursor::new(b"done!"), &mut builder, &[]),
        Err(Refusal::Frame)
    );
    println!(
        "generated descriptor bridge: ingestion={} reader_pipe_bound={} scan_peak={} records={} frames={}",
        price.phases.ingestion_peak_bound, BRIDGE_PAYLOAD_BOUND, price.peak_bytes, price.records, price.frames,
    );
}
