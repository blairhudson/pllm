//! Opt-in libtest child. Only the inherited result descriptor carries a receipt.
use super::*;
use crate::fss_decoder::runtime::tests::dense_fixture_config;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::MetadataExt,
    path::Path,
    process::Command,
    thread,
    time::{Duration, Instant},
};

use super::super::descriptor::{fixture_shard, import_frames};

#[path = "exact_energy_streaming_quote_tests.rs"]
mod streaming;

const CONFIG_LIMIT: usize = 16 << 10;
const FRAME_LIMIT: usize = 32 << 10;
const CONFIG_PREFIX: usize = 4;
const STREAM_CONTROL_BYTES: u64 = 64 << 10;
const ARG_PREFIX: &str = "PLLM_FSS_QUOTE_";

fn receive_quote(
    path: &Path,
    budget: Duration,
    memory: usize,
    disk: u64,
    device: u64,
    config_digest: &str,
    streaming: bool,
    output: &mut [u8; RESULT_BYTES],
) -> Result<usize, &'static str> {
    let start = Instant::now();
    let cancelled = || start.elapsed() >= budget;
    let read_packet = || loop {
        if cancelled() {
            return Err("input timeout");
        }
        match File::open(path) {
            Ok(file) => return Ok(file),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return Err("packet open"),
        }
    };
    let mut packet = read_packet()?;
    let info = packet.metadata().map_err(|_| "packet metadata")?;
    if !info.is_file()
        || info.dev() != device
        || info.len() > (CONFIG_PREFIX + CONFIG_LIMIT + FRAME_LIMIT) as u64
    {
        return Err("packet envelope");
    }
    if std::env::temp_dir()
        .metadata()
        .map_err(|_| "scratch metadata")?
        .dev()
        != device
    {
        return Err("scratch device");
    }

    let mut length = [0; 4];
    packet
        .read_exact(&mut length)
        .map_err(|_| "config length")?;
    let length = u32::from_le_bytes(length) as usize;
    if length == 0
        || length > CONFIG_LIMIT
        || !(CONFIG_PREFIX + length..=CONFIG_PREFIX + length + FRAME_LIMIT)
            .contains(&(info.len() as usize))
    {
        return Err("config envelope");
    }
    let mut config = vec![0; length];
    packet.read_exact(&mut config).map_err(|_| "config bytes")?;
    if serde_json::from_slice::<serde_json::Value>(&config).map_err(|_| "config json")?
        != dense_fixture_config(2)
    {
        return Err("config geometry or rotary");
    }
    if cancelled() {
        return Err("preflight timeout");
    }
    let builder = SourceBuilder::new_with_capacity(
        &config,
        1,
        2,
        crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
        Capacity::Decoder,
    )
    .map_err(|_| "builder preflight")?;
    let admitted = builder.admitted().map_err(|_| "builder unavailable")?;
    if admitted.source_config_sha256 != config_digest {
        return Err("locked config digest");
    }
    if admitted.width != 2
        || admitted.vocabulary != 3
        || admitted.rotary_shapes.is_empty()
        || admitted
            .rotary_shapes
            .values()
            .any(|shape| shape.as_slice() != [2, 2])
    {
        return Err("native config binding");
    }
    // Same-device ledger values supplied by the parent, not independent leases.
    // Fund native phases plus a conservative allowance for the Python owners
    // and all staged packet/control bytes, through final backing retirement.
    let stream = if streaming {
        let (tensors, bytes) =
            streaming::inventory(admitted, |_, shape| Some(streaming::fixture_dtype(shape)))?;
        let rotary = streaming::rotary_inventory(admitted)?;
        if bytes > FRAME_LIMIT as u64 || info.len() != (CONFIG_PREFIX + length + 32) as u64 {
            return Err("stream envelope");
        }
        let mut digest = [0; 32];
        packet
            .read_exact(&mut digest)
            .map_err(|_| "stream envelope")?;
        if packet.read(&mut [0]).map_err(|_| "stream envelope")? != 0 {
            return Err("stream envelope");
        }
        Some((tensors, bytes, digest, rotary))
    } else {
        None
    };
    let inventory = if streaming {
        Vec::new()
    } else {
        admitted
            .source_shapes
            .clone()
            .into_iter()
            .collect::<Vec<_>>()
    };
    let scratch_free = disk
        .checked_sub(
            stream
                .as_ref()
                .map_or(0, |stream| stream.1 + STREAM_CONTROL_BYTES),
        )
        .ok_or("funding")?;
    // The extra MiB above the original raw reader allowance covers the
    // stream inventory clone, 64 KiB frame/rotary windows and bounded digest.
    let overlap = if streaming { 2 << 20 } else { 1 << 20 };
    let mut draft =
        fund(builder, overlap, 128 << 20, memory, scratch_free).map_err(|_| "funding")?;
    if cancelled() {
        return Err("append timeout");
    }
    if let Some((tensors, bytes, digest, rotary)) = stream {
        drop(packet);
        streaming::append_spool(path, device, bytes, digest, &tensors, &mut draft, cancelled)?;
        drop(tensors);
        streaming::append_rotary(&mut draft, rotary, cancelled)?;
    } else {
        import_frames(&mut packet, &mut draft.0, &inventory).map_err(|error| match error {
            super::super::descriptor::Refusal::Append => "F32 append",
            _ => "ordered F32 frames",
        })?;
        drop(packet);
        append_fixture_rotary(&mut draft.0);
    }
    quote_only(draft, cancelled, output).map_err(|_| "consuming quote")
}

#[test]
#[ignore = "private child; launched only by the generated supervision test"]
fn generated_quote_child() {
    let arg = |name: &str| std::env::var(format!("{ARG_PREFIX}{name}")).unwrap();
    let budget = arg("SECONDS").parse::<f64>().unwrap();
    assert!(budget > 0. && budget <= 600.);
    let mut result = [0; RESULT_BYTES];
    let fds = || fs::read_dir("/dev/fd").unwrap().count();
    let before = fds();
    let receipt = receive_quote(
        Path::new(&arg("PACKET")),
        Duration::from_secs_f64(budget),
        arg("MEMORY").parse().unwrap(),
        arg("DISK").parse().unwrap(),
        arg("DEVICE").parse().unwrap(),
        &arg("CONFIG_DIGEST"),
        std::env::var(format!("{ARG_PREFIX}STREAM")).is_ok_and(|mode| mode == "1"),
        &mut result,
    );
    assert_eq!(fds(), before); // Includes packet and ordinary file-backed source owners.
    let size = match receipt {
        Ok(size) => size,
        Err(reason) => {
            assert_eq!(result, [0; RESULT_BYTES]);
            // Distinguish expected refusals from test panics and early crashes.
            std::process::exit(match reason {
                "locked config digest" => 41,
                "config geometry or rotary" | "stream rotary" => 42,
                "ordered F32 frames" => 43,
                "F32 append" | "stream append" => 44,
                "stream digest" => 45,
                "stream envelope" => 46,
                "stream frame" => 47,
                _ => panic!("unexpected generated quote refusal: {reason}"),
            });
        }
    };
    assert!(size < RESULT_BYTES);
    OpenOptions::new()
        .write(true)
        .open("/dev/fd/3")
        .unwrap()
        .write_all(&result[..size])
        .unwrap();
}

#[test]
#[ignore = "explicit supervised generated-only run using checkout Python and live telemetry"]
fn exact_energy_generated_supervised_quote() {
    run_generated(false);
}

#[test]
#[ignore = "explicit supervised generated streaming run using installed Python and live telemetry"]
fn exact_energy_generated_streaming_quote() {
    streaming::check_continuation();
    run_generated(true);
}

fn run_generated(stream: bool) {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path().canonicalize().unwrap();
    let config = serde_json::to_vec(&dense_fixture_config(2)).unwrap();
    let builder = SourceBuilder::new_with_capacity(
        &config,
        1,
        2,
        crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
        Capacity::Decoder,
    )
    .unwrap();
    let admitted = builder.admitted().unwrap();
    let inventory: Vec<_> = admitted
        .source_shapes
        .iter()
        .map(|(name, shape)| (name.clone(), shape.clone()))
        .collect();
    let backing = admitted.source_disk_bytes;
    drop(builder);
    fs::write(root.join("config.json"), config).unwrap();
    let inventory_json = if stream {
        let (_, reference) = file_source(false, SourceCase::NonzeroBody);
        fs::write(root.join("canonical-source.sha256"), reference.digest()).unwrap();
        let inventory_json: Vec<_> = inventory
            .iter()
            .map(|(name, shape)| (name, (shape, streaming::fixture_dtype(shape))))
            .collect();
        serde_json::to_vec(&inventory_json).unwrap()
    } else {
        serde_json::to_vec(&inventory).unwrap()
    };
    fs::write(root.join("inventory.json"), inventory_json).unwrap();
    for (name, bad) in [("valid.safetensors", false), ("nan.safetensors", true)] {
        if stream {
            super::super::descriptor::fixture_shard_with_dtypes(
                &root.join(name),
                &inventory,
                bad,
                streaming::fixture_dtype,
            );
        } else {
            fixture_shard(&root.join(name), &inventory, bad);
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let test_module = module_path!().split_once("::").unwrap().1;
    let python = std::env::var_os("PLLM_GENERATED_BRIDGE_PYTHON").unwrap();
    assert!(Path::new(&python).is_absolute());
    let mut command = Command::new(python);
    command
        // Keep the fixture directory importable, but ignore Python env and user site.
        .arg("-EsB")
        .arg(manifest.join("tests/fixtures/fss_decoder/run_supervised_quote.py"))
        .arg(&root)
        .arg(std::env::current_exe().unwrap())
        .arg(format!("{test_module}::generated_quote_child"));
    if stream {
        command.arg(backing.to_string());
    }
    let status = command.status().unwrap();
    assert!(status.success());
}
