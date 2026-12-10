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

const CONFIG_LIMIT: usize = 16 << 10;
const FRAME_LIMIT: usize = 32 << 10;
const CONFIG_PREFIX: usize = 4;
const ARG_PREFIX: &str = "PLLM_FSS_QUOTE_";

fn receive_quote(
    path: &Path,
    budget: Duration,
    memory: usize,
    disk: u64,
    device: u64,
    config_digest: &str,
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
    let inventory: Vec<_> = admitted.source_shapes.clone().into_iter().collect();
    // Same-device ledger values supplied by the parent, not independent leases.
    // Fund native phases plus a conservative allowance for the Python owners
    // and all staged packet/control bytes, through final backing retirement.
    let mut draft = fund(builder, 1 << 20, 128 << 20, memory, disk).map_err(|_| "funding")?;
    if cancelled() {
        return Err("append timeout");
    }
    import_frames(&mut packet, &mut draft.0, &inventory).map_err(|error| match error {
        super::super::descriptor::Refusal::Append => "F32 append",
        _ => "ordered F32 frames",
    })?;
    drop(packet); // Terminal marker and EOF were checked on the retained packet.
    append_fixture_rotary(&mut draft.0);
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
                "config geometry or rotary" => 42,
                "ordered F32 frames" => 43,
                "F32 append" => 44,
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
    let inventory: Vec<_> = builder
        .admitted()
        .unwrap()
        .source_shapes
        .iter()
        .map(|(name, shape)| (name.clone(), shape.clone()))
        .collect();
    drop(builder);
    fs::write(root.join("config.json"), config).unwrap();
    fs::write(
        root.join("inventory.json"),
        serde_json::to_vec(&inventory).unwrap(),
    )
    .unwrap();
    fixture_shard(&root.join("valid.safetensors"), &inventory, false);
    fixture_shard(&root.join("nan.safetensors"), &inventory, true);
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let test_module = module_path!().split_once("::").unwrap().1;
    let python = std::env::var_os("PLLM_GENERATED_BRIDGE_PYTHON").unwrap();
    assert!(Path::new(&python).is_absolute());
    let status = Command::new(python)
        // Keep the fixture directory importable, but ignore Python env and user site.
        .arg("-EsB")
        .arg(manifest.join("tests/fixtures/fss_decoder/run_supervised_quote.py"))
        .arg(&root)
        .arg(std::env::current_exe().unwrap())
        .arg(format!("{test_module}::generated_quote_child"))
        .status()
        .unwrap();
    assert!(status.success());
}
