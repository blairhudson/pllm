//! Private generated metadata child and its same-source supervision packet.
use super::*;
use crate::fss_decoder::sdk::{
    preflight_source_with_capacity, SourcePreflight, DENSE_ROPE_CHECKED_NUMERIC,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::ErrorKind,
    os::unix::fs::{FileTypeExt, OpenOptionsExt},
};

const METADATA_PEAK: usize = 64 << 20;
const CONTROL_BYTES: u64 = 1 << 20;
const EXTERNAL_BYTES: usize = 256 << 20;
const READER_BYTES: usize = 16 << 20;

// Full-width 1+2 semantic reference pins in tests/fixtures/fss_decoder.
const PINNED_CONFIG_BYTES: &str =
    "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45";
const PINNED_CONFIG: &str = "c3f15d3ec0180623ac2f54236c022490dd79bc6a00b5fbc4a1ffd038a43f7668";
const PINNED_SEMANTIC_PLAN: &str =
    "9789aca4a6a9f8623ad463f4ecf63a1608feb8c71ce1b830563566784dccd19a";

fn preflight(config: &[u8]) -> Result<SourcePreflight, &'static str> {
    if serde_json::from_slice::<serde_json::Value>(config).map_err(|_| "config")?
        != dense_fixture_config(2)
    {
        return Err("config");
    }
    preflight_source_with_capacity(config, 1, 2, DENSE_ROPE_CHECKED_NUMERIC, Capacity::Decoder)
        .map_err(|_| "config")
}

pub(super) fn totals(admitted: &SourcePreflight) -> BTreeMap<&'static str, u64> {
    let phase = admitted.phase_admission;
    BTreeMap::from([
        ("source_disk_bytes", admitted.source_disk_bytes),
        ("ingestion_peak_bound", phase.ingestion_peak_bound as u64),
        (
            "compile_prepare_peak_bound",
            phase.compile_prepare_peak_bound as u64,
        ),
        ("scan_allocation_cap", MAX_ALLOCATION_BYTES as u64),
        (
            "work_limit",
            crate::fss_decoder::Limits::for_capacity(admitted.capacity).max_work as u64,
        ),
    ])
}

fn fingerprint(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn read_packet(path: &Path, device: u64, deadline: Instant) -> Result<Vec<u8>, &'static str> {
    let limit = CONFIG_PREFIX + CONFIG_LIMIT + streaming::CONTRACT_BYTES;
    let mut file = loop {
        if Instant::now() >= deadline {
            return Err("timeout");
        }
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => break file,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                thread::sleep(Duration::from_millis(10))
            }
            Err(error) if error.raw_os_error() == Some(libc::ELOOP) => {
                return Err("packet symlink")
            }
            Err(_) => return Err("packet I/O"),
        }
    };
    let valid = |info: &fs::Metadata| {
        info.is_file()
            && info.dev() == device
            && info.nlink() == 1
            && (5..=limit as u64).contains(&info.len())
    };
    let identity = |info: &fs::Metadata| {
        (
            info.dev(),
            info.ino(),
            info.len(),
            info.mtime(),
            info.mtime_nsec(),
            info.ctime(),
            info.ctime_nsec(),
        )
    };
    let before = file.metadata().map_err(|_| "packet I/O")?;
    if before.file_type().is_fifo() {
        return Err("packet FIFO");
    }
    if !valid(&before) {
        return Err("packet I/O");
    }
    let mut raw = vec![0; before.len() as usize];
    file.read_exact(&mut raw).map_err(|_| "packet I/O")?;
    if file.read(&mut [0]).map_err(|_| "packet I/O")? != 0 {
        return Err("packet I/O");
    }
    let after = file.metadata().map_err(|_| "packet I/O")?;
    let named = path.symlink_metadata().map_err(|_| "packet I/O")?;
    if !valid(&after)
        || !valid(&named)
        || identity(&before) != identity(&after)
        || identity(&after) != identity(&named)
    {
        return Err("packet I/O");
    }
    Ok(raw)
}

fn acknowledgement(
    raw: &[u8],
    config_pin: &str,
    manifest_pin: &str,
    expected: &str,
    pinned: bool,
) -> Result<Vec<u8>, &'static str> {
    let prefix = raw.get(..CONFIG_PREFIX).ok_or("packet envelope")?;
    let length = u32::from_le_bytes(prefix.try_into().map_err(|_| "packet envelope")?) as usize;
    if !(1..=CONFIG_LIMIT).contains(&length) || raw.len() <= CONFIG_PREFIX + length {
        return Err("packet envelope");
    }
    let (config, manifest) = raw[CONFIG_PREFIX..].split_at(length);
    if manifest.len() > streaming::CONTRACT_BYTES {
        return Err("packet envelope");
    }
    if fingerprint(config) != config_pin {
        return Err("config digest");
    }
    let manifest_value = streaming::PhysicalManifest::parse(manifest, manifest_pin)?;
    let encode = serde_json::to_vec(&manifest_value).map_err(|_| "encode")?;
    if manifest != encode.as_slice() {
        return Err("noncanonical manifest");
    }
    if manifest_value.pins.values().any(|pin| {
        pin.len() != 64
            || !pin
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    }) {
        return Err("invalid manifest field pin");
    }
    let admitted = if pinned {
        let admitted = preflight_source_with_capacity(
            config,
            1,
            2,
            DENSE_ROPE_CHECKED_NUMERIC,
            Capacity::Decoder,
        )
        .map_err(|_| "config")?;
        if (
            admitted.width,
            admitted.vocabulary,
            admitted.maximum_sequence,
        ) != (896, 151936, 2)
            || admitted.source_shapes.len() != 290
        {
            return Err("config");
        }
        admitted
    } else {
        preflight(config)?
    };
    manifest_value.validate(&admitted, pinned)?;
    if pinned
        && (config_pin != PINNED_CONFIG_BYTES
            || admitted.plan.config_digest.as_str() != PINNED_CONFIG
            || admitted.plan.digest().as_str() != PINNED_SEMANTIC_PLAN)
    {
        return Err("config");
    }
    let totals = totals(&admitted);
    if serde_json::to_string(&totals).map_err(|_| "encode")? != expected {
        return Err("totals");
    }
    // Typed fields are written in canonical (sorted key) order.
    #[derive(serde::Serialize)]
    struct Ack<'a> {
        inventory_sha256: String,
        manifest_sha256: &'a str,
        rotary_sha256: String,
        schema: &'static str,
        totals: BTreeMap<&'static str, u64>,
    }
    serde_json::to_vec(&Ack {
        inventory_sha256: fingerprint(
            &serde_json::to_vec(&manifest_value.tensors).map_err(|_| "encode")?,
        ),
        manifest_sha256: manifest_pin,
        rotary_sha256: fingerprint(
            &serde_json::to_vec(&manifest_value.rotary_sha256).map_err(|_| "encode")?,
        ),
        schema: "pllm.fss.metadata-ack.v1",
        totals,
    })
    .map_err(|_| "encode")
}

#[test]
#[ignore = "private metadata child; launched only by its owned supervisor"]
fn generated_metadata_child() {
    let arg = |name: &str| std::env::var(format!("{ARG_PREFIX}{name}")).unwrap();
    let mode = arg("METADATA_ONLY");
    assert!(matches!(mode.as_str(), "1" | "pinned"));
    let budget = arg("SECONDS").parse::<f64>().unwrap();
    assert!(budget > 0. && budget <= 600.);
    let deadline = Instant::now() + Duration::from_secs_f64(budget);
    let packet = arg("PACKET");
    let path = Path::new(&packet);
    let device = arg("DEVICE").parse().unwrap();
    let fds = || fs::read_dir("/dev/fd").unwrap().count();
    let before = fds();
    let result = (|| {
        if std::env::temp_dir()
            .metadata()
            .map_err(|_| "funding")?
            .dev()
            != device
            || arg("MEMORY").parse::<usize>().map_err(|_| "funding")?
                < METADATA_PEAK + READER_BYTES + EXTERNAL_BYTES + CONTROL_BYTES as usize
            || arg("DISK").parse::<u64>().map_err(|_| "funding")? < SCRATCH_RESERVE + CONTROL_BYTES
        {
            return Err("funding");
        }
        acknowledgement(
            &read_packet(path, device, deadline)?,
            &arg("CONFIG_DIGEST"),
            &arg("PHYSICAL_MANIFEST"),
            &arg("METADATA_TOTALS"),
            mode == "pinned",
        )
    })();
    assert_eq!(fds(), before);
    let receipt = match result {
        Ok(receipt) => receipt,
        // Fixed exit codes attest only to the rejecting gate. The child leaves
        // the acknowledgement path and result descriptor untouched on refusal.
        Err(reason) => std::process::exit(match reason {
            "config digest" => 41,
            "stream rotary digest" => 42,
            "packet envelope" => 46,
            "stream manifest pin" => 48,
            "funding" => 49,
            "totals" => 50,
            "timeout" => 51,
            "packet FIFO" => 52,
            "packet symlink" => 53,
            "noncanonical manifest" => 54,
            "stream orientation" => 55,
            "stream dtype" => 56,
            "packet I/O" => 57,
            "config" => 58,
            "stream inventory" => 59,
            "stream rotary" => 60,
            "invalid manifest field pin" => 61,
            _ => panic!("unexpected metadata refusal: {reason}"),
        }),
    };
    assert!(Instant::now() < deadline && receipt.len() < RESULT_BYTES);
    // Close both output descriptors before the private marker is visible.
    OpenOptions::new()
        .write(true)
        .open("/dev/fd/3")
        .unwrap()
        .write_all(&receipt)
        .unwrap();
    let pending = path.with_file_name("quote.ack.pending");
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&pending)
        .unwrap()
        .write_all(&receipt)
        .unwrap();
    assert_eq!(fds(), before);
    assert!(Instant::now() < deadline);
    fs::rename(pending, path.with_file_name("quote.ack")).unwrap();
}

#[test]
#[ignore = "explicit generated metadata run using installed Python and live telemetry"]
fn exact_energy_generated_metadata_ack() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path().canonicalize().unwrap();
    let config = serde_json::to_vec(&dense_fixture_config(2)).unwrap();
    let admitted = preflight(&config).unwrap();
    let inventory: Vec<_> = admitted
        .source_shapes
        .iter()
        .map(|(name, shape)| (name.clone(), shape.clone()))
        .collect();
    let tensors = inventory
        .iter()
        .map(|(name, shape)| {
            (
                name,
                (
                    shape,
                    &admitted.source_layouts[name],
                    streaming::fixture_dtype(shape),
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    fs::write(root.join("config.json"), config).unwrap();
    // The parent pins the inventory and quote from the frozen config before
    // the supervised packet exists. The child cannot supply its own pins.
    fs::write(
        root.join("tensors.json"),
        serde_json::to_vec(&tensors).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("phase-bounds.json"),
        serde_json::to_vec(&(
            admitted.phase_admission.ingestion_peak_bound,
            admitted.phase_admission.compile_prepare_peak_bound,
        ))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("rotary.json"),
        serde_json::to_vec(&admitted.rotary_shapes).unwrap(),
    )
    .unwrap();
    drop(admitted);
    super::super::super::descriptor::fixture_shard_with_dtypes(
        &root.join("valid.safetensors"),
        &inventory,
        false,
        streaming::fixture_dtype,
    );
    let python = std::env::var_os("PLLM_GENERATED_BRIDGE_PYTHON").unwrap();
    assert!(Path::new(&python).is_absolute());
    let module = module_path!().split_once("::").unwrap().1;
    assert!(Command::new(python)
        .arg("-EsB")
        .arg(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/fss_decoder/run_metadata_quote.py")
        )
        .arg(root)
        .arg(std::env::current_exe().unwrap())
        .arg(format!("{module}::generated_metadata_child"))
        .status()
        .unwrap()
        .success());
}
