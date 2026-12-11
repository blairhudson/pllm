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

#[path = "exact_energy_metadata_quote_tests.rs"]
mod metadata;
#[path = "exact_energy_streaming_quote_tests.rs"]
mod streaming;

const CONFIG_LIMIT: usize = 16 << 10;
const FRAME_LIMIT: usize = 32 << 10;
const CONFIG_PREFIX: usize = 4;
const STREAM_CONTROL_BYTES: u64 = 64 << 10;
const ARG_PREFIX: &str = "PLLM_FSS_QUOTE_";
const PINNED_CONTROL_BYTES: u64 = 4 * streaming::CONTRACT_BYTES as u64;

fn receive_draft(
    path: &Path,
    cancelled: impl Fn() -> bool + Copy,
    memory: usize,
    disk: u64,
    device: u64,
    config_digest: &str,
    streaming: bool,
    manifest_digest: Option<&str>,
    timings: &mut QuoteTimings,
) -> Result<FundedQuoteDraft, &'static str> {
    let read_packet = |path: &Path| loop {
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
    let mut packet = read_packet(path)?;
    let info = packet.metadata().map_err(|_| "packet metadata")?;
    let pinned = manifest_digest.is_some();
    let transfer_limit = if pinned {
        streaming::CONTRACT_BYTES
    } else {
        FRAME_LIMIT
    };
    if pinned && !streaming {
        return Err("stream envelope");
    }
    if !info.is_file()
        || info.dev() != device
        || info.len() > (CONFIG_PREFIX + CONFIG_LIMIT + transfer_limit) as u64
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
        || !(CONFIG_PREFIX + length..=CONFIG_PREFIX + length + transfer_limit)
            .contains(&(info.len() as usize))
    {
        return Err("config envelope");
    }
    let mut config = vec![0; length];
    packet.read_exact(&mut config).map_err(|_| "config bytes")?;
    if !pinned
        && serde_json::from_slice::<serde_json::Value>(&config).map_err(|_| "config json")?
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
    if if pinned {
        (
            admitted.width,
            admitted.vocabulary,
            admitted.maximum_sequence,
        ) != (896, 151936, 2)
    } else {
        admitted.width != 2
            || admitted.vocabulary != 3
            || admitted.rotary_shapes.is_empty()
            || admitted
                .rotary_shapes
                .values()
                .any(|shape| shape.as_slice() != [2, 2])
    } {
        return Err("native config binding");
    }
    // Same-device ledger values supplied by the parent, not independent leases.
    // Fund native phases plus a conservative allowance for the Python owners
    // and all staged packet/control bytes, through final backing retirement.
    let stream = if let Some(expected) = manifest_digest {
        let expected_totals =
            std::env::var(format!("{ARG_PREFIX}METADATA_TOTALS")).map_err(|_| "pinned totals")?;
        if serde_json::to_string(&metadata::totals(admitted)).map_err(|_| "pinned totals")?
            != expected_totals
        {
            return Err("pinned totals");
        }
        let mut raw = vec![0; info.len() as usize - CONFIG_PREFIX - length];
        packet.read_exact(&mut raw).map_err(|_| "stream envelope")?;
        if raw.is_empty() || packet.read(&mut [0]).map_err(|_| "stream envelope")? != 0 {
            return Err("stream envelope");
        }
        let (tensors, bytes, rotary) = streaming::PhysicalManifest::bind(&raw, expected, admitted)?;
        Some((tensors, bytes, None, rotary))
    } else if streaming {
        let (tensors, bytes) =
            streaming::inventory(admitted, |_, shape| Ok(streaming::fixture_dtype(shape)))?;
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
        Some((tensors, bytes, Some(digest), rotary))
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
        .checked_sub(stream.as_ref().map_or(0, |stream| {
            stream.1
                + if pinned {
                    PINNED_CONTROL_BYTES
                } else {
                    STREAM_CONTROL_BYTES
                }
        }))
        .ok_or("funding")?;
    // The extra MiB above the original raw reader allowance covers the
    // stream inventory clone, 64 KiB frame/rotary windows and bounded digest.
    let (overlap, external) = if pinned {
        (16 << 20, (256 << 20) + PINNED_CONTROL_BYTES as usize)
    } else {
        (if streaming { 2 << 20 } else { 1 << 20 }, 128 << 20)
    };
    let mut draft =
        fund(builder, overlap, external, memory, scratch_free).map_err(|_| "funding")?;
    if cancelled() {
        return Err("append timeout");
    }
    if let Some((tensors, bytes, digest, rotary)) = stream {
        drop(packet);
        let digest = if let Some(digest) = digest {
            digest
        } else {
            // Funding and independent native inventory/rotary parity have passed.
            // The supervisor still owns both children and controls reader start.
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path.with_file_name("quote.ready"))
                .map_err(|_| "stream envelope")?;
            let mut handoff = read_packet(&path.with_file_name("quote.digest"))?;
            let info = handoff.metadata().map_err(|_| "stream envelope")?;
            if !info.is_file() || info.dev() != device || info.len() != 32 {
                return Err("stream envelope");
            }
            let mut digest = [0; 32];
            handoff
                .read_exact(&mut digest)
                .map_err(|_| "stream envelope")?;
            digest
        };
        measure(&mut timings.native_import_ns, || {
            streaming::append_spool(path, device, bytes, digest, &tensors, &mut draft, cancelled)?;
            drop(tensors);
            streaming::append_rotary(&mut draft, rotary, cancelled)
        })?;
    } else {
        measure(&mut timings.native_import_ns, || {
            import_frames(&mut packet, &mut draft.0, &inventory).map_err(|error| match error {
                super::super::descriptor::Refusal::Append => "F32 append",
                _ => "ordered F32 frames",
            })?;
            drop(packet);
            append_fixture_rotary(&mut draft.0);
            Ok::<(), &'static str>(())
        })?;
    }
    Ok(draft)
}

#[test]
#[ignore = "private child; launched only by the generated supervision test"]
fn generated_quote_child() {
    let arg = |name: &str| std::env::var(format!("{ARG_PREFIX}{name}")).unwrap();
    let budget = arg("SECONDS").parse::<f64>().unwrap();
    assert!(budget > 0. && budget <= 600.);
    let start = Instant::now();
    let budget = Duration::from_secs_f64(budget);
    let cancelled = || start.elapsed() >= budget;
    let mut result = [0; RESULT_BYTES];
    let mut timings = QuoteTimings::default();
    let fds = || fs::read_dir("/dev/fd").unwrap().count();
    let before = fds();
    let manifest = std::env::var(format!("{ARG_PREFIX}PHYSICAL_MANIFEST"))
        .ok()
        .filter(|digest| !digest.is_empty());
    let draft = receive_draft(
        Path::new(&arg("PACKET")),
        cancelled,
        arg("MEMORY").parse().unwrap(),
        arg("DISK").parse().unwrap(),
        arg("DEVICE").parse().unwrap(),
        &arg("CONFIG_DIGEST"),
        std::env::var(format!("{ARG_PREFIX}STREAM")).is_ok_and(|mode| mode == "1"),
        manifest.as_deref(),
        &mut timings,
    );
    let draft = match draft {
        Ok(draft) => draft,
        Err(reason) => {
            assert_eq!(fds(), before);
            // Distinguish expected refusals from test panics and early crashes.
            std::process::exit(match reason {
                "locked config digest" => 41,
                "config geometry or rotary" | "stream rotary" => 42,
                "ordered F32 frames" => 43,
                "F32 append" | "stream append" => 44,
                "stream digest" => 45,
                "stream envelope" => 46,
                "stream frame" => 47,
                "stream manifest pin" | "stream inventory" | "native config binding" => 48,
                "funding" => 49,
                "pinned totals" => 50,
                _ => panic!("unexpected generated quote refusal: {reason}"),
            });
        }
    };
    let terminal = quote_only(draft, cancelled, &mut result, &mut timings);
    assert_eq!(fds(), before); // Includes packet and ordinary file-backed source owners.
    let size = match terminal {
        Ok(size) => size,
        Err(Refusal::Quote(refusal)) => {
            assert_eq!(result, [0; RESULT_BYTES]);
            let mut writer = std::io::Cursor::new(result.as_mut_slice());
            serde_json::to_writer(&mut writer, &TerminalRefusal::from_quote(&refusal, timings))
                .unwrap();
            writer.position() as usize
        }
        Err(error) => panic!("unexpected generated quote adapter failure: {error:?}"),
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

#[test]
fn exact_energy_pinned_geometry_metadata_only() {
    use sha2::{Digest, Sha256};

    // Restore publisher formatting in the checked-in config fixture. Verify
    // exact bytes without resolving the source or opening any checkpoint.
    let config = include_str!("../../../../tests/fixtures/qwen25_0_5b_config.json")
        .replace(
            r#"["Qwen2ForCausalLM"]"#,
            "[\n    \"Qwen2ForCausalLM\"\n  ]",
        )
        .replace("\"rms_norm_eps\": 1e-6", "\"rms_norm_eps\": 1e-06");
    let config_pin = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45";
    assert_eq!(
        format!("{:x}", Sha256::digest(config.as_bytes())),
        config_pin
    );
    let preflight = |config: &str| {
        crate::fss_decoder::sdk::preflight_source_with_capacity(
            config.as_bytes(),
            1,
            2,
            crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
            Capacity::Decoder,
        )
        .unwrap()
    };
    let admitted = &preflight(&config);
    let quoted_decimal =
        preflight(&config.replace("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": \"0.000001\""));

    // Numeric epsilon lowers to "1e-6"; the stopped fixture used verbatim
    // "0.000001". Each RMSNorm owns its own copy in both graphs.
    for (source, epsilon) in [(admitted, "1e-6"), (&quoted_decimal, "0.000001")] {
        for graph in [&source.plan.prefill, &source.plan.decode] {
            let norms: Vec<_> = graph
                .operations
                .iter()
                .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
                .collect();
            assert_eq!(norms.len(), 2 * 24 + 1);
            assert!(norms
                .iter()
                .all(|op| op.attributes["epsilon"].as_str() == Some(epsilon)));
        }
    }
    let extra = 2 * (2 * 24 + 1) * ("0.000001".len() - "1e-6".len());
    let numeric = admitted.phase_admission;
    let quoted = quoted_decimal.phase_admission;
    assert_eq!(quoted.inventory_owned_bound, numeric.inventory_owned_bound);
    assert_eq!(quoted.plan_owned_bound, numeric.plan_owned_bound + extra);
    assert_eq!(
        quoted.compile_external_bytes,
        numeric.compile_external_bytes + extra
    );
    assert_eq!(
        quoted.serialization_peak_bound,
        numeric.serialization_peak_bound + 2 * extra
    );
    assert_eq!(
        quoted.ingestion_peak_bound,
        numeric.ingestion_peak_bound + extra
    );
    assert_eq!(
        quoted.compile_prepare_peak_bound,
        numeric.compile_prepare_peak_bound + 3 * extra
    );
    assert_eq!(quoted_decimal.source_disk_bytes, admitted.source_disk_bytes);
    assert_eq!(admitted.source_shapes.len(), 290);
    assert_eq!(admitted.rotary_shapes.len(), 48);
    assert_eq!(
        metadata::totals(admitted),
        std::collections::BTreeMap::from([
            ("source_disk_bytes", 3_973_580_800),
            ("ingestion_peak_bound", 16_708_449),
            ("compile_prepare_peak_bound", 46_134_985),
            ("scan_allocation_cap", 64 << 20),
            ("work_limit", 1 << 38),
        ])
    );
    assert_eq!(
        admitted.source_shapes["model.embed_tokens.weight"],
        [151936, 896]
    );
    assert_eq!(
        admitted.source_layouts["model.embed_tokens.weight"],
        "rows_features"
    );
    let mut inventory_hash = Sha256::new();
    let mut tensors = std::collections::BTreeMap::new();
    for (name, shape) in &admitted.source_shapes {
        let layout = &admitted.source_layouts[name];
        inventory_hash.update(serde_json::to_vec(&(name, shape, layout, "BF16")).unwrap());
        inventory_hash.update(b"\n");
        tensors.insert(name, (shape, layout, "BF16"));
    }
    assert_eq!(
        format!("{:x}", inventory_hash.finalize()),
        "6ec9ca5cd4b39874fbff4717355eb3542f033391a0a301957295bca70ac46db7"
    );
    // Frozen independently from the Python host reference at [2, 64].
    let rotary = admitted
        .rotary_shapes
        .keys()
        .map(|name| {
            (
                name,
                "0d057add69453c97e0cd97aa293ecdfbdc80db10dca05913190d4ec656254bf3",
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut manifest = serde_json::json!({
        "pins": {"config": admitted.source_config_sha256, "tokenizer": "synthetic",
                 "source_lock": "synthetic", "checkpoint": "synthetic"},
        "shard_bytes": 988065536u64 + (64 << 10),
        "tensors": tensors,
        "rotary_sha256": rotary,
    });
    let bind = |manifest: &serde_json::Value, pin: Option<&str>| {
        let raw = serde_json::to_vec(manifest).unwrap();
        let actual = format!("{:x}", Sha256::digest(&raw));
        streaming::PhysicalManifest::bind(&raw, pin.unwrap_or(&actual), admitted)
            .map(|(weights, wire, rotary)| (weights.len(), wire, rotary.len()))
    };
    let (count, wire, tables) = bind(&manifest, None).unwrap();
    assert_eq!((count, tables), (290, 48));
    assert!(wire > 988065536);
    assert_eq!(bind(&manifest, Some("changed")), Err("stream manifest pin"));
    let square = "model.layers.0.self_attn.q_proj.weight";
    manifest["tensors"][square][1] = serde_json::json!("input_output");
    assert_eq!(bind(&manifest, None), Err("stream inventory"));
    manifest["tensors"][square][1] = serde_json::json!("output_input");
    let id = admitted.rotary_shapes.keys().next().unwrap();
    manifest["rotary_sha256"][id] = serde_json::json!("changed");
    assert_eq!(bind(&manifest, None), Err("stream rotary"));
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
