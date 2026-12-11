//! Private generated qualifier. A single retained spool descriptor feeds a funded draft.
use super::*;
use crate::fss_decoder::{import::MAX_FRAME_BYTES, sdk::SourcePreflight};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const HEADER: usize = 17;
const TERMINAL: &[u8; 4] = b"done";
const PAYLOAD_LIMIT: u64 = 4 << 30;
pub(super) const CONTRACT_BYTES: usize = 256 << 10;

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PhysicalManifest {
    pub(super) pins: BTreeMap<String, String>,
    pub(super) rotary_sha256: BTreeMap<String, String>,
    shard_bytes: u64,
    pub(super) tensors: BTreeMap<String, (Vec<usize>, String, String)>,
}

impl PhysicalManifest {
    pub(super) fn bind(
        raw: &[u8],
        digest: &str,
        admitted: &SourcePreflight,
    ) -> Result<(Vec<TensorSpec>, u64, Vec<RotarySpec>), &'static str> {
        let this = Self::parse(raw, digest)?;
        this.validate(admitted, true)
            .map_err(|reason| match reason {
                "stream orientation" => "stream inventory",
                "stream rotary digest" => "stream rotary",
                _ => reason,
            })
    }

    pub(super) fn parse(raw: &[u8], digest: &str) -> Result<Self, &'static str> {
        if format!("{:x}", Sha256::digest(raw)) != digest {
            return Err("stream manifest pin");
        }
        serde_json::from_slice(raw).map_err(|_| "stream inventory")
    }

    pub(super) fn validate(
        &self,
        admitted: &SourcePreflight,
        pinned: bool,
    ) -> Result<(Vec<TensorSpec>, u64, Vec<RotarySpec>), &'static str> {
        if self.pins.len() != 4
            || !["config", "checkpoint", "source_lock", "tokenizer"]
                .iter()
                .all(|name| self.pins.contains_key(*name))
            || self.pins["config"] != admitted.source_config_sha256
            || self.tensors.len() != admitted.source_shapes.len()
            || self.shard_bytes > PAYLOAD_LIMIT
        {
            return Err("stream inventory");
        }
        let (tensors, wire) = inventory(admitted, |name, shape| {
            let (expected_shape, expected_layout, dtype) =
                self.tensors.get(name).ok_or("stream inventory")?;
            if shape != expected_shape {
                return Err("stream inventory");
            }
            if admitted
                .source_layouts
                .get(name)
                .ok_or("stream inventory")?
                != expected_layout
            {
                return Err("stream orientation");
            }
            if !pinned && dtype != fixture_dtype(shape) {
                return Err("stream dtype");
            }
            Ok(dtype.as_str())
        })?;
        let payload: u64 = tensors.iter().map(|tensor| tensor.bytes as u64).sum();
        if !(payload + 9..=payload + 8 + (4 << 20)).contains(&self.shard_bytes) {
            return Err("stream inventory");
        }
        let rotary = rotary_inventory(admitted)?;
        let (count, geometry) = if pinned {
            (48, (2, 64, 1_000_000))
        } else {
            (2, (2, 2, 10_000))
        };
        if rotary.len() != count || rotary.len() != self.rotary_sha256.len() {
            return Err("stream rotary");
        }
        for table in &rotary {
            if (table.rows, table.width, table.theta) != geometry {
                return Err("stream rotary");
            }
            let mut cosine = Vec::new();
            let mut sine = Vec::new();
            rotary_frame(table, 0, table.rows * table.width, &mut cosine, &mut sine);
            let mut hash = Sha256::new();
            hash.update(cosine);
            hash.update(sine);
            if self.rotary_sha256.get(&table.operation) != Some(&format!("{:x}", hash.finalize())) {
                return Err("stream rotary digest");
            }
        }
        Ok((tensors, wire, rotary))
    }
}

#[derive(Clone, Copy)]
enum Dtype {
    F32,
    F16,
    Bf16,
}

impl Dtype {
    fn wire(self) -> (u8, usize, WeightDtype) {
        match self {
            Self::F32 => (0, 4, WeightDtype::F32),
            Self::F16 => (1, 2, WeightDtype::F16),
            Self::Bf16 => (2, 2, WeightDtype::Bf16),
        }
    }
}

pub(super) fn fixture_dtype(shape: &[usize]) -> &'static str {
    // Generated policy only: vectors use exact BF16 fixture values; matrices
    // use F32. Never infer a real checkpoint's dtype from its rank.
    if shape.len() == 1 {
        "BF16"
    } else {
        "F32"
    }
}

pub(super) struct TensorSpec {
    name: String,
    dtype: Dtype,
    bytes: usize,
}

pub(super) fn inventory<'a>(
    admitted: &SourcePreflight,
    expected_dtype: impl Fn(&str, &[usize]) -> Result<&'a str, &'static str>,
) -> Result<(Vec<TensorSpec>, u64), &'static str> {
    let shapes = &admitted.source_shapes;
    if shapes.is_empty() || shapes.len() > 1024 {
        return Err("stream inventory");
    }
    let mut payload = 0u64;
    let mut wire = TERMINAL.len() as u64;
    let mut tensors = Vec::with_capacity(shapes.len());
    for (name, shape) in shapes {
        // The native contract gives physical storage shapes and orientation.
        let layout = admitted
            .source_layouts
            .get(name)
            .ok_or("stream inventory")?;
        if !matches!(
            (shape.len(), layout.as_str()),
            (1, "features") | (2, "rows_features" | "input_output" | "output_input")
        ) {
            return Err("stream inventory");
        }
        let dtype = match expected_dtype(name, shape)? {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            _ => return Err("stream inventory"),
        };
        let (_, width, _) = dtype.wire();
        let bytes = admitted
            .capacity
            .source_elements(shape)
            .ok()
            .and_then(|n| n.checked_mul(width))
            .ok_or("stream inventory")?;
        payload = payload
            .checked_add(bytes as u64)
            .ok_or("stream inventory")?;
        if payload > PAYLOAD_LIMIT {
            return Err("stream inventory");
        }
        wire += bytes as u64 + (bytes.div_ceil(MAX_FRAME_BYTES) * HEADER) as u64;
        tensors.push(TensorSpec {
            name: name.clone(),
            dtype,
            bytes,
        });
    }
    Ok((tensors, wire))
}

fn read_frames(
    spool: &mut impl Read,
    expected_digest: [u8; 32],
    tensors: &[TensorSpec],
    cancelled: impl Fn() -> bool,
    mut append: impl FnMut(&str, WeightDtype, usize, &[u8]) -> Result<(), Error>,
) -> Result<(), &'static str> {
    let mut hash = Sha256::new();
    let mut payload = zeroize::Zeroizing::new(vec![0; MAX_FRAME_BYTES]);
    let check = || {
        if cancelled() {
            Err("stream timeout")
        } else {
            Ok(())
        }
    };
    for (ordinal, tensor) in tensors.iter().enumerate() {
        let (tag, width, dtype) = tensor.dtype.wire();
        for begin in (0..tensor.bytes).step_by(MAX_FRAME_BYTES) {
            check()?;
            let mut header = [0u8; HEADER];
            spool.read_exact(&mut header).map_err(|_| "stream frame")?;
            let length = (tensor.bytes - begin).min(MAX_FRAME_BYTES);
            let offset = begin / width;
            if header[..4] != (ordinal as u32).to_le_bytes()
                || header[4] != tag
                || header[5..13] != (offset as u64).to_le_bytes()
                || header[13..] != (length as u32).to_le_bytes()
            {
                return Err("stream frame");
            }
            let frame = &mut payload[..length];
            spool.read_exact(frame).map_err(|_| "stream frame")?;
            hash.update(header);
            hash.update(&*frame);
            check()?;
            append(&tensor.name, dtype, offset, frame).map_err(|_| "stream append")?;
        }
    }
    check()?;
    let mut marker = [0; 4];
    spool.read_exact(&mut marker).map_err(|_| "stream frame")?;
    if &marker != TERMINAL || spool.read(&mut [0]).map_err(|_| "stream frame")? != 0 {
        return Err("stream frame");
    }
    hash.update(marker);
    let digest: [u8; 32] = hash.finalize().into();
    if digest != expected_digest {
        return Err("stream digest");
    }
    check()
}

pub(super) fn append_spool(
    packet: &Path,
    device: u64,
    expected_bytes: u64,
    expected_digest: [u8; 32],
    tensors: &[TensorSpec],
    draft: &mut FundedQuoteDraft,
    cancelled: impl Fn() -> bool,
) -> Result<(), &'static str> {
    // The supervisor owns the 0700 directory, waits for reader exit and
    // rechecks the source lock before publishing the separate control packet.
    let path = packet.with_file_name("reader.frames");
    let valid = |info: &fs::Metadata| {
        info.is_file()
            && info.dev() == device
            && info.nlink() == 1
            && info.len() == expected_bytes
            && info.mode() & 0o077 == 0
    };
    let identity = |info: &fs::Metadata| {
        (
            info.dev(),
            info.ino(),
            info.mtime(),
            info.mtime_nsec(),
            info.ctime(),
            info.ctime_nsec(),
        )
    };
    let selected = fs::symlink_metadata(&path).map_err(|_| "stream envelope")?;
    if !valid(&selected) {
        return Err("stream envelope");
    }
    let mut spool = File::open(path).map_err(|_| "stream envelope")?;
    let opened = spool.metadata().map_err(|_| "stream envelope")?;
    if !valid(&opened) || identity(&selected) != identity(&opened) {
        return Err("stream envelope");
    }
    read_frames(
        &mut spool,
        expected_digest,
        tensors,
        cancelled,
        |name, dtype, offset, frame| draft.0.append(name, dtype, offset, frame),
    )?;
    let after = spool.metadata().map_err(|_| "stream envelope")?;
    if !valid(&after) || identity(&opened) != identity(&after) {
        return Err("stream envelope");
    }
    Ok(()) // The descriptor is closed before rotary appends and seal.
}

pub(super) struct RotarySpec {
    operation: String,
    rows: usize,
    width: usize,
    theta: u64,
}

pub(super) fn rotary_inventory(
    admitted: &SourcePreflight,
) -> Result<Vec<RotarySpec>, &'static str> {
    let mut tables = Vec::with_capacity(admitted.rotary_shapes.len());
    for (id, shape) in &admitted.rotary_shapes {
        let [rows, width] = *shape.as_slice() else {
            return Err("stream rotary");
        };
        let op = admitted
            .plan
            .prefill
            .operations
            .iter()
            .find(|op| op.id == *id)
            .ok_or("stream rotary")?;
        let attrs = &op.attributes;
        let theta = attrs["theta"]
            .as_u64()
            .filter(|n| (1..=1_000_000).contains(n))
            .ok_or("stream rotary")?;
        if rows != admitted.maximum_sequence
            || op.operator != pllm_models::ModelOperator::RotaryEmbedding
            || !(2..=4096).contains(&width)
            || width % 2 != 0
            || rows.checked_mul(width).is_none_or(|n| n > 32_768)
            || op.output_shape.last().copied() != Some(width as u64)
            || attrs["rotary_dimensions"].as_u64() != Some(width as u64)
            || attrs["input_layout"] != "batch_heads_sequence_feature"
            || attrs["output_layout"] != "batch_heads_sequence_feature"
            || attrs["pairing"] != "split_half"
            || attrs["position_policy"] != "sequential_absolute"
            || attrs["tail_policy"] != "unchanged"
            || attrs["coefficient_profile"] != "pllm.numeric.rope.q30.libm.v1"
            || !attrs["frequency_scaling"].is_null()
        {
            return Err("stream rotary");
        }
        tables.push(RotarySpec {
            operation: id.clone(),
            rows,
            width,
            theta,
        });
    }
    Ok(tables)
}

pub(super) fn append_rotary(
    draft: &mut FundedQuoteDraft,
    tables: Vec<RotarySpec>,
    cancelled: impl Fn() -> bool,
) -> Result<(), &'static str> {
    // Same binary64 expression and one F32 rounding as the host-libm
    // reference. Cross-runtime libm parity beyond this fixture remains open.
    let elements_per_frame = MAX_FRAME_BYTES / 8;
    let mut cosine = Vec::with_capacity(4 * elements_per_frame);
    let mut sine = Vec::with_capacity(4 * elements_per_frame);
    for table in tables {
        let extent = table.rows * table.width;
        for begin in (0..extent).step_by(elements_per_frame) {
            if cancelled() {
                return Err("stream timeout");
            }
            cosine.clear();
            sine.clear();
            rotary_frame(
                &table,
                begin,
                (begin + elements_per_frame).min(extent),
                &mut cosine,
                &mut sine,
            );
            draft
                .0
                .append_rotary(&table.operation, begin, &cosine, &sine)
                .map_err(|_| "stream rotary")?;
        }
    }
    Ok(())
}

fn rotary_frame(
    table: &RotarySpec,
    begin: usize,
    end: usize,
    cosine: &mut Vec<u8>,
    sine: &mut Vec<u8>,
) {
    for index in begin..end {
        let feature = index % (table.width / 2);
        let angle = (index / table.width) as f64
            * (table.theta as f64).powf(-2.0 * feature as f64 / table.width as f64);
        cosine.extend((angle.cos() as f32).to_le_bytes());
        sine.extend((angle.sin() as f32).to_le_bytes());
    }
}

pub(super) fn check_continuation() {
    // A separate generated decoder control crosses a full frame boundary;
    // the small native source fixture need not grow its compiled graph.
    let size = MAX_FRAME_BYTES + 2;
    let tensor = TensorSpec {
        name: "weight".into(),
        dtype: Dtype::Bf16,
        bytes: size,
    };
    let mut spool = Vec::new();
    for (offset, bytes) in [(0u64, MAX_FRAME_BYTES), (MAX_FRAME_BYTES as u64 / 2, 2)] {
        spool.extend(0u32.to_le_bytes());
        spool.push(2);
        spool.extend(offset.to_le_bytes());
        spool.extend((bytes as u32).to_le_bytes());
        spool.resize(spool.len() + bytes, 7);
    }
    spool.extend(TERMINAL);
    let digest = Sha256::digest(&spool).into();
    let read = |mut bytes: &[u8]| {
        let mut offsets = Vec::new();
        let result = read_frames(
            &mut bytes,
            digest,
            std::slice::from_ref(&tensor),
            || false,
            |name, dtype, offset, data| {
                assert_eq!(name, "weight");
                assert!(matches!(dtype, WeightDtype::Bf16));
                assert!(data.iter().all(|&byte| byte == 7));
                offsets.push((offset, data.len()));
                Ok(())
            },
        );
        (result, offsets)
    };
    assert_eq!(
        read(&spool),
        (Ok(()), vec![(0, MAX_FRAME_BYTES), (MAX_FRAME_BYTES / 2, 2)])
    );
    let missing_last_payload_byte = spool.len() - TERMINAL.len() - 1;
    assert_eq!(
        read(&spool[..missing_last_payload_byte]),
        (Err("stream frame"), vec![(0, MAX_FRAME_BYTES)])
    );
}
