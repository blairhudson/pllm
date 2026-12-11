//! Generated-only adapter: funded draft -> closed receipt. No SDK entry.
use super::*;

#[cfg(unix)]
#[path = "exact_energy_supervised_quote_tests.rs"]
mod supervised;

const RESULT_BYTES: usize = 4096;
const SCRATCH_RESERVE: u64 = 2 << 30;

#[derive(Debug)]
enum Refusal {
    Funding,
    Quote(ImportedCandidateRefusal),
    Result,
}

struct FundedQuoteDraft(SourceBuilder);

/// Scalar inputs are measurements/leases supplied by the enclosing supervisor;
/// this function only checks their sufficiency. No lease or disk is acquired
/// here. Call before the first weight read, and hold the leases until retirement.
fn fund(
    builder: SourceBuilder,
    reader_overlap: usize,
    retained_external: usize,
    funded_bytes: usize,
    scratch_free: u64,
) -> Result<FundedQuoteDraft, Refusal> {
    let source = builder.admitted().map_err(|_| Refusal::Funding)?;
    let phases = source.phase_admission;
    let ingestion = phases
        .ingestion_peak_bound
        .checked_add(reader_overlap)
        .ok_or(Refusal::Funding)?;
    // No source-dependent scan yet. Hold the existing full native cap through
    // compile and scan, with external owners charged independently.
    let peak = ingestion
        .max(phases.compile_prepare_peak_bound)
        .max(MAX_ALLOCATION_BYTES)
        .checked_add(retained_external)
        .ok_or(Refusal::Funding)?;
    let disk = source
        .source_disk_bytes
        .checked_add(SCRATCH_RESERVE)
        .ok_or(Refusal::Funding)?;
    if peak > funded_bytes || disk > scratch_free {
        return Err(Refusal::Funding);
    }
    Ok(FundedQuoteDraft(builder))
}

#[derive(serde::Serialize)]
struct Receipt {
    schema: &'static str,
    execution_admitted: bool,
    profile: &'static str,
    source: [u8; 32],
    plan: [u8; 32],
    input_digest: [u8; 32],
    layout: (usize, usize, usize, usize),
    work: usize,
    material_bytes: usize,
    frame_bytes: usize,
    public_copy_bytes: usize,
    source_disk_bytes: u64,
    source_reservation_bytes: usize,
    ingestion_peak_bytes: usize,
    compile_prepare_peak_bytes: usize,
    records_per_holder: usize,
    frames_per_holder: usize,
    largest_packet_bytes: usize,
    cumulative_packet_bytes_per_holder: usize,
    guard_disk_bytes_per_holder: u64,
    scan_peak_bytes: usize,
    native_batch_bytes: usize,
    python_batch_bytes: usize,
    native_receive_bytes: usize,
    python_receive_bytes: usize,
}

/// The caller must already have confirmed reader retirement and complete
/// ordered input. The adapter consumes the builder on both paths; no Program
/// or scan handle is returned. The outer owner still gates publication on its
/// own scope's successful retirement.
fn quote_only(
    draft: FundedQuoteDraft,
    mut cancelled: impl FnMut() -> bool,
    output: &mut [u8; RESULT_BYTES],
) -> Result<usize, Refusal> {
    output.fill(0);
    let mut check = || {
        if cancelled() {
            return Err(ImportedCandidateRefusal::Cancelled);
        }
        Ok(())
    };
    let price = scan_imported_candidate_checked(draft.0, &mut check).map_err(Refusal::Quote)?;
    // Terminal consumed all source/compiler owners. Serialize only the closed
    // public schema into fixed, private staging. A refusal cannot expose
    // partially serialized bytes through the output.
    let mut staged = [0; RESULT_BYTES];
    let mut writer = std::io::Cursor::new(staged.as_mut_slice());
    serde_json::to_writer(
        &mut writer,
        &Receipt {
            schema: "pllm.fss.source-qualification-quote.v2",
            execution_admitted: false,
            profile: price.binding.profile,
            source: price.binding.source,
            plan: price.binding.plan,
            input_digest: price.input_digest,
            layout: price.binding.layout,
            work: price.resources.work,
            material_bytes: price.resources.material_bytes,
            frame_bytes: price.resources.frame_bytes,
            public_copy_bytes: price.resources.public_copy_bytes,
            source_disk_bytes: price.source_disk_bytes,
            source_reservation_bytes: price.source_reservation_bytes,
            ingestion_peak_bytes: price.phases.ingestion_peak_bound,
            compile_prepare_peak_bytes: price.phases.compile_prepare_peak_bound,
            records_per_holder: price.records,
            frames_per_holder: price.frames,
            largest_packet_bytes: price.largest_packet,
            cumulative_packet_bytes_per_holder: price.cumulative_packets,
            guard_disk_bytes_per_holder: price.guard_disk_bytes,
            scan_peak_bytes: price.peak_bytes,
            native_batch_bytes: price.native_batch_bytes,
            python_batch_bytes: price.python_batch_bytes,
            native_receive_bytes: price.native_receive_bytes,
            python_receive_bytes: price.python_receive_bytes,
        },
    )
    .map_err(|_| Refusal::Result)?;
    let size = writer.position() as usize;
    check().map_err(Refusal::Quote)?;
    output[..size].copy_from_slice(&staged[..size]);
    Ok(size)
}

#[test]
fn exact_energy_generated_quote_adapter() {
    let (config, _, _) = dense_fixture();
    let config = serde_json::to_vec(&config).unwrap();
    let make_builder = || {
        SourceBuilder::new_with_capacity(
            &config,
            1,
            2,
            crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC,
            Capacity::Decoder,
        )
        .unwrap()
    };
    let disk = make_builder().admitted().unwrap().source_disk_bytes + SCRATCH_RESERVE;
    let overlap = 131_104;
    let external = 2 * RESULT_BYTES;
    let funded = MAX_ALLOCATION_BYTES + external;
    let draft = || fund(make_builder(), overlap, external, funded, disk).unwrap();
    assert!(matches!(
        fund(make_builder(), overlap, external, funded - 1, disk),
        Err(Refusal::Funding)
    ));
    assert!(matches!(
        fund(make_builder(), overlap, external, funded, disk - 1),
        Err(Refusal::Funding)
    ));
    let mut output = [0xA5; RESULT_BYTES];
    assert!(matches!(
        quote_only(draft(), || false, &mut output),
        Err(Refusal::Quote(ImportedCandidateRefusal::Seal(_)))
    ));
    assert_eq!(output, [0; RESULT_BYTES]);
    let completed = || {
        let mut draft = draft();
        let builder = &mut draft.0;
        let (_, source) = file_source(false, SourceCase::NonzeroBody);
        for (name, shape) in builder.admitted().unwrap().source_shapes.clone() {
            let tensor = &source.tensors[source.find(&name, &shape).unwrap()];
            let mut codes = vec![0; tensor.len()];
            tensor.read_range(0, &mut codes).unwrap();
            let bytes: Vec<_> = codes
                .into_iter()
                .flat_map(|code| (code as f32 / 4096.).to_le_bytes())
                .collect();
            builder.append(&name, WeightDtype::F32, 0, &bytes).unwrap();
        }
        drop(source);
        append_fixture_rotary(builder);
        draft
    };
    let size = quote_only(completed(), || false, &mut output).unwrap();
    assert!(size < RESULT_BYTES);
    let receipt: serde_json::Value = serde_json::from_slice(&output[..size]).unwrap();
    assert_eq!(receipt["records_per_holder"], 4_037);
    assert_eq!(receipt["frames_per_holder"], 951);
    assert_eq!(receipt["scan_peak_bytes"], 25_635_226);
    assert_eq!(receipt["execution_admitted"], false);
    assert!(output[size..].iter().all(|&byte| byte == 0));
    assert!(matches!(
        quote_only(draft(), || true, &mut output),
        Err(Refusal::Quote(ImportedCandidateRefusal::Cancelled))
    ));
    assert_eq!(output, [0; RESULT_BYTES]);
    output.fill(0xA5);
    let mut checkpoints = 0;
    assert!(matches!(
        quote_only(
            completed(),
            || {
                checkpoints += 1;
                checkpoints == 6 // Cancel at receipt handoff, after scan and serialization.
            },
            &mut output
        ),
        Err(Refusal::Quote(ImportedCandidateRefusal::Cancelled))
    ));
    assert_eq!(output, [0; RESULT_BYTES]);
}
