//! Generated-only Decoder 1+2 with separate file-backed owners and native transport.
use super::*;
use crate::fss_decoder::{
    channel::{ClientRequest, Manifest, Request},
    import::{compile_ownership, SourceBuilder},
    program::Code,
    runtime::tests::dense_fixture,
    source::TensorImport,
    Capacity, OnlineSchedule, RotaryCoefficients, WeightDtype,
};
use pllm_types::Digest;

const SPARSE: i64 = 18_000_000;
const DENSE: i64 = 17_000_000;

#[path = "exact_energy_descriptor_tests.rs"]
mod descriptor;
#[path = "exact_energy_quote_adapter_tests.rs"]
mod quote_adapter;

fn program(exact: bool, bad_padding: bool) -> Program {
    let (semantic, source) = file_source(bad_padding, SourceCase::Completion);
    let source = if exact {
        source.with_generated_exact_energy()
    } else {
        source.with_checked_ranges()
    };
    Program::compile_with_schedule(
        &semantic,
        source,
        2,
        Limits::for_capacity(Capacity::Decoder),
        OnlineSchedule::TensorV1,
    )
    .unwrap()
}

#[derive(Clone, Copy)]
enum SourceCase {
    Completion,
    NonzeroBody,
    MissingGamma,
    InvalidGamma,
}

fn file_source(bad_padding: bool, case: SourceCase) -> (DecoderPlan, Source) {
    let (_, semantic, source) = dense_fixture();
    let tensors = source
        .tensors
        .iter()
        .filter(|tensor| {
            !matches!(case, SourceCase::MissingGamma) || tensor.id() != "model.norm.weight"
        })
        .map(|tensor| {
            let mut codes = vec![0; tensor.len()];
            if tensor.id() == "model.embed_tokens.weight" {
                codes.copy_from_slice(&[0, 4096, SPARSE, 0, DENSE, DENSE]);
                if bad_padding {
                    codes.swap(0, 4);
                    codes.swap(1, 5);
                }
            } else if matches!(case, SourceCase::InvalidGamma) && tensor.id() == "model.norm.weight"
            {
                // Valid signed A50 Q12 source code, unsafe raw gamma product.
                codes.fill(1 << 47);
            } else if tensor.id().ends_with("norm.weight")
                || matches!(case, SourceCase::NonzeroBody)
            {
                codes.copy_from_slice(tensor.values().unwrap());
            }
            let payload: Vec<_> = codes
                .iter()
                .flat_map(|&code| (code as f32 / 4096.0).to_le_bytes())
                .collect();
            let mut owner =
                TensorImport::new(tensor.id(), tensor.shape(), Capacity::Decoder).unwrap();
            owner.append(WeightDtype::F32, &payload).unwrap();
            let imported = owner.finish().unwrap();
            let mut read = vec![0; tensor.len()];
            imported.read_range(0, &mut read).unwrap();
            assert_eq!(read, codes);
            imported
        })
        .collect();
    let source = Source::new_with_capacity(tensors, Capacity::Decoder)
        .unwrap()
        .with_rotary(source.rotary)
        .unwrap();
    (semantic, source)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QuoteBinding {
    profile: &'static str,
    source: [u8; 32],
    plan: [u8; 32],
    layout: (usize, usize, usize, usize),
}

impl QuoteBinding {
    fn of(program: &Program) -> Self {
        Self {
            profile: program.profile(),
            source: program.source_digest(),
            plan: program.digest(),
            layout: (
                program.initial,
                program.sequence,
                program.selections,
                program.vocabulary(),
            ),
        }
    }
}

/// Diagnostic-only entry. Owns the freshly derived ledger and never yields a
/// Program, endpoint, or material handle. A receipt only identifies the quote.
struct CandidateQuote(Program);

impl CandidateQuote {
    fn compile(semantic: &DecoderPlan, source: Source) -> Result<Self, Error> {
        Self::compile_context(semantic, source).map_err(|failure| failure.error)
    }

    fn compile_context(
        semantic: &DecoderPlan,
        source: Source,
    ) -> Result<Self, crate::fss_decoder::AdmissionFailure<Error>> {
        if source.capacity() != Capacity::Decoder || source.disk_backing()?.is_empty() {
            return Err(Error::Context.into());
        }
        let program = Program::compile_with_schedule_context(
            semantic,
            source.with_generated_exact_energy(),
            2,
            Limits::for_capacity(Capacity::Decoder),
            OnlineSchedule::TensorV1,
        )?;
        Ok(Self(program))
    }

    fn scan(self, binding: QuoteBinding) -> Result<Admission, AdmissionFailure> {
        scan_bound_program(&self.0, binding)
    }
}

fn scan_bound_program(program: &Program, binding: QuoteBinding) -> Result<Admission, AdmissionFailure> {
    if binding != QuoteBinding::of(program) {
        return Err(AdmissionFailure::new(
            AdmissionStage::Manifest,
            Error::Context,
        ));
    }
    admit_with_receive_diagnostic(
        program,
        context(program),
        MaterialDelivery::BatchV1,
        MaterialReceive::FrozenWindow,
    )
}

/// Test-only terminal for a bounded source stream. Successful sealing is not
/// proof of checkpoint provenance; that belongs to the caller's pinned reader.
fn scan_imported_candidate(
    builder: SourceBuilder,
) -> Result<ImportedCandidatePrice, ImportedCandidateRefusal> {
    scan_imported_candidate_checked(builder, &mut || Ok(()), &mut QuoteTimings::default())
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub(in crate::fss_decoder) struct QuoteTimings {
    pub(in crate::fss_decoder) native_import_ns: Option<u64>,
    pub(in crate::fss_decoder) compile_ns: Option<u64>,
    pub(in crate::fss_decoder) scan_ns: Option<u64>,
}

fn measure<T>(elapsed: &mut Option<u64>, operation: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let result = operation();
    // A bound of 600 s is enforced at the surrounding qualification boundary.
    let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    *elapsed = Some(elapsed.unwrap_or_default().saturating_add(ns));
    result
}

fn scan_imported_candidate_checked(
    builder: SourceBuilder,
    check: &mut impl FnMut() -> Result<(), ImportedCandidateRefusal>,
    timings: &mut QuoteTimings,
) -> Result<ImportedCandidatePrice, ImportedCandidateRefusal> {
    use ImportedCandidateRefusal::*;

    check()?;
    let imported =
        measure(&mut timings.native_import_ns, || builder.seal_source()).map_err(Seal)?;
    check()?;
    if imported.outputs != 2
        || imported.resolved.is_some()
        || imported.numeric_profile != crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC
    {
        return Err(Binding);
    }
    let ownership = measure(&mut timings.compile_ns, || {
        compile_ownership(&imported.plan, &imported.source, imported.phases)
    })
    .map_err(Ownership)?;
    check()?;
    let quote = measure(&mut timings.compile_ns, || {
        CandidateQuote::compile_context(&imported.plan, imported.source)
    })
    .map_err(Compile)?;
    let binding = QuoteBinding::of(&quote.0);
    if binding.profile != crate::fss_decoder::sdk::GENERATED_EXACT_ENERGY_NUMERIC
        || binding.layout.0 != 1
        || binding.layout.1 != 2
        || binding.layout.2 != 2
    {
        return Err(Binding);
    }
    if quote.0.resources().metadata_bytes < ownership.schedule_metadata_credit_floor {
        return Err(Binding);
    }
    // No additional descriptor or semantic plan lives through the scan.
    drop(imported.plan);
    scan_price(
        quote.0,
        binding,
        imported.input_digest,
        ownership.phases,
        check,
        timings,
    )
}

pub(in crate::fss_decoder) struct OrdinaryQuotePins<'a> {
    pub semantic: &'a str,
    pub ieee: &'a str,
    pub q12: &'a str,
    /// Independent expectation, required before any transport scan or quote.
    pub program: &'a Digest,
}

/// Checkpoint-free entry seam for a future authenticated reader. The caller owns
/// authentication, ingress funding and retirement. This consumes the ordinary
/// source, preserving the compiler's admission and ordered proof ledger.
pub(in crate::fss_decoder) fn scan_ordinary_source(
    builder: SourceBuilder,
    pins: OrdinaryQuotePins<'_>,
    check: &mut impl FnMut() -> Result<(), ImportedCandidateRefusal>,
    timings: &mut QuoteTimings,
) -> Result<ImportedCandidatePrice, ImportedCandidateRefusal> {
    use crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC;
    use ImportedCandidateRefusal::*;

    check()?;
    let admitted = builder.admitted().map_err(Seal)?;
    if admitted.capacity != Capacity::Decoder
        || admitted.numeric_profile != DENSE_ROPE_CHECKED_ENERGY_NUMERIC
        || admitted.plan.digest().as_str() != pins.semantic
    {
        return Err(Binding);
    }
    let imported =
        measure(&mut timings.native_import_ns, || builder.seal_source()).map_err(Seal)?;
    if imported.resolved.is_some()
        || imported.outputs != 2
        || imported.plan.prefill.query_sequence != 1
        || Digest::from_sha256(imported.input_digest).as_str() != pins.ieee
        || Digest::from_sha256(imported.source.digest()).as_str() != pins.q12
    {
        return Err(Binding);
    }
    check()?;
    let imported = measure(&mut timings.compile_ns, || {
        SourceBuilder::compile_sealed_source(imported, OnlineSchedule::TensorV1)
    })
    .map_err(Compile)?;
    let binding = QuoteBinding::of(&imported.program);
    if &Digest::from_sha256(binding.plan) != pins.program {
        return Err(Binding);
    }
    scan_price(
        imported.program,
        binding,
        imported.input_digest,
        imported.ownership.phases,
        check,
        timings,
    )
}

fn scan_price(
    program: Program,
    binding: QuoteBinding,
    input_digest: [u8; 32],
    phases: crate::fss_decoder::sdk::SourcePhaseAdmission,
    check: &mut impl FnMut() -> Result<(), ImportedCandidateRefusal>,
    timings: &mut QuoteTimings,
) -> Result<ImportedCandidatePrice, ImportedCandidateRefusal> {
    use ImportedCandidateRefusal::*;

    let resources = program.resources();
    let source_disk_bytes = program.source_disk_bytes();
    let source_reservation_bytes = program.source.reservation_bytes();
    check()?;
    let scan = measure(&mut timings.scan_ns, || scan_bound_program(&program, binding))
        .map_err(Scan)?;
    check()?;
    if scan.kernels() != resources.kernels
        || scan.primitive_requests_per_party() != resources.primitive_requests_per_party
    {
        return Err(Counts);
    }
    let batch = scan.delivery_batch().ok_or(Counts)?;
    let receive = scan.material_receive().ok_or(Counts)?;
    Ok(ImportedCandidatePrice {
        binding,
        input_digest,
        source_disk_bytes,
        source_reservation_bytes,
        phases,
        resources,
        records: scan.primitive_requests_per_party(),
        largest_packet: scan.largest_packet_bytes(),
        cumulative_packets: scan.cumulative_packet_bytes_per_party_bound(),
        guard_disk_bytes: scan.guard_disk_bytes(),
        peak_bytes: scan.combined_reservation_bytes(),
        native_batch_bytes: batch.native_reservation_bytes(),
        python_batch_bytes: batch.python_overlap_bytes(),
        native_receive_bytes: receive.native_reservation_bytes(),
        python_receive_bytes: receive.python_overlap_bytes(),
        frames: scan.frames_per_party(),
    })
}

#[derive(Debug)]
pub(in crate::fss_decoder) enum ImportedCandidateRefusal {
    Seal(Error),
    Binding,
    Ownership(Error),
    Compile(crate::fss_decoder::AdmissionFailure<Error>),
    Scan(AdmissionFailure),
    Counts,
    Cancelled,
}

#[derive(Debug)]
pub(in crate::fss_decoder) struct ImportedCandidatePrice {
    binding: QuoteBinding,
    input_digest: [u8; 32],
    pub source_disk_bytes: u64,
    source_reservation_bytes: usize,
    phases: crate::fss_decoder::sdk::SourcePhaseAdmission,
    resources: crate::fss_decoder::program::Resources,
    pub records: usize,
    pub largest_packet: usize,
    pub cumulative_packets: usize,
    pub guard_disk_bytes: u64,
    peak_bytes: usize,
    native_batch_bytes: usize,
    python_batch_bytes: usize,
    native_receive_bytes: usize,
    python_receive_bytes: usize,
    pub frames: usize,
}

#[test]
fn exact_energy_sealed_source_quote_terminal() {
    use crate::fss_decoder::sdk::DENSE_ROPE_CHECKED_NUMERIC;

    let (config, _, _) = dense_fixture();
    let config = serde_json::to_vec(&config).unwrap();
    let make_builder = || {
        SourceBuilder::new_with_capacity(
            &config,
            1,
            2,
            DENSE_ROPE_CHECKED_NUMERIC,
            Capacity::Decoder,
        )
        .unwrap()
    };
    assert!(matches!(
        scan_imported_candidate(make_builder()),
        Err(ImportedCandidateRefusal::Seal(Error::Context))
    ));
    let (_, source) = file_source(false, SourceCase::NonzeroBody);
    let mut builder = make_builder();
    for (name, shape) in builder.admitted().unwrap().source_shapes.clone() {
        let tensor = &source.tensors[source.find(&name, &shape).unwrap()];
        let mut codes = vec![0; tensor.len()];
        tensor.read_range(0, &mut codes).unwrap();
        for (index, chunk) in codes.chunks(3).enumerate() {
            let bytes: Vec<_> = chunk
                .iter()
                .flat_map(|&code| (code as f32 / 4096.).to_le_bytes())
                .collect();
            builder
                .append(&name, WeightDtype::F32, index * 3, &bytes)
                .unwrap();
        }
    }
    append_fixture_rotary(&mut builder);
    let source_digest = source.digest();
    drop(source);
    let price = scan_imported_candidate(builder).unwrap();
    assert!(!std::mem::needs_drop::<ImportedCandidatePrice>());
    assert_eq!(price.binding.source, source_digest);
    assert_eq!(price.binding.layout, (1, 2, 2, 3));
    assert_ne!(price.input_digest, [0; 32]);
    assert_eq!(price.source_disk_bytes, 1_088);
    assert!(price.phases.ingestion_peak_bound <= MAX_ALLOCATION_BYTES);
    assert!(price.phases.compile_prepare_peak_bound <= MAX_ALLOCATION_BYTES);
    assert_fixture_price(&price);
}

fn append_fixture_rotary(builder: &mut SourceBuilder) {
    let cosine = [
        1f32,
        1.,
        f32::from_bits(0x3f0a5140),
        f32::from_bits(0x3f0a5140),
    ];
    let sine = [
        0f32,
        0.,
        f32::from_bits(0x3f576aa4),
        f32::from_bits(0x3f576aa4),
    ];
    let cosine: Vec<_> = cosine.into_iter().flat_map(f32::to_le_bytes).collect();
    let sine: Vec<_> = sine.into_iter().flat_map(f32::to_le_bytes).collect();
    for (name, shape) in builder.admitted().unwrap().rotary_shapes.clone() {
        assert_eq!(shape, [2, 2]);
        builder.append_rotary(&name, 0, &cosine, &sine).unwrap();
    }
}

fn assert_fixture_price(price: &ImportedCandidatePrice) {
    let (semantic, direct_source) = file_source(false, SourceCase::NonzeroBody);
    // Both paths use TensorImport and the same rotary payload constructor.
    // SourceBuilder reserves exactly the admitted lengths; direct collect/push
    // may retain spare slots. Count those two backings independently of work.
    let tensor_slack = (direct_source.tensors.capacity() - direct_source.tensors.len())
        * std::mem::size_of::<Tensor>();
    let rotary_slack = (direct_source.rotary.capacity() - direct_source.rotary.len())
        * std::mem::size_of::<RotaryCoefficients>();
    let extra_source_bytes = tensor_slack + rotary_slack;
    assert_eq!(
        direct_source.reservation_bytes(),
        price.source_reservation_bytes + extra_source_bytes
    );
    let direct = CandidateQuote::compile(&semantic, direct_source).unwrap();
    assert_eq!(QuoteBinding::of(&direct.0), price.binding);
    let direct_resources = direct.0.resources();
    drop(semantic);
    let direct_scan = direct.scan(price.binding).unwrap();
    // Phase bounds above cover importer ownership separately. Schedule
    // bootstrap charges three copies of Program metadata (which includes
    // Source), while transport aggregates three metadata owners at its peak.
    let extra_owner_charge = 3 * extra_source_bytes;
    assert_eq!(
        direct_resources.metadata_bytes,
        price.resources.metadata_bytes + extra_source_bytes
    );
    assert_eq!(
        direct_resources.work,
        price.resources.work + extra_owner_charge
    );
    assert_eq!(
        direct_resources.public_copy_bytes,
        price.resources.public_copy_bytes + extra_owner_charge
    );
    assert_eq!((price.records, price.frames), (4_037, 951));
    assert_eq!(
        (price.largest_packet, price.cumulative_packets),
        (43_256, 3_975_644)
    );
    assert_eq!(price.guard_disk_bytes, 270_336);
    assert_eq!(direct_scan.combined_reservation_bytes(), 25_636_570);
    assert_eq!(
        direct_scan.combined_reservation_bytes(),
        price.peak_bytes + extra_owner_charge
    );
    assert_eq!(
        (price.native_batch_bytes, price.python_batch_bytes),
        (2_123_888, 11_014_144)
    );
    assert_eq!(
        (price.native_receive_bytes, price.python_receive_bytes),
        (101_912, 655_360)
    );
    println!(
        "generated sealed-source quote: tensor_slack={tensor_slack} rotary_slack={rotary_slack} \
         direct_work={} sealed_work={} sealed_peak={} records={} frames={}",
        direct_resources.work, price.resources.work, price.peak_bytes, price.records, price.frames
    );
}

#[test]
fn exact_energy_source_bound_compile_scan() {
    let (semantic, source) = file_source(false, SourceCase::NonzeroBody);
    let source_digest = source.digest();
    let start = std::time::Instant::now();
    let quote = CandidateQuote::compile(&semantic, source).unwrap();
    let compile_seconds = start.elapsed().as_secs_f64();
    let program = &quote.0;
    let binding = QuoteBinding::of(program);
    assert_eq!(
        binding.profile,
        crate::fss_decoder::sdk::GENERATED_EXACT_ENERGY_NUMERIC
    );
    assert_eq!(binding.source, source_digest);
    assert_eq!(binding.layout, (1, 2, 2, 3));

    let node = |id| {
        semantic
            .prefill
            .operations
            .iter()
            .position(|op| op.id == id)
            .unwrap()
    };
    let input_norm = node("layer.0.input_norm");
    let final_norm = node("final_norm");
    let ledger = program.energy.as_ref().unwrap();
    let row = |index| {
        ledger
            .row(source_digest, index, &program.nodes[index])
            .unwrap()
    };
    let Code::Norm { input, .. } = program.nodes[input_norm].code else {
        unreachable!()
    };
    assert_eq!(row(input), 2 * (DENSE as u128).pow(2));
    for index in [input_norm, final_norm] {
        assert_eq!(
            program.norm_row_energy(index).unwrap(),
            Some((1u128 << 49) - 2)
        );
        assert!(row(index) > 0);
        let range = program.nodes[index].range;
        assert!(range.lo <= 0 && range.hi >= 0);
    }
    let head = node("output_head");
    // OutputHead reads a LastToken node, so verify an actual immediate
    // norm-to-projection certificate as well as the downstream head bound.
    assert!(program.nodes.iter().enumerate().any(|(index, n)| {
        ledger
            .affine(source_digest, index, n)
            .unwrap()
            .is_some_and(|proof| proof.matches(input_norm, &program.nodes[input_norm]))
            && row(index) > 0
    }));
    assert!(row(head) > 0);

    let resources = program.resources();
    let source_bytes = 3 * program.source_disk_bytes();
    let start = std::time::Instant::now();
    let scan = quote.scan(binding).unwrap();
    let scan_seconds = start.elapsed().as_secs_f64();
    let records = scan.primitive_requests_per_party();
    assert_eq!(records, resources.primitive_requests_per_party);
    assert_eq!(scan.kernels(), resources.kernels);
    assert_eq!(scan.guard_capacity(), records);
    assert_eq!(scan.material_delivery(), MaterialDelivery::BatchV1);
    let batch = scan.delivery_batch().unwrap();
    let receive = scan.material_receive().unwrap();
    assert_ne!(scan.transcript_digest(), [0; 32]);
    assert!(scan.combined_reservation_bytes() <= MAX_ALLOCATION_BYTES);

    // Decoder external-AAD v2 disk bound, same 24-byte header and 16-byte
    // tag as MaterialTape.price. No packet, tape, or guard is created here.
    let packet = scan.largest_packet_bytes() as u64;
    let cumulative = scan.cumulative_packet_bytes_per_party_bound() as u64;
    let records = records as u64;
    let tape = cumulative.min(records * packet) + 40 * records;
    assert!(tape <= 32 << 30);
    let guard = scan.guard_disk_bytes();
    let disk = source_bytes + 2 * (tape + guard) + (2 << 30);
    let frames = scan.frames_per_party();
    println!(
        "generated source-bound 1+2: records={records} largest_packet={packet} \
         cumulative_packet={cumulative} tape_per_holder={tape} guard_per_holder={guard} \
         source_three_owners={source_bytes} scratch_with_reserve={disk} \
         combined_native_batch_peak={} batch_native={} batch_python={} \
         receive_native_per_holder={} receive_python_per_holder={} \
         frames_per_party={frames} work={} compile_s={compile_seconds:.6} scan_s={scan_seconds:.6} \
         dealer_40mbps_tape_serialization_estimate_s={:.6} \
         rounds_40ms_rtt_estimate_s={:.6}",
        scan.combined_reservation_bytes(),
        batch.native_reservation_bytes(),
        batch.python_overlap_bytes(),
        receive.native_reservation_bytes(),
        receive.python_overlap_bytes(),
        resources.work,
        2. * tape as f64 * 8. / 40_000_000.,
        frames as f64 * 0.04,
    );

    // Token-zero contents differ; geometry and profile do not. Refuse the
    // prior quote before starting the new owner's transport scan.
    let (_, changed) = file_source(true, SourceCase::NonzeroBody);
    let changed = CandidateQuote::compile(&semantic, changed).unwrap();
    let other = QuoteBinding::of(&changed.0);
    assert_eq!(other.profile, binding.profile);
    assert_eq!(other.layout, binding.layout);
    assert_ne!(other.source, binding.source);
    assert_ne!(other.plan, binding.plan);
    assert!(matches!(
        changed.scan(binding),
        Err(AdmissionFailure {
            stage: AdmissionStage::Manifest,
            error: Error::Context,
            ..
        })
    ));

    for case in [SourceCase::MissingGamma, SourceCase::InvalidGamma] {
        let (_, source) = file_source(false, case);
        assert!(matches!(
            CandidateQuote::compile(&semantic, source),
            Err(Error::Domain)
        ));
    }
}

fn oracle(row: [i64; 2], gamma: [i64; 2]) -> [i64; 2] {
    let s = 1 + row.map(|x| (x as i128).pow(2) as u128).iter().sum::<u128>();
    if s >= 1 << 49 {
        return [0; 2];
    }
    let e = s.ilog2();
    let bin = (128 * s) >> e;
    let reciprocal = (((1u128 << 56) / (bin << e)).isqrt()) as i64;
    std::array::from_fn(|i| ((row[i] * reciprocal).div_euclid(4096) * gamma[i]).div_euclid(4096))
}

#[test]
fn exact_energy_completion_owned_sources_masks_and_retirement() {
    for (epoch, (input, bad_padding, fault, expected)) in [
        (1, false, Fault::None, Some([1, 1])),
        (0, false, Fault::None, None), // Nonzero first selection; feedback 2 refuses late.
        (2, false, Fault::None, None), // Active row refusal.
        (1, true, Fault::None, None),  // Inactive physical row looks up invalid token zero.
        (1, false, Fault::ReplayMaterial, None),
        (1, false, Fault::FinishError, None),
    ]
    .into_iter()
    .enumerate()
    {
        let programs: [Program; 3] = std::array::from_fn(|_| program(true, bad_padding));
        let [dealer_program, a_program, b_program] = &programs;
        let legacy = program(false, bad_padding);
        assert_eq!(legacy.source_digest(), dealer_program.source_digest());
        assert_ne!(legacy.digest(), dealer_program.digest());
        assert_ne!(legacy.profile(), dealer_program.profile());
        assert_eq!(
            dealer_program.resources().kernels + 12,
            legacy.resources().kernels
        );
        assert_eq!(
            (
                dealer_program.initial,
                dealer_program.sequence,
                dealer_program.selections
            ),
            (1, 2, 2)
        );
        let mut files = std::collections::BTreeSet::new();
        let mut paths_per_role = None;
        for owner in &programs {
            let backing = owner.source.disk_backing().unwrap();
            assert!(!backing.is_empty());
            assert_eq!(
                owner.source.disk_bytes(),
                dealer_program.source.disk_bytes()
            );
            assert_eq!(*paths_per_role.get_or_insert(backing.len()), backing.len());
            for record in backing {
                assert!(files.insert((record.device, record.file)));
            }
        }
        let manifests = programs
            .each_ref()
            .map(|p| Manifest::new([1; 32], [2; 32], p).unwrap());
        let old = Manifest::new([1; 32], [2; 32], &legacy).unwrap();
        drop(legacy);
        assert!(ClientRequest::new(
            [1; 32],
            [9; 32],
            [
                manifests[0].as_bytes(),
                manifests[1].as_bytes(),
                old.as_bytes()
            ],
            &[input]
        )
        .is_err());
        let mut client = ClientRequest::new(
            [1; 32],
            [epoch as u8 + 1; 32],
            manifests.each_ref().map(Manifest::as_bytes),
            &[input],
        )
        .unwrap();
        let mut a_request = Request::parse(client.manifest_bytes(), &manifests[1]).unwrap();
        let mut b_request = Request::parse(client.manifest_bytes(), &manifests[2]).unwrap();
        let ctx = a_request.context();
        assert_eq!(ctx.plan, dealer_program.digest());
        assert!(Request::parse(client.manifest_bytes(), &old).is_err());
        let scan = admit(dealer_program, ctx).unwrap();
        let r = dealer_program.resources();
        assert_eq!(
            scan.primitive_requests_per_party(),
            r.primitive_requests_per_party
        );
        assert_eq!(scan.kernels(), r.kernels);
        assert_eq!(scan.guard_capacity(), r.primitive_requests_per_party);
        assert!(scan.guard_disk_bytes() > 0);
        assert!(r.work > 0 && r.work <= dealer_program.limits.max_work);
        let ledger = dealer_program.energy.as_ref().unwrap();
        let source = dealer_program.source_digest();
        let input_norm = dealer_program
            .nodes
            .iter()
            .position(|node| matches!(node.code, Code::Norm { .. }))
            .unwrap();
        let Code::Norm {
            input: producer, ..
        } = dealer_program.nodes[input_norm].code
        else {
            unreachable!()
        };
        let limit = (1u128 << 49) - 2;
        assert!(
            ledger
                .row(source, producer, &dealer_program.nodes[producer])
                .unwrap()
                > limit
        );
        assert_eq!(
            dealer_program.norm_row_energy(input_norm).unwrap(),
            Some(limit)
        );
        let affine_consumers = dealer_program
            .nodes
            .iter()
            .enumerate()
            .filter(|(index, node)| ledger.affine(source, *index, node).unwrap().is_some())
            .count();
        assert!(affine_consumers > 0);
        println!(
            "generated 1+2 resources={r:?} guard_disk={} source_disk_per_owner={}",
            scan.guard_disk_bytes(),
            dealer_program.source.disk_bytes()
        );
        for owner in [a_program, b_program] {
            assert_eq!(owner.resources().work, r.work);
            assert_eq!(
                admit(owner, ctx).unwrap().transcript_digest(),
                scan.transcript_digest()
            );
        }
        let a_input = a_request
            .take_input(0, &client.take_input(0).unwrap())
            .unwrap();
        let b_input = b_request
            .take_input(1, &client.take_input(1).unwrap())
            .unwrap();
        let (mut dealer, [mut a, mut b], inspection) = endpoints(fault);
        dealer.audit = Some(Vec::new());
        let (prep, left, right) = thread::scope(|scope| {
            let d = scope.spawn(|| prepare(dealer_program, ctx, &mut dealer));
            let l = scope.spawn(|| execute(a_program, 0, ctx, a_input, &mut a));
            let r = scope.spawn(|| execute(b_program, 1, ctx, b_input, &mut b));
            (d.join().unwrap(), l.join().unwrap(), r.join().unwrap())
        });
        inspection.drained();
        if fault != Fault::None {
            assert!(right.is_err());
            assert_eq!(inspection.counts.worker[1].load(Ordering::SeqCst), 1);
            if fault == Fault::ReplayMaterial {
                assert!(left.is_err() && b.material_calls >= 2);
            } else {
                assert_eq!(b.trace.len(), b_program.nodes.len() * 2);
            }
            a_request.cancel();
            b_request.cancel();
            client.cancel();
            assert!(client.is_consumed());
            assert!(a_request.is_consumed() && b_request.is_consumed());
            for queue in &inspection.materials {
                assert!(queue.state.lock().unwrap().1);
            }
            for queue in &inspection.frames {
                assert!(queue.state.lock().unwrap().1);
            }
            continue;
        }
        prep.unwrap();
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(
            inspection.counts.delivered.load(Ordering::SeqCst),
            2 * r.primitive_requests_per_party
        );
        assert_eq!(a.material_calls, r.primitive_requests_per_party);
        assert_eq!(b.material_calls, r.primitive_requests_per_party);
        let records = dealer.audit.take().unwrap();
        let mut consumed = std::collections::BTreeSet::new();
        for record in records {
            assert!(consumed.insert((record.role, record.kernel.ordinal, record.pc)));
        }
        assert_eq!(a.trace.len(), a_program.nodes.len() * 2);
        let at = |step, node| {
            let i: usize = step * a_program.nodes.len() + node;
            open(&a.trace[i].2, &b.trace[i].2)
        };
        let mut embedding = [[0, 4096], [SPARSE, 0], [DENSE; 2]];
        if bad_padding {
            embedding.swap(0, 2);
        }
        let first = [2, 1, 0][input as usize];
        for (step, second) in [0, first].into_iter().enumerate() {
            let mut gammas = [[4096, 4160], [4032, 4096], [4160, 4032]].into_iter();
            for (node, template) in a_program.nodes.iter().enumerate() {
                if matches!(template.code, Code::Norm { .. }) {
                    let gamma = gammas.next().unwrap();
                    let expected = [input as usize, second].map(|id| oracle(embedding[id], gamma));
                    assert_eq!(
                        at(step, node),
                        expected
                            .into_iter()
                            .flatten()
                            .map(|x| x as u64 & MASK)
                            .collect::<Vec<_>>()
                    );
                }
            }
            assert!(gammas.next().is_none());
        }
        if input == 0 {
            assert_eq!(at(0, a_program.nodes.len() - 1), [2]);
            assert_eq!(&at(1, input_norm)[2..], &[0, 0]);
        }
        if let Some(tokens) = expected {
            for (step, token) in tokens.into_iter().enumerate() {
                assert_eq!(at(step, a_program.nodes.len() - 1), [u64::from(token)]);
            }
        }
        if expected.is_none() {
            assert_eq!(open(left.values(), right.values()), [0, 0]);
        }
        let reply_a = a_request.output(0, left).unwrap();
        let reply_b = b_request.output(1, right).unwrap();
        let result = client.finish(&reply_a, &reply_b);
        match expected {
            Some(tokens) => assert_eq!(&*result.unwrap(), &tokens),
            None => assert!(matches!(result, Err(Error::Domain))),
        }
    }
}
