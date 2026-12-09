//! Generated Qwen2 claim schedule, with scalar full-share frames in one process.
//! Test-owned operator approval. Host config v1 only selects D31/D32 raw
//! inventories: `LocalStartup::parse_into` cannot provision a GKM publication
//! digest, and `ApprovedSource` conveys no publisher authority.

use super::*;
use crate::delegated_decoder::GkmDecoderContract;
use pllm_garble::shared_allocation::Budget;

const TOKEN: usize = 3;

struct SourcePlanBinding {
    source: [u8; 32],
    semantic_plan: [u8; 32],
    lowered_plan: Digest,
}

impl SourcePlanBinding {
    fn from_bound_source(source: &BoundSource, decoder: &GkmDecoderContract) -> Self {
        Self {
            source: source.digest,
            semantic_plan: crate::original_import::semantic_identity(&decoder.plan).unwrap(),
            lowered_plan: decoder.digest(),
        }
    }
}

struct OperatorApproval {
    binding: SourcePlanBinding,
    sharing: gkm::SharingProfile,
    runtime_context: [u8; 32],
    pin: [u8; 32],
}

#[derive(Debug, PartialEq, Eq)]
enum ImportError {
    MissingApproval,
    Source,
    Plan,
    Profile,
    Runtime,
    Publication(gkm::Error),
}

fn import_approved(
    approval: Option<&OperatorApproval>,
    source: &BoundSource,
    contract: &GkmRuntimeContract,
    candidate: &WireBytes,
) -> Result<gkm::Client, ImportError> {
    let approval = approval.ok_or(ImportError::MissingApproval)?;
    let expected = SourcePlanBinding::from_bound_source(source, contract.decoder());
    if approval.binding.semantic_plan != expected.semantic_plan
        || approval.binding.lowered_plan != expected.lowered_plan
    {
        return Err(ImportError::Plan);
    }
    if approval.binding.source != expected.source {
        return Err(ImportError::Source);
    }
    if approval.sharing != contract.sharing_profile()
        || approval.sharing != gkm::SharingProfile::FullShares
        || contract.execution().is_some()
    {
        return Err(ImportError::Profile);
    }
    // Includes the exact SDK source lock, tokenizer, and execution contract.
    if approval.runtime_context != request_context(contract, source.digest) {
        return Err(ImportError::Runtime);
    }
    // WireBytes retains the existing wire reservation. Canonical import takes
    // its own General publication reservation before allocating native payload.
    let publication = Publication::import_wire_with_capacity(
        candidate.as_bytes(),
        approval.pin,
        contract.decoder().capacity(),
    )
    .map_err(ImportError::Publication)?;
    if publication.context() != expected.source {
        return Err(ImportError::Source);
    }
    gkm::Client::new(Arc::new(publication), approval.pin).map_err(ImportError::Publication)
}

struct Attempt {
    request_id: [u8; 32],
    first_reply: Vec<u8>,
    accepted_values: Vec<Vec<u8>>,
    start_bytes: usize,
    request_bytes: usize,
    reply_bytes: usize,
}

fn run_attempt(
    client: &gkm::Client,
    publication: &[u8],
    pin: [u8; 32],
    context: [u8; 32],
    calls: &[Step],
    contract: &GkmRuntimeContract,
    corrupt_final_claim: bool,
) -> Result<Attempt, gkm::Error> {
    let mut window = client.begin_wire(context, calls)?;
    let starts = window.start_frames()?;
    let mut workers = [Worker::Zero, Worker::One]
        .into_iter()
        .zip(&starts)
        .map(|(role, start)| {
            mode_importer(false, false, false, 2, 2)
                .worker(publication, pin, role, start.as_bytes())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let mut first_reply = Vec::new();
    let mut tentative = Vec::new();
    let mut request_bytes = 0;
    let mut reply_bytes = 0;
    for (index, step) in calls.iter().enumerate() {
        let requests = match step {
            Step::Lookup => window.lookup(TOKEN)?,
            Step::Linear(id) => {
                let spec = contract
                    .decoder()
                    .matrices
                    .iter()
                    .find(|spec| stage_id(spec) == *id)
                    .unwrap();
                window.linear(&vec![2048; spec.columns])?
            }
        };
        let zero = workers[0].execute(requests[0].as_bytes()).unwrap();
        let one = workers[1].execute(requests[1].as_bytes()).unwrap();
        request_bytes += requests.iter().map(WireBytes::len).sum::<usize>();
        reply_bytes += zero.len() + one.len();
        if index == 0 {
            first_reply.extend_from_slice(zero.as_bytes());
        }
        let mut bad_reply;
        let one_bytes = if corrupt_final_claim && index + 1 == calls.len() {
            assert!(matches!(step, Step::Linear(_)));
            bad_reply = one.as_bytes().to_vec();
            let body = bad_reply.len() - contract.decoder().vocabulary * 8;
            bad_reply[body] ^= 1; // Flip the low bit of one head ring element.
            &bad_reply
        } else {
            one.as_bytes()
        };
        let output = window.accept_replies(zero.as_bytes(), one_bytes).unwrap();
        tentative.push(float_bytes(output.values).unwrap());
    }
    for worker in &mut workers {
        worker.finish().unwrap(); // Worker completion conveys no acceptance.
    }
    let accepted = window.finish();
    assert!(matches!(window.finish(), Err(gkm::Error::Retired)));
    let accepted = accepted?;
    assert_eq!(accepted.publication(), pin);
    assert_eq!(accepted.steps(), calls.len());
    assert_eq!(accepted.request_id(), window.request_id());
    Ok(Attempt {
        request_id: accepted.request_id(),
        first_reply,
        accepted_values: tentative,
        start_bytes: starts.iter().map(WireBytes::len).sum(),
        request_bytes,
        reply_bytes,
    })
}

#[test]
fn locally_pinned_qwen_publication_reuses_immutable_verifier_metadata() {
    let _guard = process_import_guard();
    let contract = contract_mode(false, false, false, 2, 2);
    let decoder = contract.decoder();
    let tensors = mode_tensors(&contract);
    let borrowed = tensors
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
        .collect();
    let source = bind_source(decoder, &borrowed).unwrap();
    let stages: Vec<_> = decoder
        .matrices
        .iter()
        .zip(&source.matrices)
        .map(|(spec, matrix)| Stage {
            id: stage_id(spec),
            matrix,
        })
        .collect();
    let publish = || Publication::publish(source.digest, &stages, &source.table).unwrap();
    let publisher = publish();
    let approval = OperatorApproval {
        binding: SourcePlanBinding::from_bound_source(&source, decoder),
        sharing: contract.sharing_profile(),
        runtime_context: request_context(&contract, source.digest),
        pin: publisher.digest(),
    };
    let bytes = publisher.export_wire().unwrap();
    drop(publisher);

    let mut changed_tensors = mode_tensors(&contract);
    changed_tensors.get_mut(&decoder.table).unwrap()[..4].copy_from_slice(&0.25f32.to_le_bytes());
    let changed_borrowed = changed_tensors
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
        .collect();
    let changed_source = bind_source(decoder, &changed_borrowed).unwrap();
    let shorter = contract_mode(false, false, false, 1, 2);
    let shorter_source = bind_source(shorter.decoder(), &borrowed).unwrap();
    let seeded = contract_mode(true, false, false, 2, 2);
    let seeded_source = bind_source(seeded.decoder(), &borrowed).unwrap();
    for (operator_record, bound_source, runtime, error) in [
        (None, &source, &contract, ImportError::MissingApproval),
        (
            Some(&approval),
            &changed_source,
            &contract,
            ImportError::Source,
        ),
        (
            Some(&approval),
            &shorter_source,
            &shorter,
            ImportError::Plan,
        ),
        (
            Some(&approval),
            &seeded_source,
            &seeded,
            ImportError::Profile,
        ),
    ] {
        assert_eq!(
            import_approved(operator_record, bound_source, runtime, &bytes).err(),
            Some(error)
        );
    }

    // A second publication for the same source is valid under its own pin;
    // both its bytes and embedded pin are foreign to the operator approval.
    let foreign = publish();
    let foreign_pin = foreign.digest();
    let foreign_bytes = foreign.export_wire().unwrap();
    drop(foreign);
    assert_ne!(foreign_pin, approval.pin);
    assert!(Publication::import_wire(foreign_bytes.as_bytes(), foreign_pin).is_ok());
    assert_eq!(
        import_approved(Some(&approval), &source, &contract, &foreign_bytes).err(),
        Some(ImportError::Publication(gkm::Error::Binding))
    );
    drop(foreign_bytes);

    let pin = approval.pin;
    let verifier = import_approved(Some(&approval), &source, &contract, &bytes).unwrap();
    let calls = plan(&contract).unwrap();
    let context = request_context(&contract, source.digest);
    let first = run_attempt(
        &verifier,
        bytes.as_bytes(),
        pin,
        context,
        &calls,
        &contract,
        false,
    )
    .unwrap();
    let second = run_attempt(
        &verifier,
        bytes.as_bytes(),
        pin,
        context,
        &calls,
        &contract,
        false,
    )
    .unwrap();
    assert_ne!(first.request_id, second.request_id);
    assert_eq!(first.accepted_values, second.accepted_values);
    assert_eq!(first.start_bytes, second.start_bytes);
    assert_eq!(first.request_bytes, second.request_bytes);
    assert_eq!(first.reply_bytes, second.reply_bytes);

    // Independent clear oracle: generated coefficients are exact Q11 multiples
    // and every linear input equals 1. Read raw rows in the descriptor's order.
    let row_bytes = decoder.width * 4;
    let mut linear_claims = 0;
    let mut weight_elements = 0;
    for (step, output) in calls.iter().zip(&first.accepted_values) {
        match step {
            Step::Lookup => assert_eq!(
                output.as_slice(),
                &tensors[&decoder.table][TOKEN * row_bytes..(TOKEN + 1) * row_bytes]
            ),
            Step::Linear(id) => {
                let spec = decoder
                    .matrices
                    .iter()
                    .find(|spec| stage_id(spec) == *id)
                    .unwrap();
                let oracle: Vec<_> = spec
                    .members
                    .iter()
                    .flat_map(|member| {
                        tensors[&member.weight]
                            .chunks_exact(4 * spec.columns)
                            .flat_map(|row| {
                                row.chunks_exact(4)
                                    .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
                                    .sum::<f32>()
                                    .to_le_bytes()
                            })
                    })
                    .collect();
                assert_eq!(output, &oracle);
                linear_claims += 1;
                weight_elements += spec.rows * spec.columns;
            }
        }
    }

    // The worker independently joins the source and the complete compiled plan.
    let mut replay = verifier.begin_wire(context, &calls).unwrap();
    let starts = replay.start_frames().unwrap();
    let start = starts[0].as_bytes();
    let wrong_source_or_plan = [
        import_tensors(contract_mode(false, false, false, 2, 2), &changed_tensors),
        import_tensors(contract_mode(false, false, false, 1, 2), &tensors),
    ];
    for importer in wrong_source_or_plan {
        let error = importer
            .worker(bytes.as_bytes(), pin, Worker::Zero, start)
            .err()
            .unwrap();
        assert!(
            error.contains("transport publication source mismatch"),
            "{error}"
        );
    }
    let mut shortened = verifier
        .begin_wire(context, &calls[..calls.len() - 1])
        .unwrap();
    let short_starts = shortened.start_frames().unwrap();
    assert!(mode_importer(false, false, false, 2, 2)
        .worker(
            bytes.as_bytes(),
            pin,
            Worker::Zero,
            short_starts[0].as_bytes()
        )
        .is_err());
    drop(shortened);

    assert!(Publication::import_wire(&bytes.as_bytes()[..bytes.len() - 1], pin).is_err());
    {
        let budget = Budget::new(decoder.capacity().max_publication_wire_bytes()).unwrap();
        let _backing = budget.charge_external(bytes.len()).unwrap();
        let mut substituted = Vec::new();
        substituted.try_reserve_exact(bytes.len()).unwrap();
        assert_eq!(substituted.capacity(), bytes.len());
        substituted.extend_from_slice(bytes.as_bytes());
        *substituted.last_mut().unwrap() ^= 1; // Keep the expected pin in the header.
        assert!(matches!(
            Publication::import_wire(&substituted, pin),
            Err(gkm::Error::Binding)
        ));
    }

    let one_worker = mode_importer(false, false, false, 2, 2).worker(
        bytes.as_bytes(),
        pin,
        Worker::One,
        starts[1].as_bytes(),
    );
    let request = replay.lookup(TOKEN).unwrap();
    let fresh = one_worker.unwrap().execute(request[1].as_bytes()).unwrap();
    assert!(matches!(
        replay.accept_replies(&first.first_reply, fresh.as_bytes()),
        Err(gkm::Error::Binding)
    ));
    assert!(matches!(replay.finish(), Err(gkm::Error::Retired)));

    assert!(matches!(
        run_attempt(
            &verifier,
            bytes.as_bytes(),
            pin,
            context,
            &calls,
            &contract,
            true
        ),
        Err(gkm::Error::Verification)
    ));

    println!(
        "{}",
        json!({
            "scope": "generated Qwen2, local scalar full-share claim schedule; no trained request",
            "immutable": {
                "source_f32_bytes_per_import": tensors.values().map(Vec::len).sum::<usize>(),
                "publication_bytes": bytes.len(),
                "trusted_pin_bytes": pin.len(),
                "publisher_setup_count": 1,
                "owner_weight_scalar_terms": decoder.matrices.iter().map(|spec| spec.rows * spec.columns).sum::<usize>(),
                "owner_table_row_hashes": decoder.vocabulary,
                "verifier_import_count": 1,
            },
            "per_successful_attempt": {
                "worker_source_and_publication_imports": 2,
                "worker_publication_bytes_in_process": 2 * bytes.len(),
                "start_frame_bytes": first.start_bytes,
                "operation_request_frame_bytes": first.request_bytes,
                "operation_reply_frame_bytes": first.reply_bytes,
                "lookup_claims": calls.len() - linear_claims,
                "linear_claims": linear_claims,
                "linear_weight_elements_per_role": weight_elements,
                "final_verifications": 1,
            }
        })
    );
}
