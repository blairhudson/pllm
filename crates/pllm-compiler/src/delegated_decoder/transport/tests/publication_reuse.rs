//! Generated Qwen2 claim schedule, with scalar full-share frames in one process.
//! Test-owned operator approval. Host config v1 only selects D31/D32 raw
//! inventories: `LocalStartup::parse_into` cannot provision a GKM publication
//! digest, and `ApprovedSource` conveys no publisher authority.

use super::*;
use crate::delegated_decoder::GkmTransportImport;
use pllm_garble::shared_allocation::Budget;

const TOKEN: usize = 3;

#[derive(Clone)]
struct PublicationIdentity {
    source: [u8; 32],
    semantic_plan: [u8; 32],
    lowered_plan: Digest,
    runtime_context: [u8; 32],
    pin: [u8; 32],
}

impl PublicationIdentity {
    fn new(
        contract: &GkmRuntimeContract,
        source: &BoundSource,
        pin: [u8; 32],
    ) -> Result<Self, String> {
        let decoder = contract.decoder();
        Ok(Self {
            source: source.digest,
            semantic_plan: crate::original_import::semantic_identity(&decoder.plan)
                .map_err(|_| reject("approved publication semantic identity unavailable"))?,
            lowered_plan: decoder.digest(),
            // Includes the SDK source lock, tokenizer, and execution contract.
            runtime_context: request_context(contract, source.digest),
            pin,
        })
    }
}

// Provisioned by the fixture operator from the trusted offline export.
struct OperatorApproval(PublicationIdentity);

#[derive(Clone, Copy)]
struct Candidate<'a> {
    bytes: &'a [u8],
    claimed_pin: [u8; 32],
}

fn require_scalar_full(contract: &GkmRuntimeContract) -> Result<(), String> {
    if contract.sharing_profile() != gkm::SharingProfile::FullShares
        || contract.execution().is_some()
    {
        return Err(reject("approval requires scalar full shares"));
    }
    Ok(())
}

fn import_approved(
    approval: Option<&OperatorApproval>,
    source: &BoundSource,
    contract: &GkmRuntimeContract,
    candidate: Candidate<'_>,
) -> Result<(Publication, [u8; 32]), String> {
    let OperatorApproval(approved) = approval.ok_or_else(|| reject("missing operator approval"))?;
    require_scalar_full(contract)?;
    let actual = PublicationIdentity::new(contract, source, candidate.claimed_pin)?;
    if approved.semantic_plan != actual.semantic_plan
        || approved.lowered_plan != actual.lowered_plan
    {
        return Err(reject("approved publication plan mismatch"));
    }
    if approved.source != actual.source {
        return Err(reject("approved publication source mismatch"));
    }
    if approved.runtime_context != actual.runtime_context {
        return Err(reject("approved publication runtime mismatch"));
    }
    if actual.pin != approved.pin {
        return Err(gkm::Error::Binding.to_string());
    }
    let publication = Publication::import_wire_streamed_single_window(
        candidate.bytes,
        approved.pin,
        contract.decoder().capacity(),
    )
    .map_err(|error| error.to_string())?;
    if publication.context() != actual.source {
        return Err(reject("approved publication source mismatch"));
    }
    Ok((publication, approved.pin))
}

impl GkmTransportImport {
    fn export_offline(self) -> Result<(WireBytes, PublicationIdentity), String> {
        self.with_source(|contract, source| {
            require_scalar_full(&contract)?;
            let publication = publish_source(&contract, &source)?;
            let identity = PublicationIdentity::new(&contract, &source, publication.digest())?;
            let bytes = publication
                .export_wire()
                .map_err(|error| error.to_string())?;
            Ok((bytes, identity))
        })
    }

    fn approved_client(
        self,
        approval: Option<&OperatorApproval>,
        candidate: Candidate<'_>,
    ) -> Result<GkmTransportClient, String> {
        self.with_source(|contract, source| {
            GkmTransportClient::from_source_with_publication(
                contract,
                source,
                |contract, source| import_approved(approval, source, contract, candidate),
            )
        })
    }

    fn approved_worker(
        self,
        approval: Option<&OperatorApproval>,
        candidate: Candidate<'_>,
        role: Worker,
        start: &[u8],
    ) -> Result<GkmTransportWorker, String> {
        self.with_source(|contract, source| {
            let (publication, pin) = import_approved(approval, &source, &contract, candidate)?;
            GkmTransportWorker::from_publication(contract, source, publication, pin, role, start)
        })
    }
}

fn assert_refused(
    import: impl Fn() -> GkmTransportImport,
    approval: Option<&OperatorApproval>,
    candidate: Candidate<'_>,
    error: String,
) {
    assert_eq!(
        import().approved_client(approval, candidate).err(),
        Some(error.clone())
    );
    for role in [Worker::Zero, Worker::One] {
        // The approval error must win even over an invalid start.
        assert_eq!(
            import()
                .approved_worker(approval, candidate, role, &[])
                .err()
                .as_ref(),
            Some(&error)
        );
    }
}

struct Attempt {
    request_id: [u8; 32],
    first_reply: WireBytes,
    accepted_values: Vec<Vec<u8>>,
    start_bytes: usize,
    request_bytes: usize,
    reply_bytes: usize,
}

fn run_attempt(
    import: impl Fn() -> GkmTransportImport,
    approval: &OperatorApproval,
    candidate: Candidate<'_>,
    corrupt_final_claim: bool,
) -> Result<Attempt, String> {
    let mut client = import().approved_client(Some(approval), candidate)?;
    let request_id = client.request_id();
    let calls = client.calls.clone();
    let starts = client.starts()?;
    // A live streamed publication permits only one client owner.
    assert!(matches!(
        gkm::Client::new(
            Arc::clone(client.publication.as_ref().unwrap()),
            approval.0.pin
        ),
        Err(gkm::Error::Limit)
    ));
    let mut workers = [Worker::Zero, Worker::One]
        .into_iter()
        .zip(&starts)
        .map(|(role, start)| {
            let worker =
                import().approved_worker(Some(approval), candidate, role, start.as_bytes())?;
            assert_eq!(worker.request_id()?, request_id);
            Ok(worker)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut first_reply = None;
    let mut tentative = Vec::new();
    let mut request_bytes = 0;
    let mut reply_bytes = 0;
    for (index, step) in calls.iter().enumerate() {
        let requests = match step {
            Step::Lookup => client.lookup(TOKEN)?,
            Step::Linear(id) => {
                let (stage, spec) = client
                    .contract
                    .decoder()
                    .matrices
                    .iter()
                    .enumerate()
                    .find(|(_, spec)| stage_id(spec) == *id)
                    .unwrap();
                client.linear(stage, &1.0f32.to_le_bytes().repeat(spec.columns))?
            }
        };
        let zero = workers[0].execute(requests[0].as_bytes()).unwrap();
        let one = workers[1].execute(requests[1].as_bytes()).unwrap();
        request_bytes += requests.iter().map(WireBytes::len).sum::<usize>();
        reply_bytes += zero.len() + one.len();
        let mut bad_reply;
        let one_bytes = if corrupt_final_claim && index + 1 == calls.len() {
            assert!(matches!(step, Step::Linear(_)));
            bad_reply = one.as_bytes().to_vec();
            let body = bad_reply.len() - client.contract.decoder().vocabulary * 8;
            bad_reply[body] ^= 1; // Flip the low bit of one head ring element.
            &bad_reply
        } else {
            one.as_bytes()
        };
        tentative.push(client.accept(zero.as_bytes(), one_bytes)?);
        if index == 0 {
            first_reply = Some(zero);
        }
    }
    for worker in &mut workers {
        let receipt: serde_json::Value = serde_json::from_slice(&worker.finish()?).unwrap();
        assert_eq!(
            receipt["schema_version"],
            "pllm.gkm.sdk-worker-completion.v1"
        );
        assert_eq!(receipt["request"], json!(Digest::from_sha256(request_id)));
        assert_eq!(
            receipt["context"],
            json!(Digest::from_sha256(approval.0.runtime_context))
        );
        assert_eq!(worker.finish().unwrap_err(), reject("retired"));
        assert!(worker.request_id().is_err());
    }
    let accepted = client.finish();
    assert_eq!(client.finish().unwrap_err(), reject("retired"));
    assert!(client.starts().is_err());
    let accepted: serde_json::Value = serde_json::from_slice(&accepted?).unwrap();
    assert_eq!(accepted["schema_version"], "pllm.gkm.sdk-acceptance.v1");
    assert_eq!(
        accepted["publication"],
        json!(Digest::from_sha256(approval.0.pin))
    );
    assert_eq!(
        accepted["source"],
        json!(Digest::from_sha256(approval.0.source))
    );
    assert_eq!(
        accepted["context"],
        json!(Digest::from_sha256(approval.0.runtime_context))
    );
    assert_eq!(accepted["steps"], calls.len());
    assert_eq!(accepted["request"], json!(Digest::from_sha256(request_id)));
    Ok(Attempt {
        request_id,
        first_reply: first_reply.unwrap(),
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
    let import = || import_tensors(contract_mode(false, false, false, 2, 2), &tensors);
    let (bytes, offline_identity) = import().export_offline().unwrap();
    // The operator installs this record before any caller can submit a candidate.
    let approval = OperatorApproval(offline_identity);
    let pin = approval.0.pin;
    let candidate = Candidate {
        bytes: bytes.as_bytes(),
        claimed_pin: pin,
    };
    assert_refused(import, None, candidate, reject("missing operator approval"));

    let mut changed_tensors = mode_tensors(&contract);
    changed_tensors.get_mut(&decoder.table).unwrap()[..4].copy_from_slice(&0.25f32.to_le_bytes());
    let changed_source =
        || import_tensors(contract_mode(false, false, false, 2, 2), &changed_tensors);
    assert_refused(
        changed_source,
        Some(&approval),
        candidate,
        reject("approved publication source mismatch"),
    );
    let (wrong_source_bytes, wrong_source_identity) = changed_source().export_offline().unwrap();
    let inconsistent_approval = OperatorApproval(PublicationIdentity {
        pin: wrong_source_identity.pin,
        ..approval.0.clone()
    });
    assert_refused(
        import,
        Some(&inconsistent_approval),
        Candidate {
            bytes: wrong_source_bytes.as_bytes(),
            claimed_pin: wrong_source_identity.pin,
        },
        reject("approved publication source mismatch"),
    );
    drop(wrong_source_bytes);
    assert_refused(
        || import_tensors(contract_mode(false, false, false, 1, 2), &tensors),
        Some(&approval),
        candidate,
        reject("approved publication plan mismatch"),
    );
    assert_refused(
        || {
            import_tensors(
                contract_mode_with_tokenizer(false, false, false, 2, 2, [3; 32]),
                &tensors,
            )
        },
        Some(&approval),
        candidate,
        reject("approved publication runtime mismatch"),
    );
    for (seeded, batch) in [(true, false), (false, true)] {
        let unsupported = || mode_importer(seeded, false, batch, 2, 2);
        let error = reject("approval requires scalar full shares");
        assert_eq!(unsupported().export_offline().err().as_ref(), Some(&error));
        assert_refused(unsupported, Some(&approval), candidate, error);
    }
    for altered in [
        PublicationIdentity {
            semantic_plan: [0; 32],
            ..approval.0.clone()
        },
        PublicationIdentity {
            lowered_plan: Digest::from_sha256([0; 32]),
            ..approval.0.clone()
        },
    ] {
        assert_refused(
            import,
            Some(&OperatorApproval(altered)),
            candidate,
            reject("approved publication plan mismatch"),
        );
    }
    let altered_pin = OperatorApproval(PublicationIdentity {
        pin: [0; 32],
        ..approval.0.clone()
    });
    assert_refused(
        import,
        Some(&altered_pin),
        candidate,
        gkm::Error::Binding.to_string(),
    );

    // A second publication for the same source is valid under its own pin;
    // both its bytes and embedded pin are foreign to the operator approval.
    let (foreign_bytes, foreign_identity) = import().export_offline().unwrap();
    assert_ne!(foreign_identity.pin, pin);
    assert!(Publication::import_wire_streamed_single_window(
        foreign_bytes.as_bytes(),
        foreign_identity.pin,
        decoder.capacity()
    )
    .is_ok());
    for claimed_pin in [foreign_identity.pin, pin] {
        assert_refused(
            import,
            Some(&approval),
            Candidate {
                bytes: foreign_bytes.as_bytes(),
                claimed_pin,
            },
            gkm::Error::Binding.to_string(),
        );
    }
    drop(foreign_bytes);

    let calls = plan(&contract).unwrap();
    let first = run_attempt(import, &approval, candidate, false).unwrap();
    let second = run_attempt(import, &approval, candidate, false).unwrap();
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

    // An approved publication does not authorize a foreign context or schedule.
    for (context, schedule) in [
        (approval.0.runtime_context, &calls[..calls.len() - 1]),
        ([0; 32], calls.as_slice()),
    ] {
        let publication = Publication::import_wire_streamed_single_window(
            candidate.bytes,
            pin,
            decoder.capacity(),
        )
        .unwrap();
        let verifier = gkm::Client::new(Arc::new(publication), pin).unwrap();
        let mut window = verifier.begin_wire(context, schedule).unwrap();
        let starts = window.start_frames().unwrap();
        assert!(matches!(
            verifier.begin_wire(context, schedule),
            Err(gkm::Error::Retired)
        ));
        for (role, start) in [Worker::Zero, Worker::One].into_iter().zip(&starts) {
            assert_eq!(
                import()
                    .approved_worker(Some(&approval), candidate, role, start.as_bytes())
                    .err(),
                Some(gkm::Error::Binding.to_string())
            );
        }
    }

    assert_refused(
        import,
        Some(&approval),
        Candidate {
            bytes: &candidate.bytes[..bytes.len() - 1],
            claimed_pin: pin,
        },
        gkm::Error::Binding.to_string(),
    );
    {
        let budget = Budget::new(decoder.capacity().max_publication_wire_bytes()).unwrap();
        let _backing = budget.charge_external(bytes.len()).unwrap();
        let mut substituted = Vec::new();
        substituted.try_reserve_exact(bytes.len()).unwrap();
        assert_eq!(substituted.capacity(), bytes.len());
        substituted.extend_from_slice(bytes.as_bytes());
        *substituted.last_mut().unwrap() ^= 1; // Keep the expected pin in the header.
        assert_refused(
            import,
            Some(&approval),
            Candidate {
                bytes: &substituted,
                claimed_pin: pin,
            },
            gkm::Error::Binding.to_string(),
        );
    }

    let mut replay = import()
        .approved_client(Some(&approval), candidate)
        .unwrap();
    let starts = replay.starts().unwrap();
    let mut one_worker = import()
        .approved_worker(
            Some(&approval),
            candidate,
            Worker::One,
            starts[1].as_bytes(),
        )
        .unwrap();
    let request = replay.lookup(TOKEN).unwrap();
    let fresh = one_worker.execute(request[1].as_bytes()).unwrap();
    assert_eq!(
        replay
            .accept(first.first_reply.as_bytes(), fresh.as_bytes())
            .unwrap_err(),
        gkm::Error::Binding.to_string()
    );
    assert_eq!(replay.finish().unwrap_err(), reject("retired"));
    one_worker.abort();

    assert_eq!(
        run_attempt(import, &approval, candidate, true).err(),
        Some(gkm::Error::Verification.to_string())
    );

    println!(
        "{}",
        json!({
            "scope": "generated Qwen2, local scalar full-share claim schedule; no trained request",
            "immutable": {
                "source_f32_bytes_per_import": tensors.values().map(Vec::len).sum::<usize>(),
                "publication_bytes": bytes.len(),
                "trusted_pin_bytes": pin.len(),
                "approved_publisher_setup_count": 1,
                "owner_weight_scalar_terms": decoder.matrices.iter().map(|spec| spec.rows * spec.columns).sum::<usize>(),
                "owner_table_row_hashes": decoder.vocabulary,
            },
            "per_successful_attempt": {
                "client_source_and_publication_imports": 1,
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
