//! Generated Qwen2 claim schedule, with scalar full-share frames in one process.
//! Test-owned operator approval. Host config v1 only selects D31/D32 raw
//! inventories: `LocalStartup::parse_into` cannot provision a GKM publication
//! digest, and `ApprovedSource` conveys no publisher authority.

use super::*;
use crate::delegated_decoder::GkmTransportImport;
use pllm_garble::shared_allocation::Budget;

const TOKEN: usize = 3;

fn assert_refused(
    import: impl Fn() -> GkmTransportImport,
    identity: &[u8],
    candidate: &[u8],
    error: String,
) {
    assert_eq!(
        import().approved_client(candidate, identity).err(),
        Some(error.clone())
    );
    for role in [Worker::Zero, Worker::One] {
        // The approval error must win even over an invalid start.
        assert_eq!(
            import()
                .approved_worker(candidate, identity, role, &[])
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
    identity: &[u8; PUBLICATION_IDENTITY_BYTES],
    candidate: &[u8],
    corrupt_final_claim: bool,
) -> Result<Attempt, String> {
    let approved = PublicationIdentity::from_bytes(identity)?;
    let mut client = import().approved_client(candidate, identity)?;
    let request_id = client.request_id();
    let calls = client.calls.clone();
    let starts = client.starts()?;
    // A live streamed publication permits only one client owner.
    assert!(matches!(
        gkm::Client::new(
            Arc::clone(client.publication.as_ref().unwrap()),
            approved.pin
        ),
        Err(gkm::Error::Limit)
    ));
    let mut workers = [Worker::Zero, Worker::One]
        .into_iter()
        .zip(&starts)
        .map(|(role, start)| {
            let worker = import().approved_worker(candidate, identity, role, start.as_bytes())?;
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
            json!(Digest::from_sha256(approved.runtime_context))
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
        json!(Digest::from_sha256(approved.pin))
    );
    assert_eq!(
        accepted["source"],
        json!(Digest::from_sha256(approved.source))
    );
    assert_eq!(
        accepted["context"],
        json!(Digest::from_sha256(approved.runtime_context))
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
    let (bytes, identity) = import().export_publication().unwrap();
    // The operator installs this record before any caller can submit a candidate.
    let approved = PublicationIdentity::from_bytes(&identity).unwrap();
    let pin = approved.pin;
    let candidate = bytes.as_bytes();
    for invalid in [&[][..], &identity[..identity.len() - 1]] {
        assert_refused(
            import,
            invalid,
            candidate,
            reject("invalid local publication approval"),
        );
    }

    let mut changed_tensors = mode_tensors(&contract);
    changed_tensors.get_mut(&decoder.table).unwrap()[..4].copy_from_slice(&0.25f32.to_le_bytes());
    let changed_source =
        || import_tensors(contract_mode(false, false, false, 2, 2), &changed_tensors);
    assert_refused(
        changed_source,
        &identity,
        candidate,
        reject("approved publication source mismatch"),
    );
    let (wrong_source_bytes, wrong_source_identity) =
        changed_source().export_publication().unwrap();
    let inconsistent_approval = PublicationIdentity {
        pin: PublicationIdentity::from_bytes(&wrong_source_identity)
            .unwrap()
            .pin,
        ..approved
    };
    assert_refused(
        import,
        &inconsistent_approval.to_bytes(),
        wrong_source_bytes.as_bytes(),
        reject("approved publication source mismatch"),
    );
    drop(wrong_source_bytes);
    assert_refused(
        || import_tensors(contract_mode(false, false, false, 1, 2), &tensors),
        &identity,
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
        &identity,
        candidate,
        reject("approved publication runtime mismatch"),
    );
    for (seeded, batch) in [(true, false), (false, true)] {
        let unsupported = || mode_importer(seeded, false, batch, 2, 2);
        let error = reject("approval requires scalar full shares");
        assert_eq!(
            unsupported().export_publication().err().as_ref(),
            Some(&error)
        );
        assert_refused(unsupported, &identity, candidate, error);
    }
    for altered in [
        PublicationIdentity {
            semantic_plan: [0; 32],
            ..approved
        },
        PublicationIdentity {
            lowered_plan: [0; 32],
            ..approved
        },
    ] {
        assert_refused(
            import,
            &altered.to_bytes(),
            candidate,
            reject("approved publication plan mismatch"),
        );
    }
    let altered_pin = PublicationIdentity {
        pin: [0; 32],
        ..approved
    };
    assert_refused(
        import,
        &altered_pin.to_bytes(),
        candidate,
        gkm::Error::Binding.to_string(),
    );

    // A second publication for the same source is valid under its own pin;
    // both its bytes and embedded pin are foreign to the operator approval.
    let (foreign_bytes, foreign_identity) = import().export_publication().unwrap();
    let foreign_pin = PublicationIdentity::from_bytes(&foreign_identity)
        .unwrap()
        .pin;
    assert_ne!(foreign_pin, pin);
    assert!(Publication::import_wire_streamed_single_window(
        foreign_bytes.as_bytes(),
        foreign_pin,
        decoder.capacity()
    )
    .is_ok());
    assert_refused(
        import,
        &identity,
        foreign_bytes.as_bytes(),
        gkm::Error::Binding.to_string(),
    );
    drop(foreign_bytes);

    let calls = plan(&contract).unwrap();
    let first = run_attempt(import, &identity, candidate, false).unwrap();
    let second = run_attempt(import, &identity, candidate, false).unwrap();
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
        (approved.runtime_context, &calls[..calls.len() - 1]),
        ([0; 32], calls.as_slice()),
    ] {
        let publication =
            Publication::import_wire_streamed_single_window(candidate, pin, decoder.capacity())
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
                    .approved_worker(candidate, &identity, role, start.as_bytes())
                    .err(),
                Some(gkm::Error::Binding.to_string())
            );
        }
    }

    assert_refused(
        import,
        &identity,
        &candidate[..bytes.len() - 1],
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
            &identity,
            &substituted,
            gkm::Error::Binding.to_string(),
        );
    }

    let mut replay = import().approved_client(candidate, &identity).unwrap();
    let starts = replay.starts().unwrap();
    let mut one_worker = import()
        .approved_worker(candidate, &identity, Worker::One, starts[1].as_bytes())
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
        run_attempt(import, &identity, candidate, true).err(),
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
