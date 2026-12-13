use super::*;
use crate::shared_coefficient_carry::{
    issue_generated_coefficient_carry,
    tests::{exact_oracle, local_words, CONTEXT},
    CoefficientCarryRole::{Client, Provider},
};
use sha2::{Digest, Sha256};
use std::sync::atomic::Ordering;

const LIMIT: usize = 4 << 20;

fn one(role: CoefficientCarryRole, budget: &Budget) -> ([u8; 32], VerifiedRolePacket<'_>) {
    let ([client, provider], _) = issue_generated_coefficient_carry(CONTEXT).unwrap();
    let material = match role {
        Client => client,
        Provider => provider,
    };
    export(material, role, CONTEXT, budget).unwrap()
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 32;
    let check = Sha256::digest(&bytes[..end]);
    bytes[end..].copy_from_slice(&check);
}

fn decode_fixture(
    bytes: &[u8],
    id: [u8; 32],
    role: CoefficientCarryRole,
    schedule: PublicSchedule,
    budget: &Budget,
) -> Result<(), Error> {
    let packet = MaterialPacket::from_bytes(bytes, budget).map_err(allocation)?;
    let resources = quote(&schedule)?;
    let stage = RestoreStage {
        packet,
        lease: budget
            .reserve(resources.allocation_bytes)
            .map_err(allocation)?,
    };
    decode(
        &stage.packet,
        schedule,
        resources,
        role,
        CONTEXT,
        id,
        budget,
    )
    .map(drop)
}

#[test]
fn generated_role_packets_restore_both_roles_after_issuer_drop() {
    let budget = Budget::new(LIMIT).unwrap();
    for (provider_phase, client_phase) in [
        (0, 0),
        (4_722_344_527_977_019_809_792, 1_267_804_416_154_685_797_944),
        (900_000_000_000_000_000_000, 4_000_000_000_000_000_000_000),
    ] {
        let (id, client, provider, resources) = {
            let issuer = Budget::new(LIMIT).unwrap();
            let ([client, provider], resources) =
                issue_generated_coefficient_carry(CONTEXT).unwrap();
            let (id, client) = export(client, Client, CONTEXT, &issuer).unwrap();
            let (provider_id, provider) = export(provider, Provider, CONTEXT, &issuer).unwrap();
            assert_eq!(id, provider_id);
            assert_eq!(client.packet.body_len(), 28_537);
            assert_eq!(provider.packet.body_len(), 10_088);
            assert_eq!(client.packet.as_bytes().len(), 28_657);
            assert_eq!(provider.packet.as_bytes().len(), 10_208);
            let client = client.into_budget(&budget).unwrap();
            let provider = provider.into_budget(&budget).unwrap();
            assert_eq!(issuer.used_bytes(), 0);
            (id, client, provider, resources)
        };
        let mut client = client.restore(Client, CONTEXT, id, &budget).unwrap();
        let mut provider = provider.restore(Provider, CONTEXT, id, &budget).unwrap();
        assert_eq!(budget.used_bytes(), 2 * resources.allocation_bytes);
        let client_input = local_words(client_phase, Client);
        let provider_input = local_words(provider_phase, Provider);
        let client_open = client.start(&client_input).unwrap();
        let provider_open = provider.start(&provider_input).unwrap();
        assert_eq!([provider_open.len(), client_open.len()], [78, 183]);
        assert_eq!(&client_open[40..72], &id);
        assert_eq!(&provider_open[40..72], &id);
        let Progress::Open(client_reply) = client.advance(&provider_open).unwrap() else {
            panic!("client did not send a phase-one frame");
        };
        let Progress::Open(provider_reply) = provider.advance(&client_open).unwrap() else {
            panic!("provider did not send a phase-one frame");
        };
        assert_eq!([provider_reply.len(), client_reply.len()], [5118, 78]);
        let Progress::Complete(client_share) = client.advance(&provider_reply).unwrap() else {
            panic!("client did not finish");
        };
        let Progress::Complete(provider_share) = provider.advance(&client_reply).unwrap() else {
            panic!("provider did not finish");
        };
        assert_eq!(
            client_share[0].wrapping_add(provider_share[0]) as i64,
            exact_oracle(provider_phase, client_phase),
        );
        assert!(matches!(client.start(&client_input), Err(Error::Consumed)));
        assert!(matches!(
            provider.advance(&client_reply),
            Err(Error::Consumed)
        ));
        drop((client, provider));
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn generated_role_packet_refuses_role_id_context_and_isolated_and_ordinal() {
    let budget = Budget::new(LIMIT).unwrap();
    let (id, client) = one(Client, &budget);
    let other_context = Context {
        first_tensor_index: CONTEXT.first_tensor_index + 1,
        ..CONTEXT
    };
    let original = record_generated_coefficient_carry().unwrap();
    let mut changed = record_generated_coefficient_carry().unwrap();
    changed.change_first_and_ordinal();
    assert_eq!(quote(&original).unwrap(), quote(&changed).unwrap());
    assert_ne!(original.digest(), changed.digest());
    assert!(matches!(
        decode_fixture(client.packet.as_bytes(), id, Client, changed, &budget),
        Err(Error::Context)
    ));
    assert!(matches!(
        client.restore(Provider, CONTEXT, id, &budget),
        Err(Error::Context)
    ));
    let (id, client) = one(Client, &budget);
    assert!(matches!(
        client.restore(Client, other_context, id, &budget),
        Err(Error::Context)
    ));
    let (mut id, client) = one(Client, &budget);
    id[0] ^= 1;
    assert!(matches!(
        client.restore(Client, CONTEXT, id, &budget),
        Err(Error::Context)
    ));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn generated_role_packet_authenticated_order_is_stronger_than_structure() {
    let budget = Budget::new(LIMIT).unwrap();
    let (id, provider) = one(Provider, &budget);
    let exact_issuer_bytes = provider.packet.as_bytes();
    assert_eq!(provider.verify_exact_bytes(exact_issuer_bytes), Ok(()));
    let start = material_wire::HEADER;
    for duplicate in [false, true] {
        let mut bytes = Zeroizing::new(exact_issuer_bytes.to_vec());
        let (first, second) = bytes[start..start + 64].split_at_mut(32);
        if duplicate {
            second.copy_from_slice(first);
        } else {
            first.swap_with_slice(second);
        }
        checksum(&mut bytes);
        // Ordered label pairs still share the original delta. Structural
        // parsing alone cannot authenticate their positions. Only the immutable
        // issuer-owned original has a capability; no candidate gets one.
        assert_eq!(provider.verify_exact_bytes(&bytes), Err(Error::Context));
        assert!(decode_fixture(
            &bytes,
            id,
            Provider,
            record_generated_coefficient_carry().unwrap(),
            &budget
        )
        .is_ok());
    }
    let mut restored = provider.restore(Provider, CONTEXT, id, &budget).unwrap();
    restored.cancel();
    assert!(matches!(restored.start(&[0; 3]), Err(Error::Consumed)));
}

#[test]
fn generated_role_packet_failed_rehome_and_export_refund() {
    let source = Budget::new(LIMIT).unwrap();
    let destination = Budget::new(1024).unwrap();
    let (_, verified) = one(Client, &source);
    assert!(matches!(
        verified.into_budget(&destination),
        Err(Error::Resource)
    ));
    assert_eq!(source.used_bytes(), 0);
    assert_eq!(destination.used_bytes(), 0);

    let ([client, provider], _) = issue_generated_coefficient_carry(CONTEXT).unwrap();
    assert!(matches!(
        export(client, Provider, CONTEXT, &source),
        Err(Error::Context)
    ));
    source.fail_after.store(0, Ordering::SeqCst);
    assert!(matches!(
        export(provider, Provider, CONTEXT, &source),
        Err(Error::Resource)
    ));
    assert_eq!(source.used_bytes(), 0);
}

#[test]
fn generated_role_packet_structural_checks_have_exact_lengths_and_canonical_fields() {
    let budget = Budget::new(LIMIT).unwrap();
    for role in [Provider, Client] {
        let (id, verified) = one(role, &budget);
        let original = verified.packet.as_bytes();
        let refuse = |bytes: &[u8]| {
            assert!(matches!(
                decode_fixture(
                    bytes,
                    id,
                    role,
                    record_generated_coefficient_carry().unwrap(),
                    &budget
                ),
                Err(Error::Context)
            ));
        };
        for offset in [0, 8, 9, 10, 16, 48, 80] {
            let mut bytes = Zeroizing::new(original.to_vec());
            bytes[offset] ^= 1;
            checksum(&mut bytes);
            refuse(&bytes);
        }
        let mut bytes = Zeroizing::new(original.to_vec());
        match role {
            Provider => bytes[material_wire::HEADER + 32 + 16] ^= 1, // second pair's delta
            Client => bytes[material_wire::HEADER + 17] = 2,         // second OT choice
        }
        checksum(&mut bytes);
        refuse(&bytes);
        let mut bytes = Zeroizing::new(original.to_vec());
        bytes.pop();
        checksum(&mut bytes);
        refuse(&bytes);
        let mut bytes = Zeroizing::new(Vec::with_capacity(original.len() + 1));
        bytes.extend_from_slice(original);
        bytes.push(0);
        checksum(&mut bytes);
        refuse(&bytes);
        let mut bytes = Zeroizing::new(original.to_vec());
        *bytes.last_mut().unwrap() ^= 1;
        refuse(&bytes);
    }
}

#[test]
fn generated_role_packet_partial_restore_erases_before_refund() {
    let destination = Budget::new(LIMIT).unwrap();
    // Later allocations fail after secret-bearing label pairs or evaluator
    // commitments/tables have already been decoded under the runtime lease.
    for (role, fail_after) in [(Provider, 1), (Client, 4)] {
        let source = Budget::new(LIMIT).unwrap();
        let (id, verified) = one(role, &source);
        destination.fail_after.store(fail_after, Ordering::SeqCst);
        assert!(matches!(
            verified.restore(role, CONTEXT, id, &destination),
            Err(Error::Resource)
        ));
        assert_eq!(source.used_bytes(), 0);
        assert_eq!(destination.used_bytes(), 0);

        // Observe shared backing erasure with both covers still charged in
        // the same staging state reached by a failed decode.
        let (id, verified) = one(role, &source);
        let source_charge = source.used_bytes();
        let VerifiedRolePacket { packet, _cover, .. } = verified;
        let schedule = record_generated_coefficient_carry().unwrap();
        let resources = quote(&schedule).unwrap();
        let mut stage = RestoreStage {
            packet,
            lease: destination.reserve(resources.allocation_bytes).unwrap(),
        };
        destination.fail_after.store(fail_after, Ordering::SeqCst);
        assert!(matches!(
            decode(
                &stage.packet,
                schedule,
                resources,
                role,
                CONTEXT,
                id,
                &destination
            ),
            Err(Error::Resource)
        ));
        stage.packet.test_erase_before_refund();
        assert!(stage.packet.as_bytes().is_empty());
        assert_eq!(source.used_bytes(), source_charge);
        assert_eq!(destination.used_bytes(), stage.lease.bytes);
        drop(stage);
        drop(_cover);
        assert_eq!(source.used_bytes(), 0);
        assert_eq!(destination.used_bytes(), 0);
    }
}
