use super::*;
use crate::shared_coefficient_carry::{
    record_generated_coefficient_carry,
    CoefficientCarryRole::{Client, Provider},
};

const CONTEXT: Context = Context {
    plan: [1; 32],
    session: [2; 32],
    operation: [3; 32],
    first_tensor_index: 19,
};
const BFV: [u8; 32] = [4; 32];
const LAYOUT: [u8; 32] = [5; 32];
const NOW: u64 = 100;
const EXPECTED: ExpectedRole = ExpectedRole {
    role: Client,
    issuer: [6; 32],
    recipient: [7; 32],
    issuance: [8; 32],
    nonce: [9; 12],
    expires_at_ns: 200,
};

#[test]
fn canonical_metadata_uses_fixed_order_and_exact_role_lengths() {
    let schedule = record_generated_coefficient_carry().unwrap();
    let lane = LaneContext::new(CONTEXT, BFV, LAYOUT).unwrap();
    let expected_operation: [u8; 32] = Sha256::digest(
        [
            b"pllm.bumblebee.native_carry_operation.v1\0".as_slice(),
            &[3; 32],
            &[4; 32],
            &[5; 32],
        ]
        .concat(),
    )
    .into();
    assert_eq!(lane.0.operation, expected_operation);
    for (role, tag, len) in [(Client, 1, 28_657u32), (Provider, 0, 10_208)] {
        let metadata = ExpectedRole { role, ..EXPECTED };
        let aad = metadata.associated_data(&lane, &schedule, NOW).unwrap();
        let expected = [
            b"pllm.bumblebee.native_role_packet.v1\0".as_slice(),
            &[tag],
            &[6; 32],
            &[7; 32],
            &binding(lane.0, &schedule),
            &[8; 32],
            &[9; 12],
            &200u64.to_le_bytes(),
            &len.to_le_bytes(),
        ]
        .concat();
        assert_eq!(aad.as_slice(), expected);
    }
}

#[test]
fn admission_binds_role_endpoints_issuance_nonce_and_deadline() {
    let schedule = record_generated_coefficient_carry().unwrap();
    let lane = LaneContext::new(CONTEXT, BFV, LAYOUT).unwrap();
    let encode = |metadata: ExpectedRole| metadata.associated_data(&lane, &schedule, NOW).unwrap();
    let expected = encode(EXPECTED);
    for metadata in [
        ExpectedRole {
            role: Provider,
            ..EXPECTED
        },
        ExpectedRole {
            issuer: [10; 32],
            ..EXPECTED
        },
        ExpectedRole {
            recipient: [10; 32],
            ..EXPECTED
        },
        ExpectedRole {
            issuance: [10; 32],
            ..EXPECTED
        },
        ExpectedRole {
            nonce: [10; 12],
            ..EXPECTED
        },
        ExpectedRole {
            expires_at_ns: 201,
            ..EXPECTED
        },
    ] {
        assert_ne!(encode(metadata), expected);
    }
}

#[test]
fn admission_binds_bfv_layout_order_plan_session_operation_and_schedule() {
    let schedule = record_generated_coefficient_carry().unwrap();
    let lane = LaneContext::new(CONTEXT, BFV, LAYOUT).unwrap();
    let encode = |context, bfv, layout| {
        let lane = LaneContext::new(context, bfv, layout).unwrap();
        EXPECTED.associated_data(&lane, &schedule, NOW).unwrap()
    };
    let expected = encode(CONTEXT, BFV, LAYOUT);
    for context in [
        Context {
            plan: [11; 32],
            ..CONTEXT
        },
        Context {
            session: [11; 32],
            ..CONTEXT
        },
        Context {
            operation: [11; 32],
            ..CONTEXT
        },
        Context {
            first_tensor_index: 20,
            ..CONTEXT
        },
    ] {
        assert_ne!(encode(context, BFV, LAYOUT), expected);
    }
    assert_ne!(encode(CONTEXT, [11; 32], LAYOUT), expected);
    // Stand-ins for independently committed layout orders with the same shape.
    let forward = Sha256::digest([0, 19, 0, 20]).into();
    let reversed = Sha256::digest([0, 20, 0, 19]).into();
    assert_ne!(
        encode(CONTEXT, BFV, forward),
        encode(CONTEXT, BFV, reversed)
    );

    let mut reordered = record_generated_coefficient_carry().unwrap();
    reordered.change_first_and_ordinal();
    assert_eq!(quote(&schedule).unwrap(), quote(&reordered).unwrap());
    assert_ne!(
        EXPECTED.associated_data(&lane, &reordered, NOW).unwrap(),
        expected
    );
}

#[test]
fn refuses_unbound_metadata_invalid_ordinals_and_expiry_edges() {
    let schedule = record_generated_coefficient_carry().unwrap();
    let lane = LaneContext::new(CONTEXT, BFV, LAYOUT).unwrap();
    for (ordinal, bfv, layout) in [
        (LANES, BFV, LAYOUT),
        (u64::MAX, BFV, LAYOUT),
        (19, [0; 32], LAYOUT),
        (19, BFV, [0; 32]),
    ] {
        let context = Context {
            first_tensor_index: ordinal,
            ..CONTEXT
        };
        assert!(matches!(
            LaneContext::new(context, bfv, layout),
            Err(Error::Context)
        ));
    }
    for context in [
        Context {
            plan: [0; 32],
            ..CONTEXT
        },
        Context {
            session: [0; 32],
            ..CONTEXT
        },
        Context {
            operation: [0; 32],
            ..CONTEXT
        },
    ] {
        assert!(matches!(
            LaneContext::new(context, BFV, LAYOUT),
            Err(Error::Context)
        ));
    }
    for metadata in [
        ExpectedRole {
            issuer: [0; 32],
            ..EXPECTED
        },
        ExpectedRole {
            recipient: [0; 32],
            ..EXPECTED
        },
        ExpectedRole {
            issuance: [0; 32],
            ..EXPECTED
        },
        ExpectedRole {
            recipient: EXPECTED.issuer,
            ..EXPECTED
        },
    ] {
        assert_eq!(
            metadata.associated_data(&lane, &schedule, NOW),
            Err(Error::Context)
        );
    }
    assert!(EXPECTED.check_live(199).is_ok());
    assert_eq!(EXPECTED.check_live(200), Err(Error::Context));
    assert_eq!(EXPECTED.check_live(201), Err(Error::Context));
    let horizon = ExpectedRole {
        expires_at_ns: NOW + MAX_LIFETIME_NS,
        ..EXPECTED
    };
    assert!(horizon.check_live(NOW).is_ok());
    assert_eq!(horizon.check_live(NOW - 1), Err(Error::Context));
}
