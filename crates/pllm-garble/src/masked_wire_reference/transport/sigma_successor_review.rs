//! Frozen one-lane wire layout and fault expectations for source review.
//! These definitions do not issue, deliver, or import native material.

use super::*;
use std::ops::Range;

const OFFER: &[u8; 8] = b"PLLMSO01";
const IMPORTED: &[u8; 8] = b"PLLMSI01";
const SUCCESSOR: &[u8; 8] = b"PLLMSX01";
const CONTROL_BYTES: usize = 41;

const ROLE: usize = 8;
const ADMISSION: Range<usize> = 9..41;
const ISSUER_NONCE: Range<usize> = 41..73;
const CORRECTION_LENGTH: Range<usize> = 73..77;
const KEY_LENGTH: Range<usize> = 77..81;
const PAYLOAD_COMMITMENT: Range<usize> = 81..113;
const OFFER_BYTES: usize = 113;
const CORRECTION_BYTES: usize = 2 * size_of::<u64>();
const KEY_BODY_BYTES: usize = 646;
const KEY_PACKET_BYTES: usize = PACKET_HEADER + KEY_BODY_BYTES;
const PAYLOAD_BYTES: usize = CORRECTION_BYTES + KEY_PACKET_BYTES;

// Conservative, additive pre-reservations. Keep the existing pair charge
// separately on each principal until all successor owners have retired.
const NATIVE_ALLOWANCE: usize = 156_416;
const PRIVATE_SCRATCH_ALLOWANCE: usize = 4_096;
const ALLOCATOR_ALLOWANCE: usize = 64;
const DEALER_REFRESH_LEASE: usize = NATIVE_ALLOWANCE
    + 2 * KEY_PACKET_BYTES
    + KEY_BODY_BYTES
    + CORRECTION_BYTES
    + 2 * OFFER_BYTES
    + 3 * CONTROL_BYTES
    + 3 * ALLOCATOR_ALLOWANCE
    + PRIVATE_SCRATCH_ALLOWANCE;
const EVALUATOR_REFRESH_LEASE: usize = NATIVE_ALLOWANCE
    + PAYLOAD_BYTES
    + CORRECTION_BYTES // refreshed two-word input
    + OFFER_BYTES
    + 2 * CONTROL_BYTES
    + ALLOCATOR_ALLOWANCE
    + PRIVATE_SCRATCH_ALLOWANCE;
const PRIOR_ISSUANCE_SPLICE_LEASE: usize = OFFER_BYTES + PAYLOAD_BYTES + ALLOCATOR_ALLOWANCE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    WrongRole,
    CorrectionMutation,
    KeyMutation,
    NonceMutation,
    PriorIssuanceSplice,
    TruncatedSecondDelivery,
    ExpiredSecondDelivery,
    LostSecondReceipt,
}

struct Expectation {
    fault: Fault,
    // The second role spends before validating the offer or reading payload.
    spent: u8,
    entered_native_import: u8,
    staged: u8,
    accepted_receipts: u8,
    markers: u8,
}

const fn second_delivery_rejected(fault: Fault) -> Expectation {
    Expectation {
        fault,
        spent: 2,
        entered_native_import: 1,
        staged: 1,
        accepted_receipts: 1,
        markers: 0,
    }
}

const CASES: [Expectation; 9] = [
    Expectation {
        fault: Fault::None,
        spent: 2,
        entered_native_import: 2,
        staged: 2,
        accepted_receipts: 2,
        markers: 1,
    },
    second_delivery_rejected(Fault::WrongRole),
    second_delivery_rejected(Fault::CorrectionMutation),
    second_delivery_rejected(Fault::KeyMutation),
    second_delivery_rejected(Fault::NonceMutation),
    second_delivery_rejected(Fault::PriorIssuanceSplice),
    second_delivery_rejected(Fault::TruncatedSecondDelivery),
    second_delivery_rejected(Fault::ExpiredSecondDelivery),
    Expectation {
        fault: Fault::LostSecondReceipt,
        spent: 2,
        entered_native_import: 2,
        staged: 2,
        accepted_receipts: 1,
        markers: 0,
    },
];

#[test]
fn generated_sigma_native_successor_review_constants() {
    assert_eq!(OFFER.len(), ROLE);
    assert_ne!(OFFER, IMPORTED);
    assert_ne!(OFFER, SUCCESSOR);
    assert_ne!(IMPORTED, SUCCESSOR);
    let mut offset = ROLE + 1;
    for field in [
        ADMISSION,
        ISSUER_NONCE,
        CORRECTION_LENGTH,
        KEY_LENGTH,
        PAYLOAD_COMMITMENT,
    ] {
        assert_eq!(offset, field.start);
        offset = field.end;
    }
    assert_eq!(offset, OFFER_BYTES);
    let resources = resources_with_layout(1, Layout::Unfused).unwrap();
    assert_eq!(resources.party_key_bits, 5162);
    assert_eq!(resources.party_key_bytes, KEY_BODY_BYTES);
    assert_eq!(
        resources.combined_allocation_estimate_bytes,
        NATIVE_ALLOWANCE
    );
    assert_eq!(
        material_packet_bytes(1, Layout::Unfused, MaterialEncoding::Full).unwrap(),
        [KEY_PACKET_BYTES; 2],
    );
    assert_eq!(DEALER_REFRESH_LEASE, 163_159);
    assert_eq!(EVALUATOR_REFRESH_LEASE, 161_525);
    assert_eq!(PRIOR_ISSUANCE_SPLICE_LEASE, 915);
    assert_eq!(DEALER_REFRESH_LEASE + PRIOR_ISSUANCE_SPLICE_LEASE, 164_074);
    for expected in CASES {
        assert!(expected.accepted_receipts <= expected.staged);
        assert!(expected.staged <= expected.entered_native_import);
        assert!(expected.entered_native_import <= expected.spent);
        assert_eq!(expected.spent, 2);
        assert_eq!(expected.markers, u8::from(expected.fault == Fault::None));
        assert_eq!(expected.markers, u8::from(expected.accepted_receipts == 2));
    }
}
