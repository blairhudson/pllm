use super::super::super::{export, Progress, RestoredRole, VerifiedRolePacket};
use super::*;
use crate::shared_coefficient_carry::{
    issue_generated_coefficient_carry,
    tests::{exact_oracle, local_words, CONTEXT},
    CoefficientCarryRole,
    CoefficientCarryRole::{Client, Provider},
};
use std::cell::Cell;
use std::io::{self, ErrorKind};
use zeroize::Zeroize;

const LIMIT: usize = 4 << 20;
const NOW: u64 = 100;
const DEADLINE: u64 = 200;
const TAG: [u8; TAG_BYTES] = [0x42; TAG_BYTES];

fn lane() -> LaneContext {
    LaneContext::new(CONTEXT, [4; 32], [5; 32]).unwrap()
}

fn expected(role: CoefficientCarryRole, id: [u8; 32]) -> ExpectedRole {
    ExpectedRole {
        role,
        issuer: [6; 32],
        recipient: [7 + role.circuit_id(); 32],
        issuance: id,
        nonce: [9 + role.circuit_id(); 12],
        expires_at_ns: DEADLINE,
    }
}

fn fixture_frame(issuer: &VerifiedRolePacket<'_>) -> Zeroizing<Vec<u8>> {
    let mut frame = Zeroizing::new(Vec::with_capacity(
        issuer.packet.as_bytes().len() + TAG_BYTES,
    ));
    frame.extend_from_slice(issuer.packet.as_bytes());
    frame.extend_from_slice(&TAG);
    frame
}

// Existing local custody is the only import authorization here. This oracle
// compares exact bytes and pins, then restores the original move-only owner.
// The marker is not an AEAD tag and candidate bytes never become importable.
fn restore_local_fixture<'b>(
    sealed: SealedDelivery<'_>,
    issuer: VerifiedRolePacket<'_>,
    expected: ExpectedRole,
    budget: &'b Budget,
) -> Result<RestoredRole<'b>, Error> {
    let lane = lane();
    let schedule = record_generated_coefficient_carry()?;
    if sealed.pin.aad != expected.associated_data(&lane, &schedule, NOW)? || *sealed.tag != TAG {
        return Err(Error::Context);
    }
    issuer.verify_exact_bytes(sealed.ciphertext.as_bytes())?;
    drop(sealed);
    issuer.restore(expected.role, lane.0, expected.issuance, budget)
}

#[test]
fn one_attempt_for_each_role_and_joint_fixture_release_only_on_dual_completion() {
    let budget = Budget::new(LIMIT).unwrap();
    let issuer = Budget::new(LIMIT).unwrap();
    let import = |packet, expected| {
        let frame = fixture_frame(&packet);
        let mut slot = DeliverySlot::new(expected, &lane(), NOW).unwrap();
        let sealed = slot
            .receive(&mut frame.as_slice(), &budget, || NOW)
            .unwrap();
        let restored = restore_local_fixture(sealed, packet, expected, &budget).unwrap();
        let mut replay = frame.as_slice();
        assert!(matches!(
            slot.receive(&mut replay, &budget, || NOW),
            Err(Error::Consumed)
        ));
        assert_eq!(replay.len(), frame.len());
        restored
    };
    let client_phase = 1_267_804_416_154_685_797_944;
    let provider_phase = 4_722_344_527_977_019_809_792;
    for late_fault in [false, true] {
        let ([client, provider], _) = issue_generated_coefficient_carry(lane().0).unwrap();
        let (id, client) = export(client, Client, lane().0, &issuer).unwrap();
        let (provider_id, provider) = export(provider, Provider, lane().0, &issuer).unwrap();
        assert_eq!(id, provider_id);
        let mut client = import(client, expected(Client, id));
        let mut provider = import(provider, expected(Provider, id));
        assert_eq!(issuer.used_bytes(), 0);
        let client_open = client.start(&local_words(client_phase, Client)).unwrap();
        let provider_open = provider
            .start(&local_words(provider_phase, Provider))
            .unwrap();
        let Progress::Open(client_reply) = client.advance(&provider_open).unwrap() else {
            panic!("client did not send phase-one frame");
        };
        let Progress::Open(mut provider_reply) = provider.advance(&client_open).unwrap() else {
            panic!("provider did not send phase-one frame");
        };
        let Progress::Complete(provider_share) = provider.advance(&client_reply).unwrap() else {
            panic!("provider did not finish");
        };
        if late_fault {
            provider_reply[0] ^= 1;
        }
        // Only the test oracle can observe joint output. Provider completion
        // alone never reaches it, including after a final client frame fault.
        let joint = match client.advance(&provider_reply) {
            Ok(Progress::Complete(client_share)) => {
                Some(provider_share[0].wrapping_add(client_share[0]) as i64)
            }
            Err(Error::Context) => None,
            _ => panic!("unexpected client terminal state"),
        };
        assert_eq!(
            joint,
            (!late_fault).then(|| exact_oracle(provider_phase, client_phase))
        );
        assert!(matches!(
            client.advance(&provider_reply),
            Err(Error::Consumed)
        ));
        drop(provider_share);
        drop((client, provider));
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn truncated_trailing_expired_and_cancelled_attempts_retire_without_release() {
    let budget = Budget::new(LIMIT).unwrap();
    let pin = expected(Provider, [8; 32]);
    let mut frame = vec![0; 10_225];
    for len in [0, 10_207, 10_208, 10_223, 10_225] {
        let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
        assert!(matches!(
            slot.receive(&mut &frame[..len], &budget, || NOW),
            Err(Error::Context)
        ));
        assert_eq!(budget.used_bytes(), 0);
        assert!(matches!(
            slot.receive(&mut &frame[..10_224], &budget, || NOW),
            Err(Error::Consumed)
        ));
    }
    frame.pop();
    let tick = Cell::new(NOW);
    let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
    assert!(matches!(
        slot.receive(&mut frame.as_slice(), &budget, || tick.replace(DEADLINE)),
        Err(Error::Context)
    ));
    assert_eq!(budget.used_bytes(), 0);
    assert!(matches!(
        slot.receive(&mut frame.as_slice(), &budget, || NOW),
        Err(Error::Consumed)
    ));

    let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
    slot.cancel();
    let mut unread = frame.as_slice();
    assert!(matches!(
        slot.receive(&mut unread, &budget, || NOW),
        Err(Error::Consumed)
    ));
    assert_eq!(unread.len(), frame.len());
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn wrong_pins_or_changed_bytes_never_restore_and_cannot_retry() {
    let issuer = Budget::new(LIMIT).unwrap();
    let budget = Budget::new(LIMIT).unwrap();
    for fault in 0..5 {
        let ([_, provider], _) = issue_generated_coefficient_carry(lane().0).unwrap();
        let (id, provider) = export(provider, Provider, lane().0, &issuer).unwrap();
        let pin = expected(Provider, id);
        let mut wrong = pin;
        let mut frame = fixture_frame(&provider);
        match fault {
            0 => wrong.recipient[0] ^= 1,
            1 => wrong.issuance[0] ^= 1,
            2 => wrong.role = Client,
            3 => frame[80] ^= 1,
            4 => *frame.last_mut().unwrap() ^= 1,
            _ => unreachable!(),
        }
        let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
        let sealed = slot
            .receive(&mut frame.as_slice(), &budget, || NOW)
            .unwrap();
        assert!(matches!(
            restore_local_fixture(sealed, provider, wrong, &budget),
            Err(Error::Context)
        ));
        assert_eq!(issuer.used_bytes(), 0);
        assert_eq!(budget.used_bytes(), 0);
        assert!(matches!(
            slot.receive(&mut frame.as_slice(), &budget, || NOW),
            Err(Error::Consumed)
        ));
    }
}

#[test]
fn receive_allocation_refusal_burns_slot_before_read_and_refunds() {
    let budget = Budget::new(std::mem::size_of::<SealedDelivery<'_>>()).unwrap();
    let mut slot = DeliverySlot::new(expected(Provider, [8; 32]), &lane(), NOW).unwrap();
    let mut unread: &[u8] = &[0xff];
    assert!(matches!(
        slot.receive(&mut unread, &budget, || NOW),
        Err(Error::Resource)
    ));
    assert_eq!(unread, &[0xff]);
    assert_eq!(budget.used_bytes(), 0);
    assert!(matches!(
        slot.receive(&mut unread, &budget, || NOW),
        Err(Error::Consumed)
    ));
}

struct Chunks<'a> {
    remaining: &'a [u8],
    calls: usize,
    fail: Option<(usize, ErrorKind)>,
}

impl Read for Chunks<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if let Some((at, kind)) = self.fail {
            if self.calls == at {
                return Err(kind.into());
            }
        }
        let count = 32.min(out.len()).min(self.remaining.len());
        out[..count].copy_from_slice(&self.remaining[..count]);
        self.remaining = &self.remaining[count..];
        Ok(count)
    }
}

#[test]
fn finite_chunks_require_eof_and_read_errors_are_terminal_without_retry() {
    const PACKET: usize = 10_208;
    const EOF_CALL: usize = PACKET / 32 + 2; // body chunks, tag, then EOF
    let pin = expected(Provider, [8; 32]);
    let budget = Budget::new(LIMIT).unwrap();
    let mut frame = vec![0xa5; PACKET];
    frame.extend_from_slice(&TAG);
    for (fail, calls) in [
        (None, EOF_CALL),
        (Some((2, ErrorKind::Interrupted)), 2),
        (Some((3, ErrorKind::BrokenPipe)), 3),
        (Some((EOF_CALL, ErrorKind::WouldBlock)), EOF_CALL),
    ] {
        let mut reader = Chunks {
            remaining: &frame,
            calls: 0,
            fail,
        };
        let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
        let result = slot.receive(&mut reader, &budget, || NOW);
        if fail.is_none() {
            let sealed = result.unwrap();
            assert_eq!(sealed.ciphertext.as_bytes(), &frame[..PACKET]);
            assert_eq!(*sealed.tag, TAG);
        } else {
            assert!(matches!(result, Err(Error::Context)));
        }
        assert_eq!(reader.calls, calls);
        assert!(matches!(
            slot.receive(&mut reader, &budget, || NOW),
            Err(Error::Consumed)
        ));
        assert_eq!(reader.calls, calls);
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn expired_slot_refuses_before_read_or_allocation() {
    let budget = Budget::new(LIMIT).unwrap();
    let mut slot = DeliverySlot::new(expected(Provider, [8; 32]), &lane(), NOW).unwrap();
    let mut unread = &[0xff][..];
    assert!(matches!(
        slot.receive(&mut unread, &budget, || DEADLINE),
        Err(Error::Context)
    ));
    assert_eq!(unread, &[0xff]);
    assert_eq!(budget.admitted_peak_bytes(), 0);
    assert!(matches!(
        slot.receive(&mut unread, &budget, || NOW),
        Err(Error::Consumed)
    ));
}

#[test]
fn exact_allocation_boundary_keeps_erased_storage_charged_until_retired() {
    const PACKET: usize = 10_208;
    let total = PACKET + std::mem::size_of::<SealedDelivery<'_>>();
    let pin = expected(Provider, [8; 32]);
    let frame = vec![0xa5; PACKET + TAG_BYTES];
    for limit in [total - 1, total] {
        let budget = Budget::new(limit).unwrap();
        let mut slot = DeliverySlot::new(pin, &lane(), NOW).unwrap();
        let mut input = frame.as_slice();
        let result = slot.receive(&mut input, &budget, || NOW);
        if limit == total {
            let mut sealed = result.unwrap();
            assert_eq!(budget.used_bytes(), total);
            assert!(input.is_empty());
            // Exercise the actual zeroizers while both owners remain charged.
            sealed.ciphertext.test_erase_before_refund();
            sealed.tag.zeroize();
            assert!(sealed.ciphertext.as_bytes().is_empty());
            assert_eq!(*sealed.tag, [0; TAG_BYTES]);
            assert_eq!(budget.used_bytes(), total);
            drop(sealed);
        } else {
            assert!(matches!(result, Err(Error::Resource)));
            assert_eq!(input.len(), frame.len());
        }
        assert_eq!(budget.used_bytes(), 0);
    }
}
