use super::super::tests::{expected, fixture_keys, lane, DEADLINE, LIMIT, NOW};
use super::super::{LaneContext, SealedDelivery};
use super::*;
use crate::shared_circuit::generated_role_packet::export;
use crate::shared_coefficient_carry::{issue_generated_coefficient_carry, CoefficientCarryRole::*};
use std::cell::Cell;

fn hex<const N: usize>(value: &str) -> [u8; N] {
    let mut bytes = [0; N];
    let mut digits = value.bytes().filter(|byte| !byte.is_ascii_whitespace());
    for byte in &mut bytes {
        let high = char::from(digits.next().unwrap()).to_digit(16).unwrap();
        let low = char::from(digits.next().unwrap()).to_digit(16).unwrap();
        *byte = (high * 16 + low) as u8;
    }
    assert_eq!(digits.next(), None);
    bytes
}

#[test]
fn rfc_8439_section_2_8_2_detached_known_answer() {
    let key: [u8; 32] = hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
    let nonce: [u8; 12] = hex("070000004041424344454647");
    let aad: [u8; 12] = hex("50515253c0c1c2c3c4c5c6c7");
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let ciphertext: [u8; 114] = hex("d31a8d34648e60db7b86afbc53ef7ec2
         a4aded51296e08fea9e2b5a736ee62d6
         3dbea45e8ca9671282fafb69da92728b
         1a71de0a9e060b2905d6a5b67ecd3b36
         92ddbd7f2d778b8c9803aee328091b58
         fab324e4fad675945585808b4831d7bc
         3ff4def08e4b7a9de576d26586cec64b
         6116");
    let want_tag: [u8; TAG_BYTES] = hex("1ae10b594f09e26a7e902ecbd0600691");
    let cipher = ChaCha20Poly1305::new((&key).into());
    let mut bytes = *plaintext;
    let tag = cipher
        .encrypt_in_place_detached((&nonce).into(), &aad, &mut bytes)
        .unwrap();
    assert_eq!(bytes, ciphertext);
    assert_eq!(&tag[..], &want_tag);
    cipher
        .decrypt_in_place_detached((&nonce).into(), &aad, &mut bytes, (&want_tag).into())
        .unwrap();
    assert_eq!(&bytes, plaintext);
}

#[derive(Debug)]
enum Fault {
    Key,
    Issuer,
    Recipient,
    Issuance,
    Role,
    Lane,
    Nonce,
    Deadline,
    Ciphertext,
    Tag,
}

#[test]
fn wrong_keys_pins_and_changed_bytes_retire_before_bounded_restore() {
    let issuer = Budget::new(LIMIT).unwrap();
    for fault in [
        Fault::Key,
        Fault::Issuer,
        Fault::Recipient,
        Fault::Issuance,
        Fault::Role,
        Fault::Lane,
        Fault::Nonce,
        Fault::Deadline,
        Fault::Ciphertext,
        Fault::Tag,
    ] {
        let budget = Budget::new(LIMIT).unwrap();
        let ([_, provider], _) = issue_generated_coefficient_carry(lane().0).unwrap();
        let (id, provider) = export(provider, Provider, lane().0, &issuer).unwrap();
        let storage = provider.packet.as_bytes().as_ptr();
        let mut expected = expected(Provider, id);
        let pin = DeliveryPin::new(expected, &lane(), NOW).unwrap();
        let [sender, mut receiver] = fixture_keys();
        let charged = issuer.used_bytes();
        let mut sealed = seal(provider, pin, sender, || NOW).unwrap();
        assert_eq!(storage, sealed.ciphertext.as_bytes().as_ptr());
        assert_eq!(issuer.used_bytes(), charged);
        let mut receiver_lane = lane();
        match fault {
            Fault::Key => {
                let [_, wrong_key] = fixture_keys();
                receiver = wrong_key;
            }
            Fault::Issuer => expected.issuer[0] ^= 0x80,
            Fault::Recipient => expected.recipient[0] ^= 0x80,
            Fault::Issuance => expected.issuance[0] ^= 1,
            Fault::Role => expected.role = Client,
            Fault::Lane => {
                receiver_lane = LaneContext::new(receiver_lane.0, [8; 32], [5; 32]).unwrap()
            }
            Fault::Nonce => expected.nonce[0] ^= 1,
            Fault::Deadline => expected.expires_at_ns += 1,
            Fault::Ciphertext => sealed.ciphertext.as_bytes_mut()[80] ^= 1,
            Fault::Tag => sealed.tag[0] ^= 1,
        }
        let mut slot = DeliverySlot::new(expected, &receiver_lane, NOW).unwrap();
        let framing_bytes =
            slot.pin.as_ref().unwrap().packet_bytes + std::mem::size_of::<SealedDelivery<'_>>();
        assert!(
            matches!(
                slot.open(&mut sealed.reader(), receiver, &budget, || NOW),
                Err(Error::Context)
            ),
            "{fault:?}"
        );
        assert_eq!(budget.admitted_peak_bytes(), framing_bytes, "{fault:?}");
        assert_eq!(budget.used_bytes(), 0);
        let mut unread = sealed.reader();
        let [_, new_key] = fixture_keys();
        assert!(matches!(
            slot.open(&mut unread, new_key, &budget, || NOW),
            Err(Error::Consumed)
        ));
        let mut byte = [0];
        unread.read_exact(&mut byte).unwrap();
        assert_eq!(byte[0], sealed.ciphertext.as_bytes()[0]);
        drop(unread);
        drop(sealed);
        assert_eq!(issuer.used_bytes(), 0);
    }
}

#[test]
fn authenticated_input_still_requires_live_and_bounded_restore() {
    let issuer = Budget::new(LIMIT).unwrap();
    for expires in [false, true] {
        let ([_, provider], _) = issue_generated_coefficient_carry(lane().0).unwrap();
        let (id, provider) = export(provider, Provider, lane().0, &issuer).unwrap();
        let expected = expected(Provider, id);
        let pin = DeliveryPin::new(expected, &lane(), NOW).unwrap();
        let budget =
            Budget::new(pin.packet_bytes + std::mem::size_of::<SealedDelivery<'_>>()).unwrap();
        let [sender, receiver] = fixture_keys();
        let sealed = seal(provider, pin, sender, || NOW).unwrap();
        let mut slot = DeliverySlot::new(expected, &lane(), NOW).unwrap();
        let reads = Cell::new(0);
        let now = || {
            reads.set(reads.get() + 1);
            if expires && reads.get() >= 3 {
                DEADLINE
            } else {
                NOW
            }
        };
        let result = slot.open(&mut sealed.reader(), receiver, &budget, now);
        if expires {
            assert!(matches!(result, Err(Error::Context)));
        } else {
            assert!(matches!(result, Err(Error::Resource)));
        }
        assert_eq!(budget.used_bytes(), 0);
        drop(sealed);
        assert_eq!(issuer.used_bytes(), 0);
    }
}

#[test]
fn seal_refuses_wrong_issuance_and_expired_pins_with_full_retirement() {
    let issuer = Budget::new(LIMIT).unwrap();
    for expires in [false, true] {
        let ([_, provider], _) = issue_generated_coefficient_carry(lane().0).unwrap();
        let (mut id, provider) = export(provider, Provider, lane().0, &issuer).unwrap();
        if !expires {
            id[0] ^= 0x80;
        }
        let pin = DeliveryPin::new(expected(Provider, id), &lane(), NOW).unwrap();
        let [sender, _] = fixture_keys();
        assert!(matches!(
            seal(provider, pin, sender, || if expires {
                DEADLINE
            } else {
                NOW
            }),
            Err(Error::Context)
        ));
        assert_eq!(issuer.used_bytes(), 0);
    }
}
