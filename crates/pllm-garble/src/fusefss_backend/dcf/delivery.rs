//! Local experiment only: exact reconstruction of existing party packets.
//! These fragments are not a new material protocol or an authentication layer.
use super::super::{predicates::typed_comparison as gate, wire, MAX_ALLOCATION_BYTES};
use super::*;
use crate::{material_wire::HEADER, shared_rescale_reference::Context};
use std::time::Instant;
use zeroize::Zeroizing;

const ROOT_BYTES: usize = 16;
const MASK_BYTES: usize = 8;
const CHECKSUM_BYTES: usize = wire::ENVELOPE_BYTES - HEADER;
const RELAY_KIND: u8 = 255; // Probe-only namespace; never admitted as gate material.

/// The common part includes the final correction value as well as the path.
/// A relay never sees the recipient's root, mask or private packet checksum.
struct KeyPacket<'a> {
    private_prefix: &'a [u8],
    common: &'a [u8],
    private_suffix: &'a [u8],
}

impl<'a> KeyPacket<'a> {
    fn split(bytes: &'a [u8], key_bytes: usize) -> Self {
        assert_eq!(bytes.len(), wire::ENVELOPE_BYTES + MASK_BYTES + key_bytes);
        let (private_prefix, rest) = bytes.split_at(HEADER + MASK_BYTES + ROOT_BYTES);
        let (common, private_suffix) = rest.split_at(key_bytes - ROOT_BYTES);
        assert_eq!(private_suffix.len(), CHECKSUM_BYTES);
        Self {
            private_prefix,
            common,
            private_suffix,
        }
    }

    fn private_delivery(&self) -> Zeroizing<Vec<u8>> {
        let mut private = Zeroizing::new(Vec::with_capacity(
            self.private_prefix.len() + self.private_suffix.len(),
        ));
        private.extend_from_slice(self.private_prefix);
        private.extend_from_slice(self.private_suffix);
        private
    }

    fn reassemble(private: &[u8], common: &[u8]) -> Zeroizing<Vec<u8>> {
        let (prefix, suffix) = private.split_at(HEADER + MASK_BYTES + ROOT_BYTES);
        assert_eq!(suffix.len(), CHECKSUM_BYTES);
        let mut packet = Zeroizing::new(Vec::with_capacity(private.len() + common.len()));
        packet.extend_from_slice(prefix);
        packet.extend_from_slice(common);
        packet.extend_from_slice(suffix);
        packet
    }
}

#[test]
fn generated_vector_keys_round_trip_with_only_the_common_tail_forwarded() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in 1..=50 {
        let mask = (1u64 << bits) - 1;
        for threshold in [0, mask / 2, mask] {
            let payload = [mask, mask / 2];
            let keys = Key::issue(bits, threshold, payload, &budget).unwrap();
            let mut encoded = keys.each_ref().map(|key| {
                let mut bytes = Zeroizing::new(Vec::with_capacity(Key::logical_bytes(bits)));
                key.write_material(&mut bytes);
                bytes
            });
            let [source, target] = &mut encoded;
            let (source_root, common) = source.split_at(ROOT_BYTES);
            let (target_root, target_common) = target.split_at(ROOT_BYTES);
            assert!(source_root != target_root && common == target_common);
            let frame = Zeroizing::new(common.to_vec());
            let mut rebuilt = Zeroizing::new(Vec::with_capacity(target.len()));
            rebuilt.extend_from_slice(target_root);
            rebuilt.extend_from_slice(&frame);
            assert!(&*rebuilt == &**target);

            let imported = Key::read_material(&rebuilt, bits, &budget).unwrap();
            for x in [0, threshold.saturating_sub(1), threshold, mask] {
                let left = keys[0].eval(0, x).unwrap();
                let right = imported.eval(1, x).unwrap();
                assert!(right == keys[1].eval(1, x).unwrap());
                assert_eq!(
                    std::array::from_fn(|j| (left[j] + right[j]) & mask),
                    if x < threshold { payload } else { [0, 0] }
                );
            }
        }
    }
}

fn relay_delivery(
    packets: &[gate::Material<'_>; 2],
    relay: usize,
    key_bytes: usize,
    budget: &Budget,
) -> (Zeroizing<Vec<u8>>, [usize; 3]) {
    let recipient = 1 - relay;
    let canonical = packets.each_ref().map(gate::Material::as_bytes);
    let parts = canonical.map(|bytes| KeyPacket::split(bytes, key_bytes));
    assert!(parts[0].common == parts[1].common);
    let root = HEADER + MASK_BYTES;
    assert!(canonical[0][root..root + ROOT_BYTES] != canonical[1][root..root + ROOT_BYTES]);
    let dealer_to_relay = Zeroizing::new(canonical[relay].to_vec());
    let dealer_to_recipient = parts[recipient].private_delivery();
    let common = KeyPacket::split(&dealer_to_relay, key_bytes).common;
    // Public metadata only. Recipient uses binding/nonce from its own direct
    // dealer fragment; the existing SHA checksum is not authentication.
    let relay_binding = dealer_to_relay[16..48].try_into().unwrap();
    let nonce = packets[relay].nonce();
    let forwarded = wire::packet(
        RELAY_KIND,
        recipient as u8,
        relay_binding,
        nonce,
        common.len(),
        budget,
        |out| {
            out.extend_from_slice(common);
            Ok(())
        },
    )
    .unwrap();
    let recipient_binding = dealer_to_recipient[16..48].try_into().unwrap();
    let mut parsed = wire::open(
        &forwarded,
        RELAY_KIND,
        recipient as u8,
        recipient_binding,
        packets[recipient].nonce(),
        key_bytes - ROOT_BYTES,
    )
    .unwrap();
    let rebuilt = KeyPacket::reassemble(
        &dealer_to_recipient,
        parsed.take(key_bytes - ROOT_BYTES).unwrap(),
    );
    parsed.finish().unwrap();
    assert!(&*rebuilt == canonical[recipient]);
    (
        rebuilt,
        [
            dealer_to_relay.len(),
            dealer_to_recipient.len(),
            forwarded.as_bytes().len(),
        ],
    )
}

#[test]
fn foreign_corrections_fail_import_and_burn_the_claim() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
    let spec = gate::Spec {
        input_bits: 12,
        signed: false,
        threshold: 17,
    };
    let provenance = gate::Provenance {
        source_digest: [71; 32],
        profile_digest: [72; 32],
    };
    let context = Context {
        plan: [73; 32],
        session: [74; 32],
        operation: [76; 32],
        first_tensor_index: 0,
    };
    let issue = || {
        let [_, b] = gate::issue(spec, provenance, context, &budget).unwrap();
        b.export_material().unwrap()
    };
    let recipient = issue();
    let foreign = issue();
    let key_bytes = gate::resources(spec).unwrap().key.encoded_key_bytes;
    let own = KeyPacket::split(recipient.as_bytes(), key_bytes);
    let other = KeyPacket::split(foreign.as_bytes(), key_bytes);
    let wrong = KeyPacket::reassemble(&own.private_delivery(), other.common);
    let import = |bytes, guard: &mut _| {
        gate::Party::import_bytes(
            spec,
            provenance,
            context,
            1,
            recipient.nonce(),
            bytes,
            guard,
            &budget,
        )
    };
    assert!(matches!(import(&wrong, &mut guard), Err(Error::Context)));
    assert!(matches!(
        import(recipient.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
}

#[test]
fn protected_comparison_delivery_local() {
    const GATES: usize = 1024;
    let bits = 50;
    let modulus = 1u64 << bits;
    let mask = modulus - 1;
    let provenance = gate::Provenance {
        source_digest: [71; 32],
        profile_digest: [72; 32],
    };
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for relayed in [false, true] {
        let mut guards = [(); 2].map(|()| wire::ImportGuard::new_indexed(GATES, &budget).unwrap());
        let (mut dealer, mut relay_upload, mut holder_download) = ([0; 2], [0; 2], [0; 2]);
        let mut gate_peer = [0; 2];
        let start = Instant::now();
        let mut material_seconds = 0.0;
        for index in 0..GATES {
            let generation = Instant::now();
            let context = Context {
                plan: [73; 32],
                session: [74 + u8::from(relayed); 32],
                operation: [76; 32],
                first_tensor_index: index as u64,
            };
            let signed = index % 2 != 0;
            let threshold = if signed { -1 } else { (modulus / 2) as i64 };
            let spec = gate::Spec {
                input_bits: bits,
                signed,
                threshold,
            };
            let key_bytes = gate::resources(spec).unwrap().key.encoded_key_bytes;
            let packets = gate::issue(spec, provenance, context, &budget)
                .unwrap()
                .map(|party| party.export_material().unwrap());
            let source = (index / 8) % 2;
            let target = 1 - source;
            let rebuilt = if relayed {
                let (packet, [direct_source, direct_target, forwarded]) =
                    relay_delivery(&packets, source, key_bytes, &budget);
                dealer[source] += direct_source;
                dealer[target] += direct_target;
                holder_download[source] += direct_source;
                holder_download[target] += direct_target + forwarded;
                relay_upload[source] += forwarded;
                Some(packet)
            } else {
                for role in 0..2 {
                    let len = packets[role].as_bytes().len();
                    dealer[role] += len;
                    holder_download[role] += len;
                }
                None
            };
            let [mut a, mut b] = std::array::from_fn(|role| {
                let packet = if role == target {
                    rebuilt
                        .as_deref()
                        .map_or(packets[role].as_bytes(), Vec::as_slice)
                } else {
                    packets[role].as_bytes()
                };
                gate::Party::import_bytes(
                    spec,
                    provenance,
                    context,
                    role as u8,
                    packets[role].nonce(),
                    packet,
                    &mut guards[role],
                    &budget,
                )
                .unwrap()
            });
            material_seconds += generation.elapsed().as_secs_f64();
            let x = (threshold + ((index / 2) % 4) as i64 - 2) as u64 & mask;
            let share = ((index as u64 + 1) * 0xa8421cfa21) & mask;
            let af = a.start(share).unwrap();
            let bf = b.start(x.wrapping_sub(share) & mask).unwrap();
            gate_peer[0] += af.as_bytes().len();
            gate_peer[1] += bf.as_bytes().len();
            let out = [
                a.finish(bf.as_bytes()).unwrap(),
                b.finish(af.as_bytes()).unwrap(),
            ];
            let plain = if signed && x >= modulus / 2 {
                x as i64 - modulus as i64
            } else {
                x as i64
            };
            assert_eq!(
                (out[0].shares()[0] + out[1].shares()[0]) & 1,
                u64::from(plain < threshold)
            );
            assert_eq!(a.start(0).err(), Some(Error::Consumed));
            assert_eq!(b.start(0).err(), Some(Error::Consumed));
        }
        drop(guards);
        assert_eq!(budget.used_bytes(), 0);
        println!(
            "local arm={} gates={GATES} input_bits={bits} dealer_to_holders={dealer:?} \
             relay_upload={relay_upload:?} holder_delivery_download={holder_download:?} \
             online_peer_each_direction={gate_peer:?} seed_bytes=0 \
             material_seconds={material_seconds:.6} total_seconds={:.6}",
            if relayed {
                "alternating-relay"
            } else {
                "direct"
            },
            start.elapsed().as_secs_f64(),
        );
    }
}
