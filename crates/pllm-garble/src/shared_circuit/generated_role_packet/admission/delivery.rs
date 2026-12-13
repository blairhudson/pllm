//! Dormant, bounded ingress staging for one generated lane and one role.
//! Framing does not authenticate bytes or create a carry import capability.

use super::super::allocation;
use super::{Context, Error, ExpectedRole, LaneContext, AAD_BYTES};
use crate::material_wire::MaterialPacket;
use crate::shared_allocation::{Budget, Error as AllocationError, Lease};
use crate::shared_coefficient_carry::record_generated_coefficient_carry;
use std::io::Read;
use zeroize::Zeroizing;

const TAG_BYTES: usize = 16;

mod aead;

struct DeliverySlot {
    pin: Option<DeliveryPin>,
}

struct DeliveryPin {
    expected: ExpectedRole,
    context: Context,
    aad: [u8; AAD_BYTES],
    packet_bytes: usize,
}

struct SealedDelivery<'b> {
    // Retire packet storage before refunding the additional inline cover.
    ciphertext: MaterialPacket<'b>,
    tag: Zeroizing<[u8; TAG_BYTES]>,
    pin: DeliveryPin,
    _cover: Lease<'b>,
}

impl DeliveryPin {
    fn new(expected: ExpectedRole, lane: &LaneContext, now_ns: u64) -> Result<Self, Error> {
        let schedule = record_generated_coefficient_carry()?;
        let aad = expected.associated_data(lane, &schedule, now_ns)?;
        let packet_bytes =
            usize::try_from(expected.packet_bytes(&schedule)?).map_err(|_| Error::Resource)?;
        Ok(Self {
            expected,
            context: lane.0,
            aad,
            packet_bytes,
        })
    }
}

impl DeliverySlot {
    // Construct once per trusted launch, never per candidate. No wire fields
    // select the admission, schedule, lengths or deadline.
    fn new(expected: ExpectedRole, lane: &LaneContext, now_ns: u64) -> Result<Self, Error> {
        Ok(Self {
            pin: Some(DeliveryPin::new(expected, lane, now_ns)?),
        })
    }

    fn cancel(&mut self) {
        self.pin = None;
    }

    // Only a trusted native adapter may eventually supply the reader. It must
    // own the endpoint and enforce the deadline on every read (including EOF).
    // This method is also usable with finite in-memory bytes for framing tests.
    fn receive<'b>(
        &mut self,
        reader: &mut impl Read,
        budget: &'b Budget,
        now: impl Fn() -> u64,
    ) -> Result<SealedDelivery<'b>, Error> {
        // Retire the receive attempt before allocation or I/O. A bad frame or
        // uncertain delivery cannot reopen the slot, even after bytes refund.
        let pin = self.pin.take().ok_or(Error::Consumed)?;
        pin.expected.check_live(now())?;
        let cover = budget
            .reserve(std::mem::size_of::<SealedDelivery<'_>>())
            .map_err(allocation)?;
        let lease = budget.reserve(pin.packet_bytes).map_err(allocation)?;
        let mut tag = Zeroizing::new([0; TAG_BYTES]);
        let ciphertext = MaterialPacket::read_reserved(lease, |bytes| {
            read_exact(reader, bytes)?;
            read_exact(reader, &mut *tag)?;
            let mut trailing = Zeroizing::new([0]);
            match reader.read(&mut *trailing) {
                Ok(0) => Ok(()),
                _ => Err(AllocationError::Context),
            }
        })
        .map_err(allocation)?;
        let sealed = SealedDelivery {
            ciphertext,
            tag,
            pin,
            _cover: cover,
        };
        sealed.pin.expected.check_live(now())?;
        Ok(sealed)
    }
}

fn read_exact(reader: &mut impl Read, mut bytes: &mut [u8]) -> Result<(), AllocationError> {
    // Every iteration makes progress or terminates. In particular, an
    // interrupted read is terminal here; no implicit unbounded EINTR retry.
    while !bytes.is_empty() {
        let count = reader.read(bytes).map_err(|_| AllocationError::Context)?;
        if count == 0 || count > bytes.len() {
            return Err(AllocationError::Context);
        }
        bytes = &mut bytes[count..];
    }
    Ok(())
}

#[cfg(test)]
mod tests;
