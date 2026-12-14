//! Generated in-memory fixture. A trusted caller provisions independent
//! one-use key owners and pins before either side sees candidate bytes.

use super::super::super::{recipient, restore_packet, RestoredRole, VerifiedRolePacket};
use super::{
    Budget, DeliveryPin, DeliverySlot, Error, Lease, MaterialPacket, Read, Zeroizing, TAG_BYTES,
};
use chacha20poly1305::{aead::AeadInPlace, ChaCha20Poly1305, KeyInit};

pub(super) struct OneShotKey(pub(super) Zeroizing<[u8; 32]>);

pub(super) struct SealedOutput<'b> {
    ciphertext: MaterialPacket<'b>,
    tag: Zeroizing<[u8; TAG_BYTES]>,
    _cover: Lease<'b>,
}

// Replace the issuer capability with a smaller inline owner on the same
// lease. The packet already owns the charge for its backing and metadata.
const _: () = assert!(
    std::mem::size_of::<SealedOutput<'_>>() <= std::mem::size_of::<VerifiedRolePacket<'_>>()
);

impl SealedOutput<'_> {
    pub(super) fn reader(&self) -> impl Read + '_ {
        self.ciphertext.as_bytes().chain(self.tag.as_slice())
    }
}

pub(super) fn seal<'b>(
    packet: VerifiedRolePacket<'b>,
    pin: DeliveryPin,
    key: OneShotKey,
    now: impl Fn() -> u64,
) -> Result<SealedOutput<'b>, Error> {
    pin.expected.check_live(now())?;
    if packet.recipient != recipient(pin.context, pin.expected.role)
        || packet.packet.nonce() != pin.expected.issuance
        || packet.packet.as_bytes().len() != pin.packet_bytes
    {
        return Err(Error::Context);
    }
    let mut sealed = SealedOutput {
        ciphertext: packet.packet,
        tag: Zeroizing::new([0; TAG_BYTES]),
        _cover: packet._cover,
    };
    let cipher = ChaCha20Poly1305::new((&*key.0).into());
    *sealed.tag = cipher
        .encrypt_in_place_detached(
            (&pin.expected.nonce).into(),
            &pin.aad,
            sealed.ciphertext.as_bytes_mut(),
        )
        .map_err(|_| Error::Context)?
        .into();
    pin.expected.check_live(now())?;
    Ok(sealed)
}

impl DeliverySlot {
    pub(super) fn open<'b>(
        &mut self,
        reader: &mut impl Read,
        key: OneShotKey,
        budget: &'b Budget,
        now: impl Fn() -> u64,
    ) -> Result<RestoredRole<'b>, Error> {
        let mut sealed = self.receive(reader, budget, &now)?;
        let pin = &sealed.pin;
        {
            let cipher = ChaCha20Poly1305::new((&*key.0).into());
            cipher
                .decrypt_in_place_detached(
                    (&pin.expected.nonce).into(),
                    &pin.aad,
                    sealed.ciphertext.as_bytes_mut(),
                    (&*sealed.tag).into(),
                )
                .map_err(|_| Error::Context)?;
        }
        drop(key);
        pin.expected.check_live(now())?;
        let restored = restore_packet(
            sealed.ciphertext,
            pin.expected.role,
            pin.context,
            pin.expected.issuance,
            budget,
        )?;
        pin.expected.check_live(now())?;
        Ok(restored)
    }
}

#[cfg(test)]
mod tests;
