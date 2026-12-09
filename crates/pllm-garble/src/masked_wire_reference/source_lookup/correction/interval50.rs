//! Private paired-interval extension of ORIGINAL D42; not an arbitrary scan API.
use super::super::interval50::{IntervalIssueSeal, IntervalKeyLane};
use super::*;

#[cfg_attr(not(test), allow(dead_code))] // Private D43 native qualification; whole parent not activated.
impl ValidatedDescriptor {
    pub(in crate::masked_wire_reference::source_lookup) fn interval50(
        output_bits: u8,
    ) -> Result<Self, Error> {
        if !matches!(output_bits, 13 | 50) {
            return Err(Error::Domain);
        }
        Ok(Self(CorrectionDescriptor {
            wire_spec: Spec {
                index_bits: 50,
                output_bits,
                lanes: 1,
                boundary: Boundary::Reconstructed,
            },
        }))
    }
}
#[cfg_attr(not(test), allow(dead_code))] // Output-specific key/finish tickets remain private until parent issuance.
impl<C: AllocationContext> CorrectionBuildFor<C> {
    pub(in crate::masked_wire_reference::source_lookup) fn push_interval_keypair(
        &mut self,
        lane: IntervalKeyLane,
        fill: &mut impl FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.descriptor.wire_spec
            != ValidatedDescriptor::interval50(lane.output_bits())?
                .0
                .wire_spec
        {
            self.failed = true;
            return Err(Error::Context);
        }
        // Non-Clone output-specific ticket was born only after the ONE actual
        // GPU50 key pair. Reuse original four draws, partial wipe and cursor.
        self.push_index(0, fill)
    }
    pub(in crate::masked_wire_reference::source_lookup) fn finish_interval(
        self,
        seal: IntervalIssueSeal,
        fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> CorrectionResult<C> {
        let (spec, binding, context) = seal.consume();
        if spec
            != ValidatedDescriptor::interval50(spec.output_bits)?
                .0
                .wire_spec
        {
            return Err(Error::Context);
        }
        self.finish_fields(spec, binding, context, fill)
    }
}

impl<C: AllocationContext> CorrectionFor<C> {
    pub(in crate::masked_wire_reference::source_lookup) const FRESH_LANE_BYTES: usize =
        2 * 8 + selection::PartyFor::<C>::FRESH_LANE_BYTES;

    pub(in crate::masked_wire_reference::source_lookup) fn write_interval_lane(
        &self,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let state = self.state.as_ref().ok_or(Error::Consumed)?;
        if self.spec.index_bits != 50 || state.phase != 0 || self.scan_lease.is_some() {
            return Err(Error::Context);
        }
        for word in &self.masks[0] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        self.select
            .as_ref()
            .ok_or(Error::Consumed)?
            .write_fresh_lane(out)
    }

    pub(in crate::masked_wire_reference::source_lookup) fn read_interval_lane(
        seal: IntervalIssueSeal,
        role: u8,
        bytes: &[u8],
        mut lease: LeaseFor<C>,
    ) -> Result<Self, Error> {
        let (spec, binding, context) = seal.consume();
        let descriptor = ValidatedDescriptor::interval50(spec.output_bits)?;
        let quote = resources_validated::<C>(descriptor)?;
        if spec != descriptor.0.wire_spec || bytes.len() != Self::FRESH_LANE_BYTES {
            return Err(Error::Context);
        }
        if lease.bytes != quote.party {
            return Err(Error::Resource);
        }
        let words = crate::material_wire::decode_fixed_words::<2>(&bytes[..16], spec.output_bits)?;
        if words[1] > 1 {
            return Err(Error::Context);
        }
        let select_lease = lease.split(quote.select.party_reservation_bytes)?;
        let budget = lease.budget.budget();
        let mut masks = Zeroizing::new(allocate(1, budget)?);
        masks.push(*words);
        let correction = zeros(1, budget)?;
        let select = selection::PartyFor::read_fresh_lane(
            spec.select(),
            context,
            role,
            &bytes[16..],
            select_lease,
        )?;
        Ok(Self {
            masks,
            retained_counts: None,
            state: Some(CorrectionState {
                arithmetic: Zeroizing::new(Vec::new()),
                correction,
                digest: [0; 32],
                phase: 0,
            }),
            select: Some(select),
            scan_lease: None,
            role,
            spec,
            binding,
            lease,
        })
    }
}
