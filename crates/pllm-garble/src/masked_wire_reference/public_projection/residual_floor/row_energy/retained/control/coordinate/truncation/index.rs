//! Width-896 inverse-table coordinate. Linear in the two additive masks;
//! the dealer and evaluators apply the same map to their own operands.
use super::*;

const START: &[u8; 8] = b"PLLMXB01";
const INDEX: Staging = Staging {
    ready: b"PLLMXR01",
    permit: b"PLLMXP01",
    staged: b"PLLMXS01",
};

// SHA-256 of all 8192 u64 LE entries of the source-derived width-896
// RecSqrt table (ring13 -> ring50 Q12), in ascending index order.
const TABLE_SHA256: [u8; 32] = [
    0xe6, 0x6c, 0xfc, 0x18, 0xd4, 0x93, 0xe2, 0x0c, 0xe9, 0x3d, 0xed, 0x5b, 0x2c, 0xf1, 0x97, 0x2e,
    0x03, 0xf6, 0x31, 0xd2, 0x76, 0x80, 0x32, 0x88, 0xb0, 0x3a, 0x46, 0x54, 0xcd, 0xcf, 0x4a, 0x06,
];

/// Fresh width-896 index position pinned independently by each principal.
#[derive(Clone, Copy)]
pub struct IndexPosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

impl IndexPosition {
    fn binding(
        self,
        row_issuance: [u8; 32],
        source: &ingress::Binding,
        product: ProductPosition,
        truncation: TruncationPosition,
        predecessor: [u8; 32],
    ) -> Result<[u8; 32], Error> {
        let (interval, interval_issuance, [energy, multiplier, exponent]) =
            source.coordinate_source();
        if [
            [0; 32],
            row_issuance,
            interval_issuance,
            product.issuance,
            truncation.issuance,
        ]
        .contains(&self.issuance)
            || [
                [0; 32],
                energy,
                multiplier,
                exponent,
                product.output_wire,
                truncation.output_wire,
            ]
            .contains(&self.output_wire)
            || truncation.output_wire == exponent
        {
            return Err(Error::Context);
        }
        // Both predecessor digests already bind the exact admitted request,
        // row position and producer issuance. Pin operands in (q, e) order.
        Ok(Sha256::new()
            .chain_update(b"pllm.sigma.retained.inverse-index.v1\0")
            .chain_update(self.issuance)
            .chain_update((WIDTH as u64).to_le_bytes())
            .chain_update([8, 7, 6, 13, 13])
            .chain_update(predecessor)
            .chain_update(truncation.output_wire)
            .chain_update(interval)
            .chain_update(exponent)
            .chain_update(self.output_wire)
            .chain_update(TABLE_SHA256)
            .finalize()
            .into())
    }
}

fn index_word(quotient: u64, exponent: u64) -> u64 {
    ((quotient & 127) * 64 + exponent) & 8191
}

/// Additional logical capacity while predecessor owners remain live.
/// Control frames carry no material. Transport copies are adapter-owned.
pub struct IndexResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
}

#[allow(dead_code)] // Logical overlap during computation, handoff and acceptance.
struct IssueControls<'b, Link> {
    input: AcceptedTruncation<'b, Link>,
    binding: [u8; 32],
    words: [Zeroizing<u64>; 2],
    handoff: Result<IndexDealer<'b, Link>, Error>,
    accepted: Result<AcceptedIndex<'b, Link>, Error>,
    control: [ControlFrame; 5],
}

#[allow(dead_code)] // Logical overlap during computation, confirmation and staging.
struct EvaluateControls<'b, Link> {
    input: PendingTruncation<'b, Link>,
    binding: [u8; 32],
    words: [Zeroizing<u64>; 2],
    completion: [Zeroizing<[u8; 32]>; 3],
    handoff: Result<PendingIndex<'b, Link>, Error>,
    control: [ControlFrame; 3],
}

impl IndexResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let dealer = size_of::<IssueControls<'_, Link>>();
        let evaluator_per_role = size_of::<EvaluateControls<'_, Link>>();
        let combined = evaluator_per_role
            .checked_mul(2)
            .and_then(|roles| dealer.checked_add(roles))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
        })
    }
}

struct IndexCustody<'b, Link> {
    #[allow(dead_code)] // Private dealer mask for a future owning lookup.
    mask: Zeroizing<u64>,
    row: AcceptedPair<'b, Link>,
    binding: [u8; 32],
    #[allow(dead_code)] // Retain the exact lookup input wire and index issuance.
    position: IndexPosition,
    _lease: Lease<'b>,
}

/// Single attempt; authorization of local arithmetic cannot release an index.
pub struct IndexDealer<'b, Link>(Option<IndexCustody<'b, Link>>);

/// Opaque paired index authority. The dealer mask has no production accessor.
pub struct AcceptedIndex<'b, Link>(IndexCustody<'b, Link>);

impl<Link: ControlLink> AcceptedIndex<'_, Link> {
    pub fn retire(self) {
        drop(self.0);
    }
}

impl<'b, Link: ControlLink> IndexDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedIndex<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        let row = &mut custody.row;
        INDEX.accept(&mut row.continuations, custody.binding, row.deadline)?;
        Ok(AcceptedIndex(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedTruncation<'b, Link> {
    pub fn issue_index(self, next: IndexPosition) -> Result<IndexDealer<'b, Link>, Error> {
        let TruncationCustody {
            mask,
            interval:
                AcceptedInterval(IntervalCustody {
                    material, mut row, ..
                }),
            binding,
            product,
            position,
            _lease,
        } = self.0;
        let deadline = row.deadline;
        live(deadline)?;
        let binding = next.binding(row.issuance, material.binding(), product, position, binding)?;
        let lease = row
            ._lease
            .budget
            .reserve(IndexResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let exponent = material.into_exponent_mask();
        let index = Zeroizing::new(index_word(mask.values()[0], *exponent));
        drop(mask);
        drop(exponent);
        // Role-local truncation custody is only provisional. This frame
        // originates exclusively from the accepted pair on its original links.
        for (role, link) in row.continuations.iter_mut().enumerate() {
            live(deadline)?;
            link.send_control(&frame(START, binding, role as u8), deadline)?;
        }
        live(deadline)?;
        Ok(IndexDealer(Some(IndexCustody {
            mask: index,
            row,
            binding,
            position: next,
            _lease: lease,
        })))
    }
}

pub(in super::super::super::super) struct PendingIndex<'b, Link> {
    #[allow(dead_code)] // Private masked index for a future owning lookup.
    output: Zeroizing<u64>,
    row: PrivateStage<'b, Link>,
    #[allow(dead_code)] // Retain the table-bound provenance for the owning lookup.
    binding: [u8; 32],
    #[allow(dead_code)]
    position: IndexPosition,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingTruncation<'b, Link> {
    pub(in super::super::super::super) fn stage_index<Peer>(
        self,
        next: IndexPosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingIndex<'b, Link>, Error> {
        let Self {
            output,
            interval: PendingInterval {
                values, mut row, ..
            },
            binding,
            product,
            position,
            _lease,
        } = self;
        let deadline = row.deadline;
        live(deadline)?;
        let binding = next.binding(row.issuance, values.binding(), product, position, binding)?;
        let lease = row
            ._lease
            .budget
            .reserve(IndexResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let role = row.input.role;
        receive(START, binding, role, |record| {
            row.link.read_control(record, deadline)
        })?;
        live(deadline)?;
        let exponent = values.into_exponent_word();
        let index = Zeroizing::new(index_word(output.values()[0], *exponent));
        drop(output);
        drop(exponent);
        let completion = |sender| {
            Zeroizing::new(<[u8; 32]>::from(
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained.inverse-index.peer-completion.v1\0")
                    .chain_update(binding)
                    .chain_update([sender])
                    .chain_update(index.to_le_bytes())
                    .finalize(),
            ))
        };
        let sent = completion(role);
        let expected = completion(role ^ 1);
        let mut incoming = Zeroizing::new([0; 32]);
        exchange(peer, &[&sent[..]], &mut incoming[..], deadline)?;
        if *incoming != *expected {
            return Err(Error::Context);
        }
        INDEX.stage(&mut row.link, binding, role, deadline)?;
        Ok(PendingIndex {
            output: index,
            row,
            binding,
            position: next,
            _lease: lease,
        })
    }
}

impl<'b, Link: ControlLink> EvaluatorRequest<'b, Link> {
    /// Drive the retained width-896 index path through private retirement.
    #[allow(clippy::too_many_arguments)]
    pub fn run_index<Peer>(
        &mut self,
        row: ProjectionRow<'_, '_>,
        mut peer: Peer,
        project: impl FnOnce(
            &mut ProjectionRow<'_, '_>,
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange_row: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
        interval: IntervalPosition,
        product: ProductPosition,
        truncation: TruncationPosition,
        index: IndexPosition,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.stage_completed_truncation(
            row,
            &mut peer,
            project,
            exchange_row,
            interval,
            product,
            truncation,
            &mut exchange,
        )?
        .stage_index(index, &mut peer, exchange)?
        .wait_for_retirement()
    }
}

impl<Link: ControlLink> PendingIndex<'_, Link> {
    pub(in super::super::super::super) fn wait_for_retirement(mut self) -> Result<(), Error> {
        self.row.link.wait_for_retirement(self.row.deadline)
    }
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedIndex<'_, Link> {
    pub(in super::super::super::super) fn terminal_oracle(
        &mut self,
        marker: u8,
    ) -> Result<u64, Error> {
        let row = &mut self.0.row;
        assert_eq!(
            row.dealer
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum::<usize>(),
            WIDTH
        );
        for link in &mut row.continuations {
            link.send_material(&[marker], row.deadline)?;
        }
        Ok(*self.0.mask)
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingIndex<'_, Link> {
    pub(in super::super::super::super) fn terminal_oracle(
        mut self,
        marker: u8,
    ) -> Result<u64, Error> {
        let mut received = [0];
        self.row
            .link
            .read_material(&mut received, self.row.deadline)?;
        if received != [marker] {
            return Err(Error::Context);
        }
        live(self.row.deadline)?;
        assert_eq!(
            self.row
                .input
                .floors
                .tiles
                .iter()
                .map(|tile| tile.values().len())
                .sum::<usize>(),
            WIDTH
        );
        Ok(*self.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_commutes_with_masks_across_both_ring_wraps() {
        for quotient in [0, 1, 127, 128, 224, 255] {
            for exponent in [0, 9, 49, 63, 8191] {
                let expected = (64 * (quotient % 128) + exponent) % 8192;
                for quotient_mask in 0..256 {
                    for exponent_mask in [0, 1, 63, 127, 4096, 8190, 8191] {
                        let masked_quotient = (quotient + quotient_mask) % 256;
                        let masked_exponent = (exponent + exponent_mask) % 8192;
                        let mask = index_word(quotient_mask, exponent_mask);
                        let masked = index_word(masked_quotient, masked_exponent);
                        assert_eq!((masked + 8192 - mask) % 8192, expected);
                    }
                }
            }
        }
        assert_eq!(index_word(224, 9), 6153);
    }

    #[test]
    fn width_896_table_lock_matches_integer_oracle() {
        let mut digest = Sha256::new();
        for index in 0..8192 {
            let (mantissa, exponent) = (index / 64, index % 64);
            let denominator = ((128 + mantissa) as u128) << exponent;
            let entry = ((896u128 << 55) / denominator).isqrt() as u64;
            if index == 6153 {
                assert_eq!(entry, 1 << 24);
            }
            digest.update(entry.to_le_bytes());
        }
        assert_eq!(<[u8; 32]>::from(digest.finalize()), TABLE_SHA256);
    }
}
