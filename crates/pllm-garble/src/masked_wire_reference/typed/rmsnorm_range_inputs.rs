//! Test-only view of the declarations carried by original typed O/skip owners.
use super::*;

pub(in crate::masked_wire_reference) fn range_input<C: AllocationContext>(
    dealer: &LocalDealerFor<C>,
    owner: &DealerMaskFor<C, Ring>,
    expected: EdgeDescriptor,
    consumer: [u8; 32],
) -> Result<([i128; 2], [u8; 32]), Error> {
    let binding = owner.binding;
    dealer.input(binding, consumer)?;
    if binding.descriptor != expected
        || owner.backing.values().len() != expected.shape().elements()
        || !std::ptr::eq(dealer.budget.budget(), owner._lease.budget.budget())
    {
        return Err(Error::Context);
    }
    let interval = binding.interval.ok_or(Error::Domain)?;
    Ok(([interval.lower, interval.upper - 1], binding.digest()))
}

pub(in crate::masked_wire_reference) fn issuance_count<C: AllocationContext>(
    dealer: &LocalDealerFor<C>,
) -> u64 {
    dealer.counter
}
