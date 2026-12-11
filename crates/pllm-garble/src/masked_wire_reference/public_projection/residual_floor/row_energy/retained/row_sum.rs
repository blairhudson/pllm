use super::*;

/// Consume the original Q24 backings in native order `[projection, residual]`.
/// The caller must authenticate both owners against their slots and prove the
/// signed sum fits the retained envelope. This adds role-local words modulo
/// the retained ring without opening or flooring either predecessor.
pub(super) fn join(
    position: Position,
    binding: [u8; 32],
    [mut projection, residual]: [Release; 2],
) -> Result<(Wire, Release), Error> {
    let wire = join_in_place(position, binding, &mut projection, &residual)?;
    Ok((wire, projection))
}

#[cfg(test)]
pub(in crate::masked_wire_reference) fn join_completed_rows(
    position: Position,
    binding: [u8; 32],
    projections: &mut [Release; 3],
    residuals: [&Release; 3],
) -> Result<(), Error> {
    for (projection, residual) in projections.iter_mut().zip(residuals) {
        join_in_place(position, binding, projection, residual)?;
    }
    Ok(())
}

fn join_in_place(
    position: Position,
    binding: [u8; 32],
    projection: &mut Release,
    residual: &Release,
) -> Result<Wire, Error> {
    if projection.masks.len() != WIDTH || residual.masks.len() != WIDTH {
        return Err(Error::Context);
    }
    let nonce = Sha256::new()
        .chain_update(b"pllm.sigma.role-local-rmsnorm-sum.v1\0")
        .chain_update(binding)
        .chain_update(projection.nonce)
        .chain_update(residual.nonce)
        .finalize()
        .into();
    for (word, addend) in projection.masks.iter_mut().zip(residual.masks.iter()) {
        *word = word.wrapping_add(*addend) & mask(N);
    }
    projection.binding = binding;
    projection.nonce = nonce;
    projection.magic = RESIDUAL_OUTPUT;
    Ok(Wire {
        binding,
        nonce,
        session: position.session,
        first: position.first_tensor_index,
    })
}
