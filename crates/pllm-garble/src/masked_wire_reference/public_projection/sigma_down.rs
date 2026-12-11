//! Generated single-input adapter for the existing SiLU/up and projection row.
use super::*;

pub(in crate::masked_wire_reference) fn evaluate(
    projection: &TiledProjection<'_>,
    context: Context,
    masks: &[u64; 2],
    values: [&[u64; 2]; 2],
    fail_last_receipt: bool,
) -> Result<[Release; 3], Error> {
    if projection.lanes != 1 {
        return Err(Error::Domain);
    }
    let layout = Layout::Unfused;
    let material = MaterialEncoding::Full;
    let row = || projection.row_with_context(context, layout, material);
    let (mut dealer, mut left_row, mut right_row) = (row()?, row()?, row()?);
    let (tile, lanes) = dealer.next_tile().ok_or(Error::Context)?;
    let (mut client, [mut left, mut right]) =
        issue_reference_inner(tile, lanes, layout, material, |_| {
            Ok((*masks).map(|word| word & mask(N)))
        })?;
    let correction = dealer.prepare_next_masked(&mut client)?;
    // Inputs already use the masks installed in the native issuance. Do not
    // decode or remask them: reducing each word preserves the difference.
    let [input_left, input_right] = values.map(|words| MaskedInputs {
        binding: client.binding,
        nonce: client.nonce,
        values: Zeroizing::new(vec![(*words).map(|word| word & mask(N))]),
    });
    drop(client);
    let mut l = Zeroizing::new(left.start(&input_left)?);
    let mut r = Zeroizing::new(right.start(&input_right)?);
    for _ in 1..ROUNDS {
        let Step::Send(next_l) = left.advance(&r)? else {
            return Err(Error::Context);
        };
        let next_l = Zeroizing::new(next_l);
        let Step::Send(next_r) = right.advance(&l)? else {
            return Err(Error::Context);
        };
        l = next_l;
        r = Zeroizing::new(next_r);
    }
    let Step::Done(left_output) = left.advance(&r)? else {
        return Err(Error::Context);
    };
    left_row.evaluate_next(left_output, &correction)?;
    if fail_last_receipt {
        l[72] ^= 1; // Reject the final peer frame after the left role completed.
    }
    let Step::Done(right_output) = right.advance(&l)? else {
        return Err(Error::Context);
    };
    right_row.evaluate_next(right_output, &correction)?;
    let rows = [
        dealer.finish_release()?,
        left_row.finish(true)?,
        right_row.finish(true)?,
    ];
    if rows[1..]
        .iter()
        .any(|row| row.binding != rows[0].binding || row.nonce != rows[0].nonce)
        || rows[1].masks != rows[2].masks
    {
        return Err(Error::Context);
    }
    Ok(rows)
}
