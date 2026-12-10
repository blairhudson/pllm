//! Checked public interval arithmetic. Returned ranges carry no producer authority.
use super::*;

/// Model one output of a signed integer dot product, floor it to Q24, add
/// the Q24 residual, then floor to Q12. Intervals are inclusive. Coefficients
/// and input intervals must follow the same lane order. This is public
/// arithmetic only; no material API accepts these caller-supplied intervals.
pub fn checked_projection_residual_range(
    coefficients: &[i128],
    inputs: &[[i128; 2]],
    dot_shift: u8,
    residual_q24: [i128; 2],
) -> Result<[i128; 2], Error> {
    if dot_shift >= 127 {
        return Err(Error::Domain);
    }
    let dot = checked_dot_range(coefficients, inputs)?;
    checked_residual_floor(dot.map(|endpoint| endpoint >> dot_shift), residual_q24)
}

/// Inclusive signed dot bounds before any ring check, rescale or residual add.
pub(crate) fn checked_dot_range(
    coefficients: &[i128],
    inputs: &[[i128; 2]],
) -> Result<[i128; 2], Error> {
    if coefficients.is_empty() || coefficients.len() != inputs.len() {
        return Err(Error::Domain);
    }
    let mut dot = [0i128; 2];
    for (&coefficient, &[lower, upper]) in coefficients.iter().zip(inputs) {
        if lower > upper {
            return Err(Error::Domain);
        }
        let a = coefficient.checked_mul(lower).ok_or(Error::Domain)?;
        let b = coefficient.checked_mul(upper).ok_or(Error::Domain)?;
        dot[0] = dot[0].checked_add(a.min(b)).ok_or(Error::Domain)?;
        dot[1] = dot[1].checked_add(a.max(b)).ok_or(Error::Domain)?;
    }
    Ok(dot)
}

pub(super) fn checked_residual_floor(
    projection: [i128; 2],
    residual: [i128; 2],
) -> Result<[i128; 2], Error> {
    let ring = i128::from(QUARTER_RING);
    for [lower, upper] in [projection, residual] {
        if lower > upper || lower <= -ring || upper >= ring {
            return Err(Error::Domain);
        }
    }
    let lower = projection[0]
        .checked_add(residual[0])
        .ok_or(Error::Domain)?;
    let upper = projection[1]
        .checked_add(residual[1])
        .ok_or(Error::Domain)?;
    let floor = [lower >> SHIFT, upper >> SHIFT];
    let bound = i128::from(BOUND);
    if lower <= -ring || upper >= ring || floor[0] < -bound || floor[1] > bound {
        return Err(Error::Domain);
    }
    Ok(floor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_terms_floor_before_residual_and_norm_floor() {
        assert_eq!(
            checked_projection_residual_range(&[-3, 2], &[[1, 3], [-2, 4]], 1, [3, 3]).unwrap(),
            [-1, 0]
        );
        // (-3 >> 1) + 4097 = 4095; truncation toward zero would give 4096.
        assert_eq!(
            checked_projection_residual_range(&[-3], &[[1, 1]], 1, [4097, 4097]).unwrap(),
            [0, 0]
        );
    }

    #[test]
    fn refuses_invalid_arithmetic_and_out_of_range_sum() {
        let top = (i128::from(BOUND) + 1) << SHIFT;
        assert_eq!(
            checked_projection_residual_range(&[1], &[[0, 1]], 0, [top - 2, top - 2]).unwrap(),
            [i128::from(BOUND); 2]
        );
        for result in [
            checked_projection_residual_range(&[2], &[[i128::MAX; 2]], 0, [0, 0]),
            checked_projection_residual_range(&[1, 1], &[[i128::MAX; 2], [1, 1]], 0, [0, 0]),
            checked_projection_residual_range(&[1], &[[0, 1]], 127, [0, 0]),
            checked_projection_residual_range(&[1], &[[1, 0]], 0, [0, 0]),
            checked_projection_residual_range(&[1], &[[0, 1]], 0, [top - 1, top - 1]),
        ] {
            assert!(matches!(result, Err(Error::Domain)));
        }
    }
}
