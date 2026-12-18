//! Exact checked A50 row lowering for protected RMS.
use super::*;

#[cfg(any(test, feature = "generated-exact-energy-tests"))]
pub fn compile_generated_checked_tree<'a>(
    source: [u8; 32],
    spec: &Spec<'_>,
    tables: &super::super::cache::SourceTableCache<'a>,
) -> Result<Plan<'a>, Error> {
    compile_tree(source, spec, tables, b"generated-only-a50-checked-tree-rms.v1", index)
}

/// Compile RMS with a secret row-validity output following the affine outputs.
/// Invalid rows are zero even after affine; only zero beta is admitted here.
pub fn compile_checked_energy_tree<'a>(
    source: [u8; 32],
    spec: &Spec<'_>,
    tables: &super::super::cache::SourceTableCache<'a>,
) -> Result<Plan<'a>, Error> {
    compile_tree(source, spec, tables, b"a50-checked-tree-rms.v1", index)
}

/// Same checked row and validity outputs, with parallel protected index terms.
pub fn compile_parallel_checked_energy_tree<'a>(
    source: [u8; 32],
    spec: &Spec<'_>,
    tables: &super::super::cache::SourceTableCache<'a>,
) -> Result<Plan<'a>, Error> {
    compile_tree(source, spec, tables, b"a50-checked-tree-rms-parallel-index.v1", parallel_index)
}

fn compile_tree<'a>(
    source: [u8; 32],
    spec: &Spec<'_>,
    tables: &super::super::cache::SourceTableCache<'a>,
    domain: &[u8],
    extract: fn(&mut Builder, Value) -> Result<Index, Error>,
) -> Result<Plan<'a>, Error> {
    let width = spec.gamma.len();
    if !(1..=896).contains(&width)
        || spec.kind != Kind::Rms
        || spec.beta.len() != width
        || spec.beta.iter().any(|&code| code != 0)
    {
        return Err(Error::Domain);
    }
    let energy_max = HALF as u128 - 2;
    let radius = energy_max.isqrt() as i64;
    let accepted = Spec {
        kind: Kind::Rms,
        input_min: -radius,
        input_max: radius,
        gamma: spec.gamma,
        beta: spec.beta,
    };
    preflight_inner(
        &accepted,
        ((1u128 << 48) * width as u128).isqrt() as u64,
        Some(energy_max),
    )?;
    let budget = tables.budget();
    let _affine = budget.reserve(width * 2 * size_of::<i64>())?;
    let _scratch = budget.reserve((4 * width + 1) * size_of::<Value>())?;
    let mut partials = allocate(width, budget)?;
    let mut screened = allocate(width, budget)?;
    let mut outputs = allocate(width + 1, budget)?;
    let mut b = Builder::new(
        source,
        domain,
        &[BITS; 896][..width],
        budget,
    )?;
    let zero = b.constant(BITS, 0)?;
    let sign = b.constant(BITS, HALF as u64)?;
    let one = b.constant(BITS, 1)?;
    for i in 0..width {
        let x = b.input(i)?;
        let ordered = b.add(x, sign)?;
        let below = b.lt_unsigned(ordered, (HALF - i128::from(radius)) as u64)?;
        let below_upper = b.lt_unsigned(ordered, (HALF + i128::from(radius) + 1) as u64)?;
        let member = b.select(below, zero, below_upper)?;
        let kept = b.select(member, x, zero)?;
        screened.push(kept);
        partials.push((b.multiply(kept, kept)?, member));
    }
    while partials.len() > 1 {
        let length = partials.len();
        for i in 0..length / 2 {
            let (left, left_ok) = partials[2 * i];
            let (right, right_ok) = partials[2 * i + 1];
            // Even two maximum children fit in unsigned A50, before checking.
            let sum = b.add(left, right)?;
            let fits = b.lt_unsigned(sum, energy_max as u64 + 1)?;
            let children_ok = b.select(left_ok, right_ok, zero)?;
            let valid = b.select(children_ok, fits, zero)?;
            partials[i] = (b.select(valid, sum, zero)?, valid);
        }
        if length % 2 != 0 {
            partials[length / 2] = partials[length - 1];
        }
        partials.truncate(length.div_ceil(2));
    }
    let (energy, valid) = partials[0];
    let s = b.add(energy, one)?;
    let bucket = extract(&mut b, s)?;
    let table = b.source_table(tables, super::super::cache::Kind::Rsqrt { k: width })?;
    let inverse = b.lookup(bucket.index, table)?;
    for (kept, &gamma) in screened.into_iter().zip(spec.gamma) {
        let x = b.select(valid, kept, zero)?;
        let raw = b.multiply(x, inverse)?;
        let q = floor12(&mut b, raw)?;
        let affine = b.mul_public(q, word(gamma))?;
        outputs.push(floor12(&mut b, affine)?);
    }
    outputs.push(valid);
    b.finish(&outputs)
}
