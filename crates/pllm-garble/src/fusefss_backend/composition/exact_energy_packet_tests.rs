//! Generated, test-only lowering. No compiler registration or source import.

use super::*;
use crate::fusefss_backend::{
    composition::{cache, kernels, provider::MATERIAL_WINDOW_RECORDS, wavefront},
    wire::ImportGuard,
    MAX_ALLOCATION_BYTES,
};

const WIDTH: usize = 896;
const A59: u8 = 59;
const ENERGY_MAX: u128 = (1 << 49) - 2;
const CONSTRUCTION_SCRATCH: usize = (3 * WIDTH + 1) * size_of::<Value>();
const GAMMA: [i64; WIDTH] = [4096; WIDTH];
const BETA: [i64; WIDTH] = [0; WIDTH];
const SOURCE: [u8; 32] = [83; 32];
const BINDING: kernels::Binding = kernels::Binding {
    source_digest: SOURCE,
    contract_digest: [84; 32],
};

fn tables(budget: &Budget) -> cache::SourceTableCache<'_> {
    cache::SourceTableCache::new(
        BINDING.contract_digest,
        cache::Limits {
            max_entries: 2,
            max_retained_bytes: 1 << 20,
        },
        budget,
    )
    .unwrap()
}

fn rms_a59<'a>(
    tables: &cache::SourceTableCache<'a>,
    budget: &'a Budget,
) -> Result<Plan<'a>, Error> {
    let radius = ENERGY_MAX.isqrt() as i64;
    let spec = assume(Kind::Rms, -radius, radius, &GAMMA, &BETA);
    preflight_inner(&spec, inverse_max(WIDTH), Some(ENERGY_MAX))?;
    assert!(WIDTH as u128 * (radius as u128).pow(2) + 1 < 1 << A59);

    let _scratch = budget.reserve(CONSTRUCTION_SCRATCH)?;
    let mut members = allocate(WIDTH, budget)?;
    let mut screened = allocate(WIDTH, budget)?;
    let mut outputs = allocate(WIDTH + 1, budget)?;
    let mut b = Builder::new(
        SOURCE,
        b"generated-only-a59-rms-width896.v1",
        &[BITS; WIDTH],
        budget,
    )?;
    let z50 = b.constant(BITS, 0)?;
    let sign = b.constant(BITS, HALF as u64)?;
    let one59 = b.constant(A59, 1)?;
    let zero59 = b.constant(A59, 0)?;
    let mut denominator = one59;
    for i in 0..WIDTH {
        let x = b.input(i)?;
        let ordered = b.add(x, sign)?;
        let below = b.lt_unsigned(ordered, (HALF - i128::from(radius)) as u64)?;
        let below_upper = b.lt_unsigned(ordered, (HALF + i128::from(radius) + 1) as u64)?;
        let member = b.select(below, z50, below_upper)?;
        members.push(member);
        let kept = b.select(member, x, z50)?;
        screened.push(kept);
        let widened = b.convert(
            kept,
            Operation::SignExtend {
                range: SignedRange::full_ring(BITS)?,
            },
            A59,
        )?;
        let square = b.multiply(widened, widened)?;
        denominator = b.add(denominator, square)?;
    }
    while members.len() > 1 {
        let length = members.len();
        for i in 0..length / 2 {
            members[i] = b.select(members[2 * i], members[2 * i + 1], z50)?;
        }
        if length % 2 != 0 {
            members[length / 2] = members[length - 1];
        }
        members.truncate(length.div_ceil(2));
    }
    let all_members = b.convert(members[0], Operation::ZeroExtend, A59)?;
    let energy_ok = b.lt_unsigned(denominator, HALF as u64)?;
    let valid59 = b.select(all_members, energy_ok, zero59)?;
    let safe_s = b.select(valid59, denominator, one59)?;
    let s = b.narrow(safe_s, BITS)?;
    let valid = b.narrow(valid59, BITS)?;
    let bucket = index(&mut b, s)?;
    let table = b.source_table(tables, cache::Kind::Rsqrt { k: WIDTH })?;
    let inverse = b.lookup(bucket.index, table)?;
    for kept in screened {
        let x = b.select(valid, kept, z50)?;
        let raw = b.multiply(x, inverse)?;
        let q = floor12(&mut b, raw)?;
        let affine = b.mul_public(q, word(4096))?;
        outputs.push(floor12(&mut b, affine)?);
    }
    outputs.push(valid);
    b.finish(&outputs)
}

#[derive(Default)]
struct Price {
    records: usize,
    packets: usize,
    peer_bytes: usize,
    rounds: usize,
    material: usize,
}

impl Price {
    fn add(&mut self, name: &str, plan: &Plan<'_>) {
        // A cross-coordinate row kernel under tensor-v1 is a scalar Plan
        // scheduled by the same Wavefront constructor as the decoder route.
        let wave = wavefront::Schedule::new(plan).unwrap();
        let w = wave.resources();
        let r = plan.resources();
        let transport = plan
            .transport_resources_indexed_file(MATERIAL_WINDOW_RECORDS, r.secret_steps)
            .unwrap();
        let wave_native = r.combined_reservation_bytes + w.additional_reservation_bytes;
        self.records += transport.secret_steps;
        self.packets += transport.cumulative_packet_bytes_per_party_bound;
        self.peer_bytes += w.frame_bytes_per_party;
        self.rounds += w.rounds;
        self.material += r.private_material_bytes_total;
        println!(
            "{name}: native={r:?}, wave={w:?}, transport={transport:?}, wave_native={wave_native}"
        );
    }

    fn show(&self, name: &str, visits: usize) {
        let records = self.records * visits;
        let packets = self.packets * visits;
        let tape_body = packets + 40 * records;
        let guard = ImportGuard::indexed_file_resources(records)
            .unwrap()
            .disk_bytes;
        println!("{name} ({visits} rows): records/holder={records}, packets/holder={packets}, \
                  tape body/holder={tape_body}, standalone guard/holder={guard}, peer bytes/holder={}, \
                  rounds={}, private material both={}", self.peer_bytes * visits, self.rounds * visits,
                 self.material * visits);
    }
}

#[test]
fn quote_exact_a59_rms_generated_row() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let tables = tables(&budget);
    let old_radius = (ENERGY_MAX / WIDTH as u128).isqrt() as i64;
    let old_inputs = [kernels::InputRange {
        min: -(HALF as i64),
        max: HALF as i64 - 1,
    }; WIDTH];
    let mut old = Price::default();
    let mut new = Price::default();
    {
        let (plan, _) = kernels::checked_range_balanced(
            BINDING,
            &old_inputs,
            kernels::InputRange {
                min: -old_radius,
                max: old_radius,
            },
            kernels::RangeFallback::WholeRow,
            &budget,
        )
        .unwrap();
        old.add("old guard", &plan);
    }
    {
        let spec = assume(Kind::Rms, -old_radius, old_radius, &GAMMA, &BETA);
        let plan = compile_cached_with_row_energy(
            SOURCE,
            &spec,
            (old_radius as u128).pow(2) * WIDTH as u128,
            &tables,
        )
        .unwrap();
        old.add("old RMS", &plan);
    }
    {
        let plan = rms_a59(&tables, &budget).unwrap();
        new.add("candidate fused RMS", &plan);
        println!(
            "candidate row temporary registers={CONSTRUCTION_SCRATCH} bytes; source cache={:?}",
            tables.stats()
        );
    }
    {
        let (sticky, _) = kernels::validity_and(BINDING, &budget).unwrap();
        old.add("unchanged sticky validity", &sticky);
        new.add("unchanged sticky validity", &sticky);
    }
    assert_eq!(old.records, 10_137);
    assert_eq!(new.records - old.records, 2 * WIDTH + 5);
    for (label, price) in [("old", old), ("new", new)] {
        for visits in [1, 4, 196] {
            price.show(label, visits);
        }
    }
}

#[test]
fn protected_exact_a59_rms_generated_boundaries() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let tables = tables(&budget);
    let plan = rms_a59(&tables, &budget).unwrap();
    let old_radius = (ENERGY_MAX / WIDTH as u128).isqrt() as i64;
    let mut sparse = [0; WIDTH];
    sparse[0] = -old_radius - 1;
    sparse[1] = 1;
    let mut alias = [0; WIDTH];
    alias[0] = 1 << 25;
    for row in [
        sparse,
        [old_radius + 1; WIDTH],
        [ENERGY_MAX.isqrt() as i64; WIDTH],
        alias,
    ] {
        let energy = 1 + row
            .iter()
            .map(|&x| i128::from(x).pow(2) as u128)
            .sum::<u128>();
        let mut expected = vec![0; WIDTH + 1];
        if energy <= ENERGY_MAX + 1 {
            let (exponent, mantissa, _) = oracle_index(energy as u64);
            let inverse = (((1u128 << 55) * WIDTH as u128)
                / ((128 + u128::from(mantissa)) << exponent))
                .isqrt();
            for (out, x) in expected.iter_mut().zip(row) {
                *out = word((i128::from(x) * inverse as i128).div_euclid(4096) as i64);
            }
            expected[WIDTH] = 1;
        }
        assert_eq!(execute(&plan, &row.map(word)), expected);
    }
}
