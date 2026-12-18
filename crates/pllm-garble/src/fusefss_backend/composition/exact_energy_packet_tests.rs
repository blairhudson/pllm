//! Generated, test-only lowering. No compiler registration or source import.

use super::*;
use crate::fusefss_backend::{
    composition::{cache, kernels, provider::MATERIAL_WINDOW_RECORDS, wavefront},
    wire::ImportGuard,
    MAX_ALLOCATION_BYTES,
};

const WIDTH: usize = 896;
const ENERGY_MAX: u128 = (1 << 49) - 2;
const CONSTRUCTION_SCRATCH: usize = (4 * WIDTH + 1) * size_of::<Value>();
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

fn rms_checked_tree<'a>(
    tables: &cache::SourceTableCache<'a>,
) -> Result<Plan<'a>, Error> {
    let radius = ENERGY_MAX.isqrt() as i64;
    let spec = assume(Kind::Rms, -radius, radius, &GAMMA, &BETA);
    compile_generated_checked_tree(SOURCE, &spec, tables)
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
fn quote_exact_a50_rms_generated_row() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let tables = tables(&budget);
    let old_radius = (ENERGY_MAX / WIDTH as u128).isqrt() as i64;
    let old_inputs = [kernels::InputRange {
        min: -(HALF as i64),
        max: HALF as i64 - 1,
    }; WIDTH];
    let mut old = Price::default();
    let mut new = Price::default();
    let mut certified = Price::default();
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
        let plan = rms_checked_tree(&tables).unwrap();
        new.add("candidate checked-tree RMS", &plan);
        println!(
            "candidate row temporary registers={CONSTRUCTION_SCRATCH} bytes; source cache={:?}",
            tables.stats()
        );
    }
    {
        // Price only: the unconditional producer premise is separate.
        let radius = ENERGY_MAX.isqrt() as i64;
        let spec = assume(Kind::Rms, -radius, radius, &GAMMA, &BETA);
        let plan = compile_cached_with_row_energy(SOURCE, &spec, ENERGY_MAX, &tables).unwrap();
        certified.add("source-certified RMS (conditional price)", &plan);
    }
    {
        let (sticky, _) = kernels::validity_and(BINDING, &budget).unwrap();
        old.add("unchanged sticky validity", &sticky);
        new.add("unchanged sticky validity", &sticky);
    }
    assert_eq!(old.records, 10_137);
    assert_eq!(new.records - old.records, WIDTH + 4 * (WIDTH - 1));
    assert_eq!(certified.records, 3_865);
    assert_eq!(new.packets - old.packets, 3_179_184);
    assert_eq!(new.material - old.material, 5_012_048);
    for (label, price) in [("old", old), ("new", new), ("certified", certified)] {
        for visits in [1, 4, 196] {
            price.show(label, visits);
        }
    }
}

#[test]
fn protected_exact_a50_rms_generated_boundaries() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let tables = tables(&budget);
    let plan = rms_checked_tree(&tables).unwrap();
    let radius = ENERGY_MAX.isqrt() as i64;
    let spec = assume(Kind::Rms, -radius, radius, &GAMMA, &BETA);
    let parallel = compile_parallel_checked_energy_tree(SOURCE, &spec, &tables).unwrap();
    let rounds = |p: &Plan<'_>| wavefront::Schedule::new(p).unwrap().resources().rounds;
    assert!(rounds(&parallel) < rounds(&plan));
    assert_eq!(parallel.resources().secret_steps + 49, plan.resources().secret_steps);
    let old_radius = (ENERGY_MAX / WIDTH as u128).isqrt() as i64;
    let mut sparse = [0; WIDTH];
    sparse[0] = -old_radius - 1;
    sparse[1] = 1;
    let mut alias = [0; WIDTH];
    alias[0] = 1 << 25;
    let mut wrapped_subtrees = [0; WIDTH];
    wrapped_subtrees[..4].copy_from_slice(&[1 << 24, -(1 << 24), 1 << 24, -(1 << 24)]);
    let mut tail_overflow = [0; WIDTH];
    tail_overflow[0] = 1 << 24;
    tail_overflow[WIDTH - 1] = -(1 << 24);
    for row in [
        sparse,
        [old_radius + 1; WIDTH],
        [ENERGY_MAX.isqrt() as i64; WIDTH],
        alias,
        wrapped_subtrees,
        tail_overflow,
        row_with_energy(ENERGY_MAX),
        row_with_energy(ENERGY_MAX + 1),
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
        assert_eq!(execute(&parallel, &row.map(word)), expected);
    }
}

fn row_with_energy(energy: u128) -> [i64; WIDTH] {
    let mut row = [0; WIDTH];
    let mut next = 0;
    for shift in 0..25 {
        for _ in 0..((energy >> (2 * shift)) & 3) {
            row[next] = -(1 << shift);
            next += 1;
        }
    }
    row
}
