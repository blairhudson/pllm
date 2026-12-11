use super::*;
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};

#[test]
fn generated_post_norm_gate_up_contracts_all_896_inputs_before_floor() {
    // Independent Q12 terminal oracle from the generated RMSNorm fixture.
    // Build masked words for numerical coverage only; these are not owners.
    let q12 = [-6240i64, 7680, 0, -480, 0, -1, 0, 959];
    let weights = [[3i16, -5, 7, -11], [-13, 17, -19, 23]];
    let ring_mask = (1u64 << OUTPUT_BITS) - 1;
    let mut mask_dot = [0u64; 2];
    let mut word_dot = [0u64; 2];
    let mut first = 0;
    assert_eq!((0..TILES).map(tile_lanes).sum::<usize>(), 896);
    for tile in 0..TILES {
        let lanes = tile_lanes(tile);
        let geometry = MatrixGeometry::new(1, lanes, 1, MatrixLayout::OutputInput).unwrap();
        let mut masks = [0u64; MAX_LANES];
        let mut words = [0u64; MAX_LANES];
        for lane in 0..lanes {
            let index = first + lane;
            let mask = ring_mask - (index as u64 * 123_457);
            masks[lane] = mask;
            words[lane] = mask.wrapping_add(q12[index % q12.len()] as u64) & ring_mask;
        }
        for ((row, mask_out), word_out) in weights.iter().zip(&mut mask_dot).zip(&mut word_dot) {
            let coefficients = [i64::from(row[tile]) as u64; MAX_LANES];
            accumulate_resident(
                &coefficients[..lanes],
                &[&masks[..lanes], &words[..lanes]],
                &mut [
                    std::slice::from_mut(mask_out),
                    std::slice::from_mut(word_out),
                ],
                geometry,
                &mut || false,
            )
            .unwrap();
        }
        first += lanes;
    }
    let q24: [i64; 2] =
        std::array::from_fn(|i| signed_word(word_dot[i].wrapping_sub(mask_dot[i]) & ring_mask));
    // Each eight-lane period sums to 1918, with 32 periods per full tile and
    // 16 in the tail. Omitting the tail changes both outputs.
    assert_eq!(q24, [-30_688, -214_816]);
    assert_eq!(q24.map(|dot| dot.div_euclid(4096)), [-8, -53]);
}

fn signed_word(word: u64) -> i64 {
    let shift = 64 - OUTPUT_BITS;
    ((word << shift) as i64) >> shift
}
