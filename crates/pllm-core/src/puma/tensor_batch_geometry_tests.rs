//! Native-only census. No compiler gathers, cache handoff, or checkpoint I/O.
use super::*;

const LAYERS: usize = 24;
const HEADS: usize = 14;
const MLP_WIDTH: usize = 4864;
const PROMPT: usize = 32;

fn execute(program: &Program, values: &[i64]) -> (Vec<i64>, Traffic, usize) {
    let mut owners = owners(program, values);
    let usage = owners.each_ref().map(Executor::payload_usage);
    let traffic = drive_encoded(&mut owners);
    let output = owners.map(|owner| owner.finish().unwrap().1);
    let clear = clear(&output);
    let peak = usage.iter().map(|u| u.peak_bytes()).max().unwrap();
    assert!(peak + FIXED_RESERVE_BYTES <= program.admitted_bytes());
    drop(output);
    assert!(usage.iter().all(|u| u.live_bytes() == 0));
    (clear, traffic, peak)
}

fn encoded_bytes(traffic: &Traffic) -> usize {
    traffic.directed.iter().flatten().sum()
}

fn wide_guarded_silu(lanes: usize, bounds: Interval) -> Result<Program, Error> {
    // Test-only constructor bypasses the public 128-lane factory limit, not
    // the executor's real expansion, work, or payload admission.
    let mut builder = Builder::row(lanes, bounds)?;
    let result = activation_work::emit(&mut builder, Activation::Silu, bounds, true, false)?;
    builder.finish(result)
}

#[test]
fn guarded_silu_wide_tiles_preserve_each_lane_equation() {
    let bounds = Interval::new(-256 * ONE, 256 * ONE).unwrap();
    let kind = Activation::Silu;
    let baseline = Program::activation_guarded(kind, MAX_TILE_LANES, bounds).unwrap();
    assert_eq!(baseline.work_budget().operations(), 42);

    let values: Vec<_> = (0..512)
        .map(|i| match i % 12 {
            0 => -256 * ONE,
            1..=3 => -8 * ONE + (i % 12) as i64 - 2,
            4..=6 => -4 * ONE + (i % 12) as i64 - 5,
            7..=9 => 4 * ONE + (i % 12) as i64 - 8,
            10 => -1 - i as i64,
            _ => 256 * ONE,
        })
        .collect();
    let run = |program: &Program, input: &[i64]| {
        let (actual, traffic, peak) = execute(program, input);
        assert_eq!(traffic.tapes.len(), 9);
        for (i, (&x, &y)) in input.iter().zip(&actual).enumerate() {
            let expected = if x < -8 * ONE {
                0
            } else if x > 4 * ONE {
                x
            } else {
                oracle(kind, x, traffic.tapes.iter().map(|tape| tape[i]))
            };
            assert_eq!(y, expected, "lane {i}, x={x}");
        }
        (encoded_bytes(&traffic), peak)
    };
    let (serial_bytes, serial_peak) =
        values
            .chunks_exact(MAX_TILE_LANES)
            .fold((0, 0), |(bytes, peak), input| {
                let (tile_bytes, tile_peak) = run(&baseline, input);
                (bytes + tile_bytes, peak.max(tile_peak))
            });
    for lanes in [256, 512] {
        assert!(Program::activation_guarded(kind, lanes, bounds).is_err());
        let wide = wide_guarded_silu(lanes, bounds).unwrap();
        assert_eq!(wide.work_budget().operations(), 42);
        assert_eq!(wide.output_lanes(), lanes);
        assert_eq!(wide.output_bounds(), baseline.output_bounds());
        let (bytes, peak) = run(&wide, &values[..lanes]);
        assert!(peak > serial_peak);
        if lanes == values.len() {
            eprintln!(
                "SiLU 512 lanes, 4x128 -> 1x512: native ops 168 -> 42; \
                 encoded bytes {serial_bytes} -> {bytes}; \
                 max per-party payload peak {serial_peak} -> {peak} bytes"
            );
        }
    }
}

#[test]
fn guarded_silu_refuses_one_lane_past_sign_expansion_limit() {
    assert_eq!(MAX_LANES, 1024);
    let lanes = MAX_LANES / 2 + 1;
    let bounds = Interval::new(-256 * ONE, 256 * ONE).unwrap();
    let mut builder = Builder::row(lanes, bounds).unwrap();
    let output = activation_work::emit(&mut builder, Activation::Silu, bounds, true, false)
        .expect("the recipe emits before native work is tallied");
    // Input fits by itself; finalizing the Sign work needs 2 * 513 lanes.
    assert!(Limits::default().admitted_bytes(lanes).is_ok());
    assert!(WorkBudget::conversion(lanes - 1, true).is_ok());
    assert_eq!(WorkBudget::conversion(lanes, true), Err(Error::Bounds));
    assert!(matches!(builder.finish(output), Err(Error::Bounds)));
}

#[test]
fn certified_softmax_groups_equal_width_causal_rows() {
    let bounds = Interval::new(-256 * ONE, 256 * ONE).unwrap();
    let mut serial = [0; PROMPT + 2];
    let mut grouped = [0; PROMPT + 2];
    for width in 1..=PROMPT + 1 {
        let (single, single_mass) = Program::softmax_certified(1, width, bounds).unwrap();
        let (batch, batch_mass) = Program::softmax_certified(HEADS, width, bounds).unwrap();
        assert_eq!(batch_mass, single_mass);
        serial[width] = HEADS * single.work_budget().operations() as usize;
        grouped[width] = batch.work_budget().operations() as usize;
        assert_eq!(serial[width], HEADS * grouped[width]);
        if ![1, 16, 32, 33].contains(&width) {
            continue;
        }
        let values: Vec<_> = (0..HEADS)
            .flat_map(|head| {
                (0..width).map(move |i| {
                    let lane = (i + head) % width;
                    let delta = [0, -1, -14 * ONE - 1, -14 * ONE, -14 * ONE + 1, -ONE][lane % 6];
                    (head as i64 - 7) * ONE + delta
                })
            })
            .collect();
        let check = |program: &Program, input: &[i64]| {
            let (actual, traffic, peak) = execute(program, input);
            assert_eq!(actual, softmax_oracle(input, width, &traffic.tapes));
            for row in actual.chunks_exact(width) {
                assert!(row.iter().all(|&word| word >= 0));
                assert!(row.iter().map(|&word| word as u64).sum::<u64>() <= batch_mass);
            }
            (encoded_bytes(&traffic), peak)
        };
        let (serial_bytes, serial_peak) =
            values
                .chunks_exact(width)
                .fold((0, 0), |(bytes, peak), input| {
                    let (row_bytes, row_peak) = check(&single, input);
                    (bytes + row_bytes, peak.max(row_peak))
                });
        let (bytes, peak) = check(&batch, &values);
        eprintln!(
            "Softmax {HEADS}x{width}: native ops {} -> {}; \
             encoded bytes {serial_bytes} -> {bytes}; \
             max per-party payload peak {serial_peak} -> {peak} bytes",
            serial[width], grouped[width],
        );
    }
    let project = |per_width: &[usize], reuse_prefill: bool| {
        let second = if reuse_prefill {
            per_width[PROMPT + 1]
        } else {
            per_width[1..=PROMPT + 1].iter().sum()
        };
        LAYERS * (per_width[1..=PROMPT].iter().sum::<usize>() + second)
    };
    let tile_count_128 = MLP_WIDTH.div_ceil(128);
    let tile_count_512 = MLP_WIDTH.div_ceil(512);
    let silu = |tiles, queries| LAYERS * tiles * queries * 42;
    let legacy = (
        silu(tile_count_128, 2 * PROMPT + 1),
        project(&serial, false),
    );
    let batched = (
        silu(tile_count_512, 2 * PROMPT + 1),
        project(&grouped, false),
    );
    // Count only work avoided if a future bound KV handoff reuses prefill.
    let cached = (silu(tile_count_512, PROMPT + 1), project(&grouped, true));
    assert_eq!(legacy, (2_489_760, 1_843_968));
    assert_eq!(batched, (655_200, 131_712));
    assert_eq!(cached, (332_640, 67_032));
    eprintln!(
        "32+2 native geometry only (row-tiled SiLU, softmax): \
         recompute {legacy:?} -> {batched:?}; conditional cached decode {cached:?}"
    );

    // Optimistic lower count if a future lowering packs the complete MLP
    // activation view across row boundaries, with independent epoch tails.
    let flat_silu = |rows: usize| (rows * MLP_WIDTH).div_ceil(512) * LAYERS * 42;
    assert_eq!(flat_silu(PROMPT) + flat_silu(PROMPT + 1), 622_944);
    assert_eq!(flat_silu(PROMPT) + flat_silu(1), 316_512);
}

#[test]
fn checked_range_groups_feed_real_all_valid_without_opening() {
    let incoming = Interval::new(i64::MIN, i64::MAX).unwrap();
    let accepted = Interval::new(-9, 9).unwrap();
    let run = |chunks: usize, input: &[i64]| {
        let lanes = input.len();
        let range = if chunks == 1 {
            Program::checked_range(lanes, incoming, accepted, 0).unwrap()
        } else {
            Program::checked_range_rows(chunks, MAX_TILE_LANES, incoming, accepted, 0).unwrap()
        };
        let all_valid = Program::all_valid(lanes).unwrap();
        let work = range
            .work_budget()
            .checked_add(all_valid.work_budget())
            .unwrap();
        assert_eq!(work.operations(), 98);

        let runtimes = parties(work.limits().unwrap());
        let mut shares = inputs(&runtimes, input).map(Some);
        let mut owners = runtimes.map(|runtime| {
            let i = runtime.party() as usize;
            Executor::new(runtime, range.clone(), shares[i].take().unwrap()).unwrap()
        });
        let usage = owners.each_ref().map(Executor::payload_usage);
        let bytes = encoded_bytes(&drive_encoded(&mut owners));
        let [(a, sa, va), (b, sb, vb), (c, sc, vc)] = owners.map(|o| o.finish_checked().unwrap());

        let mut owners = [(a, va), (b, vb), (c, vc)].map(|(runtime, validity)| {
            Executor::new(runtime, all_valid.clone(), validity).unwrap()
        });
        let bytes = bytes + encoded_bytes(&drive_encoded(&mut owners));
        let combined = owners.map(|o| o.finish().unwrap().1);
        let safe = [sa, sb, sc];

        // Reconstruct only in this test, after the protected reduction finished.
        let is_valid = |x| (-9..=9).contains(&x);
        assert_eq!(
            clear(&safe),
            input
                .iter()
                .map(|&x| if is_valid(x) { x } else { 0 })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            clear(&combined),
            [i64::from(input.iter().copied().all(is_valid))]
        );
        let peak = usage.iter().map(|u| u.peak_bytes()).max().unwrap();
        drop((safe, combined));
        assert!(usage.iter().all(|u| u.live_bytes() == 0));
        (bytes, peak)
    };

    // One complete width-896 RMS input: group 4 + 3 exact 128-lane chunks.
    // Include bad words in only the tail group to catch accidental omission.
    let mut input: Vec<i64> = (0..896).map(|i| i % 19 - 9).collect();
    input[512] = i64::MIN;
    input[895] = i64::MAX;
    assert_eq!(input.len() / MAX_TILE_LANES, 7);
    let (serial_bytes, serial_peak) =
        input
            .chunks_exact(MAX_TILE_LANES)
            .fold((0, 0), |(bytes, peak), chunk| {
                let (chunk_bytes, chunk_peak) = run(1, chunk);
                (bytes + chunk_bytes, peak.max(chunk_peak))
            });
    let (full_bytes, full_peak) = run(4, &input[..512]);
    let (tail_bytes, tail_peak) = run(3, &input[512..]);
    eprintln!(
        "Checked range + all-valid 896 lanes (before sticky): native ops {} -> {}; \
         encoded bytes {serial_bytes} -> {}; \
         max per-party payload peak {serial_peak} -> {} bytes",
        7 * 98,
        2 * 98,
        full_bytes + tail_bytes,
        full_peak.max(tail_peak),
    );
}
