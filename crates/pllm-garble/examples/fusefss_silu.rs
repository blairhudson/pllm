//! Local timing of the production SiLU gate and tensor wavefront.
use pllm_garble::{
    fusefss_backend::{
        composition::{
            cache::{Limits, SourceTableCache, MAX_RETAINED_BYTES},
            gates::{self, InputRange},
            wavefront::Schedule,
            wire::ImportGuard,
            Event,
        },
        Budget, Error as NativeError, MAX_ALLOCATION_BYTES,
    },
    shared_rescale_reference::Context,
};
use serde_json::json;
use std::{
    error::Error,
    ffi::OsStr,
    io,
    time::{Duration, Instant},
};

const MASK: u64 = (1 << 50) - 1;
const RANGE: InputRange = InputRange {
    min: -(1 << 37),
    max: (1 << 37) - 1,
};

#[cfg(unix)]
#[path = "support/fusefss_silu_process.rs"]
mod process;

fn main() -> Result<(), Box<dyn Error>> {
    let mode = std::env::args_os().nth(1);
    #[cfg(unix)]
    if mode.as_deref() == Some(OsStr::new("--worker-a")) {
        return process::worker(0);
    } else if mode.as_deref() == Some(OsStr::new("--worker-b")) {
        return process::worker(1);
    }
    #[cfg(unix)]
    if mode.as_deref() == Some(OsStr::new("--process-projection")) {
        return process::run_projection();
    } else if mode.as_deref() == Some(OsStr::new("--process-attention")) {
        return process::run_attention(false);
    } else if mode.as_deref() == Some(OsStr::new("--process-attention-split")) {
        return process::run_attention(true);
    } else if mode.as_deref() == Some(OsStr::new("--process-round-batch")) {
        let mut args = std::env::args().skip(2);
        let count = args.next().ok_or("missing FuseFSS batch count")?.parse()?;
        let bytes = args.next().ok_or("missing FuseFSS batch byte bound")?.parse()?;
        if args.next().is_some() {
            return Err("unexpected FuseFSS batch argument".into());
        }
        return process::run_round_batch(count, bytes);
    }
    let inputs: Vec<i64> = serde_json::from_reader(io::stdin().lock())?;
    if inputs.is_empty() || inputs.iter().any(|&x| x < RANGE.min || x > RANGE.max) {
        return Err("expected at least one input in the signed38/Q12 SiLU range".into());
    }
    #[cfg(unix)]
    if mode.as_deref() == Some(OsStr::new("--process-workers")) {
        return process::run(&inputs, None);
    }
    if mode.is_some() {
        return Err("unknown FuseFSS SiLU benchmark mode".into());
    }
    run(&inputs, RANGE).map_err(|error| format!("FuseFSS SiLU: {error:?}").into())
}

fn cache(budget: &Budget) -> Result<SourceTableCache<'_>, NativeError> {
    SourceTableCache::new(
        [1; 32],
        Limits {
            max_entries: 1,
            max_retained_bytes: MAX_RETAINED_BYTES,
        },
        budget,
    )
}

fn run(inputs: &[i64], range: InputRange) -> Result<(), NativeError> {
    let budget = Budget::new(MAX_ALLOCATION_BYTES)?;
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut dealer = Duration::ZERO;
    let mut worker_import = Duration::ZERO;
    let mut worker_feed = Duration::ZERO;
    let mut worker_advance = Duration::ZERO;
    let mut material_bytes = 0;
    let mut peer_bytes = 0;
    let mut rounds = 0;
    let mut leaves = 0;
    let start = Instant::now();
    {
        let cache = cache(&budget)?;
        let (scalar, _) = gates::silu_cached(range, &cache)?;
        let lanes = scalar.tensor_repetition_bound();
        drop(scalar);
        for (chunk, values) in inputs.chunks(lanes).enumerate() {
            let (scalar, _) = gates::silu_cached(range, &cache)?;
            let plan = scalar.repeat_tensor(values.len())?;
            let schedule = Schedule::new(&plan)?;
            let context = Context {
                plan: plan.digest(),
                session: [2; 32],
                operation: [3; 32],
                first_tensor_index: (chunk * lanes) as u64,
            };
            let mut left = Vec::with_capacity(values.len());
            let mut right = Vec::with_capacity(values.len());
            for &x in values {
                let mut random = [0u8; 8];
                getrandom::fill(&mut random).map_err(|_| NativeError::Randomness)?;
                let share = u64::from_le_bytes(random) & MASK;
                left.push(share);
                right.push((x as u64).wrapping_sub(share) & MASK);
            }
            let mut a = schedule.runtime(0, context, &left)?;
            let mut b = schedule.runtime(1, context, &right)?;
            let steps = plan.resources().secret_steps;
            let mut a_guard = ImportGuard::new_indexed(steps, &budget)?;
            let mut b_guard = ImportGuard::new_indexed(steps, &budget)?;
            let mut ea = a.poll()?;
            let mut eb = b.poll()?;
            leaves += plan.resources().dcf_evaluations_per_party;
            loop {
                match (ea, eb) {
                    (Event::NeedMaterial { pc }, Event::NeedMaterial { pc: other }) => {
                        assert_eq!(pc, other);
                        let start = Instant::now();
                        let [ma, mb] = plan.issue_step(pc, context)?;
                        let ap = ma.export_packet()?;
                        let bp = mb.export_packet()?;
                        dealer += start.elapsed();
                        material_bytes += ap.as_bytes().len() + bp.as_bytes().len();
                        let start = Instant::now();
                        let ma = plan.import_step(pc, context, 0, ap.nonce(), ap, &mut a_guard)?;
                        let mb = plan.import_step(pc, context, 1, bp.nonce(), bp, &mut b_guard)?;
                        worker_import += start.elapsed();
                        let start = Instant::now();
                        ea = a.feed(ma)?;
                        eb = b.feed(mb)?;
                        worker_feed += start.elapsed();
                    }
                    (Event::Frame(fa), Event::Frame(fb)) => {
                        rounds += 1;
                        peer_bytes += fa.as_bytes().len() + fb.as_bytes().len();
                        let start = Instant::now();
                        ea = a.advance(fb.as_bytes())?;
                        eb = b.advance(fa.as_bytes())?;
                        worker_advance += start.elapsed();
                    }
                    (Event::Output(oa), Event::Output(ob)) => {
                        assert!(a.is_consumed() && b.is_consumed());
                        assert_eq!(oa.shares().len(), values.len());
                        assert_eq!(ob.shares().len(), values.len());
                        outputs.extend(
                            oa.shares()
                                .iter()
                                .zip(ob.shares())
                                .map(|(&x, &y)| x.wrapping_add(y) & MASK),
                        );
                        break;
                    }
                    _ => return Err(NativeError::Context),
                }
            }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
    println!(
        "{}",
        json!({
            "debug_assertions": cfg!(debug_assertions),
            "seconds": {
                "local_total": start.elapsed().as_secs_f64(),
                "dealer_issue_and_export": dealer.as_secs_f64(),
                "both_workers_import": worker_import.as_secs_f64(),
                "both_workers_feed": worker_feed.as_secs_f64(),
                "both_workers_advance": worker_advance.as_secs_f64(),
            },
            "peer_rounds": rounds,
            "peer_frame_bytes": peer_bytes,
            "dealer_packet_bytes": material_bytes,
            "quoted_dcf_evaluations_per_worker": leaves,
            "outputs": outputs,
        })
    );
    Ok(())
}
