//! Local benchmark transport. The client is also the trusted dealer; peer frames
//! pass directly between two workers over their inherited socket pair.
use super::{cache, gates, Context, ImportGuard, Schedule, MASK, RANGE};
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use pllm_garble::fusefss_backend::{
    composition::{
        cache::{Limits, SourceTableCache, MAX_RETAINED_BYTES},
        Event, Plan,
    },
    Budget, Error, MAX_ALLOCATION_BYTES,
};
use pllm_garble::round_batch::Limits as RoundLimits;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error as StdError,
    io::{self, Read, Write},
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use zeroize::Zeroizing;

const MAX_INPUTS: usize = 8 * 8192;
const MAX_COEFFICIENTS: usize = 1 << 23;
const TIMEOUT: Duration = Duration::from_secs(30);
const GATED_RANGE: gates::InputRange = gates::InputRange {
    min: -(128 << 12),
    max: 128 << 12,
};
const MAX_GATED_Q12: u64 = 128 * 128 * 4096;
const ATTENTION_MODE: u8 = 3;
const ATTENTION_SPLIT_MODE: u8 = 4;
const ROUND_BATCH_MODE: u8 = 5;
const SYNTHETIC_INPUTS: [i64; 5] = [-8192, 0, 8192, -1, 4096];
const MAX_ATTENTION_TOKENS: usize = 8;
const MAX_ATTENTION_CHANNELS: usize = 64;
const ATTENTION_SCORE: gates::InputRange = gates::InputRange {
    min: -(4096 << 12),
    max: 4096 << 12,
};
const ATTENTION_VALUE: gates::InputRange = gates::InputRange {
    min: -(32 << 12),
    max: 32 << 12,
};
type Result<T> = std::result::Result<T, Box<dyn StdError>>;

#[derive(Clone, Copy)]
struct BatchOptions {
    max_lanes: usize,
    max_bytes: usize,
}

impl BatchOptions {
    fn new(max_lanes: usize, max_bytes: usize) -> Result<Self> {
        if !(1..=SYNTHETIC_INPUTS.len()).contains(&max_lanes)
            || !(1..=MAX_ALLOCATION_BYTES).contains(&max_bytes)
        {
            return Err("FuseFSS batch limits exceed synthetic envelope".into());
        }
        Ok(Self { max_lanes, max_bytes })
    }

    fn width(self, scalar: Plan<'_>, count: usize) -> Result<(usize, usize)> {
        let cap = self.max_lanes.min(scalar.tensor_repetition_bound());
        let limits = RoundLimits::new(cap, self.max_bytes).map_err(|_| "invalid FuseFSS batch limits")?;
        let singleton = native(scalar.repeat_tensor(1))?;
        let schedule = native(Schedule::new(&singleton))?;
        let per_lane = live_quote(&singleton, &schedule)?;
        let batch = limits
            .next(0..count, |_| Ok(per_lane))
            .map_err(|_| "FuseFSS batch cannot admit one gate")?
            .ok_or("empty FuseFSS batch")?;
        Ok((batch.items.len(), per_lane))
    }
}

fn live_quote(plan: &Plan<'_>, schedule: &Schedule<'_, '_>) -> Result<usize> {
    plan.resources()
        .combined_reservation_bytes
        .checked_add(schedule.resources().additional_reservation_bytes)
        .ok_or_else(|| "FuseFSS batch quote overflow".into())
}

fn admit_batch(plan: &Plan<'_>, schedule: &Schedule<'_, '_>, lanes: usize, per_lane: usize) -> Result<usize> {
    let admitted = lanes.checked_mul(per_lane).ok_or("FuseFSS batch quote overflow")?;
    let quote = live_quote(plan, schedule)?;
    if quote > admitted {
        return Err("FuseFSS tensor exceeds its round-batch quote".into());
    }
    Ok(quote)
}

pub(super) struct Projection {
    lanes: usize,
    outputs: usize,
    coefficients: Vec<u64>,
    split: bool,
    digest: [u8; 32],
}

impl Projection {
    fn coefficient_count(lanes: usize, outputs: usize) -> Result<usize> {
        if !(1..=8192).contains(&lanes) || !(1..=4096).contains(&outputs) {
            return Err("invalid FuseFSS projection shape".into());
        }
        let count = lanes * outputs;
        if count > MAX_COEFFICIENTS {
            return Err("FuseFSS projection exceeds coefficient bound".into());
        }
        Ok(count)
    }

    fn new(lanes: usize, outputs: usize, coefficients: Vec<u64>, split: bool) -> Result<Self> {
        if coefficients.len() != Self::coefficient_count(lanes, outputs)? {
            return Err("invalid FuseFSS projection coefficient count".into());
        }
        let mut sums = vec![0u128; outputs];
        let mut hash = Sha256::new()
            .chain_update(b"pllm.fusefss.gated-public-projection.v1\0")
            .chain_update((lanes as u32).to_le_bytes())
            .chain_update((outputs as u32).to_le_bytes())
            .chain_update([u8::from(split)]);
        for row in coefficients.chunks_exact(outputs) {
            for (&weight, sum) in row.iter().zip(&mut sums) {
                let sign = 1 << 49;
                *sum += ((weight ^ sign) as i64 - sign as i64).unsigned_abs() as u128;
                hash.update(weight.to_le_bytes());
            }
        }
        if sums
            .iter()
            .any(|&sum| sum * u128::from(MAX_GATED_Q12) >= 1 << 49)
        {
            return Err("FuseFSS projection exceeds signed Q24 ring bound".into());
        }
        Ok(Self {
            lanes,
            outputs,
            coefficients,
            split,
            digest: hash.finalize().into(),
        })
    }

    fn accumulate(&self, first: usize, shares: &[u64], projected: &mut [u64]) -> Result<()> {
        let weights =
            &self.coefficients[first * self.outputs..(first + shares.len()) * self.outputs];
        let geometry =
            MatrixGeometry::new(1, shares.len(), self.outputs, MatrixLayout::InputOutput)?;
        accumulate_resident(weights, &[shares], &mut [projected], geometry, &mut || {
            false
        })
        .map_err(|error| format!("FuseFSS public projection: {error:?}").into())
    }
}

pub(super) fn run_projection() -> Result<()> {
    // One signed decimal word costs at most 17 bytes for an admitted weight.
    let (gate, up, lanes, outputs, weights, split): (
        Vec<i64>,
        Vec<i64>,
        usize,
        usize,
        Vec<i64>,
        bool,
    ) = serde_json::from_reader(io::stdin().lock().take(160 << 20))?;
    let low = GATED_RANGE.min..=GATED_RANGE.max;
    if up.len() != gate.len()
        || up.len() > MAX_INPUTS
        || gate.iter().chain(&up).any(|x| !low.contains(x))
        || weights.iter().any(|&x| !(-(1 << 49)..1 << 49).contains(&x))
    {
        return Err("invalid FuseFSS gated projection values".into());
    }
    let coefficients = weights.into_iter().map(|x| x as u64 & MASK).collect();
    let projection = Projection::new(lanes, outputs, coefficients, split)?;
    run(&gate, Some((&up, &projection)))
}

fn scalar<'a>(cache: &SourceTableCache<'a>, projection: Option<&Projection>) -> Result<Plan<'a>> {
    let gate = match projection {
        Some(p) => gates::gated_silu_cached(GATED_RANGE, GATED_RANGE, p.split, cache),
        None => gates::silu_cached(RANGE, cache),
    };
    Ok(native(gate)?.0)
}

fn native<T>(result: std::result::Result<T, Error>) -> Result<T> {
    result.map_err(|error| format!("FuseFSS: {error:?}").into())
}

fn timed(socket: UnixStream) -> io::Result<UnixStream> {
    socket.set_read_timeout(Some(TIMEOUT))?;
    socket.set_write_timeout(Some(TIMEOUT))?;
    Ok(socket)
}

fn read<const N: usize>(stream: &mut UnixStream) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn send(stream: &mut UnixStream, bytes: &[u8]) -> io::Result<usize> {
    let len = u32::try_from(bytes.len()).map_err(io::Error::other)?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(bytes)?;
    Ok(4 + bytes.len())
}

fn receive(stream: &mut UnixStream, bound: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    let len = u32::from_le_bytes(read(stream)?) as usize;
    if len == 0 || len > bound {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid FuseFSS frame size",
        ));
    }
    let mut bytes = Zeroizing::new(vec![0; len]);
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn words(stream: &mut UnixStream, count: usize) -> Result<(Zeroizing<Vec<u64>>, usize)> {
    let bytes = receive(stream, count * 8)?;
    if bytes.len() != count * 8 {
        return Err("invalid FuseFSS share vector size".into());
    }
    let values: Vec<_> = bytes
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().expect("eight-byte word")))
        .collect();
    if values.iter().any(|&word| word > MASK) {
        return Err("invalid FuseFSS share word".into());
    }
    Ok((Zeroizing::new(values), 4 + bytes.len()))
}

fn encode(words: &[u64]) -> Zeroizing<Vec<u8>> {
    Zeroizing::new(words.iter().flat_map(|word| word.to_le_bytes()).collect())
}

fn context(
    plan: [u8; 32],
    session: [u8; 32],
    first: usize,
    projection: Option<&Projection>,
) -> Context {
    Context {
        plan,
        session,
        operation: projection.map_or([3; 32], |p| p.digest),
        first_tensor_index: first as u64,
    }
}

pub(super) fn worker(role: u8) -> Result<()> {
    let mut client = timed(UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?))?;
    let mut peer = timed(UnixStream::from(io::stdout().as_fd().try_clone_to_owned()?))?;
    let session = read(&mut client)?;
    let count = u32::from_le_bytes(read(&mut client)?) as usize;
    if !(1..=MAX_INPUTS).contains(&count) {
        return Err("invalid FuseFSS input count".into());
    }
    let mode = read::<1>(&mut client)?[0];
    if matches!(mode, ATTENTION_MODE | ATTENTION_SPLIT_MODE) {
        return attention_worker(
            role,
            session,
            count,
            mode == ATTENTION_SPLIT_MODE,
            &mut client,
            &mut peer,
        );
    }
    let batch = if mode == ROUND_BATCH_MODE {
        if count != SYNTHETIC_INPUTS.len() {
            return Err("invalid FuseFSS synthetic gate count".into());
        }
        Some(BatchOptions::new(
            u32::from_le_bytes(read(&mut client)?) as usize,
            u32::from_le_bytes(read(&mut client)?) as usize,
        )?)
    } else {
        None
    };
    let projection = match mode {
        0 | ROUND_BATCH_MODE => None,
        mode @ (1 | 2) => {
            let lanes = u32::from_le_bytes(read(&mut client)?) as usize;
            let outputs = u32::from_le_bytes(read(&mut client)?) as usize;
            let n = Projection::coefficient_count(lanes, outputs)?;
            if count % lanes != 0 {
                return Err("incomplete FuseFSS projection row".into());
            }
            let (coefficients, _) = words(&mut client, n)?;
            Some(Projection::new(
                lanes,
                outputs,
                coefficients.to_vec(),
                mode == 2,
            )?)
        }
        _ => return Err("invalid FuseFSS evaluator mode".into()),
    };
    let mut projected = Zeroizing::new(vec![0; projection.as_ref().map_or(0, |p| p.outputs)]);
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let cache = native(cache(&budget))?;
    let (lanes, per_lane) = tile(&cache, projection.as_ref(), batch, count)?;
    let row_len = projection.as_ref().map_or(count, |p| p.lanes);
    let mut peer_bytes = 0u64;
    for row_start in (0..count).step_by(row_len) {
        for offset in (0..row_len).step_by(lanes) {
            let first = row_start + offset;
            let width = lanes.min(row_len - offset);
            let inputs_per_lane = if projection.is_some() { 2 } else { 1 };
            let plan = native(scalar(&cache, projection.as_ref())?.repeat_tensor(width))?;
            let schedule = native(Schedule::new(&plan))?;
            if batch.is_some() {
                admit_batch(&plan, &schedule, width, per_lane)?;
            }
            let (input, _) = words(&mut client, width * inputs_per_lane)?;
            let context = context(plan.digest(), session, first, projection.as_ref());
            peer_bytes += evaluate(
                &plan,
                &schedule,
                &budget,
                context,
                role,
                &input,
                &mut client,
                &mut peer,
                |output, client| {
                    if output.len() != width {
                        return Err("invalid FuseFSS evaluator output".into());
                    }
                    if let Some(p) = &projection {
                        p.accumulate(offset, output, &mut projected)?;
                    } else {
                        send(client, &encode(output))?;
                    }
                    Ok(())
                },
            )?;
        }
        if projection.is_some() {
            for word in projected.iter_mut() {
                *word &= MASK;
            }
            send(&mut client, &encode(&projected))?;
            projected.fill(0);
        }
    }
    client.write_all(&peer_bytes.to_le_bytes())?;
    Ok(())
}

fn evaluate(
    plan: &Plan<'_>,
    schedule: &Schedule<'_, '_>,
    budget: &Budget,
    context: Context,
    role: u8,
    input: &[u64],
    client: &mut UnixStream,
    peer: &mut UnixStream,
    publish: impl FnOnce(&[u64], &mut UnixStream) -> Result<()>,
) -> Result<u64> {
    let mut evaluator = native(schedule.runtime(role, context, input))?;
    let mut guard = native(ImportGuard::new_indexed(
        plan.resources().secret_steps,
        budget,
    ))?;
    let mut event = native(evaluator.poll())?;
    let mut peer_bytes = 0;
    loop {
        event = match event {
            Event::NeedMaterial { pc } => {
                let nonce = read(client)?;
                let quote = native(plan.step_transport_resources(pc))?;
                let packet = receive(client, quote.packet_bytes_bound)?;
                let material =
                    plan.import_step_bytes(pc, context, role, nonce, &packet, &mut guard);
                native(evaluator.feed_result(material))?
            }
            Event::Frame(frame) => {
                // Opposite send/receive order avoids full-buffer deadlocks.
                if role == 0 {
                    peer_bytes += send(peer, frame.as_bytes())? as u64;
                }
                let other = receive(peer, schedule.resources().largest_frame_bytes)?;
                if role == 1 {
                    peer_bytes += send(peer, frame.as_bytes())? as u64;
                }
                native(evaluator.advance(&other))?
            }
            Event::Output(output) => {
                if !evaluator.is_consumed() {
                    return Err("invalid FuseFSS evaluator output".into());
                }
                publish(output.shares(), client)?;
                return Ok(peer_bytes);
            }
        };
    }
}

#[derive(Clone, Copy)]
struct AttentionShape {
    tokens: usize,
    channels: usize,
}

impl AttentionShape {
    fn new(tokens: usize, channels: usize) -> Result<Self> {
        if !(1..=MAX_ATTENTION_TOKENS).contains(&tokens)
            || !(1..=MAX_ATTENTION_CHANNELS).contains(&channels)
        {
            return Err("invalid FuseFSS attention shape".into());
        }
        Ok(Self { tokens, channels })
    }

    fn input_count(self) -> usize {
        self.tokens * (1 + self.channels)
    }

    fn plans(self, budget: &Budget, split: bool) -> Result<Vec<Plan<'_>>> {
        let cache = native(SourceTableCache::new(
            [4; 32],
            Limits {
                max_entries: 3,
                max_retained_bytes: MAX_RETAINED_BYTES,
            },
            budget,
        ))?;
        let scores = [ATTENTION_SCORE; MAX_ATTENTION_TOKENS];
        let active = [true; MAX_ATTENTION_TOKENS];
        let scores = &scores[..self.tokens];
        let active = &active[..self.tokens];
        if split {
            let (softmax, _) = native(gates::softmax_cached(scores, active, &cache))?;
            let (sum, _) = native(gates::weighted_values(
                active,
                self.channels,
                ATTENTION_VALUE,
                budget,
            ))?;
            Ok(vec![softmax, sum])
        } else {
            let (combined, _) = native(gates::attention_value_cached(
                scores,
                active,
                self.channels,
                ATTENTION_VALUE,
                &cache,
            ))?;
            Ok(vec![combined])
        }
    }

    fn context(self, plan: &Plan<'_>, session: [u8; 32]) -> Context {
        Context {
            plan: plan.digest(),
            session,
            operation: Sha256::new()
                .chain_update(b"pllm.fusefss.attention-value-q24.v1\0")
                .chain_update((self.tokens as u32).to_le_bytes())
                .chain_update((self.channels as u32).to_le_bytes())
                .finalize()
                .into(),
            first_tensor_index: 0,
        }
    }
}

fn attention_worker(
    role: u8,
    session: [u8; 32],
    tokens: usize,
    split: bool,
    client: &mut UnixStream,
    peer: &mut UnixStream,
) -> Result<()> {
    let channels = u32::from_le_bytes(read(client)?) as usize;
    let shape = AttentionShape::new(tokens, channels)?;
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let plans = shape.plans(&budget, split)?;
    let (mut input, _) = words(client, shape.input_count())?;
    let mut peer_bytes = 0;
    if let [softmax, _] = plans.as_slice() {
        let schedule = native(Schedule::new(softmax))?;
        let mut probabilities = Zeroizing::new(vec![0; tokens]);
        peer_bytes += evaluate(
            softmax,
            &schedule,
            &budget,
            shape.context(softmax, session),
            role,
            &input[..tokens],
            client,
            peer,
            |output, _| {
                if output.len() != tokens {
                    return Err("invalid FuseFSS probability share length".into());
                }
                probabilities.copy_from_slice(output);
                Ok(())
            },
        )?;
        input[..tokens].copy_from_slice(&probabilities);
    }
    let plan = plans.last().expect("attention builds at least one circuit");
    let schedule = native(Schedule::new(plan))?;
    peer_bytes += evaluate(
        plan,
        &schedule,
        &budget,
        shape.context(plan, session),
        role,
        &input,
        client,
        peer,
        |output, client| {
            if output.len() != channels {
                return Err("invalid FuseFSS context length".into());
            }
            send(client, &encode(output))?;
            Ok(())
        },
    )?;
    client.write_all(&peer_bytes.to_le_bytes())?;
    Ok(())
}

pub(super) fn run_attention(split: bool) -> Result<()> {
    let (scores, values): (Vec<i64>, Vec<Vec<i64>>) =
        serde_json::from_reader(io::stdin().lock().take(16 << 10))?;
    let shape = AttentionShape::new(scores.len(), values.first().map_or(0, Vec::len))?;
    if values.len() != shape.tokens
        || scores
            .iter()
            .any(|x| !(ATTENTION_SCORE.min..=ATTENTION_SCORE.max).contains(x))
        || values.iter().any(|row| {
            row.len() != shape.channels
                || row
                    .iter()
                    .any(|x| !(ATTENTION_VALUE.min..=ATTENTION_VALUE.max).contains(x))
        })
    {
        return Err("invalid FuseFSS attention inputs".into());
    }
    let started = Instant::now();
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let plans = shape.plans(&budget, split)?;
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|error| error.to_string())?;
    let (mut workers, mut processes) = spawn_workers()?;
    let mut client_setup_bytes = 0;
    for channel in &mut workers {
        channel.write_all(&session)?;
        channel.write_all(&(shape.tokens as u32).to_le_bytes())?;
        let mode = if split {
            ATTENTION_SPLIT_MODE
        } else {
            ATTENTION_MODE
        };
        channel.write_all(&[mode])?;
        channel.write_all(&(shape.channels as u32).to_le_bytes())?;
        client_setup_bytes += 41;
    }
    let mut client_share_bytes = send_inputs(
        &mut workers,
        scores.into_iter().chain(values.into_iter().flatten()),
    )?;
    let mut dealer_packet_bytes = 0;
    let mut dealer_issue_seconds = 0.0;
    let mut dealer_material_steps = 0;
    let mut peer_rounds = 0;
    let mut peer_bound = 0;
    for plan in &plans {
        let schedule = native(Schedule::new(plan))?;
        let (bytes, seconds) =
            send_material(&mut workers, plan, &schedule, shape.context(plan, session))?;
        dealer_packet_bytes += bytes;
        dealer_issue_seconds += seconds;
        dealer_material_steps += schedule.material_steps().count();
        let resources = schedule.resources();
        peer_rounds += resources.rounds;
        peer_bound += 2 * resources.rounds * (4 + resources.largest_frame_bytes);
    }
    let mut context = Vec::with_capacity(shape.channels);
    client_share_bytes += release(&mut workers, shape.channels, &mut context)?;
    // Include the two evaluator telemetry words in client traffic.
    client_share_bytes += 16;
    let peer_frame_bytes = finish_workers(&mut workers, &mut processes, peer_bound)?;
    println!(
        "{}",
        json!({
            "context_q24": context,
            "client_setup_bytes": client_setup_bytes,
            "client_share_bytes": client_share_bytes,
            "dealer_packet_bytes": dealer_packet_bytes,
            "dealer_issue_seconds": dealer_issue_seconds,
            "dealer_material_steps": dealer_material_steps,
            "peer_frame_bytes": peer_frame_bytes,
            "peer_rounds": peer_rounds,
            "process_wall_seconds": started.elapsed().as_secs_f64(),
            "evaluator_processes": processes.len(),
        }),
    );
    Ok(())
}

struct Worker(Child);

impl Worker {
    fn spawn(role: &str, client: UnixStream, peer: UnixStream) -> io::Result<Self> {
        Command::new(std::env::current_exe()?)
            .arg(role)
            .stdin(Stdio::from(OwnedFd::from(client)))
            .stdout(Stdio::from(OwnedFd::from(peer)))
            .spawn()
            .map(Self)
    }

    fn finish(&mut self) -> Result<()> {
        if !self.0.wait()?.success() {
            return Err("FuseFSS evaluator process failed".into());
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn_workers() -> Result<([UnixStream; 2], [Worker; 2])> {
    let (a, a_child) = UnixStream::pair()?;
    let (b, b_child) = UnixStream::pair()?;
    let (a_peer, b_peer) = UnixStream::pair()?;
    let worker_a = Worker::spawn("--worker-a", a_child, a_peer)?;
    let worker_b = Worker::spawn("--worker-b", b_child, b_peer)?;
    Ok(([timed(a)?, timed(b)?], [worker_a, worker_b]))
}

fn finish_workers(
    workers: &mut [UnixStream; 2],
    processes: &mut [Worker; 2],
    peer_bytes_bound: usize,
) -> Result<u64> {
    let peer_bytes =
        u64::from_le_bytes(read(&mut workers[0])?) + u64::from_le_bytes(read(&mut workers[1])?);
    if peer_bytes > peer_bytes_bound as u64 {
        return Err("FuseFSS peer traffic exceeded schedule bound".into());
    }
    for process in processes {
        process.finish()?;
    }
    Ok(peer_bytes)
}

fn send_inputs(
    workers: &mut [UnixStream; 2],
    input: impl IntoIterator<Item = i64>,
) -> Result<usize> {
    let (mut left, mut right) = (Zeroizing::new(Vec::new()), Zeroizing::new(Vec::new()));
    for x in input {
        let mut random = [0; 8];
        getrandom::fill(&mut random).map_err(|error| error.to_string())?;
        let share = u64::from_le_bytes(random) & MASK;
        left.push(share);
        right.push((x as u64).wrapping_sub(share) & MASK);
    }
    Ok(send(&mut workers[0], &encode(&left))? + send(&mut workers[1], &encode(&right))?)
}

fn send_material(
    workers: &mut [UnixStream; 2],
    plan: &Plan<'_>,
    schedule: &Schedule<'_, '_>,
    context: Context,
) -> Result<(usize, f64)> {
    let mut bytes = 0;
    let mut seconds = 0.0;
    for pc in schedule.material_steps() {
        let started = Instant::now();
        let material = native(plan.issue_step(pc, context))?;
        let [left, right] = material.map(|share| share.export_packet());
        let packets = [native(left)?, native(right)?];
        seconds += started.elapsed().as_secs_f64();
        for (channel, packet) in workers.iter_mut().zip(packets) {
            channel.write_all(&packet.nonce())?;
            bytes += 32 + send(channel, packet.as_bytes())?;
        }
    }
    Ok((bytes, seconds))
}

fn tile(
    cache: &SourceTableCache<'_>,
    projection: Option<&Projection>,
    batch: Option<BatchOptions>,
    count: usize,
) -> Result<(usize, usize)> {
    let scalar = scalar(cache, projection)?;
    if let Some(batch) = batch {
        batch.width(scalar, count)
    } else {
        Ok((scalar.tensor_repetition_bound(), 0))
    }
}

pub(super) fn run(inputs: &[i64], gated: Option<(&[i64], &Projection)>) -> Result<()> {
    run_gates(inputs, gated, None)
}

pub(super) fn run_round_batch(max_lanes: usize, max_bytes: usize) -> Result<()> {
    let options = BatchOptions::new(max_lanes, max_bytes)?;
    run_gates(&SYNTHETIC_INPUTS, None, Some(options))
}

fn run_gates(
    inputs: &[i64],
    gated: Option<(&[i64], &Projection)>,
    batch: Option<BatchOptions>,
) -> Result<()> {
    let projection = gated.map(|(_, p)| p);
    let row_len = projection.map_or(inputs.len(), |p| p.lanes);
    if inputs.is_empty() || inputs.len() > MAX_INPUTS || inputs.len() % row_len != 0 {
        return Err("invalid FuseFSS benchmark input shape".into());
    }
    let start = Instant::now();
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let cache = native(cache(&budget))?;
    let (lanes, per_lane) = tile(&cache, projection, batch, inputs.len())?;
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|error| error.to_string())?;
    let (mut workers, mut processes) = spawn_workers()?;
    let public_weights = projection.map(|p| encode(&p.coefficients));
    let mut setup_bytes = 0;
    for channel in &mut workers {
        channel.write_all(&session)?;
        channel.write_all(&(inputs.len() as u32).to_le_bytes())?;
        setup_bytes += 37;
        if let Some((p, weights)) = projection.zip(public_weights.as_ref()) {
            channel.write_all(&[if p.split { 2 } else { 1 }])?;
            channel.write_all(&(p.lanes as u32).to_le_bytes())?;
            channel.write_all(&(p.outputs as u32).to_le_bytes())?;
            setup_bytes += 8 + send(channel, weights)?;
        } else if let Some(options) = batch {
            channel.write_all(&[ROUND_BATCH_MODE])?;
            channel.write_all(&(options.max_lanes as u32).to_le_bytes())?;
            channel.write_all(&(options.max_bytes as u32).to_le_bytes())?;
            setup_bytes += 8;
        } else {
            channel.write_all(&[0])?;
        }
    }
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut material_bytes = 0;
    let mut share_bytes = 0;
    let mut peer_bytes_bound = 0;
    let mut peer_rounds = 0;
    let mut dealer_seconds = 0.0;
    let mut peak_live_quote = 0;
    let mut peak_peer_frame = 0;
    let mut tiles = Vec::new();
    for (row, values) in inputs.chunks_exact(row_len).enumerate() {
        for (chunk, values) in values.chunks(lanes).enumerate() {
            let first = row * row_len + chunk * lanes;
            let plan = native(scalar(&cache, projection)?.repeat_tensor(values.len()))?;
            let schedule = native(Schedule::new(&plan))?;
            if batch.is_some() {
                peak_live_quote = peak_live_quote.max(admit_batch(&plan, &schedule, values.len(), per_lane)?);
                peak_peer_frame = peak_peer_frame.max(schedule.resources().largest_frame_bytes);
                tiles.push(values.len());
            }
            let context = context(plan.digest(), session, first, projection);
            let input = values.iter().enumerate().flat_map(|(lane, &gate)| {
                let up = gated.map(|(up, _)| up[first + lane]);
                std::iter::once(gate).chain(up)
            });
            share_bytes += send_inputs(&mut workers, input)?;
            let (bytes, seconds) = send_material(&mut workers, &plan, &schedule, context)?;
            material_bytes += bytes;
            dealer_seconds += seconds;
            if projection.is_none() {
                share_bytes += release(&mut workers, values.len(), &mut outputs)?;
            }
            let resources = schedule.resources();
            peer_rounds += resources.rounds;
            peer_bytes_bound += 2 * resources.rounds * (4 + resources.largest_frame_bytes);
        }
        if let Some(p) = projection {
            share_bytes += release(&mut workers, p.outputs, &mut outputs)?;
        }
    }
    let peer_bytes = finish_workers(&mut workers, &mut processes, peer_bytes_bound)?;
    let mut report = json!({
            "debug_assertions": cfg!(debug_assertions),
            "evaluator_processes": 2,
            "seconds": {"process_wall": start.elapsed().as_secs_f64(), "dealer_issue_and_export": dealer_seconds},
            "client_setup_bytes": setup_bytes,
            "client_telemetry_bytes": 16,
            "client_share_bytes": share_bytes,
            "dealer_packet_bytes": material_bytes,
            "peer_frame_bytes": peer_bytes,
            "peer_rounds": peer_rounds,
            "outputs": outputs,
        });
    if batch.is_some() {
        report["gates_per_batch"] = json!(tiles);
        report["peak_combined_native_live_quote_bytes"] = json!(peak_live_quote);
        report["largest_peer_frame_bound_bytes"] = json!(peak_peer_frame);
        report["singleton_live_quote_bytes"] = json!(per_lane);
    }
    println!("{report}");
    Ok(())
}

fn release(workers: &mut [UnixStream; 2], count: usize, outputs: &mut Vec<u64>) -> Result<usize> {
    let (a, a_bytes) = words(&mut workers[0], count)?;
    let (b, b_bytes) = words(&mut workers[1], count)?;
    outputs.extend(
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| x.wrapping_add(y) & MASK),
    );
    Ok(a_bytes + b_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_batch_peer_cross_context_and_truncation_burn_frontier() {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let tables = cache(&budget).unwrap();
        let plan = scalar(&tables, None).unwrap().repeat_tensor(2).unwrap();
        let schedule = Schedule::new(&plan).unwrap();
        let first = context(plan.digest(), [13; 32], 0, None);
        for (other, truncate) in [
            (context(plan.digest(), [14; 32], 0, None), false),
            (context(plan.digest(), [13; 32], 2, None), false),
            (first, true),
        ] {
            let mut receiver = schedule.runtime(0, first, &[0, 0]).unwrap();
            let mut sender = schedule.runtime(1, other, &[0, 0]).unwrap();
            let mut a = receiver.poll().unwrap();
            let mut b = sender.poll().unwrap();
            while let (Event::NeedMaterial { pc }, Event::NeedMaterial { pc: peer_pc }) = (&a, &b) {
                assert_eq!(pc, peer_pc);
                let [left, paired] = plan.issue_step(*pc, first).unwrap();
                let right = if truncate {
                    paired
                } else {
                    plan.issue_step(*pc, other).unwrap().into_iter().nth(1).unwrap()
                };
                a = receiver.feed(left).unwrap();
                b = sender.feed(right).unwrap();
            }
            let (Event::Frame(_), Event::Frame(peer)) = (a, b) else {
                panic!("expected two-role wavefront");
            };
            let raw = peer.as_bytes();
            let raw = if truncate { &raw[..raw.len() - 1] } else { raw };
            assert!(receiver.advance(raw).is_err());
            assert!(matches!(receiver.poll(), Err(Error::Consumed)));
        }
    }
}
