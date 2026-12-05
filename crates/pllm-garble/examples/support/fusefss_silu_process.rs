//! Local benchmark transport. The client is also the trusted dealer; peer frames
//! pass directly between two workers over their inherited socket pair.
use super::{cache, gates, Context, ImportGuard, Schedule, MASK, RANGE};
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use pllm_garble::fusefss_backend::{
    composition::{cache::SourceTableCache, Event, Plan},
    Budget, Error, MAX_ALLOCATION_BYTES,
};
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
type Result<T> = std::result::Result<T, Box<dyn StdError>>;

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
    result.map_err(|error| format!("FuseFSS SiLU: {error:?}").into())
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
    let projection = match read::<1>(&mut client)?[0] {
        0 => None,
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
    let lanes = scalar(&cache, projection.as_ref())?.tensor_repetition_bound();
    let row_len = projection.as_ref().map_or(count, |p| p.lanes);
    let mut peer_bytes = 0u64;
    for row_start in (0..count).step_by(row_len) {
        for offset in (0..row_len).step_by(lanes) {
            let first = row_start + offset;
            let width = lanes.min(row_len - offset);
            let inputs_per_lane = if projection.is_some() { 2 } else { 1 };
            let (input, _) = words(&mut client, width * inputs_per_lane)?;
            let plan = native(scalar(&cache, projection.as_ref())?.repeat_tensor(width))?;
            let schedule = native(Schedule::new(&plan))?;
            let context = context(plan.digest(), session, first, projection.as_ref());
            let mut evaluator = native(schedule.runtime(role, context, &input))?;
            let mut guard = native(ImportGuard::new_indexed(
                plan.resources().secret_steps,
                &budget,
            ))?;
            let mut event = native(evaluator.poll())?;
            loop {
                event = match event {
                    Event::NeedMaterial { pc } => {
                        let nonce = read(&mut client)?;
                        let quote = native(plan.step_transport_resources(pc))?;
                        let packet = receive(&mut client, quote.packet_bytes_bound)?;
                        let material =
                            plan.import_step_bytes(pc, context, role, nonce, &packet, &mut guard);
                        native(evaluator.feed_result(material))?
                    }
                    Event::Frame(frame) => {
                        // Opposite send/receive order avoids full-buffer deadlocks.
                        if role == 0 {
                            peer_bytes += send(&mut peer, frame.as_bytes())? as u64;
                        }
                        let other = receive(&mut peer, schedule.resources().largest_frame_bytes)?;
                        if role == 1 {
                            peer_bytes += send(&mut peer, frame.as_bytes())? as u64;
                        }
                        native(evaluator.advance(&other))?
                    }
                    Event::Output(output) => {
                        if !evaluator.is_consumed() || output.shares().len() != width {
                            return Err("invalid FuseFSS evaluator output".into());
                        }
                        if let Some(p) = &projection {
                            p.accumulate(offset, output.shares(), &mut projected)?;
                        } else {
                            send(&mut client, &encode(output.shares()))?;
                        }
                        break;
                    }
                };
            }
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

pub(super) fn run(inputs: &[i64], gated: Option<(&[i64], &Projection)>) -> Result<()> {
    let projection = gated.map(|(_, p)| p);
    let row_len = projection.map_or(inputs.len(), |p| p.lanes);
    if inputs.is_empty() || inputs.len() > MAX_INPUTS || inputs.len() % row_len != 0 {
        return Err("invalid FuseFSS benchmark input shape".into());
    }
    let start = Instant::now();
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|error| error.to_string())?;
    let (a, a_child) = UnixStream::pair()?;
    let (b, b_child) = UnixStream::pair()?;
    let (a_peer, b_peer) = UnixStream::pair()?;
    let mut worker_a = Worker::spawn("--worker-a", a_child, a_peer)?;
    let mut worker_b = Worker::spawn("--worker-b", b_child, b_peer)?;
    let mut workers = [timed(a)?, timed(b)?];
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
        } else {
            channel.write_all(&[0])?;
        }
    }
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let cache = native(cache(&budget))?;
    let lanes = scalar(&cache, projection)?.tensor_repetition_bound();
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut material_bytes = 0;
    let mut share_bytes = 0;
    let mut peer_bytes_bound = 0;
    let mut peer_rounds = 0;
    let mut dealer_seconds = 0.0;
    for (row, values) in inputs.chunks_exact(row_len).enumerate() {
        for (chunk, values) in values.chunks(lanes).enumerate() {
            let first = row * row_len + chunk * lanes;
            let plan = native(scalar(&cache, projection)?.repeat_tensor(values.len()))?;
            let schedule = native(Schedule::new(&plan))?;
            let context = context(plan.digest(), session, first, projection);
            let (mut left, mut right) = (Zeroizing::new(Vec::new()), Zeroizing::new(Vec::new()));
            for (lane, &gate) in values.iter().enumerate() {
                let up = gated.map(|(up, _)| up[first + lane]);
                for x in std::iter::once(gate).chain(up) {
                    let mut random = [0; 8];
                    getrandom::fill(&mut random).map_err(|error| error.to_string())?;
                    let share = u64::from_le_bytes(random) & MASK;
                    left.push(share);
                    right.push((x as u64).wrapping_sub(share) & MASK);
                }
            }
            for (channel, share) in workers.iter_mut().zip([left, right]) {
                share_bytes += send(channel, &encode(&share))?;
            }
            for pc in schedule.material_steps() {
                let started = Instant::now();
                let material = native(plan.issue_step(pc, context))?;
                let [left, right] = material.map(|share| share.export_packet());
                let packets = [native(left)?, native(right)?];
                dealer_seconds += started.elapsed().as_secs_f64();
                for (channel, packet) in workers.iter_mut().zip(packets) {
                    channel.write_all(&packet.nonce())?;
                    material_bytes += 32 + send(channel, packet.as_bytes())?;
                }
            }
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
    let peer_bytes =
        u64::from_le_bytes(read(&mut workers[0])?) + u64::from_le_bytes(read(&mut workers[1])?);
    if peer_bytes > peer_bytes_bound as u64 {
        return Err("FuseFSS peer traffic exceeded schedule bound".into());
    }
    worker_a.finish()?;
    worker_b.finish()?;
    println!(
        "{}",
        json!({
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
        })
    );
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
