//! Local benchmark transport. The client is also the trusted dealer; peer frames
//! pass directly between two workers over their inherited socket pair.
use super::{cache, gates, Context, ImportGuard, Schedule, MASK, RANGE};
use pllm_garble::fusefss_backend::{composition::Event, Budget, Error, MAX_ALLOCATION_BYTES};
use serde_json::json;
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
const TIMEOUT: Duration = Duration::from_secs(30);
type Result<T> = std::result::Result<T, Box<dyn StdError>>;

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

fn context(plan: [u8; 32], session: [u8; 32], first: usize) -> Context {
    Context {
        plan,
        session,
        operation: [3; 32],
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
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let cache = native(cache(&budget))?;
    let scalar = native(gates::silu_cached(RANGE, &cache))?.0;
    let lanes = scalar.tensor_repetition_bound();
    drop(scalar);
    let mut peer_bytes = 0u64;
    for first in (0..count).step_by(lanes) {
        let width = lanes.min(count - first);
        let (input, _) = words(&mut client, width)?;
        let plan = native(
            native(gates::silu_cached(RANGE, &cache))?
                .0
                .repeat_tensor(width),
        )?;
        let schedule = native(Schedule::new(&plan))?;
        let context = context(plan.digest(), session, first);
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
                    send(&mut client, &encode(output.shares()))?;
                    break;
                }
            };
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

pub(super) fn run(inputs: &[i64]) -> Result<()> {
    if inputs.len() > MAX_INPUTS {
        return Err("FuseFSS benchmark input exceeds bound".into());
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
    for channel in &mut workers {
        channel.write_all(&session)?;
        channel.write_all(&(inputs.len() as u32).to_le_bytes())?;
    }
    let budget = native(Budget::new(MAX_ALLOCATION_BYTES))?;
    let cache = native(cache(&budget))?;
    let scalar = native(gates::silu_cached(RANGE, &cache))?.0;
    let lanes = scalar.tensor_repetition_bound();
    drop(scalar);
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut material_bytes = 0;
    let mut share_bytes = 0;
    let mut peer_bytes_bound = 0;
    let mut peer_rounds = 0;
    for (chunk, values) in inputs.chunks(lanes).enumerate() {
        let plan = native(
            native(gates::silu_cached(RANGE, &cache))?
                .0
                .repeat_tensor(values.len()),
        )?;
        let schedule = native(Schedule::new(&plan))?;
        let context = context(plan.digest(), session, chunk * lanes);
        let (mut left, mut right) = (Zeroizing::new(Vec::new()), Zeroizing::new(Vec::new()));
        for &x in values {
            let mut random = [0; 8];
            getrandom::fill(&mut random).map_err(|error| error.to_string())?;
            let share = u64::from_le_bytes(random) & MASK;
            left.push(share);
            right.push((x as u64).wrapping_sub(share) & MASK);
        }
        for (channel, share) in workers.iter_mut().zip([left, right]) {
            share_bytes += send(channel, &encode(&share))?;
        }
        for pc in schedule.material_steps() {
            let material = native(plan.issue_step(pc, context))?;
            for (channel, share) in workers.iter_mut().zip(material) {
                let packet = native(share.export_packet())?;
                channel.write_all(&packet.nonce())?;
                material_bytes += 32 + send(channel, packet.as_bytes())?;
            }
        }
        let (a, a_bytes) = words(&mut workers[0], values.len())?;
        let (b, b_bytes) = words(&mut workers[1], values.len())?;
        share_bytes += a_bytes + b_bytes;
        outputs.extend(
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| x.wrapping_add(y) & MASK),
        );
        let resources = schedule.resources();
        peer_rounds += resources.rounds;
        peer_bytes_bound += 2 * resources.rounds * (4 + resources.largest_frame_bytes);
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
            "seconds": {"process_wall": start.elapsed().as_secs_f64()},
            "client_setup_bytes": 72,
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
