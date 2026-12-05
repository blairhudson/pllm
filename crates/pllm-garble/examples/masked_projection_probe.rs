//! Same-host process probe: masked gated SiLU → public-weight projection.
use pllm_garble::masked_wire_reference::{
    self as mw,
    public_projection::{frame_bytes, Projection},
    transport, Context, Layout, MaterialEncoding,
};
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, Read, Write},
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use zeroize::Zeroizing;

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Seeded;
const MAX_ROWS: usize = 8;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn native<T>(result: std::result::Result<T, mw::Error>) -> Result<T> {
    result.map_err(|e| format!("masked projection: {e:?}").into())
}

fn receive(stream: &mut UnixStream, len: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    let mut bytes = Zeroizing::new(vec![0; len]);
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn timed(stream: UnixStream) -> io::Result<UnixStream> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    Ok(stream)
}

fn number(stream: &mut UnixStream) -> io::Result<usize> {
    let mut bytes = [0; 4];
    stream.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

fn context(projection: &Projection<'_>, session: [u8; 32], row: usize, lanes: usize) -> Context {
    Context {
        plan: projection.digest(),
        session,
        operation: [1; 32],
        first_tensor_index: (row * lanes) as u64,
    }
}

fn send_peer(peer: &mut UnixStream, frame: &[u8]) -> io::Result<()> {
    peer.write_all(&(frame.len() as u32).to_le_bytes())?;
    peer.write_all(frame)
}

fn worker(role: u8) -> Result<()> {
    let mut client = timed(UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?))?;
    let mut peer = timed(UnixStream::from(io::stdout().as_fd().try_clone_to_owned()?))?;
    let rows = number(&mut client)?;
    let lanes = number(&mut client)?;
    let outputs = number(&mut client)?;
    if !(1..=MAX_ROWS).contains(&rows) || !(1..=mw::MAX_LANES).contains(&lanes) {
        return Err("invalid masked projection shape".into());
    }
    let projection_bytes = native(frame_bytes(outputs))?;
    let mut session = [0; 32];
    client.read_exact(&mut session)?;
    let coefficients = receive(&mut client, lanes * outputs * 8)?
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().expect("eight-byte word")))
        .collect::<Vec<_>>();
    let projection = native(Projection::new(lanes, outputs, &coefficients))?;
    let material_bytes = native(transport::material_packet_bytes(lanes, LAYOUT, MATERIAL))?;
    let peer_bound = native(mw::resources_with_layout(lanes, LAYOUT))?.peer_frame_bytes;
    let input_len = transport::PACKET_HEADER
        + (2 * lanes * usize::from(pllm_core::residual_silu_reference::RING_BITS)).div_ceil(8);
    let mut sent_peer_bytes = 0;
    for row in 0..rows {
        let material = receive(&mut client, material_bytes[usize::from(role)])?;
        let mut party = native(transport::import_party_with_material(
            &material,
            context(&projection, session, row, lanes),
            lanes,
            LAYOUT,
            role,
            MATERIAL,
        ))?;
        drop(material);
        let correction = receive(&mut client, projection_bytes)?;
        let input = receive(&mut client, input_len)?;
        let mut frame = native(transport::start(&mut party, &input))?;
        loop {
            // Opposite send order also works when frames exceed socket capacity.
            if role == 0 {
                send_peer(&mut peer, &frame)?;
            }
            let size = number(&mut peer)?;
            if !(mw::HEADER..=peer_bound).contains(&size) {
                return Err("invalid masked-wire peer frame length".into());
            }
            let incoming = receive(&mut peer, size)?;
            if role == 1 {
                send_peer(&mut peer, &frame)?;
            }
            sent_peer_bytes += 4 + frame.len();
            match native(party.advance(&incoming))? {
                mw::Step::Send(next) => frame = next,
                mw::Step::Done(output) => {
                    let projected = native(projection.evaluate(output, &correction))?;
                    client.write_all(&projected)?;
                    break;
                }
            }
        }
    }
    client.write_all(&(sent_peer_bytes as u64).to_le_bytes())?;
    Ok(())
}

struct Worker(Child);

impl Worker {
    fn spawn(role: u8, client: UnixStream, peer: UnixStream) -> Result<Self> {
        Ok(Self(
            Command::new(std::env::current_exe()?)
                .arg(role.to_string())
                .stdin(Stdio::from(OwnedFd::from(client)))
                .stdout(Stdio::from(OwnedFd::from(peer)))
                .spawn()?,
        ))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn run(gate: Vec<Vec<i64>>, up: Vec<Vec<i64>>, weights: Vec<u64>, outputs: usize) -> Result<Value> {
    let rows = gate.len();
    let lanes = gate.first().map_or(0, Vec::len);
    if !(1..=MAX_ROWS).contains(&rows) || rows != up.len() {
        return Err("invalid gated row count".into());
    }
    let projection = native(Projection::new(lanes, outputs, &weights))?;
    if gate.iter().chain(&up).any(|row| row.len() != lanes) {
        return Err("invalid gated input width".into());
    }
    let started = Instant::now();
    let (a, child_a) = UnixStream::pair()?;
    let (b, child_b) = UnixStream::pair()?;
    let (peer_a, peer_b) = UnixStream::pair()?;
    let mut processes = [
        Worker::spawn(0, child_a, peer_a)?,
        Worker::spawn(1, child_b, peer_b)?,
    ];
    let mut workers = [timed(a)?, timed(b)?];
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|e| e.to_string())?;
    let coefficients: Vec<_> = weights.iter().flat_map(|word| word.to_le_bytes()).collect();
    for worker in &mut workers {
        for dimension in [rows, lanes, outputs] {
            worker.write_all(&(dimension as u32).to_le_bytes())?;
        }
        worker.write_all(&session)?;
        worker.write_all(&coefficients)?;
    }
    let mut material_bytes = 0;
    let mut correction_bytes = 0;
    let mut masked_input_bytes = 0;
    let mut dealer_seconds = 0.0;
    let mut released = Vec::with_capacity(rows);
    let projection_bytes = native(frame_bytes(outputs))?;
    for (row, (gate, up)) in gate.into_iter().zip(up).enumerate() {
        let issue = Instant::now();
        let (mut client, parties) = native(mw::issue_reference_with_material(
            context(&projection, session, row, lanes),
            lanes,
            LAYOUT,
            MATERIAL,
        ))?;
        let input = native(transport::encode_input(&mut client, &gate, &up))?;
        let (release, correction) = native(client.prepare_public_projection(&projection))?;
        let [left, right] = parties.map(transport::export_party);
        let packets = [native(left)?, native(right)?];
        dealer_seconds += issue.elapsed().as_secs_f64();
        for (worker, material) in workers.iter_mut().zip(packets) {
            worker.write_all(&material)?;
            worker.write_all(&correction)?;
            worker.write_all(&input)?;
            material_bytes += material.len();
            correction_bytes += correction.len();
            masked_input_bytes += input.len();
        }
        let [left, right] = &mut workers;
        let left = receive(left, projection_bytes)?;
        let right = receive(right, projection_bytes)?;
        released.push(native(release.decode(&left, &right))?);
    }
    let mut peer_bytes = 0;
    for (stream, process) in workers.iter_mut().zip(&mut processes) {
        let mut bytes = [0; 8];
        stream.read_exact(&mut bytes)?;
        peer_bytes += u64::from_le_bytes(bytes);
        if !process.0.wait()?.success() {
            return Err("masked projection evaluator failed".into());
        }
    }
    let peer_rounds = rows * LAYOUT.rounds();
    let expected_bytes = rows
        * (native(mw::resources_with_layout(lanes, LAYOUT))?.peer_frame_bytes
            + 8 * LAYOUT.rounds());
    if peer_bytes != expected_bytes as u64 {
        return Err("masked-wire peer frame accounting differs".into());
    }
    Ok(json!({
        "outputs_q24": released,
        "evaluator_processes": processes.len(),
        "peer_rounds": peer_rounds,
        "seconds": {"total": started.elapsed().as_secs_f64(), "client_dealer": dealer_seconds},
        "bytes": {
            "setup_geometry_session_and_public_weights": 2 * (44 + coefficients.len()),
            "dealer_material": material_bytes,
            "dealer_projection_correction": correction_bytes,
            "masked_client_inputs": masked_input_bytes,
            "projected_client_outputs": 2 * rows * projection_bytes,
            "peer_frames_with_lengths": peer_bytes,
            "telemetry": 16,
        },
        "debug_assertions": cfg!(debug_assertions),
    }))
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("0") => worker(0),
        Some("1") => worker(1),
        Some(_) => Err("unexpected masked projection argument".into()),
        None => {
            let request = serde_json::from_reader(io::stdin().lock().take(32 << 20))?;
            let (gate, up, weights, outputs) = serde_json::from_value(request)?;
            println!("{}", run(gate, up, weights, outputs)?);
            Ok(())
        }
    }
}
