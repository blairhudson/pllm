//! Masked gated SiLU → public-weight projection → residual; GapARS is local-only.
use pllm_garble::masked_wire_reference::{
    self as mw,
    public_projection::{frame_bytes, TiledProjection},
    transport, Layout, MaterialEncoding,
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

#[path = "masked_projection_probe/local_floor.rs"]
mod local_floor;

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Seeded;
const MAX_ROWS: usize = 8;
const GATE_BOUND: u64 = 6;
const UP_BOUND: u64 = 4;
const MASK: u64 = (1 << pllm_core::residual_silu_reference::RING_BITS) - 1;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

type Rows = Vec<Vec<i64>>;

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
    let residual_mode = number(&mut client)?;
    if !(1..=MAX_ROWS).contains(&rows) || residual_mode > 1 {
        return Err("invalid masked projection shape".into());
    }
    let count = native(TiledProjection::coefficient_count(lanes, outputs))?;
    let projection_bytes = native(frame_bytes(outputs))?;
    let mut session = [0; 32];
    client.read_exact(&mut session)?;
    let coefficients = receive(&mut client, count * 8)?
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().expect("eight-byte word")))
        .collect::<Vec<_>>();
    let projection = native(TiledProjection::new(
        lanes,
        outputs,
        &coefficients,
        GATE_BOUND,
        UP_BOUND,
    ))?;
    let mut sent_peer_bytes = 0;
    for row in 0..rows {
        let mut projected =
            native(projection.row(session, (row * lanes) as u64, LAYOUT, MATERIAL))?;
        while let Some((context, width)) = projected.next_tile() {
            let material_bytes = native(transport::material_packet_bytes(width, LAYOUT, MATERIAL))?;
            let peer_bound = native(mw::resources_with_layout(width, LAYOUT))?.peer_frame_bytes;
            let input_len = transport::PACKET_HEADER
                + (2 * width * usize::from(pllm_core::residual_silu_reference::RING_BITS))
                    .div_ceil(8);
            let material = receive(&mut client, material_bytes[usize::from(role)])?;
            let mut party = native(transport::import_party_with_material(
                &material, context, width, LAYOUT, role, MATERIAL,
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
                        native(projected.evaluate_next(output, &correction))?;
                        break;
                    }
                }
            }
        }
        let output = if residual_mode == 1 {
            let addend = receive(&mut client, projection_bytes)?;
            native(projected.finish_masked_with_residual(&addend))?
        } else {
            native(projected.finish_masked())?
        };
        client.write_all(&output)?;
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

fn admit<'a>(
    gate: &Rows,
    up: &Rows,
    weights: &'a [u64],
    outputs: usize,
    residual: Option<&Rows>,
) -> Result<TiledProjection<'a>> {
    let rows = gate.len();
    let lanes = gate.first().map_or(0, Vec::len);
    if !(1..=MAX_ROWS).contains(&rows) || rows != up.len() {
        return Err("invalid gated row count".into());
    }
    let projection = native(TiledProjection::new(
        lanes, outputs, weights, GATE_BOUND, UP_BOUND,
    ))?;
    for (gate, up) in gate.iter().zip(up) {
        native(projection.validate_inputs(gate, up))?;
    }
    if let Some(residual) = residual {
        if residual.len() != rows {
            return Err("invalid residual row count".into());
        }
        for row in residual {
            native(projection.validate_residual(row))?;
        }
    }
    Ok(projection)
}

fn run(
    gate: Rows,
    up: Rows,
    weights: Vec<u64>,
    outputs: usize,
    residual: Option<Rows>,
) -> Result<Value> {
    let projection = admit(&gate, &up, &weights, outputs, residual.as_ref())?;
    let rows = gate.len();
    let lanes = gate[0].len();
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
        for dimension in [rows, lanes, outputs, usize::from(residual.is_some())] {
            worker.write_all(&(dimension as u32).to_le_bytes())?;
        }
        worker.write_all(&session)?;
        worker.write_all(&coefficients)?;
    }
    let mut material_bytes = 0;
    let mut correction_bytes = 0;
    let mut masked_input_bytes = 0;
    let mut residual_bytes = 0;
    let mut dealer_seconds = 0.0;
    let mut released = Vec::with_capacity(rows);
    let projection_bytes = native(frame_bytes(outputs))?;
    let mut peer_rounds = 0;
    let mut expected_bytes = 0;
    for (row, (gate, up)) in gate.into_iter().zip(up).enumerate() {
        let mut released_row =
            native(projection.row(session, (row * lanes) as u64, LAYOUT, MATERIAL))?;
        let mut first = 0;
        while let Some((context, width)) = released_row.next_tile() {
            let end = first + width;
            let issue = Instant::now();
            let (mut client, parties) = native(mw::issue_reference_with_material(
                context, width, LAYOUT, MATERIAL,
            ))?;
            let (input, correction) =
                native(released_row.prepare_next(&mut client, &gate[first..end], &up[first..end]))?;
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
            peer_rounds += LAYOUT.rounds();
            expected_bytes += native(mw::resources_with_layout(width, LAYOUT))?.peer_frame_bytes
                + 8 * LAYOUT.rounds();
            first = end;
        }
        let release = if let Some(residual) = &residual {
            let issue = Instant::now();
            let (release, addend) = native(released_row.prepare_residual(&residual[row]))?;
            dealer_seconds += issue.elapsed().as_secs_f64();
            for worker in &mut workers {
                worker.write_all(&addend)?;
                residual_bytes += addend.len();
            }
            release
        } else {
            native(released_row.finish_release())?
        };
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
    if peer_bytes != expected_bytes as u64 {
        return Err("masked-wire peer frame accounting differs".into());
    }
    Ok(json!({
        "outputs_q24": released,
        "evaluator_processes": processes.len(),
        "max_tile_lanes": mw::MAX_LANES,
        "gate_bound": GATE_BOUND,
        "up_bound": UP_BOUND,
        "peer_rounds": peer_rounds,
        "seconds": {"total": started.elapsed().as_secs_f64(), "client_dealer": dealer_seconds},
        "bytes": {
            "setup_geometry_session_and_public_weights": 2 * (48 + coefficients.len()),
            "dealer_material": material_bytes,
            "dealer_projection_correction": correction_bytes,
            "masked_client_inputs": masked_input_bytes,
            "masked_residual_addends": residual_bytes,
            "projected_client_outputs": 2 * rows * projection_bytes,
            "peer_frames_with_lengths": peer_bytes,
            "telemetry": 16,
        },
        "debug_assertions": cfg!(debug_assertions),
        "masked_residual_add": residual.is_some(),
    }))
}

#[derive(PartialEq, Eq)]
enum Boundary {
    Projection,
    Residual,
    LocalResidualFloor,
}

fn client(boundary: Boundary) -> Result<()> {
    let reader = io::stdin().lock().take(160 << 20);
    let (gate, up, weights, outputs, residual) = if boundary != Boundary::Projection {
        let (gate, up, weights, outputs, residual): (Rows, Rows, Vec<i64>, usize, Rows) =
            serde_json::from_reader(reader)?;
        (gate, up, weights, outputs, Some(residual))
    } else {
        let (gate, up, weights, outputs): (Rows, Rows, Vec<i64>, usize) =
            serde_json::from_reader(reader)?;
        (gate, up, weights, outputs, None)
    };
    let weights = weights
        .into_iter()
        .map(|value| {
            if !(-(1 << 39)..1 << 39).contains(&value) {
                return Err("invalid signed Q12 coefficient");
            }
            Ok(value as u64 & MASK)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let report = match (boundary, residual) {
        (Boundary::LocalResidualFloor, Some(residual)) => {
            local_floor::run(&gate, &up, &weights, outputs, &residual)?
        }
        (Boundary::LocalResidualFloor, None) => return Err("missing residual rows".into()),
        (_, residual) => run(gate, up, weights, outputs, residual)?,
    };
    println!("{report}");
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("0") => worker(0),
        Some("1") => worker(1),
        Some("--masked-residual") => client(Boundary::Residual),
        Some("--local-residual-floor") => client(Boundary::LocalResidualFloor),
        None => client(Boundary::Projection),
        Some(_) => Err("unexpected masked projection argument".into()),
    }
}
