//! Masked gated SiLU → public-weight projection → residual → signed floor → optional row energy.
use pllm_garble::masked_wire_reference::{
    self as mw,
    arithmetic,
    public_projection::{
        frame_bytes,
        residual_floor::{self, row_energy},
        TiledProjection, CHANNEL_BATCH_LIVE_BYTES, MAX_BATCH_ROWS, MAX_BATCH_TILES,
    },
    transport, Layout, MaterialEncoding,
};
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, Read, Write},
    os::fd::AsFd,
    process::{Child, Command, ExitCode, Stdio},
    time::Instant,
};
use zeroize::Zeroizing;

#[path = "masked_projection_probe/local_floor.rs"]
mod local_floor;
#[path = "masked_projection_probe/round_channel.rs"]
mod round_channel;
#[path = "masked_projection_probe/streams.rs"]
mod streams;
use streams::Stream;

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Seeded;
const MAX_ROWS: usize = MAX_BATCH_ROWS;
const ENERGY: usize = 4;
const REJECT_ENERGY: usize = 5;
const GATE_BOUND: u64 = 6;
const UP_BOUND: u64 = 4;
const MASK: u64 = (1 << pllm_core::residual_silu_reference::RING_BITS) - 1;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

type Rows = Vec<Vec<i64>>;

fn native<T>(result: std::result::Result<T, mw::Error>) -> Result<T> {
    result.map_err(|e| format!("masked projection: {e:?}").into())
}

fn receive(stream: &mut Stream, len: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    let mut bytes = Zeroizing::new(vec![0; len]);
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn number(stream: &mut Stream) -> io::Result<usize> {
    let mut bytes = [0; 4];
    stream.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

fn send_peer(peer: &mut Stream, frame: &[u8]) -> io::Result<()> {
    peer.write_all(&(frame.len() as u32).to_le_bytes())?;
    peer.write_all(frame)
}

fn exchange_floor(
    peer: &mut Stream,
    role: u8,
    frame: &[u8],
    exact_len: usize,
) -> io::Result<Zeroizing<Vec<u8>>> {
    if role == 0 {
        send_peer(peer, frame)?;
    }
    if number(peer)? != exact_len {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "residual floor peer length"));
    }
    let incoming = receive(peer, exact_len)?;
    if role == 1 {
        send_peer(peer, frame)?;
    }
    Ok(incoming)
}

fn acknowledge_row(peer: &mut Stream, role: u8) -> io::Result<()> {
    // Role 0 cannot publish if role 1 rejects its last share (or vice versa).
    let ready = [1];
    if role == 0 {
        peer.write_all(&ready)?;
    }
    let mut incoming = [0];
    peer.read_exact(&mut incoming)?;
    if incoming != ready {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "row peer did not finish"));
    }
    if role == 1 {
        peer.write_all(&ready)?;
    }
    Ok(())
}

fn floor_budget() -> Result<arithmetic::Budget> {
    Ok(arithmetic::Budget::new(pllm_types::resource_limits::MAX_ALLOCATION_BYTES)
        .map_err(|e| format!("residual floor budget: {e:?}"))?)
}

// Distinct from generic process failures. Both rejection outcomes are issued
// only after the role's arithmetic budget reaches zero.
#[derive(Clone, Copy)]
#[repr(u8)]
enum WorkerOutcome {
    Complete = 0,
    RejectedFinalFrame = 2,
    PublicationBlocked = 3,
}

fn worker(role: u8, batch: Option<round_channel::Options>, tcp: bool) -> Result<WorkerOutcome> {
    let mut client = Stream::from_fd(io::stdin().as_fd().try_clone_to_owned()?, tcp).timed()?;
    let mut peer = Stream::from_fd(io::stdout().as_fd().try_clone_to_owned()?, tcp).timed()?;
    let rows = number(&mut client)?;
    let lanes = number(&mut client)?;
    let outputs = number(&mut client)?;
    let residual_mode = number(&mut client)?;
    let energy_mode = residual_mode >= ENERGY;
    let reject = matches!(residual_mode, 3 | REJECT_ENERGY);
    if !(1..=MAX_ROWS).contains(&rows) || residual_mode > REJECT_ENERGY || (reject && rows != 1) {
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
    if let Some(batch) = batch {
        return round_channel::evaluate(batch, &projection, session, rows, role, client, peer);
    }
    let budget = floor_budget()?;
    let mut sent_peer_bytes = 0;
    let mut sent_product_bytes = 0;
    let mut sent_product_frames = 0;
    let mut sent_acks = 0;
    for row in 0..rows {
        let mut projected =
            native(projection.row(session, (row * lanes) as u64, LAYOUT, MATERIAL))?;
        while projected.next_tile().is_some() {
            native(projected.evaluate_next_channel(
                role,
                |bytes| client.read_exact(bytes).map_err(|_| mw::Error::Context),
                |frame, peer_bound| {
                    let mut exchange = || {
                        // Opposite send order also works above socket capacity.
                        if role == 0 {
                            send_peer(&mut peer, frame)?;
                        }
                        let size = number(&mut peer)?;
                        if !(mw::HEADER..=peer_bound).contains(&size) {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "projection peer length"));
                        }
                        let incoming = receive(&mut peer, size)?;
                        if role == 1 {
                            send_peer(&mut peer, frame)?;
                        }
                        sent_peer_bytes += 4 + frame.len();
                        Ok(incoming)
                    };
                    exchange().map_err(|_| mw::Error::Context)
                },
            ))?;
        }
        let output = if residual_mode >= 2 {
            let addend = receive(&mut client, projection_bytes)?;
            let (mut exchanges, _) = native(residual_floor::channel_peer_cost(outputs))?;
            if energy_mode {
                exchanges += outputs.div_ceil(mw::MAX_LANES);
            }
            let mut round = 0;
            let mut completed_round = 0;
            let read = |bytes: &mut [u8]| client.read_exact(bytes).map_err(|_| arithmetic::Error::Context);
            let exchange = |frame: &[u8], exact_len| {
                round += 1;
                let incoming = if reject && role == 0 && round == exchanges {
                    let mut bad = Zeroizing::new(frame.to_vec());
                    // Corrupt binding on the final share frame.
                    bad[8] ^= 1;
                    exchange_floor(&mut peer, role, &bad, exact_len)
                } else {
                    exchange_floor(&mut peer, role, frame, exact_len)
                };
                sent_peer_bytes += 4 + frame.len();
                if energy_mode && round % 3 == 0 {
                    sent_product_bytes += 4 + frame.len();
                    sent_product_frames += 1;
                }
                if incoming.is_ok() {
                    completed_round = round;
                }
                incoming.map_err(|_| mw::Error::Context)
            };
            let result = if energy_mode {
                projected.evaluate_channel_energy(role, &addend, &budget, read, exchange)
            } else {
                projected.evaluate_channel_floor(role, &addend, &budget, read, exchange)
            };
            if budget.used_bytes() != 0 {
                return Err("residual floor evaluator left material live".into());
            }
            let stage = if energy_mode { "row energy" } else { "residual floor" };
            if reject && role == 1 && completed_round == exchanges
                && matches!(&result, Err(mw::Error::Context))
            {
                return Ok(WorkerOutcome::RejectedFinalFrame);
            }
            let output = result.map_err(|e| format!("{stage} role {role} exchange {round}/{exchanges}: {e:?}; material retired"))?;
            if let Err(error) = acknowledge_row(&mut peer, role) {
                drop(output);
                if reject && role == 0 && completed_round == exchanges
                    && matches!(
                        error.kind(),
                        io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe
                            | io::ErrorKind::ConnectionReset
                    )
                {
                    return Ok(WorkerOutcome::PublicationBlocked);
                }
                return Err(error.into());
            }
            sent_peer_bytes += 1;
            sent_acks += 1;
            output
        } else if residual_mode == 1 {
            let addend = receive(&mut client, projection_bytes)?;
            Zeroizing::new(native(projected.finish_masked_with_residual(&addend))?)
        } else {
            Zeroizing::new(native(projected.finish_masked())?)
        };
        client.write_all(&output)?;
    }
    client.write_all(&(sent_peer_bytes as u64).to_le_bytes())?;
    if energy_mode {
        for count in [sent_product_bytes, sent_product_frames, sent_acks] {
            client.write_all(&(count as u64).to_le_bytes())?;
        }
    }
    Ok(WorkerOutcome::Complete)
}

struct Worker(Child);

impl Worker {
    fn spawn(
        role: u8,
        client: Stream,
        peer: Stream,
        batch: Option<round_channel::Options>,
        tcp: bool,
    ) -> Result<Self> {
        let mut command = Command::new(std::env::current_exe()?);
        command.arg(role.to_string());
        command.env_remove(streams::LINK_CONTROL);
        if tcp {
            command.arg("--probe-tcp");
        }
        if let Some(batch) = batch {
            command.args([batch.flag(), &batch.width.to_string()]);
        }
        Ok(Self(command
            .stdin(Stdio::from(client.into_fd()))
            .stdout(Stdio::from(peer.into_fd()))
            .spawn()?))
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
    boundary: Boundary,
    batch: Option<round_channel::Options>,
    tcp_links: Option<streams::Links>,
) -> Result<Value> {
    let projection = admit(&gate, &up, &weights, outputs, residual.as_ref())?;
    let rows = gate.len();
    let lanes = gate[0].len();
    if let Some(options) = batch {
        if boundary != Boundary::Projection {
            return Err("round batching requires the independent projection boundary".into());
        }
        native(projection.channel_schedule(rows, LAYOUT, MATERIAL, options.width))?;
    }
    let mode = match boundary {
        Boundary::Projection => 0,
        Boundary::Residual => 1,
        Boundary::ChannelResidualFloor => 2,
        Boundary::RejectFloor => 3,
        Boundary::ChannelEnergy => ENERGY,
        Boundary::RejectEnergy => REJECT_ENERGY,
        Boundary::LocalResidualFloor => return Err("invalid process boundary".into()),
    };
    let energy_mode = mode >= ENERGY;
    let reject = matches!(mode, 3 | REJECT_ENERGY);
    if reject && rows != 1 {
        return Err("late frame check requires exactly one row".into());
    }
    if mode >= 2 {
        for row in residual.as_ref().ok_or("missing residual rows")? {
            if energy_mode {
                native(projection.validate_row_energy(row))?;
            } else {
                native(projection.validate_residual_floor(row))?;
            }
        }
    }
    let started = Instant::now();
    let tcp = tcp_links.is_some();
    let [[a, child_a], [b, child_b], [peer_a, peer_b]] = match tcp_links {
        Some(links) => links,
        None => streams::local_links()?,
    };
    let mut processes = [
        Worker::spawn(0, child_a, peer_a, batch, tcp)?,
        Worker::spawn(1, child_b, peer_b, batch, tcp)?,
    ];
    let pids = processes.each_ref().map(|worker| worker.0.id());
    let mut workers = [a.timed()?, b.timed()?];
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|e| e.to_string())?;
    let coefficients: Vec<_> = weights.iter().flat_map(|word| word.to_le_bytes()).collect();
    for worker in &mut workers {
        for dimension in [rows, lanes, outputs, mode] {
            worker.write_all(&(dimension as u32).to_le_bytes())?;
        }
        worker.write_all(&session)?;
        worker.write_all(&coefficients)?;
    }
    if let Some(batch) = batch {
        return round_channel::issue_and_release(
            batch, &projection, session, &gate, &up, outputs, coefficients.len(),
            &mut workers, &mut processes, pids, started, tcp,
        );
    }
    let mut material_bytes = 0;
    let mut correction_bytes = 0;
    let mut masked_input_bytes = 0;
    let mut residual_bytes = 0;
    let mut floor_material_bytes = 0;
    let mut floor_peer_bytes = 0;
    let mut product_material_bytes = 0;
    let mut product_material_packets = 0;
    let mut expected_product_bytes = 0;
    let budget = floor_budget()?;
    let mut dealer_seconds = 0.0;
    let mut released = Vec::with_capacity(rows);
    let mut energies = Vec::with_capacity(rows);
    let projection_bytes = native(frame_bytes(outputs))?;
    let output_bytes = if energy_mode { native(frame_bytes(1))? } else { projection_bytes };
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
        if mode >= 2 {
            let issue = Instant::now();
            let residual = residual.as_ref().ok_or("missing residual rows")?;
            let (rounds, bytes) = native(residual_floor::channel_peer_cost(outputs))?;
            peer_rounds += rounds + 1;
            floor_peer_bytes += 2 * (bytes + 4 * rounds);
            if energy_mode {
                let row_energy::Material { addend, tiles, release } =
                    native(released_row.prepare_channel_energy(&residual[row], &budget))?;
                dealer_seconds += issue.elapsed().as_secs_f64();
                for worker in &mut workers {
                    worker.write_all(&addend)?;
                    residual_bytes += addend.len();
                }
                for (tile, start) in tiles.into_iter().zip((0..outputs).step_by(mw::MAX_LANES)) {
                    let cost = native(row_energy::tile_cost((outputs - start).min(mw::MAX_LANES)))?;
                    for (worker, packet) in workers.iter_mut().zip(tile.floor) {
                        worker.write_all(packet.as_bytes())?;
                        floor_material_bytes += packet.as_bytes().len();
                    }
                    for (worker, packet) in workers.iter_mut().zip(tile.product) {
                        if packet.as_bytes().len() != cost.material_bytes {
                            return Err("row energy dealer packet accounting differs".into());
                        }
                        worker.write_all(packet.as_bytes())?;
                        product_material_bytes += packet.as_bytes().len();
                        product_material_packets += 1;
                    }
                    peer_rounds += 1;
                    expected_product_bytes += 2 * (cost.peer_bytes + 4);
                }
                if reject {
                    drop(release);
                    return check_late_rejection(&mut workers, &mut processes, pids, &budget);
                }
                let [left, right] = &mut workers;
                let left = receive(left, output_bytes)?;
                let right = receive(right, output_bytes)?;
                energies.push(native(release.decode(&left, &right))?);
                if budget.used_bytes() != 0 {
                    return Err("row energy dealer left material live".into());
                }
                continue;
            }
            let residual_floor::ChannelMaterial { addend, packets: [left, right], release } =
                native(released_row.prepare_channel_floor(&residual[row], &budget))?;
            dealer_seconds += issue.elapsed().as_secs_f64();
            for worker in &mut workers {
                worker.write_all(&addend)?;
                residual_bytes += addend.len();
            }
            // Interleave packet writes by tile so neither child's dealer
            // socket can fill while that child waits for its peer.
            for (left, right) in left.into_iter().zip(right) {
                for (worker, packet) in workers.iter_mut().zip([left, right]) {
                    worker.write_all(packet.as_bytes())?;
                    floor_material_bytes += packet.as_bytes().len();
                }
            }
            if reject {
                drop(release);
                return check_late_rejection(&mut workers, &mut processes, pids, &budget);
            }
            let [left, right] = &mut workers;
            let left = receive(left, projection_bytes)?;
            let right = receive(right, projection_bytes)?;
            released.push(native(release.decode(&left, &right))?);
            if budget.used_bytes() != 0 {
                return Err("residual floor dealer left material live".into());
            }
            floor_peer_bytes += 2; // Preserve legacy accounting, including bilateral barrier.
            continue;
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
    let mut product_peer_bytes = 0;
    let mut product_peer_frames = 0;
    let mut ack_bytes = 0;
    for (stream, process) in workers.iter_mut().zip(&mut processes) {
        peer_bytes += telemetry(stream)?;
        if energy_mode {
            product_peer_bytes += telemetry(stream)?;
            product_peer_frames += telemetry(stream)?;
            ack_bytes += telemetry(stream)?;
        }
        if !process.0.wait()?.success() {
            return Err("masked projection evaluator failed".into());
        }
    }
    if peer_bytes != (expected_bytes + floor_peer_bytes) as u64 + product_peer_bytes + ack_bytes
        || (energy_mode && (product_peer_bytes != expected_product_bytes as u64
            || product_peer_frames != product_material_packets as u64 || ack_bytes != 2 * rows as u64))
    {
        return Err("masked-wire peer frame accounting differs".into());
    }
    let mut report = json!({
        "evaluator_processes": processes.len(),
        "evaluator_pids": pids,
        "dealer_pid": std::process::id(),
        "max_tile_lanes": mw::MAX_LANES,
        "gate_bound": GATE_BOUND,
        "up_bound": UP_BOUND,
        "peer_rounds": peer_rounds,
        "seconds": {"total": started.elapsed().as_secs_f64(), "client_dealer": dealer_seconds},
        "bytes": {
            "setup_geometry_session_and_public_weights": 2 * (48 + coefficients.len()),
            "dealer_material": material_bytes,
            "dealer_projection_correction": correction_bytes,
            "dealer_residual_floor_material": floor_material_bytes,
            "masked_client_inputs": masked_input_bytes,
            "masked_residual_addends": residual_bytes,
            "projected_client_outputs": 2 * rows * output_bytes,
            "peer_frames_with_lengths": peer_bytes,
            "telemetry": if energy_mode { 64 } else { 16 },
        },
        "debug_assertions": cfg!(debug_assertions),
        "masked_residual_add": residual.is_some(),
    });
    if energy_mode {
        report["bytes"]["dealer_row_energy_material"] = json!(product_material_bytes);
        report["row_energies_q24"] = json!(energies);
        report["output_ring_bits"] = json!(residual_floor::OUTPUT_BITS);
        report["residual_floor_peer_bytes"] = json!(floor_peer_bytes);
        report["row_energy"] = json!({
            "dealer_packets": product_material_packets,
            "peer_frames": product_peer_frames,
            "peer_bytes_with_lengths": product_peer_bytes,
            "publish_ack_bytes": ack_bytes,
            "squared_lanes": rows * outputs,
            "role_product_evaluations": 2 * rows * outputs,
        });
        report["execution"] = json!("separate_process_reference");
    } else if mode == 2 {
        report["outputs_q12"] = json!(released);
        report["output_ring_bits"] = json!(residual_floor::OUTPUT_BITS);
        report["residual_floor_peer_bytes"] = json!(floor_peer_bytes);
        report["execution"] = json!("separate_process_reference");
    } else {
        report["outputs_q24"] = json!(released);
    }
    Ok(report)
}

fn telemetry(stream: &mut Stream) -> io::Result<u64> {
    let mut bytes = [0; 8];
    stream.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn check_late_rejection(
    workers: &mut [Stream; 2],
    processes: &mut [Worker; 2],
    pids: [u32; 2],
    budget: &arithmetic::Budget,
) -> Result<Value> {
    if budget.used_bytes() != 0 {
        return Err("late rejection left dealer material live".into());
    }
    verify_no_publication(workers, processes)?;
    Ok(json!({
        "late_peer_frame_rejected": true,
        "evaluator_pids": pids,
        "dealer_pid": std::process::id(),
        "result_bytes": 0,
        "dealer_budget_bytes_after_rejection": budget.used_bytes(),
        "evaluator_retirement": [
            {"role": 0, "terminal": "publication_blocked", "budget_bytes": 0},
            {"role": 1, "terminal": "final_frame_rejected", "budget_bytes": 0},
        ],
    }))
}

fn verify_no_publication(workers: &mut [Stream; 2], processes: &mut [Worker; 2]) -> Result<()> {
    let outcomes = [WorkerOutcome::PublicationBlocked, WorkerOutcome::RejectedFinalFrame];
    for (role, ((worker, process), outcome)) in
        workers.iter_mut().zip(processes).zip(outcomes).enumerate()
    {
        if worker.read(&mut [0])? != 0 {
            return Err(format!("late rejected frame released bytes from role {role}").into());
        }
        let status = process.0.wait()?;
        if status.code() != Some(i32::from(outcome as u8)) {
            return Err(format!("unexpected late rejection status from role {role}: {status}").into());
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
enum Boundary {
    Projection,
    Residual,
    LocalResidualFloor,
    ChannelResidualFloor,
    RejectFloor,
    ChannelEnergy,
    RejectEnergy,
}

fn client(boundary: Boundary, batch: Option<round_channel::Options>) -> Result<()> {
    let tcp_links = match (batch, std::env::var_os(streams::LINK_CONTROL)) {
        (Some(options), Some(path)) if options.flag() == "--round-batch" => {
            Some(streams::tcp_links(path)?)
        }
        _ => None,
    };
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
    let report = match boundary {
        Boundary::LocalResidualFloor => {
            let residual = residual.ok_or("missing residual rows")?;
            local_floor::run(&gate, &up, &weights, outputs, &residual)?
        }
        _ => run(gate, up, weights, outputs, residual, boundary, batch, tcp_links)?,
    };
    println!("{report}");
    Ok(())
}

fn main() -> Result<ExitCode> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let worker_exit = |role, args: &[&str]| {
        let (tcp, args) = match args {
            ["--probe-tcp", "--round-batch", _] => (true, &args[1..]),
            _ => (false, args),
        };
        worker(role, round_channel::Options::parse(args)?, tcp)
            .map(|outcome| ExitCode::from(outcome as u8))
    };
    match args.as_slice() {
        ["0", rest @ ..] => return worker_exit(0, rest),
        ["1", rest @ ..] => return worker_exit(1, rest),
        ["--masked-residual"] => client(Boundary::Residual, None),
        ["--local-residual-floor"] => client(Boundary::LocalResidualFloor, None),
        ["--masked-residual-floor"] => client(Boundary::ChannelResidualFloor, None),
        ["--reject-late-floor-frame"] => client(Boundary::RejectFloor, None),
        ["--masked-row-energy"] => client(Boundary::ChannelEnergy, None),
        ["--reject-late-energy-frame"] => client(Boundary::RejectEnergy, None),
        [] | ["--round-batch" | "--reject-late-projection-frame", _] => {
            client(Boundary::Projection, round_channel::Options::parse(&args)?)
        }
        _ => Err("unexpected masked projection argument".into()),
    }?;
    Ok(ExitCode::SUCCESS)
}
