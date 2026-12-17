use super::*;

#[derive(Clone, Copy)]
pub(super) struct Options {
    pub width: usize,
    reject: bool,
}

impl Options {
    pub fn parse(args: &[&str]) -> Result<Option<Self>> {
        match *args {
            [] => Ok(None),
            [flag @ ("--round-batch" | "--reject-late-projection-frame"), width] => {
                let width = width.parse()?;
                if !(1..=MAX_BATCH_TILES).contains(&width) {
                    return Err("invalid round batch width".into());
                }
                Ok(Some(Self {
                    width,
                    reject: flag == "--reject-late-projection-frame",
                }))
            }
            _ => Err("unexpected round batch arguments".into()),
        }
    }

    pub fn flag(self) -> &'static str {
        if self.reject {
            "--reject-late-projection-frame"
        } else {
            "--round-batch"
        }
    }
}

pub(super) fn evaluate(
    options: Options,
    projection: &TiledProjection<'_>,
    session: [u8; 32],
    rows: usize,
    role: u8,
    mut client: Stream,
    mut peer: Stream,
) -> Result<WorkerOutcome> {
    let schedule = native(projection.channel_schedule(rows, LAYOUT, MATERIAL, options.width))?;
    let mut channel = native(projection.projection_channel(
        session,
        rows,
        LAYOUT,
        MATERIAL,
        options.width,
        role,
    ))?;
    let mut first = 0;
    let mut counts = [0_u64; 3];
    while let Some(batch) = native(schedule.next(first))? {
        let final_batch = schedule.tile(batch.tiles.end).is_none();
        let mut exchanges = 0;
        let result = channel.evaluate_next(
            |bytes| client.read_exact(bytes).map_err(|_| mw::Error::Context),
            |outgoing, incoming| {
                let mut exchange = || -> io::Result<()> {
                    if role == 0 {
                        if options.reject && final_batch && exchanges + 1 == LAYOUT.rounds() {
                            let (_, lanes) =
                                schedule.tile(batch.tiles.end - 1).expect("final tile");
                            // The final protocol phase is one ring word per lane.
                            let size = mw::HEADER
                                + (lanes.len()
                                    * pllm_core::residual_silu_reference::RING_BITS as usize)
                                    .div_ceil(8);
                            let mut corrupt = Zeroizing::new(outgoing.to_vec());
                            let binding = corrupt.len() - size + 8;
                            corrupt[binding] ^= 1;
                            peer.write_all(&corrupt)?;
                        } else {
                            peer.write_all(outgoing)?;
                        }
                    }
                    peer.read_exact(incoming)?;
                    if role == 1 {
                        peer.write_all(outgoing)?;
                    }
                    counts[0] += outgoing.len() as u64;
                    counts[1] += 1;
                    exchanges += 1;
                    Ok(())
                };
                exchange().map_err(|_| mw::Error::Context)
            },
        );
        if options.reject
            && role == 1
            && final_batch
            && exchanges == LAYOUT.rounds()
            && matches!(result, Err(mw::Error::Context))
        {
            if !matches!(channel.finish(), Err(mw::Error::Consumed)) {
                return Err("rejected projection retained publication authority".into());
            }
            return Ok(WorkerOutcome::RejectedFinalFrame);
        }
        if native(result)?.as_ref() != Some(&batch) {
            return Err("projection batch schedule diverged".into());
        }
        counts[2] += batch.logical_exchanges as u64;
        first = batch.tiles.end;
    }
    let output = native(channel.finish())?.into_iter().map(Zeroizing::new);
    if let Err(error) = acknowledge_row(&mut peer, role) {
        if options.reject
            && role == 0
            && matches!(
                error.kind(),
                io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
            )
        {
            return Ok(WorkerOutcome::PublicationBlocked);
        }
        return Err(error.into());
    }
    for row in output {
        client.write_all(&row)?;
    }
    for count in counts {
        client.write_all(&count.to_le_bytes())?;
    }
    Ok(WorkerOutcome::Complete)
}

pub(super) fn issue_and_release(
    options: Options,
    projection: &TiledProjection<'_>,
    session: [u8; 32],
    gate: &Rows,
    up: &Rows,
    outputs: usize,
    coefficient_bytes: usize,
    workers: &mut [Stream; 2],
    processes: &mut [Worker; 2],
    pids: [u32; 2],
    started: Instant,
    tcp: bool,
) -> Result<Value> {
    let rows = gate.len();
    let lanes = gate[0].len();
    let schedule = native(projection.channel_schedule(rows, LAYOUT, MATERIAL, options.width))?;
    let mut issuer = (0..rows)
        .map(|row| native(projection.row(session, (row * lanes) as u64, LAYOUT, MATERIAL)))
        .collect::<Result<Vec<_>>>()?;
    let mut first = 0;
    let mut material_bytes = 0;
    let mut correction_bytes = 0;
    let mut input_bytes = 0;
    let mut peer_bytes = 0;
    let mut waits = 0;
    let mut logical_exchanges = 0;
    let mut peak_live_bytes = 0;
    let mut batch_sizes = Vec::new();
    let mut dealer_seconds = 0.0;
    while let Some(batch) = native(schedule.next(first))? {
        for index in batch.tiles.clone() {
            let (row, lanes) = schedule.tile(index).ok_or("missing projection tile")?;
            let (context, width) = issuer[row].next_tile().ok_or("missing issuer tile")?;
            if width != lanes.len() {
                return Err("issuer tile shape differs".into());
            }
            let issue = Instant::now();
            let (mut client, parties) = native(mw::issue_reference_with_material(
                context, width, LAYOUT, MATERIAL,
            ))?;
            let (input, correction) = native(issuer[row].prepare_next(
                &mut client,
                &gate[row][lanes.clone()],
                &up[row][lanes],
            ))?;
            let [left, right] = parties.map(transport::export_party);
            let packets = [native(left)?, native(right)?];
            dealer_seconds += issue.elapsed().as_secs_f64();
            for (worker, packet) in workers.iter_mut().zip(packets) {
                worker.write_all(&packet)?;
                worker.write_all(&correction)?;
                worker.write_all(&input)?;
                material_bytes += packet.len();
                correction_bytes += correction.len();
                input_bytes += input.len();
            }
        }
        peer_bytes += batch.bilateral_peer_bytes;
        waits += batch.sequential_waits;
        logical_exchanges += batch.logical_exchanges;
        peak_live_bytes = peak_live_bytes.max(batch.live_bytes);
        batch_sizes.push(batch.tiles.len());
        first = batch.tiles.end;
    }
    let releases = issuer
        .into_iter()
        .map(|row| native(row.finish_release()))
        .collect::<Result<Vec<_>>>()?;
    if options.reject {
        drop(releases);
        verify_no_publication(workers, processes)?;
        return Ok(json!({
            "late_peer_frame_rejected": true,
            "result_bytes": 0,
            "evaluator_pids": pids,
            "dealer_pid": std::process::id(),
            "evaluator_retirement": ["publication_blocked", "final_frame_rejected"],
            "projection_batch_sizes": batch_sizes,
        }));
    }
    let mut released = Vec::with_capacity(rows);
    let output_bytes = native(frame_bytes(outputs))?;
    let [left, right] = workers;
    for release in releases {
        let a = receive(left, output_bytes)?;
        let b = receive(right, output_bytes)?;
        released.push(native(release.decode(&a, &b))?);
    }
    let mut observed_peer_bytes = 0;
    for (stream, process) in workers.iter_mut().zip(processes) {
        observed_peer_bytes += telemetry(stream)?;
        let observed_waits = telemetry(stream)?;
        let observed_exchanges = telemetry(stream)?;
        if observed_waits != waits as u64
            || observed_exchanges != logical_exchanges as u64
            || !process.0.wait()?.success()
        {
            return Err("projection round exchange accounting differs".into());
        }
    }
    if observed_peer_bytes != peer_bytes as u64 {
        return Err("projection peer byte accounting differs".into());
    }
    Ok(json!({
        "execution": if tcp { "tcp_separate_process_round_batch" }
                       else { "local_separate_process_round_batch" },
        "evaluator_processes": 2,
        "evaluator_pids": pids,
        "dealer_pid": std::process::id(),
        "max_tile_lanes": mw::MAX_LANES,
        "gate_bound": GATE_BOUND,
        "up_bound": UP_BOUND,
        "debug_assertions": cfg!(debug_assertions),
        "masked_residual_add": false,
        "outputs_q24": released,
        "projection_batch_width": options.width,
        "projection_batch_sizes": batch_sizes,
        "projection_logical_exchanges": logical_exchanges,
        "projection_sequential_waits": waits,
        "peer_rounds": waits + 1,
        "projection_batch_live_bytes_per_role_upper_bound": peak_live_bytes,
        "projection_batch_live_bytes_per_role_limit": CHANNEL_BATCH_LIVE_BYTES,
        "seconds": {"total": started.elapsed().as_secs_f64(), "client_dealer": dealer_seconds},
        "bytes": {
            "setup_geometry_session_and_public_weights": 2 * (48 + coefficient_bytes),
            "dealer_material": material_bytes,
            "dealer_projection_correction": correction_bytes,
            "masked_client_inputs": input_bytes,
            "projected_client_outputs": 2 * rows * output_bytes,
            "peer_projection_frames": observed_peer_bytes,
            "peer_publish_ack": 2,
            "telemetry": 48,
        },
    }))
}
