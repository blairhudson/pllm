//! Independent exact compact sign gates over the real three-role tensor mesh.
use super::*;
use pllm_core::round_batch::{Capacity, Limits as RoundLimits};

const MAX_BATCH_ROWS: usize = 5;
const ROW_WIDTH: usize = 3;
const MAX_LIVE_BYTES: usize = 8 << 20;
const TRANSPORT_RESERVE: usize = 12 * (MAX_FRAME_BYTES + 128);
const ROWS: [[i64; ROW_WIDTH]; 5] = [
    [-32768, -1, 0],
    [32767, 0, 1],
    [-255, 256, -257],
    [2, -3, 4],
    [0, -10, -32767],
];

fn program(rows: usize) -> Result<Program> {
    if !(1..=MAX_BATCH_ROWS).contains(&rows) {
        return Err("invalid PUMA round-batch row count".into());
    }
    checked(Program::negative_compact(
        rows * ROW_WIDTH,
        checked(Interval::new(-32768, 32767))?,
    ))
}

fn live_bytes_per_role(program: &Program, rows: usize) -> Result<usize> {
    // Native resources price runtime and tensor temporaries; count both peer
    // directions and read/write payloads, in addition to local input/output pairs.
    let native = checked(program.resources())?.owned_admitted_bytes;
    native
        .checked_add(TRANSPORT_RESERVE + 5 * rows * ROW_WIDTH * size_of::<u64>())
        .ok_or_else(|| "PUMA round-batch quote overflow".into())
}

pub(super) fn evaluator(client: &mut UnixStream, mesh: &mut Mesh) -> Result<()> {
    for _ in 0..ROWS.len() {
        let mut header = [0];
        if checked(client.read(&mut header))? == 0 {
            return Ok(());
        }
        let rows = usize::from(header[0]);
        let program = program(rows)?;
        let bound = u64::from_le_bytes(read(client)?);
        if bound > MAX_LIVE_BYTES as u64 || bound < live_bytes_per_role(&program, rows)? as u64 {
            return Err("PUMA evaluator round-batch byte bound".into());
        }
        let session = read(client)?;
        let words = rows * ROW_WIDTH;
        let first = read_words(client, words)?;
        let second = read_words(client, words)?;
        mesh.native_bytes = [0; 3];
        mesh.wire_bytes = [0; 3];
        mesh.exchanges = 0;
        mesh.peak_frame_payload_bytes = 0;
        let context = checked(Context::new(session, program.digest(), 0))?;
        let limits = checked(program.work_budget().limits())?;
        let runtime = setup_runtime(mesh, context, limits)?;
        let op = checked(Operation::new(
            runtime.context(), 0, Party::P0, words, Q18_SHIFT, Limits::default(),
        ))?;
        let input = checked(ReplicatedShare::from_local(
            op, mesh.party, &first, &second, Limits::default(),
        ))?;
        drop((first, second));
        let mut rounds = 0;
        let (_, output) = run_tensor(mesh, runtime, program, input, "compact sign", &mut rounds)?;
        write_words(client, output.first())?;
        write_words(client, output.second())?;
        write_words(
            client,
            &[
                rounds as u64,
                mesh.exchanges as u64,
                mesh.native_bytes.iter().sum::<usize>() as u64,
                mesh.wire_bytes.iter().sum::<usize>() as u64,
                mesh.peak_frame_payload_bytes as u64,
            ],
        )?;
    }
    Ok(())
}

pub(crate) fn run(max_items: usize, max_live_bytes: usize) -> Result<()> {
    if max_items > MAX_BATCH_ROWS || max_live_bytes > MAX_LIVE_BYTES {
        return Err("PUMA round-batch limits exceed synthetic envelope".into());
    }
    let limits = checked(RoundLimits::new(max_items, max_live_bytes))?;
    let per_row = live_bytes_per_role(&program(1)?, 1)?;
    let mut batches = Vec::new();
    let mut next = 0;
    while let Some(batch) = limits
        .next(next..ROWS.len(), |_| Ok::<_, Capacity>(per_row))
        .map_err(|_| "PUMA batch cannot admit one row")?
    {
        next = batch.items.end;
        let rows = batch.items.len();
        if live_bytes_per_role(&program(rows)?, rows)? > batch.live_bytes {
            return Err("PUMA tensor exceeds its round-batch quote".into());
        }
        batches.push(batch);
    }
    let started = Instant::now();
    let mut workers = Evaluators::launch_mode("round-batch", false)?;
    let mut rounds = 0;
    let mut exchanges = 0;
    let mut native_bytes = 0;
    let mut wire_bytes = 0;
    let mut peak_frames = 0;
    let mut outputs = Vec::new();
    for batch in &batches {
        let rows = batch.items.len();
        let words = rows * ROW_WIDTH;
        let inputs: Vec<_> = ROWS[batch.items.clone()].iter().flatten().copied().collect();
        let shares = checked(split(&inputs))?;
        let session = checked(random::<32>())?;
        for (party, socket) in ROLES.into_iter().zip(&mut workers.clients) {
            checked(socket.write_all(&[rows as u8]))?;
            checked(socket.write_all(&(batch.live_bytes as u64).to_le_bytes()))?;
            checked(socket.write_all(&*session))?;
            let (first, second) = pair(&shares, party);
            write_words(socket, &first)?;
            write_words(socket, &second)?;
        }
        drop(shares);
        let mut replies = Vec::new();
        let mut control = None;
        for socket in &mut workers.clients {
            replies.push([read_words(socket, words)?, read_words(socket, words)?]);
            let stats = read_words(socket, 5)?;
            let geometry = (stats[0], stats[1]);
            if control.replace(geometry).is_some_and(|prior| prior != geometry) {
                return Err("PUMA evaluator round-batch control disagrees".into());
            }
            native_bytes += stats[2];
            wire_bytes += stats[3];
            peak_frames = peak_frames.max(stats[4]);
        }
        let (batch_rounds, batch_exchanges) = control.ok_or("missing PUMA evaluator stats")?;
        rounds += batch_rounds;
        exchanges += batch_exchanges;
        let output = checked(reconstruct(array::from_fn(|i| {
            (&replies[i][0][..], &replies[i][1][..])
        })))?;
        if !output.iter().copied().eq(inputs.iter().map(|&x| i64::from(x < 0))) {
            return Err("PUMA compact sign disagrees with integer oracle".into());
        }
        outputs.extend(output);
    }
    workers.finish()?;
    println!(
        "{}",
        json!({
            "output": outputs,
            "rows_per_batch": batches.iter().map(|b| b.items.len()).collect::<Vec<_>>(),
            "tensor_active_rounds": rounds,
            "mesh_exchanges_including_setup_and_barriers": exchanges,
            "peer_native_bytes_including_setup": native_bytes,
            "peer_socket_bytes": wire_bytes,
            "peak_encoded_frame_payload_bytes_per_role": peak_frames,
            "peak_live_quote_bytes_per_role": batches.iter().map(|b| b.live_bytes).max(),
            "singleton_live_quote_bytes": per_row,
            "client_wall_seconds": started.elapsed().as_secs_f64(),
        }),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owners(session: u8, rows: usize) -> [Executor; 3] {
        let program = program(rows).unwrap();
        let context = Context::new([session; 32], program.digest(), 0).unwrap();
        let limits = program.work_budget().limits().unwrap();
        let mut setup = ROLES.map(|p| SetupParty::new(context, p, limits).unwrap());
        let public = setup.each_mut().map(|p| p.contribution().unwrap());
        for (index, own) in setup.iter_mut().enumerate() {
            for (sender, contribution) in public.iter().enumerate() {
                if index != sender {
                    own.receive_public(*contribution).unwrap();
                }
            }
        }
        let mut seeds = setup.each_mut().map(|p| Some(p.share_seed().unwrap()));
        for (index, own) in setup.iter_mut().enumerate() {
            own.receive_seed(seeds[(index + 1) % 3].take().unwrap()).unwrap();
        }
        let words = rows * ROW_WIDTH;
        let shares = split(&vec![-1; words]).unwrap();
        setup.map(|mut owner| owner.finish().unwrap()).map(|runtime| {
            let party = runtime.party();
            let op = Operation::new(
                runtime.context(), 0, Party::P0, words, Q18_SHIFT, Limits::default(),
            ).unwrap();
            let (a, b) = pair(&shares, party);
            let input = ReplicatedShare::from_local(op, party, &a, &b, Limits::default()).unwrap();
            Executor::new(runtime, program.clone(), input).unwrap()
        })
    }

    #[test]
    fn round_batch_encoded_cross_context_and_truncation_retire_all_local_lanes() {
        for (session, rows, truncate) in [(41, 2, false), (40, 1, false), (40, 2, true)] {
            let mut old = owners(session, rows);
            let mut current = owners(40, 2);
            let stale = old
                .iter_mut()
                .flat_map(|p| p.start_step().unwrap().into_iter().flatten())
                .next()
                .unwrap();
            let mut fresh = current
                .iter_mut()
                .flat_map(|p| p.start_step().unwrap().into_iter().flatten())
                .collect::<Vec<_>>();
            let failed = stale.recipient() as usize;
            let sender = stale.sender();
            let encoded = if truncate {
                fresh
                    .swap_remove(fresh.iter().position(|f| {
                        f.sender() == sender && f.recipient() as usize == failed
                    }).unwrap())
                    .encode()
                    .unwrap()
            } else {
                stale.encode().unwrap()
            };
            let raw = encoded.as_bytes();
            let raw = if truncate { &raw[..raw.len() - 1] } else { raw };
            let owner = &mut current[failed];
            assert!(owner.receive_encoded(raw, sender).is_err());
            assert!(owner.retired());
            assert!(owner.finish_step().is_err());
            assert!(owner.start_step().is_err());
        }
    }
}
