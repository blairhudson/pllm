//! Three local roles with dedicated peer sockets. The parent holds only the
//! client sockets, splits inputs, and reconstructs the two terminal results.
use super::*;
use pllm_core::puma::{
    multiply::tensor::Frame,
    prss::{PublicContribution, SeedMessage},
};
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use std::{
    array,
    io::Read,
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_FRAME_BYTES: usize = 64 * 1024;
const MAX_STEP_ROUNDS: usize = 128;
const ACTIVE: u32 = 1 << 31;
const SHARED_SCORES: u8 = 1 << 7;
const RESIDENT_KV: u8 = 1 << 6;
const RESIDUAL_ADD: u8 = 1 << 5;
const PROJECTION_OUTPUTS: usize = 896;
const PROJECTION_WORDS: usize = FEATURES * PROJECTION_OUTPUTS;
const RESIDUAL_Q36_LIMIT: u64 = 4096 << 36;
type Result<T> = std::result::Result<T, String>;
type Incoming = [Vec<Zeroizing<Vec<u8>>>; 3];

fn checked<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> Result<T> {
    result.map_err(|error| format!("{error:?}"))
}

fn timed(socket: UnixStream) -> Result<UnixStream> {
    checked(socket.set_read_timeout(Some(TIMEOUT)))?;
    checked(socket.set_write_timeout(Some(TIMEOUT)))?;
    Ok(socket)
}

fn read<const N: usize>(socket: &mut UnixStream) -> Result<[u8; N]> {
    let mut data = [0; N];
    checked(socket.read_exact(&mut data))?;
    Ok(data)
}

fn write_words(socket: &mut UnixStream, words: &[u64]) -> Result<()> {
    let bytes = Zeroizing::new(
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    checked(socket.write_all(&bytes))
}

fn read_words(socket: &mut UnixStream, count: usize) -> Result<Zeroizing<Vec<u64>>> {
    let mut bytes = Zeroizing::new(vec![0; count * 8]);
    checked(socket.read_exact(&mut bytes))?;
    Ok(Zeroizing::new(
        bytes
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect(),
    ))
}

struct Mesh {
    party: Party,
    sockets: [Option<UnixStream>; 3],
    native_bytes: [usize; 3],
    wire_bytes: [usize; 3],
}

impl Mesh {
    /// Every role advertises whether it has work this round; only the addressed
    /// peer gets each payload. Ordered sends avoid full-buffer deadlocks. Empty
    /// envelopes make barriers explicit without relaying traffic via the client.
    fn exchange(&mut self, outgoing: [Vec<&[u8]>; 3]) -> Result<Option<Incoming>> {
        let local_active = outgoing.iter().any(|batch| !batch.is_empty());
        let mut active = local_active;
        let mut incoming = array::from_fn(|_| Vec::new());
        for peer in ROLES {
            let index = peer as usize;
            let Some(socket) = self.sockets[index].as_mut() else {
                continue;
            };
            let frames = &outgoing[index];
            let header = frames.len() as u32 | if local_active { ACTIVE } else { 0 };
            let send = |socket: &mut UnixStream| {
                checked(socket.write_all(&header.to_le_bytes()))?;
                for frame in frames {
                    checked(socket.write_all(&(frame.len() as u32).to_le_bytes()))?;
                    checked(socket.write_all(frame))?;
                }
                Ok::<(), String>(())
            };
            if (self.party as usize) < index {
                send(socket)?;
            }
            let header = u32::from_le_bytes(read(socket)?);
            let count = (header & !ACTIVE) as usize;
            if count > 3 || (count != 0 && header & ACTIVE == 0) {
                return Err("invalid PUMA peer frame count".into());
            }
            active |= header & ACTIVE != 0;
            for _ in 0..count {
                let length = u32::from_le_bytes(read(socket)?) as usize;
                if !(1..=MAX_FRAME_BYTES).contains(&length) {
                    return Err("invalid PUMA peer frame length".into());
                }
                let mut payload = Zeroizing::new(vec![0; length]);
                checked(socket.read_exact(&mut payload))?;
                incoming[index].push(payload);
            }
            if (self.party as usize) > index {
                send(socket)?;
            }
            let bytes: usize = frames.iter().map(|frame| frame.len()).sum();
            self.native_bytes[index] += bytes;
            self.wire_bytes[index] += 4 + frames.len() * 4 + bytes;
        }
        Ok(active.then_some(incoming))
    }

    fn messages(
        &mut self,
        messages: impl IntoIterator<Item = Message>,
    ) -> Result<[Option<Message>; 3]> {
        let mut encoded = [None, None, None];
        for message in messages {
            let to = message.header().to as usize;
            if encoded[to].replace(checked(message.encode())?).is_some() {
                return Err("duplicate PUMA message destination".into());
            }
        }
        let incoming = self
            .exchange(
                encoded
                    .each_ref()
                    .map(|x| x.iter().map(|x| x.as_bytes()).collect()),
            )?
            .ok_or("premature end of PUMA value reduction")?;
        let mut result = [None, None, None];
        for (sender, frames) in ROLES.into_iter().zip(incoming) {
            if let Some(bytes) = single(frames)? {
                result[sender as usize] =
                    Some(checked(Message::decode(&bytes, sender, self.party))?);
            }
        }
        Ok(result)
    }
}

fn single<T>(mut frames: Vec<T>) -> Result<Option<T>> {
    if frames.len() > 1 {
        return Err("unexpected PUMA frame batch".into());
    }
    Ok(frames.pop())
}

fn tensor_step(mesh: &mut Mesh, evaluator: &mut Executor) -> Result<usize> {
    let mut outgoing: Vec<Frame> = checked(evaluator.start_step())?
        .into_iter()
        .flatten()
        .collect();
    for rounds in 0..=MAX_STEP_ROUNDS {
        let mut encoded: [_; 3] = array::from_fn(|_| Vec::new());
        for frame in outgoing.drain(..) {
            let to = frame.recipient() as usize;
            encoded[to].push(checked(frame.encode())?);
        }
        let Some(incoming) = mesh.exchange(
            encoded
                .each_ref()
                .map(|x| x.iter().map(|x| x.as_bytes()).collect()),
        )?
        else {
            checked(evaluator.finish_step())?;
            return Ok(rounds);
        };
        for (sender, frames) in ROLES.into_iter().zip(incoming) {
            for bytes in frames {
                outgoing.extend(
                    checked(evaluator.receive_encoded(&bytes, sender))?
                        .into_iter()
                        .flatten(),
                );
            }
        }
    }
    Err("PUMA peer round bound exceeded".into())
}

fn finish_product(
    mesh: &mut Mesh,
    runtime: &mut PartyRuntime,
    first: Message,
) -> Result<ReplicatedShare> {
    let party = runtime.party();
    let mut product = mesh.messages([first])?;
    let outgoing = checked(
        runtime.rotate(
            product[party.next() as usize]
                .take()
                .ok_or("missing PUMA product")?,
        ),
    )?;
    let op = runtime
        .truncation_operation()
        .ok_or("missing PUMA truncation")?;
    let mut opening = mesh.messages(outgoing.into_iter().flatten())?;
    let outgoing = if party == op.evaluator_a() || party == op.evaluator_b() {
        let mut masked = None;
        let mut correlation = None;
        for message in opening.iter_mut().filter_map(Option::take) {
            match message.header().phase {
                MessagePhase::MaskedInput => masked = Some(message),
                MessagePhase::Correlation => correlation = Some(message),
                _ => return Err("unexpected PUMA opening message".into()),
            }
        }
        Some(checked(runtime.open(
            masked.ok_or("missing PUMA masked input")?,
            correlation.ok_or("missing PUMA correlation")?,
        ))?)
    } else {
        None
    };
    let mut output = mesh.messages(outgoing)?;
    if let Some(message) = output.iter_mut().find_map(Option::take) {
        checked(runtime.reshare(message))?;
    }
    checked(runtime.take_output())
}

#[derive(Default)]
struct ResidentKv {
    keys: [Zeroizing<Vec<u64>>; 2],
    values: [Zeroizing<Vec<u64>>; 2],
    projection: Option<Zeroizing<Vec<u64>>>,
}

impl ResidentKv {
    fn read_append(
        &mut self,
        client: &mut UnixStream,
        width: usize,
    ) -> Result<([Zeroizing<Vec<u64>>; 2], [&[u64]; 2])> {
        if self.keys[0].len() != (width - 1) * FEATURES {
            return Err("PUMA resident prefix is out of sequence".into());
        }
        if self.projection.is_none() {
            self.projection = Some(read_words(client, PROJECTION_WORDS)?);
        }
        for key in &mut self.keys {
            key.extend_from_slice(&read_words(client, FEATURES)?);
        }
        for value in &mut self.values {
            value.extend_from_slice(&read_words(client, FEATURES)?);
        }
        let keys = self.keys.each_ref().map(|key| {
            let mut transposed = Zeroizing::new(vec![0; key.len()]);
            for lane in 0..FEATURES {
                for row in 0..width {
                    transposed[lane * width + row] = key[row * FEATURES + lane];
                }
            }
            transposed
        });
        Ok((keys, self.values.each_ref().map(|x| x.as_slice())))
    }
}

fn evaluator_row(
    client: &mut UnixStream,
    mesh: &mut Mesh,
    header: u8,
    cache: &mut ResidentKv,
) -> Result<()> {
    let shared_scores = header & SHARED_SCORES != 0;
    let resident = header & RESIDENT_KV != 0;
    let add_residual = header & RESIDUAL_ADD != 0;
    let width = usize::from(header & !(SHARED_SCORES | RESIDENT_KV | RESIDUAL_ADD));
    if !(1..=5).contains(&width) || (resident && !shared_scores) || (add_residual && !resident) {
        return Err("invalid PUMA causal width".into());
    }
    let session = read(client)?;
    let input_len = if shared_scores { FEATURES } else { width };
    let input_a = read_words(client, input_len)?;
    let input_b = read_words(client, input_len)?;
    let local_values;
    let (key_t, [value_a, value_b]) = if resident {
        let (keys, values) = cache.read_append(client, width)?;
        (Some(keys), values)
    } else {
        let keys = if shared_scores {
            Some([
                read_words(client, FEATURES * width)?,
                read_words(client, FEATURES * width)?,
            ])
        } else {
            None
        };
        local_values = [
            read_words(client, width * FEATURES)?,
            read_words(client, width * FEATURES)?,
        ];
        (keys, local_values.each_ref().map(|x| x.as_slice()))
    };
    let residual = if add_residual {
        Some([
            read_words(client, PROJECTION_OUTPUTS)?,
            read_words(client, PROJECTION_OUTPUTS)?,
        ])
    } else {
        None
    };
    let started = Instant::now();
    mesh.native_bytes = [0; 3];
    mesh.wire_bytes = [0; 3];
    let (program, bounds, _) = checked(row_program(width))?;
    let context = checked(Context::new(session, program.digest(), 0))?;
    let reduction_work = checked(WorkBudget::product(FEATURES, true))?;
    let mut work = checked(program.work_budget().checked_add(reduction_work))?;
    if shared_scores {
        work = checked(work.checked_add(checked(WorkBudget::product(width, true))?))?;
    }
    let limits = checked(work.limits())?;
    let party = mesh.party;
    let mut setup = checked(SetupParty::new(context, party, limits))?;
    let public = checked(setup.contribution())?.encode();
    let incoming = mesh
        .exchange(ROLES.map(|peer| (peer != party).then_some(&public[..]).into_iter().collect()))
        .map_err(|error| format!("public setup: {error}"))?
        .ok_or("missing PUMA public contributions")?;
    for (peer, bytes) in ROLES.into_iter().zip(incoming) {
        if peer != party {
            checked(setup.receive_public(checked(PublicContribution::decode(
                &single(bytes)?.ok_or("missing PUMA public contribution")?,
                peer,
            ))?))?;
        }
    }
    let seed = checked(checked(setup.share_seed())?.encode())?;
    let mut incoming = mesh
        .exchange(ROLES.map(|peer| {
            (peer == party.next().next())
                .then_some(seed.as_bytes())
                .into_iter()
                .collect()
        }))
        .map_err(|error| format!("seed setup: {error}"))?
        .ok_or("missing PUMA seeds")?;
    let seed =
        single(std::mem::take(&mut incoming[party.next() as usize]))?.ok_or("missing PUMA seed")?;
    if incoming.iter().any(|batch| !batch.is_empty()) {
        return Err("unexpected PUMA seed sender".into());
    }
    checked(setup.receive_seed(checked(SeedMessage::decode(&seed, party.next(), party))?))?;
    let mut runtime = checked(setup.finish())?;
    drop(seed);
    let setup_ns = started.elapsed().as_nanos() as u64;
    let setup_bytes = mesh.native_bytes;
    let mut rounds = 0;
    let started = Instant::now();
    let input = if let Some([key_a, key_b]) = key_t {
        let shape = checked(MatrixShape::new(1, FEATURES, width))?;
        let plan = checked(runtime.plan_norm_matmul(shape, checked(score_proof())?))?;
        let first = checked(begin_matmul(
            &mut runtime,
            plan,
            (&input_a, &input_b),
            (&key_a, &key_b),
        ))?;
        rounds += 3;
        finish_product(mesh, &mut runtime, first)
            .map_err(|error| format!("score product: {error}"))?
    } else {
        let input = checked(Operation::new(
            runtime.context(),
            0,
            Party::P0,
            width,
            18,
            Limits::default(),
        ))?;
        checked(ReplicatedShare::from_local(
            input,
            party,
            &input_a,
            &input_b,
            Limits::default(),
        ))?
    };
    drop((input_a, input_b));
    let instructions = program.instructions();
    let mut evaluator = checked(Executor::new(runtime, program, input))?;
    for step in 0..instructions {
        rounds += tensor_step(mesh, &mut evaluator)
            .map_err(|error| format!("softmax step {step}: {error}"))?;
    }
    let (mut runtime, weights) = checked(evaluator.finish())?;
    let first = checked(begin_reduction(
        &mut runtime,
        &weights,
        (value_a, value_b),
        bounds,
    ))?;
    let context = finish_product(mesh, &mut runtime, first)
        .map_err(|error| format!("value reduction: {error}"))?;
    let mut projected = [Zeroizing::new(Vec::new()), Zeroizing::new(Vec::new())];
    let result = if resident {
        let coefficients = cache
            .projection
            .as_ref()
            .ok_or("missing public projection")?;
        let [first, second] = &mut projected;
        first.resize(PROJECTION_OUTPUTS, 0);
        second.resize(PROJECTION_OUTPUTS, 0);
        checked(accumulate_resident(
            coefficients,
            &[context.first(), context.second()],
            &mut [first, second],
            checked(MatrixGeometry::new(
                1,
                FEATURES,
                PROJECTION_OUTPUTS,
                MatrixLayout::OutputInput,
            ))?,
            &mut || false,
        ))?;
        if let Some(residual) = residual {
            for (projected, residual) in projected.iter_mut().zip(residual) {
                for (out, addend) in projected.iter_mut().zip(residual.iter()) {
                    *out = out.wrapping_add(*addend);
                }
            }
        }
        projected.each_ref().map(|x| x.as_slice())
    } else {
        [context.first(), context.second()]
    };
    let evaluation_ns = started.elapsed().as_nanos() as u64;
    checked(client.write_all(&[0]))?;
    for share in [weights.first(), weights.second(), result[0], result[1]] {
        write_words(client, share)?;
    }
    let native = array::from_fn::<_, 3, _>(|i| (mesh.native_bytes[i] - setup_bytes[i]) as u64);
    write_words(client, &native)?;
    write_words(client, &mesh.wire_bytes.map(|bytes| bytes as u64))?;
    write_words(client, &[rounds as u64 + 3, setup_ns, evaluation_ns])
}

pub(super) fn evaluator(role: &str) -> Result<()> {
    let party = match role {
        "0" => Party::P0,
        "1" => Party::P1,
        "2" => Party::P2,
        _ => return Err("invalid PUMA evaluator role".into()),
    };
    let mut client = timed(UnixStream::from(checked(
        io::stdin().as_fd().try_clone_to_owned(),
    )?))?;
    let next = timed(UnixStream::from(checked(
        io::stdout().as_fd().try_clone_to_owned(),
    )?))?;
    let prev = timed(UnixStream::from(checked(
        io::stderr().as_fd().try_clone_to_owned(),
    )?))?;
    let mut mesh = Mesh {
        party,
        sockets: [None, None, None],
        native_bytes: [0; 3],
        wire_bytes: [0; 3],
    };
    mesh.sockets[party.next() as usize] = Some(next);
    mesh.sockets[party.next().next() as usize] = Some(prev);
    let mut cache = ResidentKv::default();
    for _ in 0..5 {
        let mut width = [0];
        if checked(client.read(&mut width))? == 0 {
            return Ok(());
        }
        if let Err(error) = evaluator_row(&mut client, &mut mesh, width[0], &mut cache) {
            let bytes = error.as_bytes();
            let length = bytes.len().min(255);
            let _ = client.write_all(&[length as u8]);
            let _ = client.write_all(&bytes[..length]);
            return Err(error);
        }
    }
    Ok(())
}

struct Evaluators {
    children: Vec<Child>,
    clients: Vec<UnixStream>,
    resident_width: usize,
    resident_residual: bool,
}

impl Evaluators {
    fn launch() -> Result<Self> {
        let mut evaluators = Self {
            children: Vec::new(),
            clients: Vec::new(),
            resident_width: 0,
            resident_residual: false,
        };
        let executable = checked(std::env::current_exe())?;
        // Pair i connects party i's next socket to party i+1's previous socket.
        // Consume each endpoint at spawn so the parent cannot read peer frames.
        let mut peers = ROLES
            .into_iter()
            .map(|_| checked(UnixStream::pair()).map(|(a, b)| (Some(a), Some(b))))
            .collect::<Result<Vec<_>>>()?;
        for party in ROLES {
            let i = party as usize;
            let (client, worker) = checked(UnixStream::pair())?;
            let client = timed(client)?;
            let stdout = peers[i].0.take().unwrap();
            let stderr = peers[party.next().next() as usize].1.take().unwrap();
            let child = checked(
                Command::new(&executable)
                    .args(["--evaluator", &i.to_string()])
                    .stdin(Stdio::from(OwnedFd::from(worker)))
                    .stdout(Stdio::from(OwnedFd::from(stdout)))
                    .stderr(Stdio::from(OwnedFd::from(stderr)))
                    .spawn(),
            )?;
            evaluators.clients.push(client);
            evaluators.children.push(child);
        }
        Ok(evaluators)
    }

    fn evaluate(&mut self, input: &[Vec<i64>]) -> Result<Value> {
        let started = Instant::now();
        let mut projection = None;
        let (width, header, inputs) = match input {
            [scores, values] => {
                let width = checked(checked_width(scores, values))?;
                (width, width as u8, input)
            }
            [query, key_t, values] => {
                let width = checked(checked_qkv_width(query, key_t, values))?;
                (width, width as u8 | SHARED_SCORES, input)
            }
            [query, key, value, public_weights] | [query, key, value, public_weights, _] => {
                let width = self.resident_width + 1;
                let residual = input.get(4);
                if width > 5
                    || checked(checked_qkv_width(query, key, value))? != 1
                    || (width == 1
                        && (public_weights.len() != PROJECTION_WORDS
                            || public_weights.iter().any(|x| x.unsigned_abs() > (1 << 18))))
                    || (width > 1 && !public_weights.is_empty())
                    || (width > 1 && residual.is_some() != self.resident_residual)
                    || residual.is_some_and(|values| {
                        values.len() != PROJECTION_OUTPUTS
                            || values.iter().any(|x| x.unsigned_abs() > RESIDUAL_Q36_LIMIT)
                    })
                {
                    return Err("invalid PUMA resident setup or append".into());
                }
                if width == 1 {
                    projection = Some(public_weights.iter().map(|&x| x as u64).collect::<Vec<_>>());
                }
                let extra = if residual.is_some() { RESIDUAL_ADD } else { 0 };
                (width, width as u8 | SHARED_SCORES | RESIDENT_KV | extra, &input[..3])
            }
            _ => {
                return Err(
                    "expected scores and values, query and transposed K/V prefix, or resident K/V append with optional residual".into(),
                )
            }
        };
        let (_, _, mass) = checked(row_program(width))?;
        let words = inputs.iter().map(Vec::len).sum::<usize>();
        let residual = input.get(4);
        let shares = inputs
            .iter()
            .chain(residual)
            .map(|x| checked(split(x)))
            .collect::<Result<Vec<_>>>()?;
        let session = checked(random::<32>())?;
        for (party, socket) in ROLES.into_iter().zip(&mut self.clients) {
            checked(socket.write_all(&[header]))?;
            checked(socket.write_all(&*session))?;
            for (index, input) in shares.iter().enumerate() {
                let (a, b) = pair(input, party);
                write_words(socket, &a)?;
                write_words(socket, &b)?;
                if index == 0 {
                    if let Some(coefficients) = &projection {
                        write_words(socket, coefficients)?;
                    }
                }
            }
        }
        drop(shares);
        let mut outputs = Vec::with_capacity(3);
        let mut native_peer_bytes = [[0; 3]; 3];
        let mut socket_peer_bytes = [[0; 3]; 3];
        let mut rounds = 0;
        let mut setup_ns = [0; 3];
        let mut evaluation_ns = [0; 3];
        let mut refusals = Vec::new();
        let result_len = if header & RESIDENT_KV != 0 {
            PROJECTION_OUTPUTS
        } else {
            FEATURES
        };
        for (i, socket) in self.clients.iter_mut().enumerate() {
            let [failure] = match read(socket) {
                Ok(status) => status,
                Err(error) => {
                    refusals.push(format!("evaluator {i}: {error}"));
                    continue;
                }
            };
            if failure != 0 {
                let mut details = vec![0; usize::from(failure)];
                checked(socket.read_exact(&mut details))?;
                refusals.push(format!(
                    "evaluator {i}: {}",
                    String::from_utf8_lossy(&details)
                ));
                continue;
            }
            outputs.push([
                read_words(socket, width)?,
                read_words(socket, width)?,
                read_words(socket, result_len)?,
                read_words(socket, result_len)?,
            ]);
            native_peer_bytes[i].copy_from_slice(&read_words(socket, 3)?);
            socket_peer_bytes[i].copy_from_slice(&read_words(socket, 3)?);
            let stats = read_words(socket, 3)?;
            if outputs.len() > 1 && stats[0] != rounds {
                return Err("PUMA evaluator round counts disagree".into());
            }
            rounds = stats[0];
            setup_ns[i] = stats[1];
            evaluation_ns[i] = stats[2];
        }
        if !refusals.is_empty() {
            return Err(refusals.join("; "));
        }
        let output = |index: usize| {
            checked(reconstruct(array::from_fn(|i| {
                (&outputs[i][index][..], &outputs[i][index + 1][..])
            })))
        };
        let mut row = checked(row_output(output(0)?, output(2)?, mass))?;
        if header & RESIDENT_KV != 0 {
            self.resident_width = width;
            self.resident_residual = header & RESIDUAL_ADD != 0;
            let projected = row
                .as_object_mut()
                .expect("row object")
                .remove("context_q18")
                .unwrap();
            let name = if self.resident_residual {
                "updated_hidden_q36"
            } else {
                "projected_q36"
            };
            row[name] = projected;
            row["resident_kv_tokens"] = json!(width);
        }
        row["native_peer_bytes"] = json!(native_peer_bytes);
        row["native_peer_rounds"] = json!(rounds);
        row["socket_peer_bytes_including_setup_and_barriers"] = json!(socket_peer_bytes);
        let setup = projection
            .as_ref()
            .map_or(0, |weights| 3 * weights.len() * 8);
        let words = words + residual.map_or(0, Vec::len);
        row["client_request_bytes"] = json!(3 * (33 + 16 * words) + setup);
        row["client_reply_bytes_including_telemetry"] = json!(3 * (16 * (width + result_len) + 73));
        if header & RESIDENT_KV != 0 {
            row["public_projection_setup_bytes"] = json!(setup);
        }
        row["party_setup_ns"] = json!(setup_ns);
        row["party_evaluation_ns"] = json!(evaluation_ns);
        row["client_elapsed_ns"] = json!(started.elapsed().as_nanos());
        Ok(row)
    }

    fn finish(&mut self) -> Result<()> {
        self.clients.clear();
        for child in &mut self.children {
            if !checked(child.wait())?.success() {
                return Err("PUMA evaluator exited unsuccessfully".into());
            }
        }
        Ok(())
    }
}

impl Drop for Evaluators {
    fn drop(&mut self) {
        self.clients.clear();
        for child in &mut self.children {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub(super) fn serve() -> Result<()> {
    let mut evaluators = Evaluators::launch()?;
    super::serve(|input| evaluators.evaluate(input))?;
    evaluators.finish()
}
