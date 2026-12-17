//! Q18 attention benchmark with same-process and isolated-process evaluators.
use pllm_core::puma::{
    multiply::{
        norm::RowEnergyProof,
        tensor::{Executor, Program},
        InputBounds, Interval, MatrixShape, Operand, PartyRuntime, Plan, SetupParty,
    },
    Context, Error, Limits, Message, MessagePhase, Operation, Party, ReplicatedShare, WorkBudget,
};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;
use zeroize::Zeroizing;

#[cfg(unix)]
#[path = "support/puma_softmax_process.rs"]
mod process;

const ROLES: [Party; 3] = [Party::P0, Party::P1, Party::P2];
const SCORE_LIMIT: i64 = 4096 << 18;
const VALUE_LIMIT: i64 = 32 << 18;
const FEATURES: usize = 64;
const QUERY_NORM_LIMIT: i64 = 16 << 18;
const KEY_NORM_LIMIT: i64 = 256 << 18;

fn random<const N: usize>() -> Result<Zeroizing<[u8; N]>, Error> {
    let mut bytes = Zeroizing::new([0; N]);
    getrandom::fill(&mut *bytes).map_err(|_| Error::Entropy)?;
    Ok(bytes)
}

fn split(values: &[i64]) -> Result<Zeroizing<Vec<[u64; 3]>>, Error> {
    let mut shares = Zeroizing::new(Vec::with_capacity(values.len()));
    for &x in values {
        let a = u64::from_le_bytes(*random::<8>()?);
        let b = u64::from_le_bytes(*random::<8>()?);
        shares.push([a, b, (x as u64).wrapping_sub(a).wrapping_sub(b)]);
    }
    Ok(shares)
}

fn reconstruct(shares: [(&[u64], &[u64]); 3]) -> Result<Vec<i64>, Error> {
    for p in ROLES {
        if shares[p as usize].1 != shares[p.next() as usize].0 {
            return Err(Error::Binding);
        }
    }
    Ok((0..shares[0].0.len())
        .map(|i| {
            shares
                .iter()
                .fold(0u64, |x, share| x.wrapping_add(share.0[i])) as i64
        })
        .collect())
}

fn begin_reduction(
    runtime: &mut PartyRuntime,
    weights: &ReplicatedShare,
    values: (&[u64], &[u64]),
    bounds: InputBounds,
) -> Result<Message, Error> {
    let shape = MatrixShape::new(1, weights.first().len(), FEATURES)?;
    let plan = runtime.plan_matmul(shape, bounds)?;
    begin_matmul(runtime, plan, (weights.first(), weights.second()), values)
}

fn begin_matmul(
    runtime: &mut PartyRuntime,
    plan: Plan,
    lhs: (&[u64], &[u64]),
    rhs: (&[u64], &[u64]),
) -> Result<Message, Error> {
    let party = runtime.party();
    let limits = Limits::default();
    let left = plan.share_operand(Operand::Left, party, lhs.0, lhs.1, limits)?;
    let right = plan.share_operand(Operand::Right, party, rhs.0, rhs.1, limits)?;
    runtime.begin(left, right)
}

fn reduce_values(
    parties: &mut [PartyRuntime; 3],
    weights: &[ReplicatedShare; 3],
    values: &[[u64; 3]],
    bounds: InputBounds,
    directed_bytes: &mut [[usize; 3]; 3],
) -> Result<[ReplicatedShare; 3], Error> {
    let mut inbox = Vec::new();
    for (party, weights) in parties.iter_mut().zip(weights) {
        let (a, b) = pair(values, party.party());
        inbox.push(begin_reduction(party, weights, (&a, &b), bounds)?);
    }
    let mut receive = |inbox: &mut Vec<Message>, p: Party, phase: MessagePhase| {
        let index = inbox
            .iter()
            .position(|m| m.header().to == p && m.header().phase == phase)
            .ok_or(Error::Phase)?;
        let msg = inbox.swap_remove(index);
        let from = msg.header().from;
        let encoded = msg.encode()?;
        directed_bytes[from as usize][p as usize] += encoded.as_bytes().len();
        Message::decode(encoded.as_bytes(), from, p)
    };
    for party in parties.iter_mut() {
        let msg = receive(&mut inbox, party.party(), MessagePhase::Multiply)?;
        inbox.extend(party.rotate(msg)?.into_iter().flatten());
    }
    let truncation = parties[0].truncation_operation().ok_or(Error::Phase)?;
    let evaluators = [truncation.evaluator_a(), truncation.evaluator_b()];
    for p in evaluators {
        let masked = receive(&mut inbox, p, MessagePhase::MaskedInput)?;
        let correlation = receive(&mut inbox, p, MessagePhase::Correlation)?;
        inbox.push(parties[p as usize].open(masked, correlation)?);
    }
    for p in evaluators {
        parties[p as usize].reshare(receive(&mut inbox, p, MessagePhase::Reshare)?)?;
    }
    if !inbox.is_empty() {
        return Err(Error::Phase);
    }
    let [a, b, c] = parties;
    Ok([a.take_output()?, b.take_output()?, c.take_output()?])
}

fn pair(shares: &[[u64; 3]], party: Party) -> (Zeroizing<Vec<u64>>, Zeroizing<Vec<u64>>) {
    let mut first = Zeroizing::new(Vec::with_capacity(shares.len()));
    let mut second = Zeroizing::new(Vec::with_capacity(shares.len()));
    for row in shares {
        first.push(row[party as usize]);
        second.push(row[party.next() as usize]);
    }
    (first, second)
}

fn check_values(width: usize, values: &[i64]) -> Result<(), Error> {
    if !(1..=5).contains(&width)
        || values.len() != width * FEATURES
        || values
            .iter()
            .any(|&x| !(-VALUE_LIMIT..=VALUE_LIMIT).contains(&x))
    {
        return Err(Error::Bounds);
    }
    Ok(())
}

fn checked_width(scores: &[i64], values: &[i64]) -> Result<usize, Error> {
    let width = scores.len();
    check_values(width, values)?;
    if scores
        .iter()
        .any(|&x| !(-SCORE_LIMIT..=SCORE_LIMIT).contains(&x))
    {
        return Err(Error::Bounds);
    }
    Ok(width)
}

fn checked_qkv_width(query: &[i64], key_t: &[i64], values: &[i64]) -> Result<usize, Error> {
    let width = values.len() / FEATURES;
    check_values(width, values)?;
    let energy_ok = |mut row: std::slice::Iter<'_, i64>, stride: usize, limit: i64| {
        row.by_ref()
            .step_by(stride)
            .try_fold(0i128, |sum, &x| {
                if !(-limit..=limit).contains(&x) {
                    return Err(Error::Bounds);
                }
                let x = i128::from(x);
                Ok(sum + x * x)
            })
            .is_ok_and(|energy| energy <= i128::from(limit).pow(2))
    };
    if query.len() != FEATURES
        || key_t.len() != FEATURES * width
        || !energy_ok(query.iter(), 1, QUERY_NORM_LIMIT)
        || (0..width).any(|col| !energy_ok(key_t[col..].iter(), width, KEY_NORM_LIMIT))
    {
        return Err(Error::Bounds);
    }
    Ok(width)
}

fn score_proof() -> Result<RowEnergyProof, Error> {
    let proof = RowEnergyProof::new(
        FEATURES,
        InputBounds {
            left: Interval::new(-QUERY_NORM_LIMIT, QUERY_NORM_LIMIT)?,
            right: Interval::new(-KEY_NORM_LIMIT, KEY_NORM_LIMIT)?,
        },
        (QUERY_NORM_LIMIT as u128).pow(2),
        (KEY_NORM_LIMIT as u128).pow(2),
    )?;
    let output = proof.output_bounds()?;
    if output.lower() < -SCORE_LIMIT || output.upper() > SCORE_LIMIT {
        return Err(Error::Bounds);
    }
    Ok(proof)
}

fn row_program(width: usize) -> Result<(Program, InputBounds, u64), Error> {
    let (program, mass) =
        Program::softmax_certified_compact(1, width, Interval::new(-SCORE_LIMIT, SCORE_LIMIT)?)?;
    let bounds = InputBounds {
        left: program.output_bounds(),
        right: Interval::new(-VALUE_LIMIT, VALUE_LIMIT)?,
    };
    Ok((program, bounds, mass))
}

fn row_output(weights: Vec<i64>, context: Vec<i64>, mass: u64) -> Result<Value, Error> {
    if weights.iter().any(|&x| x < 0) || weights.iter().sum::<i64>() as u64 > mass {
        return Err(Error::Bounds);
    }
    Ok(json!({"weights_q18": weights, "context_q18": context}))
}

fn evaluate(scores: &[i64], values: &[i64]) -> Result<Value, Error> {
    let started = Instant::now();
    let width = checked_width(scores, values)?;
    let (program, product_bounds, mass) = row_program(width)?;
    let program = Arc::new(program);
    let session = Context::new(*random::<32>()?, program.digest(), 0)?;
    let limits = program
        .work_budget()
        .checked_add(WorkBudget::product(FEATURES, true)?)?
        .limits()?;
    let [mut left, mut middle, mut right] = [
        SetupParty::new(session, Party::P0, limits)?,
        SetupParty::new(session, Party::P1, limits)?,
        SetupParty::new(session, Party::P2, limits)?,
    ];
    let [a, b, c] = [
        left.contribution()?,
        middle.contribution()?,
        right.contribution()?,
    ];
    left.receive_public(b)?;
    left.receive_public(c)?;
    middle.receive_public(a)?;
    middle.receive_public(c)?;
    right.receive_public(a)?;
    right.receive_public(b)?;
    let [a, b, c] = [
        left.share_seed()?,
        middle.share_seed()?,
        right.share_seed()?,
    ];
    left.receive_seed(b)?;
    middle.receive_seed(c)?;
    right.receive_seed(a)?;
    let [left, middle, right] = [left.finish()?, middle.finish()?, right.finish()?];
    let input_limits = Limits::default();
    let input = Operation::new(left.context(), 0, Party::P0, width, 18, input_limits)?;

    // The trusted harness splits the Q18 row and wipes the original share
    // buffers after copying each adjacent pair into its sole party owner.
    let shares = split(scores)?;
    let make_share = |p: Party| {
        let (a, b) = pair(&shares, p);
        ReplicatedShare::from_local(input, p, &a, &b, input_limits)
    };
    let mut owners = [
        Executor::new_shared(left, Arc::clone(&program), make_share(Party::P0)?)?,
        Executor::new_shared(middle, Arc::clone(&program), make_share(Party::P1)?)?,
        Executor::new_shared(right, Arc::clone(&program), make_share(Party::P2)?)?,
    ];
    drop(shares);
    let value_shares = split(values)?;
    let setup_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let mut rounds = 0;
    let mut directed_bytes = [[0; 3]; 3];
    for _ in 0..program.instructions() {
        let mut frames = Vec::new();
        for owner in &mut owners {
            frames.extend(owner.start_step()?.into_iter().flatten());
        }
        while !frames.is_empty() {
            rounds += 1;
            let mut next = Vec::new();
            for frame in frames {
                let (sender, recipient) = (frame.sender(), frame.recipient());
                let encoded = frame.encode()?;
                directed_bytes[sender as usize][recipient as usize] += encoded.as_bytes().len();
                next.extend(
                    owners[recipient as usize]
                        .receive_encoded(encoded.as_bytes(), sender)?
                        .into_iter()
                        .flatten(),
                );
            }
            frames = next;
        }
        for owner in &mut owners {
            owner.finish_step()?;
        }
    }
    let [a, b, c] = owners;
    let (a, x) = a.finish()?;
    let (b, y) = b.finish()?;
    let (c, z) = c.finish()?;
    let weights = [x, y, z];
    let context = reduce_values(
        &mut [a, b, c],
        &weights,
        &value_shares,
        product_bounds,
        &mut directed_bytes,
    )?;
    rounds += 3; // Product rotation, masked opening with correlation, and reshare.
                 // Only the local oracle inspects weights, after the shared reduction.
    let weights = reconstruct(weights.each_ref().map(|x| (x.first(), x.second())))?;
    let context = reconstruct(context.each_ref().map(|x| (x.first(), x.second())))?;
    let mut result = row_output(weights, context, mass)?;
    result["native_peer_bytes"] = json!(directed_bytes);
    result["native_peer_rounds"] = json!(rounds);
    result["setup_ns"] = json!(setup_ns);
    result["evaluation_ns"] = json!(started.elapsed().as_nanos());
    Ok(result)
}

fn serve(
    requests: usize,
    mut evaluate: impl FnMut(&[Vec<i64>]) -> Result<Value, String>,
) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines().take(requests) {
        let line = line.map_err(|error| error.to_string())?;
        let input: Zeroizing<Vec<Vec<i64>>> =
            Zeroizing::new(serde_json::from_str(&line).map_err(|error| error.to_string())?);
        let output = evaluate(&input)?;
        writeln!(stdout, "{output}")
            .and_then(|()| stdout.flush())
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn main() -> Result<(), String> {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => serve(5, |input| match input {
            [scores, values] => evaluate(scores, values).map_err(|error| format!("{error:?}")),
            _ => Err("expected scores and values".into()),
        }),
        #[cfg(unix)]
        [flag] if flag == "--processes" => process::serve(false),
        #[cfg(unix)]
        [flag, max_items, max_live_bytes] if flag == "--process-round-batch" => {
            process::round_batch::run(
                max_items.parse().map_err(|_| "invalid PUMA batch count")?,
                max_live_bytes.parse().map_err(|_| "invalid PUMA batch byte bound")?,
            )
        }
        #[cfg(unix)]
        [flag, mode] if flag == "--processes" && mode == "--keep-softmax-shared" => {
            process::serve(true)
        }
        #[cfg(unix)]
        [flag, role, mode] if flag == "--evaluator" => {
            // stdout and stderr are inherited peer sockets in this branch.
            std::panic::set_hook(Box::new(|_| {}));
            if process::evaluator(role, mode).is_err() {
                std::process::exit(1);
            }
            Ok(())
        }
        _ => Err("expected no arguments or --processes".into()),
    }
}
