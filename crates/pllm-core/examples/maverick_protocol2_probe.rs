//! Replay two real projection tiles through the bounded Protocol 2 capsule.
use std::io::{self, Read};
use std::time::Instant;

use pllm_core::maverick_batch::{
    preprocess, AllocationPlan, CodeDescription, Error, SetupInputs, DIMENSION, FIELD, REPEAT,
    SECONDARY_DIMENSION,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Code {
    first_permutation: Vec<u32>,
    second_permutation: Vec<u32>,
    first_scale: Vec<u32>,
    second_scale: Vec<u32>,
}

impl Code {
    fn view(&self, dimension: usize) -> CodeDescription<'_> {
        CodeDescription {
            field: FIELD,
            dimension,
            first_permutation: &self.first_permutation,
            second_permutation: &self.second_permutation,
            first_scale: &self.first_scale,
            second_scale: &self.second_scale,
        }
    }
}

#[derive(Deserialize)]
struct Workload {
    matrices: [Vec<u32>; 2],
    codes: [Code; 4],
    // Phase-major, layer-major. One Q8 activation tile per layer per phase.
    inputs: [[Vec<u32>; 2]; 2],
}

fn probe(work: Workload) -> Result<Value, Box<dyn std::error::Error>> {
    let [left, right, primary, secondary] = &work.codes;
    let [a, b] = &work.matrices;
    let source = SetupInputs {
        matrices: [a, b],
        privacy_codes: [left.view(DIMENSION), right.view(DIMENSION)],
        primary_code: primary.view(DIMENSION),
        secondary_code: secondary.view(SECONDARY_DIMENSION),
    };
    let started = Instant::now();
    let draft = preprocess(AllocationPlan::bounded()?, source)?;
    let preprocess_seconds = started.elapsed().as_secs_f64();
    let derived = draft.view().derived;
    let publication_bytes = (derived.p.iter().map(|p| p.len()).sum::<usize>()
        + derived.q.iter().map(|q| q.len()).sum::<usize>()
        + derived.q_auxiliary.len())
        * size_of::<u32>();
    let started = Instant::now();
    let (mut client, mut server) = draft.validate(source)?.split()?;
    let validation_and_split_seconds = started.elapsed().as_secs_f64();
    let inputs = work
        .inputs
        .each_ref()
        .map(|phase| phase.each_ref().map(Vec::as_slice));

    let mut metrics = None;
    let mut rejected = Vec::new();
    for fault in [None, Some("original"), Some("auxiliary")] {
        let started = Instant::now();
        let (mut owner, requests) = client.issue_request(inputs)?;
        let request_words = requests
            .iter()
            .flatten()
            .map(|r| r.view().values.len())
            .sum::<usize>();
        let mut original_words = 0;
        for (ordinal, [left, right]) in requests.iter().enumerate() {
            let left = server.evaluate(left.view())?;
            let right = server.evaluate(right.view())?;
            let mut last = right.view();
            let changed;
            if ordinal == 1 && fault == Some("original") {
                changed = corrupt(last.values);
                last.values = &changed;
            }
            original_words += left.view().values.len() + last.values.len();
            owner = client.fix_request_originals(owner, ordinal, &[left.view(), last])?;
        }
        let (mut owner, primary) = client.challenge_request(owner)?;
        let primary_words = primary
            .iter()
            .flat_map(|p| p.view().entries)
            .map(<[u32]>::len)
            .sum::<usize>();
        let mut auxiliary_words = 0;
        for (ordinal, challenge) in primary.iter().enumerate() {
            let projected = server.project(challenge.view())?;
            let mut auxiliary = projected.view();
            let changed;
            if ordinal == 1 && fault == Some("auxiliary") {
                changed = corrupt(auxiliary.values);
                auxiliary.values = &changed;
            }
            auxiliary_words += auxiliary.values.len();
            owner = client.fix_request_auxiliary(owner, ordinal, auxiliary)?;
        }
        let accepted = client.verify_request(owner);
        let seconds = started.elapsed().as_secs_f64();
        if client.has_live_window() {
            return Err("Protocol 2 lease remained live after finish".into());
        }
        if let Some(fault) = fault {
            if accepted.err() != Some(Error::Rejected) {
                return Err("Protocol 2 did not reject changed evaluator output".into());
            }
            rejected.push(fault);
            continue;
        }
        let accepted = accepted?;
        let output = accepted
            .batches()
            .each_ref()
            .map(|batch| batch.outputs().each_ref().map(|o| o.values()));
        metrics = Some(json!({
            "accepted_field_outputs": output,
            "time_to_accept_seconds": seconds,
            "masked_request_payload_bytes": request_words * size_of::<u32>(),
            "original_reply_payload_bytes": original_words * size_of::<u32>(),
            "primary_challenge_payload_bytes": primary_words * size_of::<u32>(),
            "auxiliary_reply_payload_bytes": auxiliary_words * size_of::<u32>(),
        }));
    }
    Ok(json!({
        "honest": metrics,
        "rejected_tampering": rejected,
        "derived_publication_bytes": publication_bytes,
        "preprocess_seconds": preprocess_seconds,
        "validation_and_split_seconds": validation_and_split_seconds,
        "charged_peak_bytes": client.memory_stats().charged_peak_bytes,
    }))
}

fn corrupt(words: &[u32]) -> Vec<u32> {
    words.iter().map(|&value| (value + 1) % FIELD).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    io::stdin().take(256 << 10).read_to_end(&mut data)?;
    let work = serde_json::from_slice::<Workload>(&data)?;
    if work
        .codes
        .iter()
        .map(|code| code.first_permutation.len())
        .sum::<usize>()
        != 3 * DIMENSION * REPEAT + SECONDARY_DIMENSION * REPEAT
    {
        return Err("invalid code input extent".into());
    }
    println!("{}", probe(work)?);
    Ok(())
}
