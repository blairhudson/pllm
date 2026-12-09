//! Exactly two ordered raw-field Protocol-2 batches, one exclusive lease.
//! Original and auxiliary replies can be fixed one batch at a time, while
//! challenge draws and output release remain whole-request barriers.
//! No dependency transform, tentative output, numeric decoder or SDK authority.

use super::super::memory::{RequestAllocationPlan, Reservation};
use super::super::ordered_reply_fixation::{FixationError, OrderedReplies};
use super::*;

impl From<FixationError> for Error {
    fn from(value: FixationError) -> Self {
        match value {
            FixationError::Order => Self::Binding,
            FixationError::Incomplete => Self::Shape,
        }
    }
}

/// Four private claims. Drop cancels both spent attempts. Not Clone/Debug/serde.
///
/// ```compile_fail
/// use pllm_core::maverick_batch::Protocol2Request;
/// fn duplicate(r: Protocol2Request) { let _ = r.clone(); }
/// ```
///
/// ```compile_fail
/// use pllm_core::maverick_batch::{Client, Protocol2Request, ReplyView};
/// fn replay(c: &mut Client, r: Protocol2Request, replies: &[ReplyView<'_>]) {
///     let _ = c.begin_request_verification(r, replies);
///     let _ = c.begin_request_verification(r, replies);
/// }
/// ```
pub struct Protocol2Request {
    claims: [[Claim; BATCH_SIZE]; 2],
    originals: OrderedReplies<[Words; BATCH_SIZE], 2>,
    _controls: Reservation,
    lease: Lease,
}

/// All four original replies and encodings precede every primary challenge.
///
/// ```compile_fail
/// use pllm_core::maverick_batch::ChallengedRequest;
/// fn tentative(r: &ChallengedRequest) -> &[u32] { r.outputs()[0].values() }
/// ```
pub struct ChallengedRequest {
    batches: [ChallengedBatch; 2],
    auxiliary: OrderedReplies<Words, 2>,
    _controls: Reservation,
    _lease: Lease,
}

/// All four demasks appear atomically, only after both batches pass.
pub struct AcceptedRequest {
    batches: [AcceptedBatch; 2],
}

impl AcceptedRequest {
    pub fn batches(&self) -> &[AcceptedBatch; 2] {
        &self.batches
    }
}

impl Client {
    /// Observation against the actual validated material's shared allocation
    /// meter, not a reservation or caller-declared trusted-material credential.
    /// Issuance rechecks; every later buffer still reserves on the same meter.
    pub fn request_allocation_plan(&self) -> Result<RequestAllocationPlan> {
        RequestAllocationPlan::quote(&self.material.memory)
    }

    pub fn issue_request(
        &mut self,
        inputs: [[&[u32]; BATCH_SIZE]; 2],
    ) -> Result<(Protocol2Request, [[Request; BATCH_SIZE]; 2])> {
        self.issue_request_with(inputs, |memory| {
            Sparse::sample(memory, &mut OsRandom, LENGTH, PRIVACY_WEIGHT)
        })
    }

    fn issue_request_with(
        &mut self,
        inputs: [[&[u32]; BATCH_SIZE]; 2],
        mut noise: impl FnMut(&Memory) -> Result<Sparse>,
    ) -> Result<(Protocol2Request, [[Request; BATCH_SIZE]; 2])> {
        // The same counter burns TWO ordinals even on later malformed input,
        // failed preflight, entropy/allocation failure, cancellation or Busy.
        let (first, lease) = self.reserve_ordinals(Mode::Batch, 2)?;
        let mut second = first;
        second.attempt = second.attempt.checked_add(1).ok_or(Error::Attempts)?;
        for batch in inputs {
            for input in batch {
                canonical(input, DIMENSION)?;
            }
        }
        self.request_allocation_plan()?; // no allocation or entropy before quote
        let controls = self.material.memory.reserve(4096)?;
        let memory = &self.material.memory;
        let (a, ra) = self.claim(first, 0, inputs[0][0], noise(memory)?)?;
        let (b, rb) = self.claim(first, 1, inputs[0][1], noise(memory)?)?;
        let (c, rc) = self.claim(second, 0, inputs[1][0], noise(memory)?)?;
        let (d, rd) = self.claim(second, 1, inputs[1][1], noise(memory)?)?;
        Ok((
            Protocol2Request {
                claims: [[a, b], [c, d]],
                originals: OrderedReplies::new(),
                _controls: controls,
                lease,
            },
            [[ra, rb], [rc, rd]],
        ))
    }

    /// Convenience entry for a fresh request with all four original replies.
    pub fn begin_request_verification(
        &mut self,
        request: Protocol2Request,
        responses: &[ReplyView<'_>],
    ) -> Result<(ChallengedRequest, [PrimaryChallenge; 2])> {
        self.begin_request_with(request, responses, |memory| checks(memory, LENGTH))
    }

    fn begin_request_with(
        &mut self,
        request: Protocol2Request,
        responses: &[ReplyView<'_>],
        challenges: impl FnMut(&Memory) -> Result<[Sparse; REPETITIONS]>,
    ) -> Result<(ChallengedRequest, [PrimaryChallenge; 2])> {
        if responses.len() != 4 {
            return Err(Error::Shape);
        }
        // Validate ALL framing/canonical values before copying any original.
        for (claim, reply) in request.claims.iter().flatten().zip(responses) {
            self.check_header(reply.header, claim.header)?;
            canonical(reply.values, DIMENSION)?;
        }
        let request = self.fix_request_originals(request, 0, &responses[..2])?;
        let request = self.fix_request_originals(request, 1, &responses[2..])?;
        self.challenge_request_with(request, challenges)
    }

    /// Copy one complete original batch in request order (ordinals 0, then 1).
    /// No value or challenge is exposed; failure consumes the entire request.
    pub fn fix_request_originals(
        &mut self,
        request: Protocol2Request,
        ordinal: usize,
        replies: &[ReplyView<'_>],
    ) -> Result<Protocol2Request> {
        let originals = request.originals.try_fix(ordinal, |batch| {
            self.fix_originals(&request.claims[batch], replies)
        })?;
        Ok(Protocol2Request {
            originals,
            ..request
        })
    }

    /// Draw primary challenges only after both original batches are fixed.
    pub fn challenge_request(
        &mut self,
        request: Protocol2Request,
    ) -> Result<(ChallengedRequest, [PrimaryChallenge; 2])> {
        self.challenge_request_with(request, |memory| checks(memory, LENGTH))
    }

    fn challenge_request_with(
        &mut self,
        request: Protocol2Request,
        mut challenges: impl FnMut(&Memory) -> Result<[Sparse; REPETITIONS]>,
    ) -> Result<(ChallengedRequest, [PrimaryChallenge; 2])> {
        // Declare the lease FIRST so every moved private local dies before it
        // on errors/unwind. Owners also declare their lease last for Drop.
        let lease = request.lease;
        let controls = request._controls;
        let [a, b] = request.claims;
        let [oa, ob] = request.originals.finish()?;
        if !Arc::ptr_eq(&lease.0, &self.control) {
            return Err(Error::Binding);
        }
        let ea = self.encode_originals(&oa)?;
        let eb = self.encode_originals(&ob)?;
        let (a, pa) = self.prepare_encoded_batch(a, oa, ea, &mut challenges)?;
        let (b, pb) = self.prepare_encoded_batch(b, ob, eb, &mut challenges)?;
        Ok((
            ChallengedRequest {
                batches: [a, b],
                auxiliary: OrderedReplies::new(),
                _controls: controls,
                _lease: lease,
            },
            [pa, pb],
        ))
    }

    /// Convenience entry for a challenged request with both auxiliary replies.
    pub fn finish_request(
        &mut self,
        request: ChallengedRequest,
        auxiliary: &[AuxiliaryReplyView<'_>],
    ) -> Result<AcceptedRequest> {
        self.finish_request_with(request, auxiliary, |memory| {
            checks(memory, SECONDARY_LENGTH)
        })
    }

    fn finish_request_with(
        &mut self,
        request: ChallengedRequest,
        auxiliary: &[AuxiliaryReplyView<'_>],
        challenges: impl FnMut(&Memory) -> Result<[Sparse; REPETITIONS]>,
    ) -> Result<AcceptedRequest> {
        if auxiliary.len() != 2 {
            return Err(Error::Shape);
        }
        // Header/canonical validation of BOTH precedes every secondary draw.
        for (batch, reply) in request.batches.iter().zip(auxiliary) {
            self.check_header(reply.header, batch.header)?;
            canonical(reply.values, REPETITIONS * SECONDARY_DIMENSION)?;
        }
        let request = self.fix_request_auxiliary(request, 0, auxiliary[0])?;
        let request = self.fix_request_auxiliary(request, 1, auxiliary[1])?;
        self.verify_request_with(request, challenges)
    }

    /// Copy one complete auxiliary batch in request order (ordinals 0, then 1).
    /// No secondary challenge is sampled; failure consumes the entire request.
    pub fn fix_request_auxiliary(
        &mut self,
        request: ChallengedRequest,
        ordinal: usize,
        reply: AuxiliaryReplyView<'_>,
    ) -> Result<ChallengedRequest> {
        let auxiliary = request.auxiliary.try_fix(ordinal, |batch| {
            self.fix_auxiliary(&request.batches[batch], reply)
        })?;
        Ok(ChallengedRequest {
            auxiliary,
            ..request
        })
    }

    /// Draw private secondary challenges, check every batch, then release all
    /// outputs together. An incomplete auxiliary pass consumes the request.
    pub fn verify_request(&mut self, request: ChallengedRequest) -> Result<AcceptedRequest> {
        self.verify_request_with(request, |memory| checks(memory, SECONDARY_LENGTH))
    }

    fn verify_request_with(
        &mut self,
        request: ChallengedRequest,
        mut challenges: impl FnMut(&Memory) -> Result<[Sparse; REPETITIONS]>,
    ) -> Result<AcceptedRequest> {
        let [a, b] = request.auxiliary.finish()?;
        if !Arc::ptr_eq(&request._lease.0, &self.control) {
            return Err(Error::Binding);
        }
        let sa = challenges(&self.material.memory)?;
        let sb = challenges(&self.material.memory)?;
        let (ma, _ta) = self.check_equations(&request.batches[0], &a, &sa)?;
        let (mb, _tb) = self.check_equations(&request.batches[1], &b, &sb)?;
        // Arithmetic failures accumulate privately; never return first success
        // or short-circuit verification of a well-formed second batch.
        if ma | mb != 0 {
            return Err(Error::Rejected);
        }
        let outputs = [
            self.accept_batch(&request.batches[0])?,
            self.accept_batch(&request.batches[1])?,
        ];
        Ok(AcceptedRequest { batches: outputs })
    }
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
