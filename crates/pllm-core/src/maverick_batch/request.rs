//! Exactly two ordered raw-field Protocol-2 batches, one exclusive lease.
//! Original and auxiliary replies can be fixed one batch at a time, while
//! challenge draws and output release remain whole-request barriers.
//! Optional fixed slot-wise dependency; no tentative output API, numeric
//! decoder or SDK authority.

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

/// First stage of two ordered Protocol-2 batches with a slot-wise dependency.
/// The second batch uses the private demasks of the first batch as inputs to
/// the same two bound matrices. Drop cancels both spent batch ordinals.
///
/// ```compile_fail
/// use pllm_core::maverick_batch::{Client, DependentProtocol2Request, ReplyView};
/// fn replay(c: &mut Client, r: DependentProtocol2Request, replies: &[ReplyView<'_>]) {
///     let _ = c.continue_dependent_request(r, replies);
///     let _ = c.continue_dependent_request(r, replies);
/// }
/// ```
///
/// ```compile_fail
/// use pllm_core::maverick_batch::DependentProtocol2Request;
/// fn expose(r: &DependentProtocol2Request) -> &[u32] { r.outputs()[0].values() }
/// ```
pub struct DependentProtocol2Request {
    first_claims: [Claim; BATCH_SIZE],
    second_header: Header,
    controls: Reservation,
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
        for batch in inputs {
            for input in batch {
                canonical(input, DIMENSION)?;
            }
        }
        self.request_allocation_plan()?; // no allocation or entropy before quote
        let controls = self.material.memory.reserve(4096)?;
        let (first_claims, first_requests) = self.request_claims(first, inputs[0], &mut noise)?;
        let (second_claims, second_requests) =
            self.request_claims(second_header(first), inputs[1], &mut noise)?;
        Ok((
            Protocol2Request {
                claims: [first_claims, second_claims],
                originals: OrderedReplies::new(),
                _controls: controls,
                lease,
            },
            [first_requests, second_requests],
        ))
    }

    /// Issue only the first two originals. No verifier challenge is drawn.
    pub fn issue_dependent_request(
        &mut self,
        inputs: [&[u32]; BATCH_SIZE],
    ) -> Result<(DependentProtocol2Request, [Request; BATCH_SIZE])> {
        self.issue_dependent_request_with(inputs, |memory| {
            Sparse::sample(memory, &mut OsRandom, LENGTH, PRIVACY_WEIGHT)
        })
    }

    fn issue_dependent_request_with(
        &mut self,
        inputs: [&[u32]; BATCH_SIZE],
        noise: impl FnMut(&Memory) -> Result<Sparse>,
    ) -> Result<(DependentProtocol2Request, [Request; BATCH_SIZE])> {
        let (first, lease) = self.reserve_ordinals(Mode::Batch, 2)?;
        for input in inputs {
            canonical(input, DIMENSION)?;
        }
        RequestAllocationPlan::quote_dependent(&self.material.memory)?;
        let controls = self.material.memory.reserve(4096)?;
        let (first_claims, requests) = self.request_claims(first, inputs, noise)?;
        Ok((
            DependentProtocol2Request {
                first_claims,
                second_header: second_header(first),
                controls,
                lease,
            },
            requests,
        ))
    }

    /// Copy both first originals before privately demasking them and issuing
    /// their descendants. Call `fix_request_originals` at ordinal 1, then
    /// use the ordinary request verifier. The saved ordinal 0 cannot be replaced.
    pub fn continue_dependent_request(
        &mut self,
        owner: DependentProtocol2Request,
        replies: &[ReplyView<'_>],
    ) -> Result<(Protocol2Request, [Request; BATCH_SIZE])> {
        self.continue_dependent_request_with(owner, replies, |memory| {
            Sparse::sample(memory, &mut OsRandom, LENGTH, PRIVACY_WEIGHT)
        })
    }

    fn continue_dependent_request_with(
        &mut self,
        owner: DependentProtocol2Request,
        replies: &[ReplyView<'_>],
        noise: impl FnMut(&Memory) -> Result<Sparse>,
    ) -> Result<(Protocol2Request, [Request; BATCH_SIZE])> {
        // Retire private claims, originals and demasks before releasing the lease.
        let lease = owner.lease;
        let controls = owner.controls;
        let first_claims = owner.first_claims;
        let fixed = self.fix_originals(&first_claims, replies)?;
        #[cfg(test)]
        super::super::testing::record(super::super::testing::FixationEvent::DependentBatchFixed);
        let memory = &self.material.memory;
        let left = demask_values(memory, &first_claims[0], fixed[0].as_slice())?;
        let right = demask_values(memory, &first_claims[1], fixed[1].as_slice())?;
        let (second_claims, requests) = self.request_claims(
            owner.second_header,
            [left.as_slice(), right.as_slice()],
            noise,
        )?;
        let originals = OrderedReplies::new().try_fix::<Error>(0, |_| Ok(fixed))?;
        Ok((
            Protocol2Request {
                claims: [first_claims, second_claims],
                originals,
                _controls: controls,
                lease,
            },
            requests,
        ))
    }

    fn request_claims(
        &self,
        header: Header,
        inputs: [&[u32]; BATCH_SIZE],
        mut noise: impl FnMut(&Memory) -> Result<Sparse>,
    ) -> Result<([Claim; BATCH_SIZE], [Request; BATCH_SIZE])> {
        let memory = &self.material.memory;
        let (a, ra) = self.claim(header, 0, inputs[0], noise(memory)?)?;
        let (b, rb) = self.claim(header, 1, inputs[1], noise(memory)?)?;
        Ok(([a, b], [ra, rb]))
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

// The request owner always reserves two contiguous ordinals, checked by the
// ledger before returning the first header.
fn second_header(first: Header) -> Header {
    Header {
        attempt: first.attempt + 1,
        ..first
    }
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
