//! Source-bound fixed-link ingress. Neither side receives clear operands.
use super::*;

const PREFLIGHT: Staging = Staging {
    ready: b"PLLMYR01",
    permit: b"PLLMYP01",
    staged: b"PLLMYS01",
};

fn reserve_producer<'b>(budget: &'b arithmetic::Budget) -> Result<Lease<'b>, Error> {
    budget
        .reserve(
            2 * WIDTH * size_of::<u64>()
                + size_of::<SourceProducer<'_, '_>>()
                + 2 * size_of::<ProjectionRow<'_, '_>>(),
        )
        .map_err(arithmetic_error)
}

/// One source-backed dealer attempt. Exactly one slot per scheduled issuance
/// must be installed by the authenticated owner, as with `ManagedRequest`.
pub struct SourceDealerRequest<'p, 'a, 'b, Link> {
    producer: SourceProducer<'p, 'a>,
    attempt: Attempt<'b, [Link; 2]>,
    _producer: Lease<'b>,
}

impl<'p, 'a, 'b, Link: ControlLink> SourceDealerRequest<'p, 'a, 'b, Link> {
    pub fn new(
        producer: SourceProducer<'p, 'a>,
        budget: &'b arithmetic::Budget,
        links: [Link; 2],
        deadline: Instant,
    ) -> Result<Self, Error> {
        Ok(Self {
            attempt: Attempt::new(
                producer.admission(Principal::Dealer, budget),
                links,
                deadline,
                4,
            )?,
            producer,
            _producer: reserve_producer(budget)?,
        })
    }

    /// Drive both already-authorized masked predecessors. The trusted adapter
    /// owns protocol scratch and uses the same links and deadline; it must
    /// keep original input encoding at the input owner. Incomplete, replaced
    /// or wrong-principal rows cannot stage energy material.
    pub fn finish(
        self,
        project: impl FnOnce(
            &mut [ProjectionRow<'p, 'a>; 2],
            [&mut Link; 2],
            Instant,
        ) -> Result<(), Error>,
    ) -> Result<AcceptedPair<'b, Link>, Error> {
        let Self {
            producer,
            mut attempt,
            _producer,
        } = self;
        let deadline = attempt.deadline;
        live(deadline)?;
        let position = producer.position;
        let storage = attempt.admission.reserve_dealer(WIDTH)?;
        let mut rows = producer.rows()?;
        PREFLIGHT.accept(&mut attempt.links, producer.binding, deadline)?;
        let [left, right] = &mut attempt.links;
        project(&mut rows, [left, right], deadline)?;
        let (wire, sum) = producer.finish(rows, false)?;
        live(deadline)?;
        let limit = energy_limit(WIDTH, attempt.admission.profile.guard())?;
        let prepared = attempt
            .admission
            .prepare_backing(position, wire, sum, limit, storage)?;
        attempt.accept_row(position, prepared)
    }
}

/// One source-backed evaluator attempt with a pinned authenticated endpoint.
pub struct SourceEvaluatorRequest<'p, 'a, 'b, Link> {
    producer: SourceProducer<'p, 'a>,
    attempt: Attempt<'b, Link>,
    _producer: Lease<'b>,
}

impl<'p, 'a, 'b, Link: ControlLink> SourceEvaluatorRequest<'p, 'a, 'b, Link> {
    pub fn new(
        producer: SourceProducer<'p, 'a>,
        role: u8,
        budget: &'b arithmetic::Budget,
        link: Link,
        deadline: Instant,
    ) -> Result<Self, Error> {
        if role > 1 {
            return Err(Error::Context);
        }
        Ok(Self {
            attempt: Attempt::new(
                producer.admission(Principal::Evaluator(role), budget),
                link,
                deadline,
                2,
            )?,
            producer,
            _producer: reserve_producer(budget)?,
        })
    }

    pub fn run<Peer>(
        self,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut [ProjectionRow<'p, 'a>; 2],
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(), Error> {
        let mut staged = self.stage(peer, project, exchange)?;
        staged.link.wait_for_retirement(staged.deadline)
    }

    pub fn stage_interval<Peer>(
        self,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut [ProjectionRow<'p, 'a>; 2],
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
        expected: IntervalPosition,
    ) -> Result<IntervalEvaluator<'b, Link>, Error> {
        self.stage(peer, project, exchange)?.read_interval(expected)
    }

    fn stage<Peer>(
        self,
        peer: &mut Peer,
        project: impl FnOnce(
            &mut [ProjectionRow<'p, 'a>; 2],
            &mut Link,
            &mut Peer,
            Instant,
        ) -> Result<(), Error>,
        mut exchange: impl FnMut(&mut Peer, &[u8], usize, Instant) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<PrivateStage<'b, Link>, Error> {
        let Self {
            producer,
            mut attempt,
            _producer,
        } = self;
        let deadline = attempt.deadline;
        live(deadline)?;
        let Principal::Evaluator(role) = attempt.admission.principal else {
            return Err(Error::Context);
        };
        let position = producer.position;
        let storage = attempt.admission.reserve_evaluator(WIDTH)?;
        let mut rows = producer.rows()?;
        let link = &mut attempt.links;
        PREFLIGHT.stage(link, producer.binding, role, deadline)?;
        project(&mut rows, link, peer, deadline)?;
        let (wire, sum) = producer.finish(rows, true)?;
        live(deadline)?;
        let (completed, ready) = attempt.admission.evaluate_backing(
            position,
            wire,
            sum,
            role,
            storage,
            (
                |bytes| {
                    link.read_material(bytes, deadline)
                        .map_err(|_| arithmetic::Error::Context)
                },
                |outgoing, expected| exchange(peer, outgoing, expected, deadline),
            ),
        )?;
        attempt.stage_row(position, completed, ready)
    }
}
