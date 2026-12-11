//! Native retained row boundary. Each role admits its own request position on
//! an authenticated channel. There is no scalar import or dealer opening.
use super::*;

pub(in crate::masked_wire_reference) const WIDTH: usize = 896;

/// Nearest, ties-to-even integer to `896 * 2^24 * 10^-6`.
pub const GENERATED_ENERGY_GUARD: u64 = 15_032;

mod control;
#[cfg(test)]
mod generated_source_pair;
mod owned;
mod producer_range;
mod row_sum;
mod source_producer;
#[cfg(test)]
pub(in crate::masked_wire_reference) use row_sum::join_completed_rows;
pub(crate) use producer_range::checked_dot_range;
pub use producer_range::checked_projection_residual_range;
pub use source_producer::{SourceProducer, SourceProducerPin};
pub use owned::{LocalGeneratedEnergy, LocalGeneratedRequest, LocalTiledNormRequest};
pub use control::{
    AcceptedGamma, AcceptedIndex, AcceptedInterval, AcceptedInverse, AcceptedNormalization,
    AcceptedPair, AcceptedProduct, AcceptedTruncation, ControlFrame, ControlLink, EvaluatorRequest,
    GammaDealer, GammaPosition, GammaResources, IndexDealer, IndexPosition, IndexResources,
    IntervalDealer, IntervalEvaluator, IntervalPosition, IntervalResources, InverseDealer,
    InversePosition, InverseResources, ManagedRequest, NormalizationDealer, NormalizationPosition,
    NormalizationResources, ProductDealer, ProductPosition, ProductResources, PublicGamma,
    PublicGammaPin, TruncationDealer, TruncationPosition, TruncationResources, CONTROL_BYTES,
    SourceDealerRequest, SourceEvaluatorRequest,
};
pub(in crate::masked_wire_reference) use control::{
    IntervalMaskLoan, IntervalReadLoan, IntervalValueLoan,
};

#[derive(Clone, Copy)]
pub struct Position {
    pub plan: [u8; 32],
    pub request: [u8; 32],
    pub session: [u8; 32],
    pub operation: [u8; 32],
    pub first_tensor_index: u64,
    pub consumer: [u8; 32],
    pub use_ordinal: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Principal {
    Dealer,
    Evaluator(u8),
}

/// Trusted local generated-source metadata. This pin conveys no authority to
/// import a checkpoint or to select a profile from an incoming record.
#[derive(Clone, Copy)]
pub struct GeneratedEnergyPin {
    pub source: [u8; 32],
    pub norm_site: [u8; 32],
    pub guard: u64,
    pub commitment: [u8; 32],
}

impl GeneratedEnergyPin {
    pub fn commitment(
        source: [u8; 32],
        norm_site: [u8; 32],
        projection: &TiledProjection<'_>,
    ) -> Result<[u8; 32], Error> {
        if source == [0; 32] || norm_site == [0; 32] {
            return Err(Error::Context);
        }
        if projection.outputs != WIDTH {
            return Err(Error::Domain);
        }
        let limit = energy_limit(WIDTH, GENERATED_ENERGY_GUARD)?;
        Ok(Sha256::new()
            .chain_update(b"pllm.sigma.generated-rmsnorm-energy.v1\0")
            .chain_update(b"epsilon=1e-6|nearest-ties-even-sum-q24\0")
            .chain_update(source)
            .chain_update(norm_site)
            .chain_update(projection.digest)
            .chain_update([OUTPUT_BITS, SHIFT, 24])
            .chain_update((WIDTH as u64).to_le_bytes())
            .chain_update(BOUND.to_le_bytes())
            .chain_update(GENERATED_ENERGY_GUARD.to_le_bytes())
            .chain_update(limit.to_le_bytes())
            .finalize()
            .into())
    }
}

#[derive(Clone, Copy)]
enum EnergyProfile {
    Legacy,
    Generated {
        source: [u8; 32],
        commitment: [u8; 32],
    },
    Source {
        source: [u8; 32],
        commitment: [u8; 32],
        guard: u64,
        gamma: [u8; 32],
    },
}

impl EnergyProfile {
    fn guard(self) -> u64 {
        match self {
            Self::Legacy => GUARD,
            Self::Generated { .. } => GENERATED_ENERGY_GUARD,
            Self::Source { guard, .. } => guard,
        }
    }

    fn bind_addend(self, release: &mut Release) {
        // The first retained frame must refuse a different profile before
        // reading floor or square material. Legacy residual bytes stay exact.
        release.binding = self.addend_binding(release.binding);
    }

    fn addend_binding(self, projection_binding: [u8; 32]) -> [u8; 32] {
        match self {
            Self::Legacy => projection_binding,
            Self::Generated { commitment, .. } => Sha256::new()
                .chain_update(b"pllm.sigma.generated-rmsnorm-addend.v1\0")
                .chain_update(projection_binding)
                .chain_update(commitment)
                .finalize()
                .into(),
            // Source-backed rows sum original masks/values locally, with no
            // clear-residual addend frame.
            Self::Source { .. } => projection_binding,
        }
    }
}

/// A loan of the original sealed index, created only by its retaining owner.
pub(in crate::masked_wire_reference) struct InverseIndexLoan<'a> {
    word: &'a u64,
    budget: &'a arithmetic::Budget,
    principal: Principal,
    row: Position,
    row_issuance: [u8; 32],
    predecessor: [u8; 32],
    position: IndexPosition,
}

impl<'a> InverseIndexLoan<'a> {
    pub(in crate::masked_wire_reference) fn bind(
        self,
        next: InversePosition,
        budget: &arithmetic::Budget,
        principal: Principal,
    ) -> Result<(Position, [u8; 32], [u8; 32], &'a u64), Error> {
        if self.principal != principal
            || !std::ptr::eq(self.budget, budget)
            || [[0; 32], self.row_issuance, self.position.issuance].contains(&next.issuance)
            || [[0; 32], self.position.output_wire].contains(&next.output_wire)
        {
            return Err(Error::Context);
        }
        Ok((
            self.row,
            self.predecessor,
            self.position.output_wire,
            self.word,
        ))
    }
}

/// One local admission slot. The authenticated request owner must create it
/// once per principal and ordered position, before reading producer material.
/// Recreating the authenticated admission is outside this native boundary.
pub struct Admission<'b> {
    position: Option<Position>,
    source: [u8; 32],
    profile: EnergyProfile,
    principal: Principal,
    issuance: Option<[u8; 32]>,
    budget: &'b arithmetic::Budget,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Binding {
    digest: [u8; 32],
    managed: bool,
    guard: u64,
    public_source: Option<[u8; 32]>,
    expected_gamma: Option<[u8; 32]>,
}

impl<'b> Admission<'b> {
    pub fn new(
        position: Position,
        source: &TiledProjection<'_>,
        principal: Principal,
        budget: &'b arithmetic::Budget,
    ) -> Self {
        Self {
            position: Some(position),
            source: source.digest,
            profile: EnergyProfile::Legacy,
            principal,
            issuance: None,
            budget,
        }
    }

    /// Admit the generated-only native producer at a locally pinned site.
    /// Managed request transport continues to use its legacy admission.
    fn new_generated(
        position: Position,
        projection: &TiledProjection<'_>,
        pin: GeneratedEnergyPin,
        principal: Principal,
        budget: &'b arithmetic::Budget,
    ) -> Result<Self, Error> {
        if pin.norm_site != position.operation
            || pin.guard != GENERATED_ENERGY_GUARD
            || matches!(principal, Principal::Evaluator(2..))
            || GeneratedEnergyPin::commitment(pin.source, pin.norm_site, projection)?
                != pin.commitment
        {
            return Err(Error::Context);
        }
        Ok(Self {
            profile: EnergyProfile::Generated {
                source: pin.source,
                commitment: pin.commitment,
            },
            ..Self::new(position, projection, principal, budget)
        })
    }

    /// Reserve the sole managed attempt in the authenticated request owner.
    /// The owner supplies the expected position, principal and fresh issuance
    /// from local admission, and must retain this slot across transport changes.
    /// Never create one from an incoming frame or on reconnect.
    fn new_channel(
        position: Position,
        source: &TiledProjection<'_>,
        principal: Principal,
        issuance: [u8; 32],
        budget: &'b arithmetic::Budget,
    ) -> Self {
        Self {
            issuance: Some(issuance),
            ..Self::new(position, source, principal, budget)
        }
    }

    fn claim(
        &mut self,
        row: &ProjectionRow<'_, '_>,
        principal: Principal,
    ) -> Result<Position, Error> {
        let position = self.position.take().ok_or(Error::Consumed)?;
        if self.principal != principal
            || row.projection.digest != self.source
            || row.session != position.session
            || row.first != position.first_tensor_index
        {
            return Err(Error::Context);
        }
        Ok(position)
    }

    pub fn prepare(
        &mut self,
        row: ProjectionRow<'_, '_>,
        residual_q24: &[i64],
    ) -> Result<Prepared<'b>, Error> {
        let position = self.claim(&row, Principal::Dealer)?;
        self.prepare_claimed(position, row, residual_q24, |_| Ok(()))
    }

    fn prepare_claimed(
        &self,
        position: Position,
        mut row: ProjectionRow<'_, '_>,
        residual_q24: &[i64],
        project: impl FnOnce(&mut ProjectionRow<'_, '_>) -> Result<(), Error>,
    ) -> Result<Prepared<'b>, Error> {
        let limit = row
            .projection
            .validate_energy_inputs(residual_q24, self.profile.guard())?;
        let width = row.projection.outputs;
        let storage = self.reserve_dealer(width)?;
        project(&mut row)?;
        let (wire, residual, addend) =
            row.prepare_floor_input(residual_q24, |release| self.profile.bind_addend(release))?;
        let mut prepared = self.prepare_backing(position, wire, residual, limit, storage)?;
        prepared.addend = addend;
        Ok(prepared)
    }

    fn reserve_dealer(&self, width: usize) -> Result<DealerStorage<'b>, Error> {
        let count = width.div_ceil(MAX_LANES);
        let staging = self
            .budget
            .reserve(frame_bytes(width)? + count * size_of::<TilePackets<'_>>())
            .map_err(arithmetic_error)?;
        let floors = Floors::reserve::<DealerInput<'_>>(count, self.budget)?;
        Ok(DealerStorage { floors, staging })
    }

    fn prepare_backing(
        &self,
        position: Position,
        wire: Wire,
        residual: Release,
        limit: u64,
        storage: DealerStorage<'b>,
    ) -> Result<Prepared<'b>, Error> {
        self.prepare_borrowed(position, wire, &residual, limit, storage)
    }

    fn prepare_borrowed(
        &self,
        position: Position,
        mut wire: Wire,
        residual: &Release,
        limit: u64,
        DealerStorage {
            mut floors,
            staging,
        }: DealerStorage<'b>,
    ) -> Result<Prepared<'b>, Error> {
        let binding = bind(
            position,
            self.source,
            self.issuance,
            &mut wire,
            residual.masks.len(),
            self.profile,
            limit,
        );
        let (tiles, mask) = issue_tiles(&wire, &residual.masks, self.budget, |floor| {
            floors.tiles.push(floor);
        })?;
        Ok(Prepared {
            addend: Vec::new(),
            tiles,
            pending: DealerPending(DealerInput {
                binding,
                mask,
                floors,
            }),
            _staging: staging,
        })
    }

    /// Runs the final bound completion exchange on the authenticated peer
    /// channel. A failed tile, peer rejection, or cancellation burns this slot.
    /// The completion digest stays evaluator-to-evaluator; sending it to the
    /// mask owner would let that owner test guesses about the energy.
    pub fn evaluate(
        &mut self,
        row: ProjectionRow<'_, '_>,
        role: u8,
        addend: &[u8],
        read: impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let position = self.claim(&row, Principal::Evaluator(role))?;
        if role > 1 || self.issuance.is_some() {
            return Err(Error::Context);
        }
        let storage = self.reserve_evaluator(row.projection.outputs)?;
        self.evaluate_claimed(position, row, role, storage, addend, (read, exchange))
    }

    /// Claim before reading even the first addend byte. `read` is the already
    /// authenticated dealer channel, `exchange` the separate evaluator link.
    #[cfg(test)]
    fn evaluate_channel(
        &mut self,
        row: ProjectionRow<'_, '_>,
        role: u8,
        read: impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let position = self.claim(&row, Principal::Evaluator(role))?;
        if role > 1 || self.issuance.is_none() {
            return Err(Error::Context);
        }
        let storage = self.reserve_evaluator(row.projection.outputs)?;
        self.evaluate_channel_claimed(position, row, role, storage, read, exchange)
    }

    fn evaluate_channel_claimed(
        &self,
        position: Position,
        row: ProjectionRow<'_, '_>,
        role: u8,
        storage: EvaluatorStorage<'b>,
        mut read: impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let bytes = frame_bytes(row.projection.outputs)?;
        let _lease = self.budget.reserve(bytes).map_err(arithmetic_error)?;
        let mut addend = Zeroizing::new(
            crate::shared_allocation::allocate(bytes, self.budget).map_err(arithmetic_error)?,
        );
        addend.resize(bytes, 0);
        read(&mut addend).map_err(arithmetic_error)?;
        self.evaluate_claimed(position, row, role, storage, &addend, (read, exchange))
    }

    fn reserve_evaluator(&self, width: usize) -> Result<EvaluatorStorage<'b>, Error> {
        energy_limit(width, self.profile.guard())?;
        let floors = Floors::reserve::<EvaluatorInput<'_>>(width.div_ceil(MAX_LANES), self.budget)?;
        let ready = self
            .budget
            .reserve(size_of::<Ready<'_>>())
            .map_err(arithmetic_error)?;
        Ok(EvaluatorStorage { floors, ready })
    }

    fn evaluate_claimed(
        &self,
        position: Position,
        row: ProjectionRow<'_, '_>,
        role: u8,
        storage: EvaluatorStorage<'b>,
        addend: &[u8],
        (read, exchange): (
            impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
            impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
        ),
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let (wire, residual) =
            row.channel_floor_input(addend, |release| self.profile.bind_addend(release))?;
        self.evaluate_backing(position, wire, residual, role, storage, (read, exchange))
    }

    fn evaluate_backing(
        &self,
        position: Position,
        wire: Wire,
        residual: Release,
        role: u8,
        storage: EvaluatorStorage<'b>,
        io: (
            impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
            impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
        ),
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        self.evaluate_borrowed(position, wire, &residual, role, storage, io)
    }

    fn evaluate_borrowed(
        &self,
        position: Position,
        mut wire: Wire,
        residual: &Release,
        role: u8,
        storage: EvaluatorStorage<'b>,
        (read, mut exchange): (
            impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
            impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
        ),
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let width = residual.masks.len();
        let guard = self.profile.guard();
        let limit = energy_limit(width, guard)?;
        let EvaluatorStorage { mut floors, ready } = storage;
        let binding = bind(
            position,
            self.source,
            self.issuance,
            &mut wire,
            width,
            self.profile,
            limit,
        );
        let word = evaluate_tiles(
            &wire,
            &residual.masks,
            role,
            guard,
            self.budget,
            (read, &mut exchange),
            |floor| floors.tiles.push(floor),
        )?;
        let _incoming_lease = self.budget.reserve(32).map_err(arithmetic_error)?;
        let incoming = exchange(&completion(binding, role, &word), 32)?;
        if *incoming != completion(binding, role ^ 1, &word) {
            return Err(Error::Context);
        }
        Ok((
            Completed(EvaluatorInput {
                binding,
                role,
                word,
                floors,
            }),
            Ready {
                binding,
                role,
                _lease: ready,
            },
        ))
    }
}

fn bind(
    position: Position,
    source: [u8; 32],
    issuance: Option<[u8; 32]>,
    wire: &mut Wire,
    width: usize,
    profile: EnergyProfile,
    limit: u64,
) -> Binding {
    let mut hash = Sha256::new()
        .chain_update(b"pllm.masked-wire.retained-unsigned-row-energy.v1\0")
        .chain_update(source)
        .chain_update(position.plan)
        .chain_update(position.request)
        .chain_update(position.session)
        .chain_update(position.operation)
        .chain_update(position.first_tensor_index.to_le_bytes())
        .chain_update(position.consumer)
        .chain_update(position.use_ordinal.to_le_bytes())
        .chain_update(wire.binding)
        .chain_update(wire.nonce)
        .chain_update([OUTPUT_BITS, SHIFT, 24])
        .chain_update((width as u64).to_le_bytes())
        .chain_update(BOUND.to_le_bytes())
        .chain_update(profile.guard().to_le_bytes())
        .chain_update(limit.to_le_bytes());
    let (public_source, expected_gamma) = match profile {
        EnergyProfile::Legacy => (None, None),
        EnergyProfile::Generated { source, commitment } => {
            hash.update(commitment);
            (Some(source), None)
        }
        EnergyProfile::Source { source, commitment, gamma, .. } => {
            hash.update(commitment);
            (Some(source), Some(gamma))
        }
    };
    if let Some(issuance) = issuance {
        hash.update(b"pllm.masked-wire.managed-issuance.v1\0");
        hash.update(issuance);
    }
    wire.binding = hash.finalize().into();
    Binding {
        digest: wire.binding,
        managed: issuance.is_some(),
        guard: profile.guard(),
        public_source,
        expected_gamma,
    }
}

fn completion(binding: Binding, role: u8, word: &u64) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.masked-wire.retained-row-ready.v1\0")
        .chain_update(binding.digest)
        .chain_update([role])
        .chain_update(word.to_le_bytes())
        .finalize()
        .into()
}

struct Floors<'b, Tile> {
    tiles: Vec<Tile>,
    _lease: Lease<'b>,
}

struct EvaluatorStorage<'b> {
    floors: Floors<'b, arithmetic::MaskedOutput<'b>>,
    ready: Lease<'b>,
}

struct DealerStorage<'b> {
    floors: Floors<'b, arithmetic::OutputMasks<'b>>,
    staging: Lease<'b>,
}

impl<'b, Tile> Floors<'b, Tile> {
    fn reserve<Owner>(count: usize, budget: &'b arithmetic::Budget) -> Result<Self, Error> {
        let lease = budget
            .reserve(size_of::<Owner>() + count * size_of::<Tile>())
            .map_err(arithmetic_error)?;
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(count)
            .map_err(|_| Error::Resource)?;
        Ok(Self {
            tiles,
            _lease: lease,
        })
    }
}

pub struct Prepared<'b> {
    addend: Vec<u8>,
    tiles: Vec<TilePackets<'b>>,
    pending: DealerPending<'b>,
    _staging: Lease<'b>,
}

impl<'b> Prepared<'b> {
    pub fn addend(&self) -> &[u8] {
        &self.addend
    }

    pub fn tiles(&self) -> &[TilePackets<'b>] {
        &self.tiles
    }

    pub fn retire_packets(self) -> DealerPending<'b> {
        self.pending
    }
}

/// Role-local completion receipt for the dealer gate. Contains no masked word
/// or commitment to that word.
pub struct Ready<'b> {
    binding: Binding,
    role: u8,
    _lease: Lease<'b>,
}

pub struct Completed<'b>(EvaluatorInput<'b>);
pub struct DealerPending<'b>(DealerInput<'b>);

/// One role's authority to enter the successor after bilateral completion.
/// Moving the receipt into this permit keeps its original charge alive.
pub struct Permit<'b>(Ready<'b>);

impl<'b> Completed<'b> {
    pub fn into_input(self, permit: Permit<'_>) -> Result<EvaluatorInput<'b>, Error> {
        if self.0.binding.managed
            || self.0.binding != permit.0.binding
            || self.0.role != permit.0.role
        {
            return Err(Error::Context);
        }
        Ok(self.0)
    }
}

impl<'b> DealerPending<'b> {
    /// A missing, reordered or foreign receipt prevents authorization of
    /// either evaluator and burns the pending dealer material.
    pub fn into_input<'r>(
        self,
        receipts: [Option<Ready<'r>>; 2],
    ) -> Result<(DealerInput<'b>, [Permit<'r>; 2]), Error> {
        let [Some(left), Some(right)] = receipts else {
            return Err(Error::Context);
        };
        if self.0.binding.managed
            || left.role != 0
            || right.role != 1
            || left.binding != self.0.binding
            || right.binding != self.0.binding
        {
            return Err(Error::Context);
        }
        Ok((self.0, [Permit(left), Permit(right)]))
    }
}

/// Opaque successor inputs. The next native consumer must take these by move.
/// Neither role can read or serialize the scalar through this boundary.
#[allow(dead_code)] // Retained for the separate native successor.
pub struct EvaluatorInput<'b> {
    binding: Binding,
    role: u8,
    word: Zeroizing<u64>,
    floors: Floors<'b, arithmetic::MaskedOutput<'b>>,
}

#[allow(dead_code)] // Retained for the separate native successor.
pub struct DealerInput<'b> {
    binding: Binding,
    mask: Zeroizing<u64>,
    floors: Floors<'b, arithmetic::OutputMasks<'b>>,
}

#[cfg(test)]
mod tests;
