//! Native retained row boundary. Each role admits its own request position on
//! an authenticated channel. There is no scalar import or dealer opening.
use super::*;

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

/// One local admission slot. The authenticated request owner must create it
/// once per principal and ordered position, before reading producer material.
/// Recreating the authenticated admission is outside this native boundary.
pub struct Admission<'b> {
    position: Option<Position>,
    source: [u8; 32],
    principal: Principal,
    budget: &'b arithmetic::Budget,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Binding([u8; 32]);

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
            principal,
            budget,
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
        row.projection.validate_row_energy(residual_q24)?;
        let width = row.projection.outputs;
        let limit = energy_limit(width)?;
        let count = width.div_ceil(MAX_LANES);
        let staging = self
            .budget
            .reserve(frame_bytes(width)? + count * size_of::<TilePackets<'_>>())
            .map_err(arithmetic_error)?;
        let mut floors = Floors::reserve::<DealerInput<'_>>(count, self.budget)?;
        let (mut wire, residual, addend) = row.prepare_floor_input(residual_q24)?;
        let binding = bind(position, self.source, &mut wire, width, limit);
        let (tiles, mask) = issue_tiles(&wire, &residual.masks, self.budget, |floor| {
            floors.tiles.push(floor);
        })?;
        Ok(Prepared {
            addend,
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
        mut exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(Completed<'b>, Ready<'b>), Error> {
        let position = self.claim(&row, Principal::Evaluator(role))?;
        if role > 1 {
            return Err(Error::Context);
        }
        let width = row.projection.outputs;
        let limit = energy_limit(width)?;
        let mut floors =
            Floors::reserve::<EvaluatorInput<'_>>(width.div_ceil(MAX_LANES), self.budget)?;
        let ready_lease = self
            .budget
            .reserve(size_of::<Ready<'_>>())
            .map_err(arithmetic_error)?;
        let (mut wire, residual) = row.channel_floor_input(addend)?;
        let binding = bind(position, self.source, &mut wire, width, limit);
        let word = evaluate_tiles(
            &wire,
            &residual.masks,
            role,
            self.budget,
            read,
            &mut exchange,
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
                _lease: ready_lease,
            },
        ))
    }
}

fn bind(
    position: Position,
    source: [u8; 32],
    wire: &mut Wire,
    width: usize,
    limit: u64,
) -> Binding {
    wire.binding = Sha256::new()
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
        .chain_update(GUARD.to_le_bytes())
        .chain_update(limit.to_le_bytes())
        .finalize()
        .into();
    Binding(wire.binding)
}

fn completion(binding: Binding, role: u8, word: &u64) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.masked-wire.retained-row-ready.v1\0")
        .chain_update(binding.0)
        .chain_update([role])
        .chain_update(word.to_le_bytes())
        .finalize()
        .into()
}

struct Floors<'b, Tile> {
    tiles: Vec<Tile>,
    _lease: Lease<'b>,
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
/// or commitment to that word. Native-only; the wire ingress is a separate step.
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
        if self.0.binding != permit.0.binding || self.0.role != permit.0.role {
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
        if left.role != 0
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
