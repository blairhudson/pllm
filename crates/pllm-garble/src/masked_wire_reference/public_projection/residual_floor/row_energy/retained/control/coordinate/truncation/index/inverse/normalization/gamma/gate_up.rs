//! Generated role-local pair authorization. The projections remain coupled
//! linear images of gamma's words; no new mask or activation material exists.
use super::*;
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};

const READY: &[u8; 8] = b"PLLMUR01";
const GRANT: &[u8; 8] = b"PLLMUG01";
const STAGED: &[u8; 8] = b"PLLMUS01";
const TERMINAL: [u8; 1] = [10];
const RING_MASK: u64 = (1 << OUTPUT_BITS) - 1;

fn row_key(row: Position) -> [u8; 32] {
    Sha256::new()
        .chain_update(row.plan)
        .chain_update(row.request)
        .chain_update(row.session)
        .chain_update(row.operation)
        .chain_update(row.first_tensor_index.to_le_bytes())
        .chain_update(row.consumer)
        .chain_update(row.use_ordinal.to_le_bytes())
        .finalize()
        .into()
}

fn pair_binding(
    actual: [u8; 32],
    expected: GammaSchedule,
    row: Position,
    gamma: &PublicGamma<'_>,
    rows: [&[i16; WIDTH]; 2],
) -> Result<[u8; 32], Error> {
    if actual != expected.binding || row_key(row) != row_key(expected.row) {
        return Err(Error::Context);
    }
    // Bound the second Q12 floor, then the ring50 Q24 dot. This fixture does
    // not certify the narrower ring40/SiLU/up input envelopes.
    let guard = gamma.energy_guard.ok_or(Error::Context)?;
    let square_limit = ((WIDTH as u128) << 48) * 129 / (u128::from(guard) * 128);
    let inverse = (square_limit.isqrt() as u64).min(native::TABLE_MAX);
    let first = (BOUND * inverse).div_ceil(1 << SHIFT);
    let second = (u128::from(first) * u128::from(i16::MIN.unsigned_abs())).div_ceil(1 << SHIFT);
    let mut h = Sha256::new()
        .chain_update(b"pllm.sigma.generated.post-norm-pair.v1\0q12*q12->q24|gate,up\0")
        .chain_update(row_key(row))
        .chain_update(actual);
    for coefficients in rows {
        let mut l1 = 0u128;
        for &code in coefficients {
            h.update(code.to_le_bytes());
            l1 += u128::from(code.unsigned_abs());
        }
        if second * l1 >= u128::from(PRODUCT_LIMIT) {
            return Err(Error::Domain);
        }
    }
    Ok(h.finalize().into())
}

struct PairPermit<'b, Owner> {
    dots: Zeroizing<[u64; 2]>,
    owner: Owner,
    _lease: Lease<'b>,
}

fn reserve<'b, Owner>(budget: &'b arithmetic::Budget) -> Result<Lease<'b>, Error> {
    // Borrow fixture coefficient rows and gamma's charged backings. Charge
    // transition metadata, one reused decoded tile, control and peer scratch.
    budget
        .reserve(
            size_of::<PairPermit<'_, Owner>>()
                + size_of::<GammaSchedule>()
                + size_of::<Sha256>()
                + size_of::<MatrixGeometry>()
                + size_of::<[u64; MAX_LANES]>()
                + size_of::<[*const u64; TILES]>()
                + 4 * CONTROL_BYTES
                + 3 * 32,
        )
        .map_err(arithmetic_error)
}

fn project<'a>(
    tiles: impl Iterator<Item = &'a [u64]>,
    rows: [&[i16; WIDTH]; 2],
    deadline: Instant,
    dots: &mut [u64; 2],
) -> Result<(), Error> {
    let mut first = 0;
    let mut decoded = [0u64; MAX_LANES];
    for words in tiles {
        let end = first + words.len();
        let geometry = MatrixGeometry::new(1, words.len(), 1, MatrixLayout::OutputInput)
            .map_err(|_| Error::Domain)?;
        for (coefficients, dot) in rows.iter().zip(dots.iter_mut()) {
            for (out, &code) in decoded.iter_mut().zip(&coefficients[first..end]) {
                *out = i64::from(code) as u64;
            }
            accumulate_resident(
                &decoded[..words.len()],
                &[words],
                &mut [std::slice::from_mut(dot)],
                geometry,
                &mut || live(deadline).is_err(),
            )
            .map_err(|_| Error::Context)?;
        }
        first = end;
    }
    for dot in dots {
        *dot &= RING_MASK;
    }
    live(deadline)
}

impl<'b, Link: ControlLink> AcceptedGamma<'b, Link> {
    pub(in crate::masked_wire_reference) fn pair_terminal_oracle(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
    ) -> Result<Zeroizing<[u64; 2]>, Error> {
        let prev = &self.0.predecessor.0;
        let row = &prev.row;
        let deadline = row.deadline;
        live(deadline)?;
        let expected = GammaSchedule::new(
            position,
            row.issuance,
            row.dealer.binding,
            prev.position,
            prev.binding,
            gamma,
            next,
            self.0._masks.iter().map(|tile| tile.values().len()),
        )?;
        let binding = pair_binding(self.0.binding, expected, row.position, gamma, rows)?;
        let budget = row._lease.budget;
        let original_bytes = budget.used_bytes();
        let backings = self.0._masks.each_ref().map(|tile| tile.values().as_ptr());
        let lease = reserve::<Self>(budget)?;
        let mut pair = PairPermit {
            dots: Zeroizing::new([0; 2]),
            owner: self,
            _lease: lease,
        };
        let owner = &mut pair.owner.0;
        let links = &mut owner.predecessor.0.row.continuations;
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            receive(READY, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
        }
        project(
            owner._masks.iter().map(|tile| tile.values()),
            rows,
            deadline,
            &mut pair.dots,
        )?;
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            link.send_control(&frame(GRANT, binding, role as u8), deadline)?;
        }
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            receive(STAGED, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
        }
        // This existing material transport carries only a test marker after
        // both receipts. No role gets an oracle on partial completion.
        assert_eq!(
            owner._masks.each_ref().map(|tile| tile.values().as_ptr()),
            backings
        );
        assert!(budget.used_bytes() > original_bytes);
        for link in links {
            live(deadline)?;
            link.send_material(&TERMINAL, deadline)?;
        }
        Ok(Zeroizing::new(*pair.dots))
    }
}

impl<'b, Link: ControlLink> PendingGamma<'b, Link> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::masked_wire_reference) fn pair_terminal_oracle<Peer>(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        role: u8,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<Zeroizing<[u64; 2]>, Error> {
        let prev = &self.predecessor;
        let row = &prev.row;
        let deadline = row.deadline;
        live(deadline)?;
        if role > 1 || role != row.input.role {
            return Err(Error::Context);
        }
        let expected = GammaSchedule::new(
            position,
            row.issuance,
            row.input.binding,
            prev.position,
            prev.binding,
            gamma,
            next,
            self._outputs.iter().map(|tile| tile.values().len()),
        )?;
        let binding = pair_binding(self.binding, expected, row.position, gamma, rows)?;
        let budget = row._lease.budget;
        let original_bytes = budget.used_bytes();
        let backings = self._outputs.each_ref().map(|tile| tile.values().as_ptr());
        let lease = reserve::<Self>(budget)?;
        let mut pair = PairPermit {
            dots: Zeroizing::new([0; 2]),
            owner: self,
            _lease: lease,
        };
        let link = &mut pair.owner.predecessor.row.link;
        live(deadline)?;
        link.send_control(&frame(READY, binding, role), deadline)?;
        receive(GRANT, binding, role, |record| {
            link.read_control(record, deadline)
        })?;
        project(
            pair.owner._outputs.iter().map(|tile| tile.values()),
            rows,
            deadline,
            &mut pair.dots,
        )?;
        // Both evaluators finish the MAC and agree on the two common masked
        // words before either can stage. The dealer sees neither word.
        let agreement = Sha256::new()
            .chain_update(b"pllm.sigma.generated.pair-peer.v1\0")
            .chain_update(binding)
            .chain_update(pair.dots[0].to_le_bytes())
            .chain_update(pair.dots[1].to_le_bytes());
        confirm(agreement, role, peer, deadline, &mut exchange)?;
        live(deadline)?;
        assert_eq!(
            pair.owner
                ._outputs
                .each_ref()
                .map(|tile| tile.values().as_ptr()),
            backings
        );
        assert!(budget.used_bytes() > original_bytes);
        link.send_control(&frame(STAGED, binding, role), deadline)?;
        let mut marker = [0];
        link.read_material(&mut marker, deadline)?;
        if marker != TERMINAL {
            return Err(Error::Context);
        }
        live(deadline)?;
        Ok(Zeroizing::new(*pair.dots))
    }
}
