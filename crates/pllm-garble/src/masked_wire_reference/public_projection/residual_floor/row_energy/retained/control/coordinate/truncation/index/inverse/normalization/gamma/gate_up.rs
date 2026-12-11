//! Generated role-local pair authorization. The projections remain coupled
//! linear images of gamma's words; no new mask or activation material exists.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::generated_source_pair;
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use std::cell::Cell;
use zeroize::Zeroize;

mod acknowledgement;

const READY: &[u8; 8] = b"PLLMUR01";
const GRANT: &[u8; 8] = b"PLLMUG01";
const STAGED: &[u8; 8] = b"PLLMUS01";
const TERMINAL: [u8; 1] = [10];
const RING_MASK: u64 = (1 << OUTPUT_BITS) - 1;
const PACKED_COEFFICIENT_BYTES: usize = size_of::<[[i16; WIDTH]; 2]>();
const _: () = assert!(PACKED_COEFFICIENT_BYTES == 3_584);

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
    scanned: &Cell<bool>,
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
    scanned.set(true);
    // Certify the exact PairPermit operands before staging and before
    // allocating the pair binding hash state. Legacy bindings stay intact.
    let source_profile = generated_source_pair::digest(gamma.codes) == generated_source_pair::GAMMA;
    if source_profile {
        generated_source_pair::certify(guard, gamma.codes, rows)?;
    }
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
    if source_profile {
        h.update(generated_source_pair::CERTIFICATE);
    }
    Ok(h.finalize().into())
}

struct PairPermit<'b, 'trace, Tile, Predecessor> {
    dots: Zeroizing<[u64; 2]>,
    tiles: Option<[Tile; TILES]>,
    gamma_lease: Option<Lease<'b>>,
    predecessor: Predecessor,
    lease: Lease<'b>,
    retirement: Retirement<'trace, Tile>,
}

struct Retirement<'trace, Tile> {
    before_gamma: usize,
    native_tile_charge: usize,
    addresses: [*const u64; TILES],
    values: fn(&Tile) -> &[u64],
    observed: &'trace Cell<Option<bool>>,
    successor: bool,
}

impl<Tile, Predecessor> PairPermit<'_, '_, Tile, Predecessor> {
    fn workspace_bytes() -> usize {
        size_of::<Self>()
            + size_of::<GammaSchedule>()
            + size_of::<Sha256>()
            + size_of::<MatrixGeometry>()
            + size_of::<[u64; MAX_LANES]>()
            + 4 * CONTROL_BYTES
            + 3 * 32
    }

    fn charge(successor: bool) -> usize {
        let successor_bytes = if successor {
            size_of::<&dyn Fn()>() + size_of::<Sha256>() + 3 * 32
        } else {
            0
        };
        PACKED_COEFFICIENT_BYTES + Self::workspace_bytes() + successor_bytes
    }

    fn reserve(budget: &arithmetic::Budget, successor: bool) -> Result<Lease<'_>, Error> {
        // The borrowed static rows have no admitted source owner. Charge their
        // packed representation once per principal, plus the reused decode tile.
        budget
            .reserve(Self::charge(successor))
            .map_err(arithmetic_error)
    }
}

impl<Tile, Predecessor> Drop for PairPermit<'_, '_, Tile, Predecessor> {
    fn drop(&mut self) {
        let budget = self.lease.budget;
        let gamma_lease = self.gamma_lease.take().unwrap();
        let gamma_charge = gamma_lease.bytes;
        let tiles = self.tiles.take().unwrap();
        let trace = &self.retirement;
        let same_backings =
            tiles.each_ref().map(|tile| (trace.values)(tile).as_ptr()) == trace.addresses;
        let before_tiles = budget.used_bytes();
        self.dots.zeroize();
        let dots_retired = *self.dots == [0; 2];
        // The native owners zeroize/free their Vec fields before their native
        // leases drop. Sample before that destruction and between drop steps,
        // with the original gamma wrapper charge and new pair charge still live.
        drop(tiles);
        let after_tiles = budget.used_bytes();
        drop(gamma_lease);
        let after_gamma = budget.used_bytes();
        let expected_pair = Self::charge(trace.successor);
        trace.observed.set(Some(
            dots_retired
                && same_backings
                && self.lease.bytes == expected_pair
                && before_tiles == after_tiles + trace.native_tile_charge
                && after_tiles == after_gamma + gamma_charge
                && after_gamma == trace.before_gamma + expected_pair,
        ));
        // Ancestors and the pair lease drop only after the observations.
    }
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

#[test]
fn distinct_source_pair_checks_actual_operands_before_staging() {
    const BF16_GAMMA_PATTERN: [u16; 8] = [
        0x4050, 0xc100, 0x3f80, 0xbf00, 0x0000, 0x3980, 0xb980, 0x3f80,
    ];
    const BF16_GAMMA_SHA256: [u8; 32] =
        *b"\xf3\x84\xc1\x41\xd9\xfe\x9c\x47\x03\x78\x45\x9b\xa1\xa0\x21\xc8\x5b\xf5\x71\x3e\x38\x5c\xab\x23\xe9\x31\x72\x16\xf9\xc0\x53\x2b";
    let gamma_codes = generated_source_pair::decode_bf16(
        std::array::from_fn(|lane| BF16_GAMMA_PATTERN[lane % BF16_GAMMA_PATTERN.len()]),
        BF16_GAMMA_SHA256,
    );
    let row = |tiles: [i16; 4], lane_one| {
        let mut row = std::array::from_fn(|lane| tiles[lane / MAX_LANES]);
        row[1] = lane_one;
        row
    };
    let gate = row([2, -3, 4, -6], 159);
    let up = row([-8, 10, -11, 13], -236);
    let guard = 15_032;
    let position = Position {
        plan: [1; 32],
        request: [2; 32],
        session: [3; 32],
        operation: [4; 32],
        first_tensor_index: 0,
        consumer: [5; 32],
        use_ordinal: 0,
    };
    let gamma = PublicGamma::bind_at_guard(
        PublicGammaPin {
            source: [6; 32],
            norm_site: position.operation,
            commitment: PublicGamma::commitment_at_guard(
                [6; 32],
                position.operation,
                guard,
                &gamma_codes,
            )
            .unwrap(),
        },
        guard,
        &gamma_codes,
    )
    .unwrap();
    let scanned = Cell::new(false);
    let bind = |rows| {
        pair_binding(
            [7; 32],
            GammaSchedule {
                row: position,
                binding: [7; 32],
            },
            position,
            &gamma,
            rows,
            &scanned,
        )
    };
    assert!(bind([&gate, &up]).is_ok());
    assert!(scanned.get());
    let mut wide_gate = gate;
    wide_gate[1] += 1;
    let mut wide_up = up;
    wide_up[1] -= 1;
    assert!(matches!(bind([&wide_gate, &up]), Err(Error::Domain)));
    assert!(matches!(bind([&gate, &wide_up]), Err(Error::Domain)));
    let mut replaced = gate;
    replaced[1] -= 1;
    assert!(matches!(bind([&replaced, &up]), Err(Error::Context)));
}

impl<'b, Link: ControlLink> AcceptedGamma<'b, Link> {
    pub(in crate::masked_wire_reference) fn pair_terminal_oracle(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
    ) -> Result<Zeroizing<[u64; 2]>, Error> {
        self.complete_pair(position, gamma, next, rows, scanned, retired, None)?
            .ok_or(Error::Context)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::masked_wire_reference) fn pair_successor_stand_in(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
        on_admitted: &dyn Fn(),
    ) -> Result<(), Error> {
        self.complete_pair(
            position,
            gamma,
            next,
            rows,
            scanned,
            retired,
            Some(on_admitted),
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_pair(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
        successor: Option<&dyn Fn()>,
    ) -> Result<Option<Zeroizing<[u64; 2]>>, Error> {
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
        let lease =
            PairPermit::<arithmetic::OutputMasks<'_>, AcceptedNormalization<'_, Link>>::reserve(
                row._lease.budget,
                successor.is_some(),
            )?;
        let binding = pair_binding(self.0.binding, expected, row.position, gamma, rows, scanned)?;
        let admission = successor
            .map(|_| {
                acknowledgement::binding(
                    binding,
                    position,
                    row.issuance,
                    next,
                    gamma,
                    rows,
                    #[cfg(test)]
                    &row.continuations[0],
                )
            })
            .transpose()?;
        let native_tile_charge = (0..TILES).try_fold(0, |bytes, tile| {
            let quote =
                arithmetic::resources(profile(tile_lanes(tile))).map_err(arithmetic_error)?;
            Ok::<_, Error>(bytes + quote.dealer_reservation_bytes)
        })?;
        let GammaCustody {
            predecessor,
            _masks: tiles,
            before_gamma,
            _lease: gamma_lease,
            ..
        } = self.0;
        let mut pair = PairPermit {
            dots: Zeroizing::new([0; 2]),
            retirement: Retirement {
                before_gamma,
                native_tile_charge,
                addresses: tiles.each_ref().map(|tile| tile.values().as_ptr()),
                values: arithmetic::OutputMasks::values,
                observed: retired,
                successor: successor.is_some(),
            },
            tiles: Some(tiles),
            gamma_lease: Some(gamma_lease),
            predecessor,
            lease,
        };
        let links = &mut pair.predecessor.0.row.continuations;
        for (role, link) in links.iter_mut().enumerate() {
            live(deadline)?;
            receive(READY, binding, role as u8, |record| {
                link.read_control(record, deadline)
            })?;
        }
        project(
            pair.tiles
                .as_ref()
                .unwrap()
                .iter()
                .map(|tile| tile.values()),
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
        if let (Some(admission), Some(on_admitted)) = (admission, successor) {
            acknowledgement::admit(links, admission, deadline)?;
            on_admitted();
            #[cfg(test)]
            {
                for link in links.iter_mut() {
                    link.mock_pair_deliver(admission, pair.lease.budget, deadline)?;
                }
                Link::mock_pair_release(links, admission, pair.lease.budget, deadline)?;
            }
            return Ok(None);
        }
        // No marker before both staged receipts. These test-only sends are
        // sequential: a failed second send cannot retract the first marker.
        // The dealer returns no masks unless both sends succeed.
        for link in links {
            live(deadline)?;
            link.send_material(&TERMINAL, deadline)?;
        }
        Ok(Some(Zeroizing::new(*pair.dots)))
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
        exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
    ) -> Result<Zeroizing<[u64; 2]>, Error> {
        self.complete_pair(
            position, gamma, next, rows, role, peer, exchange, scanned, retired, false,
        )?
        .ok_or(Error::Context)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::masked_wire_reference) fn pair_successor_stand_in<Peer>(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        role: u8,
        peer: &mut Peer,
        exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
    ) -> Result<(), Error> {
        self.complete_pair(
            position, gamma, next, rows, role, peer, exchange, scanned, retired, true,
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_pair<Peer>(
        self,
        position: Position,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        rows: [&[i16; WIDTH]; 2],
        role: u8,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
        scanned: &Cell<bool>,
        retired: &Cell<Option<bool>>,
        successor: bool,
    ) -> Result<Option<Zeroizing<[u64; 2]>>, Error> {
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
        let lease =
            PairPermit::<arithmetic::MaskedOutput<'_>, PendingNormalization<'_, Link>>::reserve(
                row._lease.budget,
                successor,
            )?;
        let binding = pair_binding(self.binding, expected, row.position, gamma, rows, scanned)?;
        let admission = successor
            .then(|| {
                acknowledgement::binding(
                    binding,
                    position,
                    row.issuance,
                    next,
                    gamma,
                    rows,
                    #[cfg(test)]
                    &row.link,
                )
            })
            .transpose()?;
        let PendingGamma {
            _outputs: tiles,
            predecessor,
            before_gamma,
            _lease: gamma_lease,
            ..
        } = self;
        // Independent native output quote: ring words, one owner and one
        // logical 64-byte allocator allowance per zeroizing tile.
        let native_tile_charge =
            WIDTH * size_of::<u64>() + TILES * (size_of::<arithmetic::MaskedOutput<'_>>() + 64);
        let mut pair = PairPermit {
            dots: Zeroizing::new([0; 2]),
            retirement: Retirement {
                before_gamma,
                native_tile_charge,
                addresses: tiles.each_ref().map(|tile| tile.values().as_ptr()),
                values: arithmetic::MaskedOutput::values,
                observed: retired,
                successor,
            },
            tiles: Some(tiles),
            gamma_lease: Some(gamma_lease),
            predecessor,
            lease,
        };
        let link = &mut pair.predecessor.row.link;
        #[cfg(test)]
        if let Some(admission) = admission {
            link.mock_pair_arm(admission);
        }
        live(deadline)?;
        link.send_control(&frame(READY, binding, role), deadline)?;
        receive(GRANT, binding, role, |record| {
            link.read_control(record, deadline)
        })?;
        project(
            pair.tiles
                .as_ref()
                .unwrap()
                .iter()
                .map(|tile| tile.values()),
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
        link.send_control(&frame(STAGED, binding, role), deadline)?;
        if let Some(admission) = admission {
            acknowledgement::receive_admission(link, admission, role, deadline)?;
            // The PairPermit itself is the private staging owner: the mock
            // importer and retirement wait run before its backings can drop.
            #[cfg(test)]
            link.mock_pair_import(pair.lease.budget, deadline)?;
            link.wait_for_retirement(deadline)?;
            return Ok(None);
        }
        let mut marker = [0];
        link.read_material(&mut marker, deadline)?;
        if marker != TERMINAL {
            return Err(Error::Context);
        }
        live(deadline)?;
        Ok(Some(Zeroizing::new(*pair.dots)))
    }
}
