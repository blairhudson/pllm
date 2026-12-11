//! Retained public affine coefficient stage. Each principal scales
//! only its own first-floor words; a fresh GapARS converts Q24 back to Q12.
use super::*;

#[cfg(all(test, unix))]
mod gate_up;
#[cfg(test)]
mod gate_up_tests;

const NORMALIZED_BOUND: u64 = (BOUND * native::TABLE_MAX).div_ceil(1 << SHIFT);
const PRODUCT_LIMIT: u64 = 1 << (OUTPUT_BITS - 2);
const GAMMA: Staging = Staging {
    ready: b"PLLMGR01",
    permit: b"PLLMGP01",
    staged: b"PLLMGS01",
};

/// From trusted local schedule metadata, never from an incoming record.
/// `source` identifies the immutable public source; `norm_site` is the
/// retained row's semantic operation ID.
#[derive(Clone, Copy)]
pub struct PublicGammaPin {
    pub source: [u8; 32],
    pub norm_site: [u8; 32],
    pub commitment: [u8; 32],
}

/// Borrowed immutable public signed-i16 floor-Q12 coefficients in lane order.
pub struct PublicGamma<'a> {
    pin: PublicGammaPin,
    codes: &'a [i16; WIDTH],
    energy_guard: Option<u64>,
}

impl<'a> PublicGamma<'a> {
    pub(in crate::masked_wire_reference) fn matches_source(
        &self,
        source: [u8; 32],
        site: [u8; 32],
        guard: u64,
    ) -> bool {
        self.pin.source == source && self.pin.norm_site == site && self.energy_guard == Some(guard)
    }

    pub(in crate::masked_wire_reference) fn digest(&self) -> [u8; 32] {
        self.pin.commitment
    }

    /// Commit already-quantized ordered signed-i16 floor-Q12 encodings.
    pub fn commitment(
        source: [u8; 32],
        norm_site: [u8; 32],
        codes: &[i16; WIDTH],
    ) -> Result<[u8; 32], Error> {
        Self::commitment_inner(source, norm_site, codes, None)
    }

    /// Commit coefficients against the authenticated producer's energy guard.
    /// This does not attest checkpoint bytes or supply a producer capability.
    pub fn commitment_at_guard(
        source: [u8; 32],
        norm_site: [u8; 32],
        guard: u64,
        codes: &[i16; WIDTH],
    ) -> Result<[u8; 32], Error> {
        Self::commitment_inner(source, norm_site, codes, Some(guard))
    }

    fn commitment_inner(
        source: [u8; 32],
        norm_site: [u8; 32],
        codes: &[i16; WIDTH],
        guard: Option<u64>,
    ) -> Result<[u8; 32], Error> {
        if source == [0; 32] || norm_site == [0; 32] {
            return Err(Error::Context);
        }
        let (hash, normalized_bound) = if let Some(guard) = guard {
            energy_limit(WIDTH, guard)?;
            // If D is the lower endpoint of the inverse table bucket in
            // units of 128, then 128 * E < D * 129 / 128. E is at least
            // the admitted guard. Bound the largest inverse accordingly.
            let square_limit = ((WIDTH as u128) << 48) * 129 / (u128::from(guard) * 128);
            let inverse_bound = (square_limit.isqrt() as u64).min(native::TABLE_MAX);
            (
                Sha256::new()
                    .chain_update(b"pllm.sigma.retained-public-gamma-energy-guard.v1\0")
                    .chain_update(native::TABLE_SHA256)
                    .chain_update(guard.to_le_bytes()),
                (BOUND * inverse_bound).div_ceil(1 << SHIFT),
            )
        } else {
            (
                Sha256::new().chain_update(b"pllm.sigma.generated-public-gamma.v1\0"),
                NORMALIZED_BOUND,
            )
        };
        let mut hash = hash
            .chain_update(b"signed-i16-le-floor-q12|paired-retained-gapars50-12\0")
            .chain_update(source)
            .chain_update(norm_site)
            .chain_update((WIDTH as u64).to_le_bytes())
            .chain_update(normalized_bound.to_le_bytes())
            .chain_update(PRODUCT_LIMIT.to_le_bytes());
        for &code in codes {
            // This absolute proof covers both signed endpoints, including the
            // extra unit that floor can add on the negative side.
            if normalized_bound * u64::from(code.unsigned_abs()) >= PRODUCT_LIMIT {
                return Err(Error::Domain);
            }
            hash.update(code.to_le_bytes());
        }
        Ok(hash.finalize().into())
    }

    pub fn bind(pin: PublicGammaPin, codes: &'a [i16; WIDTH]) -> Result<Self, Error> {
        Self::bind_inner(pin, codes, None)
    }

    pub fn bind_at_guard(
        pin: PublicGammaPin,
        guard: u64,
        codes: &'a [i16; WIDTH],
    ) -> Result<Self, Error> {
        Self::bind_inner(pin, codes, Some(guard))
    }

    fn bind_inner(
        pin: PublicGammaPin,
        codes: &'a [i16; WIDTH],
        energy_guard: Option<u64>,
    ) -> Result<Self, Error> {
        if Self::commitment_inner(pin.source, pin.norm_site, codes, energy_guard)? != pin.commitment
        {
            return Err(Error::Context);
        }
        Ok(Self {
            pin,
            codes,
            energy_guard,
        })
    }

    fn scale(&self, tile: usize, words: &[u64]) -> Zeroizing<[u64; MAX_LANES]> {
        let mut scaled = Zeroizing::new([0; MAX_LANES]);
        let codes = &self.codes[tile * MAX_LANES..][..words.len()];
        let ring = (1 << OUTPUT_BITS) - 1;
        // If M = x + r, then g*M - g*r = g*x in the same ring.
        for ((out, &word), &code) in scaled.iter_mut().zip(words).zip(codes) {
            *out = word.wrapping_mul(i64::from(code) as u64) & ring;
        }
        scaled
    }
}

/// Fresh successor pinned independently at each request principal.
#[derive(Clone, Copy)]
pub struct GammaPosition {
    pub issuance: [u8; 32],
    pub output_wire: [u8; 32],
}

struct GammaSchedule {
    row: Position,
    binding: [u8; 32],
}

impl GammaSchedule {
    fn new(
        row: Position,
        row_issuance: [u8; 32],
        producer: Binding,
        previous: NormalizationPosition,
        predecessor: [u8; 32],
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        lanes: impl Iterator<Item = usize>,
    ) -> Result<Self, Error> {
        if gamma.pin.norm_site != row.operation
            || producer.expected_gamma.is_some_and(|expected| {
                gamma.pin.commitment != expected || gamma.energy_guard != Some(producer.guard)
            })
            || gamma.energy_guard.is_some_and(|guard| {
                !producer.managed
                    || guard != producer.guard
                    || Some(gamma.pin.source) != producer.public_source
            })
            || [[0; 32], row_issuance, previous.issuance].contains(&next.issuance)
            || [[0; 32], previous.output_wire].contains(&next.output_wire)
        {
            return Err(Error::Context);
        }
        if !lanes.eq((0..TILES).map(tile_lanes)) {
            return Err(Error::Domain);
        }
        let binding = Sha256::new()
            .chain_update(b"pllm.sigma.retained.public-gamma-second-floor.v1\0")
            .chain_update(predecessor)
            .chain_update(gamma.pin.commitment)
            .chain_update(next.issuance)
            .chain_update(next.output_wire)
            .chain_update((MAX_LANES as u64).to_le_bytes())
            .finalize()
            .into();
        Ok(Self { row, binding })
    }

    fn tile(&self, tile: usize) -> Context {
        let first = self.row.first_tensor_index + (tile * MAX_LANES) as u64;
        let identify = |tag| {
            Sha256::new()
                .chain_update(self.binding)
                .chain_update(first.to_le_bytes())
                .chain_update((tile_lanes(tile) as u64).to_le_bytes())
                .chain_update([tag])
                .finalize()
                .into()
        };
        Context {
            plan: self.row.plan,
            session: self.row.session,
            operation: identify(0),
            input_wire: identify(1),
            output_wire: identify(2),
            first_tensor_index: first,
        }
    }
}

/// Additional logical capacity while first-floor custody remains charged.
/// Includes all tiles before I/O; excludes the borrowed public source and
/// any external transport copies.
pub struct GammaResources {
    pub dealer: usize,
    pub evaluator_per_role: usize,
    pub combined: usize,
}

#[allow(dead_code)] // Concrete transition storage in addition to native leases.
struct IssueControls<'b, Link> {
    input: AcceptedNormalization<'b, Link>,
    output: Result<GammaDealer<'b, Link>, Error>,
    accepted: Result<AcceptedGamma<'b, Link>, Error>,
    masks: [Option<arithmetic::OutputMasks<'b>>; TILES],
    issued: Result<(arithmetic::OutputMasks<'b>, [material::Packet<'b>; 2]), arithmetic::Error>,
    scaled: Zeroizing<[u64; MAX_LANES]>,
    schedule: GammaSchedule,
    context: Context,
    control: [ControlFrame; 4],
}

#[allow(dead_code)] // Includes peer-only agreement and receive storage.
struct EvaluateControls<'b, Link> {
    input: PendingNormalization<'b, Link>,
    output: Result<PendingGamma<'b, Link>, Error>,
    tiles: [Option<arithmetic::MaskedOutput<'b>>; TILES],
    floor: Result<arithmetic::Party<'b>, arithmetic::Error>,
    steps: [Result<Step<'b>, arithmetic::Error>; 2],
    scaled: Zeroizing<[u64; MAX_LANES]>,
    incoming: Zeroizing<Vec<u8>>,
    agreement: Sha256,
    completion: [Zeroizing<[u8; 32]>; 3],
    schedule: GammaSchedule,
    context: Context,
    control: [ControlFrame; 2],
}

impl GammaResources {
    pub fn for_link<Link: ControlLink>() -> Result<Self, Error> {
        let mut dealer = size_of::<IssueControls<'_, Link>>();
        let mut evaluator_per_role = size_of::<EvaluateControls<'_, Link>>();
        for tile in 0..TILES {
            let spec = profile(tile_lanes(tile));
            let issuer = material::channel_issuer_bytes(spec).map_err(arithmetic_error)?;
            let receiver = material::resources(spec).map_err(arithmetic_error)?;
            let floor = arithmetic::resources(spec).map_err(arithmetic_error)?;
            dealer = dealer.checked_add(issuer).ok_or(Error::Resource)?;
            evaluator_per_role = evaluator_per_role
                .checked_add(receiver.combined_reservation_bytes)
                .and_then(|bytes| bytes.checked_add(floor.frame_bytes))
                .ok_or(Error::Resource)?;
        }
        let combined = evaluator_per_role
            .checked_mul(2)
            .and_then(|roles| roles.checked_add(dealer))
            .filter(|&bytes| bytes <= crate::shared_allocation::MAX_ALLOCATION_BYTES)
            .ok_or(Error::Resource)?;
        Ok(Self {
            dealer,
            evaluator_per_role,
            combined,
        })
    }
}

struct GammaCustody<'b, Link> {
    predecessor: AcceptedNormalization<'b, Link>,
    _masks: [arithmetic::OutputMasks<'b>; TILES],
    binding: [u8; 32],
    #[cfg(all(test, unix))]
    before_gamma: usize,
    _lease: Lease<'b>,
}

/// Material delivery alone does not authorize use of the affine output.
pub struct GammaDealer<'b, Link>(Option<GammaCustody<'b, Link>>);

/// Opaque pair past both staged receipts; no per-role release.
pub struct AcceptedGamma<'b, Link>(GammaCustody<'b, Link>);

impl<Link: ControlLink> AcceptedGamma<'_, Link> {
    pub fn retire(self) {
        drop(self.0);
    }
}

impl<'b, Link: ControlLink> GammaDealer<'b, Link> {
    pub fn accept(&mut self) -> Result<AcceptedGamma<'b, Link>, Error> {
        let mut custody = self.0.take().ok_or(Error::Consumed)?;
        let row = &mut custody.predecessor.0.row;
        GAMMA.accept(&mut row.continuations, custody.binding, row.deadline)?;
        Ok(AcceptedGamma(custody))
    }
}

impl<'b, Link: ControlLink> AcceptedNormalization<'b, Link> {
    pub fn issue_gamma(
        mut self,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
    ) -> Result<GammaDealer<'b, Link>, Error> {
        let row = &mut self.0.row;
        let deadline = row.deadline;
        live(deadline)?;
        let schedule = GammaSchedule::new(
            row.position,
            row.issuance,
            row.dealer.binding,
            self.0.position,
            self.0.binding,
            gamma,
            next,
            self.0.masks.iter().map(|tile| tile.values().len()),
        )?;
        #[cfg(all(test, unix))]
        let before_gamma = row._lease.budget.used_bytes();
        let mut lease = row
            ._lease
            .budget
            .reserve(GammaResources::for_link::<Link>()?.dealer)
            .map_err(arithmetic_error)?;
        let mut masks = [const { None }; TILES];
        for (tile, (input, slot)) in self.0.masks.iter().zip(&mut masks).enumerate() {
            live(deadline)?;
            let lanes = tile_lanes(tile);
            let spec = profile(lanes);
            let scaled = gamma.scale(tile, input.values());
            let native = lease
                .split(material::channel_issuer_bytes(spec).map_err(arithmetic_error)?)
                .map_err(arithmetic_error)?;
            let (output, packets) = material::issue_channel_reserved(
                spec,
                schedule.tile(tile),
                &scaled[..lanes],
                native,
            )
            .map_err(arithmetic_error)?;
            for (link, packet) in row.continuations.iter_mut().zip(packets) {
                live(deadline)?;
                link.send_material(packet.as_bytes(), deadline)?;
            }
            *slot = Some(output);
        }
        live(deadline)?;
        Ok(GammaDealer(Some(GammaCustody {
            predecessor: self,
            _masks: masks.map(|tile| tile.expect("complete scheduled coverage")),
            binding: schedule.binding,
            #[cfg(all(test, unix))]
            before_gamma,
            _lease: lease,
        })))
    }
}

pub(in super::super::super::super::super::super::super) struct PendingGamma<'b, Link> {
    _outputs: [arithmetic::MaskedOutput<'b>; TILES],
    predecessor: PendingNormalization<'b, Link>,
    #[cfg(all(test, unix))]
    binding: [u8; 32],
    #[cfg(all(test, unix))]
    before_gamma: usize,
    _lease: Lease<'b>,
}

impl<'b, Link: ControlLink> PendingNormalization<'b, Link> {
    pub(in super::super::super::super::super::super::super) fn stage_gamma<Peer>(
        mut self,
        gamma: &PublicGamma<'_>,
        next: GammaPosition,
        peer: &mut Peer,
        mut exchange: impl FnMut(&mut Peer, &[&[u8]], &mut [u8], Instant) -> Result<(), Error>,
    ) -> Result<PendingGamma<'b, Link>, Error> {
        let row = &mut self.row;
        let deadline = row.deadline;
        live(deadline)?;
        let schedule = GammaSchedule::new(
            row.position,
            row.issuance,
            row.input.binding,
            self.position,
            self.binding,
            gamma,
            next,
            self.outputs.iter().map(|tile| tile.values().len()),
        )?;
        let budget = row._lease.budget;
        #[cfg(all(test, unix))]
        let before_gamma = budget.used_bytes();
        let mut lease = budget
            .reserve(GammaResources::for_link::<Link>()?.evaluator_per_role)
            .map_err(arithmetic_error)?;
        let role = row.input.role;
        let mut outputs = [const { None }; TILES];
        let mut agreement = Sha256::new()
            .chain_update(b"pllm.sigma.retained.public-gamma.peer-completion.v1\0")
            .chain_update(schedule.binding);
        for (tile, (input, slot)) in self.outputs.iter().zip(&mut outputs).enumerate() {
            live(deadline)?;
            let lanes = tile_lanes(tile);
            let spec = profile(lanes);
            let cost = material::resources(spec).map_err(arithmetic_error)?;
            let native = lease
                .split(cost.combined_reservation_bytes)
                .map_err(arithmetic_error)?;
            let mut floor = material::receive_channel_reserved(
                spec,
                schedule.tile(tile),
                role,
                native,
                |bytes| {
                    row.link
                        .read_material(bytes, deadline)
                        .map_err(|_| arithmetic::Error::Context)
                },
            )
            .map_err(arithmetic_error)?;
            let frame_bytes = arithmetic::resources(spec)
                .map_err(arithmetic_error)?
                .frame_bytes;
            let mut incoming = Zeroizing::new(
                crate::shared_allocation::allocate(frame_bytes, budget)
                    .map_err(arithmetic_error)?,
            );
            incoming.resize(frame_bytes, 0);
            let scaled = gamma.scale(tile, input.values());
            let output = finish_floor(
                &mut floor,
                &scaled[..lanes],
                &mut incoming,
                peer,
                deadline,
                &mut exchange,
            )?;
            for word in output.values() {
                agreement.update(word.to_le_bytes());
            }
            *slot = Some(output);
        }
        confirm(agreement, role, peer, deadline, &mut exchange)?;
        GAMMA.stage(&mut row.link, schedule.binding, role, deadline)?;
        Ok(PendingGamma {
            _outputs: outputs.map(|tile| tile.expect("complete scheduled coverage")),
            predecessor: self,
            #[cfg(all(test, unix))]
            binding: schedule.binding,
            #[cfg(all(test, unix))]
            before_gamma,
            _lease: lease,
        })
    }
}

impl<Link: ControlLink> PendingGamma<'_, Link> {
    pub(in super::super::super::super::super::super::super) fn wait_for_retirement(
        self,
    ) -> Result<(), Error> {
        self.predecessor.wait_for_retirement()
    }
}

#[cfg(test)]
#[test]
fn gamma_guard_must_match_retained_energy_owner() {
    let source = [1; 32];
    let site = [2; 32];
    let guard = 15032;
    let codes = [i16::MIN; WIDTH];
    assert!(matches!(
        PublicGamma::commitment(source, site, &codes),
        Err(Error::Domain)
    ));
    assert!(matches!(
        PublicGamma::commitment_at_guard(source, site, 0, &codes),
        Err(Error::Domain)
    ));
    let commitment = PublicGamma::commitment_at_guard(source, site, guard, &codes).unwrap();
    let pin = PublicGammaPin {
        source,
        norm_site: site,
        commitment,
    };
    assert!(matches!(
        PublicGamma::bind_at_guard(pin, guard + 1, &codes),
        Err(Error::Context)
    ));
    let gamma = PublicGamma::bind_at_guard(pin, guard, &codes).unwrap();
    let schedule = |producer_guard, public_source, expected_gamma| {
        GammaSchedule::new(
            Position {
                plan: [3; 32],
                request: [4; 32],
                session: [5; 32],
                operation: site,
                first_tensor_index: 0,
                consumer: [6; 32],
                use_ordinal: 0,
            },
            [7; 32],
            Binding {
                digest: [8; 32],
                managed: true,
                guard: producer_guard,
                public_source,
                expected_gamma,
            },
            NormalizationPosition {
                issuance: [9; 32],
                output_wire: [10; 32],
            },
            [11; 32],
            &gamma,
            GammaPosition {
                issuance: [12; 32],
                output_wire: [13; 32],
            },
            (0..TILES).map(tile_lanes),
        )
    };
    assert!(schedule(guard, Some(source), None).is_ok());
    assert!(schedule(guard, Some(source), Some(commitment)).is_ok());
    assert!(matches!(
        schedule(1, Some(source), None),
        Err(Error::Context)
    ));
    assert!(matches!(
        schedule(guard, Some([99; 32]), None),
        Err(Error::Context)
    ));
    assert!(matches!(
        schedule(guard, Some(source), Some([99; 32])),
        Err(Error::Context)
    ));
    assert!(matches!(schedule(guard, None, None), Err(Error::Context)));
}

#[cfg(test)]
impl<Link: ControlLink> AcceptedGamma<'_, Link> {
    pub(in super::super::super::super::super::super::super) fn terminal_oracle(
        &mut self,
        marker: u8,
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        let row = &mut self.0.predecessor.0.row;
        for link in &mut row.continuations {
            link.send_material(&[marker], row.deadline)?;
        }
        Ok(Zeroizing::new(
            self.0
                ._masks
                .iter()
                .flat_map(|tile| tile.values().iter().copied())
                .collect(),
        ))
    }
}

#[cfg(test)]
impl<Link: ControlLink> PendingGamma<'_, Link> {
    pub(in super::super::super::super::super::super::super) fn terminal_oracle(
        mut self,
        marker: u8,
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        let row = &mut self.predecessor.row;
        let mut incoming = [0];
        row.link.read_material(&mut incoming, row.deadline)?;
        if incoming != [marker] {
            return Err(Error::Context);
        }
        live(row.deadline)?;
        Ok(Zeroizing::new(
            self._outputs
                .iter()
                .flat_map(|tile| tile.values().iter().copied())
                .collect(),
        ))
    }
}
