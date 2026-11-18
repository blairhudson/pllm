//! Isolated, crate-private, one-use reference comparison. No production routing,
//! source authorization, compiler/work admission, or material-reduction claim.
//! Fresh independent dealer, noncolluding semi-honest evaluators, existing DCF
//! assumptions and authenticated outer transport are required. Bindings/checksums
//! do not authenticate messages. This is not independent cryptographic review.
use crate::{
    compact_dcf, interval_fss::RingComparison,
    fusefss_backend::{allocate, primitive_error, wire, Budget, Error, Frame, Lease, Output,
        HEADER_BYTES, MAX_ALLOCATION_BYTES},
    shared_rescale_reference::{Context, Error as PrimitiveError},
};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use zeroize::Zeroizing;

const WIRE_KIND: u8 = 6;
const MAGIC: &[u8; 8] = b"PLLMFT01";
const DOMAIN: &[u8] = b"pllm.fusefss.typed-comparison.interval.v1\0";
const FRAME_BYTES: usize = HEADER_BYTES + 8;
const OUTPUT_BYTES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Spec {
    pub(crate) input_bits: u8,
    pub(crate) signed: bool,
    pub(crate) threshold: i64,
}

/// Explicit caller-provided public provenance; neither digest grants source
/// authority. All 32 bytes of each digest, including zero, are bound verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Provenance {
    pub(crate) source_digest: [u8; 32],
    pub(crate) profile_digest: [u8; 32],
}

impl Spec {
    fn interval(self) -> Result<(u64, u64), Error> {
        if !(1..=50).contains(&self.input_bits) {
            return Err(Error::Domain);
        }
        let n = 1i64 << self.input_bits;
        let (low, high) = if self.signed { (-n / 2, n / 2) } else { (0, n) };
        if self.threshold < low || self.threshold > high {
            return Err(Error::Domain);
        }
        Ok(if self.signed {
            ((n / 2) as u64, (self.threshold + n / 2) as u64)
        } else {
            (0, self.threshold as u64)
        })
    }

    fn binding(self, provenance: Provenance, context: Context) -> Result<[u8; 32], Error> {
        self.interval()?;
        context.first_tensor_index.checked_add(1).ok_or(Error::Domain)?;
        // Canonical explicit bytes: domain; version/k/signed/output/kind;
        // threshold's i64 two's-complement LE bits; lanes u32 LE; source/profile;
        // plan/session/operation (32 bytes each); first index u64 LE.
        Ok(Sha256::new()
            .chain_update(DOMAIN)
            .chain_update([1, self.input_bits, u8::from(self.signed), 1, WIRE_KIND])
            .chain_update(self.threshold.to_le_bytes())
            .chain_update(1u32.to_le_bytes())
            .chain_update(provenance.source_digest)
            .chain_update(provenance.profile_digest)
            .chain_update(context.plan)
            .chain_update(context.session)
            .chain_update(context.operation)
            .chain_update(context.first_tensor_index.to_le_bytes())
            .finalize().into())
    }
}

struct Secret {
    key: RingComparison,
    mask: Zeroizing<u64>,
}
struct Work {
    frame: Zeroizing<Vec<u8>>,
    output: Zeroizing<Vec<u64>>,
}
impl Work {
    fn new(budget: &Budget) -> Result<Self, Error> {
        let frame = Zeroizing::new(allocate(FRAME_BYTES, budget)?);
        let mut output = Zeroizing::new(allocate(1, budget)?);
        output.push(0);
        Ok(Self { frame, output })
    }
    fn validate(&self, frame_len: usize) -> Result<(), Error> {
        if self.frame.len() != frame_len || self.frame.capacity() != frame_len.max(FRAME_BYTES)
            || self.output.len() != 1 || self.output.capacity() != 1 {
            return Err(Error::Resource);
        }
        Ok(())
    }
}
enum State {
    Ready(Secret, Work),
    Opened(Secret, Work, Zeroizing<u64>),
}

/// Field order retires private state before refunding its logical reservation.
pub(crate) struct Party<'a> {
    id: u8,
    spec: Spec,
    binding: [u8; 32],
    nonce: [u8; 32],
    resources: Resources,
    state: Option<State>,
    lease: Lease<'a>,
}

/// Existing secret packet and its capacity lease, plus inline metadata charge.
/// No extra packet allocation/codec. Packet retires before metadata refund.
pub(crate) struct Material<'a> {
    packet: wire::MaterialPacket<'a>,
    _metadata: Lease<'a>,
}
impl<'a> Material<'a> {
    pub(crate) fn as_bytes(&self) -> &[u8] { self.packet.as_bytes() }
    pub(crate) fn nonce(&self) -> [u8; 32] { self.packet.nonce() }
    /// Upgrade on the packet's original budget while wrapper metadata still
    /// covers the old owner. On failure packet erases before metadata refunds.
    pub(crate) fn into_packet(self) -> Result<wire::MaterialPacket<'a>, Error> {
        let Self { packet, _metadata: metadata } = self;
        let packet = packet.into_self_owned()?;
        drop(metadata);
        Ok(packet)
    }
    /// Authenticated-transport copy boundary; authentication remains external.
    pub(crate) fn from_bytes(bytes: &[u8], budget: &'a Budget) -> Result<Self, Error> {
        let mut staging = budget.reserve(sum(&[size_of::<Self>(), transport_scratch()?])?)?;
        let packet = wire::MaterialPacket::from_bytes(bytes, budget)?;
        let material = Self { packet, _metadata: staging.split(size_of::<Self>())? };
        Ok(material)
    }
}

/// Inline sizes are inventoried, not separately added when embedded in Party.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inventory {
    pub(crate) party: usize,
    pub(crate) state: usize,
    pub(crate) optional_state: usize,
    pub(crate) secret: usize,
    pub(crate) work: usize,
    pub(crate) key: usize,
    pub(crate) frame: usize,
    pub(crate) output: usize,
    pub(crate) material: usize,
    pub(crate) native_packet: usize,
    pub(crate) lease: usize,
    pub(crate) spec: usize,
    pub(crate) provenance: usize,
    pub(crate) context: usize,
    pub(crate) reader: usize,
    pub(crate) sha256: usize,
    pub(crate) inventory: usize,
    pub(crate) resources: usize,
    pub(crate) work_report: usize,
}

/// Partial algorithm counts ONLY; not complete CPU/setup or SourceWork funding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkReport {
    pub(crate) keys_per_party: usize,
    pub(crate) evaluations_per_party: usize,
    pub(crate) levels_per_party: usize,
    pub(crate) triples_per_party: usize,
    pub(crate) openings_per_party: usize,
}

/// Logical source-managed storage, NOT physical stack/RSS/allocator metadata or
/// panic-global bounds. Caller adds retained ImportGuard, Budget and external
/// transport/source owners. With distinct packet/import budgets, retain BOTH
/// counters and add their live charges; import_with_packet_bytes is the same-
/// budget overlap quote. No encoded length substitutes for correction storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Resources {
    pub(crate) inventory: Inventory,
    pub(crate) work: WorkReport,
    pub(crate) key: compact_dcf::Resources,
    pub(crate) body_bytes: usize,
    pub(crate) packet_bytes: usize,
    pub(crate) frame_bytes: usize,
    pub(crate) output_bytes: usize,
    pub(crate) frame_reservation_bytes: usize,
    pub(crate) output_reservation_bytes: usize,
    pub(crate) transition_staging_bytes: usize,
    pub(crate) evaluation_scratch_bytes: usize,
    pub(crate) transport_scratch_bytes: usize,
    pub(crate) issuance_staging_bytes: usize,
    pub(crate) import_staging_bytes: usize,
    pub(crate) party_reservation_bytes: usize,
    pub(crate) export_overlap_bytes: usize,
    pub(crate) import_reservation_bytes: usize,
    pub(crate) import_with_packet_bytes: usize,
    pub(crate) combined_reservation_bytes: usize,
}

fn sum(parts: &[usize]) -> Result<usize, Error> {
    parts.iter().try_fold(0usize, |total, part| total.checked_add(*part).ok_or(Error::Resource))
}
fn twice(bytes: usize) -> Result<usize, Error> {
    bytes.checked_mul(2).ok_or(Error::Resource)
}
fn transport_scratch() -> Result<usize, Error> {
    // Two logical hash owners (input/finalization), two block staging buffers,
    // two digests, one envelope header, and two borrowed Reader records. These
    // are deliberately conservative named staging, not a physical stack claim.
    sum(&[twice(size_of::<Sha256>())?, 128, 64, 88,
        twice(size_of::<wire::Reader<'_>>())?])
}

pub(crate) fn resources(spec: Spec) -> Result<Resources, Error> {
    spec.interval()?;
    let key = RingComparison::resources(spec.input_bits, 1).map_err(primitive_error)?;
    let encoded = usize::from(spec.input_bits).checked_mul(26)
        .and_then(|n| n.checked_add(24)).ok_or(Error::Resource)?;
    if key.encoded_key_bytes != encoded { return Err(Error::Resource); }
    let i = Inventory {
        party: size_of::<Party<'_>>(), state: size_of::<State>(),
        optional_state: size_of::<Option<State>>(),
        secret: size_of::<Secret>(), work: size_of::<Work>(),
        key: size_of::<RingComparison>(), frame: size_of::<Frame<'_>>(),
        output: size_of::<Output<'_>>(), material: size_of::<Material<'_>>(),
        native_packet: size_of::<wire::MaterialPacket<'_>>(), lease: size_of::<Lease<'_>>(),
        spec: size_of::<Spec>(), provenance: size_of::<Provenance>(),
        context: size_of::<Context>(), reader: size_of::<wire::Reader<'_>>(),
        sha256: size_of::<Sha256>(),
        inventory: size_of::<Inventory>(), resources: size_of::<Resources>(),
        work_report: size_of::<WorkReport>(),
    };
    let body = sum(&[8, encoded])?;
    let packet = sum(&[wire::ENVELOPE_BYTES, body])?;
    let frame_reservation = sum(&[i.frame, FRAME_BYTES])?;
    let output_reservation = sum(&[i.output, OUTPUT_BYTES])?;
    // Party already embeds State/Secret/Work/key/Vec headers/lease/Resources.
    // The EXTRA State below explicitly budgets conservative take/return move
    // staging, not a second backing allocation. Frame/Output owners are separate
    // after transfer, with independently retained leases for owner AND backing.
    let transition = sum(&[i.state, size_of::<Zeroizing<[u64; 4]>>(), twice(i.lease)?])?;
    // Existing helper has no separate point-evaluation quote. Its full issuance
    // scratch is retained conservatively for each sequential two-eval operation;
    // NOT a newly measured cryptographic or compiler stack bound.
    let evaluation = key.issuance_scratch_bytes;
    let party = sum(&[i.party, key.key_capacity_bytes, frame_reservation,
        output_reservation, transition, evaluation])?;
    let transport = transport_scratch()?;
    // Explicitly conservative staging copies of both return owners and the
    // compact helper return, in addition to the eventual embedded owners in P.
    let issuance = sum(&[twice(i.party)?, twice(i.secret)?, twice(i.work)?,
        size_of::<([RingComparison; 2], [u64; 2])>(), size_of::<Zeroizing<[u64; 2]>>(),
        32, i.spec, i.provenance, i.context, twice(i.lease)?])?;
    let import_staging = sum(&[i.party, i.secret, i.work, i.key,
        size_of::<Zeroizing<u64>>(), i.spec, i.provenance, i.context,
        twice(i.reader)?, twice(i.lease)?])?;
    // Export reserves metadata + hashing stage separately, then wire::packet
    // reserves exactly the single packet backing, while old Party remains live.
    let export = sum(&[packet, i.material, transport])?;
    let import = sum(&[party, key.issuance_scratch_bytes, import_staging, transport])?;
    let import_with_packet = sum(&[import, packet, i.material])?;
    // The unchanged helper scratch includes its own two inline key-owner return
    // staging slots. Retaining H in addition to Party's embedded keys is explicit
    // conservative staging, not an additional pair of correction allocations.
    // Both parties, helper scratch, named issuance/binding staging and both
    // possible overlapping exports are admitted BEFORE first entropy callback.
    let combined = sum(&[twice(party)?, key.issuance_scratch_bytes,
        issuance, transport, twice(export)?])?;
    if combined > MAX_ALLOCATION_BYTES || import_with_packet > MAX_ALLOCATION_BYTES {
        return Err(Error::Resource);
    }
    Ok(Resources {
        inventory: i,
        work: WorkReport { keys_per_party: 1, evaluations_per_party: 2,
            levels_per_party: twice(usize::from(spec.input_bits))?,
            triples_per_party: 0, openings_per_party: 1 },
        key, body_bytes: body, packet_bytes: packet, frame_bytes: FRAME_BYTES,
        output_bytes: OUTPUT_BYTES, frame_reservation_bytes: frame_reservation,
        output_reservation_bytes: output_reservation,
        transition_staging_bytes: transition, evaluation_scratch_bytes: evaluation,
        transport_scratch_bytes: transport, issuance_staging_bytes: issuance,
        import_staging_bytes: import_staging, party_reservation_bytes: party,
        export_overlap_bytes: export, import_reservation_bytes: import,
        import_with_packet_bytes: import_with_packet, combined_reservation_bytes: combined,
    })
}

fn check_key(key: &RingComparison, r: Resources) -> Result<(), Error> {
    let actual = key.allocation();
    if actual.key_owner_bytes != r.key.key_owner_bytes
        || actual.key_capacity_bytes > r.key.key_capacity_bytes
        || actual.combined_allocation_bytes > r.key.combined_allocation_bytes {
        return Err(Error::Resource);
    }
    Ok(())
}

pub(crate) fn issue<'a>(spec: Spec, provenance: Provenance, context: Context,
    budget: &'a Budget) -> Result<[Party<'a>; 2], Error> {
    issue_with(spec, provenance, context, budget, |bytes| {
        getrandom::fill(bytes).map_err(|_| PrimitiveError::Randomness)
    })
}

fn issue_with<'a>(spec: Spec, provenance: Provenance, context: Context,
    budget: &'a Budget, mut random: impl FnMut(&mut [u8]) -> Result<(), PrimitiveError>,
) -> Result<[Party<'a>; 2], Error> {
    let r = resources(spec)?;
    // Allocation-free validation precedes reservation; actual hash work follows it.
    context.first_tensor_index.checked_add(1).ok_or(Error::Domain)?;
    let mut reservation = budget.reserve(r.combined_reservation_bytes)?;
    let binding = spec.binding(provenance, context)?;
    let work_a = Work::new(budget)?;
    let work_b = Work::new(budget)?;
    // Existing compact issuer performs both actual reserves/capacity admissions
    // before its setup callback. These permissions expose Budget failpoints, not
    // a replacement allocator. Its own checked limit covers any actual capacity.
    budget.allocation()?;
    budget.allocation()?;
    let (keys, shares) = RingComparison::issue_uniform_split(
        spec.input_bits, 1, r.key.combined_allocation_bytes, &mut random,
    ).map_err(primitive_error)?;
    let shares = Zeroizing::new(shares);
    for key in &keys { check_key(key, r)?; }
    let mut nonce = [0; 32];
    random(&mut nonce).map_err(primitive_error)?;
    let [key_a, key_b] = keys;
    let make = |id: u8, key, work, lease| Party {
        id, spec, binding, nonce, resources: r,
        state: Some(State::Ready(Secret { key, mask: Zeroizing::new(shares[id as usize]) }, work)),
        lease,
    };
    let parties = [
        make(0, key_a, work_a, reservation.split(r.party_reservation_bytes)?),
        make(1, key_b, work_b, reservation.split(r.party_reservation_bytes)?),
    ];
    Ok(parties)
}

impl<'a> Party<'a> {
    pub(crate) fn resources(&self) -> Resources { self.resources }
    pub(crate) fn is_consumed(&self) -> bool { self.state.is_none() }
    pub(crate) fn cancel(&mut self) { self.state = None; }

    /// Canonical additive input share in Z/(2^k), including signed bit patterns.
    /// State is taken before validation: every failed attempt burns the key.
    pub(crate) fn start(&mut self, share: u64) -> Result<Frame<'a>, Error> {
        let State::Ready(secret, mut work) = self.state.take().ok_or(Error::Consumed)? else {
            return Err(Error::Context);
        };
        let n = 1u64 << self.spec.input_bits;
        if share >= n { return Err(Error::Domain); }
        work.validate(0)?;
        let own = Zeroizing::new(share.wrapping_add(*secret.mask) & (n - 1));
        work.frame.extend_from_slice(MAGIC);
        work.frame.extend_from_slice(&self.binding);
        work.frame.extend_from_slice(&self.nonce);
        work.frame.extend_from_slice(&[self.spec.input_bits, 1, self.id, 0]);
        work.frame.extend_from_slice(&1u32.to_le_bytes());
        work.frame.extend_from_slice(&own.to_le_bytes());
        let frame = Frame {
            bytes: std::mem::take(&mut work.frame),
            _lease: self.lease.split(self.resources.frame_reservation_bytes)?,
        };
        self.state = Some(State::Opened(secret, work, own));
        Ok(frame)
    }

    pub(crate) fn finish(&mut self, peer: &[u8]) -> Result<Output<'a>, Error> {
        let State::Opened(secret, mut work, own) = self.state.take().ok_or(Error::Consumed)? else {
            return Err(Error::Context);
        };
        let n = 1u64 << self.spec.input_bits;
        if peer.len() != FRAME_BYTES || &peer[..8] != MAGIC
            || peer[8..40] != self.binding || peer[40..72] != self.nonce
            || peer[72..76] != [self.spec.input_bits, 1, 1 - self.id, 0]
            || peer[76..80] != 1u32.to_le_bytes() {
            return Err(Error::Context);
        }
        let other = Zeroizing::new(u64::from_le_bytes(peer[80..88].try_into().unwrap()));
        if *other >= n { return Err(Error::Context); }
        // Frame backing moved out at start, so only an empty, zero-capacity Vec
        // remains. Validate without an allocating replacement constructor.
        if !work.frame.is_empty() || work.frame.capacity() != 0
            || work.output.len() != 1 || work.output.capacity() != 1 {
            return Err(Error::Resource);
        }
        let opened = Zeroizing::new(own.wrapping_add(*other) & (n - 1));
        let (start, length) = self.spec.interval()?;
        work.output[0] = secret.key.eval_public_cyclic_interval(self.id, *opened, start, length)
            .map_err(primitive_error)?;
        // Exactly two scalar evaluations, including both sentinels. Drop the
        // private key/mask before any subsequent corresponding logical refund.
        drop(secret);
        Ok(Output { values: work.output,
            _lease: self.lease.split(self.resources.output_reservation_bytes)? })
    }

    /// Consumes unused Ready only. Existing wire codec allocates once, with old
    /// material and work still live. Checksum is corruption detection, not auth.
    pub(crate) fn export_material(mut self) -> Result<Material<'a>, Error> {
        let State::Ready(secret, work) = self.state.take().ok_or(Error::Consumed)? else {
            return Err(Error::Context);
        };
        let mut staging = self.lease.budget.reserve(sum(&[
            size_of::<Material<'_>>(), self.resources.transport_scratch_bytes,
        ])?)?;
        let packet = wire::packet(WIRE_KIND, self.id, self.binding, self.nonce,
            self.resources.body_bytes, self.lease.budget, |out| {
                wire::word(out, *secret.mask);
                secret.key.write_material(out);
                Ok(())
            })?;
        if packet.capacity_bytes() != self.resources.packet_bytes { return Err(Error::Resource); }
        let material = Material { packet, _metadata: staging.split(size_of::<Material<'_>>())? };
        drop((secret, work));
        Ok(material)
    }

    /// Invalid role creates no replay claim. Otherwise claim FIRST, even before
    /// bad spec/context/length checks. Keep guard request-long; restart/auth are
    /// outer responsibilities. Packet and metadata leases overlap full decoding.
    pub(crate) fn import_material(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], packet: Material<'_>, guard: &mut wire::ImportGuard<'_>,
        budget: &'a Budget,
    ) -> Result<Self, Error> {
        if role > 1 { return Err(Error::Domain); }
        guard.claim(role, nonce)?;
        let party = decode_preclaimed(&packet.packet, spec, provenance, context, role, nonce, budget)?;
        drop(packet);
        Ok(party)
    }

    /// Claim before upgrade, validation, hashing or decoding. Packet budget Bp
    /// retains O(C) (and U during upgrade); import budget Bi independently pays
    /// existing J. Neither reservation funds or authorizes the other.
    pub(crate) fn import_packet(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], packet: wire::MaterialPacket<'_>,
        guard: &mut wire::ImportGuard<'_>, budget: &'a Budget,
    ) -> Result<Self, Error> {
        if role > 1 { return Err(Error::Domain); }
        guard.claim(role, nonce)?;
        let packet = packet.into_self_owned()?;
        let party = decode_preclaimed(&packet, spec, provenance, context, role, nonce, budget)?;
        if packet.capacity_bytes() != party.resources.packet_bytes { return Err(Error::Resource); }
        drop(packet);
        Ok(party)
    }

    /// Authenticated transport remains external. Claim even malformed byte input
    /// before length checks, copying or allocation; never claim a second time.
    pub(crate) fn import_bytes(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], bytes: &[u8],
        guard: &mut wire::ImportGuard<'_>, budget: &'a Budget,
    ) -> Result<Self, Error> {
        if role > 1 { return Err(Error::Domain); }
        guard.claim(role, nonce)?;
        let packet = wire::MaterialPacket::from_bytes_self_owned(bytes, budget)?;
        let party = decode_preclaimed(&packet, spec, provenance, context, role, nonce, budget)?;
        drop(packet);
        Ok(party)
    }
}

// No claim or borrowed-body escape. Existing J inventories decoded Party return
// staging, readers, key/work/mask and two transient leases. New packet ownership
// and its move staging are paid independently by O(C)/D, never guessed J slack.
#[allow(clippy::too_many_arguments)]
fn decode_preclaimed<'a>(packet: &wire::MaterialPacket<'_>, spec: Spec,
    provenance: Provenance, context: Context, role: u8, nonce: [u8; 32],
    budget: &'a Budget,
) -> Result<Party<'a>, Error> {
    let r = resources(spec)?;
    context.first_tensor_index.checked_add(1).ok_or(Error::Domain)?;
    // Binding hash/preflight scratch is itself admitted before hashing, but
    // no allocation occurs until the complete body scan succeeds.
    let preflight = budget.reserve(r.transport_scratch_bytes)?;
    let binding = spec.binding(provenance, context)?;
    let mut input = wire::open(packet, WIRE_KIND, role, binding, nonce, r.body_bytes)?;
    let mut scan = input.fork();
    let _ = Zeroizing::new(scan.word(spec.input_bits)?);
    compact_dcf::RingComparison::validate_material(
        scan.take(r.key.encoded_key_bytes)?, spec.input_bits, 1,
    )?;
    scan.finish()?;
    let mut reservation = budget.reserve(
        r.import_reservation_bytes.checked_sub(r.transport_scratch_bytes).ok_or(Error::Resource)?
    )?;
    let work = Work::new(budget)?;
    let mask = Zeroizing::new(input.word(spec.input_bits)?);
    let key = RingComparison::read_material(
        input.take(r.key.encoded_key_bytes)?, spec.input_bits, 1, budget,
    )?;
    input.finish()?;
    check_key(&key, r)?;
    let party = Party { id: role, spec, binding, nonce, resources: r,
        state: Some(State::Ready(Secret { key, mask }, work)),
        lease: reservation.split(r.party_reservation_bytes)?,
    };
    // Decoded key and all actual capacity checks complete while packet lives.
    drop(preflight);
    Ok(party)
}

// Additive, opt-in lifecycle. V1 Party and its methods above intentionally do
// not call these guards or change their layouts, returns, resources or codec.

#[derive(Clone, Copy)]
struct StartIdentity {
    id: u8,
    input_bits: u8,
    binding: [u8; 32],
    nonce: [u8; 32],
    frame_reservation: usize,
}
#[derive(Clone, Copy)]
struct FinishIdentity {
    id: u8,
    spec: Spec,
    binding: [u8; 32],
    nonce: [u8; 32],
    output_reservation: usize,
}
#[derive(Clone, Copy)]
struct ExportIdentity {
    id: u8,
    binding: [u8; 32],
    nonce: [u8; 32],
    body_bytes: usize,
    packet_bytes: usize,
    transport_scratch: usize,
}
struct StartTransition<'a> {
    next: State,
    frame: Frame<'a>,
}

fn clear_state_fields(state: &mut State) {
    use zeroize::Zeroize;
    match state {
        State::Ready(secret, work) => {
            secret.key.clear_secret_fields();
            secret.mask.zeroize();
            work.frame.as_mut_slice().zeroize();
            work.output.as_mut_slice().zeroize();
        }
        State::Opened(secret, work, own) => {
            secret.key.clear_secret_fields();
            secret.mask.zeroize();
            own.zeroize();
            work.frame.as_mut_slice().zeroize();
            work.output.as_mut_slice().zeroize();
        }
    }
}

/// Clear while the original slot is occupied, then retire the cleared shell.
/// No production callbacks/assertions and no allocation, even on repeated calls.
fn retire_state_in_place(slot: &mut Option<State>) {
    if let Some(state) = slot.as_mut() {
        clear_state_fields(state);
        #[cfg(test)]
        heap_safe_lifecycle_tests::observe_retired(state);
    }
    *slot = None;
}

struct LifecycleGuard<'s> {
    slot: &'s mut Option<State>,
    armed: bool,
}
impl LifecycleGuard<'_> {
    fn commit_start(&mut self, mut next: State) -> Result<(), Error> {
        if self.slot.is_some() || !matches!(&next, State::Opened(..)) {
            clear_state_fields(&mut next);
            #[cfg(test)]
            heap_safe_lifecycle_tests::observe_retired(&next);
            return Err(Error::Context);
        }
        #[cfg(test)]
        heap_safe_lifecycle_tests::point(4);
        *self.slot = Some(next);
        self.armed = false;
        Ok(())
    }
    fn finish(&mut self) {
        retire_state_in_place(&mut *self.slot);
        self.armed = false;
    }
}
impl Drop for LifecycleGuard<'_> {
    fn drop(&mut self) {
        if self.armed { retire_state_in_place(&mut *self.slot); }
    }
}

/// Parent LifecycleGuard must precede this call and span all numeric processing.
/// Root/final/mask/own in the old live slot are zero before Option::take; only
/// then may the cleared State and Work vector indirections move.
fn take_cleared(slot: &mut Option<State>) -> Result<State, Error> {
    use zeroize::Zeroize;
    match slot.as_mut().ok_or(Error::Consumed)? {
        State::Ready(secret, _) => {
            let key = secret.key.take_cleared();
            #[cfg(test)]
            heap_safe_lifecycle_tests::point(1);
            let mask = Zeroizing::new(*secret.mask);
            secret.mask.zeroize();
            #[cfg(test)]
            heap_safe_lifecycle_tests::point(2);
            #[cfg(test)]
            heap_safe_lifecycle_tests::observe_cleared(slot.as_ref().unwrap());
            let State::Ready(_, work) = slot.take().ok_or(Error::Consumed)? else {
                return Err(Error::Context);
            };
            Ok(State::Ready(Secret { key, mask }, work))
        }
        State::Opened(secret, _, own) => {
            let key = secret.key.take_cleared();
            #[cfg(test)]
            heap_safe_lifecycle_tests::point(1);
            let mask = Zeroizing::new(*secret.mask);
            secret.mask.zeroize();
            #[cfg(test)]
            heap_safe_lifecycle_tests::point(2);
            let own_destination = Zeroizing::new(**own);
            own.zeroize();
            #[cfg(test)]
            heap_safe_lifecycle_tests::point(3);
            #[cfg(test)]
            heap_safe_lifecycle_tests::observe_cleared(slot.as_ref().unwrap());
            let State::Opened(_, work, _) = slot.take().ok_or(Error::Consumed)? else {
                return Err(Error::Context);
            };
            Ok(State::Opened(Secret { key, mask }, work, own_destination))
        }
    }
}

fn start_body<'a>(identity: StartIdentity, state: State, share: u64,
    lease: &mut Lease<'a>) -> Result<StartTransition<'a>, Error> {
    let State::Ready(secret, mut work) = state else { return Err(Error::Context); };
    let n = 1u64 << identity.input_bits;
    if share >= n { return Err(Error::Domain); }
    work.validate(0)?;
    let own = Zeroizing::new(share.wrapping_add(*secret.mask) & (n - 1));
    work.frame.extend_from_slice(MAGIC);
    work.frame.extend_from_slice(&identity.binding);
    work.frame.extend_from_slice(&identity.nonce);
    work.frame.extend_from_slice(&[identity.input_bits, 1, identity.id, 0]);
    work.frame.extend_from_slice(&1u32.to_le_bytes());
    work.frame.extend_from_slice(&own.to_le_bytes());
    let frame = Frame { bytes: std::mem::take(&mut work.frame),
        _lease: lease.split(identity.frame_reservation)? };
    Ok(StartTransition { next: State::Opened(secret, work, own), frame })
}

fn finish_body<'a>(identity: FinishIdentity, state: State, peer: &[u8],
    lease: &mut Lease<'a>) -> Result<Output<'a>, Error> {
    let State::Opened(mut secret, mut work, own) = state else { return Err(Error::Context); };
    let n = 1u64 << identity.spec.input_bits;
    if peer.len() != FRAME_BYTES || &peer[..8] != MAGIC
        || peer[8..40] != identity.binding || peer[40..72] != identity.nonce
        || peer[72..76] != [identity.spec.input_bits, 1, 1 - identity.id, 0]
        || peer[76..80] != 1u32.to_le_bytes() { return Err(Error::Context); }
    let other = Zeroizing::new(u64::from_le_bytes(peer[80..88].try_into().unwrap()));
    if *other >= n { return Err(Error::Context); }
    if !work.frame.is_empty() || work.frame.capacity() != 0
        || work.output.len() != 1 || work.output.capacity() != 1 { return Err(Error::Resource); }
    let opened = Zeroizing::new(own.wrapping_add(*other) & (n - 1));
    let (start, length) = identity.spec.interval()?;
    work.output[0] = secret.key.eval_public_cyclic_interval(identity.id, *opened, start, length)
        .map_err(primitive_error)?;
    secret.key.clear_secret_fields();
    zeroize::Zeroize::zeroize(&mut secret.mask);
    #[cfg(test)]
    heap_safe_lifecycle_tests::observe_finished_secret(&secret);
    drop(secret);
    Ok(Output { values: work.output, _lease: lease.split(identity.output_reservation)? })
}

/// Capturing this WHOLE record (method call, not field projection) is deliberate.
struct EncodeReady<'s> { secret: &'s Secret }
impl EncodeReady<'_> {
    fn write(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        wire::word(out, *self.secret.mask);
        self.secret.key.write_material(out);
        #[cfg(test)]
        heap_safe_lifecycle_tests::point(5);
        Ok(())
    }
}
fn ready_encoder<'s>(encode: EncodeReady<'s>)
    -> impl FnOnce(&mut Vec<u8>) -> Result<(), Error> + 's {
    move |out| encode.write(out)
}
fn encoder_layout() -> (usize, usize) {
    // No fake Secret construction or secret-bearing invocation to price capture.
    fn widths<'s, F>(_: fn(EncodeReady<'s>) -> F) -> (usize, usize) {
        (size_of::<F>(), size_of::<&EncodeReady<'s>>())
    }
    widths(ready_encoder)
}
fn export_ready<'a>(identity: ExportIdentity, secret: &Secret,
    budget: &'a Budget) -> Result<Material<'a>, Error> {
    let mut staging = budget.reserve(sum(&[
        size_of::<Material<'_>>(), identity.transport_scratch,
    ])?)?;
    let encode = EncodeReady { secret };
    let packet = wire::packet(WIRE_KIND, identity.id, identity.binding, identity.nonce,
        identity.body_bytes, budget, ready_encoder(encode))?;
    if packet.capacity_bytes() != identity.packet_bytes { return Err(Error::Resource); }
    Ok(Material { packet, _metadata: staging.split(size_of::<Material<'_>>())? })
}

/// Sole secret-bearing Party slot is backing of this exact-capacity Vec. Moves
/// of this wrapper move only Vec/Lease metadata. No deref, extraction or accessor.
/// Field order: Drop clears occupied states, Vec drops/deallocates, extra refunds.
pub(crate) struct HeapSafeParty<'a> {
    party: Vec<Party<'a>>,
    extra: Lease<'a>,
}
impl Drop for HeapSafeParty<'_> {
    fn drop(&mut self) {
        for party in self.party.iter_mut() {
            #[cfg(test)]
            heap_safe_lifecycle_tests::observe_party(party);
            retire_state_in_place(&mut party.state);
        }
    }
}
impl<'a> HeapSafeParty<'a> {
    fn empty(extra: Lease<'a>) -> Result<Self, Error> {
        let owner = Self { party: allocate::<Party<'a>>(1, extra.budget)?, extra };
        if owner.party.capacity() != 1 || !owner.party.is_empty() { return Err(Error::Resource); }
        #[cfg(test)]
        heap_safe_lifecycle_tests::observe_empty(&owner);
        Ok(owner)
    }
    fn install(&mut self, mut party: Party<'a>) -> Result<(), Error> {
        // Incoming stack Party also retires in place on rejection or unwind.
        {
            let mut guard = LifecycleGuard { slot: &mut party.state, armed: true };
            if self.party.capacity() != 1 || !self.party.is_empty()
                || !matches!(guard.slot.as_ref(), Some(State::Ready(..))) {
                return Err(Error::Resource);
            }
            #[cfg(test)]
            heap_safe_lifecycle_tests::install_point()?;
            guard.armed = false;
        }
        // Exactly one push, len=0/cap=1 established before any secrets installed.
        self.party.push(party);
        Ok(())
    }
    fn from_native(mut party: Party<'a>) -> Result<Self, Error> {
        // Stage 1 already claimed and fully decoded. Delta is STATIC, with no
        // spec validation; post-decode funding/allocation failure burns claim.
        let mut owner;
        {
            let mut guard = LifecycleGuard { slot: &mut party.state, armed: true };
            let extra = party.lease.budget.reserve(heap_safe_delta_bytes()?)?;
            owner = Self::empty(extra)?;
            guard.armed = false;
        }
        owner.install(party)?;
        Ok(owner)
    }
    pub(crate) fn is_consumed(&self) -> bool {
        self.party.first().map_or(true, |party| party.state.is_none())
    }
    pub(crate) fn cancel(&mut self) {
        for party in self.party.iter_mut() {
            #[cfg(test)]
            heap_safe_lifecycle_tests::observe_party(party);
            retire_state_in_place(&mut party.state);
        }
    }
    pub(crate) fn start(&mut self, share: u64) -> Result<Frame<'a>, Error> {
        let party = self.party.first_mut().ok_or(Error::Consumed)?;
        #[cfg(test)]
        heap_safe_lifecycle_tests::observe_party(party);
        let identity = StartIdentity { id: party.id, input_bits: party.spec.input_bits,
            binding: party.binding, nonce: party.nonce,
            frame_reservation: party.resources.frame_reservation_bytes };
        let mut guard = LifecycleGuard { slot: &mut party.state, armed: true };
        let state = take_cleared(&mut *guard.slot)?;
        let StartTransition { next, frame } = start_body(identity, state, share, &mut party.lease)?;
        guard.commit_start(next)?;
        Ok(frame)
    }
    pub(crate) fn finish(&mut self, peer: &[u8]) -> Result<Output<'a>, Error> {
        let party = self.party.first_mut().ok_or(Error::Consumed)?;
        #[cfg(test)]
        heap_safe_lifecycle_tests::observe_party(party);
        let identity = FinishIdentity { id: party.id, spec: party.spec,
            binding: party.binding, nonce: party.nonce,
            output_reservation: party.resources.output_reservation_bytes };
        let mut guard = LifecycleGuard { slot: &mut party.state, armed: true };
        let state = take_cleared(&mut *guard.slot)?;
        let output = finish_body(identity, state, peer, &mut party.lease)?;
        guard.finish();
        Ok(output)
    }
    /// Borrow Ready, preserving its heap address throughout admission, encoding,
    /// capacity validation and result assembly. Every attempt consumes state.
    pub(crate) fn export_material(&mut self) -> Result<Material<'a>, Error> {
        let party = self.party.first_mut().ok_or(Error::Consumed)?;
        #[cfg(test)]
        heap_safe_lifecycle_tests::observe_party(party);
        let identity = ExportIdentity { id: party.id, binding: party.binding,
            nonce: party.nonce, body_bytes: party.resources.body_bytes,
            packet_bytes: party.resources.packet_bytes,
            transport_scratch: party.resources.transport_scratch_bytes };
        let mut guard = LifecycleGuard { slot: &mut party.state, armed: true };
        let Some(State::Ready(secret, _)) = guard.slot.as_ref() else {
            return Err(if guard.slot.is_none() { Error::Consumed } else { Error::Context });
        };
        let material = export_ready(identity, secret, party.lease.budget)?;
        guard.finish();
        Ok(material)
    }
    pub(crate) fn import_material(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], packet: Material<'_>, guard: &mut wire::ImportGuard<'_>,
        budget: &'a Budget) -> Result<Self, Error> {
        Self::from_native(Party::import_material(spec, provenance, context,
            role, nonce, packet, guard, budget)?)
    }
    pub(crate) fn import_packet(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], packet: wire::MaterialPacket<'_>,
        guard: &mut wire::ImportGuard<'_>, budget: &'a Budget) -> Result<Self, Error> {
        Self::from_native(Party::import_packet(spec, provenance, context,
            role, nonce, packet, guard, budget)?)
    }
    pub(crate) fn import_bytes(spec: Spec, provenance: Provenance, context: Context,
        role: u8, nonce: [u8; 32], bytes: &[u8], guard: &mut wire::ImportGuard<'_>,
        budget: &'a Budget) -> Result<Self, Error> {
        Self::from_native(Party::import_bytes(spec, provenance, context,
            role, nonce, bytes, guard, budget)?)
    }
}

pub(crate) fn issue_heap_safe<'a>(spec: Spec, provenance: Provenance, context: Context,
    budget: &'a Budget) -> Result<[HeapSafeParty<'a>; 2], Error> {
    issue_heap_safe_with(spec, provenance, context, budget, |bytes| {
        getrandom::fill(bytes).map_err(|_| PrimitiveError::Randomness)
    })
}
fn issue_heap_safe_with<'a>(spec: Spec, provenance: Provenance, context: Context,
    budget: &'a Budget, random: impl FnMut(&mut [u8]) -> Result<(), PrimitiveError>,
) -> Result<[HeapSafeParty<'a>; 2], Error> {
    // BOTH retained deltas and guarded empty backing owners precede unchanged
    // native G reservation and its first entropy callback. No expired G credit.
    let delta = heap_safe_delta_bytes()?;
    let mut reservation = budget.reserve(twice(delta)?)?;
    let mut left = HeapSafeParty::empty(reservation.split(delta)?)?;
    let mut right = HeapSafeParty::empty(reservation.split(delta)?)?;
    let [a, b] = issue_with(spec, provenance, context, budget, random)?;
    left.install(a)?;
    right.install(b)?;
    Ok([left, right])
}

/// Additive logical inventory ONLY: neither full SourceWork/CPU, physical stack,
/// compiler erasure, security review nor activation proof. V1 goldens unchanged;
/// they are not retroactively heap-certified. Delta lives until backing retires.
pub(crate) struct NativeHeapSafeResources {
    pub(crate) native: Resources,
    pub(crate) shared_transfer_staging_bytes: usize,
    pub(crate) lifecycle_staging_bytes: usize,
    pub(crate) construction_staging_bytes: usize,
    pub(crate) delta_bytes: usize,
    pub(crate) resident_bytes: usize,
    pub(crate) pair_issue_bytes: usize,
    /// Conservative same-budget O(C) + D + J + Delta (not tight observed peak).
    pub(crate) import_bytes: usize,
    pub(crate) export_bytes: usize,
}

// SOURCE-SLOT convention: named forwarding bindings are separate slots. Fields
// embedded in an owner are not charged again. EACH new source-return boundary
// has return/Rx staging; stdlib Option/Result expressions add concrete controls,
// not a fabricated complete stdlib call tree. Query/cfg(test) slots are excluded.
// Only these alternative classes share a slot: Ready/Opened transfer work, mask,
// key and control; start/finish wrapper state, body state and body work;
// clear_state_fields Ready/Opened Secret/Work refs; transfer/retire Option-mut
// helper refs; Party lookup controls; cancel/Drop iterator. Different identity
// TYPES never share. Export pattern/helper Secret refs and wrapper/body peer refs
// are distinct named forwarding slots. No expired P/G/J or future U credit.
fn heap_safe_lifecycle_staging_bytes() -> Result<usize, Error> {
    let (capture, encode_reference) = encoder_layout();
    sum(&[
        // Dest/return/Rx Secrets. Separate mask/own zeroizing transfer owners.
        size_of::<Secret>().checked_mul(3).ok_or(Error::Resource)?,
        twice(size_of::<Zeroizing<u64>>())?,
        size_of::<Option<State>>(), // cleared shell
        twice(size_of::<State>())?, // destructured transfer and body state
        size_of::<State>(), // wrapper's named state receive
        twice(size_of::<Work>())?, // transfer work and body work alternative classes
        // take_cleared return/Rx plus slot.take().ok_or concrete control.
        size_of::<Result<State, Error>>().checked_mul(3).ok_or(Error::Resource)?,
        twice(size_of::<Result<StartTransition<'_>, Error>>())?,
        size_of::<State>(), size_of::<Frame<'_>>(), // destructured transition
        size_of::<Frame<'_>>(), // start_body's named frame
        size_of::<State>(), // commit parameter (no enclosing Party borrow)
        // Three source boundary pairs: commit, EncodeReady::write, encoder closure.
        size_of::<Result<(), Error>>().checked_mul(6).ok_or(Error::Resource)?,
        // Body/helper AND wrapper each have their own return/Rx pair.
        size_of::<Result<Output<'_>, Error>>().checked_mul(4).ok_or(Error::Resource)?,
        size_of::<Result<Material<'_>, Error>>().checked_mul(4).ok_or(Error::Resource)?,
        size_of::<Output<'_>>(), size_of::<Material<'_>>(), // named wrapper Rx
        twice(size_of::<Result<Frame<'_>, Error>>())?, // safe start return/Rx
        size_of::<LifecycleGuard<'_>>(), // embeds slot ref and armed flag
        twice(size_of::<StartIdentity>())?, twice(size_of::<FinishIdentity>())?,
        twice(size_of::<ExportIdentity>())?,
        size_of::<EncodeReady<'_>>(), capture, encode_reference,
        size_of::<EncodeReady<'_>>(), // ready_encoder factory parameter
        // Actual bare refs in wrapper/body/transfer/export methods, not fields
        // already embedded in identities, guards, Secret or EncodeReady.
        size_of::<&mut HeapSafeParty<'_>>(), size_of::<&mut Party<'_>>(),
        size_of::<&mut Option<State>>(), size_of::<&mut LifecycleGuard<'_>>(),
        size_of::<&mut Lease<'_>>(), size_of::<&mut Secret>(),
        size_of::<&mut Zeroizing<u64>>(), // Opened own pattern reference
        twice(size_of::<&Secret>())?, size_of::<&Budget>(), twice(size_of::<&[u8]>())?,
        twice(size_of::<&mut Vec<u8>>())?, twice(size_of::<&mut State>())?,
        size_of::<&State>(), // commit successor borrow
        size_of::<&Party<'_>>(), // is_consumed closure parameter
        size_of::<&HeapSafeParty<'_>>(), // is_consumed receiver, moved from construction
        size_of::<&mut Work>(), // retirement pattern binds Work separately
        size_of::<std::slice::IterMut<'_, Party<'_>>>(), // cancel/Drop traversal
        size_of::<Option<&mut State>>(), size_of::<Result<&mut State, Error>>(),
        size_of::<Option<&State>>(), // borrowed export Ready discriminant
        size_of::<Option<&mut Party<'_>>>(), size_of::<Result<&mut Party<'_>, Error>>(),
        size_of::<Option<&Party<'_>>>(), // is_consumed's borrowed lookup
        // Start share/n/own; finish n/other/opened/start/length and own.
        size_of::<u64>(), size_of::<u64>(), size_of::<Zeroizing<u64>>(),
        size_of::<u64>(), // wrapper share distinct from start_body share
        size_of::<u64>(), twice(size_of::<Zeroizing<u64>>())?,
        twice(size_of::<u64>())?, size_of::<Zeroizing<u64>>(),
        // Frame assembly temporary bytes, separate from unchanged transport
        // inventory: k/output/role/reserved, lane count, masked opening.
        size_of::<[u8; 4]>(), size_of::<[u8; 4]>(), size_of::<[u8; 8]>(),
        // Finish's role/count and opening decode; export's mask word and the
        // shared scalar codec's final/correction word serialization temporaries.
        size_of::<[u8; 4]>(), size_of::<[u8; 4]>(), size_of::<[u8; 8]>(),
        size_of::<[u8; 8]>(), size_of::<[u8; 8]>(), size_of::<[u8; 8]>(),
        // Named export staging/packet owners are NOT covered by Material fields
        // or by a later packet upgrade U. Reserve/split/packet all use Error =
        // shared_allocation::Error, re-exported unchanged by fusefss_backend.
        size_of::<Lease<'_>>(), size_of::<wire::MaterialPacket<'_>>(),
        twice(size_of::<Result<Lease<'_>, Error>>())?,
        twice(size_of::<Result<wire::MaterialPacket<'_>, Error>>())?,
        // No extra Resources copy: safe methods snapshot only public identity
        // fields. Query metadata is not a secret-bearing lifecycle staging slot.
    ])
}
fn heap_safe_construction_staging_bytes() -> Result<usize, Error> {
    // Four Party slots: backing, install parameter, paired a/b; from_native's
    // parameter shares the paired-binding alternative class. Three wrapper slots:
    // left/right/empty owner, with from_native owner an alternative. Three leases:
    // parent/from_native extra/empty extra. Role/nonce/guard/bytes share only across
    // alternative imports. Public/private issue parameters remain separate.
    // Static Delta certifies the fixed production entropy closure (ZST); arbitrary
    // test/caller-owned FnMut captures are NOT certified by this quote.
    sum(&[
        size_of::<Party<'_>>(), // allocated backing, separate from native inline P
        size_of::<HeapSafeParty<'_>>().checked_mul(3).ok_or(Error::Resource)?,
        twice(size_of::<Result<Vec<Party<'_>>, Error>>())?,
        // Empty/from_native/import boundary return/Rx pairs.
        size_of::<Result<HeapSafeParty<'_>, Error>>().checked_mul(6).ok_or(Error::Resource)?,
        size_of::<Party<'_>>(), // install parameter
        size_of::<&mut HeapSafeParty<'_>>(),
        twice(size_of::<Result<(), Error>>())?,
        size_of::<Lease<'_>>().checked_mul(3).ok_or(Error::Resource)?,
        twice(size_of::<&Budget>())?,
        twice(size_of::<[HeapSafeParty<'_>; 2]>())?,
        // Actual paired bindings, Stage-1 result/return/Rx and from_native local.
        twice(size_of::<Party<'_>>())?,
        twice(size_of::<Result<Party<'_>, Error>>())?,
        size_of::<Result<[Party<'_>; 2], Error>>(),
        // Private/public issue each retain their own return/Rx pair.
        size_of::<Result<[HeapSafeParty<'_>; 2], Error>>().checked_mul(4).ok_or(Error::Resource)?,
        size_of::<usize>(), // issue's delta binding
        size_of::<&mut Lease<'_>>(), // parent split reborrow
        twice(size_of::<Result<Lease<'_>, Error>>())?, // reserve/split return/Rx
        // Added wrapper entry parameters retained separately from the unchanged
        // native G/J parameters. Paired-only staging is deliberately paid twice.
        twice(size_of::<Spec>())?, twice(size_of::<Provenance>())?, twice(size_of::<Context>())?,
        size_of::<u8>(), size_of::<[u8; 32]>(),
        size_of::<&mut wire::ImportGuard<'_>>(), size_of::<&[u8]>(),
        size_of::<Material<'_>>(), size_of::<wire::MaterialPacket<'_>>(), // import parameters
        size_of::<&mut [u8]>(), // production entropy closure parameter
        twice(size_of::<Result<(), PrimitiveError>>())?, // closure return/Rx
    ])
}
fn heap_safe_delta_bytes() -> Result<usize, Error> {
    sum(&[
        RingComparison::heap_safe_transfer_staging_bytes().map_err(primitive_error)?,
        heap_safe_lifecycle_staging_bytes()?, heap_safe_construction_staging_bytes()?,
    ])
}
pub(crate) fn native_heap_safe_resources(spec: Spec) -> Result<NativeHeapSafeResources, Error> {
    let native = resources(spec)?;
    let shared_transfer_staging_bytes = RingComparison::heap_safe_transfer_staging_bytes()
        .map_err(primitive_error)?;
    let lifecycle_staging_bytes = heap_safe_lifecycle_staging_bytes()?;
    let construction_staging_bytes = heap_safe_construction_staging_bytes()?;
    let delta_bytes = sum(&[shared_transfer_staging_bytes, lifecycle_staging_bytes,
        construction_staging_bytes])?;
    let resident_bytes = sum(&[native.party_reservation_bytes, delta_bytes])?;
    let pair_issue_bytes = sum(&[native.combined_reservation_bytes, twice(delta_bytes)?])?;
    let import_bytes = sum(&[
        wire::MaterialPacket::owned_reservation_bytes(native.packet_bytes)?,
        wire::MaterialPacket::ownership_transition_bytes()?,
        native.import_reservation_bytes, delta_bytes,
    ])?;
    let export_bytes = sum(&[resident_bytes, native.export_overlap_bytes,
        size_of::<wire::MaterialPacket<'_>>(),
        wire::MaterialPacket::ownership_transition_bytes()?])?;
    if pair_issue_bytes > MAX_ALLOCATION_BYTES || import_bytes > MAX_ALLOCATION_BYTES
        || export_bytes > MAX_ALLOCATION_BYTES { return Err(Error::Resource); }
    Ok(NativeHeapSafeResources { native, shared_transfer_staging_bytes,
        lifecycle_staging_bytes, construction_staging_bytes, delta_bytes,
        resident_bytes, pair_issue_bytes, import_bytes, export_bytes })
}

#[cfg(test)]
mod heap_safe_lifecycle_tests {
    // Targeted cases, not a complete failure matrix or physical-erasure proof.
    // First-install rejection, occupied-slot commit rejection and private body
    // lease corruption are outside this packet's proposed coverage.
    use super::*;
    use std::{cell::Cell, mem::align_of, sync::atomic::Ordering};

    thread_local! {
        static PANIC_AT: Cell<u8> = const { Cell::new(0) };
        static INSTALL_FAIL: Cell<usize> = const { Cell::new(0) };
        static EMPTY_COUNT: Cell<usize> = const { Cell::new(0) };
        static EMPTY_OK: Cell<bool> = const { Cell::new(true) };
        static CLEARED_COUNT: Cell<usize> = const { Cell::new(0) };
        static CLEARED_OK: Cell<bool> = const { Cell::new(true) };
        static RETIRED_COUNT: Cell<usize> = const { Cell::new(0) };
        static RETIRED_OK: Cell<bool> = const { Cell::new(true) };
        static FINISHED_SECRET_COUNT: Cell<usize> = const { Cell::new(0) };
        static FINISHED_SECRET_OK: Cell<bool> = const { Cell::new(true) };
        static EXPECT_ADDRESS: Cell<Option<(u8, usize)>> = const { Cell::new(None) };
        static ADDRESS_COUNT: Cell<usize> = const { Cell::new(0) };
        static ADDRESS_OK: Cell<bool> = const { Cell::new(true) };
    }
    fn reset() {
        // Reset only before constructing fixtures, never inside an observation window.
        compact_dcf::heap_safe_retirement_reset();
        PANIC_AT.with(|v| v.set(0)); INSTALL_FAIL.with(|v| v.set(0));
        EMPTY_COUNT.with(|v| v.set(0)); EMPTY_OK.with(|v| v.set(true));
        CLEARED_COUNT.with(|v| v.set(0)); CLEARED_OK.with(|v| v.set(true));
        RETIRED_COUNT.with(|v| v.set(0)); RETIRED_OK.with(|v| v.set(true));
        FINISHED_SECRET_COUNT.with(|v| v.set(0)); FINISHED_SECRET_OK.with(|v| v.set(true));
        EXPECT_ADDRESS.with(|v| v.set(None)); ADDRESS_COUNT.with(|v| v.set(0));
        ADDRESS_OK.with(|v| v.set(true));
    }
    pub(super) fn point(point: u8) {
        let panic = PANIC_AT.with(|slot| {
            if slot.get() == point { slot.set(0); true } else { false }
        });
        if panic { panic!("heap-safe lifecycle failpoint"); }
    }
    pub(super) fn install_point() -> Result<(), Error> {
        INSTALL_FAIL.with(|slot| match slot.get() {
            0 => Ok(()),
            1 => { slot.set(0); Err(Error::Resource) },
            n => { slot.set(n - 1); Ok(()) },
        })
    }
    // Cleanup observations use only Cell updates and boolean tests of LIVE
    // borrows. No callback, assertion, allocation or saved-pointer dereference.
    pub(super) fn observe_empty(owner: &HeapSafeParty<'_>) {
        EMPTY_COUNT.with(|v| v.set(v.get().saturating_add(1)));
        EMPTY_OK.with(|v| v.set(v.get() && owner.party.is_empty() && owner.party.capacity() == 1));
    }
    pub(super) fn observe_party(party: &Party<'_>) {
        EXPECT_ADDRESS.with(|expected| {
            if let Some((id, pointer)) = expected.get() {
                if party.id == id {
                    ADDRESS_COUNT.with(|v| v.set(v.get().saturating_add(1)));
                    ADDRESS_OK.with(|v| v.set(v.get() && party as *const Party<'_> as usize == pointer));
                }
            }
        });
    }
    fn fields_zero(state: &State, transferred: bool) -> bool {
        match state {
            State::Ready(secret, _) => secret.key.heap_safe_fields_cleared(transferred)
                && *secret.mask == 0,
            State::Opened(secret, _, own) => secret.key.heap_safe_fields_cleared(transferred)
                && *secret.mask == 0 && **own == 0,
        }
    }
    pub(super) fn observe_cleared(state: &State) {
        CLEARED_COUNT.with(|v| v.set(v.get().saturating_add(1)));
        CLEARED_OK.with(|v| v.set(v.get() && fields_zero(state, true)));
    }
    pub(super) fn observe_retired(state: &State) {
        RETIRED_COUNT.with(|v| v.set(v.get().saturating_add(1)));
        let work = match state { State::Ready(_, w) | State::Opened(_, w, _) => w };
        RETIRED_OK.with(|v| v.set(v.get() && fields_zero(state, false)
            && work.frame.iter().all(|v| *v == 0) && work.output.iter().all(|v| *v == 0)));
    }
    pub(super) fn observe_finished_secret(secret: &Secret) {
        FINISHED_SECRET_COUNT.with(|v| v.set(v.get().saturating_add(1)));
        FINISHED_SECRET_OK.with(|v| v.set(v.get()
            && secret.key.heap_safe_fields_cleared(false) && *secret.mask == 0));
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Counts { cleared: usize, retired: usize, corrections: usize }
    fn counts() -> Counts {
        Counts { cleared: CLEARED_COUNT.with(Cell::get), retired: RETIRED_COUNT.with(Cell::get),
            corrections: compact_dcf::heap_safe_retirement_snapshot().0 }
    }
    fn expect_counts(before: Counts, cleared: usize, retired: usize, corrections: usize) {
        let after = counts();
        assert_eq!(Counts { cleared: after.cleared - before.cleared,
            retired: after.retired - before.retired, corrections: after.corrections - before.corrections },
            Counts { cleared, retired, corrections });
        // A true accumulator alone is not callback evidence: require exact
        // positive counts above before interpreting its corresponding flag.
        if cleared != 0 { assert!(CLEARED_OK.with(Cell::get)); }
        if retired != 0 { assert!(RETIRED_OK.with(Cell::get)); }
        if corrections != 0 { assert!(compact_dcf::heap_safe_retirement_snapshot().1); }
    }
    fn expect_finished_secret(before: usize) {
        assert_eq!(FINISHED_SECRET_COUNT.with(Cell::get) - before, 1);
        assert!(FINISHED_SECRET_OK.with(Cell::get));
    }
    fn watch(owner: &HeapSafeParty<'_>) {
        EXPECT_ADDRESS.with(|v| v.set(Some((owner.party[0].id, owner.party.as_ptr() as usize))));
    }
    fn spec() -> Spec { Spec { input_bits: 5, signed: false, threshold: 7 } }
    fn provenance() -> Provenance {
        Provenance { source_digest: [71; 32], profile_digest: [72; 32] }
    }
    fn context() -> Context {
        Context { plan: [73; 32], session: [74; 32], operation: [75; 32], first_tensor_index: 9 }
    }
    fn pair(budget: &Budget) -> [HeapSafeParty<'_>; 2] {
        issue_heap_safe_with(spec(), provenance(), context(), budget, |bytes| {
            bytes.fill(0); Ok(())
        }).unwrap()
    }
    fn native_material(budget: &Budget) -> Material<'_> {
        let [a, b] = issue_with(spec(), provenance(), context(), budget, |bytes| {
            bytes.fill(0); Ok(())
        }).unwrap();
        drop(b);
        a.export_material().unwrap()
    }
    fn assert_observations() {
        if EMPTY_COUNT.with(Cell::get) != 0 { assert!(EMPTY_OK.with(Cell::get)); }
        if CLEARED_COUNT.with(Cell::get) != 0 { assert!(CLEARED_OK.with(Cell::get)); }
        if RETIRED_COUNT.with(Cell::get) != 0 { assert!(RETIRED_OK.with(Cell::get)); }
        if ADDRESS_COUNT.with(Cell::get) != 0 { assert!(ADDRESS_OK.with(Cell::get)); }
        if compact_dcf::heap_safe_retirement_snapshot().0 != 0 {
            assert!(compact_dcf::heap_safe_retirement_snapshot().1);
        }
    }

    #[test]
    fn exact_capacity_and_both_preentropy_allocation_failures() {
        for fail in 0..2 {
            reset();
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            budget.fail_after.store(fail, Ordering::SeqCst);
            let mut calls = 0;
            let before = counts();
            assert!(matches!(issue_heap_safe_with(spec(), provenance(), context(), &budget, |_| {
                calls += 1; Ok(())
            }), Err(Error::Allocation)));
            assert_eq!(calls, 0);
            expect_counts(before, 0, 0, 0);
            assert_eq!(EMPTY_COUNT.with(Cell::get), fail as usize);
            assert_eq!(budget.used_bytes(), 0);
            assert_observations();
        }
        reset();
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let [a, b] = pair(&budget);
        assert_eq!(EMPTY_COUNT.with(Cell::get), 2);
        assert!([&a, &b].iter().all(|p| p.party.len() == 1 && p.party.capacity() == 1));
        let before = counts(); drop(a); expect_counts(before, 0, 1, 5);
        let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
        assert_eq!(budget.used_bytes(), 0);
        assert_observations();
    }

    #[test]
    fn second_install_failure_retires_first_installed_owner_and_incoming_party() {
        reset();
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        INSTALL_FAIL.with(|v| v.set(2));
        let mut entropy = 0;
        let before = counts();
        assert!(matches!(issue_heap_safe_with(spec(), provenance(), context(), &budget, |bytes| {
            entropy += 1; bytes.fill(0xa5); Ok(())
        }), Err(Error::Resource)));
        assert!(entropy > 0);
        assert_eq!(EMPTY_COUNT.with(Cell::get), 2);
        assert_eq!(INSTALL_FAIL.with(Cell::get), 0);
        expect_counts(before, 0, 2, 10);
        assert_eq!(budget.used_bytes(), 0);
        assert_observations();
    }

    #[test]
    fn heap_address_stable_start_finish_and_detached_frame_output_refunds() {
        reset();
        let r = native_heap_safe_resources(spec()).unwrap();
        let budget = Budget::new(r.pair_issue_bytes).unwrap();
        let [mut a, mut b] = pair(&budget);
        watch(&a);
        assert_eq!(budget.admitted_peak_bytes(), r.pair_issue_bytes);
        assert_eq!(budget.used_bytes(), 2 * r.resident_bytes);
        budget.fail_after.store(0, Ordering::SeqCst);
        let before = counts();
        let af = a.start(3).unwrap();
        expect_counts(before, 1, 0, 0);
        let before = counts();
        let bf = b.start(2).unwrap();
        expect_counts(before, 1, 0, 0);
        let before = counts(); let finished = FINISHED_SECRET_COUNT.with(Cell::get);
        let ao = a.finish(bf.as_bytes()).unwrap();
        expect_counts(before, 1, 0, 5); expect_finished_secret(finished);
        let before = counts(); let finished = FINISHED_SECRET_COUNT.with(Cell::get);
        let bo = b.finish(af.as_bytes()).unwrap();
        expect_counts(before, 1, 0, 5); expect_finished_secret(finished);
        assert!((ao.shares()[0] + bo.shares()[0]) & 1 == 1);
        assert!(a.is_consumed() && b.is_consumed());
        let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
        let before = counts(); drop(b); expect_counts(before, 0, 0, 0);
        assert_eq!(ADDRESS_COUNT.with(Cell::get), 3); // start, finish, live Drop
        assert_eq!(budget.used_bytes(), 2 * (r.native.frame_reservation_bytes
            + r.native.output_reservation_bytes));
        drop((ao, bo));
        assert_eq!(budget.used_bytes(), 2 * r.native.frame_reservation_bytes);
        drop((af, bf));
        assert_eq!(budget.used_bytes(), 0);
        assert_observations();
    }

    #[test]
    fn pair_issue_exact_fit_one_short_admits_no_entropy_on_shortfall() {
        let r = native_heap_safe_resources(spec()).unwrap();
        for short in [true, false] {
            reset();
            let budget = Budget::new(r.pair_issue_bytes - usize::from(short)).unwrap();
            let mut calls = 0;
            let before = counts();
            let result = issue_heap_safe_with(spec(), provenance(), context(), &budget, |bytes| {
                calls += 1; bytes.fill(0); Ok(())
            });
            expect_counts(before, 0, 0, 0);
            if short { assert!(matches!(result, Err(Error::Resource))); assert_eq!(calls, 0); }
            else {
                assert!(calls > 0);
                let [a, b] = result.unwrap();
                let before = counts(); drop(a); expect_counts(before, 0, 1, 5);
                let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
            }
            assert_eq!(budget.used_bytes(), 0);
            assert_observations();
        }
    }

    #[test]
    fn wrong_phase_bad_share_peer_cancel_ready_opened_and_drop_burn_in_place() {
        for case in 0..10 {
            reset();
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let [mut a, mut b] = pair(&budget);
            watch(&a);
            let frame = if matches!(case, 2 | 3 | 4 | 6 | 7 | 9) {
                let before = counts(); let frame = a.start(0).unwrap();
                expect_counts(before, 1, 0, 0); Some(frame)
            } else { None };
            let peer = if case == 4 {
                let before = counts(); let peer = b.start(0).unwrap();
                expect_counts(before, 1, 0, 0); Some(peer)
            } else { None };
            if case >= 8 {
                // Measure each Party separately, before detached-frame noise.
                let before = counts(); drop(a); expect_counts(before, 0, 1, 5);
                let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
                assert_observations();
                assert_eq!(budget.used_bytes(), if case == 9 {
                    resources(spec()).unwrap().frame_reservation_bytes
                } else { 0 });
                drop((frame, peer)); assert_eq!(budget.used_bytes(), 0); continue;
            }
            let before = counts();
            match case {
                0 => assert!(matches!(a.start(32), Err(Error::Domain))),
                1 => assert!(matches!(a.finish(&[]), Err(Error::Context))),
                2 => assert!(matches!(a.start(0), Err(Error::Context))),
                3 => assert!(matches!(a.finish(&[]), Err(Error::Context))),
                4 => {
                    let mut malformed = peer.as_ref().unwrap().as_bytes().to_vec(); malformed[72] ^= 1;
                    assert!(matches!(a.finish(&malformed), Err(Error::Context)));
                }
                5 | 6 => a.cancel(),
                7 => assert!(matches!(a.export_material(), Err(Error::Context))),
                _ => unreachable!(),
            }
            expect_counts(before, usize::from(case <= 4), usize::from(case >= 5), 5);
            assert!(a.is_consumed());
            let before = counts(); a.cancel(); expect_counts(before, 0, 0, 0);
            let before = counts();
            assert!(matches!(a.start(0), Err(Error::Consumed)));
            expect_counts(before, 0, 0, 0);
            assert_observations();
            let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
            let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
            drop((frame, peer));
            assert_eq!(budget.used_bytes(), 0);
            assert_observations();
        }
    }

    #[test]
    fn borrowed_export_stable_address_legacy_wire_and_independent_packet_lease() {
        reset();
        let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let legacy = native_material(&source);
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let [mut a, b] = pair(&budget);
        let before = counts(); drop(b); expect_counts(before, 0, 1, 5); watch(&a);
        let r = native_heap_safe_resources(spec()).unwrap();
        let before = counts();
        let material = a.export_material().unwrap();
        expect_counts(before, 0, 1, 5);
        assert!(material.as_bytes() == legacy.as_bytes());
        assert!(a.is_consumed());
        assert_eq!(budget.used_bytes(), r.resident_bytes + r.native.packet_bytes + size_of::<Material<'_>>());
        let pointer = material.as_bytes().as_ptr();
        let packet = material.into_packet().unwrap();
        assert_eq!(packet.as_bytes().as_ptr(), pointer); // backing is still LIVE
        assert!(packet.as_bytes() == legacy.as_bytes());
        let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
        assert_eq!(ADDRESS_COUNT.with(Cell::get), 2);
        assert_eq!(budget.used_bytes(), wire::MaterialPacket::owned_reservation_bytes(r.native.packet_bytes).unwrap());
        drop(packet); assert_eq!(budget.used_bytes(), 0);
        assert_observations();
    }

    #[test]
    fn export_admission_allocation_failure_and_exact_fit_one_short_retire_ready() {
        let r = native_heap_safe_resources(spec()).unwrap();
        for case in 0..3 {
            reset();
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let [mut a, b] = pair(&budget);
            let before = counts(); drop(b); expect_counts(before, 0, 1, 5); watch(&a);
            let blocker = if case < 2 {
                Some(budget.reserve(MAX_ALLOCATION_BYTES - r.resident_bytes
                    - r.native.export_overlap_bytes + usize::from(case == 0)).unwrap())
            } else { budget.fail_after.store(0, Ordering::SeqCst); None };
            let before = counts(); let result = a.export_material();
            expect_counts(before, 0, 1, 5);
            if case == 1 { assert!(result.is_ok()); drop(result); }
            else { assert!(result.is_err()); }
            assert!(a.is_consumed());
            assert_observations();
            let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
            drop(blocker); assert_eq!(budget.used_bytes(), 0);
        }
    }

    #[test]
    fn postdecode_delta_funding_and_backing_allocation_failure_burn_claim() {
        let r = native_heap_safe_resources(spec()).unwrap();
        assert!(r.resident_bytes > r.native.import_reservation_bytes);
        for allocation in [false, true] {
            reset();
            let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let material = native_material(&source);
            let guards = Budget::new(66).unwrap();
            let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
            let destination = Budget::new(if allocation { MAX_ALLOCATION_BYTES }
                else { r.resident_bytes - 1 }).unwrap();
            // Native decode has three allocations: frame, output, corrections.
            if allocation { destination.fail_after.store(3, Ordering::SeqCst); }
            let packet = wire::MaterialPacket::from_bytes_self_owned(material.as_bytes(), &source).unwrap();
            let before = counts();
            assert!(HeapSafeParty::import_packet(spec(), provenance(), context(), 0,
                material.nonce(), packet, &mut guard, &destination).is_err());
            expect_counts(before, 0, 1, 5); // returned stack Party; material source still alive
            assert_eq!(destination.used_bytes(), 0);
            let fresh = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let before = counts();
            assert!(matches!(HeapSafeParty::import_bytes(spec(), provenance(), context(), 0,
                material.nonce(), material.as_bytes(), &mut guard, &fresh), Err(Error::Consumed)));
            expect_counts(before, 0, 0, 0);
            assert_eq!(fresh.used_bytes(), 0);
            assert_observations();
        }
    }

    #[test]
    fn imported_resident_exact_fit_one_short_and_stage1_byte_packet_material_reuse() {
        let r = native_heap_safe_resources(spec()).unwrap();
        for kind in 0..3 {
            for short in [true, false] {
                reset();
                let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                let material = native_material(&source);
                let guards = Budget::new(66).unwrap();
                let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
                // Same-budget bytes retain O(C) through native decode; it is
                // gone before static Delta admission. Quote sums are conservative.
                let packet_peak = r.native.import_reservation_bytes
                    + wire::MaterialPacket::owned_reservation_bytes(r.native.packet_bytes).unwrap();
                let peak = r.resident_bytes.max(if kind == 2 { packet_peak }
                    else { r.native.import_reservation_bytes });
                assert_eq!(peak, r.resident_bytes); // fixture targets post-decode Delta admission
                let destination = Budget::new(peak - usize::from(short)).unwrap();
                let before = counts();
                let result = match kind {
                    0 => HeapSafeParty::import_material(spec(), provenance(), context(), 0,
                        material.nonce(), Material::from_bytes(material.as_bytes(), &source).unwrap(),
                        &mut guard, &destination),
                    1 => HeapSafeParty::import_packet(spec(), provenance(), context(), 0,
                        material.nonce(), wire::MaterialPacket::from_bytes(material.as_bytes(), &source).unwrap(),
                        &mut guard, &destination),
                    _ => HeapSafeParty::import_bytes(spec(), provenance(), context(), 0,
                        material.nonce(), material.as_bytes(), &mut guard, &destination),
                };
                if short {
                    assert!(result.is_err());
                    expect_counts(before, 0, 1, 5);
                    let fresh = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                    let before = counts();
                    assert!(matches!(HeapSafeParty::import_bytes(spec(), provenance(), context(), 0,
                        material.nonce(), material.as_bytes(), &mut guard, &fresh), Err(Error::Consumed)));
                    expect_counts(before, 0, 0, 0);
                } else {
                    expect_counts(before, 0, 0, 0);
                    let mut owner = result.unwrap(); watch(&owner);
                    assert_eq!(destination.used_bytes(), r.resident_bytes);
                    let before = counts(); owner.cancel(); expect_counts(before, 0, 1, 5);
                    let before = counts(); drop(owner); expect_counts(before, 0, 0, 0);
                }
                assert_eq!(destination.used_bytes(), 0);
                assert_observations();
            }
        }
    }

    #[test]
    fn partial_field_precommit_and_export_unwind_clear_original_slots() {
        // Error-path destination root/mask automatic erasure is not directly
        // observed. D observes every correction field live in Correction::drop;
        // C/R observe original slots (except explicit rejected-successor R below).
        for point in 1..=5 {
            reset();
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let [mut a, b] = pair(&budget);
            let before = counts(); drop(b); expect_counts(before, 0, 1, 5); watch(&a);
            let frame = if point == 3 {
                let before = counts(); let frame = a.start(0).unwrap();
                expect_counts(before, 1, 0, 0); Some(frame)
            } else { None };
            PANIC_AT.with(|v| v.set(point));
            let before = counts(); // point 3 snapshot AFTER preparatory start
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if point == 5 { let _ = a.export_material(); }
                else if point == 3 { let _ = a.finish(&[]); }
                else { let _ = a.start(0); }
            }));
            assert!(unwind.is_err());
            expect_counts(before, usize::from(point == 4), usize::from(point != 4), 5);
            assert_eq!(PANIC_AT.with(Cell::get), 0);
            assert!(a.is_consumed()); assert_observations();
            let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
            drop(frame); assert_eq!(budget.used_bytes(), 0);
            assert_observations();
        }
        // Unwind INSIDE the shared key transfer, before mask copy or state.take.
        for point in 1..=3 {
            reset();
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let [mut a, b] = pair(&budget);
            let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
            compact_dcf::heap_safe_transfer_panic_at(point);
            let before = counts();
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = a.start(0);
            }));
            assert!(unwind.is_err()); assert!(a.is_consumed());
            expect_counts(before, 0, 1, 5);
            assert_eq!(compact_dcf::heap_safe_transfer_panic_pending(), 0);
            assert_observations();
            let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
            assert_eq!(budget.used_bytes(), 0);
        }
    }

    #[test]
    fn commit_rejects_ready_successor_and_retires_it_while_delta_is_held() {
        reset();
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let [mut a, b] = pair(&budget);
        let before = counts(); drop(b); expect_counts(before, 0, 1, 5);
        let held = budget.used_bytes();
        let before = counts();
        {
            let mut guard = LifecycleGuard { slot: &mut a.party[0].state, armed: true };
            let ready = take_cleared(&mut *guard.slot).unwrap();
            assert!(matches!(guard.commit_start(ready), Err(Error::Context)));
            assert!(guard.slot.is_none());
            assert_eq!(budget.used_bytes(), held);
        }
        expect_counts(before, 1, 1, 5); // R is rejected DEST, not original cleared shell
        assert!(a.is_consumed()); assert_observations();
        let before = counts(); drop(a); expect_counts(before, 0, 0, 0);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn actual_result_capture_iterator_control_inventory_and_v1_goldens() {
        let r = native_heap_safe_resources(spec()).unwrap();
        assert_eq!(r.native, resources(spec()).unwrap());
        assert_eq!(r.shared_transfer_staging_bytes,
            RingComparison::heap_safe_transfer_staging_bytes().unwrap());
        assert_eq!(r.delta_bytes, r.shared_transfer_staging_bytes
            + r.lifecycle_staging_bytes + r.construction_staging_bytes);
        assert_eq!(r.resident_bytes, r.native.party_reservation_bytes + r.delta_bytes);
        assert_eq!(r.pair_issue_bytes, r.native.combined_reservation_bytes + 2 * r.delta_bytes);
        let o = wire::MaterialPacket::owned_reservation_bytes(r.native.packet_bytes).unwrap();
        let d = wire::MaterialPacket::ownership_transition_bytes().unwrap();
        assert_eq!(r.import_bytes, o + d + r.native.import_reservation_bytes + r.delta_bytes);
        assert_eq!(r.export_bytes, r.resident_bytes + r.native.export_overlap_bytes
            + size_of::<wire::MaterialPacket<'_>>() + d);
        // Independent grouped coefficient check of every actual native row.
        // No guard fields counted again; no whole-Party identity borrow, no
        // copied Resources slot, and no untyped padding allowance.
        let lifecycle = 3 * size_of::<Secret>() + 6 * size_of::<Zeroizing<u64>>()
            + size_of::<Option<State>>() + 5 * size_of::<State>() + 2 * size_of::<Work>()
            + 3 * size_of::<Result<State, Error>>()
            + 2 * size_of::<Result<StartTransition<'_>, Error>>()
            + 2 * size_of::<Frame<'_>>() + 6 * size_of::<Result<(), Error>>()
            + 4 * size_of::<Result<Output<'_>, Error>>()
            + 4 * size_of::<Result<Material<'_>, Error>>()
            + size_of::<Output<'_>>() + size_of::<Material<'_>>()
            + 2 * size_of::<Result<Frame<'_>, Error>>()
            + size_of::<LifecycleGuard<'_>>()
            + 2 * size_of::<StartIdentity>() + 2 * size_of::<FinishIdentity>()
            + 2 * size_of::<ExportIdentity>() + 2 * size_of::<EncodeReady<'_>>()
            + encoder_layout().0 + size_of::<&EncodeReady<'_>>()
            + size_of::<&mut HeapSafeParty<'_>>() + size_of::<&mut Party<'_>>()
            + size_of::<&mut Option<State>>() + size_of::<&mut LifecycleGuard<'_>>()
            + size_of::<&mut Lease<'_>>() + size_of::<&mut Secret>()
            + size_of::<&mut Zeroizing<u64>>() + 2 * size_of::<&Secret>()
            + size_of::<&Budget>() + 2 * size_of::<&[u8]>() + 2 * size_of::<&mut Vec<u8>>()
            + 2 * size_of::<&mut State>() + size_of::<&mut Work>()
            + size_of::<&State>() + size_of::<&Party<'_>>() + size_of::<&HeapSafeParty<'_>>()
            + size_of::<std::slice::IterMut<'_, Party<'_>>>()
            + size_of::<Option<&mut State>>() + size_of::<Result<&mut State, Error>>()
            + size_of::<Option<&State>>() + size_of::<Option<&mut Party<'_>>>()
            + size_of::<Result<&mut Party<'_>, Error>>() + size_of::<Option<&Party<'_>>>()
            + 6 * size_of::<u64>() + 4 * size_of::<[u8; 4]>() + 5 * size_of::<[u8; 8]>()
            + size_of::<Lease<'_>>() + size_of::<wire::MaterialPacket<'_>>()
            + 2 * size_of::<Result<Lease<'_>, Error>>()
            + 2 * size_of::<Result<wire::MaterialPacket<'_>, Error>>();
        assert_eq!(r.lifecycle_staging_bytes, lifecycle);
        let construction = 4 * size_of::<Party<'_>>() + 3 * size_of::<HeapSafeParty<'_>>()
            + 2 * size_of::<Result<Vec<Party<'_>>, Error>>()
            + 6 * size_of::<Result<HeapSafeParty<'_>, Error>>()
            + size_of::<&mut HeapSafeParty<'_>>() + 2 * size_of::<Result<(), Error>>()
            + 3 * size_of::<Lease<'_>>() + 2 * size_of::<&Budget>()
            + 2 * size_of::<[HeapSafeParty<'_>; 2]>()
            + 2 * size_of::<Result<Party<'_>, Error>>() + size_of::<Result<[Party<'_>; 2], Error>>()
            + 4 * size_of::<Result<[HeapSafeParty<'_>; 2], Error>>()
            + size_of::<usize>() + size_of::<&mut Lease<'_>>()
            + 2 * size_of::<Result<Lease<'_>, Error>>()
            + 2 * size_of::<Spec>() + 2 * size_of::<Provenance>() + 2 * size_of::<Context>()
            + size_of::<u8>() + size_of::<[u8; 32]>()
            + size_of::<&mut wire::ImportGuard<'_>>() + size_of::<&[u8]>()
            + size_of::<Material<'_>>() + size_of::<wire::MaterialPacket<'_>>()
            + size_of::<&mut [u8]>() + 2 * size_of::<Result<(), PrimitiveError>>();
        assert_eq!(r.construction_staging_bytes, construction);
        assert_eq!(encoder_layout(), (size_of::<EncodeReady<'_>>(), size_of::<&EncodeReady<'_>>()));
        assert_eq!(size_of::<LifecycleGuard<'_>>(), size_of::<(&mut Option<State>, bool)>());
        assert!(size_of::<Result<State, Error>>() >= size_of::<State>());
        assert!(size_of::<Result<StartTransition<'_>, Error>>() >= size_of::<StartTransition<'_>>());
        assert!(size_of::<Result<HeapSafeParty<'_>, Error>>() >= size_of::<HeapSafeParty<'_>>());
        assert!(size_of::<Result<Vec<Party<'_>>, Error>>() >= size_of::<Vec<Party<'_>>>());
        assert!(size_of::<std::slice::IterMut<'_, Party<'_>>>() > 0);
        let wide = resources(Spec { input_bits: 50, signed: true, threshold: 0 }).unwrap();
        assert_eq!((wide.key.encoded_key_bytes, wide.body_bytes, wide.packet_bytes), (1324, 1332, 1452));
        assert_eq!((wide.frame_bytes, wide.output_bytes), (88, 8));
        assert_eq!(wide.inventory.party, size_of::<Party<'_>>());
        assert_eq!(wide.party_reservation_bytes, wide.inventory.party + wide.key.key_capacity_bytes
            + wide.frame_reservation_bytes + wide.output_reservation_bytes
            + wide.transition_staging_bytes + wide.evaluation_scratch_bytes);
        assert_eq!(wide.combined_reservation_bytes, 2 * wide.party_reservation_bytes
            + wide.key.issuance_scratch_bytes + wide.issuance_staging_bytes
            + wide.transport_scratch_bytes + 2 * wide.export_overlap_bytes);
        #[cfg(target_pointer_width = "64")]
        {
            // Current-target layout/composition contracts; no recovered historical
            // typed-layout baseline. Enum niche placement is compiler-selected.
            assert_eq!((size_of::<Resources>(), align_of::<Resources>()), (360, 8));
            assert_eq!((size_of::<Secret>(), size_of::<Work>()), (72, 48));
            assert_eq!((size_of::<HeapSafeParty<'_>>(), align_of::<HeapSafeParty<'_>>()), (40, 8));
            let ready = size_of::<Secret>() + size_of::<Work>();
            let opened = ready + size_of::<Zeroizing<u64>>();
            let state = size_of::<State>();
            let optional = size_of::<Option<State>>();
            let alignment = align_of::<State>();
            assert_eq!(alignment, 8);
            assert_eq!(align_of::<Option<State>>(), alignment);
            assert!(state >= opened);
            assert!(state <= opened + alignment);
            assert!(optional >= state);
            assert!(optional <= state + alignment);
            assert_eq!(size_of::<Spec>(), 16);
            assert_eq!(size_of::<Lease<'_>>(), 16);
            assert_eq!(align_of::<Party<'_>>(), 8);
            let fields = size_of::<u8>() + size_of::<Spec>() + 2 * size_of::<[u8; 32]>()
                + size_of::<Resources>() + optional + size_of::<Lease<'_>>();
            assert_eq!(size_of::<Party<'_>>(), (fields + 7) & !7);
        }
    }
}

#[cfg(test)]
#[path = "typed_comparison_tests.rs"]
mod tests;

#[cfg(test)]
mod packet_ownership_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    fn spec() -> Spec { Spec { input_bits: 5, signed: false, threshold: 7 } }
    fn provenance() -> Provenance {
        Provenance { source_digest: [71; 32], profile_digest: [72; 32] }
    }
    fn context() -> Context {
        Context { plan: [73; 32], session: [74; 32], operation: [75; 32], first_tensor_index: 9 }
    }
    fn material(budget: &Budget) -> Material<'_> {
        let [a, b] = issue_with(spec(), provenance(), context(), budget, |bytes| {
            bytes.fill(0);
            Ok(())
        }).unwrap();
        drop(b);
        a.export_material().unwrap()
    }

    #[test]
    fn native_into_packet_keeps_bytes_pointer_and_independent_budget_charges() {
        let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let destination = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let guard_budget = Budget::new(66).unwrap();
        let mut guard = wire::ImportGuard::new(2, &guard_budget).unwrap();
        let material = material(&source);
        let expected = material.as_bytes().to_vec();
        let pointer = material.as_bytes().as_ptr();
        let nonce = material.nonce();
        let c = expected.len();
        source.fail_after.store(0, Ordering::SeqCst);
        let packet = material.into_packet().unwrap();
        assert_eq!(packet.as_bytes(), expected);
        assert_eq!(packet.as_bytes().as_ptr(), pointer);
        assert_eq!(source.used_bytes(), wire::MaterialPacket::owned_reservation_bytes(c).unwrap());
        // Retain one independently owned packet while importing another; source
        // charge cannot be silently transferred into the decoded Party budget.
        source.fail_after.store(-1, Ordering::SeqCst);
        let copy = wire::MaterialPacket::from_bytes_self_owned(&expected, &source).unwrap();
        let held = source.used_bytes();
        let party = decode_preclaimed(&packet, spec(), provenance(), context(), 0, nonce, &destination).unwrap();
        assert_eq!(source.used_bytes(), held);
        assert_eq!(destination.used_bytes(), resources(spec()).unwrap().party_reservation_bytes);
        drop(party);
        let party = Party::import_packet(spec(), provenance(), context(), 0, nonce,
            copy, &mut guard, &destination).unwrap();
        assert_eq!(source.used_bytes(), wire::MaterialPacket::owned_reservation_bytes(c).unwrap());
        assert_eq!(destination.used_bytes(), resources(spec()).unwrap().party_reservation_bytes);
        assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 0, nonce,
            &expected, &mut guard, &destination), Err(Error::Consumed)));
        drop((party, packet));
        assert_eq!(source.used_bytes(), 0);
        assert_eq!(destination.used_bytes(), 0);
    }

    #[test]
    fn native_claim_precedes_bad_length_spec_context_budget_and_allocation() {
        let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&source);
        let bytes = original.as_bytes();
        let nonce = original.nonce();
        // Four allocation sites: packet copy, frame, output, correction storage.
        for case in 0..8 {
            let guards = Budget::new(66).unwrap();
            let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
            let budget = Budget::new(if case == 3 { 1 } else { MAX_ALLOCATION_BYTES }).unwrap();
            let mut s = spec();
            let mut c = context();
            if case == 1 { s.input_bits = 0; }
            if case == 2 { c.first_tensor_index = u64::MAX; }
            if case >= 4 { budget.fail_after.store(case - 4, Ordering::SeqCst); }
            let input = if case == 0 { &bytes[..1] } else { bytes };
            assert!(Party::import_bytes(s, provenance(), c, 0, nonce, input,
                &mut guard, &budget).is_err());
            assert_eq!(budget.used_bytes(), 0);
            // Claim must reject before even checking this deliberately bad length.
            assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 0,
                nonce, &[], &mut guard, &budget), Err(Error::Consumed)));
        }
        let guards = Budget::new(33).unwrap();
        let mut guard = wire::ImportGuard::new(1, &guards).unwrap();
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 2, nonce,
            &[], &mut guard, &budget), Err(Error::Domain)));
        let party = Party::import_bytes(spec(), provenance(), context(), 0, nonce,
            bytes, &mut guard, &budget).unwrap();
        drop(party);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn native_packet_source_and_destination_exhaustion_burn_claim() {
        let issuer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&issuer);
        let bytes = original.as_bytes();
        let nonce = original.nonce();
        let c = bytes.len();
        let o = wire::MaterialPacket::owned_reservation_bytes(c).unwrap();
        let d = wire::MaterialPacket::ownership_transition_bytes().unwrap();
        let j = resources(spec()).unwrap().import_reservation_bytes;
        for source_short in [true, false] {
            let source = Budget::new(if source_short { o + d - 1 } else { o + d }).unwrap();
            let destination = Budget::new(if source_short { j } else { j - 1 }).unwrap();
            let guards = Budget::new(66).unwrap();
            let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
            let packet = wire::MaterialPacket::from_bytes(bytes, &source).unwrap();
            assert!(matches!(Party::import_packet(spec(), provenance(), context(), 0,
                nonce, packet, &mut guard, &destination), Err(Error::Resource)));
            assert_eq!(source.used_bytes(), 0);
            assert_eq!(destination.used_bytes(), 0);
            assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 0,
                nonce, &[], &mut guard, &destination), Err(Error::Consumed)));
        }
    }

    #[test]
    fn native_packet_spare_capacity_burns_claim_after_decode_without_leaks() {
        let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let destination = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&source);
        let baseline = source.used_bytes();
        let guards = Budget::new(66).unwrap();
        let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
        let packet = wire::MaterialPacket::test_copy_with_spare(original.as_bytes(), 73, &source);
        let nonce = original.nonce();
        assert!(matches!(Party::import_packet(spec(), provenance(), context(), 0,
            nonce, packet, &mut guard, &destination), Err(Error::Resource)));
        assert_eq!(source.used_bytes(), baseline);
        assert_eq!(destination.used_bytes(), 0);
        assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 0,
            nonce, &[], &mut guard, &destination), Err(Error::Consumed)));
    }

    #[test]
    fn native_packet_claim_burns_for_spec_context_hash_and_decode_allocation() {
        let issuer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&issuer);
        for case in 0..6 {
            let source = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let destination = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let guards = Budget::new(66).unwrap();
            let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
            let packet = wire::MaterialPacket::from_bytes(original.as_bytes(), &source).unwrap();
            let mut s = spec();
            let mut c = context();
            if case == 0 { s.input_bits = 0; }
            if case == 1 { c.first_tensor_index = u64::MAX; }
            if case == 2 { c.plan[0] ^= 1; }
            if case >= 3 { destination.fail_after.store(case - 3, Ordering::SeqCst); }
            assert!(Party::import_packet(s, provenance(), c, 0, original.nonce(),
                packet, &mut guard, &destination).is_err());
            assert_eq!(source.used_bytes(), 0);
            assert_eq!(destination.used_bytes(), 0);
            assert!(matches!(Party::import_bytes(spec(), provenance(), context(), 0,
                original.nonce(), &[], &mut guard, &destination), Err(Error::Consumed)));
        }
    }

    #[test]
    fn native_bytes_and_packet_import_exact_fit_one_short_and_legacy_codec() {
        let issuer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&issuer);
        let bytes = original.as_bytes();
        let nonce = original.nonce();
        let r = resources(spec()).unwrap();
        let o = wire::MaterialPacket::owned_reservation_bytes(bytes.len()).unwrap();
        let d = wire::MaterialPacket::ownership_transition_bytes().unwrap();
        for copying in [false, true] {
            for short in [true, false] {
                let source = Budget::new(o + d).unwrap();
                let overlap = if copying { o + r.import_reservation_bytes } else { r.import_reservation_bytes };
                assert!(o + d < o + r.import_reservation_bytes);
                let destination = Budget::new(overlap - usize::from(short)).unwrap();
                let guards = Budget::new(66).unwrap();
                let mut guard = wire::ImportGuard::new(2, &guards).unwrap();
                let result = if copying {
                    Party::import_bytes(spec(), provenance(), context(), 0, nonce,
                        bytes, &mut guard, &destination)
                } else {
                    let packet = wire::MaterialPacket::from_bytes(bytes, &source).unwrap();
                    Party::import_packet(spec(), provenance(), context(), 0, nonce,
                        packet, &mut guard, &destination)
                };
                if short {
                    assert!(matches!(result, Err(Error::Resource)));
                    // Fresh, roomy counter prevents the original shortfall from
                    // masking replay rejection for this SAME role/nonce/guard.
                    let retry_budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                    let retry = if copying {
                        Party::import_bytes(spec(), provenance(), context(), 0, nonce,
                            bytes, &mut guard, &retry_budget)
                    } else {
                        let packet = wire::MaterialPacket::from_bytes(bytes, &retry_budget).unwrap();
                        Party::import_packet(spec(), provenance(), context(), 0, nonce,
                            packet, &mut guard, &retry_budget)
                    };
                    assert!(matches!(retry, Err(Error::Consumed)));
                    assert_eq!(retry_budget.used_bytes(), 0);
                } else {
                    let party = result.unwrap();
                    assert_eq!(destination.used_bytes(), r.party_reservation_bytes);
                    // Deterministic zero-entropy fixture: old native codec must
                    // re-export exactly, not merely parse its own new wrapper.
                    let roomy = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                    let old = Material::from_bytes(bytes, &roomy).unwrap();
                    let mut old_guard = wire::ImportGuard::new(1, &roomy).unwrap();
                    let old_party = Party::import_material(spec(), provenance(), context(), 0,
                        nonce, old, &mut old_guard, &roomy).unwrap();
                    let old_export = old_party.export_material().unwrap();
                    assert_eq!(old_export.as_bytes(), bytes);
                    drop(party);
                }
                assert_eq!(source.used_bytes(), 0);
                assert_eq!(destination.used_bytes(), 0);
            }
        }
    }

    #[test]
    fn native_into_packet_metadata_overlap_exact_fit_and_one_short() {
        let issuer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = material(&issuer);
        let c = original.as_bytes().len();
        let metadata = size_of::<Material<'_>>();
        let i = size_of::<wire::MaterialPacket<'_>>();
        let d = wire::MaterialPacket::ownership_transition_bytes().unwrap();
        // Material::from_bytes additionally admits transport scratch; consume
        // available headroom AFTER construction so upgrade sees exact U / U-1.
        for short in [true, false] {
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let material = Material::from_bytes(original.as_bytes(), &budget).unwrap();
            let pointer = material.as_bytes().as_ptr();
            assert_eq!(budget.used_bytes(), c + metadata);
            let blocker = budget.reserve(MAX_ALLOCATION_BYTES - c - metadata - i - d + usize::from(short)).unwrap();
            budget.fail_after.store(0, Ordering::SeqCst);
            let result = material.into_packet();
            if short {
                assert!(matches!(result, Err(Error::Resource)));
                assert_eq!(budget.used_bytes(), blocker.bytes);
            } else {
                let packet = result.unwrap();
                assert_eq!(packet.as_bytes().as_ptr(), pointer);
                assert_eq!(packet.as_bytes(), original.as_bytes());
                assert_eq!(budget.used_bytes(), blocker.bytes + c + i);
                drop(packet);
            }
            drop(blocker);
            assert_eq!(budget.used_bytes(), 0);
        }
    }
}
