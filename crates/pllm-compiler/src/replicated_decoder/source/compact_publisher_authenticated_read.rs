//! Generated-only observed-byte closure of one tensor spanning up to two slabs.
//! No backing immutability, compiler publication authority or installed route.
use super::*;
use crate::original_source::OriginalSourcePlan;
use pllm_core::public_file::IoAttempt;
use pllm_garble::shared_allocation::OwnedExternalCharge;
use sha2::Digest as _;

const SLAB_BYTES: usize = 128 << 10;
const MAX_SLABS: usize = 2;
const SLOT_WORK: u64 = 4096;

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Binding,
    Budget,
    Extent,
    Io,
    Content,
    Census,
    Retired,
    Cancelled,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Scope<'a> {
    source: [u8; 32],
    composition: [u8; 32],
    session: [u8; 32],
    role: u8,
    epoch: u64,
    ordinal: usize,
    key: &'a str,
    shape: &'a [usize],
}

#[derive(Clone, Copy)]
struct Authority<'a> {
    original: &'a OriginalSourcePlan,
    controller: &'a OwnedExternalCharge,
    sponsor: &'a OwnedExternalCharge,
    directory: &'a Arc<dyn pllm_core::public_file::SnapshotDirectory>,
    scope: Scope<'a>,
}

impl Authority<'_> {
    fn matches(&self, other: &Authority<'_>) -> bool {
        std::ptr::eq(self.original, other.original)
            && std::ptr::eq(self.controller, other.controller)
            && std::ptr::eq(self.sponsor, other.sponsor)
            && Arc::ptr_eq(self.directory, other.directory)
            && self.scope == other.scope
    }
}

struct Pair<'a> {
    raw: PublicByteFile,
    encoded: PublicByteFile,
    root: &'a OwnedBudget,
    authority: Authority<'a>,
    encoded_digest: [u8; 32],
    // Established by the generated collector handoff, never by a use request.
    tied_embedding: bool,
}

// No PUMA writer or partial scanner may survive this fixture handoff. This
// proves completion of the collector's Rust writer states, not FD sealing.
fn check_collection_closed(state: &Collection) -> Result<(), Refusal> {
    if state.writer.is_some() || state.raw_writer.is_some() || state.byte_raw_writer.is_some()
        || state.geometry_active.is_some() || state.scan.is_some()
        || state.gamma.is_some() || state.norms.is_some()
        || state.cursor != state.shapes.len() || state.snapshots.len() != state.shapes.len()
        || state.offset != 0 || state.issued != 0 || state.issue_offset != 0
    {
        return Err(Refusal::Census);
    }
    Ok(())
}

fn plan_ties_lookup_and_readout(original: &OriginalSourcePlan, key: &str) -> bool {
    use pllm_models::ModelOperator;
    let plan = original.plan();
    [&plan.prefill, &plan.decode].into_iter().all(|graph| {
        let mut lookup = false;
        let mut readout = false;
        for op in &graph.operations {
            let weight = op.attributes.get("weight").and_then(|v| v.as_str());
            match op.operator {
                ModelOperator::TokenLookup => lookup = weight == Some(key),
                ModelOperator::OutputHead => {
                    readout = weight == Some(key)
                        && op.attributes.get("tied").and_then(|v| v.as_bool()) == Some(true);
                }
                _ => {}
            }
        }
        lookup && readout
    })
}

// Files move with the receipt into the observed owner or retire on refusal.
// Neither owner can clone itself or lend a file.
struct Receipt<'a> {
    pair: Pair<'a>,
    encoded_identity: Identity,
    census: Census,
    _census_cover: OwnedExternalCharge,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    offset: usize,
    bytes: usize,
    digest: [u8; 32],
}

#[derive(Default)]
struct Census {
    entries: [Entry; MAX_SLABS],
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edge {
    Lookup,
    Readout,
}

struct ObservedEof<'a> {
    receipt: Receipt<'a>,
    next: Edge,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity(u64, u64);

// Fixture-only integer accounting. Window counts do not change the tariff
// for any existing route. Q18 lane work remains an illustrative byte term.
fn work(raw: usize, encoded: usize) -> u64 {
    let windows = encoded.div_ceil(SLAB_BYTES) as u64;
    if raw == 0 {
        return encoded_pass_work(encoded, false);
    }
    let attempts = 2 + 4 * windows;
    let hash_and_retire = 2 * windows + 3;
    let scratch = 2 * SLAB_BYTES;
    // Raw destination, hash and decode; conversion output and hash; encoded
    // destination plus per-slab and whole-stream hashes.
    let byte_views = 3 * raw + 5 * encoded;
    let table_and_comparisons = windows as usize * (size_of::<Entry>() + 32) + 64;
    SLOT_WORK * (attempts + hash_and_retire) + (scratch + byte_views + table_and_comparisons) as u64
}

fn encoded_pass_work(encoded: usize, eof: bool) -> u64 {
    let windows = encoded.div_ceil(SLAB_BYTES) as u64;
    let observations = if eof { 2 } else { 2 * windows };
    let full_digest = if eof { encoded as u64 + SLOT_WORK + 32 } else { 0 };
    // One pre/post pair around EOF (around every loan during use), exact read
    // slots, per-window SHA finalization/table check, control and retirement.
    let table_and_control = windows * (size_of::<Entry>() as u64 + 32 + 2 * SLOT_WORK);
    SLOT_WORK * (observations + windows + 1)
        + (2 * SLAB_BYTES + 2 * encoded) as u64
        + table_and_control
        + full_digest
}

fn geometry(extent: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..extent).step_by(SLAB_BYTES).map(move |offset| (offset, (extent - offset).min(SLAB_BYTES)))
}

impl Census {
    fn ordered(&self, extent: usize) -> Result<&[Entry], Refusal> {
        let entries = self.entries.get(..self.count).ok_or(Refusal::Census)?;
        if entries.len() != extent.div_ceil(SLAB_BYTES)
            || entries.iter().zip(geometry(extent)).any(|(entry, (offset, bytes))| {
                (entry.offset, entry.bytes) != (offset, bytes)
            })
        {
            return Err(Refusal::Census);
        }
        Ok(entries)
    }
}

impl<'a> Pair<'a> {
    fn with_slab<T>(
        &self,
        authority: Authority<'_>,
        debit: u64,
        cancelled: &impl Fn() -> bool,
        run: impl FnOnce(&mut [u8]) -> Result<T, Refusal>,
    ) -> Result<T, Refusal> {
        let root = self.root.budget();
        if !self.authority.matches(&authority)
            || !std::ptr::eq(authority.original.budget(), root)
            || !authority.controller.is_for(root)
            || !authority.sponsor.is_for(root)
            || authority.sponsor.payload_bytes() == 0
        {
            return Err(Refusal::Binding);
        }
        if cancelled() {
            return Err(Refusal::Cancelled);
        }
        let _scratch_cover = self.root.charge_external(SLAB_BYTES + size_of::<Vec<u8>>())
            .map_err(|_| Refusal::Budget)?;
        authority.original.prepay_primitive_work(authority.controller, debit)
            .map_err(|_| Refusal::Budget)?;
        let mut slab = Zeroizing::new(vec![0; SLAB_BYTES]);
        run(&mut slab[..])
    }

    fn authenticate(
        self,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
    ) -> Result<Receipt<'a>, Refusal> {
        let words = self.authority.scope.shape.iter().try_fold(1u64, |n, &dim| {
            n.checked_mul(u64::try_from(dim).ok()?)
        }).ok_or(Refusal::Extent)?;
        if words.checked_mul(4) != Some(self.raw.size())
            || words.checked_mul(8) != Some(self.encoded.size())
        {
            return Err(Refusal::Extent);
        }
        let encoded_bytes = usize::try_from(self.encoded.size()).map_err(|_| Refusal::Extent)?;
        if encoded_bytes == 0 || encoded_bytes > SLAB_BYTES * MAX_SLABS {
            return Err(Refusal::Extent);
        }
        let raw_bytes = encoded_bytes / 2;
        if self.encoded.digest() != self.encoded_digest {
            return Err(Refusal::Content);
        }
        let census_cover = self.root.charge_external(size_of::<Census>())
            .map_err(|_| Refusal::Budget)?;
        let mut authorize = authorization(&cancelled, attempt);
        let (encoded_identity, census) = self.with_slab(authority, work(raw_bytes, encoded_bytes), &cancelled, |slab| {
            let (raw_identity, encoded_identity) =
                observe_pair(&self.raw, &self.encoded, &mut authorize)?;
            let mut raw_hash = Sha256::new();
            let mut encoded_hash = Sha256::new();
            let mut census = Census::default();
            for (offset, bytes) in geometry(encoded_bytes) {
                let raw = &mut slab[..bytes / 2];
                read_exact(&self.raw, offset / 2, raw, &mut authorize)?;
                if observe(&self.raw, &mut authorize)? != raw_identity {
                    return Err(Refusal::Binding);
                }
                raw_hash.update(&*raw);
                let mut converted = Sha256::new();
                for word in raw.chunks_exact(4) {
                    let value = encode_q18_typed(word.try_into().unwrap()).map_err(|_| Refusal::Content)?;
                    converted.update(value.to_le_bytes());
                }
                let encoded = &mut slab[..bytes];
                read_exact(&self.encoded, offset, encoded, &mut authorize)?;
                let slab_digest = digest(encoded);
                if observe(&self.encoded, &mut authorize)? != encoded_identity
                    || slab_digest != <[u8; 32]>::from(converted.finalize())
                {
                    return Err(Refusal::Content);
                }
                encoded_hash.update(encoded);
                census.entries[census.count] = Entry { offset, bytes, digest: slab_digest };
                census.count += 1;
            }
            if <[u8; 32]>::from(raw_hash.finalize()) != self.raw.digest()
                || <[u8; 32]>::from(encoded_hash.finalize()) != self.encoded_digest
            {
                return Err(Refusal::Content);
            }
            if cancelled() {
                return Err(Refusal::Cancelled);
            }
            Ok((encoded_identity, census))
        })?;
        Ok(Receipt { pair: self, encoded_identity, census, _census_cover: census_cover })
    }
}

impl<'a> Receipt<'a> {
    fn close_observed(
        self,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
    ) -> Result<ObservedEof<'a>, Refusal> {
        if !self.pair.tied_embedding {
            return Err(Refusal::Binding);
        }
        let file = &self.pair.encoded;
        let extent = file.size() as usize;
        let mut authorize = authorization(&cancelled, attempt);
        self.pair.with_slab(authority, encoded_pass_work(extent, true), &cancelled, |slab| {
            let entries = self.census.ordered(extent)?;
            self.check_identity(&mut authorize)?;
            let mut hash = Sha256::new();
            for entry in entries {
                hash.update(self.read_verified(entry, slab, &mut authorize)?);
            }
            self.check_identity(&mut authorize)?;
            if <[u8; 32]>::from(hash.finalize()) != self.pair.encoded_digest {
                return Err(Refusal::Content);
            }
            check_cancelled(&cancelled)
        })?;
        Ok(ObservedEof { receipt: self, next: Edge::Lookup })
    }

    fn check_identity(
        &self,
        authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        if observe(&self.pair.encoded, authorize)? != self.encoded_identity {
            return Err(Refusal::Binding);
        }
        Ok(())
    }

    fn read_verified<'buf>(
        &self,
        entry: &Entry,
        slab: &'buf mut [u8],
        authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
    ) -> Result<&'buf [u8], Refusal> {
        let bytes = &mut slab[..entry.bytes];
        read_exact(&self.pair.encoded, entry.offset, bytes, authorize)?;
        if digest(bytes) != entry.digest {
            return Err(Refusal::Content);
        }
        Ok(bytes)
    }

    fn lend_pass(
        &self,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
        mut use_bytes: impl FnMut(usize, &[u8]) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let extent = self.pair.encoded.size() as usize;
        let mut authorize = authorization(&cancelled, attempt);
        self.pair.with_slab(authority, work(0, extent), &cancelled, |slab| {
            for entry in self.census.ordered(extent)? {
                self.check_identity(&mut authorize)?;
                let bytes = self.read_verified(entry, slab, &mut authorize)?;
                self.check_identity(&mut authorize)?;
                check_cancelled(&cancelled)?;
                use_bytes(entry.offset, bytes)?;
            }
            check_cancelled(&cancelled)
        })
    }
}

impl ObservedEof<'_> {
    fn tied_use(
        slot: &mut Option<Self>,
        edge: Edge,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
        use_bytes: impl FnMut(usize, &[u8]) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let mut owner = slot.take().ok_or(Refusal::Retired)?;
        if owner.next != edge {
            return Err(Refusal::Binding);
        }
        owner.receipt.lend_pass(authority, cancelled, attempt, use_bytes)?;
        if edge == Edge::Lookup {
            owner.next = Edge::Readout;
            *slot = Some(owner);
        }
        Ok(())
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn authorization<'a>(
    cancelled: &'a impl Fn() -> bool,
    mut attempt: impl FnMut(IoAttempt) + 'a,
) -> impl FnMut(IoAttempt) -> Result<(), Refusal> + 'a {
    move |proposal| {
        check_cancelled(cancelled)?;
        attempt(proposal);
        check_cancelled(cancelled)
    }
}

fn check_cancelled(cancelled: &impl Fn() -> bool) -> Result<(), Refusal> {
    if cancelled() { Err(Refusal::Cancelled) } else { Ok(()) }
}

fn observe_pair(
    raw: &PublicByteFile,
    encoded: &PublicByteFile,
    authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
) -> Result<(Identity, Identity), Refusal> {
    let raw = observe(raw, authorize)?;
    let encoded = observe(encoded, authorize)?;
    if raw == encoded {
        return Err(Refusal::Binding);
    }
    Ok((raw, encoded))
}

fn observe(
    file: &PublicByteFile,
    authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
) -> Result<Identity, Refusal> {
    let observed = file.observe_authorized_for_tests(authorize).map_err(io_refusal)?;
    if observed.mode & libc::S_IFMT as u32 != libc::S_IFREG as u32 || observed.length != file.size() {
        return Err(Refusal::Extent);
    }
    Ok(Identity(observed.device, observed.inode))
}

fn read_exact(
    file: &PublicByteFile,
    offset: usize,
    bytes: &mut [u8],
    authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
) -> Result<(), Refusal> {
    let mut attempted = false;
    file.read_authorized(offset as u64, bytes, &mut |proposal| {
        // A positive short result must never buy a second attempt.
        if std::mem::replace(&mut attempted, true) {
            return Err(Refusal::Io);
        }
        authorize(proposal)
    }).map_err(io_refusal)
}

fn io_refusal(error: pllm_core::public_file::FacadeError<Refusal>) -> Refusal {
    match error {
        pllm_core::public_file::FacadeError::Authorization(refusal) => refusal,
        _ => Refusal::Io,
    }
}

#[path = "compact_publisher_authenticated_read_tests.rs"]
mod tests;
