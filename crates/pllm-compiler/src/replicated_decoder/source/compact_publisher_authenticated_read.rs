//! Generated-only one-tensor/one-slab observed-byte prototype.
//! No backing immutability, final EOF authority or installed route.
use super::*;
use crate::original_source::OriginalSourcePlan;
use pllm_core::public_file::IoAttempt;
use pllm_garble::shared_allocation::OwnedExternalCharge;
use sha2::Digest as _;

const SLAB_BYTES: usize = 128 << 10;

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Binding,
    Budget,
    Extent,
    Io,
    Content,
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
    directory: &'a dyn pllm_core::public_file::SnapshotDirectory,
    scope: Scope<'a>,
}

impl Authority<'_> {
    fn matches(&self, other: &Authority<'_>) -> bool {
        std::ptr::eq(self.original, other.original)
            && std::ptr::eq(self.controller, other.controller)
            && std::ptr::eq(self.sponsor, other.sponsor)
            && std::ptr::addr_eq(self.directory, other.directory)
            && self.scope == other.scope
    }
}

struct Pair<'a> {
    raw: PublicByteFile,
    encoded: PublicByteFile,
    root: &'a OwnedBudget,
    authority: Authority<'a>,
    encoded_digest: [u8; 32],
}

// Files are held until the receipt is spent or discarded. A receipt cannot
// clone or lend a file. No state survives a terminal check or unwind.
struct Receipt<'a> {
    pair: Pair<'a>,
    encoded_identity: Identity,
    slab_digest: [u8; 32],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity(u64, u64);

// Fixture-only logical allowance, not a quote: six or three one-attempt
// observations/reads; full scratch initialization/wipe; byte input, SHA and
// Q18 processing; digest comparisons and fixed loan/retirement allowance.
fn work(raw: usize, encoded: usize) -> u64 {
    let attempts = if raw == 0 { 3 } else { 6 };
    4096 * (attempts + 1) + (2 * SLAB_BYTES + 3 * raw + 2 * encoded + 4 * 32) as u64
}

impl<'a> Pair<'a> {
    fn with_slab<T>(
        &self,
        authority: Authority<'_>,
        raw: usize,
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
        let encoded = usize::try_from(self.encoded.size()).map_err(|_| Refusal::Extent)?;
        if encoded == 0 || encoded > SLAB_BYTES {
            return Err(Refusal::Extent);
        }
        let _scratch_cover = self.root.charge_external(SLAB_BYTES + size_of::<Vec<u8>>())
            .map_err(|_| Refusal::Budget)?;
        authority.original.prepay_primitive_work(authority.controller, work(raw, encoded))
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
        let raw_bytes = self.raw.size() as usize;
        let encoded_bytes = self.encoded.size() as usize;
        let mut authorize = authorization(&cancelled, attempt);
        let (encoded_identity, slab_digest) = self.with_slab(authority, raw_bytes, &cancelled, |slab| {
            let (raw_identity, encoded_identity) =
                observe_pair(&self.raw, &self.encoded, &mut authorize)?;
            let raw = &mut slab[..raw_bytes];
            read_exact(&self.raw, raw, &mut authorize)?;
            if observe(&self.raw, &mut authorize)? != raw_identity || digest(raw) != self.raw.digest() {
                return Err(Refusal::Content);
            }
            let mut converted = Sha256::new();
            for word in raw.chunks_exact(4) {
                let value = encode_q18_typed(word.try_into().unwrap()).map_err(|_| Refusal::Content)?;
                converted.update(value.to_le_bytes());
            }
            let encoded = &mut slab[..encoded_bytes];
            read_exact(&self.encoded, encoded, &mut authorize)?;
            let slab_digest = digest(encoded);
            if observe(&self.encoded, &mut authorize)? != encoded_identity
                || slab_digest != self.encoded_digest
                || slab_digest != <[u8; 32]>::from(converted.finalize())
            {
                return Err(Refusal::Content);
            }
            if cancelled() {
                return Err(Refusal::Cancelled);
            }
            Ok((encoded_identity, slab_digest))
        })?;
        Ok(Receipt { pair: self, encoded_identity, slab_digest })
    }
}

impl Receipt<'_> {
    fn consume(
        slot: &mut Option<Self>,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
        use_bytes: impl FnOnce(&[u8]),
    ) -> Result<(), Refusal> {
        let receipt = slot.take().ok_or(Refusal::Retired)?;
        let file = &receipt.pair.encoded;
        let mut authorize = authorization(&cancelled, attempt);
        receipt.pair.with_slab(authority, 0, &cancelled, |slab| {
            let bytes = &mut slab[..file.size() as usize];
            if observe(file, &mut authorize)? != receipt.encoded_identity {
                return Err(Refusal::Binding);
            }
            read_exact(file, bytes, &mut authorize)?;
            if observe(file, &mut authorize)? != receipt.encoded_identity
                || digest(bytes) != receipt.slab_digest
            {
                return Err(Refusal::Content);
            }
            if cancelled() {
                return Err(Refusal::Cancelled);
            }
            use_bytes(bytes);
            Ok(())
        })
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
        if cancelled() {
            return Err(Refusal::Cancelled);
        }
        attempt(proposal);
        Ok(())
    }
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
    bytes: &mut [u8],
    authorize: &mut impl FnMut(IoAttempt) -> Result<(), Refusal>,
) -> Result<(), Refusal> {
    let mut attempted = false;
    file.read_authorized(0, bytes, &mut |proposal| {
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
