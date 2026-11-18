//! Unmounted local trusted-dealer raw-ring fixture. Not Q18 truncation or transport.
//! Integration must add getrandom =0.3.3 (default features) and call register.
use crate::invalid;
use pllm_core::puma::{
    multiply::{InputBounds, Interval, PartyRuntime, Plan, SetupParty, RAW_PRODUCT_PROFILE},
    prss::PrssLimits,
    Context, Error, Limits, Message, MessagePhase, Party, ReplicatedShare,
};
use pyo3::{prelude::*, types::{PyAny, PyBytes, PyInt}};
use serde_json::{json, Value};
use std::{mem::size_of, sync::OnceLock, time::Instant};
use zeroize::{Zeroize, Zeroizing};

const X: [i64; 4] = [0, 1, -1, 7];
const Y: [i64; 4] = [9, -3, -5, 11];
const ROLES: [Party; 3] = [Party::P0, Party::P1, Party::P2];
const METADATA_BOUND: usize = 16 * 1024;
// Fixed-size wrapper-owned storage only, not a process/stack/RSS bound. The
// variable-size core payloads and JSON/Python objects are accounted separately.
const WRAPPER_FIXED_STORAGE_ESTIMATE: usize = size_of::<Guard>() + size_of::<Dealer>()
    + 64 + 32 + 32 + size_of::<[InputBounds; 4]>() + size_of::<[Plan; 3]>()
    + size_of::<[usize; 9]>() + size_of::<[u64; 6]>();

fn limits(n: usize) -> Result<(Limits, PrssLimits), Error> {
    if !(1..=4).contains(&n) { return Err(Error::Bounds); }
    let core = Limits::new(n, 1, 4096 + 128 * n)?;
    Ok((core, PrssLimits::new(core, 2 * (n as u64).div_ceil(2))?))
}

fn fresh_context() -> Result<Context, Error> {
    let mut session = Zeroizing::new([0_u8; 32]);
    getrandom::fill(&mut *session).map_err(|_| Error::Entropy)?;
    // No retry or fixed fallback. Context also rejects this all-zero session.
    Context::new(*session, [0x71; 32], 0)
}

/// Covers partially constructed setup and every runtime, including early errors.
struct Guard {
    setup: [Option<SetupParty>; 3],
    runtime: [Option<PartyRuntime>; 3],
    inputs: [[Option<ReplicatedShare>; 2]; 3],
    outgoing: [Option<Message>; 3],
    outputs: [Option<ReplicatedShare>; 3],
}

impl Guard {
    fn new() -> Self {
        Self {
            setup: std::array::from_fn(|_| None),
            runtime: std::array::from_fn(|_| None),
            inputs: std::array::from_fn(|_| [None, None]),
            outgoing: std::array::from_fn(|_| None),
            outputs: std::array::from_fn(|_| None),
        }
    }

    fn public_setup(&mut self, context: Context, prss: PrssLimits) -> Result<(), Error> {
        for (i, party) in ROLES.into_iter().enumerate() {
            self.setup[i] = Some(SetupParty::new(context, party, prss)?);
        }
        // All three must offer before any receive_public (core phase contract).
        let public = [
            self.setup[0].as_mut().ok_or(Error::Phase)?.contribution()?,
            self.setup[1].as_mut().ok_or(Error::Phase)?.contribution()?,
            self.setup[2].as_mut().ok_or(Error::Phase)?.contribution()?,
        ];
        for (i, owner) in self.setup.iter_mut().enumerate() {
            for (j, contribution) in public.iter().enumerate() {
                if i != j {
                    owner.as_mut().ok_or(Error::Phase)?.receive_public(*contribution)?;
                }
            }
        }
        Ok(())
    }

    fn exchange_keys(&mut self) -> Result<(), Error> {
        let mut seeds = [
            Some(self.setup[0].as_mut().ok_or(Error::Phase)?.share_seed()?),
            Some(self.setup[1].as_mut().ok_or(Error::Phase)?.share_seed()?),
            Some(self.setup[2].as_mut().ok_or(Error::Phase)?.share_seed()?),
        ];
        // Move seed i to previous; receiver i expects next, never clone keys.
        for i in 0..3 {
            self.setup[i].as_mut().ok_or(Error::Phase)?
                .receive_seed(seeds[(i + 1) % 3].take().ok_or(Error::Phase)?)?;
        }
        for i in 0..3 {
            self.runtime[i] = Some(self.setup[i].as_mut().ok_or(Error::Phase)?.finish()?);
        }
        Ok(())
    }

    fn owner(&mut self, i: usize) -> Result<&mut PartyRuntime, Error> {
        self.runtime[i].as_mut().ok_or(Error::Phase)
    }

    fn plan_all(&mut self, bounds: &[InputBounds]) -> Result<[Plan; 3], Error> {
        Ok([
            self.owner(0)?.plan_ring_product(bounds)?,
            self.owner(1)?.plan_ring_product(bounds)?,
            self.owner(2)?.plan_ring_product(bounds)?,
        ])
    }

    fn share(&mut self, plans: [Plan; 3], dealer: &Dealer, n: usize, core: Limits) -> Result<(), Error> {
        for i in 0..3 {
            for operand in 0..2 {
                let parts = &dealer.parts[operand];
                self.inputs[i][operand] = Some(plans[i].share(
                    ROLES[i], &parts[i][..n], &parts[(i + 1) % 3][..n], core,
                )?);
            }
        }
        Ok(())
    }

    fn begin_all(&mut self) -> Result<(), Error> {
        for i in 0..3 {
            let left = self.inputs[i][0].take().ok_or(Error::Phase)?;
            let right = self.inputs[i][1].take().ok_or(Error::Phase)?;
            // Core burns ordinal and pair cursor before expansion/allocation.
            self.outgoing[i] = Some(self.owner(i)?.begin(left, right)?);
        }
        Ok(())
    }

    fn rotate_all(&mut self) -> Result<(), Error> {
        for i in 0..3 {
            let next = self.outgoing[(i + 1) % 3].take().ok_or(Error::Phase)?;
            let returned = self.owner(i)?.rotate(next)?;
            if returned.iter().any(Option::is_some) { return Err(Error::Phase); }
        }
        for i in 0..3 { self.outputs[i] = Some(self.owner(i)?.take_output()?); }
        Ok(())
    }

    fn cancel_all(&mut self) {
        for owner in self.setup.iter_mut().flatten() { owner.cancel(); }
        for owner in self.runtime.iter_mut().flatten() { owner.cancel(); }
        // Exported frames/outputs retain actual ledger charges until dropped.
        for row in &mut self.inputs { for item in row { drop(item.take()); } }
        for item in &mut self.outgoing { drop(item.take()); }
        for item in &mut self.outputs { drop(item.take()); }
    }
}

impl Drop for Guard { fn drop(&mut self) { self.cancel_all(); } }

/// Trusted local fixture dealer, outside party runtimes. Never exported.
struct Dealer { parts: Zeroizing<[[[u64; 4]; 3]; 2]> }

impl Dealer {
    fn draw(n: usize) -> Result<Self, Error> {
        let mut result = Self { parts: Zeroizing::new([[[0; 4]; 3]; 2]) };
        let mut bytes = Zeroizing::new([0_u8; 64]);
        for (operand, fixture) in [X, Y].iter().enumerate() {
            // Two independent uniform additive components per operand/lane.
            getrandom::fill(&mut bytes[..16 * n]).map_err(|_| Error::Entropy)?;
            for lane in 0..n {
                for component in 0..2 {
                    let start = 8 * (component * n + lane);
                    let mut word = Zeroizing::new([0_u8; 8]);
                    word.copy_from_slice(&bytes[start..start + 8]);
                    result.parts[operand][component][lane] = u64::from_le_bytes(*word);
                }
                result.parts[operand][2][lane] = (fixture[lane] as u64)
                    .wrapping_sub(result.parts[operand][0][lane])
                    .wrapping_sub(result.parts[operand][1][lane]);
            }
            bytes.zeroize();
        }
        Ok(result)
    }
}

fn bounds() -> Result<[InputBounds; 4], Error> {
    let mut result = [InputBounds { left: Interval::new(0, 0)?, right: Interval::new(0, 0)? }; 4];
    for i in 0..4 {
        result[i] = InputBounds { left: Interval::new(X[i], X[i])?, right: Interval::new(Y[i], Y[i])? };
    }
    Ok(result)
}

fn reconstruct(guard: &Guard, n: usize) -> Result<Zeroizing<[u8; 32]>, Error> {
    let mut output = Zeroizing::new([0_u8; 32]);
    for lane in 0..n {
        let mut word = Zeroizing::new(0_u64);
        for share in &guard.outputs {
            // Exactly one additive component per role. Both would double count.
            *word = word.wrapping_add(share.as_ref().ok_or(Error::Phase)?.first()[lane]);
        }
        let mut encoded = Zeroizing::new(word.to_le_bytes());
        output[8 * lane..8 * lane + 8].copy_from_slice(&*encoded);
        encoded.zeroize();
    }
    Ok(output)
}

fn implementation_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        // Hash each static source separately; do not copy full source trees.
        let mut hashes = String::new();
        for source in [
            include_bytes!("puma_primitives.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/mod.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/multiply.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/prss.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/payload.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/protocol.rs").as_slice(),
            include_bytes!("../../pllm-core/src/puma/work.rs").as_slice(),
            include_bytes!("../../../Cargo.lock").as_slice(),
        ] {
            hashes.push_str(&pllm_types::digest_bytes("pllm.puma.primitive.source.v1", source).to_string());
            hashes.push('\n');
        }
        pllm_types::digest_bytes("pllm.puma.primitive.implementation.v1", hashes.as_bytes()).to_string()
    })
}

fn execute_fixture(n: usize) -> Result<(Zeroizing<[u8; 32]>, Value), Error> {
    // Fixed public wrapper bound and per-role admission precede variable growth.
    let (core, prss) = limits(n)?;
    let wrapper_estimate = WRAPPER_FIXED_STORAGE_ESTIMATE;
    let whole = Instant::now();
    let start = Instant::now();
    let context = fresh_context()?;
    let mut guard = Guard::new();
    guard.public_setup(context, prss)?;
    let setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    guard.exchange_keys()?;
    let keys = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let plans = guard.plan_all(&bounds()?[..n])?;
    let plan = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut dealer = Dealer::draw(n)?;
    guard.share(plans, &dealer, n, core)?;
    dealer.parts.zeroize(); // Plan.share COPIES: erase dealer originals now.
    drop(dealer);
    let sharing = start.elapsed().as_secs_f64();
    let start = Instant::now();
    guard.begin_all()?;
    let mut payload_bytes = [0_usize; 3];
    for i in 0..3 {
        let message = guard.outgoing[i].as_ref().ok_or(Error::Phase)?;
        let header = message.header();
        if header.from != ROLES[i] || header.to != ROLES[(i + 2) % 3]
            || header.phase != MessagePhase::Multiply || message.words().len() != n {
            return Err(Error::Phase);
        }
        payload_bytes[i] = 8 * message.words().len();
    }
    guard.rotate_all()?;
    let online = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let output = reconstruct(&guard, n)?;
    let reconstruction = start.elapsed().as_secs_f64();
    // Sample while output reservations are still live, before any owner drop.
    let mut peaks = [0_usize; 3];
    let mut live = [0_usize; 3];
    let mut aes = [0_u64; 3];
    let mut pair = [0_u64; 3];
    for i in 0..3 {
        let owner = guard.owner(i)?;
        peaks[i] = owner.payload_usage().peak_bytes();
        live[i] = owner.payload_usage().live_bytes();
        aes[i] = owner.cursors().aes_work;
        pair[i] = owner.cursors().pair_blocks;
    }
    let start = Instant::now();
    guard.cancel_all();
    drop(guard);
    let cleanup = start.elapsed().as_secs_f64();
    let execution = whole.elapsed().as_secs_f64();
    let metadata = json!({
        "profile": RAW_PRODUCT_PROFILE, "primitive": "ring_product", "lanes": n,
        "native_version": env!("CARGO_PKG_VERSION"),
        "native_implementation_digest": implementation_digest(),
        "role_names": ["P0", "P1", "P2"],
        "payload_directions": ["P0→P2", "P1→P0", "P2→P1"],
        "typed_message_payload_bytes_by_direction": payload_bytes,
        "typed_message_payload_bytes_total": payload_bytes.iter().sum::<usize>(),
        "actual_transport_frames": 0, "full_wire_bytes": null,
        "aes_blocks_per_role": aes, "pair_blocks_per_role": pair,
        "core_ledger_peak_payload_bytes_per_role": peaks,
        "sum_role_core_ledger_peaks_bytes": peaks.iter().sum::<usize>(),
        "core_ledger_live_output_payload_bytes_per_role": live,
        "core_admission_bytes_per_role": ([4096+128*n; 3]),
        // Logical resident key fields: private, own, next, each 16 bytes.
        // Excludes public seed, transient seed messages, expanded AES schedules.
        "raw_resident_secret_key_payload_bytes_per_role": ([48; 3]),
        "wrapper_fixed_storage_estimate_bytes": wrapper_estimate,
        "native_output_buffer_bytes": 32, "accepted_output_bytes": 8*n,
        "native_python_output_copy_overlap_estimate_bytes": 32+8*n,
        "metadata_storage_estimate_bytes": METADATA_BOUND,
        "phase_wall_seconds": {
            "setup": setup, "prss_key_exchange": keys, "plan": plan,
            "input_sharing": sharing, "online_begin_rotate": online,
            "local_reconstruction": reconstruction, "cleanup": cleanup,
        },
        "fixture_execution_wall_seconds": execution,
        "whole_call_process_cpu_seconds": null,
        "scope": "local three-role trusted-dealer raw-ring core-resource fixture; no authenticated transport",
        "memory_scope": "per-role ledger peaks and their sum, not simultaneous/process/RSS peak; wrapper, output overlap and metadata estimated separately",
    });
    Ok((output, metadata))
}

#[pyfunction]
fn puma_ring_product_benchmark<'py>(
    py: Python<'py>, lanes: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    // Exact Python int only, before numeric conversion, entropy or heap growth.
    if !lanes.is_exact_instance_of::<PyInt>() || lanes.lt(1)? || lanes.gt(4)? {
        return Err(invalid("PUMA lanes must be an exact integer in [1, 4]".into()));
    }
    let n = lanes.extract::<usize>()
        .ok().filter(|n| (1..=4).contains(n))
        .ok_or_else(|| invalid("PUMA lanes must be an exact integer in [1, 4]".into()))?;
    let (output, metadata) = py.detach(|| execute_fixture(n))
        .map_err(|_| invalid("PUMA raw-ring fixture rejected".into()))?;
    let encoded = metadata.to_string();
    if encoded.len() > METADATA_BOUND {
        return Err(invalid("PUMA metadata bound exceeded".into()));
    }
    py.check_signals()?;
    Ok((PyBytes::new(py, &output[..8*n]), encoded))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(puma_ring_product_benchmark, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pllm_core::puma::{multiply::Status, prss::{SeedMessage, SetupStatus}};

    fn owners(n: usize) -> Guard {
        let mut guard = Guard::new();
        guard.public_setup(fresh_context().unwrap(), limits(n).unwrap().1).unwrap();
        guard.exchange_keys().unwrap();
        guard
    }

    #[test]
    fn prefixes_use_first_components_only() {
        let expected = [0_u64, u64::MAX-2, 5, 77];
        for n in 1..=4 {
            let (output, metadata) = execute_fixture(n).unwrap();
            for (i, raw) in output[..8*n].chunks_exact(8).enumerate() {
                assert_eq!(u64::from_le_bytes(raw.try_into().unwrap()), expected[i]);
            }
            assert_eq!(metadata["typed_message_payload_bytes_total"], 24*n);
        }
    }

    #[test]
    fn invalid_limits_reject_without_setup() {
        for n in [0, 5, usize::MAX] { assert!(limits(n).is_err()); }
    }

    #[test]
    fn raw_signed_i64_admission_is_not_quarter_gap() {
        let mut guard = owners(1);
        let bound = InputBounds { left: Interval::new(i64::MAX, i64::MAX).unwrap(),
            right: Interval::new(1, 1).unwrap() };
        assert!(guard.plan_all(&[bound]).is_ok());
        let mut guard = owners(1);
        let bound = InputBounds { right: Interval::new(2, 2).unwrap(), ..bound };
        assert!(guard.plan_all(&[bound]).is_err());
    }

    #[test]
    fn partial_setup_guard_cancels_existing_owner() {
        let mut guard = Guard::new();
        guard.setup[0] = Some(SetupParty::new(fresh_context().unwrap(), Party::P0,
            limits(1).unwrap().1).unwrap());
        guard.cancel_all();
        assert_eq!(guard.setup[0].as_ref().unwrap().status(), SetupStatus::Retired);
        assert!(guard.setup[1].is_none());
    }

    #[test]
    fn missing_peer_cannot_finish_and_all_setups_cancel() {
        let mut guard = Guard::new();
        guard.public_setup(fresh_context().unwrap(), limits(1).unwrap().1).unwrap();
        assert!(guard.setup[0].as_mut().unwrap().finish().is_err());
        guard.cancel_all();
        assert!(guard.setup.iter().flatten().all(|p| p.status() == SetupStatus::Retired));
    }

    #[test]
    fn wrong_seed_direction_retires_without_key_export() {
        let mut guard = Guard::new();
        guard.public_setup(fresh_context().unwrap(), limits(1).unwrap().1).unwrap();
        let mut seeds: [Option<SeedMessage>; 3] = std::array::from_fn(|i|
            Some(guard.setup[i].as_mut().unwrap().share_seed().unwrap()));
        assert!(guard.setup[0].as_mut().unwrap().receive_seed(seeds[2].take().unwrap()).is_err());
        drop(seeds);
        guard.cancel_all();
        assert!(guard.setup.iter().flatten().all(|p| p.status() == SetupStatus::Retired));
    }

    #[test]
    fn dealer_originals_wipe_after_copy() {
        let mut guard = owners(4);
        let plans = guard.plan_all(&bounds().unwrap()).unwrap();
        let mut dealer = Dealer::draw(4).unwrap();
        guard.share(plans, &dealer, 4, limits(4).unwrap().0).unwrap();
        dealer.parts.zeroize();
        assert!(dealer.parts.iter().flatten().flatten().all(|v| *v == 0));
        guard.begin_all().unwrap();
        guard.rotate_all().unwrap();
        assert_eq!(&reconstruct(&guard, 4).unwrap()[24..32], &77_u64.to_le_bytes());
    }

    #[test]
    fn cancellation_preserves_burned_cursors_releases_exported_charges() {
        let mut guard = owners(4);
        let plans = guard.plan_all(&bounds().unwrap()).unwrap();
        let dealer = Dealer::draw(4).unwrap();
        guard.share(plans, &dealer, 4, limits(4).unwrap().0).unwrap();
        drop(dealer);
        guard.begin_all().unwrap();
        let before = guard.owner(0).unwrap().cursors();
        assert_eq!(before.pair_blocks, 2);
        assert_eq!(before.aes_work, 4);
        assert!(guard.owner(0).unwrap().payload_usage().live_bytes() > 0);
        guard.cancel_all();
        for owner in guard.runtime.iter().flatten() {
            assert_eq!(owner.status(), Status::Retired);
            assert_eq!(owner.cursors(), before);
            assert_eq!(owner.payload_usage().live_bytes(), 0);
        }
    }

    #[test]
    fn consuming_error_cancels_all_constructed_roles() {
        let mut guard = owners(1);
        let plans = guard.plan_all(&bounds().unwrap()[..1]).unwrap();
        let dealer = Dealer::draw(1).unwrap();
        guard.share(plans, &dealer, 1, limits(1).unwrap().0).unwrap();
        drop(dealer);
        guard.begin_all().unwrap();
        // Real read-only core ledgers, not cloned secret owners or fake probes.
        let usage = guard.runtime.each_ref().map(|p| p.as_ref().unwrap().payload_usage());
        let wrong = guard.outgoing[2].take().unwrap();
        assert!(guard.owner(0).unwrap().rotate(wrong).is_err());
        drop(guard); // Error-return path uses precisely this automatic cleanup.
        assert!(usage.iter().all(|ledger| ledger.live_bytes() == 0));
    }

    #[test]
    fn raw_rotation_has_no_truncation_and_retains_output_charges() {
        let mut guard = owners(4);
        let plans = guard.plan_all(&bounds().unwrap()).unwrap();
        let dealer = Dealer::draw(4).unwrap();
        guard.share(plans, &dealer, 4, limits(4).unwrap().0).unwrap();
        drop(dealer);
        guard.begin_all().unwrap();
        guard.rotate_all().unwrap();
        for owner in guard.runtime.iter().flatten() {
            assert!(owner.truncation_operation().is_none());
            assert_eq!(owner.cursors().public_blocks, 0);
            assert_eq!(owner.cursors().private_blocks, 0);
            assert_eq!(owner.cursors().aes_work, 4);
            assert!(owner.payload_usage().live_bytes() >= 64);
            assert!(owner.payload_usage().peak_bytes() <= 128*4);
        }
        // Even after take_output returns Ready, ordinal 0 stays consumed.
        assert!(guard.owner(0).unwrap().plan_ring_product(&bounds().unwrap()).is_err());
        guard.cancel_all();
        assert!(guard.runtime.iter().flatten().all(|p| p.payload_usage().live_bytes() == 0));
    }
}
