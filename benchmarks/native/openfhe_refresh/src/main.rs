use std::{
    collections::BTreeSet,
    env,
    io::{self, IsTerminal, Read, Write},
    process::ExitCode,
};

const SLOTS: usize = 8;
const Q_LIMBS: usize = 25;
const P_LIMBS: usize = 9;
const PRECISION_P_LIMBS: usize = 5;
const RING: u64 = 65536;
const SLOT_TOLERANCE: f64 = 1e-5;
const RESIDUAL_SLOTS: usize = 4096;
const RESIDUAL_PHASES: usize = 2;
const REFRESH_AUTOMORPHISMS: usize = 18;
const REFRESH_SMOKE_SLOTS: usize = 256;

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum UnaryMode {
    None,
    Refresh,
    Dense,
    ComposedAttention,
    Continuation,
    PostMlp42 = 6, // 5 used the unbound v1 wire protocol.
    IdentityFloor42 = 7,
}

unsafe extern "C" {
    fn pllm_openfhe_check_ingress(slots: *const f64, decoded: *mut f64, count: usize) -> i32;
    fn pllm_openfhe_inspect_refresh_profile(limbs: *mut u64, words: usize, precision: bool) -> u32;
    fn pllm_openfhe_inspect_continuation_profile(
        limbs: *mut u64,
        words: usize,
        extra_tower: bool,
    ) -> u32;
    fn pllm_openfhe_inspect_refresh_plan(indices: *mut u32, count: usize, precision: bool) -> i32;
    fn pllm_openfhe_check_refresh_public_setup(precision: bool) -> i32;
    fn pllm_openfhe_stream_refresh_keys(
        expected_automorphisms: usize,
        discard: bool,
        precision: bool,
    ) -> i32;
    fn pllm_openfhe_check_refresh_key_import(expected_automorphisms: usize, precision: bool)
        -> i32;
    fn pllm_openfhe_check_refresh_smoke(
        slots: *const f64,
        decoded: *mut f64,
        count: usize,
        precision: bool,
    ) -> u32;
    fn pllm_openfhe_check_residual(
        inputs: *const f64,
        input_words: usize,
        output: *mut f64,
        output_words: usize,
    ) -> i32;
    fn pllm_openfhe_refresh_client(
        inputs: *const f64,
        input_words: usize,
        output: *mut f64,
        output_words: usize,
        send: i32,
        receive: i32,
        reduced: bool,
        projection_rotation: i32,
        packed_inputs: bool,
        resident_kv: bool,
        phases: usize,
        heads: u32,
        groups: u32,
        evaluator_centered: bool,
        unary: u8,
    ) -> i32;
    fn pllm_openfhe_refresh_evaluator(
        reduced: bool,
        projection_rotation: i32,
        plan_fd: i32,
        resident_kv: bool,
        phases: usize,
        heads: u32,
        groups: u32,
        evaluator_centered: bool,
        unary: u8,
        evaluator_threads: u8,
    ) -> i32;
    fn pllm_openfhe_rms_stage_client(
        inputs: *const f64,
        input_words: usize,
        output: *mut f64,
        output_words: usize,
        send: i32,
        receive: i32,
        phase: u8,
        record: u8,
        arm: u8,
    ) -> i32;
    fn pllm_openfhe_rms_stage_evaluator(
        plan_fd: i32,
        scratch_fd: i32,
        phase: u8,
        record: u8,
        arm: u8,
    ) -> i32;
    fn pllm_openfhe_composed_gain_client(
        inputs: *const f64,
        input_words: usize,
        output: *mut f64,
        output_words: usize,
        send: i32,
        receive: i32,
        arm: u8,
    ) -> i32;
    fn pllm_openfhe_composed_gain_evaluator(plan_fd: i32, scratch_fd: i32, arm: u8) -> i32;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pllm_openfhe_probe_generated_q54_client(
        send: i32,
        receive: i32,
        fresh_tail: bool,
        diagnostics: bool,
        balanced_mlp: bool,
        rotation_parity: bool,
        fourfold: bool,
        early_value: bool,
    ) -> i32;
    fn pllm_openfhe_probe_generated_q54_evaluator(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
        fresh_tail: bool,
        diagnostics: bool,
        balanced_mlp: bool,
        rotation_parity: bool,
        fourfold: bool,
        early_value: bool,
    ) -> i32;
}

#[cfg(all(target_os = "macos", feature = "generated-q54-delayed-attention"))]
unsafe extern "C" {
    // Separate symbols prevent older archives from silently using the legacy ABI.
    fn pllm_openfhe_probe_generated_q54_delayed_attention_client(send: i32, receive: i32) -> i32;
    fn pllm_openfhe_probe_generated_q54_delayed_attention_evaluator(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
    ) -> i32;
}

#[cfg(all(target_os = "macos", feature = "trained-q54-k4-pre64"))]
extern "C" {
    fn pllm_openfhe_probe_trained_q54_k4_pre64_client(send: i32, receive: i32, launch: i32) -> i32;
    fn pllm_openfhe_probe_trained_q54_k4_pre64_evaluator(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
        launch: i32,
    ) -> i32;
}

#[cfg(all(target_os = "macos", feature = "generated-q54-k4-pre64"))]
unsafe extern "C" {
    fn pllm_openfhe_probe_generated_q54_k4_compact48_client(send: i32, receive: i32) -> i32;
    fn pllm_openfhe_probe_generated_q54_k4_compact48_evaluator(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
    ) -> i32;
    fn pllm_openfhe_probe_generated_q54_k4_pre64_client(send: i32, receive: i32) -> i32;
    fn pllm_openfhe_probe_generated_q54_k4_pre64_evaluator(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
    ) -> i32;
    #[cfg(feature = "generated-q54-k4-openmp")]
    fn pllm_openfhe_probe_generated_q54_k4_pre64_evaluator_omp4(
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
    ) -> i32;
}

fn check_ingress() -> Result<(), &'static str> {
    let slots = [0.125, -0.25, 0.375, -0.5, 0.625, -0.75, 0.875, -1.0];
    let mut decoded = [f64::NAN; SLOTS];
    // The probe reads exactly eight input slots and writes at most eight outputs.
    let status =
        unsafe { pllm_openfhe_check_ingress(slots.as_ptr(), decoded.as_mut_ptr(), decoded.len()) };
    if status != 0 {
        return Err("OpenFHE evaluation-key ingress check failed");
    }
    let mut max_error = 0.0_f64;
    for (index, actual) in decoded.into_iter().enumerate() {
        let expected = slots[(index + 1) % SLOTS].powi(2);
        let error = (actual - expected).abs();
        if !error.is_finite() || error > SLOT_TOLERANCE {
            return Err("OpenFHE rotate/square output differs from the Rust oracle");
        }
        max_error = max_error.max(error);
    }
    println!(
        "ingress: {SLOTS} slots matched, max_error={max_error:.3e}, \
         exact_ciphertext_control=true, complex_conjugate_slots={SLOTS}, \
         one_key_at_a_time=true, malformed_records_rejected=3"
    );
    Ok(())
}

fn inspect_profile(precision: bool) -> Result<(), &'static str> {
    let p_limbs = if precision {
        PRECISION_P_LIMBS
    } else {
        P_LIMBS
    };
    let mut basis = vec![[0_u64; 2]; Q_LIMBS + p_limbs];
    // The probe writes one modulus/root pair per admitted limb.
    let qp_bits = unsafe {
        pllm_openfhe_inspect_refresh_profile(basis.as_mut_ptr().cast(), basis.len() * 2, precision)
    };
    print_public_basis(basis, RING, Q_LIMBS, qp_bits, 1747)
}

fn inspect_continuation_profile(extra_tower: bool) -> Result<(), &'static str> {
    let (q_limbs, scale_bits) = if extra_tower { (54, 42) } else { (53, 43) };
    let p_limbs = 20;
    let ring = 131072;
    let mut basis = vec![[0_u64; 2]; q_limbs + p_limbs];
    // C++ checks the fixed shape before writing one modulus/root pair per limb.
    let qp_bits = unsafe {
        pllm_openfhe_inspect_continuation_profile(
            basis.as_mut_ptr().cast(),
            basis.len() * 2,
            extra_tower,
        )
    };
    print_public_basis(basis, ring, q_limbs, qp_bits, 3523)?;
    let key_bytes = 2 * 2 * (q_limbs + p_limbs) as u64 * ring * size_of::<u64>() as u64;
    println!(
        "continuation: scale_bits={scale_bits}, hybrid_digits=2, \
         coefficient_bytes_per_key={key_bytes}, bootstrap_tables=false, keys_generated=false"
    );
    Ok(())
}

fn print_public_basis(
    basis: Vec<[u64; 2]>,
    ring: u64,
    q_limbs: usize,
    qp_bits: u32,
    limit_bits: u32,
) -> Result<(), &'static str> {
    if qp_bits == 0 || qp_bits > limit_bits {
        return Err("Qwen profile did not pass the 128-bit classical parameter check");
    }
    let p_limbs = basis.len() - q_limbs;
    let mut seen = BTreeSet::new();
    for &[modulus, root] in &basis {
        if modulus < 2 || modulus % (2 * ring) != 1 || !seen.insert(modulus) || root >= modulus {
            return Err("Qwen profile returned an invalid modulus or root");
        }
        let mut power = u128::from(root);
        for _ in 0..ring.ilog2() {
            power = (power * power) % u128::from(modulus);
        }
        if power != u128::from(modulus - 1) {
            return Err("Qwen profile root has the wrong cyclotomic order");
        }
    }
    println!("profile: ring={ring}, q={q_limbs}, p={p_limbs}, qp_bits={qp_bits}, limit_bits={limit_bits}");
    println!("basis,index,modulus,root");
    for (index, [modulus, root]) in basis.into_iter().enumerate() {
        let (basis, index) = if index < q_limbs {
            ("Q", index)
        } else {
            ("P", index - q_limbs)
        };
        println!("{basis},{index},{modulus},{root}");
    }
    Ok(())
}

fn inspect_refresh_plan(precision: bool) -> Result<(), &'static str> {
    let mut actual = [0; REFRESH_AUTOMORPHISMS];
    // The probe writes exactly the expected number of indices, or returns failure.
    let status =
        unsafe { pllm_openfhe_inspect_refresh_plan(actual.as_mut_ptr(), actual.len(), precision) };
    if status != 0 {
        return Err("could not read the OpenFHE public refresh key plan");
    }

    let cyclotomic_order = 2 * RING as u32;
    let transform = [1, 16, 256]
        .into_iter()
        .flat_map(|stride| (1..=4).map(move |j| j * stride));
    let folds_and_correction = [4096, 8192, 12288, 16384, 4097];
    let expected: BTreeSet<_> = transform
        .chain(folds_and_correction)
        .map(|step| (0..step).fold(1, |index, _| 5 * index % cyclotomic_order))
        .chain([cyclotomic_order - 1])
        .collect();
    if !actual.into_iter().eq(expected) {
        return Err("OpenFHE refresh key indices differ from the independent rotation schedule");
    }

    // Each HYBRID key has A/B and one polynomial per digit and QP limb.
    let (digits, p_limbs) = if precision {
        (5, PRECISION_P_LIMBS)
    } else {
        (2, P_LIMBS)
    };
    let limb_bytes = RING as usize * size_of::<u64>();
    let payload_per_key = 2 * digits * (Q_LIMBS + p_limbs) * limb_bytes;
    let total_key_payload = (actual.len() + 1) * payload_per_key;
    // Three collapsed four-layer transforms in each direction. Each stage
    // holds 31 diagonals on the stage's Q prefix and the full P basis.
    let transform_payload = 31 * (24 + 23 + 22 + 8 + 7 + 6 + 6 * p_limbs) * limb_bytes;
    // Four full roots/preconditioner arrays and two log-sized inverse arrays.
    let ntt_payload = (Q_LIMBS + p_limbs) * (4 * limb_bytes + 2 * RING.ilog2() as usize * 8);
    // Each sparse transform plaintext retains the concatenated complex slots.
    let complex_bytes = 2 * size_of::<f64>();
    let transform_slots_payload = 6 * 31 * (2 * RESIDUAL_SLOTS) * complex_bytes;
    // The ring's complex FFT cache retains rotation indices, primitive root
    // powers, and forward/inverse twiddles.
    let half_ring = RING as usize / 2;
    let fft_payload = half_ring * size_of::<u32>()
        + (2 * RING as usize + 1 + 2 * (half_ring - 1)) * complex_bytes;
    println!(
        "refresh-plan: automorphisms={}, relinearization=1, key_payload_bytes={}, \
         total_key_payload_bytes={total_key_payload}",
        actual.len(),
        payload_per_key,
    );
    println!(
        "evaluator_coefficients: transform_bytes={transform_payload}, ntt_bytes={ntt_payload}, \
         floor_bytes={}",
        total_key_payload + transform_payload + ntt_payload
    );
    println!(
        "public_setup_payload: retained_transform_slots_bytes={transform_slots_payload}, \
         fft_cache_bytes={fft_payload}, floor_bytes={}",
        transform_payload + ntt_payload + transform_slots_payload + fft_payload
    );
    println!("automorphism_indices={actual:?}");
    Ok(())
}

fn check_refresh_public_setup(precision: bool) -> Result<(), &'static str> {
    // The adapter builds only the pinned public context and bootstrap tables.
    if unsafe { pllm_openfhe_check_refresh_public_setup(precision) } != 0 {
        return Err("OpenFHE public refresh setup failed");
    }
    println!("refresh-public-setup: transforms_precomputed=true, evaluation_keys=0");
    Ok(())
}

fn stream_refresh_keys(discard: bool, precision: bool) -> Result<(), &'static str> {
    if !discard && io::stdout().is_terminal() {
        return Err("refresh keys require a binary output stream");
    }
    // The adapter generates and writes one serialized key at a time.
    if unsafe { pllm_openfhe_stream_refresh_keys(REFRESH_AUTOMORPHISMS, discard, precision) } != 0 {
        return Err("OpenFHE refresh key generation failed");
    }
    if discard {
        println!(
            "refresh-keygen-setup: automorphisms={REFRESH_AUTOMORPHISMS}, \
             relinearization=1, one_key_at_a_time=true, transforms_precomputed=false"
        );
    }
    Ok(())
}

fn check_refresh_key_import(precision: bool) -> Result<(), &'static str> {
    if io::stdin().is_terminal() {
        return Err("refresh key import requires a binary input stream");
    }
    // The adapter owns the bounded key stream and retains all keys and tables.
    if unsafe { pllm_openfhe_check_refresh_key_import(REFRESH_AUTOMORPHISMS, precision) } != 0 {
        return Err("OpenFHE refresh key import failed");
    }
    println!(
        "refresh-key-import-v1: automorphisms={REFRESH_AUTOMORPHISMS}, \
         relinearization=1, transforms_precomputed=true"
    );
    Ok(())
}

fn check_refresh_smoke(precision: bool) -> Result<(), &'static str> {
    let slots: [f64; REFRESH_SMOKE_SLOTS] = std::array::from_fn(|index| {
        if index < 224 {
            ((index % 33) as f64 - 16.0) / 128.0
        } else {
            0.0
        }
    });
    let mut decoded = [f64::NAN; REFRESH_SMOKE_SLOTS];
    // The probe reads the fixed synthetic slot vector and writes the complete terminal output.
    let towers = unsafe {
        pllm_openfhe_check_refresh_smoke(
            slots.as_ptr(),
            decoded.as_mut_ptr(),
            decoded.len(),
            precision,
        )
    };
    if towers == 0 {
        return Err("OpenFHE refresh arithmetic smoke failed");
    }
    let mut max_error = 0.0_f64;
    for (slot, actual) in slots.into_iter().zip(decoded) {
        let error = (actual - slot * slot).abs();
        if !error.is_finite() || error > 5e-5 {
            return Err("OpenFHE refresh/square output differs from the Rust oracle");
        }
        max_error = max_error.max(error);
    }
    println!(
        "refresh-smoke: {REFRESH_SMOKE_SLOTS} slots matched, max_error={max_error:.3e}, \
         entry_towers=2, terminal_towers={towers}, security_qualified=false"
    );
    Ok(())
}

fn read_residual_fixture(
    slots: usize,
    vectors: usize,
    max_abs: f64,
) -> Result<Vec<f64>, &'static str> {
    // Validate all vectors before creating the session.
    let mut bytes = vec![0_u8; vectors * slots * size_of::<f64>()];
    let mut input = io::stdin().lock();
    input
        .read_exact(&mut bytes)
        .map_err(|_| "short residual fixture")?;
    if input.read(&mut [0]).map_err(|_| "residual fixture I/O")? != 0 {
        return Err("trailing residual fixture bytes");
    }
    let slots: Vec<_> = bytes
        .chunks_exact(size_of::<f64>())
        .map(|word| f64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    if slots
        .iter()
        .any(|&slot| !(-max_abs..=max_abs).contains(&slot))
    {
        return Err("residual fixture slot is outside the admitted range");
    }
    Ok(slots)
}

fn check_residual() -> Result<(), &'static str> {
    let slots = read_residual_fixture(RESIDUAL_SLOTS, 2 * RESIDUAL_PHASES, 1.0)?;
    let mut output = vec![f64::NAN; RESIDUAL_PHASES * RESIDUAL_SLOTS];
    // Input and output are distinct buffers with the lengths passed below.
    let status = unsafe {
        pllm_openfhe_check_residual(
            slots.as_ptr(),
            slots.len(),
            output.as_mut_ptr(),
            output.len(),
        )
    };
    if status != 0 || output.iter().any(|slot| !slot.is_finite()) {
        return Err("OpenFHE residual conformance failed");
    }
    write_residual_output(output)
}

fn run_refresh_client(
    send: i32,
    receive: i32,
    reduced: bool,
    projection_rotation: i32,
    packed_inputs: bool,
    resident_kv: bool,
    phases: usize,
    block: (u32, u32, bool),
    unary: UnaryMode,
) -> Result<(), &'static str> {
    let slots = if reduced {
        REFRESH_SMOKE_SLOTS
    } else {
        RESIDUAL_SLOTS
    };
    let vectors_per_phase = if unary != UnaryMode::None {
        1
    } else if packed_inputs || projection_rotation != 0 {
        4
    } else {
        2
    };
    let (heads, groups) = (block.0 as usize, block.1 as usize);
    let (vectors, outputs) = if unary == UnaryMode::IdentityFloor42 {
        (phases, phases)
    } else if matches!(
        unary,
        UnaryMode::ComposedAttention | UnaryMode::Continuation
    ) {
        (phases * (1 + heads / 2), phases * heads / 2)
    } else if heads != 0 {
        let tiles = heads / 2;
        let head_inputs = if block.2 { 1 } else { 2 };
        let anchors = if block.2 { 0 } else { groups };
        (
            phases * (2 * groups + head_inputs * heads + tiles) + anchors,
            phases * 2 * tiles,
        )
    } else {
        (
            vectors_per_phase * phases + usize::from(resident_kv),
            phases * (1 + usize::from(unary != UnaryMode::None)),
        )
    };
    let bound = if block.2 {
        32.0
    } else if packed_inputs || unary == UnaryMode::IdentityFloor42 {
        2.0
    } else {
        1.0
    };
    let inputs = read_residual_fixture(slots, vectors, bound)?;
    let mut output = vec![f64::NAN; outputs * slots];
    // The inherited pipes connect exactly one trusted local evaluator.
    let status = unsafe {
        pllm_openfhe_refresh_client(
            inputs.as_ptr(),
            inputs.len(),
            output.as_mut_ptr(),
            output.len(),
            send,
            receive,
            reduced,
            projection_rotation,
            packed_inputs,
            resident_kv,
            phases,
            block.0,
            block.1,
            block.2,
            unary as u8,
        )
    };
    if status != 0 || output.iter().any(|slot| !slot.is_finite()) {
        return Err("OpenFHE refresh client failed");
    }
    write_residual_output(output)
}

fn run_refresh_evaluator(
    reduced: bool,
    projection_rotation: i32,
    plan_fd: i32,
    resident_kv: bool,
    phases: usize,
    block: (u32, u32, bool),
    unary: UnaryMode,
    evaluator_threads: u8,
) -> Result<(), &'static str> {
    if io::stdin().is_terminal() || io::stdout().is_terminal() {
        return Err("refresh evaluator requires binary input and output pipes");
    }
    if unsafe {
        pllm_openfhe_refresh_evaluator(
            reduced,
            projection_rotation,
            plan_fd,
            resident_kv,
            phases,
            block.0,
            block.1,
            block.2,
            unary as u8,
            evaluator_threads,
        )
    } != 0
    {
        return Err("OpenFHE refresh evaluator failed");
    }
    Ok(())
}

fn write_residual_output(output: Vec<f64>) -> Result<(), &'static str> {
    let mut reply = Vec::with_capacity(output.len() * size_of::<f64>());
    for slot in output {
        reply.extend_from_slice(&slot.to_le_bytes());
    }
    io::stdout()
        .lock()
        .write_all(&reply)
        .map_err(|_| "could not write the terminal residual output")
}

fn generated_fd(arg: &std::ffi::OsString) -> Result<i32, &'static str> {
    arg.to_str()
        .and_then(|value| value.parse::<i32>().ok())
        .filter(|&value| value >= 3)
        .ok_or("invalid generated role descriptor")
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Eq, PartialEq)]
enum GeneratedQ54Role {
    Client {
        send: i32,
        receive: i32,
    },
    Evaluator {
        plan: i32,
        scratch: i32,
        receive: i32,
        send: i32,
    },
}

const Q54_FRESH_TAIL_DIAGNOSTICS: &str = "--generated-q54-fresh-tail-diagnostics-v1";
const Q54_FRESH_TAIL_BALANCED_MLP: &str = "--generated-q54-fresh-tail-balanced-mlp-v1";
const Q54_ROTATION_PARITY: &str = "--generated-q54-rotation-parity-v1";
const Q54_FOURFOLD: &str = "--generated-q54-fourfold-v1";
const Q54_EARLY_VALUE: &str = "--generated-q54-early-value-v1";
const Q54_DELAYED_ATTENTION: &str = "--generated-q54-delayed-attention-v1";
const Q54_K4_PRE64: &str = "--generated-q54-k4-pre64-v1";
const Q54_K4_COMPACT48: &str = "--generated-q54-k4-compact48-v1";
const TRAINED_Q54_K4_PRE64: &str = "--trained-q54-k4-pre64-v1";

fn is_generated_q54_selector(arg: &std::ffi::OsStr) -> bool {
    arg == "--generated-q54-v1"
        || arg == "--generated-q54-fresh-tail-v1"
        || arg == Q54_FRESH_TAIL_DIAGNOSTICS
        || arg == Q54_FRESH_TAIL_BALANCED_MLP
        || arg == Q54_ROTATION_PARITY
        || arg == Q54_FOURFOLD
        || arg == Q54_EARLY_VALUE
        || arg == Q54_DELAYED_ATTENTION
        || arg == Q54_K4_PRE64
        || arg == Q54_K4_COMPACT48
}

#[cfg(any(target_os = "macos", test))]
fn parse_generated_q54_role(args: &[std::ffi::OsString]) -> Result<GeneratedQ54Role, &'static str> {
    match args {
        [role, send, receive, packed, profile]
            if role == "refresh-client-v1"
                && packed == "--packed-inputs"
                && is_generated_q54_selector(profile) =>
        {
            let [send, receive] = descriptors([send, receive])?;
            Ok(GeneratedQ54Role::Client { send, receive })
        }
        [role, plan, scratch, receive, send, packed, profile, threads]
            if role == "refresh-evaluator-v1"
                && packed == "--packed-inputs"
                && is_generated_q54_selector(profile)
                && (threads == "--evaluator-threads=1"
                    || (cfg!(feature = "generated-q54-k4-openmp")
                        && profile == Q54_K4_PRE64
                        && threads == "--evaluator-threads=4")) =>
        {
            let [plan, scratch, receive, send] = descriptors([plan, scratch, receive, send])?;
            Ok(GeneratedQ54Role::Evaluator {
                plan,
                scratch,
                receive,
                send,
            })
        }
        _ => Err("generated Q54 requires isolated packed roles and a supported thread count"),
    }
}

#[cfg(any(target_os = "macos", test))]
fn descriptors<const N: usize>(args: [&std::ffi::OsString; N]) -> Result<[i32; N], &'static str> {
    let mut fds = [0; N];
    for (index, arg) in args.into_iter().enumerate() {
        let fd = generated_fd(arg)?;
        if fds[..index].contains(&fd) {
            return Err("duplicate Q54 role descriptor");
        }
        fds[index] = fd;
    }
    Ok(fds)
}

#[cfg(any(all(target_os = "macos", feature = "trained-q54-k4-pre64"), test))]
fn parse_trained_q54_role(
    args: &[std::ffi::OsString],
) -> Result<(GeneratedQ54Role, i32), &'static str> {
    match args {
        [role, send, receive, launch, packed, profile]
            if role == "refresh-client-v1"
                && packed == "--packed-inputs"
                && profile == TRAINED_Q54_K4_PRE64 =>
        {
            let [send, receive, launch] = descriptors([send, receive, launch])?;
            Ok((GeneratedQ54Role::Client { send, receive }, launch))
        }
        [role, plan, scratch, receive, send, launch, packed, profile, threads]
            if role == "refresh-evaluator-v1"
                && packed == "--packed-inputs"
                && profile == TRAINED_Q54_K4_PRE64
                && threads == "--evaluator-threads=1" =>
        {
            let [plan, scratch, receive, send, launch] =
                descriptors([plan, scratch, receive, send, launch])?;
            Ok((
                GeneratedQ54Role::Evaluator {
                    plan,
                    scratch,
                    receive,
                    send,
                },
                launch,
            ))
        }
        _ => Err("trained Q54 requires isolated single-thread K4 roles"),
    }
}

#[cfg(all(target_os = "macos", feature = "trained-q54-k4-pre64"))]
fn run_trained_q54_role(args: &[std::ffi::OsString]) -> Result<(), &'static str> {
    let (role, launch) = parse_trained_q54_role(args)?;
    // C++ adopts every validated descriptor, including the private launch pipe.
    let status = match role {
        GeneratedQ54Role::Client { send, receive } => unsafe {
            pllm_openfhe_probe_trained_q54_k4_pre64_client(send, receive, launch)
        },
        GeneratedQ54Role::Evaluator {
            plan,
            scratch,
            receive,
            send,
        } => unsafe {
            pllm_openfhe_probe_trained_q54_k4_pre64_evaluator(plan, scratch, receive, send, launch)
        },
    };
    if status == 0 {
        Ok(())
    } else {
        Err("OpenFHE trained Q54 K4 PRE64 role failed")
    }
}

#[cfg(not(all(target_os = "macos", feature = "trained-q54-k4-pre64")))]
fn run_trained_q54_role(_: &[std::ffi::OsString]) -> Result<(), &'static str> {
    Err("OpenFHE trained Q54 K4 PRE64 requires native integration")
}

#[cfg(all(
    target_os = "macos",
    any(
        feature = "generated-q54-delayed-attention",
        feature = "generated-q54-k4-pre64"
    )
))]
fn run_generated_q54_delayed_role(
    role: GeneratedQ54Role,
    client: unsafe extern "C" fn(i32, i32) -> i32,
    evaluator: unsafe extern "C" fn(i32, i32, i32, i32) -> i32,
    failure: &'static str,
) -> Result<(), &'static str> {
    let status = match role {
        GeneratedQ54Role::Client { send, receive } => unsafe { client(send, receive) },
        GeneratedQ54Role::Evaluator {
            plan,
            scratch,
            receive,
            send,
        } => unsafe { evaluator(plan, scratch, receive, send) },
    };
    if status == 0 {
        Ok(())
    } else {
        Err(failure)
    }
}

#[cfg(target_os = "macos")]
fn run_generated_q54_role(args: &[std::ffi::OsString]) -> Result<(), &'static str> {
    // C++ adopts the distinct raw inherited descriptors; Rust never wraps,
    // duplicates or closes them. Borrowed stdio stays open until process exit.
    let role = parse_generated_q54_role(args)?;
    if args.iter().any(|arg| arg == Q54_DELAYED_ATTENTION) {
        #[cfg(feature = "generated-q54-delayed-attention")]
        return run_generated_q54_delayed_role(
            role,
            pllm_openfhe_probe_generated_q54_delayed_attention_client,
            pllm_openfhe_probe_generated_q54_delayed_attention_evaluator,
            "OpenFHE generated Q54 delayed attention role failed",
        );
        #[cfg(not(feature = "generated-q54-delayed-attention"))]
        return Err("OpenFHE generated Q54 delayed attention requires native integration");
    }
    if args.iter().any(|arg| arg == Q54_K4_COMPACT48) {
        #[cfg(feature = "generated-q54-k4-pre64")]
        return run_generated_q54_delayed_role(
            role,
            pllm_openfhe_probe_generated_q54_k4_compact48_client,
            pllm_openfhe_probe_generated_q54_k4_compact48_evaluator,
            "OpenFHE generated Q54 K4 compact48 role failed",
        );
        #[cfg(not(feature = "generated-q54-k4-pre64"))]
        return Err("OpenFHE generated Q54 K4 compact48 requires native integration");
    }
    if args.iter().any(|arg| arg == Q54_K4_PRE64) {
        #[cfg(feature = "generated-q54-k4-openmp")]
        if args
            .last()
            .is_some_and(|arg| arg == "--evaluator-threads=4")
        {
            return run_generated_q54_delayed_role(
                role,
                pllm_openfhe_probe_generated_q54_k4_pre64_client,
                pllm_openfhe_probe_generated_q54_k4_pre64_evaluator_omp4,
                "OpenFHE generated Q54 K4 PRE64 OpenMP role failed",
            );
        }
        #[cfg(feature = "generated-q54-k4-pre64")]
        return run_generated_q54_delayed_role(
            role,
            pllm_openfhe_probe_generated_q54_k4_pre64_client,
            pllm_openfhe_probe_generated_q54_k4_pre64_evaluator,
            "OpenFHE generated Q54 K4 PRE64 role failed",
        );
        #[cfg(not(feature = "generated-q54-k4-pre64"))]
        return Err("OpenFHE generated Q54 K4 PRE64 requires native integration");
    }
    let balanced_mlp = args.iter().any(|arg| arg == Q54_FRESH_TAIL_BALANCED_MLP);
    let diagnostics = balanced_mlp || args.iter().any(|arg| arg == Q54_FRESH_TAIL_DIAGNOSTICS);
    let fresh_tail = diagnostics
        || args
            .iter()
            .any(|arg| arg == "--generated-q54-fresh-tail-v1");
    let rotation_parity = args.iter().any(|arg| arg == Q54_ROTATION_PARITY);
    let early_value = args.iter().any(|arg| arg == Q54_EARLY_VALUE);
    let fourfold = early_value || args.iter().any(|arg| arg == Q54_FOURFOLD);
    let status = match role {
        GeneratedQ54Role::Client { send, receive } => unsafe {
            pllm_openfhe_probe_generated_q54_client(
                send,
                receive,
                fresh_tail,
                diagnostics || fourfold,
                balanced_mlp,
                rotation_parity,
                fourfold,
                early_value,
            )
        },
        GeneratedQ54Role::Evaluator {
            plan,
            scratch,
            receive,
            send,
        } => unsafe {
            pllm_openfhe_probe_generated_q54_evaluator(
                plan,
                scratch,
                receive,
                send,
                fresh_tail,
                diagnostics || fourfold,
                balanced_mlp,
                rotation_parity,
                fourfold,
                early_value,
            )
        },
    };
    if status == 0 {
        Ok(())
    } else {
        Err("OpenFHE generated Q54 role failed")
    }
}

#[cfg(not(target_os = "macos"))]
fn run_generated_q54_role(_: &[std::ffi::OsString]) -> Result<(), &'static str> {
    Err("OpenFHE generated Q54 roles require Darwin")
}

#[cfg(test)]
mod generated_q54_role_tests {
    use super::*;

    #[test]
    fn trained_k4_requires_distinct_launch_pipe_and_exact_profile() {
        for (args, launch) in [
            (
                vec![
                    "refresh-client-v1",
                    "4",
                    "5",
                    "9",
                    "--packed-inputs",
                    TRAINED_Q54_K4_PRE64,
                ],
                3,
            ),
            (
                vec![
                    "refresh-evaluator-v1",
                    "7",
                    "8",
                    "3",
                    "6",
                    "9",
                    "--packed-inputs",
                    TRAINED_Q54_K4_PRE64,
                    "--evaluator-threads=1",
                ],
                5,
            ),
        ] {
            let args: Vec<_> = args.into_iter().map(std::ffi::OsString::from).collect();
            assert_eq!(parse_trained_q54_role(&args).unwrap().1, 9);
            assert!(parse_generated_q54_role(&args).is_err());
            for index in 1..launch {
                let mut bad = args.clone();
                bad[launch] = args[index].clone();
                assert!(parse_trained_q54_role(&bad).is_err());
            }
            let mut bad = args.clone();
            bad[launch + 2] = Q54_K4_PRE64.into();
            assert!(parse_trained_q54_role(&bad).is_err());
            if launch == 5 {
                let mut bad = args.clone();
                bad[8] = "--evaluator-threads=4".into();
                assert!(parse_trained_q54_role(&bad).is_err());
            }
            let mut missing = args;
            missing.remove(launch);
            assert!(parse_trained_q54_role(&missing).is_err());
            assert!(parse_generated_q54_role(&missing).is_err());
        }
    }

    #[test]
    fn only_exact_role_shapes_are_accepted() {
        let client = [
            "refresh-client-v1",
            "4",
            "5",
            "--packed-inputs",
            "--generated-q54-v1",
        ];
        let evaluator = [
            "refresh-evaluator-v1",
            "7",
            "8",
            "3",
            "6",
            "--packed-inputs",
            "--generated-q54-v1",
            "--evaluator-threads=1",
        ];
        let parse = |args: &[&str]| {
            let args: Vec<_> = args.iter().copied().map(std::ffi::OsString::from).collect();
            parse_generated_q54_role(&args)
        };
        assert_eq!(
            parse(&client),
            Ok(GeneratedQ54Role::Client {
                send: 4,
                receive: 5
            })
        );
        assert_eq!(
            parse(&evaluator),
            Ok(GeneratedQ54Role::Evaluator {
                plan: 7,
                scratch: 8,
                receive: 3,
                send: 6,
            })
        );
        for (position, replacement) in [
            (2, "4"),
            (1, "2"),
            (3, "--generated-q54-v1"),
            (3, "--reduced"),
        ] {
            let mut invalid = client;
            invalid[position] = replacement;
            assert!(parse(&invalid).is_err());
        }
        let mut wrong_threads = evaluator;
        wrong_threads[7] = "--evaluator-threads=4";
        assert!(parse(&wrong_threads).is_err());
        assert!(parse(&evaluator[..7]).is_err());
        assert!(parse(&[&client[..], &["--continuation-43"]].concat()).is_err());
        let mut fresh_client = client;
        fresh_client[4] = "--generated-q54-fresh-tail-v1";
        let mut fresh_evaluator = evaluator;
        fresh_evaluator[6] = fresh_client[4];
        assert_eq!(parse(&fresh_client), parse(&client));
        assert_eq!(parse(&fresh_evaluator), parse(&evaluator));
        assert!(parse(&[&fresh_client[..], &["--generated-q54-v1"]].concat()).is_err());
        let mut diagnostic_client = fresh_client;
        diagnostic_client[4] = Q54_FRESH_TAIL_DIAGNOSTICS;
        let mut diagnostic_evaluator = fresh_evaluator;
        diagnostic_evaluator[6] = Q54_FRESH_TAIL_DIAGNOSTICS;
        assert_eq!(parse(&diagnostic_client), parse(&client));
        assert_eq!(parse(&diagnostic_evaluator), parse(&evaluator));
        assert!(parse(&[&fresh_client[..], &[Q54_FRESH_TAIL_DIAGNOSTICS]].concat()).is_err());
        diagnostic_client[4] = Q54_FRESH_TAIL_BALANCED_MLP;
        diagnostic_evaluator[6] = Q54_FRESH_TAIL_BALANCED_MLP;
        assert_eq!(parse(&diagnostic_client), parse(&client));
        assert_eq!(parse(&diagnostic_evaluator), parse(&evaluator));
        assert!(parse(&[&diagnostic_client[..], &[Q54_FRESH_TAIL_DIAGNOSTICS]].concat()).is_err());
        let mut parity_client = client;
        parity_client[4] = Q54_ROTATION_PARITY;
        let mut parity_evaluator = evaluator;
        parity_evaluator[6] = Q54_ROTATION_PARITY;
        assert_eq!(parse(&parity_client), parse(&client));
        assert_eq!(parse(&parity_evaluator), parse(&evaluator));
        assert!(parse(&[&parity_client[..], &[Q54_FRESH_TAIL_BALANCED_MLP]].concat()).is_err());
        let mut fourfold_client = client;
        fourfold_client[4] = Q54_FOURFOLD;
        let mut fourfold_evaluator = evaluator;
        fourfold_evaluator[6] = Q54_FOURFOLD;
        assert_eq!(parse(&fourfold_client), parse(&client));
        assert_eq!(parse(&fourfold_evaluator), parse(&evaluator));
        assert!(parse(&[&fourfold_client[..], &[Q54_ROTATION_PARITY]].concat()).is_err());
        fourfold_client[4] = Q54_EARLY_VALUE;
        fourfold_evaluator[6] = Q54_EARLY_VALUE;
        assert_eq!(parse(&fourfold_client), parse(&client));
        assert_eq!(parse(&fourfold_evaluator), parse(&evaluator));
        assert!(parse(&[&fourfold_client[..], &[Q54_ROTATION_PARITY]].concat()).is_err());
        assert!(parse(&[&fourfold_evaluator[..], &[Q54_FOURFOLD]].concat()).is_err());

        let mut delayed_client = client;
        delayed_client[4] = Q54_DELAYED_ATTENTION;
        let mut delayed_evaluator = evaluator;
        delayed_evaluator[6] = Q54_DELAYED_ATTENTION;
        assert_eq!(parse(&delayed_client), parse(&client));
        assert_eq!(parse(&delayed_evaluator), parse(&evaluator));
        for other in [
            Q54_FOURFOLD,
            Q54_EARLY_VALUE,
            Q54_ROTATION_PARITY,
            Q54_DELAYED_ATTENTION,
            Q54_K4_PRE64,
        ] {
            assert!(parse(&[&delayed_client[..], &[other]].concat()).is_err());
            assert!(
                parse(&[&delayed_evaluator[..7], &[other], &delayed_evaluator[7..]].concat())
                    .is_err()
            );
        }
        delayed_evaluator[7] = "--evaluator-threads=4";
        assert!(parse(&delayed_evaluator).is_err());
        delayed_client[4] = "--generated-q54-delayed-value-v1";
        assert!(parse(&delayed_client).is_err());

        let mut k4_client = client;
        k4_client[4] = Q54_K4_PRE64;
        let mut k4_evaluator = evaluator;
        k4_evaluator[6] = Q54_K4_PRE64;
        assert_eq!(parse(&k4_client), parse(&client));
        assert_eq!(parse(&k4_evaluator), parse(&evaluator));
        for other in [
            "--generated-q54-v1",
            "--generated-q54-fresh-tail-v1",
            Q54_FRESH_TAIL_DIAGNOSTICS,
            Q54_FRESH_TAIL_BALANCED_MLP,
            Q54_ROTATION_PARITY,
            Q54_FOURFOLD,
            Q54_EARLY_VALUE,
            Q54_DELAYED_ATTENTION,
            Q54_K4_PRE64,
            "--reduced",
            "--continuation-43",
        ] {
            assert!(parse(&[&k4_client[..], &[other]].concat()).is_err());
            assert!(parse(&[&k4_evaluator[..7], &[other], &k4_evaluator[7..]].concat()).is_err());
        }
        assert!(parse(&k4_evaluator[..7]).is_err());
        k4_evaluator[7] = "--evaluator-threads=4";
        assert_eq!(
            parse(&k4_evaluator).is_ok(),
            cfg!(feature = "generated-q54-k4-openmp")
        );
        k4_evaluator[7] = "--evaluator-threads=2";
        assert!(parse(&k4_evaluator).is_err());
        k4_client[4] = Q54_K4_COMPACT48;
        k4_evaluator[6] = Q54_K4_COMPACT48;
        k4_evaluator[7] = "--evaluator-threads=1";
        assert_eq!(parse(&k4_client), parse(&client));
        assert_eq!(parse(&k4_evaluator), parse(&evaluator));
        assert!(parse(&[&k4_client[..], &[Q54_K4_PRE64]].concat()).is_err());
        k4_evaluator[7] = "--evaluator-threads=4";
        assert!(parse(&k4_evaluator).is_err());
    }

    #[cfg(all(target_os = "macos", not(feature = "generated-q54-delayed-attention")))]
    #[test]
    fn delayed_attention_requires_native_integration_before_fd_adoption() {
        let args = [
            "refresh-client-v1",
            "4",
            "5",
            "--packed-inputs",
            Q54_DELAYED_ATTENTION,
        ]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect::<Vec<_>>();
        assert_eq!(
            run_generated_q54_role(&args),
            Err("OpenFHE generated Q54 delayed attention requires native integration")
        );
    }

    #[cfg(all(target_os = "macos", not(feature = "generated-q54-k4-pre64")))]
    #[test]
    fn k4_pre64_requires_native_integration_before_fd_adoption() {
        let client = [
            "refresh-client-v1",
            "4",
            "5",
            "--packed-inputs",
            Q54_K4_PRE64,
        ];
        let evaluator = [
            "refresh-evaluator-v1",
            "7",
            "8",
            "3",
            "6",
            "--packed-inputs",
            Q54_K4_PRE64,
            "--evaluator-threads=1",
        ];
        for args in [&client[..], &evaluator[..]] {
            let args: Vec<_> = args.iter().copied().map(std::ffi::OsString::from).collect();
            assert_eq!(
                run_generated_q54_role(&args),
                Err("OpenFHE generated Q54 K4 PRE64 requires native integration")
            );
        }
    }
}

fn run_composed_gain(
    args: &[std::ffi::OsString],
    selector: &str,
    evaluator_threads: Option<u8>,
) -> Result<(), &'static str> {
    let (arm, phases) = match selector {
        "baseline" => (0, RESIDUAL_PHASES),
        "pre" => (1, RESIDUAL_PHASES),
        "post" => (2, RESIDUAL_PHASES),
        "pre64" => (3, RESIDUAL_PHASES),
        "mixed-pre" => (4, RESIDUAL_PHASES + 1),
        "mixed-pre64" => (5, RESIDUAL_PHASES + 1),
        _ => return Err("invalid generated composed gain arm"),
    };
    match args {
        [role, send, receive, packed]
            if role == "refresh-client-v1"
                && packed == "--packed-inputs"
                && evaluator_threads.is_none() =>
        {
            let (send, receive) = (generated_fd(send)?, generated_fd(receive)?);
            let inputs = read_residual_fixture(RESIDUAL_SLOTS, phases, 1.0 / 16.0)?;
            let mut output = vec![f64::NAN; 2 * inputs.len()];
            let status = unsafe {
                pllm_openfhe_composed_gain_client(
                    inputs.as_ptr(),
                    inputs.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    send,
                    receive,
                    arm,
                )
            };
            if status != 0 || output.iter().any(|slot| !slot.is_finite()) {
                return Err("OpenFHE generated composed gain client failed");
            }
            write_residual_output(output)
        }
        [role, plan, scratch, packed]
            if role == "refresh-evaluator-v1"
                && packed == "--packed-inputs"
                && evaluator_threads == Some(1) =>
        {
            if io::stdin().is_terminal() || io::stdout().is_terminal() {
                return Err(
                    "generated composed gain evaluator requires binary input and output pipes",
                );
            }
            if unsafe {
                pllm_openfhe_composed_gain_evaluator(
                    generated_fd(plan)?,
                    generated_fd(scratch)?,
                    arm,
                )
            } != 0
            {
                return Err("OpenFHE generated composed gain evaluator failed");
            }
            Ok(())
        }
        _ => Err("generated composed gain requires isolated packed roles and one evaluator thread"),
    }
}

fn run_generated_rms(
    args: &[std::ffi::OsString],
    selector: &str,
    evaluator_threads: Option<u8>,
) -> Result<(), &'static str> {
    let (arm, rest) = selector
        .split_once(':')
        .ok_or("invalid generated RMS selector")?;
    let arm = match arm {
        "eval" => 0,
        "identity" => 1,
        "rotate" => 2,
        "double" => 3,
        "forward" => 4,
        "reverse" => 5,
        "gain-baseline" => 6,
        "gain-pre" => 7,
        "gain-post" => 8,
        _ => return Err("invalid generated RMS arm"),
    };
    let (phase, record) = rest
        .split_once(':')
        .ok_or("invalid generated RMS selector")?;
    let phase = match phase {
        "0" => 0,
        "1" => 1,
        _ => return Err("invalid generated RMS phase"),
    };
    let record = match record {
        "5" => 5,
        "21" => 21,
        "113" => 113,
        "114" => 114,
        _ => return Err("invalid generated RMS terminal record"),
    };
    if arm >= 2 && record != 21 {
        return Err("generated RMS matched arms require record 21");
    }
    let fd = |arg: &std::ffi::OsString| {
        arg.to_str()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|&value| value >= 3)
            .ok_or("invalid generated RMS descriptor")
    };
    match args {
        [role, send, receive, packed]
            if role == "refresh-client-v1"
                && packed == "--packed-inputs"
                && evaluator_threads.is_none() =>
        {
            let (send, receive) = (fd(send)?, fd(receive)?);
            // The equal-state reduction reference reaches ~20. Exact
            // native digest checks still admit only the pinned clear bytes.
            let inputs = read_residual_fixture(
                RESIDUAL_SLOTS,
                RESIDUAL_PHASES + usize::from((1..=5).contains(&arm)),
                if arm == 1 { 20.0 } else { 2.0 },
            )?;
            let mut output = vec![f64::NAN; RESIDUAL_SLOTS];
            let status = unsafe {
                pllm_openfhe_rms_stage_client(
                    inputs.as_ptr(),
                    inputs.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    send,
                    receive,
                    phase,
                    record,
                    arm,
                )
            };
            if status != 0 || output.iter().any(|slot| !slot.is_finite()) {
                return Err("OpenFHE generated RMS client failed");
            }
            write_residual_output(output)
        }
        [role, plan, scratch, packed]
            if role == "refresh-evaluator-v1"
                && packed == "--packed-inputs"
                && evaluator_threads == Some(1) =>
        {
            if io::stdin().is_terminal() || io::stdout().is_terminal() {
                return Err("generated RMS evaluator requires binary input and output pipes");
            }
            if unsafe {
                pllm_openfhe_rms_stage_evaluator(fd(plan)?, fd(scratch)?, phase, record, arm)
            } != 0
            {
                return Err("OpenFHE generated RMS evaluator failed");
            }
            Ok(())
        }
        _ => Err("generated RMS requires isolated packed roles and one evaluator thread"),
    }
}

fn main() -> ExitCode {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if args.iter().any(|arg| arg == TRAINED_Q54_K4_PRE64) {
        return finish(run_trained_q54_role(&args));
    }
    if args.iter().any(|arg| is_generated_q54_selector(arg)) {
        return finish(run_generated_q54_role(&args));
    }
    if args
        .first()
        .is_some_and(|mode| mode == "refresh-client-v1" || mode == "refresh-evaluator-v1")
    {
        let evaluator_threads = match args
            .last()
            .and_then(|arg| arg.to_str()?.strip_prefix("--evaluator-threads="))
        {
            Some("1") => Some(1),
            Some("4") => Some(4),
            Some(_) => return finish(Err("continuation evaluator threads must be 1 or 4")),
            None => None,
        };
        if evaluator_threads.is_some() {
            args.pop();
        }
        if let Some(selector) = args
            .last()
            .and_then(|arg| arg.to_str()?.strip_prefix("--post-mlp-gain-42="))
        {
            return finish(run_composed_gain(
                &args[..args.len() - 1],
                selector,
                evaluator_threads,
            ));
        }
        if let Some(selector) = args
            .last()
            .and_then(|arg| arg.to_str()?.strip_prefix("--rms-stage-42="))
        {
            return finish(run_generated_rms(
                &args[..args.len() - 1],
                selector,
                evaluator_threads,
            ));
        }
        let unary = match args.last().and_then(|arg| arg.to_str()) {
            Some("--unary-packed") => UnaryMode::Refresh,
            Some("--unary-dense") => UnaryMode::Dense,
            Some("--composed-attention") => UnaryMode::ComposedAttention,
            Some("--continuation-43") => UnaryMode::Continuation,
            Some("--post-mlp-42-bound-v2") => UnaryMode::PostMlp42,
            Some("--identity-floor-42-v1") => UnaryMode::IdentityFloor42,
            _ => UnaryMode::None,
        };
        if unary != UnaryMode::None {
            args.pop();
        }
        if evaluator_threads.is_some()
            && (!matches!(
                unary,
                UnaryMode::Continuation | UnaryMode::PostMlp42 | UnaryMode::IdentityFloor42
            ) || args[0] != "refresh-evaluator-v1")
        {
            return finish(Err("evaluator threads require the continuation evaluator"));
        }
        let evaluator_centered = args.last().is_some_and(|arg| arg == "--evaluator-centered");
        if evaluator_centered {
            args.pop();
        }
        let mut block = (0, 0, false);
        if let Some(shape) = args
            .last()
            .and_then(|arg| arg.to_str()?.strip_prefix("--attention-block="))
        {
            match shape.split_once(':').and_then(|(heads, groups)| {
                Some((heads.parse::<u32>().ok()?, groups.parse::<u32>().ok()?))
            }) {
                Some((heads, groups))
                    if (2..=14).contains(&heads)
                        && heads % 2 == 0
                        && (1..=2).contains(&groups)
                        && heads % groups == 0 =>
                {
                    block = (heads, groups, evaluator_centered);
                }
                _ => return finish(Err("invalid packed attention block geometry")),
            }
            args.pop();
        } else if evaluator_centered {
            return finish(Err(
                "evaluator-centered scores require a packed attention block",
            ));
        }
        let two_decodes = args.last().is_some_and(|arg| arg == "--two-decodes");
        if two_decodes {
            args.pop();
        }
        let phases = RESIDUAL_PHASES + usize::from(two_decodes);
        if unary == UnaryMode::PostMlp42 && two_decodes {
            return finish(Err(
                "post-MLP control requires exactly two generated phases",
            ));
        }
        let resident_kv = args.last().is_some_and(|arg| arg == "--resident-kv");
        if resident_kv {
            args.pop();
        }
        let mut projection_rotation = 0;
        if let Some(step) = args
            .last()
            .and_then(|arg| arg.to_str()?.strip_prefix("--projection-rotation="))
        {
            match step.parse::<i32>() {
                Ok(step) if step > 0 => projection_rotation = step,
                _ => return finish(Err("invalid packed projection rotation")),
            }
            args.pop();
        }
        let packed_inputs = args.last().is_some_and(|arg| arg == "--packed-inputs");
        if packed_inputs {
            args.pop();
        }
        let reduced = args.last().is_some_and(|arg| arg == "--reduced");
        if reduced {
            args.pop();
        }
        if packed_inputs && (reduced || projection_rotation != 0) {
            return finish(Err("packed plans use the full-size refresh profile"));
        }
        if resident_kv && !packed_inputs {
            return finish(Err("resident KV requires an admitted packed plan"));
        }
        if two_decodes && !packed_inputs {
            return finish(Err("two decodes require admitted packed plans"));
        }
        if block.0 != 0 && !(resident_kv && two_decodes) {
            return finish(Err("attention block requires a resident 4+2 packed plan"));
        }
        if unary == UnaryMode::IdentityFloor42 {
            if reduced
                || projection_rotation != 0
                || packed_inputs
                || resident_kv
                || two_decodes
                || block.0 != 0
                || (args[0] == "refresh-evaluator-v1" && evaluator_threads != Some(1))
            {
                return finish(Err(
                    "identity floor requires isolated full-size roles and one evaluator thread",
                ));
            }
        } else if matches!(
            unary,
            UnaryMode::ComposedAttention | UnaryMode::Continuation
        ) {
            if !packed_inputs || !block.2 {
                return finish(Err(
                    "composition requires evaluator-centered packed attention",
                ));
            }
            if unary == UnaryMode::Continuation && block != (2, 1, true) {
                return finish(Err("continuation requires two query heads and one KV head"));
            }
        } else if unary != UnaryMode::None && (!packed_inputs || resident_kv || block.0 != 0) {
            return finish(Err("unary operator requires its own packed plan"));
        }
        let result = match args.as_slice() {
            [mode, send, receive] if mode == "refresh-client-v1" => {
                match (
                    send.to_str().and_then(|arg| arg.parse().ok()),
                    receive.to_str().and_then(|arg| arg.parse().ok()),
                ) {
                    (Some(send), Some(receive)) => run_refresh_client(
                        send,
                        receive,
                        reduced,
                        projection_rotation,
                        packed_inputs,
                        resident_kv,
                        phases,
                        block,
                        unary,
                    ),
                    _ => Err("invalid refresh role pipe descriptors"),
                }
            }
            [mode] if mode == "refresh-evaluator-v1" && !packed_inputs => run_refresh_evaluator(
                reduced,
                projection_rotation,
                -1,
                false,
                phases,
                block,
                unary,
                evaluator_threads.unwrap_or(4),
            ),
            [mode, fd] if mode == "refresh-evaluator-v1" && packed_inputs => {
                match fd.to_str().and_then(|fd| fd.parse::<i32>().ok()) {
                    Some(fd) if fd >= 3 => run_refresh_evaluator(
                        false,
                        0,
                        fd,
                        resident_kv,
                        phases,
                        block,
                        unary,
                        evaluator_threads.unwrap_or(if unary == UnaryMode::PostMlp42 {
                            1
                        } else {
                            4
                        }),
                    ),
                    _ => Err("invalid packed plan descriptor"),
                }
            }
            _ => Err(
                "expected refresh-client-v1 SEND_FD RECEIVE_FD or refresh-evaluator-v1 \
                 [--reduced] [--projection-rotation=STEP]",
            ),
        };
        return finish(result);
    }
    let precision = args.last().is_some_and(|arg| arg == "--precision");
    if precision {
        args.pop();
    }
    let mode = args
        .first()
        .filter(|_| args.len() == 1)
        .and_then(|arg| arg.to_str());
    let result = match mode {
        Some("ingress") if !precision => check_ingress(),
        Some("profile") => inspect_profile(precision),
        Some("continuation-profile") if !precision => inspect_continuation_profile(false),
        Some("continuation-profile-extra-tower") if !precision => inspect_continuation_profile(true),
        Some("refresh-plan") => inspect_refresh_plan(precision),
        Some("refresh-public-setup") => check_refresh_public_setup(precision),
        Some("refresh-keygen-setup") => stream_refresh_keys(true, precision),
        Some("refresh-key-stream-v1") => stream_refresh_keys(false, precision),
        Some("refresh-key-import-v1") => check_refresh_key_import(precision),
        Some("refresh-smoke") => check_refresh_smoke(precision),
        Some("residual-add-v1") if !precision => check_residual(),
        _ => Err("usage: pllm-openfhe-refresh-probe \
              <ingress|profile|continuation-profile|continuation-profile-extra-tower|\
               refresh-plan|refresh-public-setup|refresh-keygen-setup|\
               refresh-key-stream-v1|refresh-key-import-v1|refresh-smoke|residual-add-v1> [--precision]"),
    };
    finish(result)
}

fn finish(result: Result<(), &'static str>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
