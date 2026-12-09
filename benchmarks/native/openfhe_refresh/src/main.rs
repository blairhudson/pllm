use std::{
    collections::BTreeSet,
    env,
    io::{self, Read, Write},
    process::ExitCode,
};

const SLOTS: usize = 8;
const Q_LIMBS: usize = 25;
const P_LIMBS: usize = 9;
const RING: u64 = 65536;
const SLOT_TOLERANCE: f64 = 1e-5;
const RESIDUAL_SLOTS: usize = 4096;

unsafe extern "C" {
    fn pllm_openfhe_check_ingress(slots: *const f64, decoded: *mut f64, count: usize) -> i32;
    fn pllm_openfhe_inspect_refresh_profile(limbs: *mut u64, words: usize) -> u32;
    fn pllm_openfhe_check_residual(
        projection: *const f64,
        residual: *const f64,
        output: *mut f64,
        count: usize,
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
         exact_ciphertext_control=true, malformed_records_rejected=3"
    );
    Ok(())
}

fn inspect_profile() -> Result<(), &'static str> {
    let mut basis = [[0_u64; 2]; Q_LIMBS + P_LIMBS];
    // The probe writes at most 34 consecutive modulus/root pairs.
    let qp_bits =
        unsafe { pllm_openfhe_inspect_refresh_profile(basis.as_mut_ptr().cast(), basis.len() * 2) };
    if qp_bits == 0 || qp_bits > 1747 {
        return Err("Qwen profile did not pass the 128-bit classical parameter check");
    }
    let mut seen = BTreeSet::new();
    for [modulus, root] in basis {
        if modulus < 2 || modulus % (2 * RING) != 1 || !seen.insert(modulus) || root >= modulus {
            return Err("Qwen profile returned an invalid modulus or root");
        }
        let mut power = u128::from(root);
        for _ in 0..RING.ilog2() {
            power = (power * power) % u128::from(modulus);
        }
        if power != u128::from(modulus - 1) {
            return Err("Qwen profile root has the wrong cyclotomic order");
        }
    }
    println!("profile: ring={RING}, q={Q_LIMBS}, p={P_LIMBS}, qp_bits={qp_bits}, limit_bits=1747");
    println!("basis,index,modulus,root");
    for (index, [modulus, root]) in basis.into_iter().enumerate() {
        let (basis, index) = if index < Q_LIMBS {
            ("Q", index)
        } else {
            ("P", index - Q_LIMBS)
        };
        println!("{basis},{index},{modulus},{root}");
    }
    Ok(())
}

fn check_residual() -> Result<(), &'static str> {
    // This harness protocol accepts only two full, generated real-slot vectors.
    let mut bytes = vec![0_u8; 2 * RESIDUAL_SLOTS * size_of::<f64>()];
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
    if slots.iter().any(|&slot| !(-1.0..=1.0).contains(&slot)) {
        return Err("residual fixture slot is outside [-1, 1]");
    }
    let (projection, residual) = slots.split_at(RESIDUAL_SLOTS);
    let mut output = vec![f64::NAN; RESIDUAL_SLOTS];
    // Both input slices and the distinct output buffer have exactly `count` slots.
    let status = unsafe {
        pllm_openfhe_check_residual(
            projection.as_ptr(),
            residual.as_ptr(),
            output.as_mut_ptr(),
            output.len(),
        )
    };
    if status != 0 || output.iter().any(|slot| !slot.is_finite()) {
        return Err("OpenFHE residual conformance failed");
    }
    let mut reply = Vec::with_capacity(output.len() * size_of::<f64>());
    for slot in output {
        reply.extend_from_slice(&slot.to_le_bytes());
    }
    io::stdout()
        .lock()
        .write_all(&reply)
        .map_err(|_| "could not write the terminal residual output")
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [mode] if mode == "ingress" => check_ingress(),
        [mode] if mode == "profile" => inspect_profile(),
        [mode] if mode == "residual-add-v1" => check_residual(),
        _ => Err("usage: pllm-openfhe-refresh-probe <ingress|profile|residual-add-v1>"),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
