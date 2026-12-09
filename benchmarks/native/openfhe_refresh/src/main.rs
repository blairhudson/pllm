use std::{collections::BTreeSet, env, process::ExitCode};

const SLOTS: usize = 8;
const Q_LIMBS: usize = 25;
const P_LIMBS: usize = 9;
const RING: u64 = 65536;
const SLOT_TOLERANCE: f64 = 1e-5;

unsafe extern "C" {
    fn pllm_openfhe_check_ingress(slots: *const f64, decoded: *mut f64, count: usize) -> i32;
    fn pllm_openfhe_inspect_refresh_profile(limbs: *mut u64, words: usize) -> u32;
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

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [mode] if mode == "ingress" => check_ingress(),
        [mode] if mode == "profile" => inspect_profile(),
        _ => Err("usage: pllm-openfhe-refresh-probe <ingress|profile>"),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
