//! Run with `examples/benchmarks/sigma_mlp_island.py` for the independent oracle.
#[cfg(unix)]
fn main() {
    use pllm_garble::masked_wire_reference::public_projection::sigma_mlp_island::{
        run, Arm, Fault,
    };
    use serde_json::json;

    let args = std::env::args().skip(1).collect::<Vec<_>>();
    assert_eq!(
        args.len(),
        4,
        "usage: sigma_mlp_island <client-return|private> <rows> <lanes> <batch-tiles>"
    );
    let arm = match args[0].as_str() {
        "client-return" => Arm::ClientReturn,
        "private" => Arm::Private,
        _ => panic!("unknown experiment arm"),
    };
    let report = run(
        arm,
        args[1].parse().expect("rows"),
        args[2].parse().expect("lanes"),
        args[3].parse().expect("batch tiles"),
        Fault::None,
    )
    .expect("SIGMA MLP experiment");
    let t = report.traffic;
    let client_bytes = t.client_to_roles + t.roles_to_client + t.dealer_to_client;
    println!(
        "{}",
        json!({
            "link": "unshaped-local",
            "arm": args[0],
            "elapsed_ms": report.elapsed.as_secs_f64() * 1000.0,
            "preparation_ms": report.preparation_elapsed.as_secs_f64() * 1000.0,
            "online_ms": report.online_elapsed.as_secs_f64() * 1000.0,
            "output_q24": report.output,
            "client_bytes": client_bytes,
            "all_link_bytes": client_bytes + t.dealer_to_roles + t.peer,
            "client_to_roles_bytes": t.client_to_roles,
            "roles_to_client_bytes": t.roles_to_client,
            "dealer_to_client_bytes": t.dealer_to_client,
            "dealer_to_roles_bytes": t.dealer_to_roles,
            "nonlinear_role_material_bytes": t.nonlinear_role_material,
            "bilateral_peer_bytes": t.peer,
            "logical_peer_exchanges": report.logical_peer_exchanges,
            "sequential_peer_waits": report.sequential_peer_waits,
            "peak_channel_bytes_per_role": report.peak_channel_bytes_per_role,
            "staged_packet_bytes": report.staged_packet_bytes,
            "process_peak_rss_bytes": peak_rss_bytes(),
        })
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied writable rusage on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let rss = unsafe { usage.assume_init() }.ru_maxrss;
    let units = if cfg!(target_os = "linux") { 1024 } else { 1 };
    u64::try_from(rss).ok()?.checked_mul(units)
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

#[cfg(not(unix))]
fn main() {
    panic!("SIGMA MLP island experiment needs UnixStream");
}
