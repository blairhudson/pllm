//! Consuming one-role execution and bounded dealer/client transport.
//!
//! Compiler programs provide the source-bound walk, range obligations and
//! resource accounting. This crate owns role input/output, framing, and I/O.

/// Bounded client/request framing. SHA-256 detects corruption; callers must
/// provide authenticated, recipient-bound channels and a replay registry.
#[path = "fss_decoder/channel.rs"]
pub mod channel;

// Runtime builds, including its own tests, link the non-instrumented compiler.
macro_rules! transport_test_observer {
    ($owner:ident) => {};
}

/// Bounded dealer/worker callbacks. External transport must authenticate
/// parties and sessions and retire retained slots on cancellation.
#[path = "fss_decoder/transport.rs"]
pub mod transport;

#[path = "fss_decoder/worker.rs"]
mod worker;
pub use worker::{TokenShares, Worker};

use pllm_compiler::fss_decoder::{
    sdk::MaterialDelivery, Capacity, Driver, Error, Limits, MaterialVisitor, NativeOutput,
    OnlineSchedule, Program, Resources,
};

const MASK: u64 = (1u64 << 50) - 1;

fn vector<T>(n: usize) -> Result<Vec<T>, Error> {
    // Role input and channel framing both validate their counts against their
    // admitted geometry before allocation.
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    if values.capacity() != n {
        return Err(Error::Resource);
    }
    Ok(values)
}
