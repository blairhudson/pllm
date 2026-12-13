//! Portable generated fixture. DONE binds public bytes, not peer authenticity.
use super::{ExpectedRole, LaneContext, PublicSchedule};
use sha2::{Digest, Sha256};
use std::io::{self, Read};

type Output = [u8; 8];
const DOMAIN: &[u8; 8] = b"BB-DONE1";
const DONE_BYTES: usize = DOMAIN.len() + 32;

#[derive(Debug, PartialEq, Eq)]
enum Fault {
    Pins,
    Consumed,
    Expired,
    Cancelled,
    Done,
    Close,
    Exit,
}

fn record(
    pin: ExpectedRole,
    lane: &LaneContext,
    schedule: &PublicSchedule,
    output: Output,
    now: u64,
) -> Result<[u8; DONE_BYTES], Fault> {
    let metadata = pin
        .associated_data(lane, schedule, now)
        .map_err(|_| Fault::Pins)?;
    let mut hash = Sha256::new();
    hash.update(DOMAIN);
    hash.update(metadata);
    hash.update(output);
    let mut done = [0; DONE_BYTES];
    done[..DOMAIN.len()].copy_from_slice(DOMAIN);
    done[DOMAIN.len()..].copy_from_slice(&hash.finalize());
    Ok(done)
}

/// Fixture-only retirement observations from a trusted local owner, never
/// decoded from DONE. All operations must be bounded. A failed close retains
/// uncertain custody with the caller, which must not retry it.
trait RoleOwner: Read {
    fn close_once(&mut self) -> io::Result<()>;
    fn exact_exit(&mut self, expected_child: u32) -> Option<(u32, i32)>;
}

struct Attempt {
    pins: [ExpectedRole; 2],
    children: [u32; 2],
    records: [[u8; DONE_BYTES]; 2],
    outputs: [Output; 2],
}

struct Gate(Option<Attempt>);

impl Gate {
    fn new(
        pins: [ExpectedRole; 2],
        children: [u32; 2],
        lane: &LaneContext,
        schedule: &PublicSchedule,
        outputs: [Output; 2],
        now: u64,
    ) -> Result<Self, Fault> {
        let [provider, client] = pins;
        if provider.role.circuit_id() != 0
            || client.role.circuit_id() != 1
            || provider.issuance != client.issuance
            || provider.issuer != client.issuer
            || provider.recipient == client.recipient
            || children.contains(&0)
            || children[0] == children[1]
        {
            return Err(Fault::Pins);
        }
        Ok(Self(Some(Attempt {
            pins,
            children,
            records: [
                record(provider, lane, schedule, outputs[0], now)?,
                record(client, lane, schedule, outputs[1], now)?,
            ],
            outputs,
        })))
    }

    fn publish(
        &mut self,
        owners: [&mut impl RoleOwner; 2],
        mut now: impl FnMut() -> u64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<[Output; 2], Fault> {
        // Claim before clock, cancellation or I/O; no terminal path rearms.
        let attempt = self.0.take().ok_or(Fault::Consumed)?;
        let mut live = || {
            if cancelled() {
                return Err(Fault::Cancelled);
            }
            let now = now();
            for pin in &attempt.pins {
                pin.check_live(now).map_err(|_| Fault::Expired)?;
            }
            Ok(())
        };
        let [provider, client] = owners;
        let done = read_done(provider, &attempt.records[0], &mut live)
            .and_then(|()| read_done(client, &attempt.records[1], &mut live));

        // Retire both roles even when the record or the first close fails.
        let closed = [provider.close_once(), client.close_once()];
        let exits = [
            provider.exact_exit(attempt.children[0]),
            client.exact_exit(attempt.children[1]),
        ];
        if closed.iter().any(Result::is_err) {
            return Err(Fault::Close);
        }
        done?;
        if exits != attempt.children.map(|child| Some((child, 0))) {
            return Err(Fault::Exit);
        }
        live()?;
        Ok(attempt.outputs)
    }
}

fn read_done(
    reader: &mut impl Read,
    expected: &[u8; DONE_BYTES],
    live: &mut impl FnMut() -> Result<(), Fault>,
) -> Result<(), Fault> {
    let mut bytes = [0; DONE_BYTES + 1];
    let mut filled = 0;
    loop {
        live()?;
        let n = reader.read(&mut bytes[filled..]).map_err(|_| Fault::Done)?;
        if n == 0 {
            return if filled == DONE_BYTES && &bytes[..filled] == expected {
                Ok(())
            } else {
                Err(Fault::Done)
            };
        }
        filled += n;
        if filled > DONE_BYTES {
            return Err(Fault::Done);
        }
    }
}

#[cfg(test)]
mod tests;
