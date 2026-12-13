use super::*;
use crate::shared_coefficient_carry::{
    record_generated_coefficient_carry,
    CoefficientCarryRole::{Client, Provider},
};
use crate::shared_rescale_reference::Context;
use std::cell::Cell;
use std::io::Cursor;

const NOW: u64 = 100;
const EXPIRES: u64 = 200;
const CHILDREN: [u32; 2] = [31, 42];
const OUTPUTS: [Output; 2] = [*b"provider", *b"client!!"];
const CONTEXT: Context = Context {
    plan: [1; 32],
    session: [2; 32],
    operation: [3; 32],
    first_tensor_index: 19,
};

#[derive(Debug, PartialEq, Eq)]
enum Custody {
    Open,
    Closed,
    Unknown,
}

struct Owner {
    bytes: Cursor<Vec<u8>>,
    withhold_eof: bool,
    custody: Custody,
    fail_close: bool,
    exit: Option<(u32, i32)>,
    waited: Option<u32>,
}

impl Read for Owner {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        assert_eq!(self.custody, Custody::Open);
        let cap = bytes.len().min(7); // Force fragmented DONE reads.
        let n = self.bytes.read(&mut bytes[..cap])?;
        if n == 0 && self.withhold_eof {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Ok(n)
    }
}

impl RoleOwner for Owner {
    fn close_once(&mut self) -> io::Result<()> {
        assert_eq!(self.custody, Custody::Open, "close must not be retried");
        if self.fail_close {
            self.custody = Custody::Unknown;
            Err(io::Error::other("injected ambiguous close"))
        } else {
            self.custody = Custody::Closed;
            Ok(())
        }
    }

    fn exact_exit(&mut self, expected_child: u32) -> Option<(u32, i32)> {
        assert_ne!(self.custody, Custody::Open);
        assert!(self.waited.replace(expected_child).is_none());
        self.exit.take()
    }
}

fn pins() -> [ExpectedRole; 2] {
    [Provider, Client].map(|role| ExpectedRole {
        role,
        issuer: [6; 32],
        recipient: [7 + role.circuit_id(); 32],
        issuance: [9; 32],
        nonce: [10 + role.circuit_id(); 12],
        expires_at_ns: EXPIRES,
    })
}

fn fixture() -> (Gate, [Owner; 2], LaneContext, PublicSchedule) {
    let lane = LaneContext::new(CONTEXT, [4; 32], [5; 32]).unwrap();
    let schedule = record_generated_coefficient_carry().unwrap();
    let gate = Gate::new(pins(), CHILDREN, &lane, &schedule, OUTPUTS, NOW).unwrap();
    let owners = std::array::from_fn(|i| Owner {
        bytes: Cursor::new(
            record(pins()[i], &lane, &schedule, OUTPUTS[i], NOW)
                .unwrap()
                .to_vec(),
        ),
        withhold_eof: false,
        custody: Custody::Open,
        fail_close: false,
        exit: Some((CHILDREN[i], 0)),
        waited: None,
    });
    (gate, owners, lane, schedule)
}

fn assert_consumed(gate: &mut Gate, owners: &mut [Owner; 2]) {
    assert_eq!(
        owners.each_ref().map(|owner| owner.waited),
        CHILDREN.map(Some)
    );
    assert_eq!(
        gate.publish(
            owners.each_mut(),
            || panic!("replay checked clock"),
            || panic!("replay polled")
        ),
        Err(Fault::Consumed)
    );
}

#[test]
fn publishes_both_once_after_exact_eof_close_and_exits() {
    let (mut gate, mut owners, _, _) = fixture();
    assert_eq!(
        gate.publish(owners.each_mut(), || NOW, || false),
        Ok(OUTPUTS)
    );
    assert!(owners.iter().all(|owner| owner.custody == Custody::Closed));
    assert_consumed(&mut gate, &mut owners);
}

#[test]
fn refuses_wrong_stale_duplicate_short_trailing_and_missing_done() {
    let (_, owners, lane, schedule) = fixture();
    let original = owners[1].bytes.get_ref();
    let wrong_lane = LaneContext::new(
        Context {
            operation: [12; 32],
            ..CONTEXT
        },
        [4; 32],
        [5; 32],
    )
    .unwrap();
    let client = pins()[1];
    let altered = |pin, lane, output| record(pin, lane, &schedule, output, NOW).unwrap().to_vec();
    for bad in [
        owners[0].bytes.get_ref().clone(),
        altered(
            ExpectedRole {
                issuance: [13; 32],
                ..client
            },
            &lane,
            OUTPUTS[1],
        ),
        altered(client, &wrong_lane, OUTPUTS[1]),
        altered(client, &lane, *b"swapped!"),
        [original.as_slice(), original.as_slice()].concat(),
        original[..DONE_BYTES - 1].to_vec(),
        [original.as_slice(), b"!"].concat(),
        Vec::new(),
    ] {
        let (mut gate, mut owners, _, _) = fixture();
        owners[1].bytes = Cursor::new(bad);
        assert_eq!(
            gate.publish(owners.each_mut(), || NOW, || false),
            Err(Fault::Done)
        );
        assert_consumed(&mut gate, &mut owners);
    }
}

#[test]
fn full_record_without_eof_is_not_done() {
    let (mut gate, mut owners, _, _) = fixture();
    owners[1].withhold_eof = true;
    assert_eq!(
        gate.publish(owners.each_mut(), || NOW, || false),
        Err(Fault::Done)
    );
    assert_consumed(&mut gate, &mut owners);
}

#[test]
fn late_uncertain_close_or_bad_exit_releases_neither_output() {
    let (mut gate, mut owners, _, _) = fixture();
    owners[1].fail_close = true;
    assert_eq!(
        gate.publish(owners.each_mut(), || NOW, || false),
        Err(Fault::Close)
    );
    assert_eq!(owners[0].custody, Custody::Closed);
    assert_eq!(owners[1].custody, Custody::Unknown);
    assert_consumed(&mut gate, &mut owners);
    assert_eq!(owners[1].custody, Custody::Unknown);

    for bad_exit in [None, Some((CHILDREN[0], 0)), Some((CHILDREN[1], 1))] {
        let (mut gate, mut owners, _, _) = fixture();
        owners[1].exit = bad_exit;
        assert_eq!(
            gate.publish(owners.each_mut(), || NOW, || false),
            Err(Fault::Exit)
        );
        assert_consumed(&mut gate, &mut owners);
    }
}

#[test]
fn expiry_and_cancellation_at_final_barrier_consume_attempt() {
    // Each stream takes six reads for 40 bytes plus one EOF read.
    const EOF_POLLS: usize = 2 * (DONE_BYTES.div_ceil(7) + 1);
    for (expire, fault) in [(true, Fault::Expired), (false, Fault::Cancelled)] {
        let (mut gate, mut owners, _, _) = fixture();
        let polls = Cell::new(0);
        assert_eq!(
            gate.publish(
                owners.each_mut(),
                || if expire && polls.get() > EOF_POLLS {
                    EXPIRES
                } else {
                    NOW
                },
                || {
                    polls.set(polls.get() + 1);
                    !expire && polls.get() > EOF_POLLS
                },
            ),
            Err(fault)
        );
        assert!(owners
            .iter()
            .all(|owner| owner.bytes.position() == DONE_BYTES as u64));
        assert_consumed(&mut gate, &mut owners);
    }
}
