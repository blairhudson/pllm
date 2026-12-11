//! Local issuer policy and process conformance for one generated Qwen row.
use super::super::tests::{pin, position};
use super::*;
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    os::fd::{AsFd, OwnedFd},
    path::Path,
    process::{Child, Command, Stdio},
    time::Duration,
};

mod rmsnorm;
mod tiled;

const MEMORY: usize = 64 << 20;
const Q24: i64 = 1 << 24;
const Q12: i64 = 1 << 12;
const FLOOR_ENERGY: &str = "floor-energy";
const INTERVAL: &str = "interval";
const LATE: &str = "late-receipt";
const RMSNORM: &str = "rmsnorm";
const GAMMA_LATE: &str = "gamma-late-receipt";
const WRONG_PIN: &str = "wrong-pin";
const WRONG_ROLE: &str = "wrong-role";
const SHORT: &str = "projection-preflight-short";
const PAIR: &str = "post-norm-pair";
const PAIR_SOURCE: &str = "post-norm-pair-source";
const PAIR_ROW: &str = "post-norm-pair-row";
const PAIR_ROLE: &str = "post-norm-pair-role";
const PAIR_REISSUE: &str = "post-norm-pair-reissue";
const PAIR_REPLAY: &str = "post-norm-pair-replay";
const PAIR_LATE: &str = "post-norm-pair-late";
const PAIR_SHORT: &str = "post-norm-pair-short";
const PAIR_TERMINAL_LOSS: &str = "post-norm-pair-terminal-loss";
const PAIR_SUCCESSOR: &str = "post-norm-pair-successor";
const PAIR_ACK_LOSS: &str = "post-norm-pair-ack-loss";
const PAIR_ACK_ROLE: &str = "post-norm-pair-ack-role";
const PAIR_ACK_BINDING: &str = "post-norm-pair-ack-binding";
const PAIR_ADMIT_LOSS: &str = "post-norm-pair-admit-delivery-loss";

fn successor_case(case: &str) -> bool {
    matches!(
        case,
        PAIR_SUCCESSOR | PAIR_ACK_LOSS | PAIR_ACK_ROLE | PAIR_ACK_BINDING | PAIR_ADMIT_LOSS
    ) || mock_pair::Case::from_name(case).is_some()
}
const TERMINAL: u8 = 9;
const GATE: [i64; 2] = [Q24, 0];
const UP: [i64; 2] = [Q24, Q24 / 2];

fn weights() -> [u64; WIDTH * 2] {
    std::array::from_fn(|i| match i % 4 {
        0 => Q12 as u64,
        2 => (-Q12) as u64 & mask(N),
        _ => 0,
    })
}

#[test]
fn generated_pair_successor_waits_for_both_acknowledged_deliveries() {
    for case in [
        PAIR_SUCCESSOR,
        PAIR_ACK_LOSS,
        PAIR_ACK_ROLE,
        PAIR_ACK_BINDING,
        PAIR_ADMIT_LOSS,
    ] {
        run_pair(case, None);
    }
}

#[test]
fn generated_pair_successor_imports_one_opaque_mock_token_per_role() {
    let stale = run_pair("post-norm-pair-mock-success", None).unwrap();
    for fault in [
        "stale-ack",
        "descriptor",
        "certificate",
        "deadline",
        "second-admit",
        "malformed-delivered",
        "swapped-token",
        "altered-payload",
    ] {
        run_pair(
            &format!("post-norm-pair-mock-{fault}"),
            (fault == "stale-ack").then_some(stale),
        );
    }
}

#[test]
fn generated_pair_successor_requires_both_import_receipts() {
    let stale = run_pair("post-norm-pair-mock-receipt-success", None).unwrap();
    for fault in [
        "wrong-role",
        "retagged",
        "lost",
        "stale",
        "duplicate",
        "expired",
    ] {
        run_pair(
            &format!("post-norm-pair-mock-receipt-{fault}"),
            (fault == "stale").then_some(stale),
        );
    }
}

fn residual() -> [i64; WIDTH] {
    // Independent Decimal SiLU table: at gate=1 and up=1 the projected
    // Q24 contribution is ±2995*4096. The second coefficient is zero.
    std::array::from_fn(|i| {
        let sign = if i % 2 == 0 { 1 } else { -1 };
        [-4097, -1, 4095, 4096][i % 4] - sign * 2995 * Q12
    })
}

fn schedule(projection: &TiledProjection<'_>, issuance: [u8; 32]) -> Schedule {
    let position = position();
    Schedule {
        position,
        pin: pin(projection, position),
        issuance,
        next: interval_position(issuance),
    }
}

fn interval_position(issuance: [u8; 32]) -> IntervalPosition {
    IntervalPosition {
        issuance: Sha256::new()
            .chain_update(b"generated-width-896-process/interval/v1")
            .chain_update(issuance)
            .finalize()
            .into(),
        exponent_wire: [22; 32],
        multiplier_wire: [23; 32],
    }
}

fn prepare<'b>(dealer: Dealer<'_, '_, 'b>, inputs: Inputs<'_>) -> Result<DealerReady<'b>, Error> {
    // No asserted digest is used as source authority. The local trusted
    // issuer compares the immutable inputs it will use with its own fixture.
    if inputs.gate != GATE || inputs.up != UP || inputs.residual != residual() {
        return Err(Error::Context);
    }
    dealer.prepare(inputs)
}

fn take<T>(attempt: &mut Option<T>) -> Result<T, Error> {
    attempt.take().ok_or(Error::Consumed)
}

fn fresh() -> [u8; 32] {
    let mut issuance = [0; 32];
    getrandom::fill(&mut issuance).unwrap();
    issuance
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

fn is_preflight_fault(case: &str) -> bool {
    matches!(case, WRONG_PIN | WRONG_ROLE | SHORT)
}

#[test]
#[ignore = "child entry point; run generated_width_896_cross_process"]
fn generated_evaluator() {
    let Ok(role) = std::env::var("PLLM_GENERATED_ROW_ROLE") else {
        return;
    };
    let role: u8 = role.parse().unwrap();
    let case = std::env::var("PLLM_GENERATED_ROW_CASE").unwrap();
    let hex = std::env::var("PLLM_GENERATED_ROW_ISSUANCE").unwrap();
    let issuance = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    let weights = weights();
    let projection = TiledProjection::new(2, WIDTH, &weights, 1, 1).unwrap();
    let mut schedule = schedule(&projection, issuance);
    let dealer = UnixStream::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
    let peer = UnixStream::from(io::stderr().as_fd().try_clone_to_owned().unwrap());
    let mut link = Link::new(dealer, role);
    link.mock_pair = mock_pair::Case::from_name(&case);
    link.lose_receipt = match (role, case.as_str()) {
        (1, LATE) => Some(b"PLLMIS01"),
        (1, GAMMA_LATE) => Some(b"PLLMGS01"),
        (1, PAIR_LATE) => Some(b"PLLMUS01"),
        (1, PAIR_ACK_LOSS) => Some(b"PLLMUA01"),
        (1, PAIR_ADMIT_LOSS) => Some(b"PLLMUV01"),
        _ => None,
    };
    link.corrupt_ack_byte = match (role, case.as_str()) {
        (1, PAIR_ACK_ROLE) => Some(8),
        (1, PAIR_ACK_BINDING) => Some(9),
        _ => None,
    };
    let wrong_pin = case == WRONG_PIN && role == 1;
    if wrong_pin {
        schedule.pin.commitment[0] ^= 1;
    }
    let budget = arithmetic::Budget::new(if case == SHORT && role == 1 {
        4096
    } else {
        MEMORY
    })
    .unwrap();
    let deadline = deadline();
    let admission = Evaluator::new(
        schedule,
        &projection,
        if case == WRONG_ROLE && role == 1 {
            0
        } else {
            role
        },
        link,
        peer,
        &budget,
        deadline,
    );
    if is_preflight_fault(&case) && role == 1 {
        assert!(matches!(
            (case.as_str(), admission),
            (SHORT, Err(Error::Resource)) | (WRONG_PIN | WRONG_ROLE, Err(Error::Context))
        ));
    } else {
        let mut attempt = Some(admission.unwrap());
        let staged = take(&mut attempt).unwrap().stage();
        assert!(matches!(take(&mut attempt), Err(Error::Consumed)));
        if is_preflight_fault(&case) {
            assert!(matches!(staged, Err(Error::Context)));
        } else {
            let (mut row, mut peer, next) = staged.unwrap();
            assert!(budget.used_bytes() > 0);
            if case == FLOOR_ENERGY {
                let mut marker = [0];
                row.link.read_material(&mut marker, deadline).unwrap();
                assert_eq!(marker, [TERMINAL]);
                write_oracle(
                    std::iter::once(&*row.input.word)
                        .chain(row.input.floors.tiles.iter().flat_map(|tile| tile.values())),
                );
            } else if matches!(case.as_str(), RMSNORM | GAMMA_LATE) {
                let output =
                    rmsnorm::evaluate(row, &mut peer, schedule.into(), &budget, case == RMSNORM)
                        .unwrap();
                if let Some(words) = output {
                    write_oracle(words.iter());
                }
            } else if case.starts_with(PAIR) {
                rmsnorm::evaluate_pair(row, &mut peer, schedule.into(), &budget, &case).unwrap();
            } else {
                let pending = row
                    .read_interval(next)
                    .unwrap()
                    .evaluate(&mut peer, Peer::exchange)
                    .unwrap()
                    .stage()
                    .unwrap();
                assert!(budget.used_bytes() > 0);
                if case == INTERVAL {
                    let (values, width) = pending.terminal_oracle(TERMINAL).unwrap();
                    assert_eq!(width, WIDTH);
                    write_oracle(&values);
                } else {
                    assert_eq!(case, LATE);
                    pending.wait_for_retirement().unwrap();
                    assert!(
                        !Path::new(&std::env::var_os("PLLM_GENERATED_ROW_ORACLE").unwrap())
                            .exists()
                    );
                }
            }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn generated_post_norm_pair_permit_binds_bilateral_owners() {
    run_pair(PAIR, None);
}

#[test]
fn generated_post_norm_pair_permit_refuses_before_issue() {
    let stale = run_pair(PAIR, None);
    for case in [
        PAIR_SOURCE,
        PAIR_ROW,
        PAIR_ROLE,
        PAIR_REISSUE,
        PAIR_REPLAY,
        PAIR_LATE,
    ] {
        run_pair(case, (case == PAIR_REPLAY).then_some(stale.unwrap()));
    }
}

#[test]
fn generated_post_norm_pair_permit_reserves_before_scan() {
    run_pair(PAIR_SHORT, None);
}

#[test]
fn generated_post_norm_pair_permit_second_terminal_send_loss() {
    run_pair(PAIR_TERMINAL_LOSS, None);
}

fn run_pair(case: &str, stale: Option<ControlFrame>) -> Option<ControlFrame> {
    use mock_pair::Case;
    let mock = Case::from_name(case);
    let weights = weights();
    let projection = TiledProjection::new(2, WIDTH, &weights, 1, 1).unwrap();
    let budget = arithmetic::Budget::new(MEMORY).unwrap();
    let issuance = fresh();
    let schedule = schedule(&projection, issuance);
    let (d0, e0) = UnixStream::pair().unwrap();
    let (d1, e1) = UnixStream::pair().unwrap();
    let (p0, p1) = UnixStream::pair().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let paths = [0, 1].map(|role| dir.path().join(format!("oracle-{role}")));
    let trace = Rc::new(Trace::default());
    let links = [(d0, 0), (d1, 1)].map(|(socket, role)| Link {
        trace: trace.clone(),
        replay_pair_ready: if role == 1 && mock.is_none() {
            stale
        } else {
            None
        },
        stale_ack: if role == 1 && mock == Some(Case::StaleAck) {
            stale
        } else {
            None
        },
        stale_imported: if role == 1 && mock == Some(Case::ReceiptStale) {
            stale
        } else {
            None
        },
        mock_pair: mock,
        lose_pair_terminal: role == 1 && case == PAIR_TERMINAL_LOSS,
        ..Link::new(socket, role)
    });
    let deadline = deadline();
    let ready = prepare(
        Dealer::new(schedule, &projection, links, &budget, deadline).unwrap(),
        Inputs {
            gate: &GATE,
            up: &UP,
            residual: &residual(),
        },
    )
    .unwrap();
    let mut workers = [
        Worker::spawn(0, case, issuance, &paths[0], e0, p0),
        Worker::spawn(1, case, issuance, &paths[1], e1, p1),
    ];
    let reissued = case == PAIR_REISSUE;
    let gamma = rmsnorm::issue_gamma(
        ready.accept_row().unwrap(),
        schedule.into(),
        &budget,
        reissued,
    )
    .unwrap();
    assert_eq!(trace.gamma_receipts.get(), 0b11);
    assert!(paths.iter().all(|path| !path.exists()));
    let material_before = trace.sent_material.get();
    let short = (case == PAIR_SHORT).then(|| fill_pair_budget(&budget));
    let scanned = Cell::new(false);
    let retired = Cell::new(None);
    let callbacks = Cell::new(0);
    let result = if successor_case(case) {
        rmsnorm::issue_successor_stand_in(gamma, schedule.into(), &scanned, &retired, &|| {
            assert_eq!(trace.pair_ack.get(), 0b11);
            assert_eq!(trace.pair_delivered.get(), 0b11);
            assert_eq!(retired.get(), None);
            assert!(budget.used_bytes() > 3_584);
            callbacks.set(callbacks.get() + 1);
        })
        .map(|()| None)
    } else {
        rmsnorm::issue_pair(gamma, schedule.into(), reissued, &scanned, &retired).map(Some)
    };
    drop(short);
    assert_eq!(scanned.get(), case != PAIR_SHORT, "{case}: dealer scan");
    if matches!(case, PAIR | PAIR_LATE | PAIR_TERMINAL_LOSS) || successor_case(case) {
        assert_eq!(retired.get(), Some(true), "{case}: dealer retirement");
    }
    let (ready, grants, staged) = match case {
        PAIR | PAIR_TERMINAL_LOSS => (0b11, 0b11, 0b11),
        PAIR_LATE => (0b11, 0b11, 0b01),
        PAIR_REPLAY => (0b11, 0, 0),
        PAIR_SHORT => (0, 0, 0),
        case if successor_case(case) => (0b11, 0b11, 0b11),
        _ => (0b01, 0, 0),
    };
    assert_eq!(trace.pair_ready.get(), ready, "{case}");
    assert_eq!(trace.pair_grants.get(), grants, "{case}");
    assert_eq!(trace.pair_staged.get(), staged, "{case}");
    assert_eq!(
        trace.sent_material.get() - material_before,
        match case {
            PAIR => 2,
            PAIR_TERMINAL_LOSS => 1,
            _ => 0,
        }
    );
    for worker in &mut workers {
        worker.reap(deadline, case);
    }
    if case == PAIR {
        let masks = result.unwrap().unwrap();
        let words = read_oracles::<2>(&paths);
        let q24 = std::array::from_fn(|i| {
            signed(
                words[i].wrapping_sub(masks[i]) & mask(OUTPUT_BITS),
                OUTPUT_BITS,
            )
        });
        assert_eq!(q24, [-30_688, -214_816]);
        assert_eq!(q24.map(|dot| dot.div_euclid(Q12)), [-8, -53]);
    } else if let Some(mock) = mock {
        assert_eq!(trace.pair_final.get(), 0b11);
        let (acks, admits, delivered, entries, tokens) = match mock {
            case if case.uses_receipts() => (0b11, 0b11, 0b11, 1, 0b11),
            Case::Success | Case::SwappedToken | Case::AlteredPayload => {
                (0b11, 0b11, 0b11, 1, 0b11)
            }
            Case::StaleAck => (0b11, 0, 0, 0, 0),
            Case::Descriptor | Case::Certificate | Case::Deadline => (0b01, 0, 0, 0, 0),
            Case::SecondAdmit => (0b11, 0b01, 0, 0, 0),
            Case::MalformedDelivered => (0b11, 0b11, 0b01, 0, 0),
            _ => unreachable!(),
        };
        assert_eq!(trace.pair_ack.get(), acks, "{case}");
        assert_eq!(trace.pair_admit.get(), admits, "{case}");
        assert_eq!(trace.pair_delivered.get(), delivered, "{case}");
        assert_eq!(trace.mock_delivery.get(), tokens, "{case}");
        assert_eq!(callbacks.get(), entries, "{case}");
        if mock.uses_receipts() {
            let success = mock == Case::ReceiptSuccess;
            assert_eq!(trace.mock_imported.get(), if success { 0b11 } else { 0b01 });
            assert_eq!(trace.mock_marker.get(), u8::from(success));
            assert!(trace.mock_release_entered.get());
            if success {
                assert!(matches!(result, Ok(None)), "{case}");
            } else {
                assert!(matches!(result, Err(Error::Context)), "{case}");
            }
        } else if entries == 1 {
            assert!(matches!(result, Ok(None)), "{case}");
        } else {
            assert!(matches!(result, Err(Error::Context)), "{case}");
        }
        assert!(paths.iter().all(|path| !path.exists()));
    } else if successor_case(case) {
        assert_eq!(trace.pair_final.get(), 0b11);
        let (acks, admits, delivered, entries) = match case {
            PAIR_SUCCESSOR => (0b11, 0b11, 0b11, 1),
            PAIR_ADMIT_LOSS => (0b11, 0b11, 0b01, 0),
            PAIR_ACK_LOSS => (0b01, 0, 0, 0),
            _ => (0b11, 0, 0, 0), // Second frame arrived but failed validation.
        };
        assert_eq!(trace.pair_ack.get(), acks);
        assert_eq!(trace.pair_admit.get(), admits);
        assert_eq!(trace.pair_delivered.get(), delivered);
        assert_eq!(callbacks.get(), entries);
        if entries == 1 {
            assert!(result.unwrap().is_none());
        } else {
            assert!(matches!(result, Err(Error::Context)));
        }
        assert!(paths.iter().all(|path| !path.exists()));
    } else if case == PAIR_TERMINAL_LOSS {
        // Role 0 can emit its common masked words, but role 1 emits nothing
        // and the dealer error withholds the masks needed to publish a result.
        assert!(matches!(result, Err(Error::Context)));
        assert_eq!(fs::metadata(&paths[0]).unwrap().len(), 16);
        assert!(!paths[1].exists());
    } else {
        if case == PAIR_SHORT {
            assert!(matches!(result, Err(Error::Resource)));
        } else {
            assert!(matches!(result, Err(Error::Context)), "{case}");
        }
        assert!(paths.iter().all(|path| !path.exists()), "{case}");
    }
    assert_eq!(budget.used_bytes(), 0, "{case}: dealer retained a charge");
    if mock.is_some_and(Case::uses_receipts) {
        trace.right_imported.get()
    } else if mock.is_some() {
        trace.right_ack.get()
    } else {
        trace.right_pair_ready.get()
    }
}

fn fill_pair_budget(budget: &arithmetic::Budget) -> crate::shared_allocation::Lease<'_> {
    // Allow gamma to finish, then leave fewer bytes than the packed rows alone.
    budget
        .reserve(MEMORY - budget.used_bytes() - 3_583)
        .unwrap()
}

fn write_oracle<'a>(words: impl IntoIterator<Item = &'a u64>) {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(std::env::var_os("PLLM_GENERATED_ROW_ORACLE").unwrap())
        .unwrap();
    for word in words {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
}

struct Worker(Child);

impl Worker {
    fn spawn(
        role: u8,
        case: &str,
        issuance: [u8; 32],
        oracle: &Path,
        dealer: UnixStream,
        peer: UnixStream,
    ) -> Self {
        let hex = issuance
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let test = concat!(module_path!(), "::generated_evaluator")
            .split_once("::")
            .unwrap()
            .1;
        Self(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--ignored", "--nocapture"])
                .env("PLLM_GENERATED_ROW_ROLE", role.to_string())
                .env("PLLM_GENERATED_ROW_CASE", case)
                .env("PLLM_GENERATED_ROW_ISSUANCE", hex)
                .env("PLLM_GENERATED_ROW_ORACLE", oracle)
                .stdin(Stdio::from(OwnedFd::from(dealer)))
                .stderr(Stdio::from(OwnedFd::from(peer)))
                .spawn()
                .unwrap(),
        )
    }

    fn reap(&mut self, deadline: Instant, case: &str) {
        while Instant::now() < deadline {
            if let Some(status) = self.0.try_wait().unwrap() {
                assert!(status.success(), "{case}: evaluator exited with {status}");
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("{case}: evaluator did not retire");
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn read_oracles<const WORDS: usize>(paths: &[std::path::PathBuf; 2]) -> [u64; WORDS] {
    let [left, right] = paths.each_ref().map(|path| fs::read(path).unwrap());
    assert_eq!(left, right);
    assert_eq!(left.len(), WORDS * size_of::<u64>());
    std::array::from_fn(|i| u64::from_le_bytes(left[8 * i..][..8].try_into().unwrap()))
}

#[test]
fn generated_width_896_cross_process() {
    let weights = weights();
    let projection = TiledProjection::new(2, WIDTH, &weights, 1, 1).unwrap();
    let residual = residual();
    for case in [
        FLOOR_ENERGY,
        INTERVAL,
        LATE,
        RMSNORM,
        GAMMA_LATE,
        WRONG_PIN,
        WRONG_ROLE,
        SHORT,
    ] {
        let budget = arithmetic::Budget::new(MEMORY).unwrap();
        let issuance = fresh();
        let schedule = schedule(&projection, issuance);
        let (d0, e0) = UnixStream::pair().unwrap();
        let (d1, e1) = UnixStream::pair().unwrap();
        let (p0, p1) = UnixStream::pair().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let paths = [0, 1].map(|role| dir.path().join(format!("oracle-{role}")));
        let trace = Rc::new(Trace::default());
        let links = [(d0, 0), (d1, 1)].map(|(socket, role)| Link {
            trace: trace.clone(),
            ..Link::new(socket, role)
        });
        let deadline = deadline();
        let dealer = Dealer::new(schedule, &projection, links, &budget, deadline).unwrap();
        let mut attempt = Some(dealer);
        let ready = prepare(
            take(&mut attempt).unwrap(),
            Inputs {
                gate: &GATE,
                up: &UP,
                residual: &residual,
            },
        )
        .unwrap();
        assert!(matches!(take(&mut attempt), Err(Error::Consumed)));
        assert!(budget.used_bytes() > 0);
        assert_eq!(trace.sent_material.get(), 0);
        let mut workers = [
            Worker::spawn(0, case, issuance, &paths[0], e0, p0),
            Worker::spawn(1, case, issuance, &paths[1], e1, p1),
        ];
        let pair = ready.accept_row();
        if is_preflight_fault(case) {
            assert!(matches!(pair, Err(Error::Context)));
            assert_eq!(trace.sent_material.get(), 0);
        } else if case == FLOOR_ENERGY {
            let mut pair = pair.unwrap();
            assert!(budget.used_bytes() > 0);
            for link in &mut pair.continuations {
                link.send_material(&[TERMINAL], deadline).unwrap();
            }
            for worker in &mut workers {
                worker.reap(deadline, case);
            }
            let words = read_oracles::<{ WIDTH + 1 }>(&paths);
            for (i, (word, floor_mask)) in words[1..]
                .iter()
                .zip(
                    pair.dealer
                        .floors
                        .tiles
                        .iter()
                        .flat_map(|tile| tile.values()),
                )
                .enumerate()
            {
                let actual = signed(word.wrapping_sub(*floor_mask) & (RING - 1), OUTPUT_BITS);
                assert_eq!(actual, [-2, -1, 0, 1][i % 4]);
            }
            assert_eq!(
                words[0].wrapping_sub(*pair.dealer.mask) & (RING - 1),
                16_376
            );
        } else if matches!(case, RMSNORM | GAMMA_LATE) {
            let result = rmsnorm::issue(pair.unwrap(), schedule.into(), &budget);
            assert!(paths.iter().all(|path| !path.exists()));
            assert_eq!(trace.interval_receipts.get(), 2);
            if case == RMSNORM {
                let mut accepted = result.unwrap();
                assert_eq!(trace.gamma_receipts.get(), 0b11);
                assert!(budget.used_bytes() > 0);
                let masks = accepted.terminal_oracle(TERMINAL).unwrap();
                for worker in &mut workers {
                    worker.reap(deadline, case);
                }
                rmsnorm::compare(read_oracles::<WIDTH>(&paths), &masks);
                accepted.retire();
            } else {
                assert!(matches!(result, Err(Error::Context)));
                assert_eq!(trace.gamma_receipts.get(), 0b01);
            }
        } else {
            let mut interval = pair.unwrap().issue_interval(schedule.next).unwrap();
            let accepted = interval.accept();
            assert!(matches!(interval.accept(), Err(Error::Consumed)));
            if case == INTERVAL {
                let mut accepted = accepted.unwrap();
                assert_eq!(trace.interval_receipts.get(), 2);
                assert!(budget.used_bytes() > 0);
                accepted.notify_terminal_oracle(TERMINAL).unwrap();
                for worker in &mut workers {
                    worker.reap(deadline, case);
                }
                let words = read_oracles::<2>(&paths);
                let masks = accepted.oracle_masks();
                let actual =
                    std::array::from_fn(|i| words[i].wrapping_sub(masks[i]) & mask([13, 50][i]));
                assert_eq!(actual, [13, 1 << 36]);
                accepted.retire();
            } else {
                assert!(matches!(accepted, Err(Error::Context)));
                assert_eq!(trace.interval_receipts.get(), 1);
            }
        }
        assert_eq!(budget.used_bytes(), 0, "{case}: dealer retained a charge");
        for worker in &mut workers {
            worker.reap(deadline, case);
        }
        if !matches!(case, FLOOR_ENERGY | INTERVAL | RMSNORM) {
            assert!(
                paths.iter().all(|path| !path.exists()),
                "{case}: released output"
            );
        }
    }
}

#[test]
fn generated_width_896_rejects_foreign_inputs_without_material_io() {
    let weights = weights();
    let projection = TiledProjection::new(2, WIDTH, &weights, 1, 1).unwrap();
    let residual = residual();
    let mut reordered = residual;
    reordered.swap(0, 1);
    let budget = arithmetic::Budget::new(MEMORY).unwrap();
    for inputs in [
        Inputs {
            gate: &[0, Q24],
            up: &UP,
            residual: &residual,
        },
        Inputs {
            gate: &GATE,
            up: &[Q24, 0],
            residual: &residual,
        },
        Inputs {
            gate: &GATE,
            up: &UP,
            residual: &reordered,
        },
    ] {
        let (d0, mut e0) = UnixStream::pair().unwrap();
        let (d1, mut e1) = UnixStream::pair().unwrap();
        let links = [Link::new(d0, 0), Link::new(d1, 1)];
        let schedule = schedule(&projection, fresh());
        let dealer = Dealer::new(schedule, &projection, links, &budget, deadline()).unwrap();
        let mut attempt = Some(dealer);
        assert!(matches!(
            prepare(take(&mut attempt).unwrap(), inputs),
            Err(Error::Context)
        ));
        assert!(matches!(take(&mut attempt), Err(Error::Consumed)));
        for endpoint in [&mut e0, &mut e1] {
            assert_eq!(endpoint.read(&mut [0]).unwrap(), 0);
        }
        assert_eq!(budget.used_bytes(), 0);
    }
}
