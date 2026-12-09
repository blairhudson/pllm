//! Generated Qwen-width row, with two independently held evaluator sockets.
//! Test-only terminal files are separate from both protocol links.
use super::*;
use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    net::Shutdown,
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
};

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Full;
const EXCHANGES: usize = 3 * WIDTH.div_ceil(MAX_LANES) + 1;
const SUCCESS: &str = "complete";
const LATE: &str = "late-disconnect";
const REPEAT: &str = "repeated-ready";
const FOREIGN: &str = "foreign-ready";

fn row<'p>(source: &'p TiledProjection<'_>) -> ProjectionRow<'p, 'p> {
    source
        .row(
            POSITION.session,
            POSITION.first_tensor_index,
            LAYOUT,
            MATERIAL,
        )
        .unwrap()
}

fn timed(stream: UnixStream) -> UnixStream {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream
}

fn receive(stream: &mut UnixStream, bytes: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    let mut result = Zeroizing::new(vec![0; bytes]);
    stream.read_exact(&mut result)?;
    Ok(result)
}

fn read_control(mut stream: &UnixStream, frame: &mut ControlFrame) -> Result<(), Error> {
    stream.read_exact(frame).map_err(|_| Error::Context)?;
    // These bound one-row links carry exactly one control per direction.
    // Half-close prevents trailing records (or scalar data) at the boundary.
    if stream.read(&mut [0]).map_err(|_| Error::Context)? != 0 {
        return Err(Error::Context);
    }
    Ok(())
}

fn exchange(
    peer: &mut UnixStream,
    role: u8,
    bytes: &[u8],
    expected: usize,
) -> io::Result<Zeroizing<Vec<u8>>> {
    if role == 0 {
        peer.write_all(bytes)?;
    }
    let incoming = receive(peer, expected)?;
    if role == 1 {
        peer.write_all(bytes)?;
    }
    Ok(incoming)
}

fn issue_projection(row: &mut ProjectionRow<'_, '_>, sockets: &mut [UnixStream; 2]) {
    let (context, lanes) = row.next_tile().unwrap();
    let (mut client, parties) =
        issue_reference_with_material(context, lanes, LAYOUT, MATERIAL).unwrap();
    let (input, correction) = row.prepare_next(&mut client, &[0], &[0]).unwrap();
    for (socket, party) in sockets.iter_mut().zip(parties) {
        socket
            .write_all(&transport::export_party(party).unwrap())
            .unwrap();
        socket.write_all(&correction).unwrap();
        socket.write_all(&input).unwrap();
    }
}

fn evaluate_projection(
    row: &mut ProjectionRow<'_, '_>,
    role: u8,
    dealer: &mut UnixStream,
    peer: &mut UnixStream,
) {
    let (context, lanes) = row.next_tile().unwrap();
    let sizes = transport::material_packet_bytes(lanes, LAYOUT, MATERIAL).unwrap();
    let material = receive(dealer, sizes[usize::from(role)]).unwrap();
    let mut party =
        transport::import_party_with_material(&material, context, lanes, LAYOUT, role, MATERIAL)
            .unwrap();
    let correction = receive(dealer, frame_bytes(WIDTH).unwrap()).unwrap();
    let masked_input = receive(
        dealer,
        transport::PACKET_HEADER + (2 * lanes * usize::from(N)).div_ceil(8),
    )
    .unwrap();
    let mut frame = transport::start(&mut party, &masked_input).unwrap();
    loop {
        let incoming = exchange(peer, role, &frame, frame.len()).unwrap();
        match party.advance(&incoming).unwrap() {
            Step::Send(next) => frame = next,
            Step::Done(output) => {
                row.evaluate_next(output, &correction).unwrap();
                return;
            }
        }
    }
}

#[test]
#[ignore = "child entry point; run retained_width_896_cross_process"]
fn evaluator() {
    let Ok(role) = std::env::var("PLLM_RETAINED_ROLE") else {
        return;
    };
    let role = role.parse::<u8>().unwrap();
    let case = std::env::var("PLLM_RETAINED_CASE").unwrap();
    let hex = std::env::var("PLLM_RETAINED_ISSUANCE").unwrap();
    let issuance = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    let mut dealer = timed(UnixStream::from(
        io::stdin().as_fd().try_clone_to_owned().unwrap(),
    ));
    let mut peer = timed(UnixStream::from(
        io::stderr().as_fd().try_clone_to_owned().unwrap(),
    ));
    let coefficients = [0; WIDTH];
    let source = TiledProjection::new(1, WIDTH, &coefficients, 1, 1).unwrap();
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    let mut admission = Admission::new_channel(
        POSITION,
        &source,
        Principal::Evaluator(role),
        issuance,
        &budget,
    );
    let mut projected = row(&source);
    evaluate_projection(&mut projected, role, &mut dealer, &mut peer);
    let mut rounds = 0;
    let evaluated = admission.evaluate_channel(
        projected,
        role,
        |bytes| {
            dealer
                .read_exact(bytes)
                .map_err(|_| arithmetic::Error::Context)
        },
        |outgoing, expected| {
            rounds += 1;
            let incoming =
                exchange(&mut peer, role, outgoing, expected).map_err(|_| Error::Context)?;
            if case == LATE && role == 1 && rounds == EXCHANGES {
                // Final completion was sent, but this role will never send Ready.
                peer.shutdown(Shutdown::Both).unwrap();
                return Err(Error::Context);
            }
            Ok(incoming)
        },
    );
    assert_eq!(rounds, EXCHANGES);
    assert!(matches!(
        admission.evaluate_channel(
            row(&source),
            role,
            |_| panic!("replayed admission read material"),
            |_, _| panic!("replayed admission exchanged material")
        ),
        Err(Error::Consumed)
    ));
    let result = match evaluated {
        Ok((completed, ready)) => {
            let waiting = ready
                .send_on_channel(|frame| {
                    let mut frame = *frame;
                    if role == 1 && case == FOREIGN {
                        frame[9] ^= 1;
                    }
                    dealer.write_all(&frame).map_err(|_| Error::Context)?;
                    if role == 1 && case == REPEAT {
                        dealer.write_all(&frame).map_err(|_| Error::Context)?;
                    }
                    dealer.shutdown(Shutdown::Write).map_err(|_| Error::Context)
                })
                .unwrap();
            completed.into_channel_input(waiting, |frame| read_control(&dealer, frame))
        }
        Err(error) => {
            assert!(role == 1 && case == LATE);
            dealer.shutdown(Shutdown::Write).unwrap();
            Err(error)
        }
    };
    if case == SUCCESS {
        let input = result.unwrap();
        let mut staged = Zeroizing::new(Vec::with_capacity(WIDTH + 1));
        staged.push(*input.word);
        for tile in &input.floors.tiles {
            staged.extend_from_slice(tile.values());
        }
        drop(input);
        assert_eq!(budget.used_bytes(), 0);
        let mut oracle = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(std::env::var_os("PLLM_RETAINED_ORACLE").unwrap())
            .unwrap();
        for word in staged.iter() {
            oracle.write_all(&word.to_le_bytes()).unwrap();
        }
    } else {
        assert!(matches!(result, Err(Error::Context)));
        assert_eq!(budget.used_bytes(), 0);
    }
}

struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn retained_width_896_cross_process() {
    let executable = std::env::current_exe().unwrap();
    let (_, module) = module_path!().split_once("::").unwrap();
    let child_name = format!("{module}::evaluator");
    let coefficients = [0; WIDTH];
    let source = TiledProjection::new(1, WIDTH, &coefficients, 1, 1).unwrap();
    let low = -((BOUND << SHIFT) as i64);
    let high = (((BOUND + 1) << SHIFT) - 1) as i64;
    let residual = (0..WIDTH)
        .map(|index| [low, high, -4097, -1][index % 4])
        .collect::<Vec<_>>();
    for case in [SUCCESS, LATE, REPEAT, FOREIGN] {
        let oracle = tempfile::tempdir().unwrap();
        let paths = [0, 1].map(|role| oracle.path().join(role.to_string()));
        let mut issuance = [0; 32];
        getrandom::fill(&mut issuance).unwrap();
        let hex: String = issuance.iter().map(|byte| format!("{byte:02x}")).collect();
        let (a_peer, b_peer) = UnixStream::pair().unwrap();
        let [(left, mut left_worker), (right, mut right_worker)] =
            [(0, a_peer), (1, b_peer)].map(|(role, peer)| {
                let (dealer, evaluator) = UnixStream::pair().unwrap();
                let process = Command::new(&executable)
                    .args(["--ignored", "--exact", &child_name])
                    .env("PLLM_RETAINED_ROLE", role.to_string())
                    .env("PLLM_RETAINED_CASE", case)
                    .env("PLLM_RETAINED_ISSUANCE", &hex)
                    .env("PLLM_RETAINED_ORACLE", &paths[role])
                    .stdin(Stdio::from(OwnedFd::from(evaluator)))
                    .stderr(Stdio::from(OwnedFd::from(peer)))
                    .spawn()
                    .unwrap();
                (timed(dealer), Worker(process))
            });
        let mut projected = row(&source);
        let budget = arithmetic::Budget::new(64 << 20).unwrap();
        let mut admission =
            Admission::new_channel(POSITION, &source, Principal::Dealer, issuance, &budget);
        // Keep socket endpoints fixed to their role; no listener or reconnect
        // path can create another admission for this request.
        let mut sockets = [left, right];
        issue_projection(&mut projected, &mut sockets);
        let prepared = admission.prepare(projected, &residual).unwrap();
        assert!(matches!(
            admission.prepare(row(&source), &residual),
            Err(Error::Consumed)
        ));
        for socket in sockets.iter_mut() {
            socket.write_all(prepared.addend()).unwrap();
        }
        for tile in prepared.tiles() {
            for (role, socket) in sockets.iter_mut().enumerate() {
                socket.write_all(tile.floor[role].as_bytes()).unwrap();
                socket.write_all(tile.product[role].as_bytes()).unwrap();
            }
        }
        let mut permit_count = 0;
        let dealer = prepared.retire_packets().into_channel_input(
            |role, bytes| read_control(&sockets[usize::from(role)], bytes),
            |permits| {
                // Use the same fixed endpoints after both Ready records pass.
                for (mut socket, permit) in sockets.iter().zip(permits) {
                    socket.write_all(&permit).map_err(|_| Error::Context)?;
                    permit_count += 1;
                }
                Ok(())
            },
        );
        for socket in sockets {
            socket.shutdown(Shutdown::Write).unwrap();
        }
        for worker in [&mut left_worker, &mut right_worker] {
            assert!(
                worker.0.wait().unwrap().success(),
                "{case}: evaluator failed"
            );
        }
        if case == SUCCESS {
            assert_eq!(permit_count, 2);
            check_terminal_oracle(dealer.unwrap(), paths, &residual);
        } else {
            assert!(matches!(dealer, Err(Error::Context)), "{case}");
            assert_eq!(permit_count, 0, "{case}");
            assert!(
                paths.iter().all(|path| !path.exists()),
                "{case}: partial result"
            );
        }
        assert_eq!(budget.used_bytes(), 0, "{case}: dealer reservations");
    }
}

fn check_terminal_oracle(
    dealer: DealerInput<'_>,
    paths: [std::path::PathBuf; 2],
    residual: &[i64],
) {
    let floors: Vec<_> = residual.iter().map(|x| x.div_euclid(1 << SHIFT)).collect();
    let energy = GUARD + floors.iter().map(|x| (x * x) as u64).sum::<u64>();
    assert_eq!(
        dealer
            .floors
            .tiles
            .iter()
            .map(|tile| tile.values().len())
            .sum::<usize>(),
        WIDTH
    );
    for path in paths {
        let bytes = Zeroizing::new(fs::read(path).unwrap());
        assert_eq!(bytes.len(), (WIDTH + 1) * 8);
        let mut words = bytes
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()));
        assert_eq!(
            words.next().unwrap().wrapping_sub(*dealer.mask) & (RING - 1),
            energy
        );
        let masks = dealer.floors.tiles.iter().flat_map(|tile| tile.values());
        for ((word, mask), floor) in words.zip(masks).zip(&floors) {
            assert_eq!(
                signed(word.wrapping_sub(*mask) & (RING - 1), OUTPUT_BITS),
                *floor
            );
        }
    }
}
