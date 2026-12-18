//! Generated Q12/Q24 experiment with public weights and a separate trusted
//! offline dealer. Non-colluding, honest-but-curious roles; local orchestration
//! and framing checks, no authenticated deployment or prepared-runtime bridge.
use super::*;
use std::{
    io::{Read, Write},
    os::unix::net::UnixStream,
    thread,
    time::{Duration, Instant},
};

const INPUT: usize = 4;
const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Seeded;
const X_MASK: &[u8; 8] = b"PLLMSMX1";
const X_MASKED: &[u8; 8] = b"PLLMSMX2";
const GATE_CORRECTION: &[u8; 8] = b"PLLMSMG1";
const GATE_MASK: &[u8; 8] = b"PLLMSMG2";
const GATE_RETURN: &[u8; 8] = b"PLLMSMG3";
const NONLINEAR_MASK: &[u8; 8] = b"PLLMSMG4";
const FINAL_MASK: &[u8; 8] = b"PLLMSMR1";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    ClientReturn,
    Private,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    None,
    GateBinding,
    LatePeer,
}

#[derive(Default)]
pub struct Traffic {
    pub client_to_roles: usize,
    pub roles_to_client: usize,
    pub dealer_to_client: usize,
    pub dealer_to_roles: usize,
    pub nonlinear_role_material: usize,
    pub peer: usize,
}

pub struct Report {
    pub output: Vec<Vec<i64>>,
    pub traffic: Traffic,
    pub logical_peer_exchanges: usize,
    pub sequential_peer_waits: usize,
    pub peak_channel_bytes_per_role: usize,
    pub staged_packet_bytes: usize,
    pub preparation_elapsed: Duration,
    pub online_elapsed: Duration,
    pub elapsed: Duration,
}

struct Fixture {
    lanes: usize,
    gate_up: Vec<u64>,
    down: Vec<u64>,
}

impl Fixture {
    fn new(lanes: usize) -> Self {
        let mut gate_up = Vec::with_capacity(lanes * 2 * INPUT);
        let mut down = Vec::with_capacity(lanes * INPUT);
        for lane in 0..lanes {
            let coefficients = match lane % 8 {
                0 => [[48 * 4096, 0, 0, 0], [-128 * 4096, 0, 0, 0]],
                1 => [[-48 * 4096, 0, 0, 0], [128 * 4096, 0, 0, 0]],
                2 => [[-16 * 4096, 1, 0, 0], [-7, 1, 0, 0]],
                3 => [[16 * 4096, -1, 0, 0], [13, -1, 0, 0]],
                4 => [[0, 1, 0, 0], [4096, 0, 0, 0]],
                5 => [[0, -1, 0, 0], [-4096, 0, 0, 0]],
                _ => [
                    [768 + lane as i64 % 61, -59, 31, 7],
                    [-8192, 7, 13 + lane as i64 % 31, -53],
                ],
            };
            gate_up.extend(coefficients.into_iter().flatten().map(ring));
        }
        for start in (0..lanes).step_by(MAX_LANES) {
            for output in 0..INPUT {
                for lane in start..(start + MAX_LANES).min(lanes) {
                    down.push(ring(((lane * 7 + output * 3) % 17) as i64 - 8));
                }
            }
        }
        Self {
            lanes,
            gate_up,
            down,
        }
    }

    // The trusted input owner admits abs(x_i) <= 4096 (Q12). This public L1
    // certificate bounds each exact dot in Q24 before mask issuance; it neither
    // trusts a worker's claimed bound nor tests a masked word for range.
    fn certify_gate_up(&self, input_bound: u64) -> Result<(), Error> {
        if self
            .gate_up
            .chunks_exact(INPUT)
            .enumerate()
            .any(|(i, row)| {
                let bound = if i % 2 == 0 { GATE_BOUND } else { UP_BOUND };
                let sum: u64 = row.iter().map(|&word| signed(word, N).unsigned_abs()).sum();
                u128::from(sum) * u128::from(input_bound) > (bound as u128) << 24
            })
        {
            return Err(Error::Domain);
        }
        Ok(())
    }

    fn project_gate_up(
        &self,
        lanes: Range<usize>,
        input: &[u64],
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        let columns = 2 * lanes.len();
        let geometry = MatrixGeometry::new(1, INPUT, columns, MatrixLayout::OutputInput)
            .map_err(|_| Error::Domain)?;
        let mut output = Zeroizing::new(vec![0; columns]);
        accumulate_resident(
            &self.gate_up[lanes.start * 2 * INPUT..lanes.end * 2 * INPUT],
            &[input],
            &mut [&mut output],
            geometry,
            &mut || false,
        )
        .map_err(|_| Error::Domain)?;
        Ok(output)
    }

    fn session(&self, projection: &TiledProjection<'_>) -> Result<[u8; 32], Error> {
        let mut nonce = [0; 32];
        getrandom::fill(&mut nonce).map_err(|_| Error::Randomness)?;
        let mut hash = Sha256::new()
            .chain_update(b"pllm.sigma.generated-mlp-island.v1\0")
            .chain_update(projection.digest)
            .chain_update(nonce);
        for word in &self.gate_up {
            hash.update(word.to_le_bytes());
        }
        Ok(hash.finalize().into())
    }
}

fn ring(word: i64) -> u64 {
    word as u64 & mask(N)
}

fn source(row: usize) -> [i64; INPUT] {
    if row % 2 == 0 {
        [4096, -1, 4095, -2049]
    } else {
        [-4096, 1, -4095, 2049]
    }
}

fn residual(row: usize) -> [i64; INPUT] {
    source(row).map(|word| word * 4096 + 17)
}

/// This ingress accepts only canonical ring-40 Q24 producer words whose mask
/// is the one installed at issuance. Production prepared uint32 residues cannot
/// use it: extending a wrapped word/mask separately loses the carry.
fn check_handoff(bits: u8, fraction: u8) -> Result<(), Error> {
    if (bits, fraction) == (N, 24) {
        Ok(())
    } else {
        Err(Error::Domain)
    }
}

type Packet = Zeroizing<Vec<u8>>;

fn packet(magic: &[u8; 8], binding: &[u8; 32], nonce: &[u8; 32], words: &[u64]) -> Packet {
    Zeroizing::new(frame(magic, binding, nonce, words))
}

struct GatePacket {
    binding: [u8; 32],
    nonce: [u8; 32],
    correction: Packet,
}

impl GatePacket {
    fn evaluate(
        &self,
        generated: &Fixture,
        lanes: Range<usize>,
        masked_x: &[u64],
    ) -> Result<Zeroizing<Vec<u64>>, Error> {
        let correction = read_words(
            &self.correction,
            GATE_CORRECTION,
            &self.binding,
            &self.nonce,
            2 * lanes.len(),
        )?;
        let mut result = generated.project_gate_up(lanes, masked_x)?;
        for (word, correction) in result.iter_mut().zip(correction) {
            *word = word.wrapping_sub(correction) & mask(N);
        }
        Ok(result)
    }

    fn masked_input(
        &self,
        generated: &Fixture,
        lanes: Range<usize>,
        masked_x: &[u64],
    ) -> Result<Packet, Error> {
        let values = self.evaluate(generated, lanes, masked_x)?;
        let input = MaskedInputs {
            binding: self.binding,
            nonce: self.nonce,
            values: Zeroizing::new(values.chunks_exact(2).map(|w| [w[0], w[1]]).collect()),
        };
        Ok(Zeroizing::new(transport::encode_masked_input(&input)))
    }
}

enum Ingress {
    PendingClient,
    Client(Packet),
    Private(GatePacket),
}

struct TilePackets {
    key: Packet,
    down: Packet,
    input: Ingress,
}

impl TilePackets {
    fn bytes(&self) -> usize {
        self.key.len()
            + self.down.len()
            + match &self.input {
                Ingress::PendingClient => 0,
                Ingress::Client(input) => input.len(),
                Ingress::Private(gate) => gate.correction.len(),
            }
    }
}

struct ClientReturn {
    gate: GatePacket,
    gate_masks: Packet,
    nonlinear_masks: Packet,
}

impl ClientReturn {
    fn evaluate(
        self,
        generated: &Fixture,
        lanes: Range<usize>,
        masked_x: &[u64],
        traffic: &mut Traffic,
    ) -> Result<Packet, Error> {
        let Self {
            gate,
            gate_masks,
            nonlinear_masks,
        } = self;
        let masked = gate.evaluate(generated, lanes, masked_x)?;
        let reply = packet(GATE_RETURN, &gate.binding, &gate.nonce, &masked);
        traffic.roles_to_client += reply.len();
        let read =
            |bytes, magic| read_words(bytes, magic, &gate.binding, &gate.nonce, masked.len());
        let mut gate_up = [Zeroizing::new(Vec::new()), Zeroizing::new(Vec::new())];
        for (index, (word, r)) in read(&reply, GATE_RETURN)?
            .zip(read(&gate_masks, GATE_MASK)?)
            .enumerate()
        {
            gate_up[index % 2].push(signed(word.wrapping_sub(r) & mask(N), N));
        }
        let mut masks = read(&nonlinear_masks, NONLINEAR_MASK)?;
        let inputs = (0..masked.len() / 2)
            .map(|_| {
                Ok([
                    masks.next().ok_or(Error::Context)?,
                    masks.next().ok_or(Error::Context)?,
                ])
            })
            .collect::<Result<_, Error>>()?;
        let mut client = Client {
            binding: gate.binding,
            nonce: gate.nonce,
            inputs: Some(Zeroizing::new(inputs)),
            outputs: None,
        };
        let [g, u] = gate_up;
        let encoded = transport::encode_input(&mut client, &g, &u)?;
        traffic.client_to_roles += 2 * encoded.len();
        Ok(Zeroizing::new(encoded))
    }
}

fn client_addend(
    mut addend: Packet,
    release: &Release,
    row: usize,
    projection: &TiledProjection<'_>,
) -> Result<Packet, Error> {
    let residual = residual(row);
    projection.validate_residual(&residual)?;
    let words = read_words(
        &addend,
        RESIDUAL_INPUT,
        &release.binding,
        &release.nonce,
        INPUT,
    )?;
    let sum = Zeroizing::new(
        words
            .zip(residual)
            .map(|(x, y)| (x + ring(y)) & mask(N))
            .collect::<Vec<_>>(),
    );
    for (bytes, word) in addend[72..].chunks_exact_mut(8).zip(sum.iter()) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    Ok(addend)
}

fn transfer_release(release: Release, traffic: &mut Traffic) -> Result<Release, Error> {
    let bytes = packet(FINAL_MASK, &release.binding, &release.nonce, &release.masks);
    traffic.dealer_to_client += bytes.len();
    let masks = read_words(&bytes, FINAL_MASK, &release.binding, &release.nonce, INPUT)?.collect();
    Ok(Release {
        masks: Zeroizing::new(masks),
        ..release
    })
}

fn x_nonce(row: usize) -> [u8; 32] {
    let mut nonce = [0; 32];
    nonce[..8].copy_from_slice(&(row as u64).to_le_bytes());
    nonce
}

fn client_x(
    client_mask: &Packet,
    session: &[u8; 32],
    row: usize,
    arm: Arm,
    traffic: &mut Traffic,
) -> Result<Zeroizing<Vec<u64>>, Error> {
    let nonce = x_nonce(row);
    let clear = source(row);
    if clear.iter().any(|x| x.unsigned_abs() > 4096) {
        return Err(Error::Domain);
    }
    let masked = Zeroizing::new(
        read_words(client_mask, X_MASK, session, &nonce, INPUT)?
            .zip(clear)
            .map(|(mask_word, x)| (ring(x) + mask_word) & mask(N))
            .collect::<Vec<_>>(),
    );
    let online = packet(X_MASKED, session, &nonce, &masked);
    traffic.client_to_roles += online.len() * if arm == Arm::Private { 2 } else { 1 };
    let received = read_words(&online, X_MASKED, session, &nonce, INPUT)?.collect();
    Ok(Zeroizing::new(received))
}

fn prepare_tile(
    generated: &Fixture,
    issuer: &mut ProjectionRow<'_, '_>,
    lanes: Range<usize>,
    x_mask: &[u64],
    arm: Arm,
    fault: Fault,
    traffic: &mut Traffic,
) -> Result<([TilePackets; 2], Option<ClientReturn>), Error> {
    let (context, width) = issuer.next_tile().ok_or(Error::Context)?;
    let mut output_masks = Zeroizing::new(vec![0; 2 * width]);
    for word in output_masks.iter_mut() {
        *word = random(N)?;
    }
    let (mut client, parties) = if arm == Arm::Private {
        check_handoff(N, 24)?;
        issue_reference_inner(context, width, LAYOUT, MATERIAL, |lane| {
            Ok([output_masks[2 * lane], output_masks[2 * lane + 1]])
        })?
    } else {
        issue_reference_with_material(context, width, LAYOUT, MATERIAL)?
    };
    let mut correction = generated.project_gate_up(lanes, x_mask)?;
    for (word, &r) in correction.iter_mut().zip(output_masks.iter()) {
        *word = word.wrapping_sub(r) & mask(N);
    }
    let gate = GatePacket {
        binding: client.binding,
        nonce: client.nonce,
        correction: packet(GATE_CORRECTION, &client.binding, &client.nonce, &correction),
    };
    let keys = parties.map(transport::export_party);
    let [key0, key1] = keys;
    let [key0, key1] = [key0?, key1?];
    let key_bytes = key0.len() + key1.len();
    traffic.dealer_to_roles += key_bytes;
    traffic.nonlinear_role_material += key_bytes;
    let ([input0, input1], client_return) = if arm == Arm::Private {
        let mut other = GatePacket {
            binding: gate.binding,
            nonce: gate.nonce,
            correction: Zeroizing::new(gate.correction.to_vec()),
        };
        if fault == Fault::GateBinding {
            other.correction[8] ^= 1;
        }
        traffic.dealer_to_roles += gate.correction.len() + other.correction.len();
        ([Ingress::Private(gate), Ingress::Private(other)], None)
    } else {
        traffic.dealer_to_roles += gate.correction.len();
        let gate_masks = packet(GATE_MASK, &gate.binding, &gate.nonce, &output_masks);
        let masks = Zeroizing::new(
            client
                .inputs
                .as_ref()
                .ok_or(Error::Consumed)?
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        );
        let nonlinear_masks = packet(NONLINEAR_MASK, &gate.binding, &gate.nonce, &masks);
        traffic.dealer_to_client += gate_masks.len() + nonlinear_masks.len();
        (
            [Ingress::PendingClient, Ingress::PendingClient],
            Some(ClientReturn {
                gate,
                gate_masks,
                nonlinear_masks,
            }),
        )
    };
    let down = issuer.prepare_next_masked(&mut client)?;
    traffic.dealer_to_roles += 2 * down.len();
    Ok((
        [
            TilePackets {
                key: key0,
                down: Zeroizing::new(down.to_vec()),
                input: input0,
            },
            TilePackets {
                key: key1,
                down,
                input: input1,
            },
        ],
        client_return,
    ))
}

struct RoleReport {
    output: Vec<Packet>,
    peer: usize,
    waits: usize,
    logical: usize,
    live: usize,
}

fn evaluate_role(
    mut channel: ProjectionChannel<'_, '_>,
    generated: &Fixture,
    masked_x: &[Zeroizing<Vec<u64>>],
    role_tiles: Vec<TilePackets>,
    addends: &[Packet],
    mut peer: UnixStream,
    fault: Fault,
) -> Result<RoleReport, Error> {
    let mut report = RoleReport {
        output: Vec::new(),
        peer: 0,
        waits: 0,
        logical: 0,
        live: 0,
    };
    let total_tiles = role_tiles.len();
    let mut role_tiles = role_tiles.into_iter().map(Some).collect::<Vec<_>>();
    while let Some(batch) = channel.schedule.next(channel.first)? {
        let mut index = batch.tiles.start;
        let mut field = 0;
        let layout = channel.schedule.layout;
        let width = channel.schedule.lanes;
        let tiles_per_row = channel.schedule.tiles_per_row;
        let role = channel.role;
        let mut batch_waits = 0;
        channel.evaluate_next(
            |dest| {
                let tile = role_tiles[index].as_ref().ok_or(Error::Context)?;
                let encoded;
                let src = match field {
                    0 => &tile.key,
                    1 => &tile.down,
                    2 => match &tile.input {
                        Ingress::PendingClient => return Err(Error::Context),
                        Ingress::Client(packet) => packet,
                        Ingress::Private(gate) => {
                            let row = index / tiles_per_row;
                            let start = (index % tiles_per_row) * MAX_LANES;
                            encoded = gate.masked_input(
                                generated,
                                start..(start + MAX_LANES).min(width),
                                &masked_x[row],
                            )?;
                            &encoded
                        }
                    },
                    _ => return Err(Error::Context),
                };
                if src.len() != dest.len() {
                    return Err(Error::Context);
                }
                dest.copy_from_slice(src);
                field += 1;
                if field == 3 {
                    role_tiles[index] = None;
                    index += 1;
                    field = 0;
                }
                Ok(())
            },
            |out, incoming| {
                // Direction ordering avoids depending on socket buffer sizes.
                if role == 0 {
                    peer.write_all(out).map_err(|_| Error::Context)?;
                }
                peer.read_exact(incoming).map_err(|_| Error::Context)?;
                if role == 1 {
                    peer.write_all(out).map_err(|_| Error::Context)?;
                    if fault == Fault::LatePeer
                        && batch.tiles.end == total_tiles
                        && batch_waits + 1 == layout.rounds()
                    {
                        // Wrong binding on the final tile, after earlier tiles
                        // in this batch have reached the staging barrier.
                        let tail = width - ((width - 1) / MAX_LANES) * MAX_LANES;
                        let words = if batch.tiles.end % tiles_per_row == 0 {
                            tail
                        } else {
                            MAX_LANES
                        };
                        let frame_len =
                            super::super::super::HEADER + (words * usize::from(N)).div_ceil(8);
                        let offset = incoming
                            .len()
                            .checked_sub(frame_len)
                            .ok_or(Error::Context)?;
                        incoming[offset + 8] ^= 1;
                    }
                }
                report.waits += 1;
                batch_waits += 1;
                report.peer += out.len();
                Ok(())
            },
        )?;
        report.logical += batch.logical_exchanges;
        report.live = report.live.max(batch.live_bytes);
    }
    if channel.failed || channel.rows.len() != addends.len() {
        return Err(Error::Context);
    }
    for (row, addend) in channel.rows.into_iter().zip(addends) {
        report
            .output
            .push(Zeroizing::new(row.finish_masked_with_residual(addend)?));
    }
    Ok(report)
}

pub fn run(
    arm: Arm,
    rows: usize,
    lanes: usize,
    max_tiles: usize,
    fault: Fault,
) -> Result<Report, Error> {
    let start = Instant::now();
    if !(1..=2).contains(&rows) || !(1..=769).contains(&lanes) || !(1..=4).contains(&max_tiles) {
        return Err(Error::Resource);
    }
    let generated = Fixture::new(lanes);
    generated.certify_gate_up(4096)?;
    let projection = TiledProjection::new(
        lanes,
        INPUT,
        &generated.down,
        GATE_BOUND as u64,
        UP_BOUND as u64,
    )?;
    let session = generated.session(&projection)?;
    let mut traffic = Traffic::default();
    let mut client_rows = Vec::new();
    let mut role_tiles = [Vec::new(), Vec::new()];
    for row in 0..rows {
        let mut x_mask = Zeroizing::new([0; INPUT]);
        for word in x_mask.iter_mut() {
            *word = random(N)?;
        }
        let client_mask = packet(X_MASK, &session, &x_nonce(row), x_mask.as_slice());
        traffic.dealer_to_client += client_mask.len();
        let mut issuer = projection.row(session, (row * lanes) as u64, LAYOUT, MATERIAL)?;
        let mut returns = Vec::new();
        for first in (0..lanes).step_by(MAX_LANES) {
            let (tiles, client_return) = prepare_tile(
                &generated,
                &mut issuer,
                first..(first + MAX_LANES).min(lanes),
                x_mask.as_slice(),
                arm,
                if row == 0 && first == 0 {
                    fault
                } else {
                    Fault::None
                },
                &mut traffic,
            )?;
            for (dest, tile) in role_tiles.iter_mut().zip(tiles) {
                dest.push(tile);
            }
            if let Some(client_return) = client_return {
                returns.push((first, client_return));
            }
        }
        let (release, addend) = issuer.prepare_residual(&[0; INPUT])?;
        traffic.dealer_to_client += addend.len();
        client_rows.push((
            client_mask,
            returns,
            Zeroizing::new(addend),
            transfer_release(release, &mut traffic)?,
        ));
    }
    let online_start = Instant::now();
    let mut masked_x = Vec::new();
    let mut addends = Vec::new();
    let mut releases = Vec::new();
    for (row, (client_mask, returns, addend, release)) in client_rows.into_iter().enumerate() {
        let x = client_x(&client_mask, &session, row, arm, &mut traffic)?;
        for (first, client_return) in returns {
            let input = client_return.evaluate(
                &generated,
                first..(first + MAX_LANES).min(lanes),
                &x,
                &mut traffic,
            )?;
            let tile = row * lanes.div_ceil(MAX_LANES) + first / MAX_LANES;
            role_tiles[0][tile].input = Ingress::Client(Zeroizing::new(input.to_vec()));
            role_tiles[1][tile].input = Ingress::Client(input);
        }
        let addend = client_addend(addend, &release, row, &projection)?;
        traffic.client_to_roles += 2 * addend.len();
        addends.push(addend);
        masked_x.push(x);
        releases.push(release);
    }
    let staged_packet_bytes = role_tiles
        .iter()
        .flatten()
        .map(TilePackets::bytes)
        .sum::<usize>()
        + addends.iter().map(|packet| packet.len()).sum::<usize>();
    let peers = UnixStream::pair().map_err(|_| Error::Context)?;
    let [left, right] = thread::scope(|scope| {
        let handles = [peers.0, peers.1]
            .into_iter()
            .zip(role_tiles)
            .enumerate()
            .map(|(role, (peer, tiles))| {
                let (projection, generated, addends, masked_x) =
                    (&projection, &generated, &addends, &masked_x);
                scope.spawn(move || {
                    let timeout = Some(Duration::from_secs(30));
                    peer.set_read_timeout(timeout).map_err(|_| Error::Context)?;
                    peer.set_write_timeout(timeout)
                        .map_err(|_| Error::Context)?;
                    let channel = projection.projection_channel(
                        session, rows, LAYOUT, MATERIAL, max_tiles, role as u8,
                    )?;
                    evaluate_role(channel, generated, masked_x, tiles, addends, peer, fault)
                })
            })
            .collect::<Vec<_>>();
        let results = handles
            .into_iter()
            .map(|role| role.join().unwrap_or(Err(Error::Context)))
            .collect::<Vec<_>>();
        results.try_into().map_err(|_| Error::Context)
    })?;
    // Do not return any row unless both roles finished AND all client releases
    // validate. In particular, one's last good receipt cannot publish alone.
    let (left, right) = (left?, right?);
    traffic.peer = left.peer + right.peer;
    let mut output = Vec::with_capacity(rows);
    for ((release, left), right) in releases.into_iter().zip(left.output).zip(right.output) {
        traffic.roles_to_client += left.len() + right.len();
        output.push(release.decode(&left, &right)?);
    }
    let end = Instant::now();
    Ok(Report {
        output,
        traffic,
        logical_peer_exchanges: left.logical,
        sequential_peer_waits: left.waits,
        peak_channel_bytes_per_role: left.live.max(right.live),
        staged_packet_bytes,
        preparation_elapsed: online_start - start,
        online_elapsed: end - online_start,
        elapsed: end - start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_uint32_is_not_an_admitted_sigmas_q24_wire() {
        assert_eq!(check_handoff(32, 24), Err(Error::Domain));
        assert_eq!(check_handoff(40, 12), Err(Error::Domain));
        // The true ring-40 difference is 2; separate zero extensions of the
        // prepared residues 1 and 2^32-1 instead introduce a -2^32 error.
        assert_ne!(1u64.wrapping_sub(u64::from(u32::MAX)) & mask(N), 2);
        let mut generated = Fixture::new(1);
        assert_eq!(generated.certify_gate_up(4096), Ok(()));
        generated.gate_up[0] += 1;
        assert_eq!(generated.certify_gate_up(4096), Err(Error::Domain));
    }

    #[test]
    fn bad_binding_and_late_peer_fault_withhold_the_entire_island() {
        assert!(matches!(
            run(Arm::Private, 1, MAX_LANES + 1, 2, Fault::GateBinding),
            Err(Error::Context)
        ));
        assert!(matches!(
            run(Arm::Private, 2, MAX_LANES + 1, 2, Fault::LatePeer),
            Err(Error::Context)
        ));
    }
}
