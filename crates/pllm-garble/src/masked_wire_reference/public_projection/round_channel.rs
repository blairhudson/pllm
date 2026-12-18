//! Direct role-to-role round batching for independent projection tiles.
use super::*;
use crate::round_batch::{Batch, Capacity, Limits};
use std::{mem::size_of, ops::Range};

#[cfg(unix)]
pub mod sigma_mlp_island;

pub const MAX_BATCH_TILES: usize = 19;
pub const MAX_BATCH_ROWS: usize = 8;
/// Per evaluator; excludes resident public coefficients and process/socket overhead.
pub const CHANNEL_BATCH_LIVE_BYTES: usize = 64 << 20;

#[derive(Debug, PartialEq, Eq)]
pub struct ChannelBatch {
    pub tiles: Range<usize>,
    pub live_bytes: usize,
    pub logical_exchanges: usize,
    pub sequential_waits: usize,
    pub bilateral_peer_bytes: usize,
}

/// Both roles and the issuer derive the same row-major schedule from public
/// geometry. A batch can straddle rows only on this independent projection edge.
pub struct ChannelSchedule {
    lanes: usize,
    rows: usize,
    tiles_per_row: usize,
    outputs: usize,
    layout: Layout,
    material: MaterialEncoding,
    limits: Limits,
}

impl ChannelSchedule {
    pub fn tile(&self, index: usize) -> Option<(usize, Range<usize>)> {
        let row = index / self.tiles_per_row;
        let first = (index % self.tiles_per_row) * MAX_LANES;
        (row < self.rows).then_some((row, first..(first + MAX_LANES).min(self.lanes)))
    }

    pub fn next(&self, first: usize) -> Result<Option<ChannelBatch>, Error> {
        let end = self.rows * self.tiles_per_row;
        if first > end {
            return Err(Error::Context);
        }
        let Some(Batch { items, live_bytes }) = self
            .limits
            .next(first..end, |i| {
                let (_, lanes) = self.tile(i).ok_or(Capacity)?;
                tile_live_bytes(lanes.len(), self.outputs, self.layout, self.material)
                    .map_err(|_| Capacity)
            })
            .map_err(|_| Error::Resource)?
        else {
            return Ok(None);
        };
        let bilateral_peer_bytes = items.clone().try_fold(0, |sum, i| {
            let (_, lanes) = self.tile(i).ok_or(Error::Context)?;
            Ok::<_, Error>(sum + resources_with_layout(lanes.len(), self.layout)?.peer_frame_bytes)
        })?;
        Ok(Some(ChannelBatch {
            logical_exchanges: items.len() * self.layout.rounds(),
            sequential_waits: self.layout.rounds(),
            bilateral_peer_bytes,
            tiles: items,
            live_bytes,
        }))
    }
}

impl<'a> TiledProjection<'a> {
    pub fn channel_schedule(
        &self,
        rows: usize,
        layout: Layout,
        material: MaterialEncoding,
        max_tiles: usize,
    ) -> Result<ChannelSchedule, Error> {
        if !(1..=MAX_BATCH_ROWS).contains(&rows) || !(1..=MAX_BATCH_TILES).contains(&max_tiles) {
            return Err(Error::Resource);
        }
        Ok(ChannelSchedule {
            lanes: self.lanes,
            rows,
            tiles_per_row: self.tiles.len(),
            outputs: self.outputs,
            layout,
            material,
            limits: Limits::new(max_tiles, CHANNEL_BATCH_LIVE_BYTES)
                .map_err(|_| Error::Resource)?,
        })
    }

    pub fn projection_channel(
        &self,
        session: [u8; 32],
        rows: usize,
        layout: Layout,
        material: MaterialEncoding,
        max_tiles: usize,
        role: u8,
    ) -> Result<ProjectionChannel<'_, 'a>, Error> {
        if role > 1 {
            return Err(Error::Context);
        }
        let schedule = self.channel_schedule(rows, layout, material, max_tiles)?;
        let rows = (0..rows)
            .map(|row| self.row(session, (row * self.lanes) as u64, layout, material))
            .collect::<Result<_, _>>()?;
        Ok(ProjectionChannel {
            rows,
            schedule,
            role,
            first: 0,
            failed: false,
        })
    }
}

fn tile_live_bytes(
    lanes: usize,
    outputs: usize,
    layout: Layout,
    material: MaterialEncoding,
) -> Result<usize, Error> {
    let resources = resources_with_layout(lanes, layout)?;
    let [left, right] = transport::material_packet_bytes(lanes, layout, material)?;
    let (_, reduce_shift) = layout.reduce_bits();
    let dpf = Key::decoded_heap_bytes;
    let gap_keys = if layout == Layout::Radix {
        0
    } else {
        3 * dpf(12)
    };
    let lane_keys = size_of::<Lane>()
        + gap_keys
        + dpf(reduce_shift)
        + dpf(layout.sign_bits() - 1)
        + dpf(10)
        + 6 * size_of::<[u64; 2]>();
    // Inline tile state includes the party's public table. Charge the encoded
    // packet, correction and projected words; both round buffers plus the
    // generated frame/bit-packing scratch; state, masked input, and decoded
    // words for opening/advancing (largest width is at most six words/lane).
    // The fixed allowance covers metadata and LUT expansion scratch.
    Ok(size_of::<Tile>()
        + left.max(right)
        + 4 * frame_bytes(outputs)?
        + 4 * resources.peer_frame_bytes
        + lanes * (lane_keys + 24 * size_of::<u64>())
        + (1 << 16))
}

struct Tile {
    row: usize,
    tile: usize,
    party: Party,
    correction: Zeroizing<Vec<u8>>,
}

impl Drop for Tile {
    fn drop(&mut self) {
        self.party.cancel();
    }
}

/// One attempt on caller-authenticated role and peer links. Errors during any
/// round poison the entire attempt; finish withholds every row until all
/// batches succeed. Callers must close failed links and enforce bilateral
/// completion before publishing returned frames.
pub struct ProjectionChannel<'p, 'a> {
    rows: Vec<ProjectionRow<'p, 'a>>,
    schedule: ChannelSchedule,
    role: u8,
    first: usize,
    failed: bool,
}

impl ProjectionChannel<'_, '_> {
    pub fn evaluate_next(
        &mut self,
        mut read: impl FnMut(&mut [u8]) -> Result<(), Error>,
        mut exchange: impl FnMut(&[u8], &mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<ChannelBatch>, Error> {
        if self.failed {
            return Err(Error::Consumed);
        }
        let Some(batch) = self.schedule.next(self.first)? else {
            return Ok(None);
        };
        self.failed = true;
        self.evaluate_batch(&batch, &mut read, &mut exchange)?;
        self.first = batch.tiles.end;
        self.failed = false;
        Ok(Some(batch))
    }

    fn evaluate_batch(
        &mut self,
        batch: &ChannelBatch,
        read: &mut impl FnMut(&mut [u8]) -> Result<(), Error>,
        exchange: &mut impl FnMut(&[u8], &mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let layout = self.schedule.layout;
        let material = self.schedule.material;
        let mut tiles = Vec::with_capacity(batch.tiles.len());
        let mut outgoing = Zeroizing::new(Vec::with_capacity(batch.bilateral_peer_bytes / 2));
        let mut receive = |size| {
            let mut bytes = Zeroizing::new(vec![0; size]);
            read(&mut bytes)?;
            Ok::<_, Error>(bytes)
        };
        for index in batch.tiles.clone() {
            let (row, lanes) = self.schedule.tile(index).ok_or(Error::Context)?;
            let tile = index % self.schedule.tiles_per_row;
            let context = Context {
                first_tensor_index: (row * self.schedule.lanes + lanes.start) as u64,
                ..self.rows[row].context
            };
            let width = lanes.len();
            let sizes = transport::material_packet_bytes(width, layout, material)?;
            let packet = receive(sizes[usize::from(self.role)])?;
            let party = transport::import_party_with_material(
                &packet, context, width, layout, self.role, material,
            )?;
            let mut item = Tile {
                row,
                tile,
                party,
                correction: Zeroizing::new(Vec::new()),
            };
            item.correction = receive(frame_bytes(self.schedule.outputs)?)?;
            let input =
                receive(transport::PACKET_HEADER + (2 * width * usize::from(N)).div_ceil(8))?;
            let frame = Zeroizing::new(transport::start(&mut item.party, &input)?);
            outgoing.extend_from_slice(&frame);
            tiles.push(item);
        }

        let mut staged = Vec::with_capacity(tiles.len());
        for (phase, widths) in layout.widths().iter().enumerate() {
            let mut incoming = Zeroizing::new(vec![0; outgoing.len()]);
            exchange(&outgoing, &mut incoming)?;
            outgoing.as_mut_slice().zeroize();
            outgoing.clear();
            let mut offset = 0;
            let bits: usize = widths.iter().map(|&width| usize::from(width)).sum();
            for tile in &mut tiles {
                let end = offset + super::super::HEADER + (bits * tile.party.lanes).div_ceil(8);
                let frame = incoming.get(offset..end).ok_or(Error::Context)?;
                offset = end;
                match tile.party.advance(frame)? {
                    Step::Send(next) if phase + 1 < layout.rounds() => {
                        outgoing.extend_from_slice(&Zeroizing::new(next));
                    }
                    Step::Done(output) if phase + 1 == layout.rounds() => {
                        let (_, values) = self.rows[tile.row].projection.tiles[tile.tile]
                            .project(&output, &tile.correction)?;
                        staged.push((tile.row, output.nonce, values));
                    }
                    _ => return Err(Error::Context),
                }
            }
            if offset != incoming.len() {
                return Err(Error::Context);
            }
        }
        for (row, nonce, values) in staged {
            self.rows[row].evaluating = Some(true);
            self.rows[row].add(nonce, &values);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<Vec<u8>>, Error> {
        if self.failed {
            return Err(Error::Consumed);
        }
        self.rows
            .into_iter()
            .map(ProjectionRow::finish_masked)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_round_batch_admits_full_width_and_cross_row_tail() {
        let lanes = MAX_LANES * MAX_BATCH_TILES;
        let weights = vec![0; lanes * 896];
        let projection = TiledProjection::new(lanes, 896, &weights, 6, 4).unwrap();
        let schedule = projection
            .channel_schedule(2, Layout::Unfused, MaterialEncoding::Seeded, 19)
            .unwrap();
        let batch = schedule.next(0).unwrap().unwrap();
        assert_eq!(batch.tiles, 0..19);
        assert_eq!(batch.logical_exchanges, 19 * Layout::Unfused.rounds());
        assert_eq!(batch.sequential_waits, Layout::Unfused.rounds());
        assert!(batch.live_bytes <= CHANNEL_BATCH_LIVE_BYTES);

        let lanes = MAX_LANES + 1;
        let projection = TiledProjection::new(lanes, 1, &weights[..lanes], 1, 1).unwrap();
        let schedule = projection
            .channel_schedule(2, Layout::Unfused, MaterialEncoding::Seeded, 3)
            .unwrap();
        assert_eq!(schedule.next(0).unwrap().unwrap().tiles, 0..3);
        assert_eq!(schedule.tile(1), Some((0, MAX_LANES..lanes)));
        assert_eq!(schedule.tile(2), Some((1, 0..MAX_LANES)));
        assert_eq!(schedule.next(3).unwrap().unwrap().tiles, 3..4);
        assert_eq!(schedule.next(4), Ok(None));
        assert_eq!(schedule.next(5), Err(Error::Context));
    }

    #[test]
    fn sigma_round_batch_burns_attempt_and_keeps_prior_batch_private() {
        use std::{
            io::{Cursor, Read, Write},
            os::unix::net::UnixStream,
            thread,
        };

        let lanes = MAX_LANES + 1;
        let weights = vec![1; lanes];
        let projection = TiledProjection::new(lanes, 1, &weights, 1, 1).unwrap();
        let session = [3; 32];
        let layout = Layout::Unfused;
        let material = MaterialEncoding::Seeded;
        let mut packets = [Vec::new(), Vec::new()];
        for row in 0..2 {
            let mut issuer = projection
                .row(session, (row * lanes) as u64, layout, material)
                .unwrap();
            while let Some((context, width)) = issuer.next_tile() {
                let (mut client, parties) =
                    issue_reference_with_material(context, width, layout, material).unwrap();
                let values = vec![-4097; width];
                let (input, correction) =
                    issuer.prepare_next(&mut client, &values, &values).unwrap();
                for (dest, party) in packets.iter_mut().zip(parties) {
                    dest.extend_from_slice(&transport::export_party(party).unwrap());
                    dest.extend_from_slice(&correction);
                    dest.extend_from_slice(&input);
                }
            }
        }
        let (left, right) = UnixStream::pair().unwrap();
        thread::scope(|scope| {
            for (role, (mut peer, packets)) in [left, right].into_iter().zip(packets).enumerate() {
                let projection = &projection;
                scope.spawn(move || {
                    let mut channel = projection
                        .projection_channel(session, 2, layout, material, 3, role as u8)
                        .unwrap();
                    let mut packets = Cursor::new(packets);
                    let mut rounds = 0;
                    let mut next = || {
                        channel.evaluate_next(
                            |bytes| packets.read_exact(bytes).map_err(|_| Error::Context),
                            |out, input| {
                                rounds += 1;
                                if role == 0 {
                                    peer.write_all(out).unwrap();
                                }
                                peer.read_exact(input).unwrap();
                                if role == 1 {
                                    peer.write_all(out).unwrap();
                                    if rounds == 2 * layout.rounds() {
                                        input[8] ^= 1;
                                    }
                                }
                                Ok(())
                            },
                        )
                    };
                    assert_eq!(next().unwrap().unwrap().tiles, 0..3);
                    let tail = next();
                    if role == 1 {
                        assert_eq!(tail, Err(Error::Context));
                        assert_eq!(next(), Err(Error::Consumed));
                        assert_eq!(channel.finish(), Err(Error::Consumed));
                    } else {
                        assert_eq!(tail.unwrap().unwrap().tiles, 3..4);
                        assert_eq!(channel.finish().unwrap().len(), 2);
                    }
                });
            }
        });
    }
}
