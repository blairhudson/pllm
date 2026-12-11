//! Local generated fixture only. The request owns both the producer and its
//! preadmitted destination slots; neither is an import API.
use super::*;
use std::{sync::mpsc, thread};

#[cfg(unix)]
mod interval;
#[cfg(all(test, unix))]
mod process;
mod tiled;
pub use tiled::LocalTiledNormRequest;

const LAYOUT: Layout = Layout::Unfused;
const MATERIAL: MaterialEncoding = MaterialEncoding::Seeded;
const ROLES: [Principal; 3] = [
    Principal::Dealer,
    Principal::Evaluator(0),
    Principal::Evaluator(1),
];

pub struct LocalGeneratedRequest<'p, 'a, 'b>(Option<Attempt<'p, 'a, 'b>>);

/// Opaque custody of the three retained owners after bilateral completion.
/// Dropping this retires the request's floor tiles and energy backing.
#[allow(dead_code)] // Consuming successor wiring is a separate slice.
pub struct LocalGeneratedEnergy<'b> {
    dealer: DealerInput<'b>,
    evaluators: [EvaluatorInput<'b>; 2],
}

struct Attempt<'p, 'a, 'b> {
    projection: &'p TiledProjection<'a>,
    context: Context,
    #[cfg(unix)]
    issuance: [u8; 32],
    slots: [Slot<'b>; 3],
    _lease: Lease<'b>,
}

struct Slot<'b> {
    admission: Admission<'b>,
    expected_backing: [u8; 32],
}

// This type never crosses the public API. In particular a completed legacy
// ProjectionRow, frame, or public source pin cannot be turned into this owner.
struct Produced {
    principal: Principal,
    wire: Wire,
    backing: Release,
}

impl Slot<'_> {
    fn accept(&mut self, row: Produced) -> Result<(Position, Wire, Release), Error> {
        let position = self.admission.position.take().ok_or(Error::Consumed)?;
        if row.principal != self.admission.principal
            || row.wire.binding != self.expected_backing
            || row.backing.binding != row.wire.binding
            || row.backing.nonce != row.wire.nonce
            || row.backing.magic != RESIDUAL_OUTPUT
            || row.wire.session != position.session
            || row.wire.first != position.first_tensor_index
            || row.backing.masks.len() != WIDTH
        {
            return Err(Error::Context);
        }
        Ok((position, row.wire, row.backing))
    }
}

impl<'p, 'a, 'b> LocalGeneratedRequest<'p, 'a, 'b> {
    /// Admit one scheduled row for the local generated Qwen fixture. The
    /// trusted caller pins the public projection; this does not import source
    /// tensors or attest provenance. Each admission generates fresh issuance.
    pub fn admit(
        position: Position,
        projection: &'p TiledProjection<'a>,
        pin: GeneratedEnergyPin,
        [dealer, left, right]: [&'b arithmetic::Budget; 3],
    ) -> Result<Self, Error> {
        let source: [u8; 32] = Sha256::digest(b"fixture/generated-qwen2-norm").into();
        let site: [u8; 32] = Sha256::digest(b"layer.1.input_norm").into();
        if pin.source != source
            || pin.norm_site != site
            || [
                position.plan,
                position.request,
                position.session,
                position.consumer,
            ]
            .contains(&[0; 32])
        {
            return Err(Error::Context);
        }
        let lease = dealer
            .reserve(size_of::<Attempt<'_, '_, '_>>())
            .map_err(arithmetic_error)?;
        let admissions = [
            Admission::new_generated(position, projection, pin, ROLES[0], dealer)?,
            Admission::new_generated(position, projection, pin, ROLES[1], left)?,
            Admission::new_generated(position, projection, pin, ROLES[2], right)?,
        ];
        position
            .first_tensor_index
            .checked_add(projection.lanes.max(WIDTH) as u64)
            .ok_or(Error::Context)?;
        let mut issuance = [0; 32];
        getrandom::fill(&mut issuance).map_err(|_| Error::Randomness)?;
        let context = producer_context(position, pin, issuance);
        let projection_binding = binding_with_material(context, projection.lanes, LAYOUT, MATERIAL);
        Ok(Self(Some(Attempt {
            projection,
            context,
            #[cfg(unix)]
            issuance,
            slots: admissions.map(|admission| Slot {
                expected_backing: admission.profile.addend_binding(projection_binding),
                admission,
            }),
            _lease: lease,
        })))
    }

    /// Burns on success or failure. The trusted producer checks and uses the
    /// same immutable input slices, and drives every tile without caller I/O.
    pub fn execute(
        &mut self,
        gate: &[i64],
        up: &[i64],
        residual: &[i64],
    ) -> Result<LocalGeneratedEnergy<'b>, Error> {
        self.0
            .take()
            .ok_or(Error::Consumed)?
            .execute(gate, up, residual)
    }
}

fn producer_context(position: Position, pin: GeneratedEnergyPin, issuance: [u8; 32]) -> Context {
    Context {
        plan: edge_binding(position, pin.commitment, issuance),
        session: position.session,
        operation: position.operation,
        first_tensor_index: position.first_tensor_index,
    }
}

fn edge_binding(position: Position, source: [u8; 32], issuance: [u8; 32]) -> [u8; 32] {
    Sha256::new()
        .chain_update(b"pllm.masked-wire.local-generated-row.v1\0")
        .chain_update(source)
        .chain_update(position.plan)
        .chain_update(position.request)
        .chain_update(position.session)
        .chain_update(position.operation)
        .chain_update(position.first_tensor_index.to_le_bytes())
        .chain_update(position.consumer)
        .chain_update(position.use_ordinal.to_le_bytes())
        .chain_update(issuance)
        .finalize()
        .into()
}

impl<'b> Attempt<'_, '_, 'b> {
    fn execute(
        mut self,
        gate: &[i64],
        up: &[i64],
        residual: &[i64],
    ) -> Result<LocalGeneratedEnergy<'b>, Error> {
        let ProducedRow {
            prepared,
            evaluators: [left_row, right_row],
            _rows,
            ..
        } = self.prepare(gate, up, residual)?;
        let [_, left_slot, right_slot] = &self.slots;
        let [(left, l), (right, r)] = evaluate_pair(
            &prepared,
            [
                (&left_slot.admission, &left_row.row, left_row.storage),
                (&right_slot.admission, &right_row.row, right_row.storage),
            ],
        )?;
        drop((left_row.row, right_row.row));
        finish_energy(prepared, [(left, l), (right, r)])
    }

    fn prepare(
        &mut self,
        gate: &[i64],
        up: &[i64],
        residual: &[i64],
    ) -> Result<ProducedRow<'b>, Error> {
        let projection = self.projection;
        projection.validate_inputs(gate, up)?;
        // TiledProjection proves B = max_o(sum_i |w[o,i]|) * gate_bound *
        // up_bound * 4096 across all tiles. Require [residual - B, residual + B]
        // inside both the quarter ring and [-2^31, 2^31+4095], the exact
        // inclusive Q24 preimage of [-2^19, 2^19] under signed floor.
        let limit = projection.validate_energy_inputs(residual, GENERATED_ENERGY_GUARD)?;
        let [dealer, left, right] = &mut self.slots;
        let dealer_storage = dealer.admission.reserve_dealer(WIDTH)?;
        let left_storage = left.admission.reserve_evaluator(WIDTH)?;
        let right_storage = right.admission.reserve_evaluator(WIDTH)?;
        let row_bytes = WIDTH * size_of::<u64>();
        let rows_storage = [
            dealer
                .admission
                .budget
                .reserve(row_bytes)
                .map_err(arithmetic_error)?,
            left.admission
                .budget
                .reserve(row_bytes)
                .map_err(arithmetic_error)?,
            right
                .admission
                .budget
                .reserve(row_bytes)
                .map_err(arithmetic_error)?,
        ];
        let rows = {
            let peak = resources_with_layout(projection.lanes.min(MAX_LANES), LAYOUT)?
                .combined_allocation_estimate_bytes;
            let _producer = dealer
                .admission
                .budget
                .reserve(peak + 4 * frame_bytes(WIDTH)?)
                .map_err(arithmetic_error)?;
            produce(
                projection,
                self.context,
                dealer.admission.profile,
                gate,
                up,
                residual,
            )?
        };
        let [d, l, r] = rows;
        let (position, wire, backing) = dealer.accept(d)?;
        let left_row = left.accept(l)?;
        let right_row = right.accept(r)?;
        let prepared =
            dealer
                .admission
                .prepare_backing(position, wire, backing, limit, dealer_storage)?;
        Ok(ProducedRow {
            #[cfg(unix)]
            position,
            prepared,
            evaluators: [
                ProducedEvaluator {
                    row: left_row,
                    storage: left_storage,
                },
                ProducedEvaluator {
                    row: right_row,
                    storage: right_storage,
                },
            ],
            _rows: rows_storage,
        })
    }
}

fn finish_energy<'b>(
    prepared: Prepared<'b>,
    [(left, l), (right, r)]: [(Completed<'b>, Ready<'b>); 2],
) -> Result<LocalGeneratedEnergy<'b>, Error> {
    let (dealer, [l, r]) = prepared.retire_packets().into_input([Some(l), Some(r)])?;
    Ok(LocalGeneratedEnergy {
        dealer,
        evaluators: [left.into_input(l)?, right.into_input(r)?],
    })
}

struct ProducedRow<'b> {
    #[cfg(unix)]
    position: Position,
    prepared: Prepared<'b>,
    evaluators: [ProducedEvaluator<'b>; 2],
    _rows: [Lease<'b>; 3],
}

struct ProducedEvaluator<'b> {
    row: (Position, Wire, Release),
    storage: EvaluatorStorage<'b>,
}

fn produce(
    projection: &TiledProjection<'_>,
    context: Context,
    profile: EnergyProfile,
    gate: &[i64],
    up: &[i64],
    residual: &[i64],
) -> Result<[Produced; 3], Error> {
    #[cfg(test)]
    tests::record_producer_entry();
    let row = || projection.row_with_context(context, LAYOUT, MATERIAL);
    let [mut dealer, mut left, mut right] = [row()?, row()?, row()?];
    let mut start = 0;
    while let Some((context, width)) = dealer.next_tile() {
        let end = start + width;
        let (mut client, [mut a, mut b]) =
            issue_reference_with_material(context, width, LAYOUT, MATERIAL)?;
        let (input, correction) =
            dealer.prepare_next(&mut client, &gate[start..end], &up[start..end])?;
        let input = Zeroizing::new(input);
        let correction = Zeroizing::new(correction);
        let mut a_frame = Zeroizing::new(transport::start(&mut a, &input)?);
        let mut b_frame = Zeroizing::new(transport::start(&mut b, &input)?);
        for _ in 1..LAYOUT.rounds() {
            let (Step::Send(next_a), Step::Send(next_b)) =
                (a.advance(&b_frame)?, b.advance(&a_frame)?)
            else {
                return Err(Error::Context);
            };
            a_frame = Zeroizing::new(next_a);
            b_frame = Zeroizing::new(next_b);
        }
        let (Step::Done(a), Step::Done(b)) = (a.advance(&b_frame)?, b.advance(&a_frame)?) else {
            return Err(Error::Context);
        };
        left.evaluate_next(a, &correction)?;
        right.evaluate_next(b, &correction)?;
        start = end;
    }
    seal(dealer, [left, right], residual, profile)
}

fn seal(
    dealer: ProjectionRow<'_, '_>,
    [left, right]: [ProjectionRow<'_, '_>; 2],
    residual: &[i64],
    profile: EnergyProfile,
) -> Result<[Produced; 3], Error> {
    let bind = |release: &mut Release| profile.bind_addend(release);
    let (dealer_wire, dealer_backing, addend) = dealer.prepare_floor_input(residual, bind)?;
    let addend = Zeroizing::new(addend);
    let (left_wire, left_backing) = left.channel_floor_input(&addend, bind)?;
    let (right_wire, right_backing) = right.channel_floor_input(&addend, bind)?;
    let produced = |principal, wire, backing| Produced {
        principal,
        wire,
        backing,
    };
    Ok([
        produced(ROLES[0], dealer_wire, dealer_backing),
        produced(ROLES[1], left_wire, left_backing),
        produced(ROLES[2], right_wire, right_backing),
    ])
}

type Evaluator<'a, 'b> = (
    &'a Admission<'b>,
    &'a (Position, Wire, Release),
    EvaluatorStorage<'b>,
);

fn floor_wire(wire: &Wire) -> Wire {
    Wire {
        binding: wire.binding,
        nonce: wire.nonce,
        session: wire.session,
        first: wire.first,
    }
}

#[cfg(test)]
thread_local! {
    static PAIR_TRAFFIC: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

fn evaluate_pair<'b>(
    prepared: &Prepared<'_>,
    [left, right]: [Evaluator<'_, 'b>; 2],
) -> Result<[(Completed<'b>, Ready<'b>); 2], Error> {
    #[cfg(test)]
    let drop_completion = tiled::drop_test_completion();
    #[cfg(test)]
    let traffic = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    let reads = std::sync::atomic::AtomicUsize::new(0);
    let (send_a, recv_b) = mpsc::sync_channel(1);
    let (send_b, recv_a) = mpsc::sync_channel(1);
    thread::scope(|scope| {
        let worker = |(admission, (position, wire, backing), storage): Evaluator<'_, 'b>,
                      send: mpsc::SyncSender<Zeroizing<Vec<u8>>>,
                      receive: mpsc::Receiver<Zeroizing<Vec<u8>>>| {
            let Principal::Evaluator(role) = admission.principal else {
                return Err(Error::Context);
            };
            let mut packets = prepared.tiles().iter().flat_map(|tile| {
                [
                    tile.floor[role as usize].as_bytes(),
                    tile.product[role as usize].as_bytes(),
                ]
            });
            admission.evaluate_borrowed(
                *position,
                floor_wire(wire),
                backing,
                role,
                storage,
                (
                    |bytes| {
                        let packet = packets.next().ok_or(arithmetic::Error::Context)?;
                        if bytes.len() != packet.len() {
                            return Err(arithmetic::Error::Context);
                        }
                        #[cfg(test)]
                        reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        bytes.copy_from_slice(packet);
                        Ok(())
                    },
                    |outgoing, expected| {
                        #[cfg(test)]
                        if drop_completion && role == 0 && expected == 32 {
                            return Err(Error::Context);
                        }
                        #[cfg(test)]
                        traffic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        send.send(Zeroizing::new(outgoing.to_vec()))
                            .map_err(|_| Error::Context)?;
                        let incoming = receive.recv().map_err(|_| Error::Context)?;
                        if incoming.len() != expected {
                            return Err(Error::Context);
                        }
                        Ok(incoming)
                    },
                ),
            )
        };
        let left = thread::Builder::new()
            .spawn_scoped(scope, move || worker(left, send_a, recv_a))
            .map_err(|_| Error::Resource)?;
        let right = worker(right, send_b, recv_b);
        let left = left.join().map_err(|_| Error::Context)?;
        #[cfg(test)]
        PAIR_TRAFFIC.with(|counts| {
            counts.set([
                reads.load(std::sync::atomic::Ordering::Relaxed),
                traffic.load(std::sync::atomic::Ordering::Relaxed),
            ]);
        });
        Ok([left?, right?])
    })
}

#[cfg(test)]
mod tests;
