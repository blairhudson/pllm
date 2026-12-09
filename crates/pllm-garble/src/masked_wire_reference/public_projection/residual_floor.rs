//! Native reference handoff from a masked Q24 residual sum to masked Q12.
use super::*;
use crate::masked_wire_reference::arithmetic;

pub mod row_energy;

const SHIFT: u8 = 12;
pub const OUTPUT_BITS: u8 = 50;
const QUARTER_RING: u64 = 1 << (N - 2);
const FLOOR_OUTPUT: &[u8; 8] = b"PLLMPJ05";

/// Per-role GapARS frame count and bytes, excluding transport framing.
pub fn channel_peer_cost(outputs: usize) -> Result<(usize, usize), Error> {
    frame_bytes(outputs)?;
    (0..outputs).step_by(MAX_LANES).try_fold((0, 0), |(rounds, bytes), first| {
        let cost = arithmetic::resources(profile((outputs - first).min(MAX_LANES)))
            .map_err(arithmetic_error)?;
        Ok((rounds + cost.frames_per_party, bytes + cost.frames_per_party * cost.frame_bytes))
    })
}

/// Signed Q24 to Q12 floor on a quarter-ring-bounded 40-bit sum.
/// The masked output uses a fresh 50-bit ring mask.
pub fn profile(lanes: usize) -> arithmetic::Spec {
    arithmetic::Spec {
        bits: N,
        lanes,
        gate: arithmetic::Gate::GapArsWide {
            shift: SHIFT,
            output_bits: OUTPUT_BITS,
        },
    }
}

struct Wire {
    binding: [u8; 32],
    nonce: [u8; 32],
    session: [u8; 32],
    first: u64,
}

impl Wire {
    fn context(&self, tile: usize) -> Result<arithmetic::Context, Error> {
        let output_wire = Sha256::new()
            .chain_update(b"pllm.masked-wire.residual.q12.v1\0")
            .chain_update(self.nonce)
            .finalize()
            .into();
        Ok(arithmetic::Context {
            plan: self.binding,
            session: self.session,
            operation: self.nonce,
            input_wire: self.nonce,
            output_wire,
            first_tensor_index: self.first.checked_add((tile * MAX_LANES) as u64)
                .ok_or(Error::Context)?,
        })
    }
}

fn arithmetic_error(error: arithmetic::Error) -> Error {
    match error {
        arithmetic::Error::Domain | arithmetic::Error::Unsupported => Error::Domain,
        arithmetic::Error::Resource | arithmetic::Error::Allocation => Error::Resource,
        arithmetic::Error::Randomness => Error::Randomness,
        arithmetic::Error::Context => Error::Context,
        arithmetic::Error::Consumed => Error::Consumed,
    }
}

/// A one-use evaluator capability for an exact projection issuance.
pub struct Evaluator<'b> {
    binding: [u8; 32],
    nonce: [u8; 32],
    tiles: Vec<arithmetic::Party<'b>>,
}

/// A started GapARS tile. Only masked output leaves the arithmetic owner.
pub struct Tile<'b> {
    pub party: arithmetic::Party<'b>,
    pub frame: arithmetic::Frame<'b>,
}

/// Dealer-only output masks and separate role-local material.
pub struct Material<'b> {
    pub output_masks: Vec<arithmetic::OutputMasks<'b>>,
    pub evaluators: [Evaluator<'b>; 2],
    pub addend: Vec<u8>,
}

impl ProjectionRow<'_, '_> {
    fn prepare_floor_input(
        self,
        residual_q24: &[i64],
        bind: impl FnOnce(&mut Release),
    ) -> Result<(Wire, Release, Vec<u8>), Error> {
        self.projection.validate_residual_floor(residual_q24)?;
        let first = self.first;
        let session = self.session;
        let (release, addend) = self.prepare_residual_with_binding(residual_q24, bind)?;
        let wire = Wire { binding: release.binding, nonce: release.nonce, session, first };
        Ok((wire, release, addend))
    }

    fn channel_floor_input(
        self,
        addend: &[u8],
        bind: impl FnOnce(&mut Release),
    ) -> Result<(Wire, Release), Error> {
        let session = self.session;
        let first = self.first;
        let residual = self.masked_residual_with_binding(addend, bind)?;
        let wire = Wire { binding: residual.binding, nonce: residual.nonce, session, first };
        Ok((wire, residual))
    }
}

impl TiledProjection<'_> {
    pub fn validate_residual_floor(&self, residual_q24: &[i64]) -> Result<(), Error> {
        let projection_bound = SIGNED_MAX - self.residual_limit;
        let residual_limit = (QUARTER_RING - 1)
            .checked_sub(projection_bound)
            .ok_or(Error::Domain)?;
        if residual_q24.len() != self.outputs || residual_q24
            .iter()
            .any(|x| x.unsigned_abs() > residual_limit)
        {
            return Err(Error::Domain);
        }
        Ok(())
    }
}

fn evaluate_floor_tile<'b>(
    spec: arithmetic::Spec,
    context: arithmetic::Context,
    role: u8,
    input: &[u64],
    budget: &'b arithmetic::Budget,
    read: impl FnOnce(&mut [u8]) -> Result<(), arithmetic::Error>,
    exchange: &mut impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
) -> Result<arithmetic::MaskedOutput<'b>, Error> {
    let peer_bytes = arithmetic::resources(spec).map_err(arithmetic_error)?.frame_bytes;
    let mut party = arithmetic::material::receive_for_channel(spec, context, role, budget, read)
        .map_err(arithmetic_error)?;
    let carry = party.begin(input).map_err(arithmetic_error)?;
    let incoming = exchange(carry.as_bytes(), peer_bytes)?;
    let arithmetic::Step::Frame(share) = party.advance(&incoming).map_err(arithmetic_error)? else {
        return Err(Error::Context);
    };
    let incoming = exchange(share.as_bytes(), peer_bytes)?;
    let arithmetic::Step::Output(output) = party.advance(&incoming).map_err(arithmetic_error)? else {
        return Err(Error::Context);
    };
    Ok(output)
}

impl ProjectionRow<'_, '_> {
    /// Replace the Q24 release with GapARS material. Validate the worst-case
    /// projection plus private addend before creating any rescale material.
    pub fn prepare_residual_floor<'b>(
        self,
        residual_q24: &[i64],
        budget: &'b arithmetic::Budget,
    ) -> Result<Material<'b>, Error> {
        let (wire, release, addend) = self.prepare_floor_input(residual_q24, |_| {})?;
        let mut output_masks = Vec::with_capacity(release.masks.len().div_ceil(MAX_LANES));
        let mut evaluators = [0, 1].map(|_| Evaluator {
            binding: release.binding,
            nonce: release.nonce,
            tiles: Vec::with_capacity(output_masks.capacity()),
        });
        for (tile, masks) in release.masks.chunks(MAX_LANES).enumerate() {
            let (masks, parties) =
                arithmetic::issue(profile(masks.len()), wire.context(tile)?, masks, budget)
                    .map_err(arithmetic_error)?;
            output_masks.push(masks);
            for (evaluator, party) in evaluators.iter_mut().zip(parties) {
                evaluator.tiles.push(party);
            }
        }
        Ok(Material {
            output_masks,
            evaluators,
            addend,
        })
    }

    /// Issue only role-local packets for a dedicated trusted dealer channel.
    /// The one-use projection row supplies the fresh arithmetic wire identity.
    pub fn prepare_channel_floor<'b>(
        self,
        residual_q24: &[i64],
        budget: &'b arithmetic::Budget,
    ) -> Result<ChannelMaterial<'b>, Error> {
        let (wire, release, addend) = self.prepare_floor_input(residual_q24, |_| {})?;
        let mut masks = Vec::with_capacity(release.masks.len().div_ceil(MAX_LANES));
        let mut packets = [Vec::with_capacity(masks.capacity()), Vec::with_capacity(masks.capacity())];
        for (index, input) in release.masks.chunks(MAX_LANES).enumerate() {
            let (output, roles) = arithmetic::material::issue_for_channel(
                profile(input.len()), wire.context(index)?, input, budget,
            ).map_err(arithmetic_error)?;
            masks.push(output);
            for (packets, packet) in packets.iter_mut().zip(roles) {
                packets.push(packet);
            }
        }
        Ok(ChannelMaterial { addend, packets, release: ChannelRelease { wire, masks } })
    }

    /// Consume the exact receiver row. The arithmetic input stays inside this
    /// owner; only peer frames and a bound masked Q12 row leave it.
    pub fn evaluate_channel_floor<'b>(
        self,
        role: u8,
        addend: &[u8],
        budget: &'b arithmetic::Budget,
        mut read: impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        mut exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<Zeroizing<Vec<u8>>, Error> {
        let (wire, residual) = self.channel_floor_input(addend, |_| {})?;
        let mut values = Zeroizing::new(Vec::with_capacity(residual.masks.len()));
        for (index, input) in residual.masks.chunks(MAX_LANES).enumerate() {
            let output = evaluate_floor_tile(
                profile(input.len()), wire.context(index)?, role, input, budget, &mut read, &mut exchange,
            )?;
            values.extend_from_slice(output.values());
        }
        Ok(Zeroizing::new(frame(FLOOR_OUTPUT, &wire.binding, &wire.nonce, &values)))
    }
}

pub struct ChannelMaterial<'b> {
    pub addend: Vec<u8>,
    pub packets: [Vec<arithmetic::material::Packet<'b>>; 2],
    pub release: ChannelRelease<'b>,
}

/// Dealer-only, single-use authority to publish the agreed signed Q12 result.
pub struct ChannelRelease<'b> {
    wire: Wire,
    masks: Vec<arithmetic::OutputMasks<'b>>,
}

impl ChannelRelease<'_> {
    pub fn decode(self, left: &[u8], right: &[u8]) -> Result<Vec<i64>, Error> {
        if left != right {
            return Err(Error::Context);
        }
        let words = read_ring_words(
            left, FLOOR_OUTPUT, &self.wire.binding, &self.wire.nonce,
            self.masks.iter().map(|tile| tile.values().len()).sum(),
            OUTPUT_BITS,
        )?;
        Ok(words.zip(self.masks.iter().flat_map(|tile| tile.values()))
            .map(|(word, &r)| signed(word.wrapping_sub(r) & mask(OUTPUT_BITS), OUTPUT_BITS))
            .collect())
    }
}

impl<'b> Evaluator<'b> {
    /// Consume the evaluator's projection row and begin GapARS directly on
    /// the masked sum. The intermediate is not serialized or returned.
    pub fn start(self, row: ProjectionRow<'_, '_>, addend: &[u8]) -> Result<Vec<Tile<'b>>, Error> {
        let residual = row.masked_residual(addend)?;
        if residual.binding != self.binding || residual.nonce != self.nonce {
            return Err(Error::Context);
        }
        self.tiles
            .into_iter()
            .zip(residual.masks.chunks(MAX_LANES))
            .map(|(mut party, words)| {
                let frame = party.begin(words).map_err(arithmetic_error)?;
                Ok(Tile { party, frame })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arithmetic::StepFor;

    fn rows<'p, 'a>(
        projection: &'p TiledProjection<'a>,
    ) -> (ProjectionRow<'p, 'a>, [ProjectionRow<'p, 'a>; 2]) {
        let row = || {
            projection
                .row([3; 32], 0, Layout::Unfused, MaterialEncoding::Full)
                .unwrap()
        };
        let mut issuer = row();
        let mut evaluators = [row(), row()];
        let (context, width) = issuer.next_tile().unwrap();
        let (mut client, _) = issue_reference(context, width).unwrap();
        let output = || MaskedOutput {
            binding: client.binding,
            nonce: client.nonce,
            values: Zeroizing::new(vec![(client.outputs.as_ref().unwrap()[0] + 1) & mask(N)]),
        };
        let outputs = [output(), output()];
        let (_, correction) = issuer.prepare_next(&mut client, &[0], &[0]).unwrap();
        for (evaluator, output) in evaluators.iter_mut().zip(outputs) {
            evaluator.evaluate_next(output, &correction).unwrap();
        }
        (issuer, evaluators)
    }

    #[test]
    fn carries_masked_projection_through_negative_and_positive_floors_and_tail() {
        let coefficients = vec![1; MAX_LANES + 1];
        let projection = TiledProjection::new(1, coefficients.len(), &coefficients, 1, 1).unwrap();
        let (issuer, [row0, row1]) = rows(&projection);
        let mut residual = vec![-2; coefficients.len()];
        residual[MAX_LANES - 1] = -4097;
        residual[MAX_LANES] = 4095;
        let budget = arithmetic::Budget::new(64 << 20).unwrap();
        let Material {
            output_masks,
            evaluators: [left, right],
            addend,
        } = issuer.prepare_residual_floor(&residual, &budget).unwrap();
        let left = left.start(row0, &addend).unwrap();
        let right = right.start(row1, &addend).unwrap();
        assert_eq!(left.len(), 2);
        let mut actual = Vec::new();
        for ((mut left, mut right), masks) in left.into_iter().zip(right).zip(output_masks) {
            let StepFor::Frame(left_frame) = left.party.advance(right.frame.as_bytes()).unwrap()
            else {
                panic!("expected left output-share frame");
            };
            let StepFor::Frame(right_frame) = right.party.advance(left.frame.as_bytes()).unwrap()
            else {
                panic!("expected right output-share frame");
            };
            let StepFor::Output(a) = left.party.advance(right_frame.as_bytes()).unwrap() else {
                panic!("expected left masked output");
            };
            let StepFor::Output(b) = right.party.advance(left_frame.as_bytes()).unwrap() else {
                panic!("expected right masked output");
            };
            assert_eq!(a.values(), b.values());
            actual.extend(
                a.values().iter().zip(masks.values()).map(|(&word, &r)| {
                    signed(word.wrapping_sub(r) & mask(OUTPUT_BITS), OUTPUT_BITS)
                }),
            );
        }
        let expected: Vec<_> = residual.iter().map(|x| (x + 1).div_euclid(4096)).collect();
        assert_eq!(actual, expected);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn rejects_outside_gap_and_different_issuance() {
        let projection = TiledProjection::new(1, 1, &[1], 1, 1).unwrap();
        let budget = arithmetic::Budget::new(64 << 20).unwrap();
        let (issuer, _) = rows(&projection);
        assert!(matches!(
            issuer.prepare_residual_floor(&[(QUARTER_RING - 4096) as i64], &budget),
            Err(Error::Domain)
        ));
        let (issuer, _) = rows(&projection);
        let (other_issuer, [other, _]) = rows(&projection);
        let material = issuer.prepare_residual_floor(&[0], &budget).unwrap();
        let [left, right] = material.evaluators;
        let (_, wrong_addend) = other_issuer.prepare_residual(&[0]).unwrap();
        assert!(matches!(
            left.start(other, &wrong_addend),
            Err(Error::Context)
        ));
        drop((right, material.output_masks));
        assert_eq!(budget.used_bytes(), 0);
    }
}
