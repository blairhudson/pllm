//! Reference uncentered, unsigned Q24 row energy.
use super::*;
use crate::{
    masked_wire_reference::elementwise_product as product, material_wire::MaterialPacket,
    shared_allocation::Lease,
};

pub mod retained;

const BOUND: u64 = 1 << 19;
const RING: u64 = 1 << OUTPUT_BITS;
const GUARD: u64 = 1;
const ENERGY_OUTPUT: &[u8; 8] = b"PLLMPJ06";

/// Per-role product channel cost, excluding length prefixes and the row ACK.
pub struct TileCost {
    pub material_bytes: usize,
    pub peer_bytes: usize,
}

pub fn tile_cost(lanes: usize) -> Result<TileCost, Error> {
    let cost = product::resources_for::<&arithmetic::Budget>(lanes).map_err(arithmetic_error)?;
    Ok(TileCost {
        material_bytes: product::channel::packet_bytes(lanes),
        peer_bytes: cost.frame_bytes,
    })
}

impl TiledProjection<'_> {
    /// Admit using the trusted residual and the public projection envelope.
    /// Negative floor is asymmetric: lower Q24 endpoint is inclusive, upper
    /// endpoint is the last code whose floor is still at most BOUND.
    pub fn validate_row_energy(&self, residual_q24: &[i64]) -> Result<(), Error> {
        self.validate_energy_inputs(residual_q24, GUARD).map(|_| ())
    }

    fn validate_energy_inputs(&self, residual_q24: &[i64], guard: u64) -> Result<u64, Error> {
        self.validate_residual_floor(residual_q24)?;
        let limit = energy_limit(self.outputs, guard)?;
        let projection_bound = (SIGNED_MAX - self.residual_limit) as i64;
        let low = -((BOUND << SHIFT) as i64);
        let high = (((BOUND + 1) << SHIFT) - 1) as i64;
        if residual_q24
            .iter()
            .any(|&r| r - projection_bound < low || r + projection_bound > high)
        {
            return Err(Error::Domain);
        }
        Ok(limit)
    }
}

fn energy_limit(width: usize, guard: u64) -> Result<u64, Error> {
    frame_bytes(width)?;
    if guard == 0 {
        return Err(Error::Domain);
    }
    (width as u64)
        .checked_mul(BOUND * BOUND)
        .and_then(|energy| energy.checked_add(guard))
        .filter(|&energy| energy < RING)
        .ok_or(Error::Domain)
}

fn product_context(context: arithmetic::Context) -> product::Context {
    let stage: [u8; 32] = Sha256::new()
        .chain_update(b"pllm.masked-wire.residual-energy.square.v1\0")
        .chain_update(context.plan)
        .chain_update(context.session)
        .chain_update(context.operation)
        .chain_update(context.output_wire)
        .chain_update(context.first_tensor_index.to_le_bytes())
        .finalize()
        .into();
    let use_id = |ordinal| {
        Sha256::new()
            .chain_update(stage)
            .chain_update([ordinal])
            .finalize()
            .into()
    };
    product::Context {
        region: context.plan,
        stage,
        inputs: [use_id(0), use_id(1)], // Two distinct uses of the same floor tile.
        output: use_id(2),
        first: context.first_tensor_index,
    }
}

pub struct TilePackets<'b> {
    pub floor: [arithmetic::material::Packet<'b>; 2],
    pub product: [MaterialPacket<'b>; 2],
}

pub struct Material<'b> {
    pub addend: Vec<u8>,
    pub tiles: Vec<TilePackets<'b>>,
    pub release: EnergyRelease<'b>,
}

/// One-use dealer release; both evaluators must submit the same bound scalar.
pub struct EnergyRelease<'b> {
    wire: Wire,
    limit: u64,
    mask: Zeroizing<u64>,
    _lease: Lease<'b>,
}

impl EnergyRelease<'_> {
    pub fn decode(self, left: &[u8], right: &[u8]) -> Result<u64, Error> {
        if left != right {
            return Err(Error::Context);
        }
        let mut words = read_ring_words(
            left,
            ENERGY_OUTPUT,
            &self.wire.binding,
            &self.wire.nonce,
            1,
            OUTPUT_BITS,
        )?;
        let energy = words.next().ok_or(Error::Context)?.wrapping_sub(*self.mask) & (RING - 1);
        if !(GUARD..=self.limit).contains(&energy) {
            return Err(Error::Domain);
        }
        Ok(energy)
    }
}

impl ProjectionRow<'_, '_> {
    pub fn prepare_channel_energy<'b>(
        self,
        residual_q24: &[i64],
        budget: &'b arithmetic::Budget,
    ) -> Result<Material<'b>, Error> {
        let limit = self
            .projection
            .validate_energy_inputs(residual_q24, GUARD)?;
        let lease = budget
            .reserve(size_of::<EnergyRelease<'_>>())
            .map_err(arithmetic_error)?;
        let (wire, release, addend) = self.prepare_floor_input(residual_q24, |_| {})?;
        let (tiles, mask) = issue_tiles(&wire, &release.masks, budget, |_| {})?;
        Ok(Material {
            addend,
            tiles,
            release: EnergyRelease {
                wire,
                limit,
                mask,
                _lease: lease,
            },
        })
    }

    /// Consume the receiver row. Floor output never crosses this owner boundary.
    /// The returned candidate remains masked; transport must cross its both-role
    /// completion barrier before either role sends it to the dealer.
    pub fn evaluate_channel_energy(
        self,
        role: u8,
        addend: &[u8],
        budget: &arithmetic::Budget,
        read: impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<Zeroizing<Vec<u8>>, Error> {
        energy_limit(self.projection.outputs, GUARD)?;
        let (wire, residual) = self.channel_floor_input(addend, |_| {})?;
        let energy = evaluate_tiles(
            &wire,
            &residual.masks,
            role,
            GUARD,
            budget,
            (read, exchange),
            |_| {},
        )?;
        Ok(Zeroizing::new(frame(
            ENERGY_OUTPUT,
            &wire.binding,
            &wire.nonce,
            &[*energy],
        )))
    }
}

fn issue_tiles<'b>(
    wire: &Wire,
    inputs: &[u64],
    budget: &'b arithmetic::Budget,
    mut retain: impl FnMut(arithmetic::OutputMasks<'b>),
) -> Result<(Vec<TilePackets<'b>>, Zeroizing<u64>), Error> {
    let mut tiles = Vec::with_capacity(inputs.len().div_ceil(MAX_LANES));
    let mut mask = Zeroizing::new(0u64);
    for (index, input) in inputs.chunks(MAX_LANES).enumerate() {
        let context = wire.context(index)?;
        let (output, floor) =
            arithmetic::material::issue_for_channel(profile(input.len()), context, input, budget)
                .map_err(arithmetic_error)?;
        let (squares, product) = product::channel::issue(
            product_context(context),
            output.values(),
            output.values(),
            budget,
        )
        .map_err(arithmetic_error)?;
        for &word in squares.values() {
            *mask = mask.wrapping_add(word) & (RING - 1);
        }
        retain(output);
        tiles.push(TilePackets { floor, product });
    }
    Ok((tiles, mask))
}

fn evaluate_tiles<'b>(
    wire: &Wire,
    inputs: &[u64],
    role: u8,
    guard: u64,
    budget: &'b arithmetic::Budget,
    (mut read, mut exchange): (
        impl FnMut(&mut [u8]) -> Result<(), arithmetic::Error>,
        impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ),
    mut retain: impl FnMut(arithmetic::MaskedOutput<'b>),
) -> Result<Zeroizing<u64>, Error> {
    let mut energy = Zeroizing::new(guard);
    for (index, input) in inputs.chunks(MAX_LANES).enumerate() {
        let context = wire.context(index)?;
        let floor = evaluate_floor_tile(
            profile(input.len()),
            context,
            role,
            input,
            budget,
            &mut read,
            &mut exchange,
        )?;
        let mut party = product::channel::receive(
            product_context(context),
            input.len(),
            role,
            budget,
            &mut read,
        )
        .map_err(arithmetic_error)?;
        let share = party
            .begin(floor.values(), floor.values())
            .map_err(arithmetic_error)?;
        let incoming = exchange(share.as_bytes(), tile_cost(input.len())?.peer_bytes)?;
        let squares = party.finish(&incoming).map_err(arithmetic_error)?;
        for &word in squares.values() {
            *energy = energy.wrapping_add(word) & (RING - 1);
        }
        retain(floor);
    }
    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_channel_retires_and_rejects_role_row_tile_session_and_issuance_substitution() {
        let wire = Wire {
            binding: [1; 32],
            nonce: [2; 32],
            session: [3; 32],
            first: 4,
        };
        let context = wire.context(0).unwrap();
        let square = product_context(context);
        assert_ne!(square.inputs[0], square.inputs[1]);
        let budget = arithmetic::Budget::new(64 << 20).unwrap();
        let (masks, [left, right]) =
            product::channel::issue(square, &[11], &[11], &budget).unwrap();
        let baseline = budget.used_bytes();
        let admit = |context, role, packet: &MaterialPacket<'_>| {
            product::channel::receive(product_context(context), 1, role, &budget, |bytes| {
                bytes.copy_from_slice(packet.as_bytes());
                Ok(())
            })
        };
        for (replacement, role) in [
            (context, 1),
            (
                arithmetic::Context {
                    plan: [5; 32],
                    ..context
                },
                0,
            ),
            (
                arithmetic::Context {
                    session: [5; 32],
                    ..context
                },
                0,
            ),
            (
                arithmetic::Context {
                    operation: [5; 32],
                    ..context
                },
                0,
            ),
            (
                arithmetic::Context {
                    first_tensor_index: 5,
                    ..context
                },
                0,
            ),
            (wire.context(1).unwrap(), 0),
        ] {
            assert!(matches!(
                admit(replacement, role, &left),
                Err(arithmetic::Error::Context)
            ));
            assert_eq!(budget.used_bytes(), baseline);
        }
        let mut a = admit(context, 0, &left).unwrap();
        let mut b = admit(context, 1, &right).unwrap();
        let a_frame = a.begin(&[8], &[8]).unwrap(); // -3 with dealer mask 11.
        let b_frame = b.begin(&[8], &[8]).unwrap();
        let a_output = a.finish(b_frame.as_bytes()).unwrap();
        let b_output = b.finish(a_frame.as_bytes()).unwrap();
        assert_eq!(a_output.values(), b_output.values());
        assert_eq!(
            a_output.values()[0].wrapping_sub(masks.values()[0]) & (RING - 1),
            9
        );
        assert!(matches!(
            a.finish(b_frame.as_bytes()),
            Err(arithmetic::Error::Consumed)
        ));
        assert!(matches!(
            b.begin(&[8], &[8]),
            Err(arithmetic::Error::Consumed)
        ));
        drop((
            a_output, b_output, a_frame, b_frame, a, b, masks, left, right,
        ));
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn energy_admission_accounts_for_negative_floor_and_row_wrap() {
        let projection = TiledProjection::new(1, 1, &[0], 1, 1).unwrap();
        let low = -((BOUND << SHIFT) as i64);
        let high = (((BOUND + 1) << SHIFT) - 1) as i64;
        assert!(projection.validate_row_energy(&[low]).is_ok());
        assert!(projection.validate_row_energy(&[high]).is_ok());
        assert_eq!(
            projection.validate_row_energy(&[low - 1]),
            Err(Error::Domain)
        );
        assert_eq!(
            projection.validate_row_energy(&[high + 1]),
            Err(Error::Domain)
        );
        assert!(energy_limit(4095, GUARD).is_ok());
        assert_eq!(energy_limit(4096, GUARD), Err(Error::Domain));
        let headroom = RING - 896 * BOUND * BOUND;
        assert_eq!(energy_limit(896, headroom - 1), Ok(RING - 1));
        assert_eq!(energy_limit(896, headroom), Err(Error::Domain));
        assert_eq!(energy_limit(896, u64::MAX), Err(Error::Domain));
        assert_eq!(energy_limit(896, 0), Err(Error::Domain));
        let nonzero = TiledProjection::new(1, 1, &[1], 1, 1).unwrap();
        assert_eq!(nonzero.validate_row_energy(&[low]), Err(Error::Domain));
        assert_eq!(nonzero.validate_row_energy(&[high]), Err(Error::Domain));
    }
}
