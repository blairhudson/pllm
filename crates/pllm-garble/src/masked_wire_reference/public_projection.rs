//! Bounded public Q12 projection from a masked gated activation to masked Q24.
//! Honest-but-curious, non-colluding evaluators and a trusted client/dealer.
//! Coefficients are a public declaration; callers own authentication and transport.
use super::*;
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};

pub mod residual_floor;
#[cfg(unix)]
#[doc(hidden)]
pub use round_channel::sigma_mlp_island;
mod round_channel;
pub use round_channel::{
    ChannelBatch, ChannelSchedule, ProjectionChannel, CHANNEL_BATCH_LIVE_BYTES, MAX_BATCH_ROWS,
    MAX_BATCH_TILES,
};
#[cfg(test)]
pub(super) mod sigma_down;

const MAX_OUTPUTS: usize = 4096;
const MAX_COEFFICIENTS: usize = 1 << 23;
const CORRECTION: &[u8; 8] = b"PLLMPJ01";
const OUTPUT: &[u8; 8] = b"PLLMPJ02";
const RESIDUAL_INPUT: &[u8; 8] = b"PLLMPJ03";
const RESIDUAL_OUTPUT: &[u8; 8] = b"PLLMPJ04";
const HEADER: usize = 8 + 32 + 32;
const SIGNED_MAX: u64 = (1 << (N - 1)) - 1;
const MAX_ACTIVATION_Q12: u64 = (GATE_BOUND * UP_BOUND * 4096) as u64;

/// One immutable [outputs, lanes] coefficient matrix for one masked token row.
pub struct Projection<'a> {
    coefficients: &'a [u64],
    geometry: MatrixGeometry,
    digest: [u8; 32],
}

impl<'a> Projection<'a> {
    /// Coefficients are signed Q12 encoded as canonical ring residues. Check the
    /// entire dot product against the signed ring bound before preparing masks.
    pub fn new(lanes: usize, outputs: usize, coefficients: &'a [u64]) -> Result<Self, Error> {
        let mut sums = vec![0; outputs.min(MAX_OUTPUTS)];
        let projection = Self::with_sums(lanes, outputs, coefficients, &mut sums)?;
        check_sums(&sums, MAX_ACTIVATION_Q12)?;
        Ok(projection)
    }

    fn with_sums(
        lanes: usize,
        outputs: usize,
        coefficients: &'a [u64],
        sums: &mut [u64],
    ) -> Result<Self, Error> {
        if !(1..=MAX_LANES).contains(&lanes) || !(1..=MAX_OUTPUTS).contains(&outputs) {
            return Err(Error::Resource);
        }
        let geometry = MatrixGeometry::new(1, lanes, outputs, MatrixLayout::OutputInput)
            .map_err(|_| Error::Resource)?;
        if coefficients.len() != geometry.coefficient_elements() {
            return Err(Error::Domain);
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm.masked-wire.public-projection.q12-q24.v1\0");
        hash.update((lanes as u32).to_le_bytes());
        hash.update((outputs as u32).to_le_bytes());
        for (row, sum) in coefficients.chunks_exact(lanes).zip(sums) {
            for &word in row {
                if word > mask(N) {
                    return Err(Error::Domain);
                }
                *sum += signed(word, N).unsigned_abs();
                hash.update(word.to_le_bytes());
            }
        }
        Ok(Self {
            coefficients,
            geometry,
            digest: hash.finalize().into(),
        })
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn binding(&self, producer: &[u8; 32]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"pllm.masked-wire.public-projection.edge.v1\0");
        hash.update(producer);
        hash.update(self.digest);
        hash.finalize().into()
    }

    fn multiply(&self, values: &[u64]) -> Result<Zeroizing<Vec<u64>>, Error> {
        let mut result = Zeroizing::new(vec![0; self.geometry.output_elements()]);
        accumulate_resident(
            self.coefficients,
            &[values],
            &mut [&mut result],
            self.geometry,
            &mut || false,
        )
        .map_err(|_| Error::Domain)?;
        Ok(result)
    }

    /// Consume the producer's masked output without revealing its activation.
    /// Evaluators see W(x+r) and the independently blinded correction Wr−s.
    pub fn evaluate(&self, output: MaskedOutput, correction: &[u8]) -> Result<Vec<u8>, Error> {
        let (binding, values) = self.project(&output, correction)?;
        Ok(frame(OUTPUT, &binding, &output.nonce, &values))
    }

    fn project(
        &self,
        output: &MaskedOutput,
        correction: &[u8],
    ) -> Result<([u8; 32], Zeroizing<Vec<u64>>), Error> {
        let binding = self.binding(&output.binding);
        let words = read_words(
            correction,
            CORRECTION,
            &binding,
            &output.nonce,
            self.geometry.output_elements(),
        )?;
        let mut projected = self.multiply(&output.values)?;
        for (value, correction) in projected.iter_mut().zip(words) {
            *value = value.wrapping_sub(correction) & mask(N);
        }
        Ok((binding, projected))
    }
}

fn check_sums(sums: &[u64], activation: u64) -> Result<(), Error> {
    if sums.iter().any(|&sum| sum > SIGNED_MAX / activation) {
        return Err(Error::Domain);
    }
    Ok(())
}

/// Complete public projection tiled only at the masked producer's lane bound.
/// Coefficient layout is tile-major, with each tile stored as [outputs, lanes].
pub struct TiledProjection<'a> {
    tiles: Vec<Projection<'a>>,
    lanes: usize,
    outputs: usize,
    gate_bound: u64,
    up_bound: u64,
    residual_limit: u64,
    digest: [u8; 32],
}

impl<'a> TiledProjection<'a> {
    pub fn coefficient_count(lanes: usize, outputs: usize) -> Result<usize, Error> {
        if !(1..=8192).contains(&lanes) || !(1..=MAX_OUTPUTS).contains(&outputs) {
            return Err(Error::Resource);
        }
        let count = lanes * outputs;
        if count > MAX_COEFFICIENTS {
            return Err(Error::Resource);
        }
        Ok(count)
    }

    /// Bounds are whole units. The trusted input owner checks them before
    /// encoding; the evaluators only learn the public declarations.
    pub fn new(
        lanes: usize,
        outputs: usize,
        coefficients: &'a [u64],
        gate_bound: u64,
        up_bound: u64,
    ) -> Result<Self, Error> {
        if !(1..=GATE_BOUND as u64).contains(&gate_bound)
            || !(1..=UP_BOUND as u64).contains(&up_bound)
            || coefficients.len() != Self::coefficient_count(lanes, outputs)?
        {
            return Err(Error::Domain);
        }
        // The source residual correction is nonnegative and below 1.0, so the
        // gate envelope also bounds absolute SiLU. Whole-unit bounds remain
        // exact under both GapARS floors, including negative extremes.
        let activation = gate_bound * up_bound * 4096;
        let mut sums = vec![0; outputs];
        let mut hash = Sha256::new()
            .chain_update(b"pllm.masked-wire.tiled-projection.v1\0")
            .chain_update(gate_bound.to_le_bytes())
            .chain_update(up_bound.to_le_bytes());
        let mut tiles = Vec::new();
        for first in (0..lanes).step_by(MAX_LANES) {
            let end = (first + MAX_LANES).min(lanes);
            let tile = Projection::with_sums(
                end - first,
                outputs,
                &coefficients[first * outputs..end * outputs],
                &mut sums,
            )?;
            hash.update(tile.digest());
            tiles.push(tile);
        }
        check_sums(&sums, activation)?;
        let projection_bound = sums.into_iter().max().ok_or(Error::Domain)? * activation;
        Ok(Self {
            tiles,
            lanes,
            outputs,
            gate_bound,
            up_bound,
            residual_limit: SIGNED_MAX - projection_bound,
            digest: hash.finalize().into(),
        })
    }

    pub fn validate_inputs(&self, gate_q24: &[i64], up_q24: &[i64]) -> Result<(), Error> {
        self.validate_tile_inputs(self.lanes, gate_q24, up_q24)
    }

    pub fn validate_residual(&self, residual_q24: &[i64]) -> Result<(), Error> {
        if residual_q24.len() != self.outputs
            || residual_q24
                .iter()
                .any(|x| x.unsigned_abs() > self.residual_limit)
        {
            return Err(Error::Domain);
        }
        Ok(())
    }

    fn validate_tile_inputs(
        &self,
        lanes: usize,
        gate_q24: &[i64],
        up_q24: &[i64],
    ) -> Result<(), Error> {
        if gate_q24.len() != lanes
            || up_q24.len() != lanes
            || gate_q24
                .iter()
                .any(|x| x.unsigned_abs() > self.gate_bound << 24)
            || up_q24
                .iter()
                .any(|x| x.unsigned_abs() > self.up_bound << 24)
        {
            return Err(Error::Domain);
        }
        Ok(())
    }

    pub fn row(
        &self,
        session: [u8; 32],
        first: u64,
        layout: Layout,
        material: MaterialEncoding,
    ) -> Result<ProjectionRow<'_, 'a>, Error> {
        self.row_with_context(self.context(session, first), layout, material)
    }

    fn row_with_context(
        &self,
        context: Context,
        layout: Layout,
        material: MaterialEncoding,
    ) -> Result<ProjectionRow<'_, 'a>, Error> {
        context
            .first_tensor_index
            .checked_add(self.lanes as u64)
            .ok_or(Error::Domain)?;
        let binding = binding_with_material(context, self.lanes, layout, material);
        Ok(ProjectionRow {
            projection: self,
            context,
            session: context.session,
            first: context.first_tensor_index,
            layout,
            material,
            binding,
            nonce: Sha256::new()
                .chain_update(b"pllm.masked-wire.projected-row.v1\0")
                .chain_update(binding),
            words: Zeroizing::new(vec![0; self.outputs]),
            next: 0,
            evaluating: None,
        })
    }

    fn context(&self, session: [u8; 32], first_tensor_index: u64) -> Context {
        Context {
            plan: self.digest,
            session,
            operation: [1; 32],
            first_tensor_index,
        }
    }
}

/// Accumulates masked tiles on an evaluator, or their output masks on the
/// trusted issuer. The combined frame binds the ordered per-tile issuances.
pub struct ProjectionRow<'p, 'a> {
    projection: &'p TiledProjection<'a>,
    context: Context,
    session: [u8; 32],
    first: u64,
    layout: Layout,
    material: MaterialEncoding,
    binding: [u8; 32],
    nonce: Sha256,
    words: Zeroizing<Vec<u64>>,
    next: usize,
    evaluating: Option<bool>,
}

impl ProjectionRow<'_, '_> {
    pub fn next_tile(&self) -> Option<(Context, usize)> {
        let lanes = self
            .projection
            .tiles
            .get(self.next)?
            .geometry
            .input_elements();
        let context = Context {
            first_tensor_index: self.first + (self.next * MAX_LANES) as u64,
            ..self.context
        };
        Some((context, lanes))
    }

    fn tile(&self, binding: [u8; 32]) -> Result<&Projection<'_>, Error> {
        let (context, lanes) = self.next_tile().ok_or(Error::Consumed)?;
        if binding != binding_with_material(context, lanes, self.layout, self.material) {
            return Err(Error::Context);
        }
        Ok(&self.projection.tiles[self.next])
    }

    fn add(&mut self, nonce: [u8; 32], words: &[u64]) {
        self.nonce.update(nonce);
        for (sum, word) in self.words.iter_mut().zip(words) {
            *sum = sum.wrapping_add(*word) & mask(N);
        }
        self.next += 1;
    }

    pub fn prepare_next(
        &mut self,
        client: &mut Client,
        gate: &[i64],
        up: &[i64],
    ) -> Result<(Vec<u8>, Vec<u8>), Error> {
        if self.evaluating == Some(true) {
            return Err(Error::Context);
        }
        let tile = self.tile(client.binding)?;
        self.projection
            .validate_tile_inputs(tile.geometry.input_elements(), gate, up)?;
        let input = transport::encode_input(client, gate, up)?;
        let (release, correction) = client.prepare_public_projection(tile)?;
        self.evaluating = Some(false);
        self.add(release.nonce, &release.masks);
        Ok((input, correction))
    }

    pub fn evaluate_next(&mut self, output: MaskedOutput, correction: &[u8]) -> Result<(), Error> {
        if self.evaluating == Some(false) {
            return Err(Error::Context);
        }
        let (_, projected) = self.tile(output.binding)?.project(&output, correction)?;
        self.evaluating = Some(true);
        self.add(output.nonce, &projected);
        Ok(())
    }

    #[cfg(any(test, unix))]
    fn prepare_next_masked(&mut self, client: &mut Client) -> Result<Zeroizing<Vec<u8>>, Error> {
        if self.evaluating == Some(true) {
            return Err(Error::Context);
        }
        let tile = self.tile(client.binding)?;
        drop(client.inputs.take().ok_or(Error::Consumed)?);
        let (release, correction) = client.prepare_public_projection(tile)?;
        self.evaluating = Some(false);
        self.add(release.nonce, &release.masks);
        Ok(Zeroizing::new(correction))
    }

    /// Drive the next ordered tile on its already authenticated role and peer
    /// links. The caller owns the one-use attempt and its buffer reservation.
    pub fn evaluate_next_channel(
        &mut self,
        role: u8,
        mut read: impl FnMut(&mut [u8]) -> Result<(), Error>,
        mut exchange: impl FnMut(&[u8], usize) -> Result<Zeroizing<Vec<u8>>, Error>,
    ) -> Result<(), Error> {
        let (context, width) = self.next_tile().ok_or(Error::Consumed)?;
        let sizes = transport::material_packet_bytes(width, self.layout, self.material)?;
        let material_bytes = *sizes.get(usize::from(role)).ok_or(Error::Context)?;
        let input_bytes = transport::PACKET_HEADER + (2 * width * usize::from(N)).div_ceil(8);
        let peer_bound = resources_with_layout(width, self.layout)?.peer_frame_bytes;
        let mut receive = |size| -> Result<_, Error> {
            let mut bytes = Zeroizing::new(vec![0; size]);
            read(&mut bytes)?;
            Ok(bytes)
        };
        let material = receive(material_bytes)?;
        let mut party = transport::import_party_with_material(
            &material, context, width, self.layout, role, self.material,
        )?;
        drop(material);
        let correction = receive(frame_bytes(self.projection.outputs)?)?;
        let input = receive(input_bytes)?;
        let mut frame = Zeroizing::new(transport::start(&mut party, &input)?);
        drop(input);
        for _ in 0..self.layout.rounds() {
            let incoming = exchange(&frame, peer_bound)?;
            if !(super::HEADER..=peer_bound).contains(&incoming.len()) {
                return Err(Error::Context);
            }
            match party.advance(&incoming)? {
                Step::Send(next) => frame = Zeroizing::new(next),
                Step::Done(output) => return self.evaluate_next(output, &correction),
            }
        }
        Err(Error::Context)
    }

    pub fn finish_release(self) -> Result<Release, Error> {
        self.finish(false)
    }

    pub fn finish_masked(self) -> Result<Vec<u8>, Error> {
        let result = self.finish(true)?;
        Ok(frame(OUTPUT, &result.binding, &result.nonce, &result.masks))
    }

    /// Fold a private Q24 residual into the final tile sum before release.
    /// Each evaluator sees the masked projection and only a re-masked addend.
    pub fn finish_masked_with_residual(self, addend: &[u8]) -> Result<Vec<u8>, Error> {
        let result = self.masked_residual(addend)?;
        Ok(frame(
            result.magic,
            &result.binding,
            &result.nonce,
            &result.masks,
        ))
    }

    fn masked_residual(self, addend: &[u8]) -> Result<Release, Error> {
        self.masked_residual_with_binding(addend, |_| {})
    }

    fn masked_residual_with_binding(
        self,
        addend: &[u8],
        bind: impl FnOnce(&mut Release),
    ) -> Result<Release, Error> {
        let mut result = self.finish(true)?;
        bind(&mut result);
        let words = read_words(
            addend,
            RESIDUAL_INPUT,
            &result.binding,
            &result.nonce,
            result.masks.len(),
        )?;
        for (projected, addend) in result.masks.iter_mut().zip(words) {
            *projected = projected.wrapping_add(addend) & mask(N);
        }
        result.magic = RESIDUAL_OUTPUT;
        Ok(result)
    }

    /// Consume the projection release and issue a fresh mask for the sum.
    /// Send the addend frame to both evaluators; retain only the sum release.
    pub fn prepare_residual(self, residual_q24: &[i64]) -> Result<(Release, Vec<u8>), Error> {
        self.prepare_residual_with_binding(residual_q24, |_| {})
    }

    fn prepare_residual_with_binding(
        self,
        residual_q24: &[i64],
        bind: impl FnOnce(&mut Release),
    ) -> Result<(Release, Vec<u8>), Error> {
        self.projection.validate_residual(residual_q24)?;
        let mut release = self.finish(false)?;
        bind(&mut release);
        let mut addend = Zeroizing::new(Vec::with_capacity(residual_q24.len()));
        for (&residual, projected_mask) in residual_q24.iter().zip(release.masks.iter_mut()) {
            let sum_mask = random(N)?;
            addend.push(
                (residual as u64)
                    .wrapping_add(sum_mask)
                    .wrapping_sub(*projected_mask)
                    & mask(N),
            );
            *projected_mask = sum_mask;
        }
        let packet = frame(RESIDUAL_INPUT, &release.binding, &release.nonce, &addend);
        release.magic = RESIDUAL_OUTPUT;
        Ok((release, packet))
    }

    fn finish(self, evaluating: bool) -> Result<Release, Error> {
        if self.next != self.projection.tiles.len() || self.evaluating != Some(evaluating) {
            return Err(Error::Context);
        }
        Ok(Release {
            binding: self.binding,
            nonce: self.nonce.finalize().into(),
            masks: self.words,
            magic: OUTPUT,
        })
    }
}

/// One-use client release authority for the declared final row.
pub struct Release {
    binding: [u8; 32],
    nonce: [u8; 32],
    masks: Zeroizing<Vec<u64>>,
    magic: &'static [u8; 8],
}

impl Client {
    /// Retire the original output release path and issue one reusable-by-both-
    /// roles correction for this issuance. Prepare once, before evaluator work.
    pub fn prepare_public_projection(
        &mut self,
        projection: &Projection<'_>,
    ) -> Result<(Release, Vec<u8>), Error> {
        let masks = self.outputs.take().ok_or(Error::Consumed)?;
        let mut correction = projection.multiply(&masks)?;
        let mut output_masks = Zeroizing::new(Vec::with_capacity(correction.len()));
        for word in correction.iter_mut() {
            let output_mask = random(N)?;
            output_masks.push(output_mask);
            *word = word.wrapping_sub(output_mask) & mask(N);
        }
        let binding = projection.binding(&self.binding);
        Ok((
            Release {
                binding,
                nonce: self.nonce,
                masks: output_masks,
                magic: OUTPUT,
            },
            frame(CORRECTION, &binding, &self.nonce, &correction),
        ))
    }
}

impl Release {
    /// Release exact signed Q24 only after both evaluators return the same frame.
    pub fn decode(self, left: &[u8], right: &[u8]) -> Result<Vec<i64>, Error> {
        if left != right {
            return Err(Error::Context);
        }
        let words = read_words(
            left,
            self.magic,
            &self.binding,
            &self.nonce,
            self.masks.len(),
        )?;
        Ok(words
            .zip(self.masks.iter())
            .map(|(value, mask)| signed(value.wrapping_sub(*mask) & super::mask(N), N))
            .collect())
    }
}

pub fn frame_bytes(outputs: usize) -> Result<usize, Error> {
    if !(1..=MAX_OUTPUTS).contains(&outputs) {
        return Err(Error::Resource);
    }
    Ok(HEADER + outputs * 8)
}

fn frame(magic: &[u8; 8], binding: &[u8; 32], nonce: &[u8; 32], words: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER + words.len() * 8);
    bytes.extend(magic);
    bytes.extend(binding);
    bytes.extend(nonce);
    bytes.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    bytes
}

fn read_words<'a>(
    bytes: &'a [u8],
    magic: &[u8; 8],
    binding: &[u8; 32],
    nonce: &[u8; 32],
    outputs: usize,
) -> Result<impl Iterator<Item = u64> + 'a, Error> {
    read_ring_words(bytes, magic, binding, nonce, outputs, N)
}

fn read_ring_words<'a>(
    bytes: &'a [u8],
    magic: &[u8; 8],
    binding: &[u8; 32],
    nonce: &[u8; 32],
    outputs: usize,
    bits: u8,
) -> Result<impl Iterator<Item = u64> + 'a, Error> {
    if bytes.len() != frame_bytes(outputs)?
        || &bytes[..8] != magic
        || bytes[8..40] != *binding
        || bytes[40..72] != *nonce
    {
        return Err(Error::Context);
    }
    let words = bytes[HEADER..]
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().expect("eight-byte word")));
    if words.clone().any(|word| word > mask(bits)) {
        return Err(Error::Domain);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        Context {
            plan: [1; 32],
            session: [2; 32],
            operation: [3; 32],
            first_tensor_index: 0,
        }
    }

    #[test]
    fn releases_projection_only_and_rejects_other_issuances_or_coefficients() {
        let weights = [4, mask(N) - 2];
        let projection = Projection::new(2, 1, &weights).unwrap();
        let other = Projection::new(2, 1, &[4, 3]).unwrap();
        let (mut client, _) = issue_reference(context(), 2).unwrap();
        let (release, correction) = client.prepare_public_projection(&projection).unwrap();
        let input = client.encode(&[1, -1], &[1, 1]).unwrap();
        let (other_client, _) = issue_reference(context(), 2).unwrap();
        let masked = |nonce| MaskedOutput {
            binding: input.binding,
            nonce,
            values: Zeroizing::new(vec![0, 0]),
        };
        assert_eq!(
            projection.evaluate(masked(other_client.nonce), &correction),
            Err(Error::Context)
        );
        assert_eq!(
            other.evaluate(masked(input.nonce), &correction),
            Err(Error::Context)
        );
        assert_eq!(client.decode(&masked(input.nonce)), Err(Error::Consumed));
        let packet = projection
            .evaluate(masked(input.nonce), &correction)
            .unwrap();
        assert_eq!(release.decode(&packet, &correction), Err(Error::Context));
        assert!(matches!(
            Projection::new(1, 1, &[1 << 20]),
            Err(Error::Domain)
        ));
    }

    #[test]
    fn tiled_projection_binds_tail_and_checks_the_total_accumulator_range() {
        let lanes = MAX_LANES + 1;
        let mut coefficients = vec![0; lanes];
        coefficients[0] = 3;
        coefficients[MAX_LANES] = mask(N) - 1;
        let projection = TiledProjection::new(lanes, 1, &coefficients, 1, 1).unwrap();
        let row = || {
            projection
                .row([3; 32], 0, Layout::Unfused, MaterialEncoding::Full)
                .unwrap()
        };
        let mut issuer = row();
        let mut evaluator = row();
        assert_eq!(row().finish_masked(), Err(Error::Context));
        while let Some((context, width)) = issuer.next_tile() {
            let (mut client, _) = issue_reference(context, width).unwrap();
            let output = MaskedOutput {
                binding: client.binding,
                nonce: client.nonce,
                values: Zeroizing::new(
                    client
                        .outputs
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|&r| (r + 7) & mask(N))
                        .collect(),
                ),
            };
            let mut inputs = vec![0; width];
            inputs[0] = (1 << 24) + 1;
            assert_eq!(
                issuer.prepare_next(&mut client, &inputs, &inputs),
                Err(Error::Domain)
            );
            inputs[0] = 0;
            let (_, correction) = issuer.prepare_next(&mut client, &inputs, &inputs).unwrap();
            evaluator.evaluate_next(output, &correction).unwrap();
        }
        let masked = evaluator.finish_masked().unwrap();
        assert_eq!(
            issuer
                .finish_release()
                .unwrap()
                .decode(&masked, &masked)
                .unwrap(),
            vec![7]
        );

        coefficients[0] = 1 << 26;
        coefficients[MAX_LANES] = 1 << 26;
        assert!(matches!(
            TiledProjection::new(lanes, 1, &coefficients, 1, 1),
            Err(Error::Domain)
        ));
    }

    #[test]
    fn masked_residual_consumes_projection_and_binds_the_sum_to_the_row() {
        let projection = TiledProjection::new(1, 1, &[3], 1, 1).unwrap();
        assert_eq!(
            projection.validate_residual(&[i64::MIN]),
            Err(Error::Domain)
        );
        assert_eq!(projection.validate_residual(&[]), Err(Error::Domain));
        let complete_rows = |index| {
            let mut issuer = projection
                .row([3; 32], index, Layout::Unfused, MaterialEncoding::Full)
                .unwrap();
            let mut evaluator = projection
                .row([3; 32], index, Layout::Unfused, MaterialEncoding::Full)
                .unwrap();
            let (context, width) = issuer.next_tile().unwrap();
            let (mut client, _) = issue_reference(context, width).unwrap();
            let output = MaskedOutput {
                binding: client.binding,
                nonce: client.nonce,
                values: Zeroizing::new(vec![(client.outputs.as_ref().unwrap()[0] + 7) & mask(N)]),
            };
            let (_, correction) = issuer.prepare_next(&mut client, &[0], &[0]).unwrap();
            evaluator.evaluate_next(output, &correction).unwrap();
            (issuer, evaluator)
        };
        let (issuer, evaluator) = complete_rows(0);
        let (release, addend) = issuer.prepare_residual(&[-37]).unwrap();
        let (_, other_evaluator) = complete_rows(1);
        assert_eq!(
            other_evaluator.finish_masked_with_residual(&addend),
            Err(Error::Context)
        );
        let result = evaluator.finish_masked_with_residual(&addend).unwrap();
        assert_eq!(release.decode(&result, &result).unwrap(), vec![-16]);

        let (issuer, evaluator) = complete_rows(0);
        let (release, _) = issuer.prepare_residual(&[-37]).unwrap();
        let projection = evaluator.finish_masked().unwrap();
        assert_eq!(
            release.decode(&projection, &projection),
            Err(Error::Context)
        );
    }
}
