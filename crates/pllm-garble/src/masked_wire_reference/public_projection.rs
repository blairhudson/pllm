//! Bounded public Q12 projection from a masked gated activation to masked Q24.
//! Honest-but-curious, non-colluding evaluators and a trusted client/dealer.
//! Coefficients are a public declaration; callers own authentication and transport.
use super::*;
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};

const MAX_OUTPUTS: usize = 4096;
const CORRECTION: &[u8; 8] = b"PLLMPJ01";
const OUTPUT: &[u8; 8] = b"PLLMPJ02";
const HEADER: usize = 8 + 32 + 32;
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
        for row in coefficients.chunks_exact(lanes) {
            let mut abs_sum = 0;
            for &word in row {
                if word > mask(N) {
                    return Err(Error::Domain);
                }
                abs_sum += signed(word, N).unsigned_abs();
                hash.update(word.to_le_bytes());
            }
            if abs_sum > ((1 << (N - 1)) - 1) / MAX_ACTIVATION_Q12 {
                return Err(Error::Domain);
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
        Ok(frame(OUTPUT, &binding, &output.nonce, &projected))
    }
}

/// One-use client release authority for the projection result only.
pub struct Release {
    binding: [u8; 32],
    nonce: [u8; 32],
    masks: Zeroizing<Vec<u64>>,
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
        let words = read_words(left, OUTPUT, &self.binding, &self.nonce, self.masks.len())?;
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
    if words.clone().any(|word| word > mask(N)) {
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
}
