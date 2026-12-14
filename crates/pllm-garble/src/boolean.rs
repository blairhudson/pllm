//! Experimental Boolean free-XOR and half-gates primitives.
//!
//! This is an independent implementation of Zahur, Rosulek, and Evans (2015),
//! Figure 2. It uses the fixed-key AES Davies-Meyer hash described in their
//! Definition 2. It has not received an independent cryptographic review.

use aes::cipher::{BlockEncrypt, KeyInit};
use aes::Aes128;
use sha2::{Digest as _, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroize;

pub(crate) mod shared_codec;

pub(crate) const LABEL_BYTES: usize = 16;
pub(crate) const CIRCUIT_ID_BYTES: usize = 32;
pub(crate) const MAX_REFERENCE_WIRES: usize = 2_000_000;
pub(crate) const MAX_REFERENCE_AND_GATES: usize = 1_000_000;
pub(crate) const MAX_REFERENCE_INPUTS: usize = 131_072;
pub(crate) const MAX_REFERENCE_OUTPUTS: usize = 131_072;
const CIRCUIT_TWEAK_DOMAIN: &[u8] = b"pllm.garble.half_gates.circuit_tweak.v1";

#[derive(Clone, Eq, PartialEq)]
pub(crate) struct BooleanLabel([u8; LABEL_BYTES]);

impl BooleanLabel {
    fn selection_bit(&self) -> bool {
        self.0[LABEL_BYTES - 1] & 1 == 1
    }
}

impl Drop for BooleanLabel {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

pub(crate) struct BooleanWireEncoding {
    zero: [u8; LABEL_BYTES],
    delta: [u8; LABEL_BYTES],
}

impl BooleanWireEncoding {
    fn encode(&self, value: bool) -> BooleanLabel {
        BooleanLabel(if value {
            xor_block(self.zero, self.delta)
        } else {
            self.zero
        })
    }

    fn decode(&self, label: &BooleanLabel) -> Result<bool, String> {
        if bool::from(label.0.ct_eq(&self.zero)) {
            Ok(false)
        } else if bool::from(label.0.ct_eq(&xor_block(self.zero, self.delta))) {
            Ok(true)
        } else {
            Err("Boolean label does not belong to this wire".into())
        }
    }
}

impl Drop for BooleanWireEncoding {
    fn drop(&mut self) {
        self.zero.zeroize();
        self.delta.zeroize();
    }
}

pub(crate) struct HalfGate {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    gate_index: u64,
    generator_table: [u8; LABEL_BYTES],
    evaluator_table: [u8; LABEL_BYTES],
}

impl HalfGate {
    fn evaluate(self, left: &BooleanLabel, right: &BooleanLabel) -> BooleanLabel {
        let mut left_hash = fixed_key_hash(&left.0, &self.circuit_id, self.gate_index, 0);
        let mut right_hash = fixed_key_hash(&right.0, &self.circuit_id, self.gate_index, 1);
        let mut generator = if left.selection_bit() {
            xor_block(left_hash, self.generator_table)
        } else {
            left_hash
        };
        let mut evaluator = if right.selection_bit() {
            xor_block(right_hash, xor_block(self.evaluator_table, left.0))
        } else {
            right_hash
        };
        let output = BooleanLabel(xor_block(generator, evaluator));
        left_hash.zeroize();
        right_hash.zeroize();
        generator.zeroize();
        evaluator.zeroize();
        output
    }
}

impl Drop for HalfGate {
    fn drop(&mut self) {
        self.generator_table.zeroize();
        self.evaluator_table.zeroize();
    }
}

struct BooleanGarbler {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    delta: [u8; LABEL_BYTES],
    next_gate: u64,
}

impl BooleanGarbler {
    fn new() -> Result<Self, String> {
        let mut circuit_id = [0_u8; CIRCUIT_ID_BYTES];
        getrandom::fill(&mut circuit_id).map_err(|error| error.to_string())?;
        let mut delta = [0_u8; LABEL_BYTES];
        getrandom::fill(&mut delta).map_err(|error| error.to_string())?;
        delta[LABEL_BYTES - 1] |= 1;
        Ok(Self {
            circuit_id,
            delta,
            next_gate: 0,
        })
    }

    fn wire(&self) -> Result<BooleanWireEncoding, String> {
        let mut zero = [0_u8; LABEL_BYTES];
        getrandom::fill(&mut zero).map_err(|error| error.to_string())?;
        Ok(BooleanWireEncoding {
            zero,
            delta: self.delta,
        })
    }

    fn xor(
        &self,
        left: &BooleanWireEncoding,
        right: &BooleanWireEncoding,
    ) -> Result<BooleanWireEncoding, String> {
        self.require_compatible(left)?;
        self.require_compatible(right)?;
        Ok(BooleanWireEncoding {
            zero: xor_block(left.zero, right.zero),
            delta: self.delta,
        })
    }

    fn not(&self, input: &BooleanWireEncoding) -> Result<BooleanWireEncoding, String> {
        self.require_compatible(input)?;
        Ok(BooleanWireEncoding {
            zero: xor_block(input.zero, self.delta),
            delta: self.delta,
        })
    }

    fn garble_and(
        &mut self,
        left: &BooleanWireEncoding,
        right: &BooleanWireEncoding,
    ) -> Result<(HalfGate, BooleanWireEncoding), String> {
        self.require_compatible(left)?;
        self.require_compatible(right)?;
        let gate_index = self.next_gate;
        self.next_gate = self
            .next_gate
            .checked_add(1)
            .ok_or("Boolean half-gate index is exhausted")?;

        let mut left_one = xor_block(left.zero, self.delta);
        let mut right_one = xor_block(right.zero, self.delta);
        let left_permute = left.zero[LABEL_BYTES - 1] & 1 == 1;
        let right_permute = right.zero[LABEL_BYTES - 1] & 1 == 1;
        let mut left_zero_hash = fixed_key_hash(&left.zero, &self.circuit_id, gate_index, 0);
        let mut left_one_hash = fixed_key_hash(&left_one, &self.circuit_id, gate_index, 0);
        let mut right_zero_hash = fixed_key_hash(&right.zero, &self.circuit_id, gate_index, 1);
        let mut right_one_hash = fixed_key_hash(&right_one, &self.circuit_id, gate_index, 1);

        let mut generator_table = xor_block(left_zero_hash, left_one_hash);
        if right_permute {
            generator_table = xor_block(generator_table, self.delta);
        }
        let mut generator_zero = if left_permute {
            xor_block(left_zero_hash, generator_table)
        } else {
            left_zero_hash
        };

        let evaluator_table = xor_block(xor_block(right_zero_hash, right_one_hash), left.zero);
        let mut evaluator_zero = if right_permute {
            xor_block(right_zero_hash, xor_block(evaluator_table, left.zero))
        } else {
            right_zero_hash
        };
        let output = BooleanWireEncoding {
            zero: xor_block(generator_zero, evaluator_zero),
            delta: self.delta,
        };
        left_one.zeroize();
        right_one.zeroize();
        left_zero_hash.zeroize();
        left_one_hash.zeroize();
        right_zero_hash.zeroize();
        right_one_hash.zeroize();
        generator_zero.zeroize();
        evaluator_zero.zeroize();
        Ok((
            HalfGate {
                circuit_id: self.circuit_id,
                gate_index,
                generator_table,
                evaluator_table,
            },
            output,
        ))
    }

    fn require_compatible(&self, wire: &BooleanWireEncoding) -> Result<(), String> {
        if wire.delta != self.delta {
            return Err("Boolean wire belongs to a different garbling circuit".into());
        }
        Ok(())
    }
}

impl Drop for BooleanGarbler {
    fn drop(&mut self) {
        self.delta.zeroize();
    }
}

fn evaluate_xor(left: &BooleanLabel, right: &BooleanLabel) -> BooleanLabel {
    BooleanLabel(xor_block(left.0, right.0))
}

fn evaluate_not(input: &BooleanLabel) -> BooleanLabel {
    input.clone()
}

pub(crate) fn fixed_key_hash(
    label: &[u8; LABEL_BYTES],
    circuit_id: &[u8; CIRCUIT_ID_BYTES],
    gate_index: u64,
    half: u8,
) -> [u8; LABEL_BYTES] {
    let mut key = double_gf128(*label);
    let gate_tweak = u128::from(gate_index)
        .checked_mul(2)
        .and_then(|value| value.checked_add(u128::from(half)))
        .expect("u64 gate index and one-bit half fit u128")
        .to_be_bytes();
    let mut tweak = [0_u8; LABEL_BYTES];
    let mut circuit_hasher = Sha256::new();
    circuit_hasher.update(CIRCUIT_TWEAK_DOMAIN);
    circuit_hasher.update(circuit_id);
    let circuit_tweak = circuit_hasher.finalize();
    tweak.copy_from_slice(&circuit_tweak[..LABEL_BYTES]);
    for (byte, gate_byte) in tweak[8..].iter_mut().zip(&gate_tweak[8..]) {
        *byte ^= gate_byte;
    }
    key = xor_block(key, tweak);
    let mut block = key.into();
    Aes128::new(&[0_u8; LABEL_BYTES].into()).encrypt_block(&mut block);
    let mut output: [u8; LABEL_BYTES] = block.into();
    block.zeroize();
    output = xor_block(output, key);
    key.zeroize();
    output
}

fn double_gf128(mut value: [u8; LABEL_BYTES]) -> [u8; LABEL_BYTES] {
    let carry = value[0] >> 7;
    for index in 0..LABEL_BYTES - 1 {
        value[index] = (value[index] << 1) | (value[index + 1] >> 7);
    }
    value[LABEL_BYTES - 1] <<= 1;
    value[LABEL_BYTES - 1] ^= 0x87_u8.wrapping_mul(carry);
    value
}

pub(crate) fn xor_block(left: [u8; LABEL_BYTES], right: [u8; LABEL_BYTES]) -> [u8; LABEL_BYTES] {
    let mut output = [0_u8; LABEL_BYTES];
    for index in 0..LABEL_BYTES {
        output[index] = left[index] ^ right[index];
    }
    output
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BooleanWire {
    index: usize,
    circuit_id: [u8; CIRCUIT_ID_BYTES],
}

enum BooleanInstruction {
    Constant(BooleanLabel),
    Xor {
        left: usize,
        right: usize,
    },
    Not {
        input: usize,
    },
    And {
        left: usize,
        right: usize,
        gate: HalfGate,
    },
    LogRow {
        inputs: Vec<usize>,
        program: Box<crate::logrow::LogRowProgram>,
    },
}

// Retained-selection admission prices three live capacities for both growing
// arrays (including a reallocation overlap) at 384 bytes per circuit wire.
const _: () = assert!(
    3 * (std::mem::size_of::<BooleanInstruction>() + std::mem::size_of::<BooleanWireEncoding>())
        <= 384
);

pub struct BooleanCircuitBuilder {
    garbler: BooleanGarbler,
    encodings: Vec<BooleanWireEncoding>,
    instructions: Vec<BooleanInstruction>,
    input_count: usize,
    and_gate_count: usize,
    lookup_material_bytes: usize,
    wire_limit: usize,
}

impl BooleanCircuitBuilder {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            garbler: BooleanGarbler::new()?,
            encodings: Vec::new(),
            instructions: Vec::new(),
            input_count: 0,
            and_gate_count: 0,
            lookup_material_bytes: 0,
            wire_limit: MAX_REFERENCE_WIRES,
        })
    }

    pub(crate) fn with_wire_limit(wire_limit: usize) -> Result<Self, String> {
        if wire_limit == 0 || wire_limit > MAX_REFERENCE_WIRES {
            return Err("Boolean circuit wire admission exceeds the reference limit".into());
        }
        Ok(Self {
            wire_limit,
            ..Self::new()?
        })
    }

    pub(crate) fn and_gate_count(&self) -> usize {
        self.and_gate_count
    }

    pub fn input(&mut self) -> Result<BooleanWire, String> {
        if !self.instructions.is_empty() {
            return Err("Boolean circuit inputs must be declared before gates".into());
        }
        if self.input_count >= MAX_REFERENCE_INPUTS {
            return Err("Boolean reference circuit input limit exceeded".into());
        }
        self.reserve_wire(false)?;
        let wire = BooleanWire {
            index: self.encodings.len(),
            circuit_id: self.garbler.circuit_id,
        };
        self.encodings.push(self.garbler.wire()?);
        self.input_count += 1;
        Ok(wire)
    }

    pub fn input_word(&mut self, width: usize) -> Result<Vec<BooleanWire>, String> {
        if width == 0 || width > 128 {
            return Err("Boolean input word width must be between 1 and 128".into());
        }
        (0..width).map(|_| self.input()).collect()
    }

    pub fn constant(&mut self, value: bool) -> Result<BooleanWire, String> {
        self.reserve_wire(true)?;
        let encoding = self.garbler.wire()?;
        let label = encoding.encode(value);
        let wire = BooleanWire {
            index: self.encodings.len(),
            circuit_id: self.garbler.circuit_id,
        };
        self.encodings.push(encoding);
        self.instructions.push(BooleanInstruction::Constant(label));
        Ok(wire)
    }

    pub fn xor(&mut self, left: BooleanWire, right: BooleanWire) -> Result<BooleanWire, String> {
        let left_encoding = self.encoding(left)?;
        let right_encoding = self.encoding(right)?;
        let output = self.garbler.xor(left_encoding, right_encoding)?;
        self.reserve_wire(true)?;
        let wire = BooleanWire {
            index: self.encodings.len(),
            circuit_id: self.garbler.circuit_id,
        };
        self.encodings.push(output);
        self.instructions.push(BooleanInstruction::Xor {
            left: left.index,
            right: right.index,
        });
        Ok(wire)
    }

    pub fn not(&mut self, input: BooleanWire) -> Result<BooleanWire, String> {
        let output = self.garbler.not(self.encoding(input)?)?;
        self.reserve_wire(true)?;
        let wire = BooleanWire {
            index: self.encodings.len(),
            circuit_id: self.garbler.circuit_id,
        };
        self.encodings.push(output);
        self.instructions
            .push(BooleanInstruction::Not { input: input.index });
        Ok(wire)
    }

    pub fn and(&mut self, left: BooleanWire, right: BooleanWire) -> Result<BooleanWire, String> {
        if self.and_gate_count >= MAX_REFERENCE_AND_GATES {
            return Err("Boolean reference circuit AND-gate limit exceeded".into());
        }
        let left_encoding = clone_encoding(self.encoding(left)?);
        let right_encoding = clone_encoding(self.encoding(right)?);
        let (gate, output) = self.garbler.garble_and(&left_encoding, &right_encoding)?;
        self.reserve_wire(true)?;
        let wire = BooleanWire {
            index: self.encodings.len(),
            circuit_id: self.garbler.circuit_id,
        };
        self.encodings.push(output);
        self.instructions.push(BooleanInstruction::And {
            left: left.index,
            right: right.index,
            gate,
        });
        self.and_gate_count += 1;
        Ok(wire)
    }

    pub fn add_unsigned(
        &mut self,
        left: &[BooleanWire],
        right: &[BooleanWire],
    ) -> Result<(Vec<BooleanWire>, BooleanWire), String> {
        if left.is_empty() || left.len() != right.len() {
            return Err("Boolean unsigned addends must have the same nonzero width".into());
        }
        let mut carry = self.constant(false)?;
        let mut sum = Vec::new();
        sum.try_reserve_exact(left.len())
            .map_err(|_| "Boolean adder output allocation failed")?;
        for (&left_bit, &right_bit) in left.iter().zip(right) {
            let either = self.xor(left_bit, right_bit)?;
            let sum_bit = self.xor(either, carry)?;
            let both = self.and(left_bit, right_bit)?;
            let carry_either = self.and(carry, either)?;
            carry = self.xor(both, carry_either)?;
            sum.push(sum_bit);
        }
        Ok((sum, carry))
    }

    /// Embed a bounded LogRow LUT in this one-use circuit. Only opaque wire
    /// labels cross the lookup/arithmetic boundary; no intermediate is decoded.
    pub fn logrow_lookup(
        &mut self,
        input: &[BooleanWire],
        output_bits: usize,
        table: &[u16],
    ) -> Result<Vec<BooleanWire>, String> {
        if !(1..=12).contains(&input.len())
            || !(1..=16).contains(&output_bits)
            || table.len() != 1 << input.len()
            || table.iter().any(|&v| usize::from(v) >= 1 << output_bits)
        {
            return Err("embedded LogRow dimensions or table exceed their bounds".into());
        }
        let bytes = (2 * input.len() - 1 + input.len() * output_bits) * LABEL_BYTES
            + (table.len() * output_bits).div_ceil(8);
        let total = self
            .lookup_material_bytes
            .checked_add(bytes)
            .ok_or("embedded LogRow material size overflow")?;
        if total > 16 << 20 || self.encodings.len() + output_bits > self.wire_limit {
            return Err("embedded LogRow material or wire limit exceeded".into());
        }
        let zero = zeroize::Zeroizing::new(
            input
                .iter()
                .map(|&wire| self.encoding(wire).map(|encoding| encoding.zero))
                .collect::<Result<Vec<_>, _>>()?,
        );
        self.encodings
            .try_reserve(output_bits)
            .map_err(|_| "LogRow wire allocation failed")?;
        self.instructions
            .try_reserve(1)
            .map_err(|_| "LogRow instruction allocation failed")?;
        let (outputs, program) =
            crate::logrow::prepare_embedded(zero, self.garbler.delta, output_bits, table)?;
        let mut wires = Vec::with_capacity(output_bits);
        for &zero in outputs.iter() {
            wires.push(BooleanWire {
                index: self.encodings.len(),
                circuit_id: self.garbler.circuit_id,
            });
            self.encodings.push(BooleanWireEncoding {
                zero,
                delta: self.garbler.delta,
            });
        }
        self.instructions.push(BooleanInstruction::LogRow {
            inputs: input.iter().map(|wire| wire.index).collect(),
            program: Box::new(program),
        });
        self.lookup_material_bytes = total;
        Ok(wires)
    }

    pub fn multiply_unsigned(
        &mut self,
        left: &[BooleanWire],
        right: &[BooleanWire],
    ) -> Result<Vec<BooleanWire>, String> {
        if left.is_empty() || left.len() != right.len() || left.len() > 64 {
            return Err(
                "Boolean unsigned factors must have the same width between 1 and 64".into(),
            );
        }
        self.multiply_unsigned_wide(left, right)
    }

    pub fn multiply_unsigned_wide(
        &mut self,
        left: &[BooleanWire],
        right: &[BooleanWire],
    ) -> Result<Vec<BooleanWire>, String> {
        if left.is_empty() || right.is_empty() {
            return Err("Boolean unsigned factors must be nonempty".into());
        }
        let width = left
            .len()
            .checked_add(right.len())
            .ok_or("Boolean product width overflows usize")?;
        if width > 128 {
            return Err("Boolean product width exceeds 128 bits".into());
        }
        let zero = self.constant(false)?;
        let mut product = vec![zero; width];
        for (shift, &right_bit) in right.iter().enumerate() {
            let mut partial = vec![zero; width];
            for (index, &left_bit) in left.iter().enumerate() {
                partial[index + shift] = self.and(left_bit, right_bit)?;
            }
            product = self.add_unsigned(&product, &partial)?.0;
        }
        Ok(product)
    }

    pub fn constant_word(&mut self, value: u128, width: usize) -> Result<Vec<BooleanWire>, String> {
        if width == 0 || width > 128 || (width < 128 && value >= (1_u128 << width)) {
            return Err("Boolean constant does not fit its declared width".into());
        }
        (0..width)
            .map(|shift| self.constant(value & (1_u128 << shift) != 0))
            .collect()
    }

    pub fn multiply_by_public(
        &mut self,
        input: &[BooleanWire],
        factor: u128,
        output_width: usize,
    ) -> Result<Vec<BooleanWire>, String> {
        if input.is_empty() || output_width == 0 || output_width > 128 {
            return Err("Boolean public multiplication width is invalid".into());
        }
        let zero = self.constant(false)?;
        let mut product = vec![zero; output_width];
        for shift in 0..128 {
            if factor & (1_u128 << shift) == 0 {
                continue;
            }
            let mut partial = vec![zero; output_width];
            for (index, &bit) in input.iter().enumerate() {
                if index + shift < output_width {
                    partial[index + shift] = bit;
                }
            }
            product = self.add_unsigned(&product, &partial)?.0;
        }
        Ok(product)
    }

    pub fn compare_unsigned_to_constant(
        &mut self,
        value: &[BooleanWire],
        constant: u128,
    ) -> Result<(BooleanWire, BooleanWire), String> {
        if value.is_empty() || value.len() > 128 {
            return Err("Boolean comparison width must be between 1 and 128".into());
        }
        if value.len() < 128 && constant >= (1_u128 << value.len()) {
            return Err("Boolean comparison constant does not fit the value width".into());
        }
        let mut less = self.constant(false)?;
        let mut equal = self.constant(true)?;
        for index in (0..value.len()).rev() {
            if constant & (1_u128 << index) != 0 {
                let not_value = self.not(value[index])?;
                let newly_less = self.and(equal, not_value)?;
                less = self.xor(less, newly_less)?;
                equal = self.and(equal, value[index])?;
            } else {
                let not_value = self.not(value[index])?;
                equal = self.and(equal, not_value)?;
            }
        }
        Ok((less, equal))
    }

    pub fn compare_unsigned(
        &mut self,
        left: &[BooleanWire],
        right: &[BooleanWire],
    ) -> Result<(BooleanWire, BooleanWire), String> {
        if left.is_empty() || left.len() != right.len() || left.len() > 128 {
            return Err("Boolean comparison operands must share a width up to 128".into());
        }
        let mut less = self.constant(false)?;
        let mut equal = self.constant(true)?;
        for (&left_bit, &right_bit) in left.iter().zip(right).rev() {
            let not_left = self.not(left_bit)?;
            let left_less = self.and(not_left, right_bit)?;
            let newly_less = self.and(equal, left_less)?;
            less = self.xor(less, newly_less)?;
            let different = self.xor(left_bit, right_bit)?;
            let same = self.not(different)?;
            equal = self.and(equal, same)?;
        }
        Ok((less, equal))
    }

    pub fn subtract_unsigned(
        &mut self,
        left: &[BooleanWire],
        right: &[BooleanWire],
    ) -> Result<(Vec<BooleanWire>, BooleanWire), String> {
        if left.is_empty() || left.len() != right.len() || left.len() > 128 {
            return Err("Boolean subtraction operands must share a width up to 128".into());
        }
        let mut borrow = self.constant(false)?;
        let mut difference = Vec::new();
        difference
            .try_reserve_exact(left.len())
            .map_err(|_| "Boolean subtraction output allocation failed")?;
        for (&left_bit, &right_bit) in left.iter().zip(right) {
            let either = self.xor(left_bit, right_bit)?;
            difference.push(self.xor(either, borrow)?);
            let not_left = self.not(left_bit)?;
            let direct_borrow = self.and(not_left, right_bit)?;
            let same = self.not(either)?;
            let carried_borrow = self.and(borrow, same)?;
            borrow = self.xor(direct_borrow, carried_borrow)?;
        }
        Ok((difference, borrow))
    }

    /// Divide a signed two's-complement secret by a positive public divisor,
    /// rounding to the nearest integer with exact ties to even. In particular,
    /// a negative half-tie is rounded symmetrically rather than toward zero.
    /// The public divisor is bounded because restoring division adds a fixed
    /// 9-bit remainder circuit for every input bit.
    pub fn divide_signed_by_public_ties_even(
        &mut self,
        input: &[BooleanWire],
        divisor: u16,
    ) -> Result<Vec<BooleanWire>, String> {
        if !(2..=64).contains(&input.len()) || !(1..=256).contains(&divisor) {
            return Err("Boolean signed/public division dimensions are invalid".into());
        }
        for &bit in input {
            self.encoding(bit)?;
        }
        if divisor == 1 {
            return Ok(input.to_vec());
        }

        let sign = input[input.len() - 1];
        let magnitude = self.absolute_signed(input)?;
        let zero = self.constant(false)?;
        let denominator = self.constant_word(u128::from(divisor), 9)?;
        let mut remainder = vec![zero; 9];
        let mut quotient = vec![zero; input.len()];
        for index in (0..magnitude.len()).rev() {
            let mut shifted = Vec::new();
            shifted
                .try_reserve_exact(9)
                .map_err(|_| "Boolean signed division remainder allocation failed")?;
            shifted.push(magnitude[index]);
            shifted.extend_from_slice(&remainder[..8]);
            let (less, _) = self.compare_unsigned_to_constant(&shifted, u128::from(divisor))?;
            let greater_or_equal = self.not(less)?;
            let difference = self.subtract_unsigned(&shifted, &denominator)?.0;
            remainder = self.select_word(greater_or_equal, &shifted, &difference)?;
            quotient[index] = greater_or_equal;
        }
        let (below_half, at_half) =
            self.compare_unsigned_to_constant(&remainder, u128::from(divisor / 2))?;
        let at_or_below_half = self.xor(below_half, at_half)?;
        let above_half = self.not(at_or_below_half)?;
        // For odd divisors 2*remainder never equals the divisor.
        let tie_and_odd = if divisor % 2 == 0 {
            self.and(at_half, quotient[0])?
        } else {
            zero
        };
        let mut carry = self.xor(above_half, tie_and_odd)?;
        let mut rounded = Vec::new();
        rounded
            .try_reserve_exact(quotient.len())
            .map_err(|_| "Boolean signed division quotient allocation failed")?;
        for bit in quotient {
            rounded.push(self.xor(bit, carry)?);
            carry = self.and(bit, carry)?;
        }
        self.conditional_negate(&rounded, sign)
    }

    /// Signed secret times bounded public coefficient, divided by 2^shift
    /// with ties-to-even rounding. The full product is kept before rounding;
    /// caller-supplied widths must retain its rounded result including carry.
    pub fn multiply_signed_by_public_round_ties_even(
        &mut self,
        input: &[BooleanWire],
        factor: i64,
        shift: usize,
        output_width: usize,
    ) -> Result<Vec<BooleanWire>, String> {
        let factor_magnitude = factor.unsigned_abs();
        let product_width = input
            .len()
            .checked_add(28)
            .ok_or("Boolean product width overflow")?;
        let minimum_output_width = product_width.saturating_sub(shift).saturating_add(1);
        if !(2..=32).contains(&input.len())
            || factor_magnitude > 1 << 27
            || !(1..=30).contains(&shift)
            || output_width < minimum_output_width
            || output_width > 64
        {
            return Err("Boolean signed/public multiplication dimensions are invalid".into());
        }
        for &bit in input {
            self.encoding(bit)?;
        }
        if factor == 0 {
            return self.constant_word(0, output_width);
        }
        let sign = if factor < 0 {
            self.not(input[input.len() - 1])?
        } else {
            input[input.len() - 1]
        };
        let magnitude = self.absolute_signed(input)?;
        let product =
            self.multiply_by_public(&magnitude, u128::from(factor_magnitude), product_width)?;
        let rounded = self.round_shift_ties_even(&product, shift, output_width)?;
        self.conditional_negate(&rounded, sign)
    }

    pub fn select_word(
        &mut self,
        condition: BooleanWire,
        when_false: &[BooleanWire],
        when_true: &[BooleanWire],
    ) -> Result<Vec<BooleanWire>, String> {
        if when_false.is_empty() || when_false.len() != when_true.len() || when_false.len() > 128 {
            return Err("Boolean selected words must share a width up to 128".into());
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(when_false.len())
            .map_err(|_| "Boolean selection output allocation failed")?;
        for (&false_bit, &true_bit) in when_false.iter().zip(when_true) {
            let difference = self.xor(false_bit, true_bit)?;
            let selected_difference = self.and(condition, difference)?;
            output.push(self.xor(false_bit, selected_difference)?);
        }
        Ok(output)
    }

    pub fn divide_public_by_secret(
        &mut self,
        numerator: u128,
        denominator: &[BooleanWire],
    ) -> Result<Vec<BooleanWire>, String> {
        if numerator == 0 || denominator.is_empty() || denominator.len() > 127 {
            return Err("Boolean public/secret division dimensions are invalid".into());
        }
        let numerator_width = usize::try_from(128 - numerator.leading_zeros())
            .map_err(|_| "Boolean division numerator width overflows usize")?;
        let zero = self.constant(false)?;
        let mut extended_denominator = denominator.to_vec();
        extended_denominator.push(zero);
        let mut remainder = vec![zero; extended_denominator.len()];
        let mut quotient = vec![zero; numerator_width];
        for bit in (0..numerator_width).rev() {
            let incoming = self.constant(numerator & (1_u128 << bit) != 0)?;
            let mut shifted = Vec::new();
            shifted
                .try_reserve_exact(remainder.len())
                .map_err(|_| "Boolean division remainder allocation failed")?;
            shifted.push(incoming);
            shifted.extend(remainder.iter().take(remainder.len() - 1).copied());
            let (difference, borrow) = self.subtract_unsigned(&shifted, &extended_denominator)?;
            let greater_or_equal = self.not(borrow)?;
            remainder = self.select_word(greater_or_equal, &shifted, &difference)?;
            quotient[bit] = greater_or_equal;
        }
        Ok(quotient)
    }

    pub(crate) fn reciprocal_sqrt_q(
        &mut self,
        sum_squares: &[BooleanWire],
        row_width: u32,
        fractional_bits: u32,
    ) -> Result<Vec<BooleanWire>, String> {
        if sum_squares.is_empty() || sum_squares.len() > 44 || row_width == 0 || row_width > 8192 {
            return Err("Boolean reciprocal-square-root dimensions are invalid".into());
        }
        if !(5..=30).contains(&fractional_bits) {
            return Err("Boolean reciprocal-square-root precision must be between 5 and 30".into());
        }
        let numerator = u128::from(row_width)
            .checked_mul(1_000_000)
            .and_then(|value| value.checked_shl(2 * fractional_bits))
            .ok_or("Boolean reciprocal-square-root numerator overflows u128")?;
        let epsilon = u128::from(row_width)
            .checked_mul(1_048_576)
            .ok_or("Boolean reciprocal-square-root epsilon overflows u128")?;
        let scaled_sum = self.multiply_by_public(sum_squares, 1_000_000, 64)?;
        let epsilon_word = self.constant_word(epsilon, 64)?;
        let denominator = self.add_unsigned(&scaled_sum, &epsilon_word)?.0;
        let quotient = self.divide_public_by_secret(numerator, &denominator)?;
        let zero = self.constant(false)?;
        let one = self.constant(true)?;
        let output_width = usize::try_from(fractional_bits)
            .map_err(|_| "Boolean reciprocal-square-root width overflows usize")?;
        let mut result = vec![zero; output_width];
        for bit in (0..output_width).rev() {
            let mut trial = result.clone();
            trial[bit] = one;
            let square = self.multiply_unsigned(&trial, &trial)?;
            let mut extended_square = square;
            extended_square.resize(quotient.len(), zero);
            let (less, equal) = self.compare_unsigned(&extended_square, &quotient)?;
            result[bit] = self.xor(less, equal)?;
        }

        let mut twice_plus_one = Vec::new();
        twice_plus_one
            .try_reserve_exact(output_width + 1)
            .map_err(|_| "Boolean reciprocal-square-root rounding allocation failed")?;
        twice_plus_one.push(one);
        twice_plus_one.extend(result.iter().copied());
        let threshold_square = self.multiply_unsigned(&twice_plus_one, &twice_plus_one)?;
        let threshold = self.multiply_unsigned_wide(&threshold_square, &denominator)?;
        let four_numerator = numerator
            .checked_mul(4)
            .ok_or("Boolean reciprocal-square-root rounding threshold overflows u128")?;
        let (below, equal) = self.compare_unsigned_to_constant(&threshold, four_numerator)?;
        let equal_and_odd = self.and(equal, result[0])?;
        let mut carry = self.xor(below, equal_and_odd)?;
        let mut rounded = Vec::new();
        rounded
            .try_reserve_exact(output_width)
            .map_err(|_| "Boolean reciprocal-square-root output allocation failed")?;
        for bit in result {
            rounded.push(self.xor(bit, carry)?);
            carry = self.and(bit, carry)?;
        }
        Ok(rounded)
    }

    pub fn rms_norm_direct_q(
        &mut self,
        rows: &[Vec<BooleanWire>],
        weights: &[i64],
        fractional_bits: u32,
    ) -> Result<Vec<Vec<BooleanWire>>, String> {
        if rows.is_empty() || rows.len() > 8192 || rows.len() != weights.len() {
            return Err("Boolean RMSNorm row and weight counts must match and be nonzero".into());
        }
        let input_width = rows[0].len();
        if !(2..=16).contains(&input_width) || rows.iter().any(|value| value.len() != input_width) {
            return Err("Boolean RMSNorm inputs must share a width between 2 and 16".into());
        }
        let minimum_weight = -(1_i128 << (input_width - 1));
        let maximum_weight = (1_i128 << (input_width - 1)) - 1;
        if weights.iter().any(|weight| {
            i128::from(*weight) < minimum_weight || i128::from(*weight) > maximum_weight
        }) {
            return Err("Boolean RMSNorm weight is outside the input fixed-point domain".into());
        }

        let zero = self.constant(false)?;
        let mut sum_squares = vec![zero; 44];
        for value in rows {
            let square = self.square_signed(value)?;
            let mut extended = square;
            extended.resize(44, zero);
            sum_squares = self.add_unsigned(&sum_squares, &extended)?.0;
        }
        let row_width =
            u32::try_from(rows.len()).map_err(|_| "Boolean RMSNorm row width exceeds u32")?;
        let normalizer = self.reciprocal_sqrt_q(&sum_squares, row_width, fractional_bits)?;
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(rows.len())
            .map_err(|_| "Boolean RMSNorm output allocation failed")?;
        for (input, &weight) in rows.iter().zip(weights) {
            let magnitude = self.absolute_signed(input)?;
            let weighted = self.multiply_by_public(
                &magnitude,
                u128::from(weight.unsigned_abs()),
                input_width * 2,
            )?;
            let scaled = self.multiply_unsigned_wide(&weighted, &normalizer)?;
            let rounded = self.round_shift_ties_even(
                &scaled,
                usize::try_from(fractional_bits)
                    .map_err(|_| "Boolean RMSNorm fractional width exceeds usize")?,
                64,
            )?;
            let sign = if weight.is_negative() {
                self.not(input[input_width - 1])?
            } else {
                input[input_width - 1]
            };
            outputs.push(self.conditional_negate(&rounded, sign)?);
        }
        Ok(outputs)
    }

    pub fn square_signed(&mut self, input: &[BooleanWire]) -> Result<Vec<BooleanWire>, String> {
        if input.len() < 2 || input.len() > 32 {
            return Err("Boolean signed square input width must be between 2 and 32".into());
        }
        let magnitude = self.absolute_signed(input)?;
        self.multiply_unsigned(&magnitude, &magnitude)
    }

    pub fn absolute_signed(&mut self, input: &[BooleanWire]) -> Result<Vec<BooleanWire>, String> {
        if input.len() < 2 || input.len() > 64 {
            return Err("Boolean signed input width must be between 2 and 64".into());
        }
        let sign = input[input.len() - 1];
        let mut inverted = Vec::new();
        inverted
            .try_reserve_exact(input.len())
            .map_err(|_| "Boolean absolute-value allocation failed")?;
        for &bit in input {
            inverted.push(self.xor(bit, sign)?);
        }
        let mut carry = sign;
        let mut magnitude = Vec::new();
        magnitude
            .try_reserve_exact(input.len())
            .map_err(|_| "Boolean absolute-value allocation failed")?;
        for bit in inverted {
            let output = self.xor(bit, carry)?;
            carry = self.and(bit, carry)?;
            magnitude.push(output);
        }
        Ok(magnitude)
    }

    pub fn conditional_negate(
        &mut self,
        magnitude: &[BooleanWire],
        negate: BooleanWire,
    ) -> Result<Vec<BooleanWire>, String> {
        if magnitude.is_empty() || magnitude.len() > 128 {
            return Err("Boolean conditional-negation width is invalid".into());
        }
        let mut carry = negate;
        let mut output = Vec::new();
        output
            .try_reserve_exact(magnitude.len())
            .map_err(|_| "Boolean conditional-negation allocation failed")?;
        for &bit in magnitude {
            let inverted = self.xor(bit, negate)?;
            output.push(self.xor(inverted, carry)?);
            carry = self.and(inverted, carry)?;
        }
        Ok(output)
    }

    pub fn round_shift_ties_even(
        &mut self,
        magnitude: &[BooleanWire],
        shift: usize,
        output_width: usize,
    ) -> Result<Vec<BooleanWire>, String> {
        let minimum_output_width = magnitude.len().saturating_sub(shift).saturating_add(1);
        if shift == 0
            || shift >= magnitude.len()
            || output_width < minimum_output_width
            || output_width > 128
        {
            return Err("Boolean rounded-shift dimensions are invalid".into());
        }
        let remainder = &magnitude[..shift];
        let half = 1_u128 << (shift - 1);
        let (below_half, equal_half) = self.compare_unsigned_to_constant(remainder, half)?;
        let below_or_equal = self.xor(below_half, equal_half)?;
        let above_half = self.not(below_or_equal)?;
        let quotient_odd = magnitude[shift];
        let tie_and_odd = self.and(equal_half, quotient_odd)?;
        let mut carry = self.xor(above_half, tie_and_odd)?;
        let zero = self.constant(false)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_width)
            .map_err(|_| "Boolean rounded-shift output allocation failed")?;
        for index in 0..output_width {
            let bit = magnitude.get(index + shift).copied().unwrap_or(zero);
            output.push(self.xor(bit, carry)?);
            carry = self.and(bit, carry)?;
        }
        Ok(output)
    }

    pub fn finish(
        self,
        outputs: &[BooleanWire],
    ) -> Result<(BooleanCircuitClient, BooleanCircuitProgram), String> {
        if outputs.is_empty() || outputs.len() > MAX_REFERENCE_OUTPUTS {
            return Err("Boolean circuit output count is outside the reference limit".into());
        }
        for output in outputs {
            self.encoding(*output)?;
        }
        let mut input_encodings = Vec::new();
        input_encodings
            .try_reserve_exact(self.input_count)
            .map_err(|_| "Boolean circuit client-input allocation failed")?;
        input_encodings.extend(
            self.encodings
                .iter()
                .take(self.input_count)
                .map(clone_encoding),
        );
        let mut output_encodings = Vec::new();
        output_encodings
            .try_reserve_exact(outputs.len())
            .map_err(|_| "Boolean circuit client-output allocation failed")?;
        output_encodings.extend(
            outputs
                .iter()
                .map(|output| clone_encoding(&self.encodings[output.index])),
        );
        let mut output_wires = Vec::new();
        output_wires
            .try_reserve_exact(outputs.len())
            .map_err(|_| "Boolean circuit evaluator-output allocation failed")?;
        output_wires.extend(outputs.iter().map(|wire| wire.index));
        let circuit_id = self.garbler.circuit_id;
        let wire_count = self.encodings.len();
        Ok((
            BooleanCircuitClient {
                circuit_id,
                input_encodings,
                output_encodings,
            },
            BooleanCircuitProgram {
                circuit_id,
                input_count: self.input_count,
                wire_count,
                output_wires,
                instructions: self.instructions,
            },
        ))
    }

    fn encoding(&self, wire: BooleanWire) -> Result<&BooleanWireEncoding, String> {
        if wire.circuit_id != self.garbler.circuit_id {
            return Err("Boolean wire belongs to a different circuit builder".into());
        }
        self.encodings
            .get(wire.index)
            .ok_or_else(|| "Boolean circuit wire is out of range".into())
    }

    fn reserve_wire(&mut self, instruction: bool) -> Result<(), String> {
        if self.encodings.len() >= self.wire_limit {
            return Err("Boolean reference circuit wire limit exceeded".into());
        }
        self.encodings
            .try_reserve(1)
            .map_err(|_| "Boolean circuit wire allocation failed")?;
        if instruction {
            self.instructions
                .try_reserve(1)
                .map_err(|_| "Boolean circuit instruction allocation failed")?;
        }
        Ok(())
    }
}

pub struct BooleanCircuitClient {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    input_encodings: Vec<BooleanWireEncoding>,
    output_encodings: Vec<BooleanWireEncoding>,
}

impl BooleanCircuitClient {
    /// Dealer-only split for the two-party mixed-arithmetic adapter. The
    /// garbler keeps input pairs; the evaluator receives output commitments,
    /// never an encoding pair or the free-XOR delta.
    pub(crate) fn into_shared_parts(self) -> (SharedInputEncodings, SharedOutputDecoder) {
        let commitments = zeroize::Zeroizing::new(
            self.output_encodings
                .iter()
                .enumerate()
                .map(|(i, encoding)| {
                    [false, true]
                        .map(|bit| output_commitment(&self.circuit_id, i, &encoding.encode(bit).0))
                })
                .collect(),
        );
        (
            SharedInputEncodings {
                circuit_id: self.circuit_id,
                encodings: self.input_encodings,
            },
            SharedOutputDecoder {
                circuit_id: self.circuit_id,
                commitments,
            },
        )
    }

    pub fn encode(
        self,
        values: &[bool],
    ) -> Result<(BooleanCircuitInputs, BooleanCircuitDecoder), String> {
        if values.len() != self.input_encodings.len() {
            return Err(format!(
                "Boolean circuit requires {} inputs, received {}",
                self.input_encodings.len(),
                values.len()
            ));
        }
        let labels = self
            .input_encodings
            .iter()
            .zip(values)
            .map(|(encoding, value)| encoding.encode(*value))
            .collect();
        Ok((
            BooleanCircuitInputs {
                circuit_id: self.circuit_id,
                labels,
            },
            BooleanCircuitDecoder {
                circuit_id: self.circuit_id,
                output_encodings: self.output_encodings,
            },
        ))
    }
}

fn output_commitment(id: &[u8; 32], index: usize, label: &[u8; 16]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"pllm.boolean.shared_output.v1\0");
    hash.update(id);
    hash.update((index as u64).to_le_bytes());
    hash.update(label);
    hash.finalize().into()
}

pub(crate) struct SharedInputEncodings {
    circuit_id: [u8; 32],
    encodings: Vec<BooleanWireEncoding>,
}

impl SharedInputEncodings {
    pub(crate) fn id(&self) -> [u8; 32] {
        self.circuit_id
    }
    pub(crate) fn encode(&self, index: usize, bit: bool) -> Result<[u8; 16], String> {
        self.encodings
            .get(index)
            .map(|e| e.encode(bit).0)
            .ok_or_else(|| "shared input index exceeds the circuit".into())
    }
}

pub(crate) struct SharedOutputDecoder {
    circuit_id: [u8; 32],
    // A failed role restore may already own these evaluator records.
    commitments: zeroize::Zeroizing<Vec<[[u8; 32]; 2]>>,
}

impl SharedOutputDecoder {
    pub(crate) fn decode(self, outputs: BooleanCircuitOutputs) -> Result<Vec<bool>, String> {
        if outputs.circuit_id != self.circuit_id || outputs.labels.len() != self.commitments.len() {
            return Err("shared output context or length mismatch".into());
        }
        outputs
            .labels
            .iter()
            .enumerate()
            .zip(self.commitments.iter())
            .map(|((i, label), pair)| {
                let hash = output_commitment(&self.circuit_id, i, &label.0);
                let zero = bool::from(hash.ct_eq(&pair[0]));
                let one = bool::from(hash.ct_eq(&pair[1]));
                if zero == one {
                    Err("shared output label is invalid".into())
                } else {
                    Ok(one)
                }
            })
            .collect()
    }
}

pub struct BooleanCircuitInputs {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    labels: Vec<BooleanLabel>,
}

pub struct BooleanCircuitOutputs {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    labels: Vec<BooleanLabel>,
}

pub struct BooleanCircuitDecoder {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    output_encodings: Vec<BooleanWireEncoding>,
}

impl BooleanCircuitDecoder {
    pub fn decode(self, outputs: BooleanCircuitOutputs) -> Result<Vec<bool>, String> {
        if outputs.circuit_id != self.circuit_id {
            return Err("Boolean circuit output belongs to a different circuit".into());
        }
        if outputs.labels.len() != self.output_encodings.len() {
            return Err("Boolean circuit output count is invalid".into());
        }
        self.output_encodings
            .iter()
            .zip(&outputs.labels)
            .map(|(encoding, label)| encoding.decode(label))
            .collect()
    }
}

pub struct BooleanCircuitProgram {
    circuit_id: [u8; CIRCUIT_ID_BYTES],
    input_count: usize,
    wire_count: usize,
    output_wires: Vec<usize>,
    instructions: Vec<BooleanInstruction>,
}

impl BooleanCircuitProgram {
    pub(crate) fn evaluate_shared(
        self,
        id: [u8; 32],
        labels: zeroize::Zeroizing<Vec<[u8; 16]>>,
    ) -> Result<BooleanCircuitOutputs, String> {
        self.evaluate(BooleanCircuitInputs {
            circuit_id: id,
            labels: labels.iter().copied().map(BooleanLabel).collect(),
        })
    }

    /// Hash only public instruction kinds and wire addresses, never label bits,
    /// gate ciphertexts or the fresh issuance ID. Useful for fixed-access audits.
    pub(crate) fn public_schedule_digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"pllm.boolean.public_schedule.v1\0");
        for count in [
            self.input_count,
            self.wire_count,
            self.output_wires.len(),
            self.instructions.len(),
        ] {
            hash.update((count as u64).to_le_bytes());
        }
        for &wire in &self.output_wires {
            hash.update((wire as u64).to_le_bytes());
        }
        for instruction in &self.instructions {
            match instruction {
                BooleanInstruction::Constant(_) => hash.update([0]),
                BooleanInstruction::Not { input } => {
                    hash.update([1]);
                    hash.update((*input as u64).to_le_bytes());
                }
                BooleanInstruction::Xor { left, right } => {
                    hash.update([2]);
                    hash.update((*left as u64).to_le_bytes());
                    hash.update((*right as u64).to_le_bytes());
                }
                BooleanInstruction::And { left, right, gate } => {
                    hash.update([3]);
                    hash.update((*left as u64).to_le_bytes());
                    hash.update((*right as u64).to_le_bytes());
                    hash.update(gate.gate_index.to_le_bytes());
                }
                BooleanInstruction::LogRow { inputs, program } => {
                    hash.update([4]);
                    hash.update((inputs.len() as u64).to_le_bytes());
                    hash.update((program.output_bits() as u64).to_le_bytes());
                    for &input in inputs {
                        hash.update((input as u64).to_le_bytes());
                    }
                }
            }
        }
        hash.finalize().into()
    }

    pub fn issuance_id(&self) -> [u8; CIRCUIT_ID_BYTES] {
        self.circuit_id
    }

    pub fn and_gate_count(&self) -> usize {
        self.instructions
            .iter()
            .filter(|instruction| matches!(instruction, BooleanInstruction::And { .. }))
            .count()
    }

    pub fn evaluator_ciphertext_bytes(&self) -> Result<u64, String> {
        u64::try_from(self.and_gate_count())
            .map_err(|_| "Boolean AND-gate count exceeds u64")?
            .checked_mul(2 * LABEL_BYTES as u64)
            .ok_or_else(|| "Boolean circuit payload size overflows u64".into())
    }

    pub fn wire_count(&self) -> usize {
        self.wire_count
    }

    /// All embedded lookup tree/random-function rows and masked table bits,
    /// separate from the half-gate ciphertext and constant-label totals.
    pub fn lookup_material_bytes(&self) -> usize {
        self.instructions
            .iter()
            .map(|instruction| match instruction {
                BooleanInstruction::LogRow { program, .. } => program.evaluator_material_bytes(),
                _ => 0,
            })
            .sum()
    }

    /// Active constant labels are evaluator material in addition to AND tables.
    pub fn constant_label_bytes(&self) -> usize {
        self.instructions
            .iter()
            .filter(|instruction| matches!(instruction, BooleanInstruction::Constant(_)))
            .count()
            * LABEL_BYTES
    }

    /// Public indices/tags in a fixed-width hypothetical encoding, not a codec
    /// or a measurement of this in-memory Rust representation.
    pub fn public_metadata_bytes_estimate(&self) -> usize {
        CIRCUIT_ID_BYTES
            + 4 * 8
            + self.output_wires.len() * 8
            + self
                .instructions
                .iter()
                .map(|instruction| match instruction {
                    BooleanInstruction::Constant(_) => 1,
                    BooleanInstruction::Not { .. } => 1 + 8,
                    BooleanInstruction::Xor { .. } => 1 + 2 * 8,
                    BooleanInstruction::And { .. } => 1 + 3 * 8,
                    BooleanInstruction::LogRow { inputs, .. } => 1 + 32 + 2 * 8 + inputs.len() * 8,
                })
                .sum::<usize>()
    }

    pub fn evaluate(self, inputs: BooleanCircuitInputs) -> Result<BooleanCircuitOutputs, String> {
        if inputs.circuit_id != self.circuit_id {
            return Err("Boolean circuit input belongs to a different circuit".into());
        }
        if inputs.labels.len() != self.input_count {
            return Err("Boolean circuit input count is invalid".into());
        }
        let mut wires = Vec::new();
        wires
            .try_reserve_exact(self.wire_count)
            .map_err(|_| "Boolean circuit wire allocation failed")?;
        wires.extend(inputs.labels.into_iter().map(Some));
        for instruction in self.instructions {
            let label = match instruction {
                BooleanInstruction::Constant(label) => label,
                BooleanInstruction::Xor { left, right } => {
                    evaluate_xor(require_label(&wires, left)?, require_label(&wires, right)?)
                }
                BooleanInstruction::Not { input } => evaluate_not(require_label(&wires, input)?),
                BooleanInstruction::And { left, right, gate } => {
                    gate.evaluate(require_label(&wires, left)?, require_label(&wires, right)?)
                }
                BooleanInstruction::LogRow { inputs, program } => {
                    let labels = inputs
                        .iter()
                        .map(|&wire| require_label(&wires, wire).map(|v| v.0))
                        .collect::<Result<Vec<_>, _>>()?;
                    let result = program.evaluate_embedded(labels)?;
                    wires.extend(result.iter().map(|&label| Some(BooleanLabel(label))));
                    continue;
                }
            };
            wires.push(Some(label));
        }
        let labels = self
            .output_wires
            .iter()
            .map(|wire| require_label(&wires, *wire).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(BooleanCircuitOutputs {
            circuit_id: self.circuit_id,
            labels,
        })
    }
}

pub struct RmsNormQ10Client {
    width: usize,
    client: BooleanCircuitClient,
}

pub struct RmsNormQ10Inputs(BooleanCircuitInputs);

pub struct RmsNormQ10Decoder {
    width: usize,
    decoder: BooleanCircuitDecoder,
}

pub struct RmsNormQ10Program {
    width: usize,
    program: BooleanCircuitProgram,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RmsNormQ10CircuitEstimate {
    pub and_gate_count: u64,
    pub evaluator_ciphertext_bytes: u64,
}

pub fn estimate_rms_norm_q10_direct(weights: &[i16]) -> Result<RmsNormQ10CircuitEstimate, String> {
    let row_width = u64::try_from(weights.len()).map_err(|_| "RMSNorm width exceeds u64")?;
    if row_width == 0 || row_width > 8192 {
        return Err("protected Q10 RMSNorm width must be between 1 and 8192".into());
    }
    let input_bits = 16_u64;
    let fractional_bits = 30_u64;
    let sum_bits = 44_u64;
    let denominator_bits = 64_u64;
    let numerator = u128::from(row_width)
        .checked_mul(1_000_000)
        .and_then(|value| value.checked_shl(60))
        .ok_or("RMSNorm estimate numerator overflows u128")?;
    let quotient_bits = u64::from(128 - numerator.leading_zeros());

    let square_input = input_bits + 5 * input_bits * input_bits;
    let sum_add = 2 * sum_bits;
    let denominator =
        u64::from(1_000_000_u64.count_ones()) * 2 * denominator_bits + 2 * denominator_bits;
    let division = quotient_bits * 3 * (denominator_bits + 1);
    let root_search = fractional_bits * (5 * fractional_bits * fractional_bits + 3 * quotient_bits);
    let rounded_root = 5 * (fractional_bits + 1) * (fractional_bits + 1)
        + denominator_bits * (6 * fractional_bits + 134)
        + (2 * fractional_bits + 66)
        + u64::from((4 * numerator).count_ones())
        + 1
        + fractional_bits;
    let normalizer = denominator + division + root_search + rounded_root;

    let variable_product = fractional_bits * (6 * input_bits + 2 * fractional_bits);
    let rounded_output = fractional_bits + 1 + 1 + 64 + 64;
    let mut outputs = 0_u64;
    for &weight in weights {
        let public_product = u64::from(weight.unsigned_abs().count_ones()) * 4 * input_bits;
        outputs = outputs
            .checked_add(input_bits + public_product + variable_product + rounded_output)
            .ok_or("RMSNorm estimate gate count overflows u64")?;
    }
    let and_gate_count = row_width
        .checked_mul(square_input + sum_add)
        .and_then(|value| value.checked_add(normalizer))
        .and_then(|value| value.checked_add(outputs))
        .ok_or("RMSNorm estimate gate count overflows u64")?;
    let evaluator_ciphertext_bytes = and_gate_count
        .checked_mul(2 * LABEL_BYTES as u64)
        .ok_or("RMSNorm estimate payload bytes overflow u64")?;
    Ok(RmsNormQ10CircuitEstimate {
        and_gate_count,
        evaluator_ciphertext_bytes,
    })
}

pub fn prepare_rms_norm_q10_direct(
    weights: &[i16],
) -> Result<(RmsNormQ10Client, RmsNormQ10Program), String> {
    if weights.is_empty() || weights.len() > 8192 {
        return Err("protected Q10 RMSNorm width must be between 1 and 8192".into());
    }
    let mut builder = BooleanCircuitBuilder::new()?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(weights.len())
        .map_err(|_| "protected Q10 RMSNorm input allocation failed")?;
    for _ in weights {
        rows.push(builder.input_word(16)?);
    }
    let weight_values = weights.iter().copied().map(i64::from).collect::<Vec<_>>();
    let outputs = builder.rms_norm_direct_q(&rows, &weight_values, 30)?;
    let flattened_outputs = outputs.into_iter().flatten().collect::<Vec<_>>();
    let (client, program) = builder.finish(&flattened_outputs)?;
    let width = weights.len();
    Ok((
        RmsNormQ10Client { width, client },
        RmsNormQ10Program { width, program },
    ))
}

impl RmsNormQ10Client {
    pub fn encode(self, input: &[i16]) -> Result<(RmsNormQ10Inputs, RmsNormQ10Decoder), String> {
        if input.len() != self.width {
            return Err(format!(
                "protected Q10 RMSNorm requires {} values, received {}",
                self.width,
                input.len()
            ));
        }
        let mut bits = Vec::new();
        bits.try_reserve_exact(self.width * 16)
            .map_err(|_| "protected Q10 RMSNorm input-bit allocation failed")?;
        for value in input {
            let encoded = u16::from_le_bytes(value.to_le_bytes());
            bits.extend((0..16).map(|bit| encoded & (1_u16 << bit) != 0));
        }
        let (inputs, decoder) = self.client.encode(&bits)?;
        Ok((
            RmsNormQ10Inputs(inputs),
            RmsNormQ10Decoder {
                width: self.width,
                decoder,
            },
        ))
    }
}

impl RmsNormQ10Program {
    pub fn and_gate_count(&self) -> usize {
        self.program.and_gate_count()
    }

    pub fn evaluator_ciphertext_bytes(&self) -> Result<u64, String> {
        self.program.evaluator_ciphertext_bytes()
    }

    pub fn issuance_id(&self) -> [u8; CIRCUIT_ID_BYTES] {
        self.program.circuit_id
    }

    pub fn evaluate(self, inputs: RmsNormQ10Inputs) -> Result<BooleanCircuitOutputs, String> {
        if self.width == 0 {
            return Err("protected Q10 RMSNorm program width is invalid".into());
        }
        self.program.evaluate(inputs.0)
    }
}

impl RmsNormQ10Decoder {
    pub fn decode(self, outputs: BooleanCircuitOutputs) -> Result<Vec<i32>, String> {
        let bits = self.decoder.decode(outputs)?;
        if bits.len() != self.width * 64 {
            return Err("protected Q10 RMSNorm output width is invalid".into());
        }
        let mut decoded = Vec::new();
        decoded
            .try_reserve_exact(self.width)
            .map_err(|_| "protected Q10 RMSNorm output allocation failed")?;
        for value_bits in bits.chunks_exact(64) {
            let mut encoded = 0_u64;
            for (bit, set) in value_bits.iter().enumerate() {
                if *set {
                    encoded |= 1_u64 << bit;
                }
            }
            let signed = i64::from_le_bytes(encoded.to_le_bytes());
            decoded.push(
                i32::try_from(signed).map_err(|_| "protected Q10 RMSNorm output exceeds i32")?,
            );
        }
        Ok(decoded)
    }
}

fn require_label(wires: &[Option<BooleanLabel>], wire: usize) -> Result<&BooleanLabel, String> {
    wires
        .get(wire)
        .and_then(Option::as_ref)
        .ok_or_else(|| "Boolean circuit program references an unavailable wire".into())
}

fn clone_encoding(encoding: &BooleanWireEncoding) -> BooleanWireEncoding {
    BooleanWireEncoding {
        zero: encoding.zero,
        delta: encoding.delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod generated_label_carry {
        use super::*;

        // Local admission models an authenticated context and pins the dealer's
        // capsule. This is a continuity fixture, not a transport or codec.
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Context {
            predecessor: [u8; 32],
            successor: [u8; 32],
            output_position: u32,
            input_position: u32,
            owner_role: u8,
            evaluator: [u8; 32],
            channel: [u8; 32],
            request: [u8; 32],
            lane: u32,
            commitments: [[u8; 32]; 2],
            cohort: [u8; 32],
            source_epoch: [u8; 32],
            target_epoch: [u8; 32],
        }

        impl Context {
            fn digest(self) -> [u8; 32] {
                let mut hash = Sha256::new();
                hash.update(b"pllm/test/boolean-label-carry/context/v1");
                for word in [
                    self.predecessor,
                    self.successor,
                    self.evaluator,
                    self.channel,
                    self.request,
                    self.commitments[0],
                    self.commitments[1],
                    self.cohort,
                    self.source_epoch,
                    self.target_epoch,
                ] {
                    hash.update(word);
                }
                hash.update(self.output_position.to_be_bytes());
                hash.update(self.input_position.to_be_bytes());
                hash.update([self.owner_role]);
                hash.update(self.lane.to_be_bytes());
                hash.finalize().into()
            }
        }

        #[derive(Clone, Copy, Default)]
        struct Row {
            masked: [u8; LABEL_BYTES],
            tag: [u8; 32],
        }

        type Capsule = [Row; 2];

        fn mask_hash(context: &[u8; 32], active: &BooleanLabel) -> [u8; LABEL_BYTES] {
            let mut hash = Sha256::new();
            hash.update(b"pllm/test/boolean-label-carry/mask/v1");
            hash.update(context);
            hash.update(active.0);
            hash.finalize()[..LABEL_BYTES].try_into().unwrap()
        }

        fn row_tag(
            context: &[u8; 32],
            active: &BooleanLabel,
            masked: &[u8; LABEL_BYTES],
        ) -> [u8; 32] {
            let mut hash = Sha256::new();
            hash.update(b"pllm/test/boolean-label-carry/row/v1");
            hash.update(context);
            hash.update(active.0);
            hash.update(masked);
            hash.finalize().into()
        }

        fn capsule_digest(context: &[u8; 32], capsule: &Capsule) -> [u8; 32] {
            let mut hash = Sha256::new();
            hash.update(b"pllm/test/boolean-label-carry/capsule/v1");
            hash.update(context);
            for row in capsule {
                hash.update(row.masked);
                hash.update(row.tag);
            }
            hash.finalize().into()
        }

        struct Admission {
            context: Context,
            capsule_digest: [u8; 32],
            successor_inputs: usize,
        }

        fn issue(
            context: Context,
            predecessor: &BooleanCircuitClient,
            successor: &BooleanCircuitClient,
        ) -> (Option<Admission>, Capsule) {
            assert_eq!(context.predecessor, predecessor.circuit_id);
            assert_eq!(context.successor, successor.circuit_id);
            assert_ne!(context.predecessor, context.successor);
            let from = &predecessor.output_encodings[context.output_position as usize];
            let to = &successor.input_encodings[context.input_position as usize];
            assert_ne!(from.delta, to.delta);
            let digest = context.digest();
            let mut capsule = [Row::default(); 2];
            for bit in [false, true] {
                let active = from.encode(bit);
                let linked = to.encode(bit);
                let masked = xor_block(linked.0, mask_hash(&digest, &active));
                capsule[active.selection_bit() as usize] = Row {
                    masked,
                    tag: row_tag(&digest, &active, &masked),
                };
            }
            let admission = Admission {
                context,
                capsule_digest: capsule_digest(&digest, &capsule),
                successor_inputs: successor.input_encodings.len(),
            };
            (Some(admission), capsule)
        }

        fn translate(
            admission: &mut Option<Admission>,
            presented: Context,
            capsule: &Capsule,
            predecessor: BooleanCircuitOutputs,
            successor: &BooleanCircuitProgram,
        ) -> Result<BooleanCircuitInputs, &'static str> {
            // Only local state selects the cohort; any later failure burns it.
            let issued = admission.take().ok_or("edge retired")?;
            let context = issued.context;
            if presented != context
                || predecessor.circuit_id != context.predecessor
                || successor.issuance_id() != context.successor
                || predecessor.labels.len() != 1
                || successor.input_count != issued.successor_inputs
                || context.output_position != 0
                || context.input_position != 0
            {
                return Err("edge context refused");
            }
            let digest = context.digest();
            if !bool::from(capsule_digest(&digest, capsule).ct_eq(&issued.capsule_digest)) {
                return Err("edge capsule refused");
            }
            let active = &predecessor.labels[0];
            let row = &capsule[active.selection_bit() as usize];
            if !bool::from(row_tag(&digest, active, &row.masked).ct_eq(&row.tag)) {
                return Err("edge label refused");
            }
            Ok(BooleanCircuitInputs {
                circuit_id: context.successor,
                labels: vec![BooleanLabel(xor_block(
                    row.masked,
                    mask_hash(&digest, active),
                ))],
            })
        }

        fn successor() -> (BooleanCircuitClient, BooleanCircuitProgram) {
            let mut builder = BooleanCircuitBuilder::new().unwrap();
            let input = builder.input().unwrap();
            let result = builder.not(input).unwrap();
            builder.finish(&[result]).unwrap()
        }

        struct Fixture {
            context: Context,
            admission: Option<Admission>,
            capsule: Capsule,
            output: BooleanCircuitOutputs,
            successor: BooleanCircuitProgram,
            final_decoder: SharedOutputDecoder,
        }

        fn fixture(x: bool, y: bool) -> Fixture {
            fixture_with_successor(x, y, successor()).0
        }

        fn fixture_with_successor(
            x: bool,
            y: bool,
            (next_client, successor): (BooleanCircuitClient, BooleanCircuitProgram),
        ) -> (Fixture, SharedInputEncodings) {
            let mut builder = BooleanCircuitBuilder::new().unwrap();
            let left = builder.input().unwrap();
            let right = builder.input().unwrap();
            let and = builder.and(left, right).unwrap();
            let (client, predecessor) = builder.finish(&[and]).unwrap();
            let mut cohort = [0; 32];
            getrandom::fill(&mut cohort).unwrap();
            let context = Context {
                predecessor: predecessor.issuance_id(),
                successor: successor.issuance_id(),
                output_position: 0,
                input_position: 0,
                owner_role: 1,
                evaluator: [1; 32],
                channel: [2; 32],
                request: [3; 32],
                lane: 4,
                commitments: [[5; 32], [6; 32]],
                cohort,
                source_epoch: [8; 32],
                target_epoch: [9; 32],
            };
            let (admission, capsule) = issue(context, &client, &next_client);
            // A predecessor decoder is never constructed. Only its two
            // active input labels and the program enter evaluation.
            let inputs = BooleanCircuitInputs {
                circuit_id: client.circuit_id,
                labels: client
                    .input_encodings
                    .iter()
                    .zip([x, y])
                    .map(|(encoding, bit)| encoding.encode(bit))
                    .collect(),
            };
            drop(client);
            let (next_inputs, final_decoder) = next_client.into_shared_parts();
            let output = predecessor.evaluate(inputs).unwrap();
            (
                Fixture {
                    context,
                    admission,
                    capsule,
                    output,
                    successor,
                    final_decoder,
                },
                next_inputs,
            )
        }

        fn link_once(
            mut fixture: Fixture,
        ) -> Result<
            (
                BooleanCircuitInputs,
                BooleanCircuitProgram,
                SharedOutputDecoder,
            ),
            &'static str,
        > {
            // Keep only a duplicate of the same active output for the replay
            // assertion; the fixture never supplies an alternate encoding.
            let replay = BooleanCircuitOutputs {
                circuit_id: fixture.output.circuit_id,
                labels: fixture.output.labels.clone(),
            };
            let linked = translate(
                &mut fixture.admission,
                fixture.context,
                &fixture.capsule,
                fixture.output,
                &fixture.successor,
            );
            assert_eq!(
                translate(
                    &mut fixture.admission,
                    fixture.context,
                    &fixture.capsule,
                    replay,
                    &fixture.successor,
                )
                .err(),
                Some("edge retired"),
            );
            Ok((linked?, fixture.successor, fixture.final_decoder))
        }

        fn run(fixture: Fixture) -> Result<Vec<bool>, &'static str> {
            let (linked, successor, decoder) = link_once(fixture)?;
            Ok(decoder.decode(successor.evaluate(linked).unwrap()).unwrap())
        }

        #[test]
        fn and_to_not_truth_table() {
            for x in [false, true] {
                for y in [false, true] {
                    assert_eq!(run(fixture(x, y)), Ok(vec![!(x && y)]));
                }
            }
        }

        #[test]
        fn carried_bit_xor_owner_pad_has_ambiguous_terminal_bits() {
            let mut terminal_bits = [[false; 2]; 2];
            let mut public_schedule = None;
            // Enumerate independent bit/pad choices, with fresh garblings and
            // one-use admission per case. This tests the fixture's role
            // inputs and output ambiguity, not garbled-circuit privacy.
            for (bit, row) in [false, true].into_iter().zip(&mut terminal_bits) {
                for (pad, terminal_bit) in [false, true].into_iter().zip(row) {
                    let mut builder = BooleanCircuitBuilder::new().unwrap();
                    let carry_wire = builder.input().unwrap();
                    let pad_wire = builder.input().unwrap();
                    let masked_wire = builder.xor(carry_wire, pad_wire).unwrap();
                    let next = builder.finish(&[masked_wire]).unwrap();
                    let (fixture, owner_inputs) = fixture_with_successor(bit, true, next);
                    let (mut linked, evaluator, decoder) = link_once(fixture).unwrap();
                    assert_eq!(linked.circuit_id, owner_inputs.id());

                    // Use the same role-local active-label encoder as the
                    // shared-circuit sender. Audit in the harness before
                    // dropping the owner's pairs and passing the frame.
                    let carry = BooleanLabel(owner_inputs.encode(0, bit).unwrap());
                    let active_pad = BooleanLabel(owner_inputs.encode(1, pad).unwrap());
                    linked.labels.push(active_pad.clone());
                    assert!(linked.labels == [carry, active_pad]);
                    for (index, inactive_bit) in [(0, !bit), (1, !pad)] {
                        let inactive =
                            BooleanLabel(owner_inputs.encode(index, inactive_bit).unwrap());
                        assert!(!linked.labels.contains(&inactive));
                    }
                    drop(owner_inputs);

                    let digest = evaluator.public_schedule_digest();
                    assert_eq!(digest, *public_schedule.get_or_insert(digest));
                    let outputs = evaluator.evaluate(linked).unwrap();
                    // Terminal receives one active output and the existing
                    // output commitments; no input label or pad is handed off.
                    assert_eq!(outputs.labels.len(), 1);
                    assert_eq!(decoder.commitments.len(), 1);
                    let decoded = decoder.decode(outputs).unwrap();
                    assert_eq!(decoded, [bit ^ pad]);
                    *terminal_bit = decoded[0];
                }
            }
            assert_eq!(terminal_bits[0][0], terminal_bits[1][1]);
            assert_eq!(terminal_bits[0][1], terminal_bits[1][0]);
        }

        #[test]
        fn and_to_not_rejects_substitution_and_replay() {
            type Edit = fn(&mut Fixture);
            let context_edits: [Edit; 13] = [
                |f| f.context.predecessor[0] ^= 1,
                |f| f.context.successor[0] ^= 1,
                |f| f.context.output_position ^= 1,
                |f| f.context.input_position ^= 1,
                |f| f.context.owner_role ^= 1,
                |f| f.context.evaluator[0] ^= 1,
                |f| f.context.channel[0] ^= 1,
                |f| f.context.request[0] ^= 1,
                |f| f.context.lane ^= 1,
                |f| f.context.commitments.swap(0, 1),
                |f| f.context.cohort[0] ^= 1,
                |f| f.context.source_epoch[0] ^= 1,
                |f| f.context.target_epoch[0] ^= 1,
            ];
            for (field, edit) in context_edits.into_iter().enumerate() {
                let mut input = fixture(true, true);
                edit(&mut input);
                assert_eq!(run(input), Err("edge context refused"), "field {field}");
            }

            let mut input = fixture(true, false);
            input.output.circuit_id = fixture(true, false).output.circuit_id;
            assert_eq!(run(input), Err("edge context refused"));
            let mut input = fixture(true, false);
            input.successor = successor().1;
            assert_eq!(run(input), Err("edge context refused"));
            let mut input = fixture(true, false);
            input.output.labels[0].0[0] ^= 1;
            assert_eq!(run(input), Err("edge label refused"));
            let mut input = fixture(true, false);
            input.capsule.swap(0, 1);
            assert_eq!(run(input), Err("edge capsule refused"));
            let mut input = fixture(true, false);
            input.capsule[0].masked[0] ^= 1;
            assert_eq!(run(input), Err("edge capsule refused"));
            let mut input = fixture(true, false);
            input.capsule = fixture(true, false).capsule;
            assert_eq!(run(input), Err("edge capsule refused"));
        }
    }

    #[test]
    fn half_gate_and_xor_not_cover_all_truth_assignments() {
        for left_value in [false, true] {
            for right_value in [false, true] {
                let mut garbler = BooleanGarbler::new().unwrap();
                let left = garbler.wire().unwrap();
                let right = garbler.wire().unwrap();
                let (and_gate, and_output) = garbler.garble_and(&left, &right).unwrap();
                let xor_output = garbler.xor(&left, &right).unwrap();
                let not_output = garbler.not(&left).unwrap();
                let left_label = left.encode(left_value);
                let right_label = right.encode(right_value);

                let and_label = and_gate.evaluate(&left_label, &right_label);
                assert_eq!(
                    and_output.decode(&and_label).unwrap(),
                    left_value & right_value
                );
                let xor_label = evaluate_xor(&left_label, &right_label);
                assert_eq!(
                    xor_output.decode(&xor_label).unwrap(),
                    left_value ^ right_value
                );
                let not_label = evaluate_not(&left_label);
                assert_eq!(not_output.decode(&not_label).unwrap(), !left_value);
            }
        }
    }

    #[test]
    fn circuit_labels_cannot_cross_garblers() {
        let first = BooleanGarbler::new().unwrap();
        let second = BooleanGarbler::new().unwrap();
        let first_wire = first.wire().unwrap();
        let second_wire = second.wire().unwrap();
        assert!(first.xor(&first_wire, &second_wire).is_err());
        assert!(first_wire.decode(&second_wire.encode(false)).is_err());
    }

    #[test]
    fn every_and_gate_has_exactly_two_ciphertexts() {
        assert_eq!(2 * LABEL_BYTES, 32);
    }

    #[test]
    fn embedded_lookups_chain_labels_and_bind_public_topology() {
        let table = (0..16).map(|i| (3 * i + 5) % 16).collect::<Vec<u16>>();
        let mut schedule = None;
        for value in 0..16_u16 {
            let mut builder = BooleanCircuitBuilder::with_wire_limit(128).unwrap();
            let input = builder.input_word(4).unwrap();
            let intermediate = builder.logrow_lookup(&input, 4, &table).unwrap();
            let output = builder.logrow_lookup(&intermediate, 4, &table).unwrap();
            let (client, program) = builder.finish(&output).unwrap();
            assert_eq!(program.lookup_material_bytes(), 2 * ((7 + 16) * 16 + 8));
            if let Some(expected) = schedule {
                assert_eq!(program.public_schedule_digest(), expected);
            }
            schedule = Some(program.public_schedule_digest());
            let bits = (0..4)
                .map(|bit| value & (1 << bit) != 0)
                .collect::<Vec<_>>();
            let (inputs, decoder) = client.encode(&bits).unwrap();
            let decoded = decoder.decode(program.evaluate(inputs).unwrap()).unwrap();
            let actual = decoded
                .iter()
                .enumerate()
                .fold(0, |v, (i, &b)| v | (u16::from(b) << i));
            assert_eq!(actual, table[table[value as usize] as usize]);
        }
        let mut tiny = BooleanCircuitBuilder::with_wire_limit(4).unwrap();
        let input = tiny.input_word(4).unwrap();
        assert!(tiny.logrow_lookup(&input, 4, &table).is_err());
        assert!(tiny.constant(false).is_err());
        let mut foreign = BooleanCircuitBuilder::new().unwrap();
        assert!(foreign.logrow_lookup(&input, 4, &table).is_err());
    }

    #[test]
    fn fixed_key_hash_matches_independent_domain_vector() {
        assert_eq!(
            fixed_key_hash(&[0_u8; LABEL_BYTES], &[0_u8; CIRCUIT_ID_BYTES], 0, 0),
            [
                0x59, 0x3b, 0x7b, 0xc9, 0x46, 0xec, 0x06, 0x35, 0x7d, 0x1f, 0xcc, 0x35, 0xf8, 0xf1,
                0x3f, 0xa9,
            ]
        );
        assert_ne!(
            fixed_key_hash(&[0_u8; LABEL_BYTES], &[0_u8; CIRCUIT_ID_BYTES], 0, 0),
            fixed_key_hash(&[0_u8; LABEL_BYTES], &[0_u8; CIRCUIT_ID_BYTES], 0, 1)
        );
        assert_eq!(
            double_gf128([0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,]),
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x87]
        );
    }

    #[test]
    fn fixed_key_hash_nonzero_vector_locks_doubling_and_tweak_encoding() {
        let mut circuit_id = [0_u8; CIRCUIT_ID_BYTES];
        circuit_id[..8].copy_from_slice(&[0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17]);
        let label = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        assert_eq!(
            fixed_key_hash(&label, &circuit_id, 5, 1),
            [
                0x68, 0x44, 0x2d, 0xbb, 0x11, 0xd7, 0x26, 0x3f, 0x0a, 0x6b, 0x12, 0xe8, 0x38, 0xab,
                0xd3, 0x67,
            ]
        );
    }

    #[test]
    fn consuming_circuit_api_binds_inputs_outputs_and_payload_accounting() {
        let mut builder = BooleanCircuitBuilder::new().unwrap();
        let left = builder.input().unwrap();
        let right = builder.input().unwrap();
        let and = builder.and(left, right).unwrap();
        let xor = builder.xor(left, right).unwrap();
        let not = builder.not(left).unwrap();
        let (client, program) = builder.finish(&[and, xor, not]).unwrap();
        assert_eq!(program.and_gate_count(), 1);
        assert_eq!(program.evaluator_ciphertext_bytes().unwrap(), 32);
        let (inputs, decoder) = client.encode(&[true, false]).unwrap();
        let outputs = program.evaluate(inputs).unwrap();
        assert_eq!(decoder.decode(outputs).unwrap(), vec![false, true, false]);
    }

    #[test]
    fn consuming_circuit_api_rejects_cross_circuit_inputs() {
        let mut first = BooleanCircuitBuilder::new().unwrap();
        let first_input = first.input().unwrap();
        let (first_client, first_program) = first.finish(&[first_input]).unwrap();
        let mut second = BooleanCircuitBuilder::new().unwrap();
        let second_input = second.input().unwrap();
        let (second_client, second_program) = second.finish(&[second_input]).unwrap();
        let (first_inputs, _) = first_client.encode(&[true]).unwrap();
        let (_, second_decoder) = second_client.encode(&[true]).unwrap();
        assert!(second_program.evaluate(first_inputs).is_err());

        let mut third = BooleanCircuitBuilder::new().unwrap();
        let third_input = third.input().unwrap();
        let (third_client, third_program) = third.finish(&[third_input]).unwrap();
        let (third_inputs, _) = third_client.encode(&[false]).unwrap();
        let third_outputs = third_program.evaluate(third_inputs).unwrap();
        assert!(second_decoder.decode(third_outputs).is_err());
        drop(first_program);
    }

    #[test]
    fn signed_square_matches_every_i8_input() {
        for value in i8::MIN..=i8::MAX {
            let mut builder = BooleanCircuitBuilder::new().unwrap();
            let input = builder.input_word(8).unwrap();
            let square = builder.square_signed(&input).unwrap();
            let (client, program) = builder.finish(&square).unwrap();
            let encoded = (value as u8) as u128;
            let input_bits = (0..8)
                .map(|shift| encoded & (1_u128 << shift) != 0)
                .collect::<Vec<_>>();
            let (inputs, decoder) = client.encode(&input_bits).unwrap();
            let output_bits = decoder.decode(program.evaluate(inputs).unwrap()).unwrap();
            let decoded = output_bits
                .iter()
                .enumerate()
                .fold(0_u32, |result, (shift, bit)| {
                    result | (u32::from(*bit) << shift)
                });
            assert_eq!(decoded, i32::from(value).unsigned_abs().pow(2));
        }
    }

    #[test]
    fn signed_public_division_matches_exact_ties_even_at_boundaries() {
        let inputs = [
            -128_i8, -127, -64, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 64, 127,
        ];
        for divisor in [1_u16, 2, 3, 5, 7, 15, 31, 127, 128, 255, 256] {
            for value in inputs {
                let mut builder = BooleanCircuitBuilder::new().unwrap();
                let input = builder.input_word(8).unwrap();
                let result = builder
                    .divide_signed_by_public_ties_even(&input, divisor)
                    .unwrap();
                let (client, program) = builder.finish(&result).unwrap();
                let raw = value as u8;
                let input_bits = (0..8)
                    .map(|bit| raw & (1_u8 << bit) != 0)
                    .collect::<Vec<_>>();
                let (labels, decoder) = client.encode(&input_bits).unwrap();
                let bits = decoder.decode(program.evaluate(labels).unwrap()).unwrap();
                let output = bits
                    .iter()
                    .enumerate()
                    .fold(0u8, |word, (bit, flag)| word | (u8::from(*flag) << bit))
                    as i8;
                let absolute = i32::from(value).abs();
                let divisor = i32::from(divisor);
                let quotient = absolute / divisor;
                let remainder = absolute % divisor;
                let rounded = quotient
                    + i32::from(
                        remainder * 2 > divisor || (remainder * 2 == divisor && quotient % 2 != 0),
                    );
                let expected = if value < 0 { -rounded } else { rounded };
                assert_eq!(i32::from(output), expected, "{value}/{divisor}");
            }
        }
    }

    #[test]
    fn signed_public_division_admits_i64_minimum_without_overflow() {
        for (value, divisor) in [(i64::MIN, 1_u16), (i64::MIN, 3), (i64::MAX, 256)] {
            let mut builder = BooleanCircuitBuilder::new().unwrap();
            let input = builder.input_word(64).unwrap();
            let result = builder
                .divide_signed_by_public_ties_even(&input, divisor)
                .unwrap();
            let (client, program) = builder.finish(&result).unwrap();
            let raw = value as u64;
            let bits = (0..64)
                .map(|bit| raw & (1_u64 << bit) != 0)
                .collect::<Vec<_>>();
            let (labels, decoder) = client.encode(&bits).unwrap();
            let output = decoder
                .decode(program.evaluate(labels).unwrap())
                .unwrap()
                .iter()
                .enumerate()
                .fold(0u64, |word, (bit, flag)| word | (u64::from(*flag) << bit))
                as i64;
            let absolute = i128::from(value).abs();
            let divisor = i128::from(divisor);
            let quotient = absolute / divisor;
            let remainder = absolute % divisor;
            let rounded = quotient
                + i128::from(
                    remainder * 2 > divisor || (remainder * 2 == divisor && quotient % 2 != 0),
                );
            let expected = if value < 0 { -rounded } else { rounded };
            assert_eq!(i128::from(output), expected, "{value}/{divisor}");
        }
    }

    #[test]
    fn signed_public_division_rejects_invalid_width_divisor_and_foreign_wires() {
        let mut builder = BooleanCircuitBuilder::new().unwrap();
        let input = builder.input_word(8).unwrap();
        assert!(builder
            .divide_signed_by_public_ties_even(&input, 0)
            .is_err());
        assert!(builder
            .divide_signed_by_public_ties_even(&input, 257)
            .is_err());
        assert!(builder
            .divide_signed_by_public_ties_even(&input[..1], 2)
            .is_err());
        let mut foreign = BooleanCircuitBuilder::new().unwrap();
        let other = foreign.input_word(8).unwrap();
        assert!(builder
            .divide_signed_by_public_ties_even(&other, 1)
            .is_err());
    }

    #[test]
    fn signed_public_multiplication_matches_independent_exact_rounding() {
        let values = [-1_048_576_i32, -513, -3, -2, -1, 0, 1, 2, 3, 513, 1_048_576];
        for factor in [-67_108_864_i64, -3, -1, 0, 1, 3, 67_108_864] {
            for value in values {
                let mut builder = BooleanCircuitBuilder::new().unwrap();
                let input = builder.input_word(22).unwrap();
                let result = builder
                    .multiply_signed_by_public_round_ties_even(&input, factor, 20, 32)
                    .unwrap();
                let (client, program) = builder.finish(&result).unwrap();
                let raw = value as u32;
                let input_bits = (0..22)
                    .map(|bit| raw & (1_u32 << bit) != 0)
                    .collect::<Vec<_>>();
                let (labels, decoder) = client.encode(&input_bits).unwrap();
                let output = decoder
                    .decode(program.evaluate(labels).unwrap())
                    .unwrap()
                    .iter()
                    .enumerate()
                    .fold(0u32, |word, (bit, flag)| word | (u32::from(*flag) << bit))
                    as i32;
                let product = i128::from(value) * i128::from(factor);
                let magnitude = product.unsigned_abs();
                let quotient = magnitude >> 20;
                let remainder = magnitude & ((1 << 20) - 1);
                let rounded = quotient
                    + u128::from(
                        remainder > 1 << 19 || (remainder == 1 << 19 && quotient & 1 != 0),
                    );
                let expected = if product < 0 {
                    -(rounded as i128)
                } else {
                    rounded as i128
                };
                assert_eq!(i128::from(output), expected, "{value}*{factor}/2^20");
            }
        }
    }

    #[test]
    fn signed_public_multiplication_rejects_foreign_wires_and_unsafe_widths() {
        let mut builder = BooleanCircuitBuilder::new().unwrap();
        let input = builder.input_word(22).unwrap();
        assert!(builder
            .multiply_signed_by_public_round_ties_even(&input, 1 << 28, 20, 32)
            .is_err());
        assert!(builder
            .multiply_signed_by_public_round_ties_even(&input, 1, 0, 32)
            .is_err());
        assert!(builder
            .multiply_signed_by_public_round_ties_even(&input, 1, 20, 30)
            .is_err());
        let mut foreign = BooleanCircuitBuilder::new().unwrap();
        let other = foreign.input_word(22).unwrap();
        assert!(builder
            .multiply_signed_by_public_round_ties_even(&other, 0, 20, 32)
            .is_err());
    }

    #[test]
    fn reciprocal_square_root_matches_small_exact_profile_cases() {
        for sum_squares in [0_u8, 1, 4, 16, 64, 255] {
            let mut builder = BooleanCircuitBuilder::new().unwrap();
            let sum = builder.input_word(8).unwrap();
            let normalizer = builder.reciprocal_sqrt_q(&sum, 1, 5).unwrap();
            let (client, program) = builder.finish(&normalizer).unwrap();
            let bits = (0..8)
                .map(|shift| sum_squares & (1_u8 << shift) != 0)
                .collect::<Vec<_>>();
            let (inputs, decoder) = client.encode(&bits).unwrap();
            let output = decoder.decode(program.evaluate(inputs).unwrap()).unwrap();
            let decoded = output
                .iter()
                .enumerate()
                .fold(0_u32, |value, (shift, bit)| {
                    value | (u32::from(*bit) << shift)
                });
            let denominator = f64::from(sum_squares) * 1_000_000.0 + 1_048_576.0;
            let expected = (32.0 * (1_000_000.0 / denominator).sqrt()).round() as u32;
            assert_eq!(decoded, expected, "sum_squares={sum_squares}");
        }
    }

    #[test]
    fn protected_rms_norm_tiny_row_matches_integer_contract() {
        let values = [3_i64, -4];
        let weights = [3_i64, -2];
        let mut builder = BooleanCircuitBuilder::new().unwrap();
        let rows = (0..values.len())
            .map(|_| builder.input_word(4).unwrap())
            .collect::<Vec<_>>();
        let outputs = builder.rms_norm_direct_q(&rows, &weights, 5).unwrap();
        let flat_outputs = outputs.into_iter().flatten().collect::<Vec<_>>();
        let (client, program) = builder.finish(&flat_outputs).unwrap();
        let input_bits = values
            .iter()
            .flat_map(|value| {
                let encoded = (*value as i8 as u8) & 0x0f;
                (0..4).map(move |shift| encoded & (1_u8 << shift) != 0)
            })
            .collect::<Vec<_>>();
        let (inputs, decoder) = client.encode(&input_bits).unwrap();
        let bits = decoder.decode(program.evaluate(inputs).unwrap()).unwrap();
        let decoded = bits
            .chunks_exact(64)
            .map(|word| {
                word.iter().enumerate().fold(0_u64, |value, (shift, bit)| {
                    value | (u64::from(*bit) << shift)
                }) as i64
            })
            .collect::<Vec<_>>();

        let sum_squares = values.iter().map(|value| value * value).sum::<i64>();
        let denominator = sum_squares * 1_000_000 + 2 * 1_048_576;
        let normalizer = (32.0 * (2_000_000.0 / denominator as f64).sqrt()).round() as i64;
        let expected = values
            .iter()
            .zip(weights)
            .map(|(value, weight)| {
                let product = value * weight * normalizer;
                let magnitude = product.unsigned_abs();
                let quotient = magnitude / 32;
                let remainder = magnitude % 32;
                let rounded =
                    quotient + u64::from(remainder > 16 || (remainder == 16 && quotient & 1 == 1));
                if product.is_negative() {
                    -(rounded as i64)
                } else {
                    rounded as i64
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn protected_q10_rms_norm_matches_core_contract() {
        let input = [1536_i16, -768_i16];
        let weights = [1024_i16, 896_i16];
        let expected = pllm_core::rms_norm::rms_norm_q10_direct(&input, &weights).unwrap();
        let estimate = estimate_rms_norm_q10_direct(&weights).unwrap();
        let (client, program) = prepare_rms_norm_q10_direct(&weights).unwrap();
        assert_eq!(program.and_gate_count(), 196_910);
        assert_eq!(
            estimate.and_gate_count,
            u64::try_from(program.and_gate_count()).unwrap()
        );
        assert_eq!(
            program.evaluator_ciphertext_bytes().unwrap(),
            u64::try_from(program.and_gate_count()).unwrap() * 32
        );
        let (inputs, decoder) = client.encode(&input).unwrap();
        let outputs = program.evaluate(inputs).unwrap();
        assert_eq!(decoder.decode(outputs).unwrap(), expected);
    }

    #[test]
    fn q10_rms_norm_estimate_handles_maximum_width_without_building() {
        let weights = vec![1024_i16; 8192];
        let estimate = estimate_rms_norm_q10_direct(&weights).unwrap();
        assert_eq!(estimate.and_gate_count, 51_829_962);
        assert_eq!(
            estimate.evaluator_ciphertext_bytes,
            estimate.and_gate_count * 32
        );
    }
}
