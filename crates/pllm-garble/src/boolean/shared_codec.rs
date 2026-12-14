//! Local public schedule and ordered material records for generated shared circuits.

use super::{
    BooleanCircuitBuilder, BooleanWire, MAX_REFERENCE_AND_GATES, MAX_REFERENCE_INPUTS,
    MAX_REFERENCE_OUTPUTS, MAX_REFERENCE_WIRES,
};
use sha2::{Digest, Sha256};

pub(crate) mod material;

/// Gate recipes used by both shared-circuit issuance and schedule recording.
/// Preserve the order of the corresponding Boolean builder operations: wire
/// positions and half-gate indices are part of the existing public binding.
pub(crate) trait GateRecipe {
    type Wire: Copy;

    fn input(&mut self) -> Result<Self::Wire, String>;
    fn constant(&mut self, value: bool) -> Result<Self::Wire, String>;
    fn not(&mut self, input: Self::Wire) -> Result<Self::Wire, String>;
    fn xor(&mut self, left: Self::Wire, right: Self::Wire) -> Result<Self::Wire, String>;
    fn and(&mut self, left: Self::Wire, right: Self::Wire) -> Result<Self::Wire, String>;

    fn add_unsigned(
        &mut self,
        left: &[Self::Wire],
        right: &[Self::Wire],
    ) -> Result<Vec<Self::Wire>, String> {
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
        Ok(sum)
    }

    fn below_constant(
        &mut self,
        value: &[Self::Wire],
        constant: u128,
    ) -> Result<Self::Wire, String> {
        if value.is_empty() || value.len() > 128 {
            return Err("Boolean comparison width must be between 1 and 128".into());
        }
        if value.len() < 128 && constant >= (1_u128 << value.len()) {
            return Err("Boolean comparison constant does not fit the value width".into());
        }
        let mut less = self.constant(false)?;
        let mut equal = self.constant(true)?;
        for (index, &bit) in value.iter().enumerate().rev() {
            let not_value = self.not(bit)?;
            if constant & (1_u128 << index) != 0 {
                let newly_less = self.and(equal, not_value)?;
                less = self.xor(less, newly_less)?;
                equal = self.and(equal, bit)?;
            } else {
                equal = self.and(equal, not_value)?;
            }
        }
        Ok(less)
    }

    fn subtract_unsigned(
        &mut self,
        left: &[Self::Wire],
        right: &[Self::Wire],
    ) -> Result<Vec<Self::Wire>, String> {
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
        Ok(difference)
    }
}

impl GateRecipe for BooleanCircuitBuilder {
    type Wire = BooleanWire;

    fn input(&mut self) -> Result<BooleanWire, String> {
        Self::input(self)
    }

    fn constant(&mut self, value: bool) -> Result<BooleanWire, String> {
        Self::constant(self, value)
    }

    fn not(&mut self, input: BooleanWire) -> Result<BooleanWire, String> {
        Self::not(self, input)
    }

    fn xor(&mut self, left: BooleanWire, right: BooleanWire) -> Result<BooleanWire, String> {
        Self::xor(self, left, right)
    }

    fn and(&mut self, left: BooleanWire, right: BooleanWire) -> Result<BooleanWire, String> {
        Self::and(self, left, right)
    }
}

mod schedule {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Step {
        // All constant labels, including private mask slots, are opaque.
        Constant,
        Not(usize),
        Xor(usize, usize),
        And(usize, usize, u64),
    }

    pub(crate) struct ScheduleRecorder {
        wire_limit: usize,
        input_count: usize,
        and_count: u64,
        steps: Vec<Step>,
    }

    pub(crate) struct PublicSchedule {
        pub(super) input_count: usize,
        pub(super) steps: Vec<Step>,
        pub(super) outputs: Vec<usize>,
    }

    impl ScheduleRecorder {
        pub(crate) fn new(wire_limit: usize) -> Result<Self, String> {
            if wire_limit == 0 || wire_limit > MAX_REFERENCE_WIRES {
                return Err("Boolean circuit wire admission exceeds the reference limit".into());
            }
            Ok(Self {
                wire_limit,
                input_count: 0,
                and_count: 0,
                steps: Vec::new(),
            })
        }

        fn wire_count(&self) -> usize {
            self.input_count + self.steps.len()
        }

        fn next_wire(&self) -> Result<usize, String> {
            let next = self.wire_count();
            if next >= self.wire_limit {
                return Err("Boolean reference circuit wire limit exceeded".into());
            }
            Ok(next)
        }

        fn require_existing(&self, wires: &[usize]) -> Result<(), String> {
            if wires.iter().any(|&wire| wire >= self.wire_count()) {
                return Err("Boolean schedule wire is not yet defined".into());
            }
            Ok(())
        }

        fn push(&mut self, step: Step) -> Result<usize, String> {
            let wire = self.next_wire()?;
            self.steps
                .try_reserve(1)
                .map_err(|_| "Boolean schedule allocation failed")?;
            self.steps.push(step);
            Ok(wire)
        }

        pub(crate) fn private_mask_word(&mut self, width: usize) -> Result<Vec<usize>, String> {
            if !(1..=64).contains(&width) || width > self.wire_limit - self.wire_count() {
                return Err("Boolean mask slots exceed schedule wire bounds".into());
            }
            (0..width).map(|_| self.push(Step::Constant)).collect()
        }

        pub(crate) fn finish(self, outputs: Vec<usize>) -> Result<PublicSchedule, String> {
            if outputs.is_empty() || outputs.len() > MAX_REFERENCE_OUTPUTS {
                return Err("Boolean circuit output count is outside the reference limit".into());
            }
            self.require_existing(&outputs)?;
            Ok(PublicSchedule {
                input_count: self.input_count,
                steps: self.steps,
                outputs,
            })
        }
    }

    impl GateRecipe for ScheduleRecorder {
        type Wire = usize;

        fn input(&mut self) -> Result<usize, String> {
            if !self.steps.is_empty() {
                return Err("Boolean circuit inputs must be declared before gates".into());
            }
            if self.input_count >= MAX_REFERENCE_INPUTS {
                return Err("Boolean reference circuit input limit exceeded".into());
            }
            let wire = self.next_wire()?;
            self.input_count += 1;
            Ok(wire)
        }

        fn constant(&mut self, _value: bool) -> Result<usize, String> {
            self.push(Step::Constant)
        }

        fn not(&mut self, input: usize) -> Result<usize, String> {
            self.require_existing(&[input])?;
            self.push(Step::Not(input))
        }

        fn xor(&mut self, left: usize, right: usize) -> Result<usize, String> {
            self.require_existing(&[left, right])?;
            self.push(Step::Xor(left, right))
        }

        fn and(&mut self, left: usize, right: usize) -> Result<usize, String> {
            self.require_existing(&[left, right])?;
            if self.and_count >= MAX_REFERENCE_AND_GATES as u64 {
                return Err("Boolean reference circuit AND-gate limit exceeded".into());
            }
            let wire = self.push(Step::And(left, right, self.and_count))?;
            self.and_count += 1;
            Ok(wire)
        }
    }

    impl PublicSchedule {
        pub(crate) fn digest(&self) -> [u8; 32] {
            fn wire(hash: &mut Sha256, index: usize) {
                hash.update((index as u64).to_le_bytes());
            }

            let mut hash = Sha256::new();
            hash.update(b"pllm.boolean.public_schedule.v1\0");
            for count in [
                self.input_count,
                self.input_count + self.steps.len(),
                self.outputs.len(),
                self.steps.len(),
            ] {
                wire(&mut hash, count);
            }
            for &output in &self.outputs {
                wire(&mut hash, output);
            }
            for &step in &self.steps {
                match step {
                    Step::Constant => hash.update([0]),
                    Step::Not(input) => {
                        hash.update([1]);
                        wire(&mut hash, input);
                    }
                    Step::Xor(left, right) => {
                        hash.update([2]);
                        wire(&mut hash, left);
                        wire(&mut hash, right);
                    }
                    Step::And(left, right, index) => {
                        hash.update([3]);
                        wire(&mut hash, left);
                        wire(&mut hash, right);
                        hash.update(index.to_le_bytes());
                    }
                }
            }
            hash.finalize().into()
        }

        pub(crate) fn matches_sender(&self, sender: &super::super::SharedInputEncodings) -> bool {
            self.input_count == sender.encodings.len()
        }

        pub(crate) fn matches_program(
            &self,
            program: &super::super::BooleanCircuitProgram,
        ) -> bool {
            use super::super::BooleanInstruction as Real;
            self.input_count == program.input_count
                && self.input_count + self.steps.len() == program.wire_count
                && self.outputs == program.output_wires
                && self.steps.len() == program.instructions.len()
                && self
                    .steps
                    .iter()
                    .zip(&program.instructions)
                    .all(|(&step, op)| {
                        let expected = match op {
                            Real::Constant(_) => Step::Constant,
                            Real::Not { input } => Step::Not(*input),
                            Real::Xor { left, right } => Step::Xor(*left, *right),
                            Real::And { left, right, gate }
                                if gate.circuit_id == program.circuit_id =>
                            {
                                Step::And(*left, *right, gate.gate_index)
                            }
                            _ => return false,
                        };
                        step == expected
                    })
                && self.digest() == program.public_schedule_digest()
        }

        #[cfg(test)]
        pub(crate) fn change_first_and_ordinal(&mut self) {
            for step in &mut self.steps {
                if let Step::And(_, _, ordinal) = step {
                    *ordinal += 1;
                    return;
                }
            }
            panic!("generated schedule has no AND");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::shared_coefficient_carry::record_generated_coefficient_carry;

        #[test]
        fn same_count_reorders_change_generated_schedule_digest() {
            let mut schedule = record_generated_coefficient_carry().unwrap();
            let digest = schedule.digest();
            // The first reconstructed word starts with a constant and two
            // XORs, then two independent ANDs with already defined operands.
            assert!(matches!(schedule.steps[3], Step::And(_, _, 0)));
            assert!(matches!(schedule.steps[4], Step::And(_, _, 1)));
            schedule.steps.swap(3, 4);
            assert_ne!(schedule.digest(), digest);
            schedule.steps.swap(3, 4);

            let Step::And(left, right, index) = schedule.steps[3] else {
                unreachable!();
            };
            schedule.steps[3] = Step::And(right, left, index);
            assert_ne!(schedule.digest(), digest);
            schedule.steps[3] = Step::And(left, right, index);

            schedule.outputs.swap(0, 1);
            assert_ne!(schedule.digest(), digest);
        }

        #[test]
        fn refuses_malformed_and_forward_wires_without_advancing() {
            assert!(ScheduleRecorder::new(0).is_err());
            assert!(ScheduleRecorder::new(MAX_REFERENCE_WIRES + 1).is_err());
            let mut recorder = ScheduleRecorder::new(3).unwrap();
            let input = recorder.input().unwrap();
            assert!(recorder.not(1).is_err()); // next output is not yet an operand
            assert!(recorder.xor(input, usize::MAX).is_err());
            assert!(recorder.and(1, input).is_err());
            assert!(recorder.private_mask_word(0).is_err());
            assert!(recorder.private_mask_word(65).is_err());
            assert!(recorder.private_mask_word(3).is_err()); // only two wires remain
            let carry = recorder.and(input, input).unwrap();
            assert_eq!(carry, 1);
            assert_eq!(recorder.steps, [Step::And(0, 0, 0)]);
            assert!(recorder.input().is_err());
            assert_eq!(recorder.not(carry).unwrap(), 2);
            assert!(recorder.constant(false).is_err());
            assert!(recorder.finish(vec![3]).is_err());
            assert!(ScheduleRecorder::new(1).unwrap().finish(vec![]).is_err());
        }
    }
}

pub(crate) use schedule::{PublicSchedule, ScheduleRecorder};
