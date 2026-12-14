//! Fixed record bodies. Authentication and envelope handling belong to the role owner.

use super::schedule::{PublicSchedule, Step};
use crate::boolean::{
    BooleanCircuitProgram, BooleanInstruction, BooleanLabel, BooleanWireEncoding, HalfGate,
    SharedInputEncodings, SharedOutputDecoder, CIRCUIT_ID_BYTES, LABEL_BYTES,
};
use crate::shared_allocation::{allocate, Budget, Error};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

pub(crate) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    pub(crate) fn take<const N: usize>(&mut self) -> Result<&'a [u8; N], Error> {
        let (head, tail) = self.0.split_at_checked(N).ok_or(Error::Context)?;
        self.0 = tail;
        head.try_into().map_err(|_| Error::Context)
    }

    pub(crate) fn finish(self) -> Result<(), Error> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Error::Context)
        }
    }
}

pub(crate) struct Geometry {
    pub inputs: usize,
    pub outputs: usize,
    pub wires: usize,
    pub ciphertext_bytes: usize,
    pub constant_bytes: usize,
    pub metadata_bytes: usize,
}

impl PublicSchedule {
    pub(crate) fn geometry(&self) -> Geometry {
        let mut shape = Geometry {
            inputs: self.input_count,
            outputs: self.outputs.len(),
            wires: self.input_count + self.steps.len(),
            ciphertext_bytes: 0,
            constant_bytes: 0,
            metadata_bytes: CIRCUIT_ID_BYTES + 4 * 8 + self.outputs.len() * 8,
        };
        for step in &self.steps {
            shape.metadata_bytes += match step {
                Step::Constant => {
                    shape.constant_bytes += LABEL_BYTES;
                    1
                }
                Step::Not(_) => 1 + 8,
                Step::Xor(..) => 1 + 2 * 8,
                Step::And(..) => {
                    shape.ciphertext_bytes += 2 * LABEL_BYTES;
                    1 + 3 * 8
                }
            };
        }
        shape
    }

    pub(crate) fn read_inputs(
        &self,
        reader: &mut Reader<'_>,
        id: [u8; CIRCUIT_ID_BYTES],
        budget: &Budget,
    ) -> Result<SharedInputEncodings, Error> {
        let mut encodings = allocate(self.input_count, budget)?;
        let mut common_delta = Zeroizing::new([0; LABEL_BYTES]);
        for index in 0..self.input_count {
            let zero = reader.take::<LABEL_BYTES>()?;
            let one = reader.take::<LABEL_BYTES>()?;
            let mut delta = Zeroizing::new([0; LABEL_BYTES]);
            for (byte, (&zero, &one)) in delta.iter_mut().zip(zero.iter().zip(one)) {
                *byte = zero ^ one;
            }
            if index == 0 {
                if delta[LABEL_BYTES - 1] & 1 != 1 {
                    return Err(Error::Context);
                }
                *common_delta = *delta;
            } else if !bool::from(common_delta.as_slice().ct_eq(delta.as_slice())) {
                return Err(Error::Context);
            }
            encodings.push(BooleanWireEncoding {
                zero: *zero,
                delta: *common_delta,
            });
        }
        Ok(SharedInputEncodings {
            circuit_id: id,
            encodings,
        })
    }

    pub(crate) fn read_evaluator(
        self,
        reader: &mut Reader<'_>,
        id: [u8; CIRCUIT_ID_BYTES],
        budget: &Budget,
    ) -> Result<(BooleanCircuitProgram, SharedOutputDecoder), Error> {
        let mut commitments = Zeroizing::new(allocate(self.outputs.len(), budget)?);
        for _ in &self.outputs {
            let zero = reader.take::<32>()?;
            let one = reader.take::<32>()?;
            if bool::from(zero.ct_eq(one)) {
                return Err(Error::Context);
            }
            commitments.push([*zero, *one]);
        }
        let mut instructions = allocate(self.steps.len(), budget)?;
        let wire_count = self.input_count + self.steps.len();
        for step in self.steps {
            instructions.push(match step {
                Step::Constant => BooleanInstruction::Constant(BooleanLabel(*reader.take()?)),
                Step::Not(input) => BooleanInstruction::Not { input },
                Step::Xor(left, right) => BooleanInstruction::Xor { left, right },
                Step::And(left, right, gate_index) => {
                    let generator = reader.take()?;
                    let evaluator = reader.take()?;
                    BooleanInstruction::And {
                        left,
                        right,
                        gate: HalfGate {
                            circuit_id: id,
                            gate_index,
                            generator_table: *generator,
                            evaluator_table: *evaluator,
                        },
                    }
                }
            });
        }
        Ok((
            BooleanCircuitProgram {
                circuit_id: id,
                input_count: self.input_count,
                wire_count,
                output_wires: self.outputs,
                instructions,
            },
            SharedOutputDecoder {
                circuit_id: id,
                commitments,
            },
        ))
    }
}

impl SharedInputEncodings {
    pub(crate) fn write_ordered_pairs(&self, out: &mut Vec<u8>) {
        for encoding in &self.encodings {
            out.extend_from_slice(&encoding.zero);
            out.extend_from_slice(&encoding.encode(true).0);
        }
    }
}

pub(crate) fn write_evaluator(
    program: &BooleanCircuitProgram,
    decoder: &SharedOutputDecoder,
    out: &mut Vec<u8>,
) {
    for pair in &*decoder.commitments {
        out.extend_from_slice(&pair[0]);
        out.extend_from_slice(&pair[1]);
    }
    // The role owner already matches every instruction against the local schedule.
    for instruction in &program.instructions {
        match instruction {
            BooleanInstruction::Constant(label) => out.extend_from_slice(&label.0),
            BooleanInstruction::And { gate, .. } => {
                out.extend_from_slice(&gate.generator_table);
                out.extend_from_slice(&gate.evaluator_table);
            }
            _ => {}
        }
    }
}

pub(crate) fn decoder_matches(
    decoder: &SharedOutputDecoder,
    id: [u8; CIRCUIT_ID_BYTES],
    outputs: usize,
) -> bool {
    decoder.circuit_id == id && decoder.commitments.len() == outputs
}
