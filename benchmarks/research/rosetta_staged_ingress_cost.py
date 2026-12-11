"""Generated-only cost model for a *hypothetical* role-private ROSETTA circuit.

Uses SHA-256's literal round schedule and PLLM's current Boolean gate shapes.
The XOR-share adapter is a pricing assumption, not an available protocol.
Run: .venv/bin/python -B -m benchmarks.research.rosetta_staged_ingress_cost
"""

from dataclasses import dataclass

from benchmarks.research.rosetta_committed_input import SHARED_CIRCUIT_MAX_WIRES
from benchmarks.research.rosetta_split_owner import ALIGNMENT, M, Q25
from benchmarks.research.rosetta_split_owner_ingress import _phase_prefix, _phase_preimage


@dataclass
class Stage:
    garbler_inputs: int
    evaluator_inputs: int
    linked_input_bits: int
    outputs: int
    wires: int = 0
    ands: int = 0
    constants: int = 0

    def __post_init__(self):
        # Public 0/1, one XOR per linked input, fresh secret mask and XOR per output.
        self.wires = self.garbler_inputs + self.evaluator_inputs + self.linked_input_bits
        self.wires += 2 + 2 * self.outputs
        self.constants = 2 + self.outputs

    def gates(self, wires, ands=0, constants=0):
        self.wires += wires
        self.ands += ands
        self.constants += constants

    def add(self, width, count=1):
        self.gates(count * (1 + 5 * width), count * 2 * width, count)

    def subtract_and_select(self, width, count=1):
        # Seven gates per subtraction bit, three for select, initial borrow.
        self.gates(count * (1 + 10 * width), count * 3 * width, count)

    @property
    def evaluator_gate_bytes(self):
        return self.ands * 32 + self.constants * 16

    @property
    def dealer_payload(self):
        # Extend shared_circuit's logical resource formulas to unequal counts
        # and bit-packed output masks. This is not a dealer wire codec.
        return (
            32 * (self.garbler_inputs + self.evaluator_inputs)
            + 32 * self.evaluator_inputs
            + (self.outputs + 7) // 8
            + 17 * self.evaluator_inputs
            + 64 * self.outputs
            + self.evaluator_gate_bytes
        )

    @property
    def inner_peer_payload(self):
        # Four 78-byte inner frames, receiver choice and OT response,
        # and garbler active input labels. Does not price a link proof.
        return 4 * 78 + 16 * self.garbler_inputs + 33 * self.evaluator_inputs


PHASE_BITS = M.bit_length()
MASK_BITS = Q25.bit_length() - 1
HASH_STATE_BITS = (8 + 16) * 32 + PHASE_BITS
VERIFIED_PHASE_BITS = PHASE_BITS + 1
REDUCED_WIDTH = PHASE_BITS + 1
NUMERATOR_WIDTH = REDUCED_WIDTH + MASK_BITS
ALIGNED_ROUNDING_CONSTANT = M // 2 + M * (ALIGNMENT % Q25)

# Both admitted phase inputs are below M. After a single subtraction the
# reduced p is at most M-1, so the aligned numerator fits without truncation.
assert 0 <= ALIGNED_ROUNDING_CONSTANT < M * Q25
assert ((M - 1) << MASK_BITS) + ALIGNED_ROUNDING_CONSTANT < 1 << NUMERATOR_WIDTH


def hash_stages(role):
    stages = []
    for first in range(0, 64, 16):
        linked = HASH_STATE_BITS if first else 0
        private = PHASE_BITS + 256 if first == 0 else 0
        last = first == 48
        stage = Stage(
            linked + (private if role == 0 else 0),
            linked + (private if role == 1 else 0),
            linked,
            VERIFIED_PHASE_BITS if last else HASH_STATE_BITS,
        )
        # Round: seven ripple adds; two large sigmas (four XORs per bit);
        # Ch = g xor (e and (f xor g)); Maj = (a and b) xor (c and (a xor b)).
        stage.add(32, 16 * 7)
        stage.gates(16 * 32 * (4 + 3 + 4), 16 * 32 * 3)
        if first:
            # Rolling schedule: three adds and two small sigmas. Price XORs
            # with zero padding as gates too. Rotations are wire references.
            stage.add(32, 16 * 3)
            stage.gates(16 * 32 * 4)
        if last:
            stage.add(32, 8)  # Feed-forward against public midstate.
            stage.gates(256 + 255, 255)  # At most 256 inversions and an AND tree.
            ones = M.bit_count()
            stage.gates(2 + 4 * ones + 2 * (PHASE_BITS - ones), PHASE_BITS + ones, 2)
            stage.gates(1, 1)  # Canonical p AND matching digest.
        stages.append(stage)
    return stages


def conversion_stage():
    """Arithmetic through XOR-masked body/validity; excludes publication."""
    linked = 2 * VERIFIED_PHASE_BITS
    stage = Stage(linked + MASK_BITS, linked + MASK_BITS, linked, MASK_BITS + 1)
    stage.add(REDUCED_WIDTH)  # Exact sum of the two *linked* canonical phases.
    stage.subtract_and_select(REDUCED_WIDTH)
    stage.add(NUMERATOR_WIDTH)  # (p << 25) + ALIGNED_ROUNDING_CONSTANT.
    # Restoring division by public M. A shifted remainder is less than 2*M;
    # invert the borrow for each of the low 25 retained quotient bits.
    stage.subtract_and_select(REDUCED_WIDTH, NUMERATOR_WIDTH)
    stage.gates(MASK_BITS)
    stage.add(MASK_BITS, 2)  # Independent owner body contributions, mod Q25.
    stage.gates(1 + MASK_BITS, 1 + MASK_BITS)  # AND validity bits and gate body.
    return stage


def check_generated_handoff_discriminator():
    """A same-width XOR handoff alone does not bind predecessor to successor.

    Use one public fixture bit; no phase share or denominator enters this
    check. Both receiver inputs are canonical, and changing its input changes
    the successor bit while the predecessor is fixed.
    """
    fixture_bit, garbler_mask = 0, 1
    evaluator_share = fixture_bit ^ garbler_mask
    assert garbler_mask ^ evaluator_share == fixture_bit
    assert garbler_mask ^ (evaluator_share ^ 1) != fixture_bit


def main():
    digest = bytes(32)
    assert len(_phase_prefix(digest, 0)) == 75
    assert len(_phase_preimage(digest, 0, 0, bytes(32))) == 115
    first, second = (hash_stages(role) for role in (0, 1))
    stages = [*first, *second, conversion_stage()]
    peak = max(stage.wires for stage in stages)
    assert sum(stage.wires for stage in first) > SHARED_CIRCUIT_MAX_WIRES
    assert peak <= SHARED_CIRCUIT_MAX_WIRES
    check_generated_handoff_discriminator()
    print("ROSETTA generated source model; excludes authenticated stage handoff costs")
    for name, group in (("role 0 SHA", first), ("role 1 SHA", second), ("Q25 arithmetic", stages[-1:])):
        print(f"{name} stage wires: {[stage.wires for stage in group]}")
    print(f"peak wires: {peak:,} / {SHARED_CIRCUIT_MAX_WIRES:,}")
    for field in ("wires", "ands", "evaluator_gate_bytes", "dealer_payload", "inner_peer_payload"):
        print(f"aggregate {field}: {sum(getattr(stage, field) for stage in stages):,}")
    print("generated one-bit handoff discriminator passed")


if __name__ == "__main__":
    main()
