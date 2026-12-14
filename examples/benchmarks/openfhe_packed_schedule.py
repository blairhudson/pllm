"""Record shared CKKS arithmetic as a bounded public plan for the local probe."""

from functools import reduce
from struct import pack, unpack_from
from types import SimpleNamespace

import numpy as np

from pllm.runtime.ckks_reference import sum_rotated


def packed_records(plan, offset, count, slots):
    """Yield opcode, operands, coefficient view and next offset from a public plan."""
    if unpack_from("<H", plan, offset) != (count,):
        raise ValueError("packed record count differs")
    offset += 2
    lengths = (0, 0, 1, slots, 0, 0, slots)
    for _ in range(count):
        op, left, rhs = unpack_from("<HHH", plan, offset)
        if op >= len(lengths):
            raise ValueError("unknown packed opcode")
        offset += 6
        coefficients = np.frombuffer(plan, dtype="<f8", offset=offset, count=lengths[op])
        offset += coefficients.nbytes
        yield op, left, rhs, coefficients, offset


class PackedSchedule:
    def __init__(self, slots, input_towers, *, score_shift=False, value_towers=None, unary=False):
        self.encoder = SimpleNamespace(slot_count=lambda: slots)
        self.slots = slots
        self.towers = [input_towers] * (1 if unary else 3)
        if value_towers is not None:
            self.towers[2] = value_towers
        if score_shift:
            self.towers.append(input_towers - 1)
        self.records = []
        self.reductions = set()

    def level(self, value):
        return self.towers[value] - 1

    def _append(self, op, left, rhs, towers, payload=b""):
        if towers < 2:
            raise ValueError("packed schedule exhausts the refresh entry basis")
        self.records.append(pack("<HHH", op, left, rhs) + payload)
        self.towers.append(towers)
        return len(self.towers) - 1

    def add(self, left, right):
        return self._append(0, left, right, min(self.towers[left], self.towers[right]))

    def first_reduction_add(self, left, right):
        result = self.add(left, right)
        self.reductions.add(result)
        return result

    def multiply(self, left, right):
        return self._append(1, left, right, min(self.towers[left], self.towers[right]) - 1)

    def add_plain(self, value, coefficients):
        if np.ndim(coefficients) == 0:
            return self._append(2, value, 0, self.towers[value], pack("<d", coefficients))
        return self._append(6, value, 0, self.towers[value], self._coefficients(coefficients))

    def multiply_plain(self, value, coefficients):
        if np.ndim(coefficients) == 0:
            coefficients = np.full(self.slots, coefficients)
        return self._append(3, value, 0, self.towers[value] - 1, self._coefficients(coefficients))

    def _coefficients(self, coefficients):
        coefficients = np.asarray(coefficients, dtype="<f8")
        if coefficients.shape != (self.slots,):
            raise ValueError("packed schedule needs one coefficient per slot")
        return coefficients.tobytes()

    def negate(self, value):
        return self._append(4, value, 0, self.towers[value])

    def rotate(self, value, step):
        return self._append(5, value, step, self.towers[value])

    def sum_products(self, pairs, *, rotations):
        products = (self.multiply(left, right) for left, right in pairs)
        return sum_rotated(self, reduce(self.add, products), rotations)

    def _early_reduction_records(self, result):
        inputs = len(self.towers) - len(self.records)
        steps = [unpack_from("<HHH", record) for record in self.records]
        # Anchors are original SSA indices. A reduction follows whichever
        # operand is emitted later. Equal anchors keep original order.
        anchors = list(range(inputs))
        for index, (_, left, rhs) in enumerate(steps, inputs):
            anchor = index
            if index in self.reductions and index != result:
                anchor = max(anchors[left], anchors[rhs])
            anchors.append(anchor)
        order = sorted(range(inputs, len(anchors)), key=anchors.__getitem__)
        mapped = list(range(len(anchors)))
        for new, old in enumerate(order, inputs):
            mapped[old] = new
        for old in order:
            op, left, rhs = steps[old - inputs]
            right = mapped[rhs] if op in (0, 1) else rhs
            yield pack("<HHH", op, mapped[left], right) + self.records[old - inputs][6:]

    def encode(self, result, *, output_towers=2, early_reductions=False):
        if result != len(self.towers) - 1 or self.towers[result] != output_towers:
            raise ValueError("packed schedule did not finish at its scheduled tower count")
        records = self._early_reduction_records(result) if early_reductions else self.records
        return pack("<H", len(self.records)) + b"".join(records)
