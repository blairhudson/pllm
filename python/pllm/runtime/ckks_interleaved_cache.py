"""Local CKKS reference for encrypted interleaved KV state and attention."""
from __future__ import annotations

from functools import reduce
from math import sqrt

from .ckks_softmax import reciprocal


class InterleavedCKKSCache:
    """Interpret a native placement plan with public CKKS evaluation material.

    Logical slots tile the physical CKKS slots. The query and each incoming K/V
    vector use the plan's output slots; the other input slots may contain junk.
    This serial reference requires a seven-product-depth schedule with
    power-of-two rotation keys below the logical period. Callers own context,
    geometry and resource admission.
    """

    def __init__(self, arithmetic, layout):
        self.arithmetic = arithmetic
        self.slots = layout["slots"]
        self.outputs = layout["output_slots"]
        self.tokens = layout["tokens"]
        self.repeats, remainder = divmod(arithmetic.encoder.slot_count(), self.slots)
        if remainder or not self.repeats:
            raise ValueError("CKKS slot count must be a multiple of the logical cache period")
        self._state = 0, {"key": {}, "value": {}}

    @property
    def active(self):
        return self._state[0]

    @property
    def ciphertext_counts(self):
        return {family: len(ciphertexts) for family, ciphertexts in self._state[1].items()}

    def _rotate(self, ciphertext, steps):
        steps %= self.slots
        while steps:
            shift = 1 << (steps.bit_length() - 1)
            ciphertext = self.arithmetic.rotate(ciphertext, shift)
            steps -= shift
        return ciphertext

    def append(self, key, value):
        """Stage both families against immutable parents, then commit together."""
        active, cache = self._state
        if active == len(self.tokens):
            raise ValueError("encrypted interleaved cache is full")
        a = self.arithmetic
        inputs = {"key": key, "value": value}
        staged = {family: ciphertexts.copy() for family, ciphertexts in cache.items()}
        for operation in self.tokens[active]["append"]:
            family, index = operation["family"], operation["ciphertext"]
            # A cyclic rotation maps the source mask exactly to the destination
            # mask. Omit the redundant second plaintext multiplication.
            masked = a.multiply_plain(inputs[family], operation["source_mask"] * self.repeats)
            contribution = self._rotate(masked, operation["rotation"])
            staged[family][index] = (
                a.add(cache[family][index], contribution) if operation["retain_parent"] else contribution
            )
        self._state = active + 1, staged

    def _scalar(self, ciphertext, slot, factor=1.0):
        mask = [factor] + [0.0] * (self.slots - 1)
        return self.arithmetic.multiply_plain(self._rotate(ciphertext, slot), mask * self.repeats)

    def _read(self, cache, token, family, head, feature):
        index, slot = token[family][head][feature]
        return self._scalar(cache[family][index], slot)

    def attention(self, query):
        """Return encrypted attention, merging all live tiles before normalization.

        Use a bounded softmax approximation: (1 + scaled_dot/2)^2 per token
        and two Goldschmidt iterations on the encrypted mean. The caller
        supplies small scores so the denominator stays near one.
        """
        active, cache = self._state
        if not active:
            raise ValueError("attention requires a nonempty encrypted cache")
        a = self.arithmetic
        tokens = self.tokens[:active]
        base = 1 / sqrt(active)
        constant = ([base] + [0.0] * (self.slots - 1)) * self.repeats
        output = []
        for head, slots in enumerate(self.outputs):
            queries = [self._scalar(query, slot, base / (2 * sqrt(len(slots)))) for slot in slots]
            weights = []
            for token in tokens:
                score = reduce(a.add, (a.multiply(q, self._read(cache, token, "key", head, f))
                                       for f, q in enumerate(queries)))
                shifted = a.add_plain(score, constant)
                weights.append(a.multiply(shifted, shifted))
            inverse = reciprocal(a, reduce(a.add, weights), 2)
            for feature, slot in enumerate(slots):
                weighted = reduce(a.add, (a.multiply(weight, self._read(cache, token, "value", head, feature))
                                          for weight, token in zip(weights, tokens, strict=True)))
                output.append(self._rotate(a.multiply(weighted, inverse), -slot))
        return reduce(a.add, output)
