"""CKKS reference for encrypted interleaved KV state and attention."""
from __future__ import annotations

from functools import reduce
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ckks_softmax import reciprocal
from .seal_frames import save_frame

PERIOD = 8
ROTATIONS = (1, 2, 4)
DEPTH = 7
LIVE_CIPHERTEXTS = 32
TOKENS = 5


def client_work_bytes():
    from pllm import _native

    metadata = json.loads(_native.ckks_parameters(DEPTH, len(ROTATIONS), True, LIVE_CIPHERTEXTS))
    return metadata["parameters"]["allocation_bytes_estimate"]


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


class ClientInterleavedAttention:
    """Own keys and a provider connection for one response's encrypted KV slice."""

    def __init__(self, spec, binding):
        self._heads = list(spec["query_heads"])
        start = spec["feature_start"]
        self._features = slice(start, start + 2)
        self._binding = binding
        self._owners = None
        self._active = 0

    def _open(self):
        import _sealapi_cpp as seal
        from pllm import _native
        from . import ckks_provider

        layout = json.loads(_native.ckks_interleaved_cache_layout(PERIOD, 2, 2, TOKENS))
        directory = TemporaryDirectory(prefix="pllm-interleaved-ckks-")
        try:
            client, provider = ckks_provider.open_session(
                seal, _native, Path(directory.name), operator="interleaved_cache", width=PERIOD,
                queries=TOKENS, binding=self._binding,
            )
        except BaseException:
            directory.cleanup()
            raise
        self._owners = client, provider, directory, layout

    def reset(self):
        if self._owners is not None:
            client, provider, directory, _ = self._owners
            self._owners = None
            self._active = 0
            client.retire()
            try:
                provider.close()
            finally:
                directory.cleanup()

    def replace_final_row(self, queries, keys, values, output, *, group, position):
        """Append only new KV rows, and replace two features of two final-row heads."""
        key_heads = [head // group for head in self._heads]
        q = queries[0, self._heads, -1, self._features].astype(np.float64)
        k = keys[0, key_heads, :, self._features].transpose(1, 0, 2).astype(np.float64)
        v = values[0, key_heads, :, self._features].transpose(1, 0, 2).astype(np.float64)
        if k.shape != v.shape or not 1 <= k.shape[0] <= TOKENS:
            raise ValueError("interleaved CKKS key/value geometry differs from its bound")
        scores = np.einsum("hf,thf->th", q, k) / sqrt(queries.shape[-1])
        if not np.isfinite(v).all() or not np.all(np.abs(scores) <= 0.25):
            raise ValueError("interleaved CKKS scores must be finite and within [-1/4, 1/4]")
        if self._owners is None:
            if position:
                raise ValueError("interleaved CKKS state is missing its prefill")
            self._open()
        client, provider, _, layout = self._owners
        if position != self._active or k.shape[0] != position + queries.shape[2]:
            raise ValueError("interleaved CKKS cache and semantic position disagree")
        slots = [slot for head in layout["output_slots"] for slot in head]
        repeats = client.encoder.slot_count() // PERIOD
        seal = client.seal

        def pack(row):
            packed = np.zeros(PERIOD, dtype=np.float64)
            packed[slots] = row.ravel()
            return packed.tolist() * repeats

        def encrypt(row):
            plain, cipher = seal.Plaintext(), seal.Ciphertext()
            client.encoder.encode(pack(row), float(2**40), plain)
            client.encryptor.encrypt(plain, cipher)
            return save_frame(cipher, client.directory / "append", provider.capacity)

        for key, value in zip(k[position:], v[position:], strict=True):
            provider.exchange("append", encrypt(key) + encrypt(value), position=self._active)
            self._active += 1
        query = client.request(pack(q * sqrt(2 / queries.shape[-1])), unit_bound=False)
        reply = provider.exchange("evaluate", query)
        if reply.header.get("active") != self._active:
            raise ValueError("interleaved CKKS reply position differs")
        decoded = np.asarray(client.receive(reply.payload, DEPTH), dtype=np.float64)
        weights = (1 + scores / 2)**2 / k.shape[0]
        denominator = weights.sum(axis=0)
        inverse = (1 - (1 - denominator)**4) / denominator
        expected = np.zeros(PERIOD, dtype=np.float64)
        expected[slots] = (np.einsum("th,thf->hf", weights, v) * inverse[:, None]).ravel()
        if (decoded.shape != (PERIOD * repeats,)
                or np.max(np.abs(decoded - np.tile(expected, repeats))) > 1e-5):
            raise ValueError("interleaved CKKS attention exceeded its dense approximation tolerance")
        output[0, self._heads, -1, self._features] = decoded[slots].reshape(2, 2)
