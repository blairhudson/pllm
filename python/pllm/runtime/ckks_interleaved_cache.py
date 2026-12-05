"""CKKS reference for encrypted interleaved KV state and attention."""
from __future__ import annotations

from functools import reduce
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ckks_softmax import reciprocal

PERIOD = 8
ROTATIONS = (1, 2, 4)
DEPTH = 7
LIVE_CIPHERTEXTS = 32
TOKENS = 5


def client_work_bytes():
    from pllm import _native

    metadata = json.loads(_native.ckks_parameters(DEPTH, len(ROTATIONS), True, LIVE_CIPHERTEXTS))
    return metadata["parameters"]["allocation_bytes_estimate"]


class _InterleavedKV:
    """Interpret a native placement plan with public CKKS evaluation material."""

    def __init__(self, arithmetic, layout, *, lanes):
        self.arithmetic = arithmetic
        self.slots = layout["slots"]
        self.outputs = layout["output_slots"]
        self.tokens = layout["tokens"]
        self.lanes = lanes
        self.repeats, remainder = divmod(arithmetic.encoder.slot_count(), self.slots * lanes)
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
            ciphertext = self.arithmetic.rotate(ciphertext, shift * self.lanes)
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
            mask = [bit for bit in operation["source_mask"] for _ in range(self.lanes)]
            masked = a.multiply_plain(inputs[family], mask * self.repeats)
            contribution = self._rotate(masked, operation["rotation"])
            staged[family][index] = (
                a.add(cache[family][index], contribution) if operation["retain_parent"] else contribution
            )
        self._state = active + 1, staged


class InterleavedCKKSCache(_InterleavedKV):
    """Seven-level attention on a small interleaved K/V slice."""

    def __init__(self, arithmetic, layout):
        super().__init__(arithmetic, layout, lanes=1)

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


class InterleavedGQACache(_InterleavedKV):
    """Full-width encrypted score and value reads for one bounded GQA group."""

    SLOTS = 8
    FEATURES = 4
    HEAD_WIDTH = 64
    HEADS = 8
    CHUNKS = HEAD_WIDTH // FEATURES
    LANES = HEADS * CHUNKS
    KEY_TILE = SLOTS // FEATURES
    TOKENS = 9
    DEPTH = 2
    SCORE_REDUCTION = (2 * LANES, 4 * LANES, 1, 2, 4, 8)
    ROTATIONS = (LANES, *SCORE_REDUCTION)
    QUERY_COUNT = 35  # 25 K tiles and 10 V groups over the nine causal prefixes.

    def __init__(self, arithmetic, native):
        layout = json.loads(native.ckks_interleaved_cache_layout(self.SLOTS, 1, self.FEATURES, self.TOKENS))
        super().__init__(arithmetic, layout, lanes=self.LANES)

    def read(self, family, index, x):
        if type(index) is not int or not 0 <= index < self.read_count(family, self.active):
            raise ValueError("invalid CKKS GQA cache read index")
        a = self.arithmetic
        cache = self._state[1][family]
        if family == "key":
            result = a.multiply(x, cache[index])
            for stride in self.SCORE_REDUCTION:
                result = a.add(result, a.rotate(result, stride))
            # Only chunk zero of each head is read: other chunk positions can
            # cross the head boundary during the unmasked reduction.
            return result

        first = index * self.FEATURES
        products = (
            a.multiply(self._rotate(x, self.KEY_TILE * feature), cache[first + feature])
            for feature in range(self.FEATURES)
        )
        result = reduce(a.add, products)
        return a.add(result, self._rotate(result, 1))

    @classmethod
    def read_count(cls, family, active):
        if family == "key":
            return (active + cls.KEY_TILE - 1) // cls.KEY_TILE
        if family == "value":
            return (active + cls.SLOTS - 1) // cls.SLOTS
        raise ValueError("invalid CKKS GQA cache family")


class ClientInterleavedGQA:
    """Client-normalized attention over a process-resident encrypted GQA group."""

    def __init__(self, client, provider):
        self.client, self.provider = client, provider
        self.cache = InterleavedGQACache
        self.repeats = client.encoder.slot_count() // (self.cache.SLOTS * self.cache.LANES)
        self.active = 0
        self.ciphertext_counts = {}
        self.operation_counts = {}

    def _pack(self, vectors, *, replicate_tokens=False):
        c = self.cache
        # Each logical slot holds four-feature chunks of the whole head, with
        # identical K/V lanes shared across the query heads of this GQA group.
        plane = np.zeros((c.SLOTS, c.HEADS, c.CHUNKS), dtype=np.float64)
        plane[::c.KEY_TILE, :len(vectors)] = vectors.reshape(len(vectors), c.CHUNKS, c.FEATURES).transpose(2, 0, 1)
        if replicate_tokens:
            plane[1::c.KEY_TILE] = plane[::c.KEY_TILE]
        return self._slots(plane)

    def _slots(self, plane):
        return plane.ravel().tolist() * self.repeats

    def _read(self, family, index, slots):
        request = self.client.request(slots, unit_bound=False)
        reply = self.provider.exchange("read", request, family=family, index=index)
        if reply.header.get("active") != self.active:
            raise ValueError("interleaved CKKS reply position differs")
        values = self.client.receive(reply.payload, self.cache.DEPTH)
        self.ciphertext_counts = reply.header["ciphertext_counts"]
        self.operation_counts = reply.header["operation_counts"]
        return np.asarray(values).reshape(self.repeats, self.cache.SLOTS, self.cache.HEADS, self.cache.CHUNKS)

    def attention_row(self, query, key, value):
        c = self.cache
        if (query.ndim != 2 or not 1 <= len(query) <= c.HEADS or query.shape[1] != c.HEAD_WIDTH
                or key.shape != (c.HEAD_WIDTH,) or value.shape != key.shape or self.active >= c.TOKENS
                or not all(np.isfinite(row).all() for row in (query, key, value))):
            raise ValueError("invalid CKKS GQA attention row")
        heads = len(query)
        frames = [
            self.client.encrypt_frame(self._pack(np.broadcast_to(row, query.shape)))
            for row in (key, value)
        ]
        self.provider.exchange("append", b"".join(frames), position=self.active)
        self.active += 1
        scaled_query = self._pack(query / sqrt(c.HEAD_WIDTH), replicate_tokens=True)
        scores = np.concatenate([
            self._read("key", index, scaled_query)[:, :c.KEY_TILE, :heads, 0]
            for index in range(c.read_count("key", self.active))
        ], axis=1)[:, :self.active]
        exponent = np.exp(scores[0] - scores[0].max(axis=0))
        weights = exponent / exponent.sum(axis=0)

        result = np.zeros((self.repeats, c.FEATURES, heads, c.CHUNKS))
        for index in range(c.read_count("value", self.active)):
            group = weights[index * c.SLOTS:(index + 1) * c.SLOTS]
            plane = np.zeros((c.SLOTS, c.HEADS, c.CHUNKS), dtype=np.float64)
            plane[:len(group), :heads, :] = group[:, :, None]
            result += self._read("value", index, self._slots(plane))[:, ::c.KEY_TILE, :heads]
        return result.transpose(0, 2, 3, 1).reshape(self.repeats, heads, c.HEAD_WIDTH), scores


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

        def pack(row):
            packed = np.zeros(PERIOD, dtype=np.float64)
            packed[slots] = row.ravel()
            return packed.tolist() * repeats

        for key, value in zip(k[position:], v[position:], strict=True):
            provider.exchange(
                "append", client.encrypt_frame(pack(key)) + client.encrypt_frame(pack(value)), position=self._active,
            )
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
