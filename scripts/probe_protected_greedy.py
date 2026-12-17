"""Local exact greedy comparison using real prepared masked stages and Freivalds.

Generated FP32 tensors stay in memory. Logical Client, Preparation and Inference
roles share a process; bytes are actual serialized bodies crossing those logical
links, excluding HTTP, SDK session control and model distribution. No WAN timing.

Run: PYTHONPATH=python uv run --no-sync python -m scripts.probe_protected_greedy
Add --untied for a separate output head. Neither fixture estimates trained acceptance.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from pllm import Model, _native, lower_model
from pllm.profiles import VerifiedMaskedLinearCpu
from pllm.quantization import SymmetricPerRow
from pllm.runtime.client import _client_freivalds_policy
from pllm.runtime.correction_rendezvous import CorrectionRendezvous
from pllm.runtime.greedy_verification_reference import prepared_greedy_demand, verify_protected_greedy
from pllm.runtime.model_binding import compile_runtime_model
from pllm.runtime.models import ModelManifest
from pllm.runtime.preparation_protocol import (
    CorrectionPush, PreparationAck, PreparationRequest, SessionAuthorization,
    freivalds_binding, freivalds_material_id,
)
from pllm.runtime.quantization import signed_qmax
from pllm.runtime.semantic_tensors import required_checkpoint_tensors
from pllm.runtime.stage_protocol import (
    MaskedStageRequest, MaskedStageResponse, PreparedStageBatchRequest, PreparedStageBatchResponse,
)
from pllm.runtime.transformer_client import ClientBundle, PreparedInventory, PreparedRemoteLinear, PreparedStageRows
from pllm.runtime.transformer_engine import MaskedTransformerEngine
from pllm.verification import FreivaldsVerify

if __package__:
    from .probe_batched_greedy import ngram
else:
    from probe_batched_greedy import ngram


class MemoryWeights:
    """Read adapter for generated arrays; no safetensors or existing source reads."""

    def __init__(self, shapes):
        rng = np.random.default_rng(941)
        # Unit QKV biases swamp the random embeddings and collapse every prompt
        # to the same repeated token. Only normalization scales should start at one.
        self.weights = {
            key: (rng.standard_normal(shape, dtype=np.float32) * np.float32(0.08)
                  if len(shape) == 2 else np.full(shape, 0 if key.endswith(".bias") else 1, dtype=np.float32))
            for key, shape in sorted(shapes.items())
        }
        self.keys = self.weights.keys()

    def resolve(self, key):
        if key not in self.weights:
            raise KeyError(key)
        return key

    def tensor_shape(self, key):
        return self.weights[key].shape

    def tensor_dtype(self, key):
        self.resolve(key)
        return "F32"

    def get(self, key, *, dtype):
        return self.weights[key].astype(dtype, copy=False)

    def get_optional(self, keys, *, dtype):
        return next((self.get(key, dtype=dtype) for key in keys if key in self.weights), None)

    def iter_slices(self, key, selections, *, dtype):
        for selection in selections:
            yield self.get(key, dtype=dtype)[selection]

    def drop(self, *_):
        pass


def synthetic_target(directory, *, tied_embeddings=True):
    model_id = "protected-greedy-synthetic"
    config = {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": 258, "max_position_embeddings": 512, "hidden_act": "silu",
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "attention_bias": False,
        "tie_word_embeddings": tied_embeddings, "bos_token_id": 0, "eos_token_id": 1,
        "pllm_test_tokenizer": "byte",
    }
    (directory / "config.json").write_text(json.dumps(config))
    plan = lower_model(config, batch=1, max_input_tokens=64, max_new_tokens=32)
    store = MemoryWeights(required_checkpoint_tensors(plan))
    manifest = ModelManifest(
        model_id, "qwen2", "huggingface", str(directory), 258, 32, 64, 2, 4, 2, 8, 512,
        tied_embeddings=tied_embeddings,
    )
    verification = FreivaldsVerify(target_failure_bits=40)
    pipeline = VerifiedMaskedLinearCpu(
        Model(model_id), verification=verification,
        quantization=SymmetricPerRow(causal_reduction="prefix_f32"),
    )
    engine = MaskedTransformerEngine(
        threads=1, weight_bits=8, activation_bits=8,
        verification_component=verification.descriptor.component, verification_target_failure_bits=40,
    )
    with patch("pllm.runtime.transformer_engine.SafeTensorStore", return_value=store):
        asyncio.run(engine.load(manifest))
    bundle = ClientBundle.unpack(engine.client_bundle(model_id))
    return engine, compile_runtime_model(plan, bundle, composition=pipeline), plan.continuation_schedule(pipeline)


class PreparedRoles:
    """Exercise protocol bodies, native arithmetic, one-use correction and verifier owners."""

    def __init__(self, engine, compiled, demand):
        self.engine, self.bundle, self.demand = engine, compiled._bundle, demand
        self.session = secrets.token_hex(16)
        self.bytes = Counter()
        self.messages = Counter()
        self.batches = []
        self.fault = None
        self.active = False
        self.inventory = None
        self.ledger = CorrectionRendezvous(timeout=30, capacity=sum(demand.values()), max_bytes=8 << 20)

    def send(self, link, payload):
        self.bytes[link] += len(payload)
        self.messages[link] += 1
        return payload

    def __enter__(self):
        stages = {}
        try:
            return self.prepare(stages)
        except BaseException:
            self.ledger.terminal(self.session)
            for stage in stages.values():
                stage.cancel()
            raise

    def prepare(self, stages):
        if self.active or self.inventory is not None:
            raise ValueError("Preparation cannot revisit a response inventory")
        model = self.bundle.model_id
        body = self.bundle.privacy["body_fingerprint"]
        capacity = max(self.demand.values())
        expected = self.engine.seeded_session_authorization(model, self.session, sum(self.demand.values()),
            rows=capacity, stage_rows=tuple(self.demand[sid] for sid in self.engine.seeded_stage_ids(model)))
        self.engine.validate_seeded_session_authorization(expected)
        self.ledger.register_session(expected)
        payload = expected.pack()
        authorization = SessionAuthorization.unpack(self.send("client_to_preparation", payload))
        self.ledger.authorize_session(
            SessionAuthorization.unpack(self.send("preparation_to_inference", payload)), len(payload))
        policy = _client_freivalds_policy(authorization, [self.bundle.stages[key] for key in self.demand])
        for sid, count in self.demand.items():
            stage = self.bundle.stages[sid]
            ring = stage.seeded_profile
            request = PreparationRequest(
                secrets.token_hex(16), self.session, model, body, sid, stage.weight_digest,
                count, stage.in_features, stage.out_features, stage.weight_bits, stage.activation_bits,
                ring.signed_output_bound, ring.ring, ring.modulus, ring.wire_bits, secrets.token_bytes(32),
            )
            request = PreparationRequest.unpack(
                self.send("client_to_preparation", request.pack()), context=request.context)
            push = asyncio.run(self.engine.prepare_seeded_stage(request))
            packed = self.send("preparation_to_inference", push.pack())
            push = CorrectionPush.unpack(packed)
            self.engine.validate_seeded_correction(push)
            self.ledger.preload_bulk(push, len(packed))
            receipt = PreparationAck(push.attempt_id, sid, len(packed), 0, 0)
            PreparationAck.unpack(self.send("inference_to_preparation", receipt.pack()))
            material = self.engine.prepare_freivalds(authorization, request, policy)
            ack = PreparationAck(
                request.attempt_id, sid, len(packed), push.server_ns, 0,
                verification_component=authorization.verification_component,
                verification_checks=material.checks, verification_max_row_l1=material.max_row_l1,
                verification_material_id=material.material_id, verification_tag=material.authentication_tag(request.seed),
                verification_payload=material.payload(),
            )
            ack = PreparationAck.unpack(self.send("preparation_to_client", ack.pack()))
            binding = freivalds_binding(authorization, request)
            verifier = _native.import_freivalds(
                ack.verification_payload, ack.verification_tag, request.seed, count,
                request.in_features, request.out_features, binding, freivalds_material_id(authorization, request),
                signed_qmax(request.activation_bits), request.signed_output_bound, ack.verification_max_row_l1, policy,
            )
            stages[sid] = PreparedStageRows(request, verification=verifier, verification_binding=binding)
        self.inventory = PreparedInventory(self.session, capacity, stages, demand=True)
        self.remote = PreparedRemoteLinear(
            model, body, self.bundle.stages, self.inventory.reserve(capacity), self.exchange,
            verification_component=authorization.verification_component, request_encoding="compact",
        )
        self.active = True
        return self

    def exchange(self, sid, payloads):
        if not self.active or len(payloads) != 1:
            raise ValueError("prepared probe requires one compact frame per stage")
        batch = PreparedStageBatchRequest.unpack(self.send("client_to_inference", payloads[0]))
        model = self.bundle.model_id
        stage = self.bundle.stages[sid]
        ring = stage.seeded_profile
        self.batches.append((sid, len(batch.correlation_ids)))
        internal = MaskedStageRequest(
            model=model, stage_id=sid, correlation_id=batch.batch_id, masked_input=batch.masked_input,
            activation_scales=np.ones(1, np.float32), modulus=ring.modulus, wire_bits=batch.wire_bits,
            ring=ring.ring, body_fingerprint=self.bundle.privacy["body_fingerprint"],
            weight_digest=stage.weight_digest, weight_bits=stage.weight_bits, activation_bits=stage.activation_bits,
            session_id=self.session, out_features=stage.out_features, signed_output_bound=ring.signed_output_bound,
        )
        corrections = self.ledger.consume_preloaded_batch(internal, batch.correlation_ids)
        if self.fault == "replay":
            self.ledger.consume_preloaded_batch(internal, batch.correlation_ids)
        spec = self.engine.models[model].stages[sid].spec
        answer, = asyncio.run(self.engine.execute_stage(model, spec, [internal.pack()]))
        answer = MaskedStageResponse.unpack(answer)
        masked = (answer.masked_output.astype(np.int64) + np.concatenate(
            [item.correction for item in corrections])) % ring.modulus
        if self.fault == "corrupt":
            masked[-1, 0] = (masked[-1, 0] + 1) % ring.modulus
        reply = PreparedStageBatchResponse(batch.batch_id, masked.astype(np.uint32), ring.wire_bits, answer.server_ns)
        return [self.send("inference_to_client", reply.pack())]

    def __exit__(self, *_):
        self.active = False
        try:
            self.remote.inventory.close()
        finally:
            try:
                self.inventory.cancel()
            finally:
                self.ledger.terminal(self.session)


def run_case(engine, compiled, contract, prompt, outputs, width, propose=None):
    demand = prepared_greedy_demand(compiled, len(prompt), outputs=outputs, width=width)
    start = time.perf_counter()
    with PreparedRoles(engine, compiled, demand) as roles:
        prepared = time.perf_counter()
        result = verify_protected_greedy(compiled, contract, roles.remote, prompt, propose,
                                         backend="prepared", outputs=outputs, width=width)
        online = time.perf_counter()
    ledger, client = roles.ledger.stats(), roles.inventory.status()
    if (ledger["entries"] or ledger["sessions"] or client["reserved"]
            or client["stage_rows_claimed"] != ledger["consumed"]
            or client["stage_rows_burned"] + ledger["consumed"] != sum(demand.values())
            or ledger["consumed"] != sum(rows for _, rows in roles.batches)
            or roles.remote.verified_calls != len(roles.batches)):
        raise AssertionError("prepared correction, verification or retirement accounting differs")
    return {
        **result, "width": width, "issued_stage_rows": sum(demand.values()),
        "consumed_stage_rows": ledger["consumed"], "burned_unused_stage_rows": client["stage_rows_burned"],
        "verified_stage_calls": roles.remote.verified_calls,
        "head_rows": 1 + result["target_decode_rows"],
        "protocol_messages_by_link": dict(roles.messages), "protocol_body_bytes_by_link": dict(roles.bytes),
        "total_protocol_messages": sum(roles.messages.values()),
        "total_protocol_body_bytes": sum(roles.bytes.values()),
        "online_stage_calls": len(roles.batches),
        "online_body_bytes": roles.bytes["client_to_inference"] + roles.bytes["inference_to_client"],
        "local_preparation_seconds": prepared - start, "local_online_seconds": online - prepared,
        "local_total_seconds": time.perf_counter() - start,
    }


def run(directory, outputs, width, *, tied_embeddings=True):
    engine, compiled, contract = synthetic_target(directory, tied_embeddings=tied_embeddings)
    prompt = [11, 102, 54, 9, 200]
    serial = run_case(engine, compiled, contract, prompt, outputs, 0)

    def oracle(history, cap):
        offset = len(history) - len(prompt)
        return serial["tokens"][offset:offset + cap]

    def wrong(history, cap):
        proposed = oracle(history, cap)
        proposed[0] = (proposed[0] + 1) % compiled._bundle.cfg["vocab_size"]
        return proposed

    records = {"serial": serial}
    for name, draft in (("ngram", ngram), ("oracle_control", oracle), ("wrong_control", wrong)):
        candidate = run_case(engine, compiled, contract, prompt, outputs, width, draft)
        for key in ("tokens", "logits_digest", "kv_digest", "retained_position"):
            if candidate[key] != serial[key]:
                raise AssertionError(f"{name} changed canonical {key}")
        if candidate["target_decode_rows"] != outputs - 1 + candidate["rejected_target_rows"]:
            raise AssertionError("rejected decode work was not charged")
        records[name] = candidate
    return {
        "scope": __doc__, "output_tokens": outputs, "prompt_rows": len(prompt),
        "tied_embeddings": tied_embeddings,
        "gkm": "unsupported: native decode descriptors are one row and final acceptance gates publication",
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=int, default=8, choices=range(2, 33))
    parser.add_argument("--width", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--untied", action="store_true",
                        help="Use a separate output head to test less repetitive synthetic sequences.")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp), args.outputs, args.width, tied_embeddings=not args.untied),
                         indent=2, sort_keys=True))
