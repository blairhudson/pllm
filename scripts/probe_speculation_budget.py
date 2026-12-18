"""Local prepared speculative decoding under a public full-remote serial budget.

Run: PYTHONPATH=python uv run --no-sync python -m scripts.probe_speculation_budget
No trained artifacts, SDK transport, physical wire bytes or WAN timings.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from pllm import Model, lower_model
from pllm.profiles import VerifiedMaskedLinearCpu
from pllm.quantization import SymmetricPerRow
from pllm.roles import ClientLinearRoles
from pllm.runtime.client import _client_freivalds_policy
from pllm.runtime.greedy_verification_reference import prepared_greedy_demand, verify_protected_greedy
from pllm.runtime.model_binding import compile_runtime_model
from pllm.runtime.models import ModelManifest
from pllm.runtime.preparation_protocol import CorrectionPush, PreparationAck, PreparationRequest
from pllm.runtime.protocol import ProtocolEnvelope, pack_envelope, unpack_envelope
from pllm.runtime.semantic_tensors import required_checkpoint_tensors
from pllm.runtime.stage_protocol import PreparedStageBatchRequest, PreparedStageBatchResponse
from pllm.runtime.transformer_client import ClientBundle
from pllm.runtime.transformer_engine import MaskedTransformerEngine
from pllm.verification import FreivaldsVerify

from .probe_protected_greedy import MemoryWeights, PreparedRoles, ngram


PLACEMENT = ((0, "mlp_gate_up"), (1, "mlp_gate_up"))
PROMPT = (11, 102, 54, 9, 200)
WIRE_ID = "0" * 32  # Sizing only. Actual roles generate fresh secret seeds and identifiers.
UINT64_MAX = (1 << 64) - 1
PARITY_FIELDS = ("tokens", "logits_digest", "kv_digest", "retained_position")


def generated_target(directory, *, tied_embeddings, placement=()):
    directory.mkdir(parents=True, exist_ok=True)
    model = "speculation-budget-generated"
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
    verification = FreivaldsVerify(target_failure_bits=40)
    profile = VerifiedMaskedLinearCpu(
        Model(model), verification=verification, quantization=SymmetricPerRow(causal_reduction="prefix_f32"),
        placement=ClientLinearRoles(layer_roles=placement) if placement else None,
    )
    engine = MaskedTransformerEngine(
        threads=1, weight_bits=8, activation_bits=8, client_linear_layer_roles=placement,
        verification_component=verification.descriptor.component, verification_target_failure_bits=40,
    )
    manifest = ModelManifest(
        model, "qwen2", "huggingface", str(directory), 258, 32, 64, 2, 4, 2, 8, 512,
        tied_embeddings=tied_embeddings,
    )
    with patch("pllm.runtime.transformer_engine.SafeTensorStore", return_value=store):
        asyncio.run(engine.load(manifest))
    bundle_body = engine.client_bundle(model)
    bundle = ClientBundle.unpack(bundle_body)
    compiled = compile_runtime_model(plan, bundle, composition=profile)
    return engine, compiled, plan.continuation_schedule(profile), len(bundle_body)


@dataclass(frozen=True)
class Quote:
    stage_rows: dict[str, int]
    bytes_by_link: dict[str, int]
    draft_tokens: int

    @property
    def body_bytes(self):
        return sum(self.bytes_by_link.values())

    @property
    def rows(self):
        return sum(self.stage_rows.values())

    def report(self):
        return {**asdict(self), "all_link_body_bytes": self.body_bytes, "issued_rows": self.rows}


@dataclass(frozen=True)
class Budget:
    body_bytes: int
    rows: int

    def fits(self, quote):
        return quote.body_bytes <= self.body_bytes and quote.rows <= self.rows


class BudgetExceeded(ValueError):
    """Public admission or on-path body bound exceeded."""


def online_frame(session, model, sid, sequence, payload, key=None):
    kind = "masked.transformer.stage" if sid is not None else "masked.transformer.stage.result"
    metadata = {"stage_id": sid} if sid is not None else {}
    fields = dict(request_id=f"{session}:{sequence}", session_id=session, model=model,
                  kind=kind, sequence=sequence, payload=payload, metadata=metadata)
    envelope = (ProtocolEnvelope(**fields, nonce=bytes(16), created_at=0.0, mac=bytes(32)) if key is None
                else ProtocolEnvelope.create(**fields, key=key))
    return pack_envelope(envelope)


def quote(target, prompt_rows, outputs, width, *, upper=True):
    """Size real protocol frames from public shapes, without preparation or draft execution."""
    if not upper and width:
        raise ValueError("lower bound only defined for serial")
    engine, compiled, contract, bundle_size = target
    demand = prepared_greedy_demand(compiled, prompt_rows, outputs=outputs, width=width)
    if outputs > 1:
        contract.admit(prompt_rows, outputs - 1)
    bundle = compiled._bundle
    ids = engine.seeded_stage_ids(bundle.model_id)
    batches = [prompt_rows] + [1 + min(width, left - 1) for left in range(outputs - 1, 0, -1)]
    if set(ids) != set(demand) or any(rows != sum(batches) for rows in demand.values()):
        raise ValueError("probe requires exactly one prepared call per remote stage per block")

    # A mismatch can advance by one output; every other outcome skips some of
    # those remaining-length states. All represented frame sizes are monotone in
    # block size. The all-mismatch route therefore prices every execution path.
    auth = engine.seeded_session_authorization(
        bundle.model_id, WIRE_ID, sum(demand.values()), rows=max(demand.values()),
        stage_rows=tuple(demand[sid] for sid in ids),
    )
    engine.validate_seeded_session_authorization(auth)
    policy = _client_freivalds_policy(auth, [bundle.stages[sid] for sid in ids])
    ns = UINT64_MAX if upper else 0
    sequence = len(ids) * len(batches) - 1 if upper else 0
    result = Counter(inference_to_client_bundle=bundle_size, client_to_preparation=len(auth.pack()),
                     preparation_to_inference=len(auth.pack()))
    for sid in ids:
        stage = bundle.stages[sid]
        ring = stage.seeded_profile
        if engine.prepared_output_widths(bundle.model_id, sid) is not None:
            raise ValueError("probe quotes compact raw-residue replies only")
        rows = demand[sid]
        context = (
            WIRE_ID, WIRE_ID, bundle.model_id, auth.body_fingerprint, sid, stage.weight_digest,
            rows, stage.in_features, stage.out_features, stage.weight_bits, stage.activation_bits,
            ring.signed_output_bound, ring.ring, ring.modulus, ring.wire_bits,
        )
        result["client_to_preparation"] += len(PreparationRequest(*context, bytes(32)).pack())
        correction = CorrectionPush(*context, np.zeros((rows, stage.out_features), np.uint32), ns)
        correction_bytes = len(correction.pack())
        result["preparation_to_inference"] += correction_bytes
        result["inference_to_preparation"] += len(PreparationAck(WIRE_ID, sid, correction_bytes, 0, 0).pack())
        # Freivalds projection payload has rows * checks * in_features u32s.
        row_l1 = UINT64_MAX if upper else 1
        result["preparation_to_client"] += len(PreparationAck(
            WIRE_ID, sid, correction_bytes, ns, 0, auth.verification_component, policy.checks,
            row_l1, bytes(32), bytes(16), bytes(4 * rows * policy.checks * stage.in_features),
        ).pack())
        for size in batches:
            tickets = tuple(f"{index:032x}" for index in range(size))
            upload = PreparedStageBatchRequest(
                WIRE_ID, tickets, np.zeros((size, stage.in_features), np.uint32), ring.wire_bits,
            ).pack()
            download = PreparedStageBatchResponse(
                WIRE_ID, np.zeros((size, stage.out_features), np.uint32), ring.wire_bits, ns,
            ).pack()
            result["client_to_inference"] += len(online_frame(WIRE_ID, bundle.model_id, sid, sequence, upload))
            result["inference_to_client"] += len(online_frame(WIRE_ID, bundle.model_id, None, sequence, download))
    return Quote(demand, dict(result), sum(rows - 1 for rows in batches[1:]))


class MeteredRoles(PreparedRoles):
    def __init__(self, target, admitted):
        super().__init__(*target[:2], admitted.stage_rows)
        self.bounds = admitted.bytes_by_link
        # Actual serialized public bundle body, staged before the private request.
        self.bytes["inference_to_client_bundle"] = target[3]
        self.messages["inference_to_client_bundle"] = 1
        self.exchange_seconds = []
        self.key = secrets.token_bytes(32)
        self.stage = None

    def send(self, link, payload):
        online = link in {"client_to_inference", "inference_to_client"}
        if online:
            sid = self.stage if link == "client_to_inference" else None
            payload = online_frame(self.session, self.bundle.model_id, sid, self.messages[link], payload, self.key)
        if self.bytes[link] + len(payload) > self.bounds[link]:
            raise BudgetExceeded(f"outgoing {link} body exceeds admitted bound")
        received = super().send(link, payload)
        if online:
            envelope = unpack_envelope(received)
            envelope.verify(self.key)
            return envelope.payload
        return received

    def exchange(self, sid, payloads):
        before = time.perf_counter()
        self.stage = sid
        try:
            return super().exchange(sid, payloads)
        finally:
            self.exchange_seconds.append(time.perf_counter() - before)


def retired_rows(roles, expected):
    provider, client = roles.ledger.stats(), roles.inventory.status()
    if (provider["entries"] or provider["sessions"] or client["reserved"]
            or not roles.remote.inventory.retired
            or client["stage_rows_claimed"] != provider["consumed"]
            or client["stage_rows_burned"] + provider["consumed"] != expected
            or provider["consumed"] != sum(rows for _, rows in roles.batches)):
        raise AssertionError("provider and client inventory retirement do not conserve rows")
    return {"consumed_stage_rows": provider["consumed"], "burned_unused_stage_rows": client["stage_rows_burned"]}


def run_case(target, prompt, outputs, width, draft=None, *, budget=None):
    admitted = quote(target, len(prompt), outputs, width)
    if budget is not None and not budget.fits(admitted):
        raise BudgetExceeded(f"needs {admitted.body_bytes} body bytes and {admitted.rows} stage rows")
    if width and outputs > 2 and not callable(draft):
        raise ValueError("speculation requires a local draft")
    _, compiled, contract, bundle_size = target
    draft_cpu = 0.0

    def propose(history, cap):
        nonlocal draft_cpu
        start = time.process_time()
        try:
            return draft(history, cap)
        finally:
            draft_cpu += time.process_time() - start

    start = time.perf_counter()
    with MeteredRoles(target, admitted) as roles:
        prepared = time.perf_counter()
        result = verify_protected_greedy(
            compiled, contract, roles.remote, prompt, propose if draft is not None else None,
            backend="prepared", outputs=outputs, width=width,
        )
        online = time.perf_counter()
    retired = time.perf_counter()
    retirement = retired_rows(roles, admitted.rows)
    total = sum(roles.bytes.values())
    if (roles.remote.verified_calls != len(roles.batches)
            or result["target_decode_rows"] != outputs - 1 + result["rejected_target_rows"]
            or result["draft_offered"] > admitted.draft_tokens):
        raise AssertionError("unverified or uncharged decode work")
    stage_count = len(admitted.stage_rows)
    blocks = [roles.batches[index:index + stage_count] for index in range(0, len(roles.batches), stage_count)]
    if (len(blocks) != result["target_batches"] + 1
            or any({sid for sid, _ in block} != set(admitted.stage_rows)
                   or len({rows for _, rows in block}) != 1 for block in blocks)):
        raise AssertionError("observed stage schedule differs from public quote")
    return {
        **result, **retirement, "width": width, "quote": admitted.report(),
        "draft_cpu_seconds": draft_cpu, "draft_transfer_bytes": 0,
        "issued_stage_rows": admitted.rows, "online_stage_calls": len(roles.batches),
        "verified_stage_calls": roles.remote.verified_calls, "head_rows": 1 + result["target_decode_rows"],
        "protocol_messages_by_link": dict(roles.messages), "protocol_body_bytes_by_link": dict(roles.bytes),
        "cold_all_link_body_bytes": total, "staged_all_link_body_bytes": total - bundle_size,
        "client_facing_body_bytes": sum(count for link, count in roles.bytes.items() if "client" in link),
        "visible_block_rows": [block[0][1] for block in blocks],
        "local_preparation_seconds": prepared - start, "local_online_seconds": online - prepared,
        "local_retirement_seconds": retired - online, "local_total_seconds": retired - start,
        "local_stage_exchange_seconds": {
            "p50": float(np.quantile(roles.exchange_seconds, 0.5)),
            "p95": float(np.quantile(roles.exchange_seconds, 0.95)),
            "max": max(roles.exchange_seconds),
        },
    }


def run_late_fault(target, prompt, outputs, width, budget):
    """Corrupt the last remote reply of decode block two, after one committed block."""
    admitted = quote(target, len(prompt), outputs, width)
    if not budget.fits(admitted):
        raise BudgetExceeded("late-fault control exceeds budget")
    _, compiled, contract, _ = target
    runtime_factory = type(compiled).runtime
    runtimes = []

    def capture(owner, remote):
        runtime = runtime_factory(owner, remote)
        runtimes.append(runtime)
        return runtime

    with MeteredRoles(target, admitted) as roles:
        underlying = roles.remote.inference
        inject_call = 3 * len(admitted.stage_rows)
        committed = []

        def corrupt_late(sid, payloads):
            if len(roles.batches) + 1 == inject_call:
                committed.append(runtimes[0].position)
                roles.fault = "corrupt"
            return underlying(sid, payloads)

        def verify():
            return verify_protected_greedy(
                compiled, contract, roles.remote, prompt, ngram,
                backend="prepared", outputs=outputs, width=width,
            )

        with patch.object(type(compiled), "runtime", capture), patch.object(roles.remote, "inference", corrupt_late):
            try:
                verify()
            except (ValueError, RuntimeError) as error:
                if "Freivalds verification failed" not in str(error):
                    raise
            else:
                raise AssertionError("faulty output was published")
            if (len(runtimes) != 1 or len(committed) != 1 or committed[0] <= len(prompt)
                    or len(roles.batches) != inject_call or roles.remote.verified_calls != inject_call - 1):
                raise AssertionError("fault failed to exercise the late verification barrier")
            runtime = runtimes[0]
            if (runtime.position or runtime._snapshot_basis is not None
                    or any(cache.key is not None or cache.value is not None for cache in runtime.caches)):
                raise AssertionError("fault left response state behind")
            try:
                verify()
            except ValueError as error:
                if "fresh verified demand lease" not in str(error):
                    raise
            else:
                raise AssertionError("retired lease was accepted again")
            if len(runtimes) != 1 or len(roles.batches) != inject_call:
                raise AssertionError("retired lease attempt performed new execution")
    retirement = retired_rows(roles, admitted.rows)
    if not retirement["burned_unused_stage_rows"]:
        raise AssertionError("late-fault control did not exercise unused inventory burn")
    return {
        **retirement, "output_published": False, "kv_cleared": True, "lease_replay_refused": True,
        "issued_stage_rows": admitted.rows, "position_at_fault": committed[0],
        "online_stage_calls": len(roles.batches), "verified_stage_calls": roles.remote.verified_calls,
        "protocol_messages_by_link": dict(roles.messages), "protocol_body_bytes_by_link": dict(roles.bytes),
        "cold_all_link_body_bytes": sum(roles.bytes.values()),
    }


def budget_for(target, prompt_rows, outputs):
    serial_floor = quote(target, prompt_rows, outputs, 0, upper=False)
    return Budget(serial_floor.body_bytes, serial_floor.rows)


def feasible_region(remote, selective, prompt_rows, outputs):
    budget = budget_for(remote, prompt_rows, outputs)
    same = quote(selective, prompt_rows, outputs, 0)
    serial_budget = Budget(same.body_bytes, same.rows)
    points = []
    for width in range(1 + min(16, max(0, outputs - 2))):
        priced = same if width == 0 else quote(selective, prompt_rows, outputs, width)
        points.append({
            "width": width, "upper_bytes": priced.body_bytes, "issued_rows": priced.rows,
            "fits_full_remote_serial": budget.fits(priced),
            "fits_same_placement_serial": serial_budget.fits(priced),
        })
    return points


def compare(remote, selective, prompt, outputs, draft):
    budget = budget_for(remote, len(prompt), outputs)
    region = feasible_region(remote, selective, len(prompt), outputs)
    widths = [point["width"] for point in region if point["fits_full_remote_serial"]]
    if not widths:
        raise BudgetExceeded("selective serial cannot fit full-remote baseline")
    width = max(widths)
    records = {
        "full_remote_serial": run_case(remote, prompt, outputs, 0),
        "same_placement_serial": run_case(selective, prompt, outputs, 0),
        "budgeted_speculation": run_case(selective, prompt, outputs, width, draft, budget=budget),
    }
    full = records["full_remote_serial"]
    for other in records.values():
        if any(other[key] != full[key] for key in PARITY_FIELDS):
            raise AssertionError("greedy token, exact logit or retained KV differs across arms")
    speculative = records["budgeted_speculation"]
    if not speculative["cold_all_link_body_bytes"] <= budget.body_bytes <= full["cold_all_link_body_bytes"]:
        raise AssertionError("public full-remote byte floor disagrees with actual traces")
    return {
        "prompt_rows": len(prompt), "outputs": outputs, "budget": asdict(budget),
        "feasible_region": region, "executed_width": width, "exact_greedy_parity": True, "records": records,
    }


def run(directory):
    fixtures = {}
    for name, tied in (("untied", False), ("tied", True)):
        fixtures[name] = (
            generated_target(directory / f"{name}-remote", tied_embeddings=tied),
            generated_target(directory / f"{name}-selective", tied_embeddings=tied, placement=PLACEMENT),
        )

    # Controls operate on committed history only. Deliberately weak and mixed
    # sources bound useful behavior without obtaining any serial target answers.
    def advance(history, cap):
        return [(history[-1] + index + 1) % 258 for index in range(cap)]

    def repeat(history, cap):
        return [history[-1]] * cap

    def mixed(history, cap):
        # Public parity of history length; repeat or advance without target queries.
        return (repeat if len(history) % 2 == 0 else advance)(history, cap)

    long_prompt = (list(PROMPT) * 10)[:48]
    short_prompt = list(PROMPT) + [16, 39, 171, 220, 41, 31, 132]
    controls = (
        ("poor_untied", "untied", long_prompt, 8, advance),
        ("history_untied", "untied", long_prompt, 12, ngram),
        ("moderate_tied", "tied", short_prompt, 8, mixed),
        ("high_tied", "tied", long_prompt, 8, repeat),
        ("no_speculation_fits", "untied", list(PROMPT), 8, ngram),
        ("prefill_only_tail", "untied", list(PROMPT), 1, None),
        ("serial_decode_tail", "tied", list(PROMPT), 2, None),
    )
    results = {
        name: compare(*fixtures[model], prompt, outputs, draft)
        for name, model, prompt, outputs, draft in controls
    }
    fractions = [results[name]["records"]["budgeted_speculation"] for name in ("poor_untied", "moderate_tied", "high_tied")]
    poor, moderate, high = (row["draft_accepted"] / row["draft_offered"] for row in fractions)
    if not (poor <= 0.1 and 0.25 <= moderate <= 0.75 and high >= 0.9):
        raise AssertionError(f"acceptance controls did not span poor/moderate/high: {poor}, {moderate}, {high}")
    remote, selective = fixtures["untied"]
    return {
        "scope": "local generated in-memory CPU W8A8, prefix_f32, 40-bit session Freivalds, fixed greedy horizon",
        "placement_layer_roles": PLACEMENT,
        "accounting": (
            "Actual packed probe bodies, including public client bundle, offline correction, verifier and control "
            "messages, online tensors, tickets and signed stage routing envelopes on every block. Quotes use public "
            "frame sizes and bounded encoded "
            "integer lengths. Draft executes locally with measured CPU/wall and no artifact/transfer bytes. "
            "Provider source weights are generated in process; no SDK, HTTP/TLS/TCP, transport padding, or WAN "
            "estimates. Reported local request times run from Preparation through retirement, after bundle staging."
        ),
        "visible_metadata": (
            "Inference sees every stage ID, block size, round count, timing and total attempted rows; with "
            "known prompt and horizon it can derive total rejected rows. Preparation sees fixed shape/placement "
            "demand, not acceptance. Client-only draft token guesses and rollback decisions aren't sent as "
            "clear messages. No traffic-analysis protection or privacy-composition claim."
        ),
        "comparison_budget": (
            "Public lower byte bound and exact issued rows of full-remote serial. Speculation reserves all-miss "
            "rows and all-link upper bytes before anything is issued. Same-placement serial is the no-slack control."
        ),
        "acceptance_fraction": {"poor": poor, "moderate": moderate, "high": high},
        "controls": results,
        "late_fault": run_late_fault(selective, short_prompt, 8, 1, budget_for(remote, len(short_prompt), 8)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("target"))
    args = parser.parse_args()
    with TemporaryDirectory(prefix="speculation-budget-", dir=args.scratch) as temp:
        print(json.dumps(run(Path(temp)), indent=2, sort_keys=True))
