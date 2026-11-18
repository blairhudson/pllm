"""Isolated worker for the bounded, two-online-offset Experiment.

Each worker verifies the
compiled semantic decoder and its local weight commitments before accepting
one-use additive input shares over an authenticated HTTP session.
"""

from __future__ import annotations

import asyncio
import json
import hashlib
import os
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from pllm.modeling import lower_model
from pllm.roles import two_online_reference_graph
from pllm.runtime.semantic_source import semantic_source_config
from pllm.runtime.stage_protocol import MaskedStageRequest, ProtocolError
from pllm.runtime.transformer_engine import MaskedTransformerEngine, TransformerEngineError
from .masked_wire import WorkerRegions

_SESSION_SCHEMA = "pllm.offset_worker_session.v1"
_MAX_BODY_BYTES = 16 * 1024 * 1024 + 8_192
_MAX_SESSIONS = 8
_SESSION_IDLE_SECONDS = 90.0
_MAX_TOTAL_CALLS = 8_192
_MAX_OUTPUT_TOKENS = 32
_MAX_TENSOR_ELEMENTS = 4_000_000


@dataclass(slots=True)
class _WorkerSession:
    id: str
    plan_digest: str
    max_input_tokens: int
    max_new_tokens: int
    last_active: float
    used_correlations: set[str] = field(default_factory=set)
    calls_by_stage: dict[str, int] = field(default_factory=dict)
    rows_by_stage: dict[str, int] = field(default_factory=dict)
    terminal: bool = False
    nonlinear: WorkerRegions | None = None
    active_operations: int = 0
    disposition: str | None = None
    finish_outcomes: list[Any] = field(default_factory=list, repr=False)
    ready: bool = False

    def burn(self) -> None:
        """Close admission only; active request owns native execution."""
        self.terminal = True

    @property
    def retired(self) -> bool:
        return (self.terminal and not self.active_operations
                and (self.nonlinear is None or self.nonlinear.retired))

    def retire(self):
        from .planned_client import _WorkerOutcome, _capture_worker

        if self.active_operations:
            return _WorkerOutcome(error=ValueError("offset worker retirement is pending"))
        outcome = (_WorkerOutcome() if self.nonlinear is None or self.nonlinear.retired else
                   _capture_worker(self.nonlinear.cancel))
        self.finish_outcomes.append(outcome)
        return outcome


def _reject(message: str, *, status: int = 409) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": {"message": message}})


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate session field")
        value[key] = item
    return value


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maximum if sys.platform == "darwin" else maximum * 1024)


async def _limited_body(request: Request, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise _reject("offset worker request exceeds the body limit", status=413)
        chunks.append(chunk)
    return b"".join(chunks)


def create_offset_worker_app(
    engine: MaskedTransformerEngine, *, model_id: str, role_id: str, api_key: str,
    composition: Any | None = None,
) -> FastAPI:
    """Bind one loaded public-weight worker to a fixed role and key."""
    if (
        type(engine) is not MaskedTransformerEngine
        or role_id not in {"worker_a", "worker_b"}
        or type(api_key) is not str or len(api_key) < 16
    ):
        raise ValueError("invalid bounded offset worker configuration")
    model = engine._model(model_id)
    metadata = model.manifest.metadata
    if (
        metadata.get("privacy_mode") != "public"
        or metadata.get("decoder_execution") != "semantic_schedule_v1"
        or any(type(metadata.get(key)) is not str for key in (
            "body_fingerprint", "seeded_stage_commitment", "runtime_config_digest",
        ))
    ):
        raise ValueError("offset workers require a compiled public decoder body")

    graph_digest = two_online_reference_graph().digest()
    composition_digest: str | None = None
    input_encoding = "raw"
    output_encoding = "raw"
    require_continuation = False
    nonlinear_layout = None
    artifact_cache_bytes = 0
    if composition is not None:
        from pllm.profiles import resolve_runtime_composition

        options = resolve_runtime_composition(composition)
        if options is None or options.client_runtime != "compiled_offset_v1":
            raise ValueError("offset worker composition is not an executable offset topology")
        if (options.weight_bits, options.activation_bits) != (
            engine.weight_bits, engine.activation_bits,
        ):
            raise ValueError("offset worker numeric settings differ from its composition")
        kernels = composition.components["kernels"]
        if engine._metal_min_rows != (
            kernels.params["min_rows"]
            if kernels.component == "pllm/apple-metal-int8/v1" else None
        ):
            raise ValueError("offset worker kernel differs from its composition")
        composition_digest = composition.digest()
        input_encoding = composition.components["linear"].params.get("input_encoding", "raw")
        output_encoding = composition.components["linear"].params.get("output_encoding", "raw")
        require_continuation = options.prefix_cache_bound_tokens is not None
        nonlinear_layout = options.nonlinear_layout
        artifact_cache_bytes = options.provider_artifact_cache_bytes
    row_layout = None
    if output_encoding == "row_residues":
        from .offset_codec import row_layout_digest

        row_layout = row_layout_digest([
            (sid, entry.weight_digest, entry.spec.in_features, entry.spec.out_features,
             entry.spec.activation_bits, entry.output_residue_bits.hex())
            for sid, entry in model.stages.items() if sid not in {"token_lookup", "lm_head"}
        ])
    bundle_lock = threading.Lock()
    from .bundle_document import BundleDocument
    bundle_record: tuple[BundleDocument, dict[str, Any]] | None = None
    artifact_record = None

    def client_bundle_record() -> tuple[BundleDocument, dict[str, Any]]:
        nonlocal bundle_record
        with bundle_lock:
            if bundle_record is None:
                payload = engine.client_bundle_document(model_id, placement="offset", output_encoding=output_encoding)
                bundle_record = (payload, payload.descriptor)
            return bundle_record

    def artifact_export():
        nonlocal artifact_record
        from .bundle_artifacts import export_bundle
        payload, descriptor = client_bundle_record()
        with bundle_lock:
            if artifact_record is None:
                artifact_record = export_bundle(payload)
            return artifact_record, descriptor

    sessions: dict[str, _WorkerSession] = {}
    lock = threading.Lock()
    from contextlib import asynccontextmanager
    from .encoded_artifacts import EncodedArtifactCache, HEADER as ARTIFACT_CACHE_HEADER

    artifact_cache = EncodedArtifactCache(artifact_cache_bytes) if artifact_cache_bytes else None

    @asynccontextmanager
    async def lifespan(_):
        try:
            yield
        finally:
            if artifact_cache is not None:
                artifact_cache.close()
            with lock:
                for session in sessions.values():
                    session.disposition = "cancel"
                    session.burn()
                    session.retire()

    app = FastAPI(title="PLLM bounded offset worker", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=lifespan)
    app.state.artifact_cache = artifact_cache

    def authenticate(authorization: str | None) -> None:
        if (
            not isinstance(authorization, str)
            or not authorization.startswith("Bearer ")
            or not secrets.compare_digest(authorization[7:], api_key)
        ):
            raise _reject("offset worker credential is invalid", status=401)

    def lookup(session_id: str) -> _WorkerSession:
        with lock:
            session = sessions.get(session_id)
            if session is None or session.terminal or not session.ready:
                raise _reject("offset worker session is not active")
            if time.monotonic() - session.last_active > _SESSION_IDLE_SECONDS:
                session.disposition = "cancel"
                session.burn()
                session.retire()
                raise _reject("offset worker session has expired")
            session.last_active = time.monotonic()
            return session

    def begin_operation(session: _WorkerSession) -> None:
        with lock:
            if session.terminal or not session.ready:
                raise _reject("offset worker session is not active")
            session.active_operations += 1

    def release_operation(session: _WorkerSession):
        from .planned_client import _WorkerOutcome

        with lock:
            session.active_operations -= 1
            return session.retire() if session.terminal else _WorkerOutcome()

    def present_failure(session, outcome, message, *, status=None):
        # Original carriers remain private. ASGI receives only fresh fixed-text
        # presentation, outside an active exception handler, without raw chains.
        from .planned_client import _OwnedFatalCapsule

        if session is not None:
            session.finish_outcomes.append(outcome)
        if isinstance(outcome.error, asyncio.CancelledError):
            presented = asyncio.CancelledError()
        elif not isinstance(outcome.error, Exception):
            presented = _OwnedFatalCapsule(outcome)
        else:
            if isinstance(outcome.error, HTTPException):
                status = outcome.error.status_code
                if status == 413:
                    message = "offset worker request exceeds the body limit"
            elif status is None or not isinstance(outcome.error, (
                AttributeError, ProtocolError, TransformerEngineError, TypeError, ValueError, KeyError,
                RuntimeError,
            )):
                status = (400 if isinstance(outcome.error, (
                    ProtocolError, TransformerEngineError, TypeError, ValueError, KeyError,
                )) else 500)
            presented = _reject(message, status=status)
        try:
            raise presented
        except BaseException:
            # Clear native chains, including an inherited caller handler. Bare
            # re-raise preserves these cleared slots; `from None` alone does not.
            BaseException.__cause__.__set__(presented, None)
            BaseException.__context__.__set__(presented, None)
            raise

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "role": role_id}

    @app.get("/healthz")
    async def role_health() -> dict[str, str]:
        return {"status": "ok", "role": "offset-worker"}

    @app.get("/v1/offset-reference/metrics")
    async def process_metrics(
        authorization: str | None = Header(default=None),
    ) -> dict[str, str | int | None]:
        authenticate(authorization)
        return {
            "schema": "pllm.offset_worker_process_metrics.v1",
            "cpu_ns": time.process_time_ns(),
            "peak_rss_bytes": _peak_rss_bytes(),
        }

    @app.get("/v1/runtime/artifact-cache/metrics")
    async def artifact_cache_metrics(authorization: str | None = Header(default=None)):
        authenticate(authorization)
        return await asyncio.to_thread(artifact_cache.snapshot) if artifact_cache is not None else {"capacity_bytes": 0}

    @app.get("/v1/runtime/models/{requested_id:path}/client-bundle")
    async def model_client_bundle(
        requested_id: str, authorization: str | None = Header(default=None),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
        accept_bundle_encoding: str | None = Header(default=None, alias="X-PLLM-Accept-Bundle-Encoding"),
    ) -> Response:
        authenticate(authorization)
        if requested_id != model_id:
            raise _reject("offset worker model is not loaded", status=404)
        payload, descriptor = client_bundle_record()
        headers = {
            "ETag": descriptor["etag"],
            "X-PLLM-Bundle-SHA256": descriptor["sha256"],
            "X-PLLM-Bundle-Schema": str(descriptor["schema"]),
            "X-PLLM-Model-ID": model_id,
        }
        from .bundle_artifacts import ENCODING as ARTIFACT_ENCODING
        if accept_bundle_encoding == ARTIFACT_ENCODING:
            exported, _ = artifact_export()
            return Response(exported.manifest, media_type="application/vnd.pllm.bundle-artifacts",
                            headers={**headers, "X-PLLM-Bundle-Encoding": ARTIFACT_ENCODING,
                                     ARTIFACT_CACHE_HEADER: str(artifact_cache_bytes)})
        if if_none_match == descriptor["etag"]:
            return Response(status_code=304, headers=headers)
        from .bundle_compression import ENCODING as FRAME_ENCODING, encode_bundle_frames
        if accept_bundle_encoding == FRAME_ENCODING:
            return StreamingResponse(encode_bundle_frames(payload), media_type="application/vnd.pllm.bundle-frames",
                headers={**headers, "X-PLLM-Bundle-Encoding": FRAME_ENCODING,
                         "X-PLLM-Bundle-Raw-Size": str(len(payload))})
        headers["Content-Length"] = str(len(payload))

        def chunks():
            yield from payload.chunks()

        return StreamingResponse(chunks(), media_type="application/msgpack", headers=headers)

    @app.get("/v1/runtime/models/{requested_id:path}/client-bundle-artifacts")
    async def model_bundle_artifacts(requested_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        if requested_id != model_id:
            raise _reject("offset worker model is not loaded", status=404)
        from .bundle_artifacts import ENCODING as ARTIFACT_ENCODING
        exported, descriptor = artifact_export()
        return Response(exported.manifest, media_type="application/vnd.pllm.bundle-artifacts",
            headers={"X-PLLM-Bundle-Encoding": ARTIFACT_ENCODING,
                     ARTIFACT_CACHE_HEADER: str(artifact_cache_bytes),
                     "X-PLLM-Bundle-SHA256": str(descriptor["sha256"])})

    @app.get("/v1/runtime/models/{requested_id:path}/client-bundle-objects/{raw_digest}/{object_digest}")
    async def model_bundle_object(
        requested_id: str, raw_digest: str, object_digest: str,
        authorization: str | None = Header(default=None),
        accept_object_encoding: str | None = Header(default=None, alias="X-PLLM-Accept-Object-Encoding"),
    ):
        authenticate(authorization)
        if requested_id != model_id:
            raise _reject("offset worker model is not loaded", status=404)
        exported, descriptor = artifact_export()
        if raw_digest != descriptor["sha256"] or object_digest not in exported.objects:
            raise _reject("offset bundle object is not committed", status=404)
        from .bundle_artifacts import object_response
        try:
            return await object_response(exported.objects[object_digest],
                bundle_digest=raw_digest, object_digest=object_digest, encoding=accept_object_encoding,
                encoded_cache=artifact_cache)
        except ValueError as exc:
            raise _reject(str(exc), status=400) from exc

    @app.get("/v1/runtime/models/{requested_id:path}/client-bundle-object-batch/{raw_digest}")
    async def model_bundle_batch(
        requested_id: str, raw_digest: str, objects: str,
        authorization: str | None = Header(default=None),
        accept_object_encoding: str | None = Header(default=None, alias="X-PLLM-Accept-Object-Encoding"),
    ):
        authenticate(authorization)
        if requested_id != model_id:
            raise _reject("offset worker model is not loaded", status=404)
        exported, descriptor = artifact_export()
        if raw_digest != descriptor["sha256"]:
            raise _reject("offset bundle is not committed", status=404)
        from .bundle_artifacts import object_batch, object_response
        try:
            payload, digest = object_batch(exported, objects)
            return await object_response(payload, bundle_digest=raw_digest,
                object_digest=digest, encoding=accept_object_encoding, encoded_cache=artifact_cache)
        except ValueError as exc:
            raise _reject(str(exc), status=400) from exc

    @app.get("/v1/runtime/models/{requested_id:path}")
    async def model_descriptor(
        requested_id: str, authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authenticate(authorization)
        if requested_id != model_id:
            raise _reject("offset worker model is not loaded", status=404)
        _, descriptor = client_bundle_record()
        manifest = model.manifest.to_dict()
        runtime = {
            **manifest["metadata"],
            "client_runtime": "compiled_offset_v1",
            "privacy_mode": "offset_public",
            "privacy_protocol": f"two_online_offset_w{engine.weight_bits}a{engine.activation_bits}",
        }
        return {
            "id": model_id,
            "context_length": manifest["context_length"],
            "metadata": runtime,
            "runtime": runtime,
            "client_bundle": descriptor,
        }

    @app.post("/v1/offset-reference/sessions")
    async def open_session(
        request: Request, authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authenticate(authorization)
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        session = None
        failure = None
        message = "offset worker session document is invalid"
        status = 400
        phase_errors = (UnicodeError, json.JSONDecodeError, ValueError)
        try:
            body = json.loads((await _limited_body(request, 16_384)).decode("utf-8"),
                              object_pairs_hook=_strict_object)
            message, status = "offset worker session schema differs", 409
            expected = {
                "schema", "model", "role", "topology_digest", "decoder_plan",
                "max_input_tokens", "max_new_tokens", "body_fingerprint",
                "stage_commitment", "runtime_config_digest", "composition_digest",
            }
            if row_layout is not None:
                expected.add("residue_layout_digest")
            if require_continuation or (type(body) is dict and "decoder_continuation" in body):
                expected.add("decoder_continuation")
            if type(body) is not dict or set(body) != expected:
                raise _reject(message)
            message = "offset worker session commitments differ"
            bound = body["max_input_tokens"]
            output_bound = body["max_new_tokens"]
            if (
                body["schema"] != _SESSION_SCHEMA
                or body["model"] != model_id
                or body["role"] != role_id
                or body["topology_digest"] != graph_digest
                or type(bound) is not int or not 1 <= bound <= (4096 if "decoder_continuation" in body else 64)
                or type(output_bound) is not int or not 1 <= output_bound <= _MAX_OUTPUT_TOKENS
                or type(body["decoder_plan"]) is not str
                or len(body["decoder_plan"]) != 64
                or any(char not in "0123456789abcdef" for char in body["decoder_plan"])
                or body["body_fingerprint"] != metadata["body_fingerprint"]
                or body["stage_commitment"] != metadata["seeded_stage_commitment"]
                or body["runtime_config_digest"] != metadata["runtime_config_digest"]
                or type(body["composition_digest"]) is not str
                or len(body["composition_digest"]) != 64
                or any(char not in "0123456789abcdef" for char in body["composition_digest"])
                or (composition_digest is not None and body["composition_digest"] != composition_digest)
                or (row_layout is not None and body.get("residue_layout_digest") != row_layout)
                or len(model.stages) * (1 + output_bound) > _MAX_TOTAL_CALLS
            ):
                raise _reject(message)
            message = "offset worker has no matching compiled plan"
            phase_errors = (AttributeError, KeyError, TypeError, ValueError)
            plan = lower_model(
                semantic_source_config(model.config), batch=1,
                max_input_tokens=bound, max_new_tokens=output_bound,
            )
            message = "offset worker decoder plan differs"
            if plan.digest != body["decoder_plan"]:
                raise _reject(message)
            if composition is not None:
                message = "offset worker composition has incomplete decoder coverage"
                phase_errors = (AttributeError, KeyError, RuntimeError, TypeError, ValueError)
                plan.runtime_schedule(composition)

            continuation_slot = None
            if "decoder_continuation" in body:
                message = "offset worker continuation commitment differs"
                phase_errors = (KeyError, RuntimeError, TypeError, ValueError)
                from pllm.configuration import Pipeline
                from .continuation_admission import admit_continuation

                extension = body["decoder_continuation"]
                if (type(extension) is not dict or composition is None
                    or Pipeline.from_spec(extension["composition"]).digest() != composition_digest):
                    raise ValueError("continuation composition is not the installed worker composition")
                continuation_slot = admit_continuation(extension, plan, engine, model_id)
                if any(bound * max(model.stages[sid].spec.in_features, model.stages[sid].spec.out_features)
                       > _MAX_TENSOR_ELEMENTS for sid in engine.seeded_stage_ids(model_id)):
                    raise ValueError("continuation full-miss rows exceed worker tensor capacity")

            message, status = "offset worker session capacity exceeded", 503
            phase_errors = ()
            with lock:
                now = time.monotonic()
                for key, old in list(sessions.items()):
                    if old.terminal or now - old.last_active > _SESSION_IDLE_SECONDS:
                        if not old.terminal:
                            old.disposition = "cancel"
                        old.burn()
                        old.retire()
                        if old.retired:
                            del sessions[key]
                if len(sessions) >= _MAX_SESSIONS:
                    raise _reject(message, status=503)
                session_id = secrets.token_hex(16)
                session = _WorkerSession(session_id, plan.digest, bound, output_bound, now)
                sessions[session_id] = session
                message, status = "offset worker session initialization failed", 500
                if nonlinear_layout is not None:
                    session.nonlinear = WorkerRegions._inert()
                    schedule = plan.runtime_schedule(composition)
                    session.nonlinear._initialize(schedule.to_dict(), schedule.digest,
                        0 if role_id == "worker_a" else 1, output_bound)
                result = {
                    "schema": _SESSION_SCHEMA,
                    "id": session_id,
                    "role": role_id,
                    "topology_digest": graph_digest,
                    "decoder_plan": plan.digest,
                    "body_fingerprint": metadata["body_fingerprint"],
                    "stage_commitment": metadata["seeded_stage_commitment"],
                    **({"residue_layout_digest": row_layout} if row_layout is not None else {}),
                    **({"decoder_continuation": continuation_slot} if continuation_slot is not None else {}),
                }
                session.ready = True
        except BaseException as exc:
            failure = _WorkerOutcome(error=exc)
        # No handler is active when fixed presentation/control flow is emitted.
        if failure is not None:
            if not isinstance(failure.error, HTTPException) and not isinstance(failure.error, phase_errors):
                status = 500
            if session is not None:
                with lock:
                    session.disposition = "cancel"
                    session.burn()
                    session.finish_outcomes.append(failure)
                    captured = _capture_worker(session.retire)
                    cleanup = captured if captured.error is not None else captured.value
                    failure = _settle_owned(failure, secondary=(cleanup,))
            present_failure(session, failure, message, status=status)
        return result

    @app.post("/v1/offset-reference/sessions/{session_id}/nonlinear/arm")
    async def arm_nonlinear(session_id: str, request: Request,
                            authorization: str | None = Header(default=None)) -> dict[str, str]:
        authenticate(authorization)
        session = lookup(session_id)
        from .planned_client import _WorkerOutcome, _settle_owned

        begin_operation(session)
        failure = None
        try:
            body = await _limited_body(request, 4096)
            with lock:
                if session.terminal or session.nonlinear is None:
                    raise ValueError("offset session has no nonlinear schedule")
                result = session.nonlinear.arm(session.id,
                    json.loads(body, object_pairs_hook=_strict_object))
        except BaseException as exc:
            with lock:
                session.disposition = "cancel"
                session.burn()
            failure = _WorkerOutcome(error=exc)
        finally:
            body = None
            retired = release_operation(session)
        failure = _settle_owned(failure or _WorkerOutcome(), secondary=(retired,))
        if failure.error is not None:
            present_failure(session, failure, "offset nonlinear admission was rejected")
        return result

    @app.post("/v1/offset-reference/sessions/{session_id}/nonlinear/{region}/{action}")
    async def nonlinear_frame(session_id: str, region: str, action: str, request: Request,
                              authorization: str | None = Header(default=None)) -> Response:
        authenticate(authorization)
        session = lookup(session_id)
        from .planned_client import _WorkerOutcome, _settle_owned

        begin_operation(session)
        failure = None
        try:
            from .masked_wire import MAX_FRAME

            body = await _limited_body(request, MAX_FRAME)
            with lock:
                if session.terminal or session.nonlinear is None:
                    raise ValueError("offset session has no nonlinear schedule")
                if action == "start":
                    output = session.nonlinear.start(region, body)
                elif action == "advance":
                    output = session.nonlinear.advance(region, body)
                else:
                    raise ValueError("unknown nonlinear action")
            result = Response(output, media_type="application/octet-stream")
        except BaseException as exc:
            with lock:
                session.disposition = "cancel"
                session.burn()
            failure = _WorkerOutcome(error=exc)
        finally:
            body = output = None
            retired = release_operation(session)
        failure = _settle_owned(failure or _WorkerOutcome(), secondary=(retired,))
        if failure.error is not None:
            present_failure(session, failure, "offset nonlinear frame was rejected")
        return result

    @app.post("/v1/offset-reference/sessions/{session_id}/stages/{stage_id}")
    async def execute_stage(
        session_id: str, stage_id: str, request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response:
        authenticate(authorization)
        session = lookup(session_id)
        from .planned_client import _WorkerOutcome, _settle_owned

        begin_operation(session)
        failure = None
        try:
            payload = await _limited_body(request, _MAX_BODY_BYTES)
            entry = model.stages.get(stage_id)
            if entry is None or entry.seeded_profile is None or stage_id not in engine.seeded_stage_ids(model_id):
                raise ValueError("offset stage is not in the admitted decoder")
            from .offset_codec import SEED_MAGIC, expand_request, seed_header, unpack_seed

            seeded = payload.startswith(SEED_MAGIC)
            if seeded != (input_encoding == "seeded" and role_id == "worker_b"):
                raise ValueError("offset input encoding differs from its role contract")
            if seeded:
                header, seed = unpack_seed(payload, max_rows=session.max_input_tokens)
                expected = seed_header(model=model_id, stage=stage_id,
                    body=metadata["body_fingerprint"], weight=entry.weight_digest,
                    plan=session.plan_digest, composition=composition_digest,
                    session=session_id, ticket=header["ticket"], rows=header["rows"],
                    columns=entry.spec.in_features, bits=entry.seeded_profile.wire_bits)
                if header != expected or header["rows"] * entry.spec.out_features > _MAX_TENSOR_ELEMENTS:
                    raise ValueError("seeded offset request differs from its bound stage")
                parsed = expand_request(header, seed, entry)
                payload = parsed.pack()
            else:
                parsed = MaskedStageRequest.unpack(
                    payload, max_rows=session.max_input_tokens,
                    max_tensor_elements=_MAX_TENSOR_ELEMENTS,
                )
            if (
                parsed.session_id != session_id
                or parsed.model != model_id
                or parsed.stage_id != stage_id
                or parsed.body_fingerprint != metadata["body_fingerprint"]
                or parsed.weight_digest != entry.weight_digest
                or parsed.weight_bits != entry.spec.weight_bits
                or parsed.activation_bits != entry.spec.activation_bits
                or parsed.out_features != entry.spec.out_features
                or parsed.masked_input.ndim != 2
                or parsed.masked_input.shape[1] != entry.spec.in_features
                or parsed.masked_input.shape[0] * max(
                    entry.spec.in_features, entry.spec.out_features,
                ) > _MAX_TENSOR_ELEMENTS
                or parsed.signed_output_bound != entry.seeded_profile.signed_output_bound
                or parsed.ring != entry.seeded_profile.ring
                or parsed.modulus != entry.seeded_profile.modulus
                or parsed.wire_bits != entry.seeded_profile.wire_bits
                or len(parsed.correlation_id) != 32
                or any(char not in "0123456789abcdef" for char in parsed.correlation_id)
            ):
                raise ValueError("offset stage request differs from its session contract")
            with lock:
                if session.terminal:
                    raise ValueError("offset worker session is terminal")
                if session.nonlinear is not None and session.nonlinear.session is None:
                    raise ValueError("offset nonlinear session has not been armed")
                if (
                    parsed.correlation_id in session.used_correlations
                    or session.calls_by_stage.get(stage_id, 0) >= session.max_new_tokens
                    or session.rows_by_stage.get(stage_id, 0) + parsed.masked_input.shape[0]
                       > session.max_input_tokens + session.max_new_tokens - 1
                ):
                    raise ValueError("offset stage ticket is replayed or exhausted")
                session.used_correlations.add(parsed.correlation_id)
                session.calls_by_stage[stage_id] = session.calls_by_stage.get(stage_id, 0) + 1
                session.rows_by_stage[stage_id] = session.rows_by_stage.get(stage_id, 0) + parsed.masked_input.shape[0]
            results = await engine.execute_stage(model_id, entry.spec, [payload])
            if len(results) != 1:
                raise ValueError("offset worker returned the wrong stage result count")
            if output_encoding == "row_residues":
                from .offset_codec import pack_row_response
                from .stage_protocol import MaskedStageResponse

                results = [pack_row_response(MaskedStageResponse.unpack(results[0]), entry.output_residue_bits)]
            result = Response(results[0], media_type="application/msgpack")
        except BaseException as exc:
            with lock:
                session.disposition = "cancel"
                session.burn()
            failure = _WorkerOutcome(error=exc)
        finally:
            # Engine returns only after accepted physical worker and cleanup exit.
            payload = parsed = seed = header = results = None
            retired = release_operation(session)
        failure = _settle_owned(failure or _WorkerOutcome(), secondary=(retired,))
        if failure.error is not None:
            present_failure(session, failure, "offset worker stage was rejected")
        return result

    @app.post("/v1/offset-reference/sessions/{session_id}/complete")
    async def complete_session(
        session_id: str, authorization: str | None = Header(default=None),
    ) -> dict[str, str]:
        authenticate(authorization)
        with lock:
            session = sessions.get(session_id)
            if session is None or not session.ready:
                raise _reject("offset worker session is not active")
            if not session.terminal and time.monotonic() - session.last_active > _SESSION_IDLE_SECONDS:
                session.disposition = "cancel"
                session.burn()
                session.retire()
                raise _reject("offset worker session has expired")
            if session.disposition == "cancel":
                raise _reject("offset worker session is not active")
            session.disposition = "complete"
            session.burn()
            outcome = session.retire()
            if outcome.error is not None or not session.retired:
                raise _reject("offset completion has an unfinished nonlinear region", status=400)
        return {"id": session_id, "status": "completed"}

    @app.post("/v1/offset-reference/sessions/{session_id}/cancel")
    async def cancel_session(
        session_id: str, authorization: str | None = Header(default=None),
    ) -> dict[str, str]:
        authenticate(authorization)
        with lock:
            session = sessions.get(session_id)
            if session is None:
                raise _reject("offset worker session is not active")
            session.disposition = "cancel"
            session.burn()
            outcome = session.retire()
            if outcome.error is not None or not session.retired:
                raise _reject("offset completion has an unfinished nonlinear region", status=400)
        return {"id": session_id, "status": "cancelled"}

    return app


__all__ = ["create_offset_worker_app"]


def main() -> None:
    """Run one Experiment-bound loopback worker in a separate process."""
    import argparse
    import asyncio

    import uvicorn

    from pllm.runtime.loaders import load_hf_directory

    parser = argparse.ArgumentParser(description="Bounded internal offset reference worker")
    parser.add_argument("checkpoint")
    parser.add_argument("--model-id", default="offset-model")
    parser.add_argument("--role", required=True, choices=("worker_a", "worker_b"))
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--weight-bits", required=True, type=int, choices=(4, 8))
    parser.add_argument("--activation-bits", required=True, type=int, choices=(4, 8))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("worker port is outside the valid range")
    api_key = os.environ.get("PLLM_OFFSET_WORKER_API_KEY", "")
    if len(api_key) < 16:
        parser.error("PLLM_OFFSET_WORKER_API_KEY is required")
    raw_experiment = os.environ.get("PLLM_OFFSET_EXPERIMENT_JSON")
    if raw_experiment is None:
        parser.error("offset worker requires an immutable Experiment from its role supervisor")
    from pllm.configuration import Experiment

    experiment = Experiment.from_spec(json.loads(raw_experiment, object_pairs_hook=_strict_object))
    profile = experiment.resolve()
    if profile.model != args.model_id or profile.client_runtime != "compiled_offset_v1":
        parser.error("offset worker Experiment is incompatible with its model or topology")
    composition = experiment.pipeline
    from pllm.profiles import resolve_runtime_composition

    options = resolve_runtime_composition(composition)
    if options is None or (options.weight_bits or 8, options.activation_bits or 8) != (
        args.weight_bits, args.activation_bits,
    ):
        parser.error("offset worker numeric settings differ from its Experiment")
    kernels = composition.components["kernels"]
    worker = MaskedTransformerEngine(
        threads=1, weight_bits=args.weight_bits, activation_bits=args.activation_bits,
        weight_residency="provider_and_bundle",
        metal_min_rows=(
            kernels.params["min_rows"] if kernels.component == "pllm/apple-metal-int8/v1" else None
        ),
    )
    asyncio.run(worker.load(load_hf_directory(args.checkpoint, model_id=args.model_id)))
    app = create_offset_worker_app(worker, model_id=args.model_id,
                                   role_id=args.role, api_key=api_key, composition=composition)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
