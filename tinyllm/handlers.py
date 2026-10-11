"""HTTP request handlers for TinyLLM.

Implements:
 - POST /v1/chat/completions (non-streaming + streaming with fallback)
 - GET /v1/models
 - GET /health/liveliness
 - GET /health/readiness
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from aiohttp import web

from .provider import ProviderClient, ProviderError
from .state import AppState

logger = logging.getLogger("tinyllm.handlers")
access_logger = logging.getLogger("tinyllm.access")

_MODEL_CONTEXT_LENGTHS = {
    "x-preview-f-free": 262144,
    "stealth/ox-alpha": 128000,
    "nemotron-3.5-lightning-free": 262144,
    "nvidia/nemotron-3.5-lightning:free": 262144,
    "poolside/laguna-s-2.1:free": 1048576,
    "z-ai/glm-5.2:free": 1048576,
    "openrouter/free": 128000,
    "cohere/north-mini-code:free": 256000,
    "deepseek/deepseek-v4-flash-latest": 1048576,
    "deepseek/deepseek-v4-flash-0731": 1048576,
    "deepseek/deepseek-v4-flash-free": 1048576,
}

_DEFAULT_CONTEXT_LENGTH = 128000
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_request_id_counter = 0


def _new_id() -> str:
    """Return a short unique request id."""
    global _request_id_counter
    _request_id_counter += 1
    return f"req-{uuid.uuid4().hex[:8]}-{_request_id_counter}"


def _openai_error(
    status: int,
    message: str,
    error_type: str = "server_error",
    code: str | None = None,
) -> web.Response:
    """Build an OpenAI-compatible JSON error response."""
    error: dict[str, Any] = {"message": message, "type": error_type}
    if code:
        error["code"] = code
    return web.json_response({"error": error}, status=status)


# ---------------------------------------------------------------------------
# POST /v1/chat/completions
# ---------------------------------------------------------------------------


async def handle_chat_completions(request: web.Request) -> web.Response:
    """Route a completion request through the fallback chain."""
    state: AppState = request.app["state"]
    provider: ProviderClient = request.app["provider"]

    # --- parse body ---
    try:
        body: dict[str, Any] = await request.json()
    except json.JSONDecodeError:
        return _openai_error(400, "Invalid JSON", "invalid_request_error")

    model = body.get("model", "")
    if not model:
        return _openai_error(400, "Missing field: model", "invalid_request_error")

    route = state.config.get_route(model)
    if route is None:
        return _openai_error(
            404,
            f"Model '{model}' not found",
            "invalid_request_error",
            "model_not_found",
        )

    stream = body.get("stream", False)
    rid = _new_id()

    if stream:
        return await _handle_streaming(request, body, route, rid, state, provider)
    return await _handle_non_streaming(body, route, rid, state, provider)


# ---------------------------------------------------------------------------
# Non-streaming
# ---------------------------------------------------------------------------


async def _handle_non_streaming(
    body: dict[str, Any],
    route,
    rid: str,
    state: AppState,
    provider: ProviderClient,
) -> web.Response:
    """Non-streaming: try providers in order, return first success."""
    client_model = body.get("model", "")

    for step in _route_steps_to_try_with_cooldown(route, state.config, state, rid):
        start = time.monotonic()
        try:
            data = await provider.send_non_streaming(step, body)
        except ProviderError as exc:
            latency = (time.monotonic() - start) * 1000
            _record_error(state, step, exc, latency, rid, route)
            if not exc.should_fallback():
                return _openai_error(
                    exc.status_code or 400,
                    exc.message or "Provider error",
                    "provider_error",
                )
            continue  # try next

        # --- success ---
        latency = (time.monotonic() - start) * 1000
        state.metrics.total_requests += 1
        state.metrics.successful_requests += 1
        state.metrics.total_latency_ms += latency
        state.mark_success(step.provider, step.model)
        empty = _is_response_empty(data)
        stats = state.upstream_registry.get_or_create(step.provider, step.model)
        stats.record(
            status=200,
            empty=empty,
            timeout=False,
            latency_ms=latency,
        )

        logger.info(
            "request=%s route=%s provider=%s model=%s "
            "status=200 latency=%.0fms",
            rid,
            route.name,
            step.provider,
            step.model,
            latency,
        )

        # Override model so the client sees its own model name
        if isinstance(data, dict) and "model" in data:
            data["model"] = client_model

        return web.json_response(
            data,
            headers={
                "X-Request-Id": rid,
                "X-Provider": step.provider,
                "X-Model": step.model,
            },
        )

    state.metrics.total_requests += 1
    return _openai_error(503, "All providers failed", "server_error", "all_failed")


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def _handle_streaming(
    request: web.Request,
    body: dict[str, Any],
    route,
    rid: str,
    state: AppState,
    provider: ProviderClient,
) -> web.Response:
    """Streaming: try providers in order, forward SSE chunks on first success."""
    for step in _route_steps_to_try_with_cooldown(route, state.config, state, rid):
        try:
            upstream = await provider.send_streaming(step, body)
        except ProviderError as exc:
            logger.info(
                "request=%s route=%s provider=%s model=%s "
                "attempt=%d status=%s fallback=%s",
                rid,
                route.name,
                step.provider,
                step.model,
                _attempt_index(route, step),
                exc.error_type,
                _next_provider(route, step),
            )
            state.metrics.total_fallbacks += 1
            state.mark_error(step.provider, step.model, exc.error_type)
            stats = state.upstream_registry.get_or_create(step.provider, step.model)
            stats.record(
                status=exc.status_code or None,
                empty=False,
                timeout=exc.error_type == "timeout",
                latency_ms=0.0,
            )

            if not exc.should_fallback():
                return _openai_error(
                    exc.status_code or 400,
                    exc.message or "Provider error",
                    "provider_error",
                )
            continue

        # -- upstream connected, start streaming to client -- #
        state.metrics.total_requests += 1

        start = time.monotonic()
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-Id": rid,
                "X-Provider": step.provider,
                "X-Model": step.model,
            },
        )
        await resp.prepare(request)

        success = False
        try:
            await _forward_stream(
                upstream,
                resp,
                rid,
                state.config.timeouts.stream_idle_seconds,
                client_model=body.get("model", ""),
            )
            success = True
        except (ConnectionResetError, ConnectionAbortedError):
            logger.debug("request=%s client disconnected", rid)
        finally:
            upstream.release()

        if success:
            latency = (time.monotonic() - start) * 1000
            state.metrics.total_latency_ms += latency
            state.metrics.successful_requests += 1
            state.mark_success(step.provider, step.model)
            logger.info(
                "request=%s route=%s provider=%s model=%s "
                "status=200 latency=%.0fms stream=1",
                rid,
                route.name,
                step.provider,
                step.model,
                latency,
            )

        return resp

    state.metrics.total_requests += 1
    return _openai_error(503, "All providers failed", "server_error", "all_failed")


async def _forward_stream(
    upstream,  # aiohttp.ClientResponse
    downstream: web.StreamResponse,
    rid: str,
    idle_timeout: int,
    *,
    client_model: str = "",
) -> None:
    """Forward SSE chunks from upstream to the client with idle timeout.

    Maintains an internal buffer so TCP fragments (``readany()`` bytes
    starting mid-JSON) never bypass the model-name override.  Only
    complete ``\\n\\n``-terminated events are forwarded; partial data
    stays in the buffer across iterations.
    """
    buf = b""
    while True:
        try:
            chunk = await asyncio.wait_for(
                upstream.content.readany(),
                timeout=idle_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("request=%s stream idle timeout", rid)
            break

        if not chunk:  # EOF
            # Any leftover bytes in buf are dropped (incomplete event)
            break

        buf += chunk

        # Extract and forward complete SSE events
        while b"\n\n" in buf:
            raw, buf = buf.split(b"\n\n", 1)
            if not raw or b"[DONE]" in raw:
                continue
            if client_model:
                raw = _replace_model_in_event(raw, client_model)
            await downstream.write(raw + b"\n\n")
            await downstream.drain()

    # Signal stream end
    try:
        await downstream.write(b"data: [DONE]\n\n")
        await downstream.drain()
    except (ConnectionResetError, ConnectionAbortedError):
        logger.debug("request=%s client disconnected before final [DONE]", rid)


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------


async def handle_list_models(request: web.Request) -> web.Response:
    """Return configured routes as OpenAI-compatible model records."""
    state: AppState = request.app["state"]

    data = [
        _model_entry(
            name,
            state.config.routes[name],
            int(state._start_time),
            state.config,
        )
        for name in state.config.route_names
    ]

    return web.json_response({"object": "list", "data": data})


# ---------------------------------------------------------------------------
# GET /health/liveliness
# ---------------------------------------------------------------------------


async def handle_health(request: web.Request) -> web.Response:
    """Liveness probe — always returns 200 when the service is alive."""
    return web.json_response({"status": "ok"})


async def handle_readiness(request: web.Request) -> web.Response:
    """Readiness probe — 200 if any upstream is healthy, 503 if all cooling down.

    Used by orchestrators to remove the pod from rotation while the process
    itself is still alive. Reads cooldown state from ``request.app['state']``
    populated by ``app.create_app``. Also reports the active generated routing
    layer so a stale dynamic config is visible without opening the log.
    """
    state: AppState = request.app["state"]
    config = state.config
    payload: dict[str, Any] = {
        "status": "ok",
        "cooling_providers": state.get_cooldown_summary(),
        "dynamic_config": {
            "applied": config.dynamic_config_applied,
            "generated_at": config.dynamic_config_generated_at,
            "error": config.dynamic_config_error,
        },
    }
    return web.json_response(payload, status=200)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _model_entry(route_name: str, route, created: int, config) -> dict[str, Any]:
    """Build a model record for a configured TinyLLM route."""
    steps = _route_steps_to_try(route, config)
    context_length = _route_context_length(steps)
    owned_by = steps[0].provider if steps else "tinyllm"
    entry = {
        "id": route_name,
        "object": "model",
        "created": created,
        "owned_by": owned_by,
        "context_length": context_length,
        "max_model_len": context_length,
        "route_type": route.route_type,
        "source": route.source,
    }
    if route.provider:
        entry["provider"] = route.provider
    if route.vendor:
        entry["vendor"] = route.vendor
    if route.upstream_model:
        entry["upstream_model"] = route.upstream_model
    if route.model_name:
        entry["model_name"] = route.model_name
    return entry


def _route_context_length(steps) -> int:
    """Return the safe context length for a fallback chain."""
    lengths = [
        _MODEL_CONTEXT_LENGTHS.get(step.model, _DEFAULT_CONTEXT_LENGTH)
        for step in steps
    ]
    return min(lengths) if lengths else _DEFAULT_CONTEXT_LENGTH

def _replace_model_in_event(raw_event: bytes, model: str) -> bytes:
    """Replace ``model`` JSON field in a single complete SSE *raw_event*.

    *raw_event* is one SSE event **without** the trailing ``\\n\\n``
    (e.g. ``b'data: {...}'``).  If the data-line contains a ``model``
    field it is replaced with *model*.  Returns the (possibly modified)
    raw event bytes (still without the ``\\n\\n`` terminator).
    """
    text = raw_event.decode("utf-8", errors="replace")
    lines = text.split("\n")
    # Find the data: line
    data_line = None
    for ln in lines:
        if ln.startswith("data:") or ln.lstrip().startswith("data:"):
            data_line = ln
    if data_line is None:
        return raw_event  # no data: line → pass through

    stripped = data_line.strip("\r\n ")
    if "[DONE]" in stripped:
        return raw_event

    try:
        json_part = stripped[5:]  # strip "data:"
        if json_part.startswith(" "):
            json_part = json_part[1:]
        payload = json.loads(json_part, strict=False)
        if "model" in payload and payload["model"] != model:
            payload["model"] = model
            new_data = "data: " + json.dumps(payload, ensure_ascii=False)
            # Replace the original data line in the event
            text = text.replace(data_line, new_data, 1)
            return text.encode("utf-8")
    except (json.JSONDecodeError, KeyError, IndexError) as exc:
        logger.debug("MODEL_REPLACE: json err %s | event=%.120s", exc, data_line[:120])

    return raw_event


def _route_steps_to_try(route, config, state: "AppState | None" = None):
    """Return the configured route steps limited by routing.max_attempts.

    When ``state`` is provided the list is reordered by reliability score
    and poor-performers are moved behind healthy candidates.
    """
    steps = list(route.steps)
    if state is not None:
        from .reliability import UpstreamRegistry
        registry: UpstreamRegistry = state.upstream_registry
        ordered, dropped = registry.trust_filter(
            steps,
            min_requests=config.min_requests_for_trust,
            min_success_rate=config.min_success_rate,
            max_empty_rate=config.max_empty_rate,
            min_score=config.min_score,
        )
        for d in dropped:
            logger.info(
                "reliability_deprioritize provider=%s model=%s reason=%s score=%s",
                d["provider"],
                d["model"],
                d["reason"],
                d.get("score"),
            )
        if ordered:
            steps = ordered
    return steps[: config.max_attempts]


def _route_steps_to_try_with_cooldown(route, config, state: "AppState", rid: str):
    """Return route steps after cooldown filtering.

    Cooldown should reduce pressure on a failing upstream, but it must not
    empty a route. When every candidate is cooling down, try the ordered route
    anyway so a bursty client can still reach a recovered fallback.
    """
    steps = _route_steps_to_try(route, config, state)
    available = [
        step
        for step in steps
        if not state.is_cooldown_active(step.provider, step.model)
    ]
    if available:
        return available

    if steps:
        logger.info(
            "request=%s route=%s cooldown_exhausted action=try_all candidates=%d",
            rid,
            route.name,
            len(steps),
        )
    return steps


def _attempt_index(route, step) -> int:
    """Return 1-based attempt index for *step* in *route*."""
    try:
        return route.steps.index(step) + 1
    except ValueError:
        return len(route.steps)


def _next_provider(route, step) -> str:
    """Return the name of the next provider in the route, or 'none'."""
    try:
        idx = route.steps.index(step)
        if idx + 1 < len(route.steps):
            return route.steps[idx + 1].provider
    except ValueError:
        pass
    return "none"


# ---------------------------------------------------------------------------
# Reliability helpers
# ---------------------------------------------------------------------------


def _record_error(
    state: "AppState",
    step,
    exc: "ProviderError",
    latency_ms: float,
    rid: str,
    route,
) -> None:
    """Log the failed attempt and record stats for the upstream."""
    logger.info(
        "request=%s route=%s provider=%s model=%s "
        "attempt=%d status=%s latency=%.0fms fallback=%s",
        rid,
        route.name,
        step.provider,
        step.model,
        _attempt_index(route, step),
        exc.error_type,
        latency_ms,
        _next_provider(route, step),
    )
    state.metrics.total_fallbacks += 1
    state.mark_error(step.provider, step.model, exc.error_type)
    stats = state.upstream_registry.get_or_create(step.provider, step.model)
    stats.record(
        status=exc.status_code or None,
        empty=False,
        timeout=exc.error_type == "timeout",
        latency_ms=latency_ms,
    )


def _is_response_empty(data) -> bool:
    """Return True if the response carries no usable content.

    Reasoning-only replies are not empty. Reasoning models (the free OpenRouter
    pool in particular) may spend the whole ``max_tokens`` budget on their chain
    of thought and return ``content: null`` with the text in a separate field —
    ``reasoning`` for OpenRouter, ``reasoning_content`` for DeepSeek-style APIs,
    or ``reasoning_details`` entries.
    """
    if not isinstance(data, dict):
        return False
    choices = data.get("choices") or []
    if not choices:
        return True
    first = choices[0] if isinstance(choices[0], dict) else {}
    msg = first.get("message") or {}
    if not isinstance(msg, dict):
        return False
    content = (msg.get("content") or "").strip()
    return not content and not _message_reasoning(msg)


def _message_reasoning(msg: dict) -> str:
    """Return the reasoning text of a chat message, whichever field carries it."""
    for key in ("reasoning_content", "reasoning"):
        value = msg.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            for key in ("text", "summary"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return ""


async def handle_admin_upstreams(request: web.Request) -> web.Response:
    """Return per-upstream reliability counters.

    Requires ``Authorization: Bearer <TINYLLM_ADMIN_TOKEN>`` and is only
    registered when that token is configured (see ``app.create_app``).
    """
    state: AppState = request.app["state"]
    items = state.upstream_registry.snapshot()
    for item in items:
        stats = state.upstream_registry.get_or_create(
            item["provider"], item["model"]
        )
        item["score"] = stats.score(
            min_requests=state.config.min_requests_for_trust
        )
    return web.json_response({"object": "list", "upstreams": items})
