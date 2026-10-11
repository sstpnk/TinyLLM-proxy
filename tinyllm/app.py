"""TinyLLM web application — server setup and auth middleware."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from pathlib import Path

from aiohttp import web

from .config import AppConfig
from .config import (
    ConfigError,
    fetch_dynamic_config,
    load_config_with_dynamic,
    persist_dynamic_config,
)
from .handlers import (
    handle_chat_completions,
    handle_health,
    handle_list_models,
    handle_readiness,
)
from .provider import ProviderClient
from .state import AppState

logger = logging.getLogger("tinyllm")

_AUTH_EXEMPT_PATHS = {
 "/health/liveliness",
 "/health/readiness",
 "/tinyllm/v1/models",
}

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(config: AppConfig) -> web.Application:
    """Build and return a fully configured aiohttp web application."""
    app = web.Application(middlewares=[_auth_middleware])

    # Plain dict storage (aiohttp convention for app-scoped data)
    app["config"] = config
    app["state"] = AppState(config)

    async def _init_provider(app: web.Application) -> None:
        app["provider"] = ProviderClient(config)
        task = _maybe_start_dynamic_config_poller(app)
        if task:
            app["dynamic_config_task"] = task

    async def _cleanup(app: web.Application) -> None:
        task: asyncio.Task | None = app.get("dynamic_config_task")
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        provider: ProviderClient | None = app.get("provider")
        if provider:
            await provider.close()

    app.on_startup.append(_init_provider)
    app.on_cleanup.append(_cleanup)

    # --- routes ---
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_get("/v1/models", handle_list_models)
    app.router.add_get("/tinyllm/v1/models", handle_list_models)
    app.router.add_get("/health/liveliness", handle_health)
    app.router.add_get("/health/readiness", handle_readiness)

    if config.admin_token:
        from .handlers import handle_admin_upstreams
        app.router.add_get("/v1/admin/upstreams", handle_admin_upstreams)

    logger.info(
        "App created: %d route(s), %d provider(s), %d api key(s)",
        len(config.routes),
        len(config.providers),
        len(config.api_keys),
    )
    return app


# ---------------------------------------------------------------------------
# Dynamic config polling
# ---------------------------------------------------------------------------


class _RepeatLogger:
    """Log a repeating condition once, again only when it changes or recovers.

    A dynamic config that cannot be refreshed fails on every poll; logging the
    same line forever buries the rest of the log (and the deployed instance had
    thousands of identical warnings).  Repeats drop to ``debug``.
    """

    def __init__(self, message: str) -> None:
        self._message = message
        self._last: str | None = None

    def failure(self, detail: str) -> None:
        if detail == self._last:
            logger.debug("%s: %s (repeat)", self._message, detail)
            return
        self._last = detail
        logger.warning("%s: %s", self._message, detail)

    def pending(self) -> bool:
        """True when the last logged outcome was a failure."""
        return self._last is not None

    def reset(self) -> None:
        self._last = None


_download_failure = _RepeatLogger("dynamic_config download failed")
_apply_failure = _RepeatLogger("dynamic_config reload rejected")
_persist_failure = _RepeatLogger(
    "dynamic_config persist failed (config applied in memory only)"
)


def _maybe_start_dynamic_config_poller(app: web.Application) -> asyncio.Task | None:
    config: AppConfig = app["config"]
    if not config.dynamic_config_path:
        if config.dynamic_config_url:
            logger.warning(
                "%s is set but %s is missing; dynamic config download disabled",
                "TINYLLM_DYNAMIC_CONFIG_URL",
                "TINYLLM_DYNAMIC_CONFIG_PATH",
            )
        return None

    interval = _dynamic_poll_interval()
    logger.info(
        "dynamic_config polling enabled path=%s interval=%.1fs url=%s",
        config.dynamic_config_path,
        interval,
        bool(config.dynamic_config_url),
    )
    return asyncio.create_task(_dynamic_config_poller(app, interval))


def _dynamic_poll_interval() -> float:
    raw = os.environ.get("TINYLLM_DYNAMIC_CONFIG_POLL_SECONDS", "30")
    try:
        return max(1.0, float(raw))
    except ValueError:
        logger.warning("invalid TINYLLM_DYNAMIC_CONFIG_POLL_SECONDS=%r; using 30", raw)
        return 30.0


async def _dynamic_config_poller(app: web.Application, interval: float) -> None:
    """Refresh immediately on startup, then once per interval."""
    config: AppConfig = app["config"]
    signature = (
        None
        if config.dynamic_config_url
        else _dynamic_source_signature(config.dynamic_config_path, None)
    )
    while True:
        signature = await _refresh_dynamic_config_if_needed(app, signature)
        await asyncio.sleep(interval)


async def _refresh_dynamic_config_if_needed(
    app: web.Application,
    previous_signature: str | None,
) -> str | None:
    """Download (when configured), validate and atomically apply the config.

    A downloaded artifact is applied from memory even if it cannot be written
    to disk, so a bind mount that is not writable by the container user only
    costs persistence across restarts — not routing freshness.
    """
    current: AppConfig = app["config"]
    dynamic_path = current.dynamic_config_path
    if not dynamic_path:
        return previous_signature

    body: bytes | None = None
    if current.dynamic_config_url:
        try:
            body = await asyncio.to_thread(fetch_dynamic_config)
        except Exception as exc:  # noqa: BLE001 - keep serving old config
            _download_failure.failure(str(exc))
        else:
            _download_failure.reset()

    signature = _dynamic_source_signature(dynamic_path, body)
    if signature is None:
        return previous_signature
    if signature == previous_signature:
        if body is not None and _persist_failure.pending():
            # The same artifact is already active but was never written to disk
            # (read-only mount, wrong uid). Retry now that the poll came round:
            # a fixed permission must not wait for the next generated artifact.
            await _persist_downloaded_config(dynamic_path, body)
        return previous_signature

    try:
        new_config = await asyncio.to_thread(
            load_config_with_dynamic,
            current.base_config_path or "config.yaml",
            dynamic_path=dynamic_path,
            dynamic_data=body,
            strict_dynamic=True,
        )
    except (ConfigError, OSError) as exc:
        _apply_failure.failure(str(exc))
        return previous_signature

    _apply_failure.reset()

    if body is not None:
        await _persist_downloaded_config(dynamic_path, body)

    app["config"] = new_config
    state = app["state"]
    state.config = new_config
    provider: ProviderClient = app["provider"]
    provider.config = new_config
    logger.info(
        "dynamic_config applied routes=%d providers=%d generated_at=%s path=%s",
        len(new_config.routes),
        len(new_config.providers),
        new_config.dynamic_config_generated_at or "unknown",
        dynamic_path,
    )
    return signature


def _dynamic_source_signature(
    path: str | None,
    body: bytes | None,
) -> str | None:
    """Identity of the dynamic config source: fetched body or file stat."""
    if body is not None:
        return "sha256:" + hashlib.sha256(body).hexdigest()
    stat = _dynamic_config_signature(path)
    if stat is None:
        return None
    return f"file:{stat[0]}:{stat[1]}"


async def _persist_downloaded_config(dynamic_path: str, body: bytes) -> None:
    """Write the downloaded artifact to disk, tolerating a read-only mount."""
    try:
        await asyncio.to_thread(persist_dynamic_config, dynamic_path, body)
    except OSError as exc:
        _persist_failure.failure(f"{dynamic_path}: {exc}")
    else:
        _persist_failure.reset()


def _dynamic_config_signature(path: str | None) -> tuple[int, int] | None:
    if not path:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


# ---------------------------------------------------------------------------
# Auth middleware
# ---------------------------------------------------------------------------


@web.middleware
async def _auth_middleware(
    request: web.Request, handler: web.RequestHandler
) -> web.Response:
    """Validate Bearer token on all endpoints except /health/liveliness."""
    if request.path in _AUTH_EXEMPT_PATHS:
        return await handler(request)

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return web.json_response(
            {
                "error": {
                    "message": "Missing or malformed Authorization header",
                    "type": "auth_error",
                }
            },
            status=401,
        )

    key = auth[7:]
    config: AppConfig = request.app["config"]
    if request.path.startswith("/v1/admin/") and config.admin_token:
        if key != config.admin_token:
            return web.json_response(
                {"error": {"message": "Invalid admin token", "type": "auth_error"}},
                status=401,
            )
        return await handler(request)
    if key not in config.api_keys:
        return web.json_response(
            {"error": {"message": "Invalid API key", "type": "auth_error"}},
            status=401,
        )

    return await handler(request)
