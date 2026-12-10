"""FastAPI entrypoint for Night Watch: GET/HEAD /health and raw-body POST /decide."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.compiler import LLMRuleCompiler
from app.session import RuleCompilerProtocol, SessionManager

logger = logging.getLogger(__name__)


def create_app(compiler: RuleCompilerProtocol | None = None) -> FastAPI:
    """Create the Night Watch FastAPI application with an injectable rule compiler."""
    active_compiler: RuleCompilerProtocol = (
        compiler if compiler is not None else LLMRuleCompiler.from_env()
    )
    manager = SessionManager(compiler=active_compiler)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await active_compiler.warmup()
        try:
            yield
        finally:
            await manager.shutdown()
            await active_compiler.close()

    fastapi_app = FastAPI(title="Night Watch", lifespan=lifespan)
    fastapi_app.state.manager = manager
    fastapi_app.state.compiler = active_compiler

    @fastapi_app.api_route("/health", methods=["GET", "HEAD"])
    async def health() -> JSONResponse:
        return JSONResponse(content={"status": "ok"}, status_code=200)

    @fastapi_app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        raw_bytes = await request.body()
        status_code, body = await manager.handle_raw_request(raw_bytes)
        if status_code in (422, 500):
            session_id = "?"
            seq: Any = "?"
            evt_type = "?"
            try:
                meta = json.loads(raw_bytes)
                if isinstance(meta, dict):
                    session_id = str(meta.get("session_id", "?"))
                    seq = meta.get("seq", "?")
                    evt_type = str(meta.get("type", "?"))
            except Exception:
                pass
            err_code = body.get("error", "UNKNOWN") if isinstance(body, dict) else "UNKNOWN"
            logger.warning(
                "decide_error status=%d error=%s session=%s seq=%s type=%s",
                status_code,
                err_code,
                session_id,
                seq,
                evt_type,
            )
        return JSONResponse(content=body, status_code=status_code)

    return fastapi_app


app = create_app()
