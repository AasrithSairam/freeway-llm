"""FastAPI OpenAI-compatible proxy server for freeway-llm."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from freeway.config import ProviderConfig, RouterConfig, load_config
from freeway.db import StatsDB
from freeway.local import discover_ollama_models, ollama_provider_config
from freeway.router import AllProvidersExhaustedError, FailoverRouter


class AddProviderRequest(BaseModel):
    """Payload to add an API-key provider or local Ollama model at runtime."""

    kind: str = "openai"  # "openai" | "ollama"
    name: str | None = None
    base_url: str | None = None
    api_key: str = ""
    model: str
    priority: int = 50
    cooldown_seconds: int = 60


class ToggleProviderRequest(BaseModel):
    """Payload to enable or disable a provider."""

    enabled: bool


def create_app(
    config: RouterConfig | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application."""
    cfg = config or load_config()
    db = StatsDB(cfg.db_path)
    router = FailoverRouter(cfg.providers, db=db, transport=transport)

    app = FastAPI(
        title="freeway-llm",
        version="0.1.0",
        description="Local OpenAI-compatible router with automatic 429 failover.",
    )
    app.state.router = router
    app.state.db = db

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "available_providers": len(router.available_providers()),
            "total_providers": len(router.providers),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": p.model,
                    "object": "model",
                    "owned_by": p.name,
                }
                for p in router.providers
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        stream = bool(body.get("stream", False))

        try:
            if stream:
                chunks, provider, failover_from = (
                    await router.stream_chat_completions(body)
                )
                headers = {"X-Freeway-Provider": provider.name}
                if failover_from:
                    headers["X-Freeway-Failover-From"] = failover_from
                return StreamingResponse(
                    chunks,
                    media_type="text/event-stream",
                    headers=headers,
                )

            data, provider, failover_from = await router.chat_completions(body)
            headers = {"X-Freeway-Provider": provider.name}
            if failover_from:
                headers["X-Freeway-Failover-From"] = failover_from
            return JSONResponse(content=data, headers=headers)
        except AllProvidersExhaustedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code,
                detail=exc.response.text,
            ) from exc

    @app.get("/api/providers")
    async def api_providers() -> dict[str, Any]:
        return {"providers": router.provider_statuses()}

    @app.post("/api/providers", status_code=201)
    async def add_provider(payload: AddProviderRequest) -> dict[str, Any]:
        if payload.kind == "ollama":
            provider = ollama_provider_config(
                payload.model,
                name=payload.name,
                base_url=payload.base_url or "http://127.0.0.1:11434/v1",
                priority=payload.priority,
            )
        else:
            if not payload.name or not payload.base_url:
                raise HTTPException(
                    status_code=400,
                    detail="name and base_url are required for non-ollama providers",
                )
            provider = ProviderConfig(
                name=payload.name,
                base_url=payload.base_url,
                api_key=payload.api_key,
                model=payload.model,
                priority=payload.priority,
                cooldown_seconds=payload.cooldown_seconds,
            )
        router.add_provider(provider)
        return {"provider": provider.model_dump(exclude={"api_key"})}

    @app.patch("/api/providers/{name}")
    async def toggle_provider(
        name: str, payload: ToggleProviderRequest
    ) -> dict[str, Any]:
        updated = router.set_provider_enabled(name, payload.enabled)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Provider '{name}' not found")
        return {"provider": updated.model_dump(exclude={"api_key"})}

    @app.delete("/api/providers/{name}")
    async def delete_provider(name: str) -> dict[str, Any]:
        removed = router.remove_provider(name)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Provider '{name}' not found")
        return {"deleted": name}

    @app.get("/api/local/ollama")
    async def api_local_ollama() -> dict[str, Any]:
        models = await discover_ollama_models(transport=transport)
        return {"models": models}

    @app.get("/api/stats")
    async def api_stats() -> dict[str, Any]:
        return {
            "stats": db.get_stats(),
            "recent_logs": db.get_recent_logs(limit=20),
        }

    return app
