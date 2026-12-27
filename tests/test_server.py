"""Tests for the FastAPI proxy endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx

from freeway.config import ProviderConfig, RouterConfig
from freeway.server import create_app


async def test_server_endpoints_and_failover(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary.test":
            return httpx.Response(429, text="too many requests")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-99",
                "choices": [{"message": {"role": "assistant", "content": "from backup"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    cfg = RouterConfig(
        db_path=str(tmp_path / "server.db"),
        providers=[
            ProviderConfig(
                name="primary",
                base_url="https://primary.test/v1",
                api_key="k1",
                model="model-a",
                priority=1,
            ),
            ProviderConfig(
                name="backup",
                base_url="https://backup.test/v1",
                api_key="k2",
                model="model-b",
                priority=2,
            ),
        ],
    )
    app = create_app(cfg, transport=httpx.MockTransport(handler))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["available_providers"] == 2

        models = await client.get("/v1/models")
        assert models.status_code == 200
        assert [m["id"] for m in models.json()["data"]] == ["model-a", "model-b"]

        chat = await client.post(
            "/v1/chat/completions",
            json={"model": "ignored", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat.status_code == 200
        assert chat.headers["X-Freeway-Provider"] == "backup"
        assert chat.headers["X-Freeway-Failover-From"] == "primary"
        assert chat.json()["choices"][0]["message"]["content"] == "from backup"

        providers_resp = await client.get("/api/providers")
        statuses = {p["name"]: p for p in providers_resp.json()["providers"]}
        assert statuses["primary"]["available"] is False
        assert statuses["backup"]["available"] is True

        stats_resp = await client.get("/api/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["stats"]["rate_limits_dodged"] == 1
        assert stats_resp.json()["stats"]["successful_requests"] == 1


async def test_provider_crud_and_ollama_discovery(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen2.5:3b", "size": 1900000000, "modified_at": "2026-12-01"}
                    ]
                },
            )
        return httpx.Response(404)

    cfg = RouterConfig(db_path=str(tmp_path / "crud.db"), providers=[])
    app = create_app(cfg, transport=httpx.MockTransport(handler))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Discover local Ollama models
        local_resp = await client.get("/api/local/ollama")
        assert local_resp.status_code == 200
        assert local_resp.json()["models"][0]["name"] == "qwen2.5:3b"

        # Add local Ollama model as a provider
        add_ollama = await client.post(
            "/api/providers",
            json={"kind": "ollama", "model": "qwen2.5:3b", "priority": 40},
        )
        assert add_ollama.status_code == 201
        assert add_ollama.json()["provider"]["name"] == "ollama:qwen2.5:3b"

        # Add an API key provider
        add_api = await client.post(
            "/api/providers",
            json={
                "kind": "openai",
                "name": "groq",
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": "secret-key",
                "model": "llama-3.3-70b-versatile",
                "priority": 10,
            },
        )
        assert add_api.status_code == 201
        assert "api_key" not in add_api.json()["provider"]

        # Disable and then delete the API provider
        patch_resp = await client.patch(
            "/api/providers/groq", json={"enabled": False}
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["provider"]["enabled"] is False

        del_resp = await client.delete("/api/providers/groq")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": "groq"}

        # Only ollama:qwen2.5:3b remains
        providers_resp = await client.get("/api/providers")
        assert [p["name"] for p in providers_resp.json()["providers"]] == [
            "ollama:qwen2.5:3b"
        ]
