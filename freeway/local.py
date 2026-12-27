"""Local model discovery (Ollama) for freeway-llm."""

from __future__ import annotations

from typing import Any

import httpx

from freeway.config import ProviderConfig


async def discover_ollama_models(
    base_url: str = "http://127.0.0.1:11434",
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query local Ollama's /api/tags endpoint for downloaded models.

    Returns an empty list if Ollama is not running or unreachable.
    """
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(transport=transport, timeout=3.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError):
        return []

    models = data.get("models") or []
    return [
        {
            "name": m.get("name", ""),
            "size": m.get("size", 0),
            "modified_at": m.get("modified_at", ""),
        }
        for m in models
        if m.get("name")
    ]


def ollama_provider_config(
    model: str,
    *,
    name: str | None = None,
    base_url: str = "http://127.0.0.1:11434/v1",
    priority: int = 40,
    timeout_seconds: float = 120.0,
) -> ProviderConfig:
    """Create a ProviderConfig targeting a local Ollama model."""
    return ProviderConfig(
        name=name or f"ollama:{model}",
        base_url=base_url,
        api_key="ollama",
        model=model,
        priority=priority,
        timeout_seconds=timeout_seconds,
    )
