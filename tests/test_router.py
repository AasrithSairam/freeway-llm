"""Tests for FailoverRouter cooldowns, retries, and streaming."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from freeway.config import ProviderConfig
from freeway.db import StatsDB
from freeway.router import AllProvidersExhaustedError, FailoverRouter


def _make_providers() -> list[ProviderConfig]:
    return [
        ProviderConfig(
            name="groq",
            base_url="https://groq.test/v1",
            api_key="g-key",
            model="llama-3.3-70b",
            priority=1,
            cooldown_seconds=60,
        ),
        ProviderConfig(
            name="gemini",
            base_url="https://gemini.test/v1",
            api_key="gem-key",
            model="gemini-2.5-flash",
            priority=2,
            cooldown_seconds=60,
        ),
    ]


async def test_failover_on_429_and_cooldown_skips_provider(tmp_path: Path) -> None:
    calls: list[str] = []
    now = 1000.0

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "groq.test":
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    db = StatsDB(tmp_path / "stats.db")
    router = FailoverRouter(
        _make_providers(),
        db=db,
        transport=httpx.MockTransport(handler),
        clock=lambda: now,
    )

    # First call: groq returns 429, fails over to gemini
    data, provider, failover_from = await router.chat_completions(
        {"messages": [{"role": "user", "content": "hi"}]}
    )
    assert provider.name == "gemini"
    assert failover_from == "groq"
    assert data["choices"][0]["message"]["content"] == "ok"
    assert calls == ["groq.test", "gemini.test"]
    assert not router.is_available("groq")

    # Second call while groq is in cooldown: skips groq completely
    calls.clear()
    _, provider2, failover_from2 = await router.chat_completions(
        {"messages": [{"role": "user", "content": "hi again"}]}
    )
    assert provider2.name == "gemini"
    assert failover_from2 is None
    assert calls == ["gemini.test"]

    # After cooldown expires, groq is tried first again
    now += 61.0
    assert router.is_available("groq")

    stats = db.get_stats()
    assert stats["rate_limits_dodged"] == 1
    assert stats["successful_requests"] == 2
    assert stats["total_prompt_tokens"] == 20


async def test_all_providers_exhausted_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="busy")

    router = FailoverRouter(
        _make_providers(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(AllProvidersExhaustedError) as exc_info:
        await router.chat_completions({"messages": []})

    assert "groq: HTTP 429" in str(exc_info.value)
    assert "gemini: HTTP 429" in str(exc_info.value)


async def test_streaming_failover_on_429(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "groq.test":
            return httpx.Response(429, text="limit")
        sse = (
            'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(200, content=sse)

    db = StatsDB(tmp_path / "stream.db")
    router = FailoverRouter(
        _make_providers(),
        db=db,
        transport=httpx.MockTransport(handler),
    )

    chunks_iter, provider, failover_from = await router.stream_chat_completions(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    collected = b"".join([chunk async for chunk in chunks_iter]).decode("utf-8")

    assert provider.name == "gemini"
    assert failover_from == "groq"
    assert '"content":"hello"' in collected
    assert json.loads('{"ok": true}')["ok"] is True
    assert db.get_stats()["successful_requests"] == 1
