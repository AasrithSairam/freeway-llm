"""Core failover routing and cooldown tracking for freeway-llm."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from freeway.config import ProviderConfig
from freeway.db import RequestLog, StatsDB

FAILOVER_STATUS_CODES = frozenset({401, 403, 429, 500, 502, 503, 504})


class AllProvidersExhaustedError(RuntimeError):
    """Raised when every configured provider is in cooldown or failed."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(
            "All providers failed or are in cooldown: " + "; ".join(errors)
        )


class FailoverRouter:
    """Routes OpenAI-compatible requests across providers with automatic cooldowns."""

    def __init__(
        self,
        providers: list[ProviderConfig],
        *,
        db: StatsDB | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._all_providers: list[ProviderConfig] = sorted(
            providers,
            key=lambda p: p.priority,
        )
        self.db = db
        self._transport = transport
        self._clock = clock
        self._cooldowns: dict[str, float] = {}

    @property
    def providers(self) -> list[ProviderConfig]:
        """Return enabled providers ordered by priority."""
        return [p for p in self._all_providers if p.enabled]

    def add_provider(self, provider: ProviderConfig) -> ProviderConfig:
        """Add or replace a provider by name and re-sort by priority."""
        self._all_providers = [
            p for p in self._all_providers if p.name != provider.name
        ]
        self._all_providers.append(provider)
        self._all_providers.sort(key=lambda p: p.priority)
        self._cooldowns.pop(provider.name, None)
        return provider

    def remove_provider(self, name: str) -> bool:
        """Remove a provider by name. Returns True if it existed."""
        before = len(self._all_providers)
        self._all_providers = [p for p in self._all_providers if p.name != name]
        self._cooldowns.pop(name, None)
        return len(self._all_providers) < before

    def set_provider_enabled(self, name: str, enabled: bool) -> ProviderConfig | None:
        """Enable or disable a provider by name."""
        for idx, p in enumerate(self._all_providers):
            if p.name == name:
                updated = p.model_copy(update={"enabled": enabled})
                self._all_providers[idx] = updated
                return updated
        return None

    def is_available(self, provider_name: str) -> bool:
        """Return True if the provider is not currently in cooldown."""
        until = self._cooldowns.get(provider_name)
        if until is None:
            return True
        if self._clock() >= until:
            self._cooldowns.pop(provider_name, None)
            return True
        return False

    def cooldown_remaining(self, provider_name: str) -> float:
        """Return remaining cooldown seconds for a provider (0.0 if ready)."""
        until = self._cooldowns.get(provider_name)
        if until is None:
            return 0.0
        remaining = until - self._clock()
        if remaining <= 0:
            self._cooldowns.pop(provider_name, None)
            return 0.0
        return round(remaining, 2)

    def mark_cooldown(
        self, provider: ProviderConfig, retry_after: str | None = None
    ) -> None:
        """Put a provider into cooldown, honoring numeric Retry-After if present."""
        seconds = float(provider.cooldown_seconds)
        if retry_after is not None:
            try:
                seconds = max(seconds, float(retry_after))
            except ValueError:
                pass
        self._cooldowns[provider.name] = self._clock() + seconds

    def available_providers(self) -> list[ProviderConfig]:
        """Return enabled providers not in cooldown, ordered by priority."""
        return [p for p in self.providers if self.is_available(p.name)]

    def provider_statuses(self) -> list[dict[str, Any]]:
        """Return live status and cooldown info for all configured providers."""
        return [
            {
                "name": p.name,
                "model": p.model,
                "base_url": p.normalized_base_url(),
                "priority": p.priority,
                "enabled": p.enabled,
                "available": p.enabled and self.is_available(p.name),
                "cooldown_remaining_seconds": self.cooldown_remaining(p.name),
            }
            for p in self._all_providers
        ]

    def _build_headers(self, provider: ProviderConfig) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        return headers

    def _build_payload(
        self, provider: ProviderConfig, body: dict[str, Any], *, stream: bool
    ) -> dict[str, Any]:
        payload = dict(body)
        payload["model"] = provider.model
        payload["stream"] = stream
        return payload

    def _log(self, entry: RequestLog) -> None:
        if self.db is not None:
            self.db.log_request(entry)

    async def chat_completions(
        self, body: dict[str, Any]
    ) -> tuple[dict[str, Any], ProviderConfig, str | None]:
        """Send a non-streaming chat completion, failing over on 429/5xx/errors."""
        candidates = self.available_providers()
        if not candidates:
            raise AllProvidersExhaustedError(["no providers available (all in cooldown)"])

        errors: list[str] = []
        failover_from: str | None = None

        async with httpx.AsyncClient(transport=self._transport) as client:
            for provider in candidates:
                start = self._clock()
                url = f"{provider.normalized_base_url()}/chat/completions"
                payload = self._build_payload(provider, body, stream=False)
                try:
                    resp = await client.post(
                        url,
                        json=payload,
                        headers=self._build_headers(provider),
                        timeout=provider.timeout_seconds,
                    )
                except httpx.HTTPError as exc:
                    latency_ms = (self._clock() - start) * 1000
                    self.mark_cooldown(provider)
                    self._log(
                        RequestLog(
                            provider=provider.name,
                            model=provider.model,
                            status_code=503,
                            latency_ms=latency_ms,
                            failover_from=failover_from,
                            error=str(exc),
                        )
                    )
                    errors.append(f"{provider.name}: {exc}")
                    failover_from = failover_from or provider.name
                    continue

                latency_ms = (self._clock() - start) * 1000
                if resp.status_code in FAILOVER_STATUS_CODES:
                    self.mark_cooldown(provider, resp.headers.get("Retry-After"))
                    self._log(
                        RequestLog(
                            provider=provider.name,
                            model=provider.model,
                            status_code=resp.status_code,
                            latency_ms=latency_ms,
                            failover_from=failover_from,
                            error=resp.text[:300],
                        )
                    )
                    errors.append(f"{provider.name}: HTTP {resp.status_code}")
                    failover_from = failover_from or provider.name
                    continue

                if resp.status_code >= 400:
                    self._log(
                        RequestLog(
                            provider=provider.name,
                            model=provider.model,
                            status_code=resp.status_code,
                            latency_ms=latency_ms,
                            failover_from=failover_from,
                            error=resp.text[:300],
                        )
                    )
                    resp.raise_for_status()

                data: dict[str, Any] = resp.json()
                usage = data.get("usage") or {}
                self._log(
                    RequestLog(
                        provider=provider.name,
                        model=provider.model,
                        status_code=resp.status_code,
                        latency_ms=latency_ms,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                        failover_from=failover_from,
                    )
                )
                return data, provider, failover_from

        raise AllProvidersExhaustedError(errors)

    async def stream_chat_completions(
        self, body: dict[str, Any]
    ) -> tuple[AsyncIterator[bytes], ProviderConfig, str | None]:
        """Open a streaming chat completion, failing over before yielding if 429/5xx."""
        candidates = self.available_providers()
        if not candidates:
            raise AllProvidersExhaustedError(["no providers available (all in cooldown)"])

        errors: list[str] = []
        failover_from: str | None = None

        for provider in candidates:
            start = self._clock()
            url = f"{provider.normalized_base_url()}/chat/completions"
            payload = self._build_payload(provider, body, stream=True)
            client = httpx.AsyncClient(transport=self._transport)
            try:
                req = client.build_request(
                    "POST",
                    url,
                    json=payload,
                    headers=self._build_headers(provider),
                    timeout=provider.timeout_seconds,
                )
                resp = await client.send(req, stream=True)
            except httpx.HTTPError as exc:
                await client.aclose()
                latency_ms = (self._clock() - start) * 1000
                self.mark_cooldown(provider)
                self._log(
                    RequestLog(
                        provider=provider.name,
                        model=provider.model,
                        status_code=503,
                        latency_ms=latency_ms,
                        failover_from=failover_from,
                        error=str(exc),
                    )
                )
                errors.append(f"{provider.name}: {exc}")
                failover_from = failover_from or provider.name
                continue

            if resp.status_code in FAILOVER_STATUS_CODES:
                body_bytes = await resp.aread()
                await resp.aclose()
                await client.aclose()
                latency_ms = (self._clock() - start) * 1000
                self.mark_cooldown(provider, resp.headers.get("Retry-After"))
                self._log(
                    RequestLog(
                        provider=provider.name,
                        model=provider.model,
                        status_code=resp.status_code,
                        latency_ms=latency_ms,
                        failover_from=failover_from,
                        error=body_bytes.decode("utf-8", errors="replace")[:300],
                    )
                )
                errors.append(f"{provider.name}: HTTP {resp.status_code}")
                failover_from = failover_from or provider.name
                continue

            if resp.status_code >= 400:
                body_bytes = await resp.aread()
                await resp.aclose()
                await client.aclose()
                latency_ms = (self._clock() - start) * 1000
                self._log(
                    RequestLog(
                        provider=provider.name,
                        model=provider.model,
                        status_code=resp.status_code,
                        latency_ms=latency_ms,
                        failover_from=failover_from,
                        error=body_bytes.decode("utf-8", errors="replace")[:300],
                    )
                )
                resp.raise_for_status()

            async def _iter_chunks(
                c: httpx.AsyncClient = client,
                r: httpx.Response = resp,
                p: ProviderConfig = provider,
                s: float = start,
                ff: str | None = failover_from,
            ) -> AsyncIterator[bytes]:
                try:
                    async for chunk in r.aiter_bytes():
                        yield chunk
                finally:
                    latency_ms = (self._clock() - s) * 1000
                    self._log(
                        RequestLog(
                            provider=p.name,
                            model=p.model,
                            status_code=r.status_code,
                            latency_ms=latency_ms,
                            failover_from=ff,
                        )
                    )
                    await r.aclose()
                    await c.aclose()

            return _iter_chunks(), provider, failover_from

        raise AllProvidersExhaustedError(errors)
