"""Provider and router configuration for freeway-llm."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """Configuration for a single upstream OpenAI-compatible LLM provider."""

    name: str
    base_url: str
    api_key: str = ""
    model: str
    priority: int = 100
    cooldown_seconds: int = 60
    timeout_seconds: float = 60.0
    enabled: bool = True

    def normalized_base_url(self) -> str:
        """Return base_url without a trailing slash."""
        return self.base_url.rstrip("/")


class RouterConfig(BaseModel):
    """Top-level configuration for the failover router."""

    providers: list[ProviderConfig] = Field(default_factory=list)
    db_path: str = "freeway.db"
    host: str = "127.0.0.1"
    port: int = 8000


def load_config_from_env() -> RouterConfig:
    """Build a RouterConfig from common free-tier environment variables."""
    providers: list[ProviderConfig] = []

    if groq_key := os.getenv("GROQ_API_KEY"):
        providers.append(
            ProviderConfig(
                name="groq",
                base_url="https://api.groq.com/openai/v1",
                api_key=groq_key,
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                priority=10,
            )
        )

    if gemini_key := os.getenv("GEMINI_API_KEY"):
        providers.append(
            ProviderConfig(
                name="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key=gemini_key,
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                priority=20,
            )
        )

    if openrouter_key := os.getenv("OPENROUTER_API_KEY"):
        providers.append(
            ProviderConfig(
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_key,
                model=os.getenv(
                    "OPENROUTER_MODEL", "qwen/qwen3-coder:free"
                ),
                priority=30,
            )
        )

    if ollama_url := os.getenv("OLLAMA_BASE_URL"):
        providers.append(
            ProviderConfig(
                name="ollama-local",
                base_url=ollama_url,
                api_key="ollama",
                model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
                priority=40,
            )
        )

    return RouterConfig(
        providers=providers,
        db_path=os.getenv("FREEWAY_DB_PATH", "freeway.db"),
    )


def load_config(config_path: str | Path | None = None) -> RouterConfig:
    """Load config from a JSON file if given/present, else fall back to env vars."""
    if config_path is not None:
        path = Path(config_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return RouterConfig.model_validate(data)

    default_path = Path("freeway.json")
    if default_path.exists():
        data = json.loads(default_path.read_text(encoding="utf-8"))
        return RouterConfig.model_validate(data)

    return load_config_from_env()
