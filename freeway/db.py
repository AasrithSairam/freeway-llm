"""SQLite persistence for request logs, failovers, and usage stats."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RequestLog:
    """Single routed request record."""

    provider: str
    model: str
    status_code: int
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failover_from: str | None = None
    error: str | None = None


class StatsDB:
    """Lightweight SQLite store for freeway-llm request metrics."""

    def __init__(self, db_path: str | Path = "freeway.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    failover_from TEXT,
                    error TEXT
                )
                """
            )

    def log_request(self, entry: RequestLog) -> None:
        """Persist a single routed request (or failed attempt)."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, provider, model, status_code, latency_ms,
                    prompt_tokens, completion_tokens, failover_from, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    entry.provider,
                    entry.model,
                    entry.status_code,
                    round(entry.latency_ms, 2),
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.failover_from,
                    entry.error,
                ),
            )

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate request, token, and failover counts."""
        with closing(self._connect()) as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_attempts,
                    SUM(CASE WHEN status_code >= 200 AND status_code < 300 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS rate_limits_dodged,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                    ROUND(COALESCE(AVG(CASE WHEN status_code >= 200 AND status_code < 300 THEN latency_ms END), 0), 2) AS avg_latency_ms
                FROM request_logs
                """
            ).fetchone()

            by_provider_rows = conn.execute(
                """
                SELECT
                    provider,
                    COUNT(*) AS attempts,
                    SUM(CASE WHEN status_code >= 200 AND status_code < 300 THEN 1 ELSE 0 END) AS successes,
                    SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS rate_limits,
                    COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens
                FROM request_logs
                GROUP BY provider
                ORDER BY successes DESC, attempts DESC
                """
            ).fetchall()

        return {
            "total_attempts": totals["total_attempts"] or 0,
            "successful_requests": totals["successful_requests"] or 0,
            "rate_limits_dodged": totals["rate_limits_dodged"] or 0,
            "total_prompt_tokens": totals["total_prompt_tokens"] or 0,
            "total_completion_tokens": totals["total_completion_tokens"] or 0,
            "avg_latency_ms": totals["avg_latency_ms"] or 0.0,
            "by_provider": [dict(row) for row in by_provider_rows],
        }

    def get_recent_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent request log entries."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, provider, model, status_code, latency_ms,
                       prompt_tokens, completion_tokens, failover_from, error
                FROM request_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
