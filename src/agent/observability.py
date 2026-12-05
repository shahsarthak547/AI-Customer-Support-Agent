"""Lightweight, PII-safe request context propagation and operational metrics."""

from __future__ import annotations

import contextvars
import re
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from typing import Any, Iterator

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar("hiver_request_id", default="-")
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def resolve_request_id(incoming: str | None) -> str:
    """Validate optional incoming X-Request-ID or generate a fresh UUID4."""
    if isinstance(incoming, str):
        candidate = incoming.strip()
        if candidate and _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return str(uuid.uuid4())


def get_request_id() -> str:
    """Return the active request ID for structured log correlation."""
    return _REQUEST_ID_CTX.get()


@contextmanager
def request_id_scope(request_id: str) -> Iterator[None]:
    """Bind request_id into ContextVar for the duration of a request."""
    token = _REQUEST_ID_CTX.set(request_id or "-")
    try:
        yield
    finally:
        _REQUEST_ID_CTX.reset(token)


class OperationalMetrics:
    """Thread-safe in-memory counters and latency summaries without PII."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_by_route_status: Counter[str] = Counter()
        self._errors_by_category: Counter[str] = Counter()
        self._conversation_events: Counter[str] = Counter()
        self._shadow_metrics: Counter[str] = Counter()
        self._latency_ms_sum: dict[str, float] = {}
        self._latency_count: dict[str, int] = {}

    def record_http_request(self, path: str, status_code: int, duration_ms: float) -> None:
        key = f"{path}:{status_code}"
        with self._lock:
            self._requests_by_route_status[key] += 1
            self._latency_ms_sum[path] = self._latency_ms_sum.get(path, 0.0) + max(0.0, float(duration_ms))
            self._latency_count[path] = self._latency_count.get(path, 0) + 1

    def record_error(self, category: str) -> None:
        with self._lock:
            self._errors_by_category[str(category)] += 1

    def record_conversation_event(self, event: str) -> None:
        with self._lock:
            self._conversation_events[str(event)] += 1

    def record_shadow_evaluation(
        self,
        *,
        mode: str,
        disagreement: bool = False,
        safety_trigger: str | None = None,
    ) -> None:
        with self._lock:
            self._shadow_metrics[f"mode_{mode}"] += 1
            if disagreement:
                self._shadow_metrics["disagreements"] += 1
            if safety_trigger:
                self._shadow_metrics[f"safety_{safety_trigger}"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency_ms = {
                path: round(self._latency_ms_sum[path] / count, 2)
                for path, count in self._latency_count.items()
                if count > 0
            }
            return {
                "http_requests": dict(self._requests_by_route_status),
                "errors_by_category": dict(self._errors_by_category),
                "conversation_events": dict(self._conversation_events),
                "shadow_metrics": dict(self._shadow_metrics),
                "avg_latency_ms": avg_latency_ms,
            }

    def reset(self) -> None:
        with self._lock:
            self._requests_by_route_status.clear()
            self._errors_by_category.clear()
            self._conversation_events.clear()
            self._shadow_metrics.clear()
            self._latency_ms_sum.clear()
            self._latency_count.clear()


METRICS = OperationalMetrics()
