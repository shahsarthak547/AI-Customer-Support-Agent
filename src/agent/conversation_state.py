"""Thread-safe, expiration-aware conversation state management and persistence interfaces."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
from abc import ABC, abstractmethod
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

VALID_LIFECYCLE_STATES = frozenset({
    "active",
    "awaiting_clarification",
    "resolved",
    "escalated",
    "expired",
})

TERMINAL_STATES = frozenset({
    "resolved",
    "escalated",
    "expired",
})

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"active", "awaiting_clarification", "resolved", "escalated", "expired"}),
    "awaiting_clarification": frozenset({"awaiting_clarification", "resolved", "escalated", "expired"}),
    "resolved": frozenset(),
    "escalated": frozenset(),
    "expired": frozenset(),
}

CONVERSATION_ID_RE = re.compile(r"^conv_[A-Za-z0-9_-]{20,80}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_TAG_RE = re.compile(
    r"</?(?:verified_knowledge|customer_message|historical_context|instructions|system|assistant)[^>]*>",
    re.IGNORECASE,
)

DEFAULT_TTL_SECONDS = 900
DEFAULT_MAX_MESSAGES = 6
DEFAULT_MAX_CLARIFICATION_ROUNDS = 2
DEFAULT_MAX_STORED_TEXT_LENGTH = 1000
DEFAULT_SQLITE_DB_PATH = "data/state/conversations.db"
_OWNER_DOMAIN = "hiver-conversation-owner-v1"


class ConversationStateError(Exception):
    """Base exception for conversation state lifecycle, validation, and isolation errors."""


class ConversationNotFoundOrAccessError(ConversationStateError):
    """Raised on invalid ID format, missing conversation, or ownership mismatch without leaking existence."""


class ConversationExpiredError(ConversationStateError):
    """Raised when attempting to continue an expired conversation."""


class ConversationClosedError(ConversationStateError):
    """Raised when attempting to continue a resolved or escalated conversation."""


class ConversationLimitError(ConversationStateError):
    """Raised when a conversation exceeds maximum allowed messages."""


class ConversationConflictError(ConversationStateError):
    """Raised when a concurrent state update fails optimistic version (CAS) validation."""


class InvalidConversationTransitionError(ConversationStateError):
    """Raised when an invalid lifecycle state transition is attempted."""


def get_conversation_ttl_seconds() -> int:
    raw = os.getenv("CONVERSATION_TTL_SECONDS", "").strip()
    if raw.isdigit():
        val = int(raw)
        if 30 <= val <= 86400:
            return val
    return DEFAULT_TTL_SECONDS


def get_conversation_max_messages() -> int:
    raw = os.getenv("CONVERSATION_MAX_MESSAGES", "").strip()
    if raw.isdigit():
        val = int(raw)
        if 2 <= val <= 50:
            return val
    return DEFAULT_MAX_MESSAGES


def generate_conversation_id() -> str:
    """Return an unpredictable 192-bit URL-safe conversation identifier."""
    return f"conv_{secrets.token_urlsafe(24)}"


def hash_owner_id(owner_id: str | None) -> str:
    """Hash optional caller/customer identifier so raw owner tokens are never stored directly."""
    normalized = (owner_id or "default-gateway-client").strip() or "default-gateway-client"
    return hashlib.sha256(f"{_OWNER_DOMAIN}:{normalized}".encode("utf-8")).hexdigest()


def sanitize_untrusted_text(text: Any, *, max_length: int = DEFAULT_MAX_STORED_TEXT_LENGTH) -> str:
    """Neutralize control bytes and prompt-delimiter tags in untrusted stored customer text."""
    if not isinstance(text, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = _PROMPT_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_length]


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_iso(ts: Any) -> datetime | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _validate_state_structure(raw: Any) -> dict[str, Any]:
    """Fail safely if stored conversation state is corrupt or malformed."""
    if not isinstance(raw, dict):
        raise ConversationStateError("Malformed conversation state record.")
    required = {
        "conversation_id",
        "owner_hash",
        "status",
        "version",
        "original_customer_message",
        "created_at",
        "updated_at",
        "expires_at",
    }
    if not required.issubset(raw.keys()):
        raise ConversationStateError("Malformed conversation state record: missing required keys.")
    if not isinstance(raw["conversation_id"], str) or not CONVERSATION_ID_RE.match(raw["conversation_id"]):
        raise ConversationStateError("Malformed conversation identifier in stored state.")
    if raw["status"] not in VALID_LIFECYCLE_STATES:
        raise ConversationStateError("Malformed lifecycle status in stored state.")
    if not isinstance(raw["version"], int) or raw["version"] < 1:
        raise ConversationStateError("Malformed concurrency version in stored state.")
    if _parse_iso(raw["expires_at"]) is None:
        raise ConversationStateError("Malformed expiration timestamp in stored state.")
    return copy.deepcopy(raw)


class ConversationStateStore(ABC):
    """
    Persistence contract for Hiver conversation state.

    Production note: multi-instance deployments MUST supply an external shared backend
    (e.g., Redis with Lua CAS + TTL or PostgreSQL with row-version locking) implementing
    this interface rather than process-local memory or local disk SQLite.
    """

    @abstractmethod
    def create(self, state: dict[str, Any]) -> dict[str, Any]:
        """Persist a newly created conversation state record."""

    @abstractmethod
    def get(self, conversation_id: str) -> dict[str, Any] | None:
        """Retrieve a conversation state record by ID, or None if absent."""

    @abstractmethod
    def update(
        self,
        conversation_id: str,
        new_state: dict[str, Any],
        *,
        expected_version: int,
    ) -> dict[str, Any]:
        """Atomically update a record only if its current version matches `expected_version`."""

    @abstractmethod
    def expire_stale(self, *, now: datetime | None = None) -> int:
        """Mark stale non-terminal records past `expires_at` as `expired` and return count."""


class InMemoryConversationStateStore(ConversationStateStore):
    """
    Thread-safe in-memory conversation store for local development and isolated unit tests.

    Not suitable for multi-process or multi-host production deployments because state
    is lost on restart and unshared across workers.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}

    def create(self, state: dict[str, Any]) -> dict[str, Any]:
        validated = _validate_state_structure(state)
        cid = validated["conversation_id"]
        with self._lock:
            if cid in self._records:
                raise ConversationConflictError("Conversation ID collision.")
            self._records[cid] = copy.deepcopy(validated)
            return copy.deepcopy(validated)

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        if not isinstance(conversation_id, str) or not CONVERSATION_ID_RE.match(conversation_id):
            return None
        with self._lock:
            rec = self._records.get(conversation_id)
            return copy.deepcopy(rec) if rec is not None else None

    def update(
        self,
        conversation_id: str,
        new_state: dict[str, Any],
        *,
        expected_version: int,
    ) -> dict[str, Any]:
        validated = _validate_state_structure(new_state)
        with self._lock:
            existing = self._records.get(conversation_id)
            if existing is None:
                raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
            if existing["version"] != expected_version:
                raise ConversationConflictError("Concurrent conversation update conflict detected.")
            self._records[conversation_id] = copy.deepcopy(validated)
            return copy.deepcopy(validated)

    def expire_stale(self, *, now: datetime | None = None) -> int:
        ref = _utc_now(now)
        expired_count = 0
        with self._lock:
            for cid, rec in list(self._records.items()):
                if rec.get("status") in TERMINAL_STATES:
                    continue
                exp_dt = _parse_iso(rec.get("expires_at"))
                if exp_dt is not None and exp_dt <= ref:
                    updated = copy.deepcopy(rec)
                    updated["status"] = "expired"
                    updated["version"] = int(updated["version"]) + 1
                    updated["updated_at"] = ref.isoformat()
                    self._records[cid] = updated
                    expired_count += 1
        return expired_count


class SQLiteConversationStateStore(ConversationStateStore):
    """
    Zero-dependency SQLite development persistence adapter using WAL + transactional CAS.

    Provides single-host crash persistence and thread/process concurrency locking via
    `BEGIN IMMEDIATE`, while keeping the same interface as a production Postgres/Redis adapter.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = db_path or os.getenv("CONVERSATION_DB_PATH") or DEFAULT_SQLITE_DB_PATH
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        conversation_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        expires_at TEXT NOT NULL,
                        state_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_conversations_status_exp ON conversations (status, expires_at)"
                )

    def create(self, state: dict[str, Any]) -> dict[str, Any]:
        validated = _validate_state_structure(state)
        payload = json.dumps(validated, ensure_ascii=True)
        with self._lock:
            with closing(self._connect()) as conn:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT INTO conversations (conversation_id, status, version, expires_at, state_json) VALUES (?, ?, ?, ?, ?)",
                        (
                            validated["conversation_id"],
                            validated["status"],
                            validated["version"],
                            validated["expires_at"],
                            payload,
                        ),
                    )
                    conn.execute("COMMIT")
                except sqlite3.IntegrityError as exc:
                    conn.execute("ROLLBACK")
                    raise ConversationConflictError("Conversation already exists.") from exc
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        return copy.deepcopy(validated)

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        if not isinstance(conversation_id, str) or not CONVERSATION_ID_RE.match(conversation_id):
            return None
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT state_json FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
        if row is None:
            return None
        try:
            parsed = json.loads(row[0])
        except (ValueError, TypeError) as exc:
            raise ConversationStateError("Corrupt JSON in stored conversation state.") from exc
        return _validate_state_structure(parsed)

    def update(
        self,
        conversation_id: str,
        new_state: dict[str, Any],
        *,
        expected_version: int,
    ) -> dict[str, Any]:
        validated = _validate_state_structure(new_state)
        payload = json.dumps(validated, ensure_ascii=True)
        with self._lock:
            with closing(self._connect()) as conn:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    existing = conn.execute(
                        "SELECT version FROM conversations WHERE conversation_id = ?",
                        (conversation_id,),
                    ).fetchone()
                    if existing is None:
                        conn.execute("ROLLBACK")
                        raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
                    cur = conn.execute(
                        "UPDATE conversations SET status = ?, version = ?, expires_at = ?, state_json = ? "
                        "WHERE conversation_id = ? AND version = ?",
                        (
                            validated["status"],
                            validated["version"],
                            validated["expires_at"],
                            payload,
                            conversation_id,
                            expected_version,
                        ),
                    )
                    if cur.rowcount != 1:
                        conn.execute("ROLLBACK")
                        raise ConversationConflictError("Concurrent conversation update conflict detected.")
                    conn.execute("COMMIT")
                except ConversationStateError:
                    raise
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        return copy.deepcopy(validated)

    def expire_stale(self, *, now: datetime | None = None) -> int:
        ref = _utc_now(now)
        ref_iso = ref.isoformat()
        count = 0
        with self._lock:
            with closing(self._connect()) as conn:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    rows = conn.execute(
                        "SELECT conversation_id, version, state_json FROM conversations "
                        "WHERE status NOT IN ('resolved', 'escalated', 'expired')"
                    ).fetchall()
                    for cid, version, state_json in rows:
                        try:
                            rec = json.loads(state_json)
                        except (ValueError, TypeError):
                            continue
                        exp_dt = _parse_iso(rec.get("expires_at"))
                        if exp_dt is not None and exp_dt <= ref:
                            rec["status"] = "expired"
                            rec["version"] = int(version) + 1
                            rec["updated_at"] = ref_iso
                            conn.execute(
                                "UPDATE conversations SET status = 'expired', version = ?, state_json = ? "
                                "WHERE conversation_id = ? AND version = ?",
                                (rec["version"], json.dumps(rec, ensure_ascii=True), cid, version),
                            )
                            count += 1
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        return count


class ConversationStateManager:
    """High-level manager enforcing lifecycle transitions, ownership checks, limits, and TTL."""

    def __init__(
        self,
        store: ConversationStateStore | None = None,
        *,
        ttl_seconds: int | None = None,
        max_messages: int | None = None,
        max_clarification_rounds: int = DEFAULT_MAX_CLARIFICATION_ROUNDS,
    ) -> None:
        self.store = store if store is not None else InMemoryConversationStateStore()
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else get_conversation_ttl_seconds()
        self.max_messages = max_messages if max_messages is not None else get_conversation_max_messages()
        self.max_clarification_rounds = max(1, int(max_clarification_rounds))

    def _check_owner(self, state: dict[str, Any], owner_id: str | None) -> None:
        expected = state.get("owner_hash") or ""
        actual = hash_owner_id(owner_id)
        if not expected or not secrets.compare_digest(expected, actual):
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")

    def _expire_if_needed(self, state: dict[str, Any], ref: datetime) -> dict[str, Any]:
        if state["status"] == "expired":
            return state
        exp_dt = _parse_iso(state.get("expires_at"))
        if exp_dt is not None and exp_dt <= ref and state["status"] not in TERMINAL_STATES:
            updated = copy.deepcopy(state)
            updated["status"] = "expired"
            updated["version"] += 1
            updated["updated_at"] = ref.isoformat()
            try:
                return self.store.update(
                    state["conversation_id"],
                    updated,
                    expected_version=state["version"],
                )
            except ConversationConflictError:
                latest = self.store.get(state["conversation_id"])
                if latest is not None:
                    return latest
        return state

    def create_conversation(
        self,
        *,
        original_customer_message: str,
        owner_id: str | None = None,
        original_intent: str | None = None,
        original_sub_intent: str | None = None,
        detected_devices: list[str] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ref = _utc_now(now)
        expires = ref + timedelta(seconds=self.ttl_seconds)
        sanitized_msg = sanitize_untrusted_text(original_customer_message)
        if not sanitized_msg:
            raise ConversationStateError("Cannot create conversation for empty customer message.")

        state: dict[str, Any] = {
            "conversation_id": generate_conversation_id(),
            "owner_hash": hash_owner_id(owner_id),
            "status": "active",
            "version": 1,
            "message_count": 1,
            "clarification_rounds": 0,
            "original_customer_message": sanitized_msg,
            "original_intent": original_intent,
            "original_sub_intent": original_sub_intent,
            "detected_devices": sorted({str(d) for d in (detected_devices or []) if isinstance(d, str) and d}),
            "pending_clarification": None,
            "topic_changed": False,
            "resolution_reason": None,
            "last_idempotency_key": None,
            "last_response_snapshot": None,
            "created_at": ref.isoformat(),
            "updated_at": ref.isoformat(),
            "expires_at": expires.isoformat(),
        }
        return self.store.create(state)

    def get_conversation(
        self,
        conversation_id: str,
        *,
        owner_id: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        if not isinstance(conversation_id, str) or not CONVERSATION_ID_RE.match(conversation_id):
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
        state = self.store.get(conversation_id)
        if state is None:
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
        self._check_owner(state, owner_id)
        ref = _utc_now(now)
        return self._expire_if_needed(state, ref)

    def begin_turn(
        self,
        conversation_id: str,
        *,
        incoming_message: str,
        owner_id: str | None = None,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """
        Validate ownership, expiration, message limits, and concurrency for a continuation turn.

        Returns `(updated_state, cached_snapshot_if_duplicate)`.
        """
        ref = _utc_now(now)
        state = self.get_conversation(conversation_id, owner_id=owner_id, now=ref)

        if state["status"] == "expired":
            raise ConversationExpiredError("This support conversation has expired. Please start a new request.")

        if idempotency_key and state.get("last_idempotency_key") == idempotency_key:
            cached = state.get("last_response_snapshot")
            if isinstance(cached, dict):
                return state, copy.deepcopy(cached)

        if state["status"] in TERMINAL_STATES:
            raise ConversationClosedError(
                f"Conversation is already {state['status']} and cannot accept further turns."
            )

        if int(state.get("message_count", 1)) >= self.max_messages:
            closed = copy.deepcopy(state)
            closed["status"] = "escalated"
            closed["resolution_reason"] = "Maximum conversation message limit exceeded; routed to human support."
            closed["pending_clarification"] = None
            closed["version"] += 1
            closed["updated_at"] = ref.isoformat()
            self.store.update(conversation_id, closed, expected_version=state["version"])
            raise ConversationLimitError("Conversation message limit exceeded.")

        if not sanitize_untrusted_text(incoming_message):
            raise ConversationStateError("Follow-up message cannot be empty.")

        # Atomically claim this turn slot via optimistic version increment
        next_state = copy.deepcopy(state)
        next_state["message_count"] = int(state.get("message_count", 1)) + 1
        next_state["version"] = int(state["version"]) + 1
        next_state["updated_at"] = ref.isoformat()
        next_state["expires_at"] = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        saved = self.store.update(
            conversation_id,
            next_state,
            expected_version=state["version"],
        )
        return saved, None

    def _transition(
        self,
        conversation_id: str,
        *,
        expected_version: int,
        target_status: str,
        updates: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        if target_status not in VALID_LIFECYCLE_STATES:
            raise InvalidConversationTransitionError(f"Unknown target state: {target_status}")
        ref = _utc_now(now)
        current = self.store.get(conversation_id)
        if current is None:
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
        if current["version"] != expected_version:
            raise ConversationConflictError("Concurrent conversation update conflict detected.")
        if target_status not in ALLOWED_TRANSITIONS.get(current["status"], frozenset()):
            raise InvalidConversationTransitionError(
                f"Invalid state transition from {current['status']!r} to {target_status!r}."
            )

        next_state = copy.deepcopy(current)
        next_state.update(updates)
        next_state["status"] = target_status
        next_state["version"] = int(current["version"]) + 1
        next_state["updated_at"] = ref.isoformat()
        next_state["expires_at"] = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        return self.store.update(
            conversation_id,
            next_state,
            expected_version=expected_version,
        )

    def record_pending_clarification(
        self,
        conversation_id: str,
        *,
        expected_version: int,
        clarification_type: str,
        question: str,
        original_customer_message: str | None = None,
        original_intent: str | None = None,
        original_sub_intent: str | None = None,
        detected_devices: list[str] | None = None,
        source_kb_id: str | None = None,
        idempotency_key: str | None = None,
        response_snapshot: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = self.store.get(conversation_id)
        if current is None:
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
        next_rounds = int(current.get("clarification_rounds", 0)) + 1
        updates: dict[str, Any] = {
            "clarification_rounds": next_rounds,
            "pending_clarification": {
                "type": str(clarification_type),
                "question": sanitize_untrusted_text(question, max_length=400),
                "source_kb_id": source_kb_id,
            },
            "last_idempotency_key": idempotency_key,
            "last_response_snapshot": copy.deepcopy(response_snapshot) if response_snapshot else None,
        }
        if original_customer_message is not None:
            updates["original_customer_message"] = sanitize_untrusted_text(original_customer_message)
        if original_intent is not None:
            updates["original_intent"] = original_intent
        if original_sub_intent is not None:
            updates["original_sub_intent"] = original_sub_intent
        if detected_devices is not None:
            updates["detected_devices"] = sorted({str(d) for d in detected_devices if isinstance(d, str) and d})

        return self._transition(
            conversation_id,
            expected_version=expected_version,
            target_status="awaiting_clarification",
            updates=updates,
            now=now,
        )

    def resolve_conversation(
        self,
        conversation_id: str,
        *,
        expected_version: int,
        final_status: str,
        resolution_reason: str,
        detected_devices: list[str] | None = None,
        topic_changed: bool = False,
        original_customer_message: str | None = None,
        original_intent: str | None = None,
        original_sub_intent: str | None = None,
        idempotency_key: str | None = None,
        response_snapshot: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        if final_status not in {"resolved", "escalated"}:
            raise InvalidConversationTransitionError("final_status must be 'resolved' or 'escalated'.")
        updates: dict[str, Any] = {
            "pending_clarification": None,
            "resolution_reason": str(resolution_reason)[:300],
            "topic_changed": bool(topic_changed),
            "last_idempotency_key": idempotency_key,
            "last_response_snapshot": copy.deepcopy(response_snapshot) if response_snapshot else None,
        }
        if detected_devices is not None:
            updates["detected_devices"] = sorted({str(d) for d in detected_devices if isinstance(d, str) and d})
        if original_customer_message is not None:
            updates["original_customer_message"] = sanitize_untrusted_text(original_customer_message)
        if original_intent is not None:
            updates["original_intent"] = original_intent
        if original_sub_intent is not None:
            updates["original_sub_intent"] = original_sub_intent
        return self._transition(
            conversation_id,
            expected_version=expected_version,
            target_status=final_status,
            updates=updates,
            now=now,
        )

    def expire_stale(self, *, now: datetime | None = None) -> int:
        return self.store.expire_stale(now=now)
