"""Thread-safe, expiration-aware conversation state management and persistence interfaces."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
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

from src.agent.observability import METRICS, get_request_id

logger = logging.getLogger(__name__)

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
DEFAULT_IN_FLIGHT_LEASE_SECONDS = 60
DEFAULT_SQLITE_DB_PATH = "data/state/conversations.db"
_OWNER_DOMAIN = "hiver-conversation-owner-v1"
_IDEMPOTENCY_DOMAIN = "hiver-idempotency-payload-v1"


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


class ConversationPersistenceError(ConversationStateError):
    """Raised when persistent storage is locked, corrupted, or unavailable."""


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


def hash_idempotency_payload(message: Any) -> str:
    """Compute a deterministic digest of normalized incoming payload for replay verification."""
    cleaned = sanitize_untrusted_text(message if isinstance(message, str) else "")
    return hashlib.sha256(f"{_IDEMPOTENCY_DOMAIN}:{cleaned}".encode("utf-8")).hexdigest()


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

    def claim_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        lease_expires_at: str,
        expires_at: str,
        now_iso: str,
    ) -> dict[str, Any] | None:
        """Atomically check or claim Turn-1 idempotency key; returns completed snapshot if replayed."""
        return None

    def complete_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        conversation_id: str,
        response_snapshot: dict[str, Any],
        expires_at: str,
    ) -> None:
        """Store completed Turn-1 idempotency response snapshot."""
        return None

    def release_initial_idempotency(self, owner_hash: str, idempotency_key: str) -> None:
        """Release an uncompleted Turn-1 in-flight claim after unexpected failure."""
        return None


class InMemoryConversationStateStore(ConversationStateStore):
    """
    Thread-safe in-memory conversation store for local development and isolated unit tests.

    Not suitable for multi-process or multi-host production deployments because state
    is lost on restart and unshared across workers.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._initial_idempotency: dict[tuple[str, str], dict[str, Any]] = {}

    def claim_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        lease_expires_at: str,
        expires_at: str,
        now_iso: str,
    ) -> dict[str, Any] | None:
        key = (owner_hash, idempotency_key)
        ref = _parse_iso(now_iso) or _utc_now()
        with self._lock:
            existing = self._initial_idempotency.get(key)
            if existing is not None:
                exp_dt = _parse_iso(existing.get("expires_at"))
                if exp_dt is not None and exp_dt <= ref:
                    self._initial_idempotency.pop(key, None)
                    existing = None
            if existing is not None:
                if existing.get("payload_hash") != payload_hash:
                    raise ConversationConflictError(
                        "Idempotency key cannot be reused with a different message."
                    )
                if existing.get("status") == "in_flight":
                    lease_dt = _parse_iso(existing.get("lease_expires_at"))
                    if lease_dt is None or lease_dt > ref:
                        raise ConversationConflictError("Concurrent conversation turn already in progress.")
                elif existing.get("status") == "completed":
                    snap = existing.get("response_snapshot")
                    if isinstance(snap, dict):
                        return copy.deepcopy(snap)
            self._initial_idempotency[key] = {
                "payload_hash": payload_hash,
                "status": "in_flight",
                "conversation_id": None,
                "response_snapshot": None,
                "lease_expires_at": lease_expires_at,
                "expires_at": expires_at,
            }
            return None

    def complete_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        conversation_id: str,
        response_snapshot: dict[str, Any],
        expires_at: str,
    ) -> None:
        with self._lock:
            self._initial_idempotency[(owner_hash, idempotency_key)] = {
                "payload_hash": payload_hash,
                "status": "completed",
                "conversation_id": conversation_id,
                "response_snapshot": copy.deepcopy(response_snapshot),
                "lease_expires_at": expires_at,
                "expires_at": expires_at,
            }

    def release_initial_idempotency(self, owner_hash: str, idempotency_key: str) -> None:
        with self._lock:
            entry = self._initial_idempotency.get((owner_hash, idempotency_key))
            if entry and entry.get("status") == "in_flight":
                self._initial_idempotency.pop((owner_hash, idempotency_key), None)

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
        self._lock = threading.RLock()
        self._init_schema(set_wal=True)

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _connect(self) -> sqlite3.Connection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            METRICS.record_error("persistence_error")
            METRICS.record_conversation_event("persistence_error")
            logger.error(
                "conversation_store_connect_failed request_id=%s error_type=%s",
                get_request_id(),
                type(exc).__name__,
            )
            raise ConversationPersistenceError("Conversation storage is temporarily unavailable.") from exc

    def _create_tables(self, conn: sqlite3.Connection, *, set_wal: bool = False) -> None:
        if set_wal:
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.Error:
                pass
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turn_idempotency (
                owner_hash TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                conversation_id TEXT,
                response_snapshot_json TEXT,
                lease_expires_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (owner_hash, idempotency_key)
            )
            """
        )

    def _init_schema(self, *, set_wal: bool = False) -> None:
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    self._create_tables(conn, set_wal=set_wal)
            except ConversationStateError:
                raise
            except (OSError, sqlite3.Error) as exc:
                METRICS.record_error("persistence_error")
                METRICS.record_conversation_event("persistence_error")
                logger.error(
                    "conversation_store_init_failed request_id=%s error_type=%s",
                    get_request_id(),
                    type(exc).__name__,
                )
                raise ConversationPersistenceError("Conversation storage is temporarily unavailable.") from exc

    def _handle_sqlite_error(self, op_name: str, exc: sqlite3.Error) -> None:
        METRICS.record_error("persistence_error")
        METRICS.record_conversation_event("persistence_error")
        logger.error(
            "conversation_store_error request_id=%s operation=%s error_type=%s",
            get_request_id(),
            op_name,
            type(exc).__name__,
        )
        raise ConversationPersistenceError("Conversation storage is temporarily unavailable.") from exc

    def claim_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        lease_expires_at: str,
        expires_at: str,
        now_iso: str,
    ) -> dict[str, Any] | None:
        ref = _parse_iso(now_iso) or _utc_now()
        with self._lock:
            for attempt in range(2):
                try:
                    with closing(self._connect()) as conn:
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            row = conn.execute(
                                "SELECT payload_hash, status, response_snapshot_json, lease_expires_at, expires_at "
                                "FROM turn_idempotency WHERE owner_hash = ? AND idempotency_key = ?",
                                (owner_hash, idempotency_key),
                            ).fetchone()
                            if row is not None:
                                ex_hash, ex_status, ex_snap_json, ex_lease, ex_exp = row
                                exp_dt = _parse_iso(ex_exp)
                                if exp_dt is not None and exp_dt <= ref:
                                    conn.execute(
                                        "DELETE FROM turn_idempotency WHERE owner_hash = ? AND idempotency_key = ?",
                                        (owner_hash, idempotency_key),
                                    )
                                else:
                                    if ex_hash != payload_hash:
                                        self._safe_rollback(conn)
                                        raise ConversationConflictError(
                                            "Idempotency key cannot be reused with a different message."
                                        )
                                    if ex_status == "in_flight":
                                        lease_dt = _parse_iso(ex_lease)
                                        if lease_dt is None or lease_dt > ref:
                                            self._safe_rollback(conn)
                                            raise ConversationConflictError(
                                                "Concurrent conversation turn already in progress."
                                            )
                                    elif ex_status == "completed" and ex_snap_json:
                                        conn.execute("COMMIT")
                                        try:
                                            parsed = json.loads(ex_snap_json)
                                            if isinstance(parsed, dict):
                                                return parsed
                                        except (ValueError, TypeError):
                                            return None

                            conn.execute(
                                "INSERT OR REPLACE INTO turn_idempotency "
                                "(owner_hash, idempotency_key, payload_hash, status, conversation_id, "
                                "response_snapshot_json, lease_expires_at, expires_at) "
                                "VALUES (?, ?, ?, 'in_flight', NULL, NULL, ?, ?)",
                                (owner_hash, idempotency_key, payload_hash, lease_expires_at, expires_at),
                            )
                            conn.execute("COMMIT")
                            return None
                        except ConversationStateError:
                            raise
                        except sqlite3.OperationalError as exc:
                            self._safe_rollback(conn)
                            if "no such table" in str(exc).lower() and attempt == 0:
                                self._create_tables(conn)
                                continue
                            self._handle_sqlite_error("claim_initial_idempotency", exc)
                        except sqlite3.Error as exc:
                            self._safe_rollback(conn)
                            self._handle_sqlite_error("claim_initial_idempotency", exc)
                except ConversationStateError:
                    raise
                except sqlite3.Error as exc:
                    self._handle_sqlite_error("claim_initial_idempotency", exc)
        return None

    def complete_initial_idempotency(
        self,
        owner_hash: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        conversation_id: str,
        response_snapshot: dict[str, Any],
        expires_at: str,
    ) -> None:
        snap_json = json.dumps(response_snapshot, ensure_ascii=True)
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        conn.execute(
                            "INSERT OR REPLACE INTO turn_idempotency "
                            "(owner_hash, idempotency_key, payload_hash, status, conversation_id, "
                            "response_snapshot_json, lease_expires_at, expires_at) "
                            "VALUES (?, ?, ?, 'completed', ?, ?, ?, ?)",
                            (
                                owner_hash,
                                idempotency_key,
                                payload_hash,
                                conversation_id,
                                snap_json,
                                expires_at,
                                expires_at,
                            ),
                        )
                        conn.execute("COMMIT")
                    except sqlite3.Error as exc:
                        self._safe_rollback(conn)
                        self._handle_sqlite_error("complete_initial_idempotency", exc)
            except ConversationStateError:
                raise
            except sqlite3.Error as exc:
                self._handle_sqlite_error("complete_initial_idempotency", exc)

    def release_initial_idempotency(self, owner_hash: str, idempotency_key: str) -> None:
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        conn.execute(
                            "DELETE FROM turn_idempotency "
                            "WHERE owner_hash = ? AND idempotency_key = ? AND status = 'in_flight'",
                            (owner_hash, idempotency_key),
                        )
                        conn.execute("COMMIT")
                    except sqlite3.Error:
                        self._safe_rollback(conn)
            except ConversationStateError:
                pass

    def create(self, state: dict[str, Any]) -> dict[str, Any]:
        validated = _validate_state_structure(state)
        payload = json.dumps(validated, ensure_ascii=True)
        with self._lock:
            for attempt in range(2):
                try:
                    with closing(self._connect()) as conn:
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            conn.execute(
                                "INSERT INTO conversations (conversation_id, status, version, expires_at, state_json) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    validated["conversation_id"],
                                    validated["status"],
                                    validated["version"],
                                    validated["expires_at"],
                                    payload,
                                ),
                            )
                            conn.execute("COMMIT")
                            return copy.deepcopy(validated)
                        except sqlite3.IntegrityError as exc:
                            self._safe_rollback(conn)
                            raise ConversationConflictError("Conversation already exists.") from exc
                        except sqlite3.OperationalError as exc:
                            self._safe_rollback(conn)
                            if "no such table" in str(exc).lower() and attempt == 0:
                                self._create_tables(conn)
                                continue
                            self._handle_sqlite_error("create", exc)
                        except sqlite3.Error as exc:
                            self._safe_rollback(conn)
                            self._handle_sqlite_error("create", exc)
                except ConversationStateError:
                    raise
                except sqlite3.Error as exc:
                    self._handle_sqlite_error("create", exc)
        return copy.deepcopy(validated)

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        if not isinstance(conversation_id, str) or not CONVERSATION_ID_RE.match(conversation_id):
            return None
        with self._lock:
            for attempt in range(2):
                try:
                    with closing(self._connect()) as conn:
                        row = conn.execute(
                            "SELECT state_json FROM conversations WHERE conversation_id = ?",
                            (conversation_id,),
                        ).fetchone()
                    break
                except sqlite3.OperationalError as exc:
                    if "no such table" in str(exc).lower() and attempt == 0:
                        self._init_schema()
                        continue
                    self._handle_sqlite_error("get", exc)
                except sqlite3.Error as exc:
                    self._handle_sqlite_error("get", exc)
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
            for attempt in range(2):
                try:
                    with closing(self._connect()) as conn:
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            existing = conn.execute(
                                "SELECT version FROM conversations WHERE conversation_id = ?",
                                (conversation_id,),
                            ).fetchone()
                            if existing is None:
                                self._safe_rollback(conn)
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
                                self._safe_rollback(conn)
                                raise ConversationConflictError("Concurrent conversation update conflict detected.")
                            conn.execute("COMMIT")
                            return copy.deepcopy(validated)
                        except ConversationStateError:
                            raise
                        except sqlite3.OperationalError as exc:
                            self._safe_rollback(conn)
                            if "no such table" in str(exc).lower() and attempt == 0:
                                self._create_tables(conn)
                                continue
                            self._handle_sqlite_error("update", exc)
                        except sqlite3.Error as exc:
                            self._safe_rollback(conn)
                            self._handle_sqlite_error("update", exc)
                except ConversationStateError:
                    raise
                except sqlite3.Error as exc:
                    self._handle_sqlite_error("update", exc)
        return copy.deepcopy(validated)

    def expire_stale(self, *, now: datetime | None = None) -> int:
        ref = _utc_now(now)
        ref_iso = ref.isoformat()
        count = 0
        with self._lock:
            try:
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
                                rec["in_flight"] = None
                                conn.execute(
                                    "UPDATE conversations SET status = 'expired', version = ?, state_json = ? "
                                    "WHERE conversation_id = ? AND version = ?",
                                    (rec["version"], json.dumps(rec, ensure_ascii=True), cid, version),
                                )
                                count += 1
                        conn.execute("DELETE FROM turn_idempotency WHERE expires_at <= ?", (ref_iso,))
                        conn.execute("COMMIT")
                    except sqlite3.OperationalError as exc:
                        self._safe_rollback(conn)
                        if "no such table" in str(exc).lower():
                            self._create_tables(conn)
                            return 0
                        self._handle_sqlite_error("expire_stale", exc)
                    except sqlite3.Error as exc:
                        self._safe_rollback(conn)
                        self._handle_sqlite_error("expire_stale", exc)
            except ConversationStateError:
                raise
            except sqlite3.Error as exc:
                self._handle_sqlite_error("expire_stale", exc)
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
            updated["in_flight"] = None
            try:
                saved = self.store.update(
                    state["conversation_id"],
                    updated,
                    expected_version=state["version"],
                )
                METRICS.record_conversation_event("expired")
                return saved
            except ConversationConflictError:
                latest = self.store.get(state["conversation_id"])
                if latest is not None:
                    return latest
        return state

    @staticmethod
    def _is_active_in_flight(state: dict[str, Any], ref: datetime) -> bool:
        flight = state.get("in_flight")
        if not isinstance(flight, dict):
            return False
        lease_dt = _parse_iso(flight.get("lease_expires_at"))
        return lease_dt is None or lease_dt > ref

    def claim_initial_idempotency(
        self,
        *,
        owner_id: str | None,
        idempotency_key: str | None,
        incoming_message: str,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        if not idempotency_key or not isinstance(idempotency_key, str) or not idempotency_key.strip():
            return None
        ref = _utc_now(now)
        owner_hash = hash_owner_id(owner_id)
        payload_hash = hash_idempotency_payload(incoming_message)
        lease_exp = (ref + timedelta(seconds=DEFAULT_IN_FLIGHT_LEASE_SECONDS)).isoformat()
        exp = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        cached = self.store.claim_initial_idempotency(
            owner_hash,
            idempotency_key.strip(),
            payload_hash=payload_hash,
            lease_expires_at=lease_exp,
            expires_at=exp,
            now_iso=ref.isoformat(),
        )
        if cached is not None:
            METRICS.record_conversation_event("idempotent_replay")
        return cached

    def complete_initial_idempotency(
        self,
        *,
        owner_id: str | None,
        idempotency_key: str | None,
        incoming_message: str,
        conversation_id: str,
        response_snapshot: dict[str, Any],
        now: datetime | None = None,
    ) -> None:
        if not idempotency_key or not isinstance(idempotency_key, str) or not idempotency_key.strip():
            return
        ref = _utc_now(now)
        exp = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        self.store.complete_initial_idempotency(
            hash_owner_id(owner_id),
            idempotency_key.strip(),
            payload_hash=hash_idempotency_payload(incoming_message),
            conversation_id=conversation_id,
            response_snapshot=response_snapshot,
            expires_at=exp,
        )

    def release_initial_idempotency(self, *, owner_id: str | None, idempotency_key: str | None) -> None:
        if not idempotency_key or not isinstance(idempotency_key, str) or not idempotency_key.strip():
            return
        self.store.release_initial_idempotency(hash_owner_id(owner_id), idempotency_key.strip())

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
            "last_idempotency_payload_hash": None,
            "last_response_snapshot": None,
            "in_flight": None,
            "created_at": ref.isoformat(),
            "updated_at": ref.isoformat(),
            "expires_at": expires.isoformat(),
        }
        created = self.store.create(state)
        METRICS.record_conversation_event("created")
        return created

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
        enforce_single_flight: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """
        Validate ownership, expiration, message limits, and concurrency for a continuation turn.

        Returns `(updated_state, cached_snapshot_if_duplicate)`.
        """
        ref = _utc_now(now)
        state = self.get_conversation(conversation_id, owner_id=owner_id, now=ref)
        payload_hash = hash_idempotency_payload(incoming_message)
        clean_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None

        if state["status"] == "expired":
            raise ConversationExpiredError("This support conversation has expired. Please start a new request.")

        if clean_idem and state.get("last_idempotency_key") == clean_idem:
            prior_hash = state.get("last_idempotency_payload_hash")
            if prior_hash and not secrets.compare_digest(str(prior_hash), payload_hash):
                METRICS.record_conversation_event("conflict")
                raise ConversationConflictError("Idempotency key cannot be reused with a different message.")
            cached = state.get("last_response_snapshot")
            if isinstance(cached, dict):
                METRICS.record_conversation_event("idempotent_replay")
                return state, copy.deepcopy(cached)

        if clean_idem and self._is_active_in_flight(state, ref):
            flight_idem = (state.get("in_flight") or {}).get("idempotency_key")
            if flight_idem == clean_idem:
                METRICS.record_conversation_event("conflict")
                raise ConversationConflictError("Concurrent conversation turn already in progress.")

        if state["status"] in TERMINAL_STATES:
            raise ConversationClosedError(
                f"Conversation is already {state['status']} and cannot accept further turns."
            )

        if enforce_single_flight and self._is_active_in_flight(state, ref):
            METRICS.record_conversation_event("conflict")
            raise ConversationConflictError("Concurrent conversation update conflict detected.")

        reclaiming_stale_flight = isinstance(state.get("in_flight"), dict) and not self._is_active_in_flight(state, ref)
        effective_count = int(state.get("message_count", 1))
        if reclaiming_stale_flight:
            effective_count = max(1, effective_count - 1)

        if effective_count >= self.max_messages:
            closed = copy.deepcopy(state)
            closed["status"] = "escalated"
            closed["resolution_reason"] = "Maximum conversation message limit exceeded; routed to human support."
            closed["pending_clarification"] = None
            closed["in_flight"] = None
            closed["version"] += 1
            closed["updated_at"] = ref.isoformat()
            self.store.update(conversation_id, closed, expected_version=state["version"])
            METRICS.record_conversation_event("limit_escalated")
            raise ConversationLimitError("Conversation message limit exceeded.")

        if not sanitize_untrusted_text(incoming_message):
            raise ConversationStateError("Follow-up message cannot be empty.")

        # Atomically claim this turn slot via optimistic version increment
        next_state = copy.deepcopy(state)
        next_state["message_count"] = effective_count + 1
        next_state["version"] = int(state["version"]) + 1
        next_state["updated_at"] = ref.isoformat()
        next_state["expires_at"] = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        if enforce_single_flight:
            next_state["in_flight"] = {
                "token": secrets.token_hex(12),
                "idempotency_key": clean_idem,
                "payload_hash": payload_hash,
                "started_at": ref.isoformat(),
                "lease_expires_at": (ref + timedelta(seconds=DEFAULT_IN_FLIGHT_LEASE_SECONDS)).isoformat(),
            }
        else:
            next_state["in_flight"] = None
        saved = self.store.update(
            conversation_id,
            next_state,
            expected_version=state["version"],
        )
        return saved, None

    def abort_turn(
        self,
        conversation_id: str,
        *,
        expected_version: int,
        now: datetime | None = None,
    ) -> None:
        """Best-effort rollback of message_count and in-flight lease if processing failed mid-turn."""
        ref = _utc_now(now)
        try:
            current = self.store.get(conversation_id)
            if current is None or current.get("version") != expected_version:
                return
            if current.get("status") in TERMINAL_STATES:
                return
            reverted = copy.deepcopy(current)
            reverted["message_count"] = max(1, int(current.get("message_count", 1)) - 1)
            reverted["in_flight"] = None
            reverted["version"] = int(current["version"]) + 1
            reverted["updated_at"] = ref.isoformat()
            self.store.update(conversation_id, reverted, expected_version=expected_version)
        except ConversationStateError:
            pass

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
            METRICS.record_conversation_event("conflict")
            raise ConversationConflictError("Concurrent conversation update conflict detected.")
        if target_status not in ALLOWED_TRANSITIONS.get(current["status"], frozenset()):
            raise InvalidConversationTransitionError(
                f"Invalid state transition from {current['status']!r} to {target_status!r}."
            )

        next_state = copy.deepcopy(current)
        next_state.update(updates)
        next_state["in_flight"] = None
        next_state["status"] = target_status
        next_state["version"] = int(current["version"]) + 1
        next_state["updated_at"] = ref.isoformat()
        next_state["expires_at"] = (ref + timedelta(seconds=self.ttl_seconds)).isoformat()
        saved = self.store.update(
            conversation_id,
            next_state,
            expected_version=expected_version,
        )
        METRICS.record_conversation_event(target_status)
        if next_state.get("topic_changed"):
            METRICS.record_conversation_event("topic_changed")
        return saved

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
        idempotency_payload_hash: str | None = None,
        response_snapshot: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = self.store.get(conversation_id)
        if current is None:
            raise ConversationNotFoundOrAccessError("Conversation not found or inaccessible.")
        next_rounds = int(current.get("clarification_rounds", 0)) + 1
        clean_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        updates: dict[str, Any] = {
            "clarification_rounds": next_rounds,
            "pending_clarification": {
                "type": str(clarification_type),
                "question": sanitize_untrusted_text(question, max_length=400),
                "source_kb_id": source_kb_id,
            },
            "last_idempotency_key": clean_idem,
            "last_idempotency_payload_hash": idempotency_payload_hash if clean_idem else None,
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
        idempotency_payload_hash: str | None = None,
        response_snapshot: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        if final_status not in {"resolved", "escalated"}:
            raise InvalidConversationTransitionError("final_status must be 'resolved' or 'escalated'.")
        clean_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        updates: dict[str, Any] = {
            "pending_clarification": None,
            "resolution_reason": str(resolution_reason)[:300],
            "topic_changed": bool(topic_changed),
            "last_idempotency_key": clean_idem,
            "last_idempotency_payload_hash": idempotency_payload_hash if clean_idem else None,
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
