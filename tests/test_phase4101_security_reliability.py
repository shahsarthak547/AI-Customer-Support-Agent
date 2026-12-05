"""Phase 4.10.1 Backend Security, Concurrency, Failure-Handling & Observability Tests."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

from app.api.main import app, limiter
from app.api.schemas import SupportResponse
from app.api.service import SupportAgentService
from src.agent.conversation_state import (
    ConversationConflictError,
    ConversationPersistenceError,
    ConversationStateManager,
    SQLiteConversationStateStore,
    hash_owner_id,
)
from src.agent.observability import METRICS
from src.knowledge.knowledge_search import load_knowledge, search_knowledge
from tests.test_battery_phase410_clarification_flow import _make_service


@pytest.fixture(autouse=True)
def _clean_limiter_and_metrics():
    limiter.reset()
    METRICS.reset()
    yield
    limiter.reset()
    METRICS.reset()


# ---------------------------------------------------------------------------
# Part A — Security Hardening Tests
# ---------------------------------------------------------------------------


def test_auth_rejects_whitespace_env_oversized_and_control_char_keys(monkeypatch):
    monkeypatch.setenv("API_KEY", "   ")
    with TestClient(app) as client:
        r_cfg = client.get("/api/v1/intents", headers={"X-API-Key": "   "})
    assert r_cfg.status_code == 503
    assert "X-Request-ID" in r_cfg.headers

    monkeypatch.setenv("API_KEY", "super-secret-api-key")
    with TestClient(app) as client:
        for bad_key in ("   ", "x" * 257, "bad\nkey", "wrong-key"):
            r = client.get("/api/v1/intents", headers={"X-API-Key": bad_key})
            assert r.status_code == 401
            assert "X-Request-ID" in r.headers
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("X-Frame-Options") == "DENY"
            assert r.headers.get("Cache-Control") == "no-store"

        ok = client.get("/api/v1/intents", headers={"X-API-Key": "super-secret-api-key"})
        assert ok.status_code == 200


def test_request_size_and_identifier_and_owner_header_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(tmp_path / "sec.db"))
    svc = _make_service()

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc

            # Oversized body (> 16 KB) rejected cleanly before Pydantic parsing
            oversized = json.dumps({"message": "hello", "padding": "A" * 20000})
            r_big = client.post(
                "/api/v1/support",
                content=oversized,
                headers={"X-API-Key": "test-secret", "Content-Type": "application/json"},
            )
            assert r_big.status_code == 413
            assert "X-Request-ID" in r_big.headers

            # Blank or control-char identifiers rejected cleanly
            for bad_payload in (
                {"message": "hello", "conversation_id": "   "},
                {"message": "hello", "owner_id": "bad\nowner"},
                {"message": "hello", "idempotency_key": "   "},
            ):
                r_bad = client.post(
                    "/api/v1/support/conversations",
                    json=bad_payload,
                    headers={"X-API-Key": "test-secret"},
                )
                assert r_bad.status_code == 422

            # Blank / oversized / control-char X-Conversation-Owner header rejected 400
            for bad_hdr in ("   ", "o" * 129, "bad\rowner"):
                r_hdr = client.post(
                    "/api/v1/support/conversations",
                    json={"message": "hello"},
                    headers={"X-API-Key": "test-secret", "X-Conversation-Owner": bad_hdr},
                )
                assert r_hdr.status_code == 400

            # Conflicting body owner_id vs X-Conversation-Owner header rejected 400
            r_conflict_owner = client.post(
                "/api/v1/support/conversations",
                json={"message": "hello", "owner_id": "owner-a"},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "owner-b"},
            )
            assert r_conflict_owner.status_code == 400
            assert "Conflicting" in r_conflict_owner.json()["detail"]


def test_cors_hardening_and_uniform_404_anti_enumeration(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(tmp_path / "cors.db"))
    svc = _make_service()

    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app) as client:
            app.state.agent_service = svc

            preflight_ok = client.options(
                "/api/v1/support",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert preflight_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
            assert preflight_ok.headers.get("access-control-allow-credentials") != "true"

            preflight_bad = client.options(
                "/api/v1/support",
                headers={
                    "Origin": "https://untrusted.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert "access-control-allow-origin" not in preflight_bad.headers

            # Malformed vs non-existent conversation ID both return uniform 404
            r_malformed = client.post(
                "/api/v1/support/conversations",
                json={"message": "iPhone 16", "conversation_id": "../etc/passwd"},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "u1"},
            )
            r_missing = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "iPhone 16",
                    "conversation_id": "conv_missing_0000000000000000000000",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "u1"},
            )
            assert r_malformed.status_code == 404
            assert r_missing.status_code == 404
            assert r_malformed.json() == r_missing.json()


# ---------------------------------------------------------------------------
# Part B — Conversation Persistence, Concurrency & Idempotency Tests
# ---------------------------------------------------------------------------


def test_sqlite_persistence_survives_fastapi_restart(monkeypatch, tmp_path):
    db_file = tmp_path / "restart.db"
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(db_file))

    svc1 = _make_service()
    svc1.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client1:
            app.state.agent_service = svc1
            r1 = client1.post(
                "/api/v1/support/conversations",
                json={"message": "My Apple device battery is draining very quickly."},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "restart-owner"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["awaiting_clarification"] is True
            cid = d1["conversation_id"]

    # Simulated worker restart: fresh service + fresh TestClient pointing at same SQLite file
    svc2 = _make_service()
    svc2.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))
    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client2:
            app.state.agent_service = svc2
            r2 = client2.post(
                "/api/v1/support/conversations",
                json={"message": "It's an iPhone 16.", "conversation_id": cid},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "restart-owner"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["decision"] == "auto_handle"
            assert d2["clarification_resolved"] is True
            assert d2["conversation_status"] == "resolved"


def test_concurrent_turns_same_conversation_single_flight_race(monkeypatch, tmp_path):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "race.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t1 = svc.process_turn(
            "My Apple device battery is draining very quickly.",
            owner_id="race-user",
        )
    cid = t1["conversation_id"]
    assert t1["awaiting_clarification"] is True

    entered_process = threading.Event()
    release_process = threading.Event()
    orig_process = svc.process

    def _slow_process(msg: str):
        if "iPhone 15" in msg:
            entered_process.set()
            release_process.wait(timeout=3.0)
        return orig_process(msg)

    outcomes: list[str] = []

    def _run_turn_1():
        with patch.object(svc, "process", side_effect=_slow_process):
            res = svc.process_turn("It's an iPhone 15.", conversation_id=cid, owner_id="race-user")
            outcomes.append(res["conversation_status"])

    def _run_turn_2():
        assert entered_process.wait(timeout=3.0)
        try:
            svc.process_turn("Actually it's an iPad.", conversation_id=cid, owner_id="race-user")
            outcomes.append("unexpected_success")
        except ConversationConflictError:
            outcomes.append("conflict")
        finally:
            release_process.set()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_turn_1)
            f2 = pool.submit(_run_turn_2)
            f1.result(timeout=5.0)
            f2.result(timeout=5.0)

    assert sorted(outcomes) == ["conflict", "resolved"]
    final_rec = svc.get_conversation_manager().get_conversation(cid, owner_id="race-user")
    assert final_rec["message_count"] == 2
    assert final_rec["in_flight"] is None


def test_turn1_and_followup_idempotency_replay_and_payload_mismatch(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "idem.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc

            # Turn 1 replay with same idempotency_key + same payload returns exact same conversation_id
            r1a = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "My Apple device battery is draining very quickly.",
                    "idempotency_key": "turn1-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            r1b = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "My Apple device battery is draining very quickly.",
                    "idempotency_key": "turn1-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            assert r1a.status_code == 200
            assert r1b.status_code == 200
            assert r1a.json()["conversation_id"] == r1b.json()["conversation_id"]

            # Turn 1 reuse of same idempotency_key with DIFFERENT message is rejected 409
            r1_mismatch = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "Completely different issue",
                    "idempotency_key": "turn1-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            assert r1_mismatch.status_code == 409

            cid = r1a.json()["conversation_id"]

            # Turn 2 replay returns cached snapshot, while payload mismatch with same key is blocked 409
            r2a = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "It's an iPhone 16.",
                    "conversation_id": cid,
                    "idempotency_key": "turn2-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            assert r2a.status_code == 200
            assert r2a.json()["conversation_status"] == "resolved"

            r2_replay = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "It's an iPhone 16.",
                    "conversation_id": cid,
                    "idempotency_key": "turn2-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            assert r2_replay.status_code == 200
            assert r2_replay.json() == r2a.json()

            # Reusing turn2-idem with a hazard/different message MUST NOT return cached auto-handle
            r2_mismatch = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "Actually my charging port is smoking",
                    "conversation_id": cid,
                    "idempotency_key": "turn2-idem",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "idem-user"},
            )
            assert r2_mismatch.status_code == 409


def test_aborted_turn_rollback_preserves_message_count_and_allows_retry(monkeypatch, tmp_path):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "abort.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t1 = svc.process_turn("My Apple device battery is draining very quickly.", owner_id="u-abort")
    cid = t1["conversation_id"]

    with patch.object(svc, "process", side_effect=RuntimeError("unexpected downstream error")):
        with pytest.raises(RuntimeError):
            svc.process_turn("It's an iPhone 15.", conversation_id=cid, owner_id="u-abort")

    rec_after_fail = svc.get_conversation_manager().get_conversation(cid, owner_id="u-abort")
    assert rec_after_fail["message_count"] == 1
    assert rec_after_fail["status"] == "awaiting_clarification"
    assert rec_after_fail["in_flight"] is None

    # Subsequent retry succeeds cleanly without hitting inflated count or stuck lock
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t2 = svc.process_turn("It's an iPhone 15.", conversation_id=cid, owner_id="u-abort")
    assert t2["conversation_status"] == "resolved"
    assert t2["turn_number"] == 2


def test_http_ttl_expiration_and_non_leaking_error_details(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "ttl_http.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(
        store=SQLiteConversationStateStore(db_file),
        ttl_seconds=60,
    )

    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t1 = svc.process_turn(
            "My Apple device battery is draining very quickly.",
            owner_id="ttl-http-user",
            now=t0,
        )
    cid = t1["conversation_id"]

    # Force expires_at into the past relative to current UTC wall clock
    mgr = svc.get_conversation_manager()
    rec = mgr.store.get(cid)
    assert rec is not None
    rec["expires_at"] = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
    mgr.store.update(cid, rec, expected_version=rec["version"])

    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app) as client:
            app.state.agent_service = svc
            r_exp = client.post(
                "/api/v1/support/conversations",
                json={"message": "It's an iPhone 16.", "conversation_id": cid},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "ttl-http-user"},
            )
            assert r_exp.status_code == 410
            assert "expired" in r_exp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Part C — Failure Handling Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ollama_behavior",
    [
        requests.ConnectionError("ollama offline"),
        requests.Timeout("ollama timed out"),
        "invalid_json",
        "unsafe_text",
    ],
)
def test_ollama_failures_and_invalid_output_preserve_safety_and_grounding(monkeypatch, ollama_behavior):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    class _FakeResponse:
        def __init__(self, mode: str):
            self._mode = mode

        def raise_for_status(self):
            return None

        def json(self):
            if self._mode == "invalid_json":
                raise ValueError("malformed json")
            return {
                "response": "INTRO: Tap Settings > General > Reset and visit https://bad.example\nCLOSING: Call @fakehandle."
            }

    if isinstance(ollama_behavior, Exception):
        post_patch = patch("src.agent.generate_response.requests.post", side_effect=ollama_behavior)
    else:
        post_patch = patch("src.agent.generate_response.requests.post", return_value=_FakeResponse(ollama_behavior))

    with (
        post_patch,
        patch("app.api.service.validate_response", wraps=__import__("app.api.service", fromlist=["validate_response"]).validate_response) as val_spy,
        patch("app.api.service.validate_grounding", wraps=__import__("app.api.service", fromlist=["validate_grounding"]).validate_grounding) as grd_spy,
    ):
        res = svc.process("My iPhone 16 battery is draining very quickly.")

    assert res["decision"] == "auto_handle"
    assert "1. Open Settings and tap Battery." in res["response"]
    assert "https://bad.example" not in res["response"]
    assert "@fakehandle" not in res["response"]
    assert val_spy.called
    assert grd_spy.called


def test_sqlite_deleted_corrupted_and_locked_fail_safely(monkeypatch, tmp_path):
    db_file = tmp_path / "fail.db"
    store = SQLiteConversationStateStore(db_file)
    mgr = ConversationStateManager(store=store)
    created = mgr.create_conversation(original_customer_message="Battery drains fast", owner_id="u1")

    # Simulate DB deleted mid-run -> auto-recovers table schema without crashing
    db_file.unlink()
    wal = Path(str(db_file) + "-wal")
    shm = Path(str(db_file) + "-shm")
    if wal.exists():
        wal.unlink()
    if shm.exists():
        shm.unlink()
    assert store.get(created["conversation_id"]) is None
    recreated = mgr.create_conversation(original_customer_message="Battery drains fast", owner_id="u1")
    assert recreated["conversation_id"].startswith("conv_")

    # Corrupted DB file -> ConversationPersistenceError mapped to HTTP 503 without leaking file paths
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"NOT_A_VALID_SQLITE_HEADER_BYTES_12345")
    with pytest.raises(ConversationPersistenceError):
        SQLiteConversationStateStore(corrupt_db)

    monkeypatch.setenv("API_KEY", "test-secret")
    svc = _make_service()
    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch.object(svc, "get_conversation_manager", side_effect=ConversationPersistenceError("locked")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc
            r_503 = client.post(
                "/api/v1/support/conversations",
                json={"message": "My Apple device battery drains fast"},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "u1"},
            )
    assert r_503.status_code == 503
    assert "sqlite" not in r_503.json()["detail"].lower()
    assert str(tmp_path) not in r_503.json()["detail"]


def test_missing_or_corrupt_model_and_malformed_kb_fail_closed(monkeypatch, tmp_path):
    # 1. Missing model artifact keeps FastAPI alive (/health 200, /ready 503, /api/v1/support 503)
    monkeypatch.setenv("API_KEY", "test-secret")
    missing_model = tmp_path / "missing_intent.joblib"
    with patch("app.api.service.MODEL_PATH", missing_model):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 503
            r_sup = client.post(
                "/api/v1/support",
                json={"message": "My iPhone battery drains quickly"},
                headers={"X-API-Key": "test-secret"},
            )
            assert r_sup.status_code == 503

    # 2. Corrupt/NaN classifier output fails closed to human_escalation in process()
    svc = _make_service()
    with patch.object(svc, "classify", return_value=("battery_charging", math.nan)):
        res_nan = svc.process("My iPhone 16 battery drains fast.")
    assert res_nan["decision"] == "human_escalation"
    assert res_nan["response"] is None

    # 3. Malformed KB JSON / malformed KB entries handled safely without KeyError crash
    malformed_kb_file = tmp_path / "bad_kb.json"
    malformed_kb_file.write_text(
        json.dumps(
            {
                "entries": [
                    {"verification_status": "verified"},  # missing id/topic/guidance
                    {
                        "id": "GOOD-1",
                        "product": "iPhone",
                        "intent": "battery_charging",
                        "topic": "Battery drain",
                        "keywords": ["battery drain"],
                        "guidance": ["Open Settings and tap Battery."],
                        "source": "Apple Support",
                        "verification_status": "verified",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    with patch("src.knowledge.knowledge_search.KNOWLEDGE_PATH", malformed_kb_file):
        kb = load_knowledge()
    assert len(kb["entries"]) == 1
    assert search_knowledge("battery drain", {"entries": [{"verification_status": "verified"}], "vectorizer": kb["vectorizer"], "matrix": kb["matrix"]}) == []

    # Missing/broken knowledge during process() forces safe escalation
    with patch.object(svc, "retrieve_knowledge", side_effect=RuntimeError("kb corrupt")):
        res_kb_fail = svc.process("My iPhone 16 battery drains quickly.")
    assert res_kb_fail["decision"] == "human_escalation"
    assert res_kb_fail["response"] is None


def test_malformed_json_and_unhandled_route_exception_return_safe_json_with_request_id(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    svc = _make_service()
    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.agent_service = svc

            r_bad_json = client.post(
                "/api/v1/support",
                content=b"{not-valid-json",
                headers={"X-API-Key": "test-secret", "Content-Type": "application/json"},
            )
            assert r_bad_json.status_code == 422
            assert "X-Request-ID" in r_bad_json.headers

            with patch.object(svc, "classify", side_effect=RuntimeError("INTERNAL_SECRET_DB_TRACE")):
                r_500 = client.post(
                    "/api/v1/classify",
                    json={"message": "My iPhone battery drains fast"},
                    headers={"X-API-Key": "test-secret"},
                )
            assert r_500.status_code == 500
            assert "INTERNAL_SECRET_DB_TRACE" not in r_500.text
            assert r_500.json() == {"detail": "Classification failed. Please try again."}
            assert "X-Request-ID" in r_500.headers
            assert r_500.headers.get("X-Content-Type-Options") == "nosniff"


# ---------------------------------------------------------------------------
# Part D — Observability & PII Protection Tests
# ---------------------------------------------------------------------------


def test_observability_request_id_metrics_and_no_pii_in_logs(monkeypatch, tmp_path, caplog):
    secret_api_key = "SUPER_SECRET_API_KEY_DO_NOT_LOG"
    secret_owner = "RAW_CUSTOMER_OWNER_SECRET_991"
    secret_msg = "PII_CANARY_JOHN_DOE_4085550199 battery drains fast"
    owner_digest = hash_owner_id(secret_owner)

    monkeypatch.setenv("API_KEY", secret_api_key)
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    db_file = tmp_path / "obs.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    with (
        caplog.at_level(logging.INFO),
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc

            r1 = client.post(
                "/api/v1/support/conversations",
                json={"message": secret_msg, "idempotency_key": "obs-k1"},
                headers={
                    "X-API-Key": secret_api_key,
                    "X-Conversation-Owner": secret_owner,
                    "X-Request-ID": "req-audit-4101",
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-Request-ID"] == "req-audit-4101"

            # Unsafe X-Request-ID header must be sanitized / replaced with UUID4
            r_unauth = client.post(
                "/api/v1/support/conversations",
                json={"message": secret_msg},
                headers={"X-API-Key": "wrong-key", "X-Request-ID": "bad\nreq id!"},
            )
            assert r_unauth.status_code == 401
            assert r_unauth.headers["X-Request-ID"] != "bad\nreq id!"

            # Duplicate replay
            r_replay = client.post(
                "/api/v1/support/conversations",
                json={"message": secret_msg, "idempotency_key": "obs-k1"},
                headers={
                    "X-API-Key": secret_api_key,
                    "X-Conversation-Owner": secret_owner,
                    "X-Request-ID": "req-audit-4102",
                },
            )
            assert r_replay.status_code == 200

    snap = svc.get_observability_snapshot()
    assert snap["http_requests"].get("/api/v1/support/conversations:200", 0) >= 2
    assert snap["http_requests"].get("/api/v1/support/conversations:401", 0) == 1
    assert snap["errors_by_category"].get("auth_invalid", 0) == 1
    assert snap["conversation_events"].get("created", 0) >= 1
    assert snap["conversation_events"].get("idempotent_replay", 0) >= 1
    assert snap["shadow_metrics"].get("mode_shadow", 0) >= 1
    assert "/api/v1/support/conversations" in snap["avg_latency_ms"]

    # Logs carry request_id correlation and expose ZERO sensitive values
    assert "request_id=req-audit-4101" in caplog.text
    assert secret_api_key not in caplog.text
    assert secret_owner not in caplog.text
    assert owner_digest not in caplog.text
    assert "PII_CANARY_JOHN_DOE" not in caplog.text
    assert "4085550199" not in caplog.text



# ---------------------------------------------------------------------------
# Phase 4.10.1 Independent Verification Pass — Additional Edge-Case Tests
# ---------------------------------------------------------------------------


def test_idempotency_concurrent_same_key_and_crash_recovery(monkeypatch, tmp_path):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "idem_conc.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))

    entered = threading.Event()
    release = threading.Event()
    orig_process = svc.process
    exec_count = 0
    exec_lock = threading.Lock()

    def _tracked_process(msg: str):
        nonlocal exec_count
        with exec_lock:
            exec_count += 1
        entered.set()
        release.wait(timeout=3.0)
        return orig_process(msg)

    t1_outcomes: list[str] = []

    def _turn1_worker(wait_for_entry: bool):
        if wait_for_entry:
            assert entered.wait(timeout=3.0)
        try:
            with patch.object(svc, "process", side_effect=_tracked_process):
                r = svc.process_turn(
                    "My Apple device battery is draining very quickly.",
                    owner_id="u-conc-idem",
                    idempotency_key="same-k1",
                )
            t1_outcomes.append(r["conversation_id"])
        except ConversationConflictError:
            t1_outcomes.append("conflict")
        finally:
            release.set()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_turn1_worker, False)
            f2 = pool.submit(_turn1_worker, True)
            f1.result(timeout=5.0)
            f2.result(timeout=5.0)

    assert exec_count == 1
    assert "conflict" in t1_outcomes
    created_ids = [o for o in t1_outcomes if o.startswith("conv_")]
    assert len(created_ids) == 1
    cid = created_ids[0]

    # Same key + same payload replay must NOT execute svc.process again
    with (
        patch.object(svc, "process", side_effect=AssertionError("should not re-execute")),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        replayed = svc.process_turn(
            "My Apple device battery is draining very quickly.",
            owner_id="u-conc-idem",
            idempotency_key="same-k1",
        )
    assert replayed["conversation_id"] == cid

    # Failed Turn 1 releases incomplete claim so retry succeeds
    with patch.object(svc, "process", side_effect=RuntimeError("transient error")):
        with pytest.raises(RuntimeError):
            svc.process_turn(
                "My Apple device battery is draining very quickly.",
                owner_id="u-conc-idem",
                idempotency_key="retry-after-fail",
            )
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        ok_after_fail = svc.process_turn(
            "My Apple device battery is draining very quickly.",
            owner_id="u-conc-idem",
            idempotency_key="retry-after-fail",
        )
    assert ok_after_fail["conversation_id"].startswith("conv_")

    # Simulated SIGKILL between claim & completion (expired in_flight row in turn_idempotency)
    t_base = datetime.now(timezone.utc)
    mgr = svc.get_conversation_manager()
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO turn_idempotency "
            "(owner_hash, idempotency_key, payload_hash, status, conversation_id, "
            "response_snapshot_json, lease_expires_at, expires_at) "
            "VALUES (?, ?, ?, 'in_flight', NULL, NULL, ?, ?)",
            (
                hash_owner_id("u-conc-idem"),
                "crashed-k1",
                __import__("src.agent.conversation_state", fromlist=["hash_idempotency_payload"]).hash_idempotency_payload(
                    "My iPhone 16 battery drains fast."
                ),
                (t_base - timedelta(seconds=10)).isoformat(),
                (t_base + timedelta(minutes=10)).isoformat(),
            ),
        )
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        recovered = svc.process_turn(
            "My iPhone 16 battery drains fast.",
            owner_id="u-conc-idem",
            idempotency_key="crashed-k1",
            now=t_base,
        )
    assert recovered["conversation_status"] == "resolved"


def test_concurrent_different_keys_and_stale_lease_reclaim_and_abort_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    db_file = tmp_path / "lease.db"
    svc = _make_service()
    svc.conversation_manager = ConversationStateManager(store=SQLiteConversationStateStore(db_file))
    mgr = svc.get_conversation_manager()

    # 1. Two concurrent Turn 2 requests with DIFFERENT idempotency keys
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t1 = svc.process_turn("My Apple device battery is draining very quickly.", owner_id="u-lease")
    cid = t1["conversation_id"]

    entered = threading.Event()
    release = threading.Event()
    orig_process = svc.process

    def _gated_process(msg: str):
        entered.set()
        release.wait(timeout=3.0)
        return orig_process(msg)

    diff_outcomes: list[str] = []

    def _turn2_a():
        with patch.object(svc, "process", side_effect=_gated_process):
            r = svc.process_turn(
                "It's an iPhone 15.",
                conversation_id=cid,
                owner_id="u-lease",
                idempotency_key="key-alpha",
            )
            diff_outcomes.append(r["conversation_status"])

    def _turn2_b():
        assert entered.wait(timeout=3.0)
        try:
            svc.process_turn(
                "It's an iPad.",
                conversation_id=cid,
                owner_id="u-lease",
                idempotency_key="key-beta",
            )
            diff_outcomes.append("unexpected")
        except ConversationConflictError:
            diff_outcomes.append("conflict")
        finally:
            release.set()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(_turn2_a)
            fb = pool.submit(_turn2_b)
            fa.result(timeout=5.0)
            fb.result(timeout=5.0)

    assert sorted(diff_outcomes) == ["conflict", "resolved"]
    assert mgr.get_conversation(cid, owner_id="u-lease")["message_count"] == 2

    # 2. Stale lease (>60s) recovery + late stale abort_turn cannot clobber winner
    t0 = datetime.now(timezone.utc)
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t_stale_start = svc.process_turn(
            "My Apple device battery is draining very quickly.",
            owner_id="u-stale",
            now=t0,
        )
    cid2 = t_stale_start["conversation_id"]
    stale_claimed, _ = mgr.begin_turn(
        cid2,
        incoming_message="It's an iPhone 16.",
        owner_id="u-stale",
        idempotency_key="k-stale-1",
        now=t0,
        enforce_single_flight=True,
    )
    stale_version = stale_claimed["version"]  # version=3, message_count=2, lease expires at t0+60s

    # At t0 + 65s, previous worker died leaving stale lease -> new turn reclaims cleanly
    t_after_lease = t0 + timedelta(seconds=65)
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        res_reclaimed = svc.process_turn(
            "It's an iPhone 16.",
            conversation_id=cid2,
            owner_id="u-stale",
            idempotency_key="k-stale-retry",
            now=t_after_lease,
        )
    assert res_reclaimed["conversation_status"] == "resolved"
    assert res_reclaimed["turn_number"] == 2

    # Late abort from stalled worker (expected_version=3) must NOT alter winner's resolved state/count
    mgr.abort_turn(cid2, expected_version=stale_version, now=t_after_lease)
    after_abort = mgr.get_conversation(cid2, owner_id="u-stale", now=t_after_lease)
    assert after_abort["status"] == "resolved"
    assert after_abort["message_count"] == 2


def test_middleware_streaming_chunked_limit_and_malformed_content_length(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(tmp_path / "mw.db"))
    svc = _make_service()

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc

            # Valid request below 16 KB (2000-char valid message) remains readable by FastAPI
            msg = "My iPhone battery drains quickly. " + ("a" * 1800)
            r_ok = client.post(
                "/api/v1/support",
                json={"message": msg},
                headers={"X-API-Key": "test-secret"},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["customer_message"] == msg.strip()

            # Streaming request exceeding 16 KB WITHOUT Content-Length header -> 413 + X-Request-ID
            def _big_stream():
                yield b'{"message": "'
                for _ in range(20):
                    yield b"A" * 1024
                yield b'"}'

            r_stream_big = client.post(
                "/api/v1/support",
                content=_big_stream(),
                headers={"X-API-Key": "test-secret", "Content-Type": "application/json"},
            )
            assert r_stream_big.status_code == 413
            assert "X-Request-ID" in r_stream_big.headers

            # Malformed Content-Length headers ("abc" and "-5") -> 400 + X-Request-ID
            for bad_len in ("abc", "-5"):
                r_bad_len = client.post(
                    "/api/v1/support",
                    content=b'{"message":"hi"}',
                    headers={
                        "X-API-Key": "test-secret",
                        "Content-Type": "application/json",
                        "Content-Length": bad_len,
                    },
                )
                assert r_bad_len.status_code == 400
                assert "X-Request-ID" in r_bad_len.headers


def test_owner_header_is_never_authentication(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(tmp_path / "own.db"))
    svc = _make_service()

    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app) as client:
            app.state.agent_service = svc

            # Valid X-Conversation-Owner with missing or wrong API key MUST fail 401
            for hdrs in (
                {"X-Conversation-Owner": "trusted-owner"},
                {"X-API-Key": "wrong-key", "X-Conversation-Owner": "trusted-owner"},
            ):
                r = client.post(
                    "/api/v1/support/conversations",
                    json={"message": "My Apple device battery drains fast"},
                    headers=hdrs,
                )
                assert r.status_code == 401
                assert "X-Request-ID" in r.headers


def test_sqlite_concurrent_writes_lock_timeout_and_missing_table_preserves_existing_data(monkeypatch, tmp_path):
    # 1. Multi-thread concurrent writes across independent SQLiteConnection/Store calls
    db_conc = tmp_path / "concurrent_writes.db"
    store = SQLiteConversationStateStore(db_conc)
    mgr = ConversationStateManager(store=store)

    def _create_one(idx: int) -> str:
        rec = mgr.create_conversation(
            original_customer_message=f"Battery issue number {idx}",
            owner_id=f"owner-{idx}",
        )
        return rec["conversation_id"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        cids = list(pool.map(_create_one, range(6)))
    assert len(set(cids)) == 6
    for idx, cid in enumerate(cids):
        assert mgr.get_conversation(cid, owner_id=f"owner-{idx}")["original_customer_message"] == f"Battery issue number {idx}"

    # 2. Missing turn_idempotency table on existing DB preserves existing conversations rows intact
    with sqlite3.connect(db_conc) as conn:
        conn.execute("DROP TABLE turn_idempotency")
    snap = mgr.claim_initial_idempotency(
        owner_id="new-user",
        idempotency_key="recover-tbl-k1",
        incoming_message="Battery issue",
    )
    assert snap is None
    for idx, cid in enumerate(cids):
        assert mgr.get_conversation(cid, owner_id=f"owner-{idx}") is not None

    # 3. Missing conversations table recovery
    db_missing_tbl = tmp_path / "missing_conv_tbl.db"
    store2 = SQLiteConversationStateStore(db_missing_tbl)
    with sqlite3.connect(db_missing_tbl) as conn:
        conn.execute("DROP TABLE conversations")
    created_after_drop = ConversationStateManager(store=store2).create_conversation(
        original_customer_message="Recovered create",
        owner_id="u-rec",
    )
    assert created_after_drop["conversation_id"].startswith("conv_")

    # 4. SQLite lock timeout on BEGIN IMMEDIATE wraps into ConversationPersistenceError -> HTTP 503
    class _LockedConn:
        def execute(self, sql, *args):
            if "BEGIN IMMEDIATE" in sql:
                raise sqlite3.OperationalError("database is locked")
            return sqlite3.connect(":memory:").execute("SELECT 1")

        def close(self):
            return None

    monkeypatch.setenv("API_KEY", "test-secret")
    svc = _make_service()
    svc.conversation_manager = mgr
    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch.object(store, "_connect", return_value=_LockedConn()),
    ):
        with pytest.raises(ConversationPersistenceError):
            mgr.create_conversation(
                original_customer_message="Locked write test",
                owner_id="u-lock",
            )
        with TestClient(app) as client:
            app.state.agent_service = svc
            r_locked = client.post(
                "/api/v1/support/conversations",
                json={"message": "My Apple device battery drains fast"},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "u-lock"},
            )
    assert r_locked.status_code == 503
    assert "sqlite" not in r_locked.json()["detail"].lower()

    # Read path _connect failure also wraps cleanly into ConversationPersistenceError
    with patch.object(store, "_connect", side_effect=sqlite3.OperationalError("database is locked")):
        with pytest.raises(ConversationPersistenceError):
            store.get(cids[0])


def test_retrieval_failure_and_missing_kb_file_fail_closed(monkeypatch, tmp_path):
    svc = _make_service()

    # Retrieval failure inside process() -> fail closed to human_escalation without ungrounded answer
    with patch.object(svc, "retrieve", side_effect=RuntimeError("retrieval index corrupt")):
        res_ret_fail = svc.process("My iPhone 16 battery drains fast.")
    assert res_ret_fail["decision"] == "human_escalation"
    assert res_ret_fail["response"] is None

    # Missing knowledge_base.json at startup -> FastAPI alive (/health 200, /ready 503, /api/v1/support 503)
    monkeypatch.setenv("API_KEY", "test-secret")
    missing_kb = tmp_path / "missing_kb.json"
    with patch("src.knowledge.knowledge_search.KNOWLEDGE_PATH", missing_kb):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 503
            r = client.post(
                "/api/v1/support",
                json={"message": "My iPhone battery drains fast"},
                headers={"X-API-Key": "test-secret"},
            )
            assert r.status_code == 503

    # Entire KB unavailable at runtime (real retrieve_knowledge with knowledge=None) -> fails closed safely
    real_svc = _make_service()
    del real_svc.retrieve_knowledge
    real_svc.knowledge = None
    assert real_svc.retrieve_knowledge("My iPhone 16 battery drains quickly.", "battery_charging") == []
    res_no_kb = real_svc.process("My iPhone 16 battery drains quickly.")
    assert res_no_kb["decision"] == "human_escalation"
    assert res_no_kb["response"] is None
