"""Phase 4.10 API Backward-Compatibility, Conversation Endpoint & Shadow-Mode Tests."""

from __future__ import annotations

from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.schemas import ConversationTurnResponse, SupportResponse
from app.api.service import SupportAgentService
from src.agent.battery_classifier import is_battery_shadow_mode
from tests.test_battery_phase410_clarification_flow import _make_service


def test_legacy_support_endpoint_and_shadow_default_unchanged(monkeypatch):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    monkeypatch.setenv("API_KEY", "test-secret")
    assert is_battery_shadow_mode() is True

    svc = _make_service()
    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc
            resp = client.post(
                "/api/v1/support",
                json={"message": "My Apple device battery is draining very quickly."},
                headers={"X-API-Key": "test-secret"},
            )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == set(SupportResponse.model_fields.keys())
    # Shadow mode default still preserves historical retrieval gating (0 cases -> escalated)
    assert body["decision"] == "human_escalation"


def test_conversation_endpoint_multi_turn_http_flow_and_isolation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    monkeypatch.setenv("API_KEY", "test-secret")
    svc = _make_service()

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc
            # Missing API key still rejected 401
            unauth = client.post("/api/v1/support/conversations", json={"message": "hello"})
            assert unauth.status_code == 401

            r1 = client.post(
                "/api/v1/support/conversations",
                json={"message": "My Apple device battery is draining very quickly."},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "http-user-1"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert set(d1.keys()) == set(ConversationTurnResponse.model_fields.keys())
            assert d1["awaiting_clarification"] is True
            assert d1["conversation_status"] == "awaiting_clarification"
            assert "X-Request-ID" in r1.headers
            assert r1.headers["X-Conversation-ID"] == d1["conversation_id"]

            # Different owner cannot access conversation (uniform 404 anti-enumeration)
            stolen = client.post(
                "/api/v1/support/conversations",
                json={"message": "It's an iPhone 16.", "conversation_id": d1["conversation_id"]},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "attacker"},
            )
            assert stolen.status_code == 404

            # Authorized owner resolves clarification smoothly
            r2 = client.post(
                "/api/v1/support/conversations",
                json={
                    "message": "It's an iPhone 16.",
                    "conversation_id": d1["conversation_id"],
                    "idempotency_key": "turn-2-req",
                },
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "http-user-1"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["decision"] == "auto_handle"
            assert d2["clarification_resolved"] is True
            assert d2["conversation_status"] == "resolved"
            assert "1. Open Settings and tap Battery." in d2["response"]

            # Follow-up after closure fails cleanly 409
            closed = client.post(
                "/api/v1/support/conversations",
                json={"message": "Wait one more question", "conversation_id": d1["conversation_id"]},
                headers={"X-API-Key": "test-secret", "X-Conversation-Owner": "http-user-1"},
            )
            assert closed.status_code == 409


def test_stateful_support_endpoint_preserves_7_field_schema_via_headers(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    monkeypatch.setenv("API_KEY", "test-secret")
    svc = _make_service()

    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc
            r1 = client.post(
                "/api/v1/support",
                json={"message": "My Apple device battery is draining very quickly.", "owner_id": "hdr-user"},
                headers={"X-API-Key": "test-secret"},
            )
            assert r1.status_code == 200
            assert set(r1.json().keys()) == set(SupportResponse.model_fields.keys())
            cid = r1.headers["X-Conversation-ID"]

            r2 = client.post(
                "/api/v1/support",
                json={"message": "It's an iPhone 15.", "conversation_id": cid, "owner_id": "hdr-user"},
                headers={"X-API-Key": "test-secret"},
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert set(body2.keys()) == set(SupportResponse.model_fields.keys())
            assert body2["decision"] == "auto_handle"
            assert "1. Open Settings and tap Battery." in body2["response"]
            assert r2.headers["X-Conversation-Status"] == "resolved"
