"""Phase 4.9 End-to-End Integration, Shadow Parity, Schema & Privacy Tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.schemas import SupportResponse
from app.api.service import SupportAgentService
from src.agent.battery_classifier import is_battery_shadow_mode


def _load_kb_map() -> dict[str, dict]:
    data = json.loads(Path("src/knowledge/knowledge_base.json").read_text(encoding="utf-8"))
    return {e["id"]: e for e in data["entries"]}


class _DummyVectorizer:
    def transform(self, texts):
        return list(texts)


class _DummyBroadClassifier:
    classes_ = np.array(["battery_charging", "other"])

    def predict(self, features):
        return np.array(["battery_charging" for _ in features])

    def predict_proba(self, features):
        return np.array([[0.95, 0.05] for _ in features])


class _DummyStage2Model:
    def __init__(self, label: str = "battery_drain", confidence: float = 0.92):
        self.classes_ = np.array([
            "battery_drain",
            "battery_health",
            "battery_replacement",
            "charging_issue",
            "low_power_mode",
            "not_battery",
            "other_battery",
            "overheating",
            "unexpected_shutdown",
        ])
        self._label = label
        rem = (1.0 - confidence) / 8.0
        idx = list(self.classes_).index(label)
        row = [rem] * 9
        row[idx] = confidence
        self._proba = np.array([row], dtype=float)

    def predict(self, texts):
        return np.array([self._label for _ in texts])

    def predict_proba(self, texts):
        return self._proba


def _make_service(sub_intent: str = "battery_drain") -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier()
    svc.battery_model = _DummyStage2Model(sub_intent, 0.92)
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True
    return svc


def test_public_support_response_schema_and_shadow_default_preserved(monkeypatch):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True
    assert set(SupportResponse.model_fields.keys()) == {
        "customer_message",
        "intent",
        "classifier_confidence",
        "top_retrieval_similarity",
        "decision",
        "decision_reason",
        "response",
    }

    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.60, "keyword_match": 1.0}
    svc = _make_service("battery_drain")
    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[{"customer_text": "old", "support_text": "reply", "similarity": 0.12}]),
    ):
        shadow_res = svc.process("My iPhone battery drains quickly.")
    # Shadow mode remains identical to Phase 4.1: low historical similarity still escalates
    assert shadow_res["decision"] == "human_escalation"
    assert shadow_res["decision_reason"] == "Retrieved historical cases are not sufficiently similar."
    assert shadow_res["battery_classification"]["mode"] == "shadow"


def test_active_mode_end_to_end_deterministic_rendering_and_api_schema(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.60, "keyword_match": 1.0}
    svc = _make_service("battery_drain")

    class _SafeFramingResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "INTRO: I understand how frustrating quick battery drain can be.\nCLOSING: Please let us know if you need any further help."}

    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("src.agent.generate_response.requests.post", return_value=_SafeFramingResp()),
    ):
        res = svc.process("My iPhone battery drains quickly.")

    assert res["decision"] == "auto_handle"
    assert "I understand how frustrating quick battery drain can be." in res["response"]
    assert "1. Open Settings and tap Battery." in res["response"]
    assert "APPLE-BAT-001" not in res["response"]

    # FastAPI endpoint compatibility check (API returns exact 7 fields)
    monkeypatch.setenv("API_KEY", "test-secret")
    with (
        patch.object(SupportAgentService, "load", return_value=None),
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("src.agent.generate_response.requests.post", return_value=_SafeFramingResp()),
    ):
        with TestClient(app) as client:
            app.state.agent_service = svc
            api_resp = client.post(
                "/api/v1/support",
                json={"message": "My iPhone battery drains quickly."},
                headers={"X-API-Key": "test-secret"},
            )
    assert api_resp.status_code == 200
    body = api_resp.json()
    assert set(body.keys()) == set(SupportResponse.model_fields.keys())
    assert body["decision"] == "auto_handle"
    assert "1. Open Settings and tap Battery." in body["response"]


def test_active_mode_resists_ollama_outage_and_logs_zero_raw_customer_text(monkeypatch, caplog):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat2 = {**kb_map["APPLE-BAT-002"], "similarity": 0.56, "keyword_match": 1.0}
    bat6 = {**kb_map["APPLE-BAT-006"], "similarity": 0.62, "keyword_match": 1.0}

    queries = [
        ("battery_health", [bat2], "SECRET_TOKEN_101 My iPhone battery health dropped."),
        ("battery_health", [bat2], "SECRET_TOKEN_202 My battery health dropped recently."),
        ("charging_issue", [bat6], "SECRET_TOKEN_303 Liquid Detected in port and phone won't charge."),
    ]
    with caplog.at_level(logging.INFO, logger="app.api.service"):
        for sub_intent, kb_list, msg in queries:
            svc = _make_service(sub_intent)
            with (
                patch.object(svc, "retrieve_knowledge", return_value=kb_list),
                patch.object(svc, "retrieve", return_value=[]),
                patch("src.agent.generate_response.requests.post", side_effect=requests.ConnectionError("down")),
            ):
                out = svc.process(msg)
            assert out["response"] is not None

    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    for token in ("SECRET_TOKEN_101", "SECRET_TOKEN_202", "SECRET_TOKEN_303"):
        assert token not in joined_logs
