"""Phase 4.3 Live Runtime & Safety Validation Regression Tests."""

from __future__ import annotations

import logging
from unittest.mock import patch

import numpy as np
import pytest
import requests

from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE
from src.agent.generate_response import generate_response
from src.agent.grounding_validator import validate_grounding
from src.agent.response_validator import validate_response


class _DummyVectorizer:
    def transform(self, texts):
        return list(texts)


class _DummyBroadClassifier:
    def __init__(self, intent: str = "battery_charging", confidence: float = 0.94):
        self.intent = intent
        self.confidence = confidence
        self.classes_ = np.array([intent, "other"])

    def predict(self, features):
        return np.array([self.intent for _ in features])

    def predict_proba(self, features):
        return np.array([[self.confidence, 1.0 - self.confidence] for _ in features])


class _DummyStage2Model:
    def __init__(self, label: str = "charging_issue", confidence: float = 0.90):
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


def _make_service(
    *,
    broad_intent: str = "battery_charging",
    broad_confidence: float = 0.94,
    battery_model=None,
) -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier(intent=broad_intent, confidence=broad_confidence)
    svc.battery_model = battery_model
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True
    return svc


# ---------------------------------------------------------------------------
# 1. Active KB-First vs Shadow Legacy Isolation
# ---------------------------------------------------------------------------


def test_active_mode_kb_first_and_shadow_mode_legacy_parity(monkeypatch):
    kb_hits = [
        {
            "id": "APPLE-BAT-004",
            "intent": "battery_charging",
            "sub_intent": "charging_issue",
            "topic": "Troubleshoot iPhone or iPad not charging",
            "guidance": ["Plug the device into a working wall power outlet."],
            "verification_status": "verified",
            "similarity": 0.50,
            "keyword_match": 1.0,
        }
    ]
    weak_cases = [{"customer_text": "x", "support_text": "y", "similarity": 0.12}]

    svc = _make_service(battery_model=_DummyStage2Model("charging_issue", 0.90))
    reply = "Plug the device into a working wall power outlet."

    # Active mode: verified KB authorizes auto-handle despite low historical similarity
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    with (
        patch.object(svc, "retrieve_knowledge", return_value=kb_hits),
        patch.object(svc, "retrieve", return_value=weak_cases),
        patch("app.api.service.generate_response", return_value=reply) as gen_mock,
    ):
        active_res = svc.process("My iPad will not charge from the wall outlet")
        gen_mock.assert_called_once()
    assert active_res["decision"] == "auto_handle"
    assert active_res["retrieval_info"]["retrieval_source_used"] == "verified_kb"

    # Shadow mode: preserves legacy historical threshold escalation strictly
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    with (
        patch.object(svc, "retrieve_knowledge", return_value=kb_hits),
        patch.object(svc, "retrieve", return_value=weak_cases),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        shadow_res = svc.process("My iPad will not charge from the wall outlet")
        gen_mock.assert_not_called()
    assert shadow_res["decision"] == "human_escalation"
    assert shadow_res["response"] is None
    assert shadow_res["battery_classification"]["mode"] == "shadow"


# ---------------------------------------------------------------------------
# 2. Pre-Generation Safety & Replacement Escalation
# ---------------------------------------------------------------------------


def test_safety_and_replacement_never_auto_handled_or_generated(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.95))

    with (
        patch.object(svc, "retrieve_knowledge") as kb_mock,
        patch.object(svc, "retrieve") as ret_mock,
        patch("app.api.service.generate_response") as gen_mock,
    ):
        hazard = svc.process("My battery is swollen and lifting the screen")
        replacement = svc.process("How much does iPhone battery replacement cost?")
        kb_mock.assert_not_called()
        ret_mock.assert_not_called()
        gen_mock.assert_not_called()

    assert hazard["decision"] == "human_escalation"
    assert hazard["response"] == SAFETY_ESCALATION_RESPONSE
    assert replacement["decision"] == "human_escalation"
    assert replacement["response"] is None


# ---------------------------------------------------------------------------
# 3. Response Validation & Grounding Rejections
# ---------------------------------------------------------------------------


def test_empty_url_and_unsupported_version_rejections():
    assert validate_response("", "My battery drains")["safe"] is False
    assert validate_response("   ", "My battery drains")["safe"] is False
    assert validate_response("Visit https://fake-apple-fix.example.com", "Battery won't charge")["safe"] is False

    # Unprovided iOS/iPadOS/iPhone/iPad version must fail validation
    ver_res = validate_response(
        "Update your device to iOS 18.2 to fix charging.",
        "My iPhone battery drains quickly",
    )
    assert ver_res["safe"] is False
    assert "version" in ver_res["reason"].lower()

    # Provided customer version is allowed by validate_response
    ver_ok = validate_response(
        "Check Settings after updating iOS 18.2.",
        "Since iOS 18.2 my battery drains fast",
    )
    assert ver_ok["safe"] is True


def test_grounding_rejects_unsupported_troubleshooting_instructions():
    kb = [
        {
            "id": "APPLE-BAT-006",
            "product": "iPhone",
            "intent": "battery_charging",
            "topic": "Handle liquid detected alert in charging port",
            "guidance": [
                "Disconnect the charging cable from the iPhone and unplug the adapter from power immediately.",
                "Do not dry the device with external heat sources such as a hairdryer or a bag of rice.",
            ],
            "verification_status": "verified",
        }
    ]
    unsupported = "Open Settings and reset Battery Cache to dry the charging port."
    res = validate_grounding(unsupported, kb)
    assert res["grounded"] is False
    assert len(res["unsupported_sentences"]) == 1


# ---------------------------------------------------------------------------
# 4. Ollama Timeout / Unavailability & Empty Output Handling
# ---------------------------------------------------------------------------


def test_ollama_timeout_connection_and_empty_output_fail_safely(monkeypatch):
    kb = [
        {
            "id": "APPLE-BAT-001",
            "product": "iPhone",
            "intent": "battery_charging",
            "topic": "Check battery usage",
            "guidance": ["Open Settings and tap Battery."],
            "verification_status": "verified",
            "similarity": 0.55,
            "keyword_match": 1.0,
        }
    ]

    # Phase 4.9: Timeout / empty Ollama output falls back deterministically to rendered KB steps
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("timed out")):
        timeout_out = generate_response("Battery drains fast", "battery_charging", [], kb)
    assert "Open Settings and tap Battery." in timeout_out

    # Empty text returned from Ollama -> deterministic rendered fallback
    class _EmptyResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "   "}

    with patch("src.agent.generate_response.requests.post", return_value=_EmptyResp()):
        empty_out = generate_response("Battery drains fast", "battery_charging", [], kb)
    assert "Open Settings and tap Battery." in empty_out

    # Full service remains operational via deterministic rendering during Ollama connection outage
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.92))
    with (
        patch.object(svc, "retrieve_knowledge", return_value=kb),
        patch.object(svc, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.8}]),
        patch("src.agent.generate_response.requests.post", side_effect=requests.ConnectionError("connection refused")),
    ):
        res = svc.process("My iPhone battery drains very fast")

    assert res["decision"] == "auto_handle"
    assert res["response"] is not None
    assert "Open Settings and tap Battery." in res["response"]


# ---------------------------------------------------------------------------
# 5. No Raw Customer Message Logging
# ---------------------------------------------------------------------------


def test_no_raw_customer_message_in_logs_across_modes(monkeypatch, caplog):
    secret = "PRIVATE_PII_CUSTOMER_TEXT_9981 battery draining fast"
    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.90))
    kb = [
        {
            "id": "APPLE-BAT-001",
            "intent": "battery_charging",
            "guidance": ["Open Settings and tap Battery."],
            "verification_status": "verified",
            "similarity": 0.55,
            "keyword_match": 1.0,
        }
    ]
    for mode in ("true", "false"):
        monkeypatch.setenv("BATTERY_SHADOW_MODE", mode)
        with (
            caplog.at_level(logging.INFO),
            patch.object(svc, "retrieve_knowledge", return_value=kb),
            patch.object(svc, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.8}]),
            patch("app.api.service.generate_response", return_value="Open Settings and tap Battery."),
        ):
            svc.process(secret)
        assert "PRIVATE_PII_CUSTOMER_TEXT_9981" not in caplog.text
