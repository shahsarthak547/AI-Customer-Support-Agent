"""Phase 4.2 Knowledge-Base-First Decision Pipeline & Safety Tests."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app, limiter
from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE, is_battery_shadow_mode
from src.agent.escalation import (
    DEFAULT_KB_MIN_KEYWORD_MATCH,
    DEFAULT_KB_MIN_SIMILARITY,
    decide_escalation,
    evaluate_kb_match,
    get_kb_min_keyword_match,
    get_kb_min_similarity,
)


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
    def __init__(self, label: str = "charging_issue", confidence: float = 0.88):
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
# 1. Shadow Mode Customer-Facing Isolation
# ---------------------------------------------------------------------------


def test_shadow_mode_preserves_historical_escalation_even_with_strong_kb(monkeypatch):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True

    svc = _make_service(battery_model=_DummyStage2Model("charging_issue", 0.90))
    strong_kb = [
        {
            "id": "APPLE-BAT-004",
            "intent": "battery_charging",
            "sub_intent": "charging_issue",
            "topic": "Troubleshoot iPhone or iPad not charging",
            "guidance": ["Plug the device into a working wall power outlet."],
            "verification_status": "verified",
            "similarity": 0.55,
            "keyword_match": 1.0,
        }
    ]
    weak_cases = [{"customer_text": "unrelated", "support_text": "none", "similarity": 0.14}]

    with (
        patch.object(svc, "retrieve_knowledge", return_value=strong_kb),
        patch.object(svc, "retrieve", return_value=weak_cases),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        res = svc.process("My iPad says Not Charging")
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert res["decision_reason"] == "Retrieved historical cases are not sufficiently similar."
    assert res["response"] is None
    assert res["battery_classification"]["mode"] == "shadow"


# ---------------------------------------------------------------------------
# 2. Active Mode KB-First Decision & Execution Order
# ---------------------------------------------------------------------------


def test_active_mode_kb_first_allows_auto_handle_despite_low_historical_similarity(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("charging_issue", 0.88))

    call_order: list[str] = []
    strong_kb = [
        {
            "id": "APPLE-BAT-004",
            "intent": "battery_charging",
            "sub_intent": "charging_issue",
            "topic": "Troubleshoot iPhone or iPad not charging",
            "guidance": [
                "Plug the device into a working wall power outlet using an undamaged Apple-certified cable.",
                "Carefully remove any lint or debris from the charging port.",
            ],
            "source": "https://support.apple.com/en-us/108805",
            "verification_status": "verified",
            "similarity": 0.48,
            "keyword_match": 1.0,
        }
    ]
    weak_cases = [{"customer_text": "old case", "support_text": "hi", "similarity": 0.12}]

    def _kb(m, i):
        call_order.append("kb")
        return strong_kb

    def _hist(m):
        call_order.append("historical")
        return weak_cases

    reply = (
        "1. Plug the device into a working wall power outlet using an undamaged Apple-certified cable. "
        "2. Carefully remove any lint or debris from the charging port."
    )
    with (
        patch.object(svc, "retrieve_knowledge", side_effect=_kb),
        patch.object(svc, "retrieve", side_effect=_hist),
        patch("app.api.service.generate_response", return_value=reply) as gen_mock,
    ):
        res = svc.process("My iPad says Not Charging when plugged into the wall adapter")
        gen_mock.assert_called_once()

    assert call_order == ["kb", "historical"]
    assert res["decision"] == "auto_handle"
    assert res["response"] == reply
    assert res["top_retrieval_similarity"] == 0.12
    ret = res["retrieval_info"]
    assert ret["kb_article_id"] == "APPLE-BAT-004"
    assert ret["kb_retrieval_score"] == 0.48
    assert ret["kb_match_status"] == "matched"
    assert ret["historical_case_similarity"] == 0.12
    assert ret["historical_retrieval_status"] == "insufficient"
    assert ret["retrieval_source_used"] == "verified_kb"


# ---------------------------------------------------------------------------
# 3. Rejection of Irrelevant / Escalation-Only KB & Safety Overrides
# ---------------------------------------------------------------------------


def test_irrelevant_and_escalation_only_kb_cannot_authorize_auto_handle():
    weak_cases = [{"customer_text": "x", "support_text": "y", "similarity": 0.10}]

    low_score_kb = [
        {
            "id": "APPLE-BAT-004",
            "sub_intent": "charging_issue",
            "guidance": ["Check charging cable."],
            "verification_status": "verified",
            "similarity": 0.05,
            "keyword_match": 0.20,
        }
    ]
    res_low = decide_escalation(
        intent="battery_charging",
        classifier_confidence=0.95,
        retrieved_cases=weak_cases,
        customer_message="Charging question",
        verified_knowledge=low_score_kb,
        allow_kb_first=True,
    )
    assert res_low["escalate"] is True

    escalation_only_kb = [
        {
            "id": "APPLE-BAT-011",
            "sub_intent": "battery_replacement",
            "auto_handle_eligible": False,
            "guidance": ["Escalate battery replacement requests to human support."],
            "verification_status": "verified",
            "similarity": 0.85,
            "keyword_match": 1.0,
        },
        {
            "id": "APPLE-BAT-012",
            "sub_intent": "other_battery",
            "auto_handle_eligible": False,
            "guidance": ["Stop using, charging, or attempting to repair the device immediately."],
            "verification_status": "verified",
            "similarity": 0.90,
            "keyword_match": 1.0,
        },
    ]
    assert evaluate_kb_match(escalation_only_kb)["matched"] is False
    res_esc_kb = decide_escalation(
        intent="battery_charging",
        classifier_confidence=0.95,
        retrieved_cases=weak_cases,
        customer_message="Tell me more",
        verified_knowledge=escalation_only_kb,
        allow_kb_first=True,
    )
    assert res_esc_kb["escalate"] is True


def test_kb_cannot_override_mandatory_safety_replacement_or_low_confidence(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    strong_kb = [
        {
            "id": "APPLE-BAT-001",
            "sub_intent": "battery_drain",
            "guidance": ["Open Settings and tap Battery."],
            "verification_status": "verified",
            "similarity": 0.92,
            "keyword_match": 1.0,
        }
    ]

    # 1) Dangerous physical battery condition -> must escalate pre-retrieval
    svc_hazard = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.95))
    with (
        patch.object(svc_hazard, "retrieve_knowledge", return_value=strong_kb) as kb_mock,
        patch.object(svc_hazard, "retrieve") as ret_mock,
    ):
        out_hazard = svc_hazard.process("My battery is swollen and screen is lifting near the battery")
        kb_mock.assert_not_called()
        ret_mock.assert_not_called()
    assert out_hazard["decision"] == "human_escalation"
    assert out_hazard["response"] == SAFETY_ESCALATION_RESPONSE
    assert out_hazard["retrieval_info"]["historical_retrieval_status"] == "skipped"

    # 2) Replacement request -> must escalate pre-retrieval
    svc_rep = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.95))
    with patch.object(svc_rep, "retrieve_knowledge", return_value=strong_kb) as kb_mock:
        out_rep = svc_rep.process("How much does a battery replacement cost?")
        kb_mock.assert_not_called()
    assert out_rep["decision"] == "human_escalation"
    assert out_rep["response"] is None

    # 3) Low Stage 2 confidence -> must escalate pre-retrieval
    svc_low_s2 = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.50))
    with patch.object(svc_low_s2, "retrieve_knowledge", return_value=strong_kb) as kb_mock:
        out_s2 = svc_low_s2.process("My battery seems slightly weak")
        kb_mock.assert_not_called()
    assert out_s2["decision"] == "human_escalation"

    # 4) Low Stage 1 confidence -> cannot be saved by KB
    out_s1 = decide_escalation(
        intent="battery_charging",
        classifier_confidence=0.60,
        retrieved_cases=[],
        customer_message="Battery drains fast",
        verified_knowledge=strong_kb,
        allow_kb_first=True,
    )
    assert out_s1["escalate"] is True

    # 5) Missing Stage 2 battery model -> must escalate pre-retrieval
    svc_missing = _make_service(battery_model=None)
    with patch.object(svc_missing, "retrieve_knowledge", return_value=strong_kb) as kb_mock:
        out_missing = svc_missing.process("Battery drains fast")
        kb_mock.assert_not_called()
    assert out_missing["decision"] == "human_escalation"


# ---------------------------------------------------------------------------
# 4. Configuration & Public HTTP Schema Preservation
# ---------------------------------------------------------------------------


def test_kb_threshold_env_configuration_and_bounds(monkeypatch):
    monkeypatch.delenv("KB_MIN_SIMILARITY", raising=False)
    monkeypatch.delenv("KB_MIN_KEYWORD_MATCH", raising=False)
    assert get_kb_min_similarity() == DEFAULT_KB_MIN_SIMILARITY == 0.10
    assert get_kb_min_keyword_match() == DEFAULT_KB_MIN_KEYWORD_MATCH == 0.60

    monkeypatch.setenv("KB_MIN_SIMILARITY", "0.25")
    monkeypatch.setenv("KB_MIN_KEYWORD_MATCH", "0.80")
    assert get_kb_min_similarity() == 0.25
    assert get_kb_min_keyword_match() == 0.80

    monkeypatch.setenv("KB_MIN_SIMILARITY", "invalid")
    monkeypatch.setenv("KB_MIN_KEYWORD_MATCH", "1.5")
    assert get_kb_min_similarity() == 0.10
    assert get_kb_min_keyword_match() == 0.60


def test_api_support_contract_unchanged_with_kb_first(monkeypatch):
    monkeypatch.setenv("API_KEY", "kb-first-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    limiter.reset()

    svc = _make_service(battery_model=_DummyStage2Model("charging_issue", 0.90))
    strong_kb = [
        {
            "id": "APPLE-BAT-004",
            "intent": "battery_charging",
            "sub_intent": "charging_issue",
            "topic": "Troubleshoot iPhone or iPad not charging",
            "guidance": ["Plug the device into a working wall power outlet."],
            "verification_status": "verified",
            "similarity": 0.45,
            "keyword_match": 1.0,
        }
    ]
    weak_cases = [{"customer_text": "x", "support_text": "y", "similarity": 0.15}]
    reply = "Plug the device into a working wall power outlet."

    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app) as client:
            app.state.agent_service = svc
            with (
                patch.object(svc, "retrieve_knowledge", return_value=strong_kb),
                patch.object(svc, "retrieve", return_value=weak_cases),
                patch("app.api.service.generate_response", return_value=reply),
            ):
                resp = client.post(
                    "/api/v1/support",
                    json={"message": "My iPad says Not Charging"},
                    headers={"X-API-Key": "kb-first-secret"},
                )

    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "customer_message",
        "intent",
        "classifier_confidence",
        "top_retrieval_similarity",
        "decision",
        "decision_reason",
        "response",
    }
    assert body["decision"] == "auto_handle"
    assert body["top_retrieval_similarity"] == 0.15
    assert body["response"] == reply
