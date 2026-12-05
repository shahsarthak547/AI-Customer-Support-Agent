"""Phase 4.4 Grounding Validator Improvement & Reliability Regression Tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import requests

from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE
from src.agent.generate_response import generate_response
from src.agent.grounding_validator import validate_grounding
from src.agent.response_validator import validate_response


def _load_kb_map() -> dict[str, dict]:
    data = json.loads(Path("src/knowledge/knowledge_base.json").read_text(encoding="utf-8"))
    return {e["id"]: e for e in data["entries"]}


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
    def __init__(self, label: str = "battery_drain", confidence: float = 0.90):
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


def _make_service(battery_model=None) -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier()
    svc.battery_model = battery_model
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True
    return svc


# ---------------------------------------------------------------------------
# 1. Supported Paraphrases & Customer Symptom Repetition
# ---------------------------------------------------------------------------


def test_supported_paraphrases_pass_structured_grounding():
    kb_map = _load_kb_map()
    bat1 = [kb_map["APPLE-BAT-001"]]

    # P008 / P010 split-step paraphrase
    p008_resp = (
        "1. Open the Settings app on your iPhone. "
        "2. Tap on Battery. "
        "3. Review the battery usage information and identify any apps or system activities that might be consuming battery."
    )
    res_p008 = validate_grounding(
        p008_resp,
        bat1,
        customer_message="My Apple Watch and iPhone battery are both draining twice as fast today.",
    )
    assert res_p008["grounded"] is True

    # P009 symptom recap + KB instruction
    p009_resp = (
        "When your iPhone battery drains quickly while listening to downloaded music, "
        "you can check the battery usage to identify any unusual activity. "
        "Open the Settings app and tap Battery."
    )
    res_p009 = validate_grounding(
        p009_resp,
        bat1,
        customer_message="Is it normal for my iPhone battery to drain 15 percent per hour while listening to downloaded music?",
    )
    assert res_p009["grounded"] is True


def test_customer_symptom_repetition_passes_only_without_fabricated_actions():
    kb_map = _load_kb_map()
    bat4 = [kb_map["APPLE-BAT-004"]]

    # S011 pure symptom repetition followed by valid KB action
    s011_resp = (
        'My iPad is showing "Not Charging" when plugged into the wall adapter. '
        "Plug the device into a working wall power outlet using an undamaged Apple-certified cable."
    )
    res_ok = validate_grounding(
        s011_resp,
        bat4,
        customer_message="My iPad is plugged into the wall adapter and says Not Charging",
    )
    assert res_ok["grounded"] is True
    assert res_ok["sentence_audit"][0]["category"] == "customer_context"

    # Symptom echo mixed with unsupported action verb must still FAIL
    bad_mixed = (
        "When your iPad says Not Charging on the wall adapter, clear your battery cache and reinstall iPadOS."
    )
    res_bad = validate_grounding(
        bad_mixed,
        bat4,
        customer_message="My iPad is plugged into the wall adapter and says Not Charging",
    )
    assert res_bad["grounded"] is False


# ---------------------------------------------------------------------------
# 2. Unsupported Technical Claims, Conflicting Advice, & Policy Rejections
# ---------------------------------------------------------------------------


def test_unsupported_technical_claims_still_rejected():
    kb_map = _load_kb_map()
    bat1 = [kb_map["APPLE-BAT-001"]]

    # Path A raw-overlap bypass attempt containing unseen imperative verbs/targets
    sneaky = "Open Settings and go to iPhone Storage to clear the battery cache."
    assert validate_grounding(sneaky, bat1, customer_message="My battery drains fast")["grounded"] is False

    # Unverified 10-second button-hold hallucination must be blocked (caught in live P019/P020/S011)
    bat4 = [kb_map["APPLE-BAT-004"]]
    hallucinated_restart = (
        "Perform a force restart by holding the Sleep/Wake button and the Home button at the same time for 10 seconds."
    )
    assert validate_grounding(hallucinated_restart, bat4, customer_message="My iPad says Not Charging")["grounded"] is False

    # Faithful MacBook KB guidance using progressive "running heavy workloads" must pass (S009/K07)
    bat7 = [kb_map["APPLE-BAT-007"]]
    faithful_mac = (
        "If you are running heavy workloads, close intensive apps and move the Mac to a cool, well-ventilated surface."
    )
    assert validate_grounding(faithful_mac, bat7, customer_message="MacBook Pro stays plugged in at 1 percent")["grounded"] is True


def test_conflicting_kb_instructions_are_rejected():
    kb_map = _load_kb_map()
    bat6 = [kb_map["APPLE-BAT-006"]]
    bat12 = [kb_map["APPLE-BAT-012"]]

    assert validate_grounding("Put your iPhone in a bag of rice to dry it.", bat6)["grounded"] is False
    assert validate_grounding("Use a hairdryer on the charging port.", bat6)["grounded"] is False
    assert validate_grounding("Keep charging your swollen battery overnight.", bat12)["grounded"] is False


def test_unsupported_versions_prices_warranty_and_empty_rejected():
    kb_map = _load_kb_map()
    bat1 = [kb_map["APPLE-BAT-001"]]
    bat11 = [kb_map["APPLE-BAT-011"]]

    assert validate_response("Upgrade to iPadOS 18.2 to fix charging.", "iPad won't charge")["safe"] is False
    assert validate_response("Upgrade to macOS 15.1 now.", "MacBook won't charge")["safe"] is False
    assert validate_response("Battery replacement costs $89.", "Replace my battery")["safe"] is False
    assert validate_response("This is a free replacement covered under Apple warranty.", "Replace battery")["safe"] is False
    assert validate_response("", "Battery drains")["safe"] is False

    assert validate_grounding("Wait 72 hours before plugging in.", [kb_map["APPLE-BAT-006"]])["grounded"] is False
    assert validate_grounding("A battery replacement costs $89.", bat11)["grounded"] is False
    assert validate_grounding("Battery replacement is covered under Apple limited warranty.", bat11)["grounded"] is False
    assert validate_grounding("", bat1)["grounded"] is False


# ---------------------------------------------------------------------------
# 3. Runtime Safety, Ollama Outage, Shadow Parity, and Logging Hygiene
# ---------------------------------------------------------------------------


def test_ollama_timeout_connection_and_safety_escalation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.92))
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.50, "keyword_match": 1.0}

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("timeout")):
        timeout_out = generate_response("Battery drains fast", "battery_charging", [], [bat1])
    assert "Open Settings and tap Battery." in timeout_out

    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("src.agent.generate_response.requests.post", side_effect=requests.ConnectionError("down")),
    ):
        fallback_res = svc.process("My iPhone battery drains quickly")
    assert fallback_res["decision"] == "auto_handle"
    assert fallback_res["response"] is not None
    assert "Open Settings and tap Battery." in fallback_res["response"]

    # Physical hazard escalates before generation regardless of KB/Ollama
    with patch("app.api.service.generate_response") as gen_mock:
        haz_res = svc.process("My battery is swollen and pushing the screen out")
        gen_mock.assert_not_called()
    assert haz_res["decision"] == "human_escalation"
    assert haz_res["response"] == SAFETY_ESCALATION_RESPONSE


def test_shadow_mode_parity_and_no_sensitive_logging(monkeypatch, caplog):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.92))
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.55, "keyword_match": 1.0}
    weak_cases = [{"customer_text": "x", "support_text": "y", "similarity": 0.12}]

    secret_msg = "SENSITIVE_CUSTOMER_TOKEN_4410 My battery drains quickly"
    with (
        caplog.at_level(logging.INFO),
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=weak_cases),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        res = svc.process(secret_msg)
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert res["battery_classification"]["mode"] == "shadow"
    assert "SENSITIVE_CUSTOMER_TOKEN_4410" not in caplog.text
