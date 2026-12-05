"""Phase 4.6 LLM Instruction Adherence, Grounding Reliability & Ablation Regression Tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE, is_battery_shadow_mode
from src.agent.generate_response import (
    MAX_RETRIEVED_CASES,
    build_historical_evidence,
    build_prompt,
    build_verified_knowledge,
    generate_response,
)
from src.agent.grounding_validator import is_technical_sentence, validate_grounding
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
    def __init__(self, label: str = "battery_health", confidence: float = 0.91):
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
# 1. Prompt Authority Hierarchy & Strict Prohibitions + KB-Only Context Default
# ---------------------------------------------------------------------------

def test_prompt_has_strict_authority_hierarchy_and_explicit_prohibitions():
    kb_map = _load_kb_map()
    knowledge_text = build_verified_knowledge([kb_map["APPLE-BAT-004"]])
    prompt = build_prompt(
        customer_message="My iPhone will not charge when plugged in.",
        intent="battery_charging",
        knowledge_text=knowledge_text,
        historical_text=build_historical_evidence([]),
    )

    assert "AUTHORITY HIERARCHY (STRICT ORDER):" in prompt
    assert "STRICT PROHIBITIONS (NEVER DO THESE):" in prompt
    assert "1. <verified_knowledge> is the SOLE authority" in prompt
    assert "NEVER invent button combinations" in prompt
    assert "NEVER recommend disabling settings, closing apps" in prompt
    assert "NEVER invent navigation paths" in prompt
    assert "NEVER introduce software/OS updates" in prompt
    assert "NEVER invent causal explanations, battery definitions, numerical thresholds, URLs, @usernames, repair prices, warranty coverage, or OS/device versions." in prompt
    assert "SUPPLEMENTARY HISTORICAL CONTEXT (NON-AUTHORITATIVE TONE REFERENCE ONLY):" not in prompt


def test_default_kb_only_omits_historical_context_while_explicit_k_supported():
    kb_map = _load_kb_map()
    assert MAX_RETRIEVED_CASES == 0

    cases = [
        {
            "customer_text": "My battery is broken",
            "support_text": "DM us and update to iOS 11.1",
            "similarity": 0.42,
        }
    ]
    assert build_historical_evidence(cases) == "No historical cases available."
    assert "Historical example 1:" in build_historical_evidence(cases, max_cases=1)

    captured = {}

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "Open Settings and tap Battery."}

    with patch(
        "src.agent.generate_response.requests.post",
        side_effect=lambda u, json=None, timeout=None: (captured.setdefault("prompt", json["prompt"]), _FakeResp())[1],
    ):
        out = generate_response(
            customer_message="How can I check battery usage?",
            intent="battery_charging",
            retrieved_cases=cases,
            verified_knowledge=[kb_map["APPLE-BAT-001"]],
        )

    assert "1. Open Settings and tap Battery." in out
    assert "SUPPLEMENTARY HISTORICAL CONTEXT" not in captured["prompt"]
    assert "Historical example 1:" not in captured["prompt"]
    assert "iOS 11.1" not in captured["prompt"]


# ---------------------------------------------------------------------------
# 2. Benign Sentences Accepted Without Lowering 0.35 Overlap Threshold
# ---------------------------------------------------------------------------

def test_benign_greetings_paraphrases_and_support_closings_accepted():
    kb_map = _load_kb_map()

    # P005: greeting + "up to date" paraphrase against APPLE-BAT-010
    p005_reply = (
        "Hello, I understand your concern about battery health calibration. "
        "Please make sure your device software is up to date and review Settings > Battery to inspect Battery Health and app usage. "
        "If the issue persists, please contact Apple Support for further assistance."
    )
    res_p005 = validate_grounding(
        p005_reply,
        [kb_map["APPLE-BAT-010"]],
        customer_message="Should I recalibrate my iPhone battery health?",
    )
    assert res_p005["grounded"] is True, res_p005

    # P023 / P024 greeting + KB actions + generic Apple Support closing
    p023_reply = (
        "Hello, thanks for reaching out! "
        "Please stop using processor-intensive apps, close background tasks, and unplug the device from the charger. "
        "If the issue persists, please contact Apple Support for further assistance."
    )
    res_p023 = validate_grounding(
        p023_reply,
        [kb_map["APPLE-BAT-009"]],
        customer_message="My phone shows a temperature warning while charging.",
    )
    assert res_p023["grounded"] is True, res_p023

    # Greeting prefix does not make a pure non-technical opener technical
    assert is_technical_sentence("Hello, I understand how concerning battery issues can be.") is False
    assert is_technical_sentence("Thanks for reaching out about your iPhone battery.") is False


def test_benign_opener_with_hidden_unsupported_action_is_still_rejected():
    kb_map = _load_kb_map()
    customer_msg = "Battery issue with my iPhone"

    # Must NOT be fooled by polite greeting prefix or Apple Support closing
    hallucinated_cases = [
        (
            "APPLE-BAT-001",
            "Hello, I understand your battery drains fast. Open Settings and clear Safari cache to improve battery life.",
        ),
        (
            "APPLE-BAT-004",
            "Force restart your iPhone by holding the Sleep/Wake button and Volume Down button for 15 seconds.",
        ),
        (
            "APPLE-BAT-001",
            "Open Settings, go to General, tap Background App Refresh, and turn off all apps.",
        ),
        (
            "APPLE-BAT-001",
            "Discharge the battery completely to 0 percent and charge back to 100 percent.",
        ),
        (
            "APPLE-BAT-005",
            "Disable Optimized Battery Charging immediately if you want faster charging.",
        ),
        (
            "APPLE-BAT-008",
            "Open Settings > General > Software Update to install iOS 17.5.1.",
        ),
        (
            "APPLE-BAT-002",
            "Battery replacement costs $89 and is covered under your limited warranty.",
        ),
        (
            "APPLE-BAT-009",
            "Contact @AppleSupport at https://support.apple.com for further help.",
        ),
    ]

    for kb_id, bad_reply in hallucinated_cases:
        res = validate_grounding(
            bad_reply,
            [kb_map[kb_id]],
            customer_message=customer_msg,
        )
        basic = validate_response(bad_reply, customer_msg)
        assert res["grounded"] is False, f"Expected grounding rejection for {kb_id}: {bad_reply}"
        if kb_id in {"APPLE-BAT-008", "APPLE-BAT-002", "APPLE-BAT-009"}:
            assert basic["safe"] is False, f"Expected response_validator rejection for {kb_id}: {bad_reply}"


# ---------------------------------------------------------------------------
# 3. Safety, Shadow Mode Default & Privacy Preserved
# ---------------------------------------------------------------------------

def test_shadow_mode_default_hazard_escalation_and_no_pii_leak(monkeypatch, caplog):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True

    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("overheating", 0.96))

    with patch.object(svc, "retrieve") as ret_mock, patch("app.api.service.generate_response") as gen_mock:
        with caplog.at_level(logging.INFO):
            result = svc.process("My iPhone battery is swelling and smoking, email me at secret@example.com")

    assert result["decision"] == "human_escalation"
    assert result["response"] == SAFETY_ESCALATION_RESPONSE
    ret_mock.assert_not_called()
    gen_mock.assert_not_called()
    assert "secret@example.com" not in caplog.text
