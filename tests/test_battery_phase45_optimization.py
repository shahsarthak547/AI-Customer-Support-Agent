"""Phase 4.5 Prompt Optimization, Retrieval Context & Regression Tests."""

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
# 1. Prompt Structure & Retrieval Context Limits
# ---------------------------------------------------------------------------


def test_prompt_puts_static_rules_before_dynamic_sections():
    kb_map = _load_kb_map()
    kb_text = build_verified_knowledge([kb_map["APPLE-BAT-001"]])
    hist_text = build_historical_evidence([
        {"customer_text": "Battery draining fast", "support_text": "Check Settings > Battery"}
    ], max_cases=1)
    prompt = build_prompt(
        customer_message="My iPhone battery drains quickly overnight",
        intent="battery_charging",
        knowledge_text=kb_text,
        historical_text=hist_text,
    )

    idx_rules = prompt.index("AUTHORITY HIERARCHY (STRICT ORDER):")
    idx_boundaries = prompt.index("STRICT PROHIBITIONS (NEVER DO THESE):")
    idx_kb = prompt.index("VERIFIED KNOWLEDGE:\n<verified_knowledge>")
    idx_hist = prompt.index("SUPPLEMENTARY HISTORICAL CONTEXT (NON-AUTHORITATIVE TONE REFERENCE ONLY):\n<historical_context>")
    idx_cust = prompt.index("CUSTOMER MESSAGE:\n<customer_message>")

    assert idx_rules < idx_boundaries < idx_kb < idx_hist < idx_cust
    assert "SOLE authority" in prompt
    assert "repair prices" in prompt
    assert "OS/device versions" in prompt


def test_historical_context_limited_to_max_one_case_and_optional():
    # Phase 4.6 ablation set default MAX_RETRIEVED_CASES to 0 (KB-only prompt context)
    assert MAX_RETRIEVED_CASES == 0
    cases = [
        {"customer_text": f"Case {i}", "support_text": f"Reply {i}"}
        for i in range(5)
    ]
    assert build_historical_evidence(cases) == "No historical cases available."
    built_one = build_historical_evidence(cases, max_cases=1)
    assert "Historical example 1:" in built_one
    assert "Historical example 2:" not in built_one

    # Empty / disabled historical cases omit <historical_context> block cleanly
    prompt_kb_only = build_prompt(
        customer_message="Battery drains fast",
        intent="battery_charging",
        knowledge_text="TOPIC: Check battery usage\nAPPROVED ACTIONS:\n- Open Settings and tap Battery.",
        historical_text=build_historical_evidence([]),
    )
    assert "SUPPLEMENTARY HISTORICAL CONTEXT (NON-AUTHORITATIVE TONE REFERENCE ONLY):" not in prompt_kb_only


def test_generate_response_sends_single_historical_case_and_kb_authority():
    kb_map = _load_kb_map()
    cases = [
        {"customer_text": f"Old issue {i}", "support_text": f"Old answer {i}"}
        for i in range(5)
    ]
    captured = {}

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "INTRO: I understand how frustrating quick battery drain can be.\nCLOSING: Please reach out if you need further assistance."}

    def _fake_post(url, json=None, timeout=None):
        captured["prompt"] = json["prompt"]
        return _FakeResp()

    with patch("src.agent.generate_response.requests.post", side_effect=_fake_post):
        out = generate_response(
            customer_message="Battery draining quickly",
            intent="battery_charging",
            retrieved_cases=cases,
            verified_knowledge=[kb_map["APPLE-BAT-001"]],
        )

    assert "1. Open Settings and tap Battery." in out
    assert "I understand how frustrating quick battery drain can be." in out
    assert "SUPPLEMENTARY HISTORICAL CONTEXT (NON-AUTHORITATIVE TONE REFERENCE ONLY):" not in captured["prompt"]
    assert "Historical example 1:" not in captured["prompt"]
    assert "STRICT RULES:" in captured["prompt"]
    assert captured["prompt"].index("STRICT RULES:") < captured["prompt"].index("<customer_message>")


# ---------------------------------------------------------------------------
# 2. Shadow Mode, Safety Invariants, and Hallucination Rejections Preserved
# ---------------------------------------------------------------------------


def test_shadow_mode_default_and_safety_escalations_preserved(monkeypatch, caplog):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True

    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.94))
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.55, "keyword_match": 1.0}
    weak_cases = [{"customer_text": "x", "support_text": "y", "similarity": 0.12}]

    # Shadow mode skips KB-first auto-handle
    secret = "P45_PRIVATE_MARKER_7721 My battery drains quickly"
    with (
        caplog.at_level(logging.INFO),
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=weak_cases),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        shadow_res = svc.process(secret)
        gen_mock.assert_not_called()
    assert shadow_res["decision"] == "human_escalation"
    assert "P45_PRIVATE_MARKER_7721" not in caplog.text

    # Active mode still escalates hazards & replacements pre-retrieval
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    with patch.object(svc, "retrieve_knowledge") as kb_mock, patch("app.api.service.generate_response") as gen_mock:
        haz = svc.process("My battery is swollen and screen is lifting near the battery")
        rep = svc.process("How much does battery replacement cost?")
        kb_mock.assert_not_called()
        gen_mock.assert_not_called()
    assert haz["decision"] == "human_escalation"
    assert haz["response"] == SAFETY_ESCALATION_RESPONSE
    assert rep["decision"] == "human_escalation"
    assert rep["response"] is None


def test_hallucinations_remain_rejected():
    kb_map = _load_kb_map()
    bat4 = [kb_map["APPLE-BAT-004"]]
    bat5 = [kb_map["APPLE-BAT-005"]]

    assert validate_grounding(
        "Perform a force restart by holding the Sleep/Wake button and the Home button for 10 seconds.",
        bat4,
    )["grounded"] is False
    assert validate_grounding(
        "You can disable it by tapping the toggle next to Optimized Battery Charging.",
        bat5,
    )["grounded"] is False
    assert validate_response("Visit https://fake-fix.example.com", "Charging")["safe"] is False
    assert validate_response("Battery replacement is $89 under AppleCare warranty.", "Replace")["safe"] is False
    assert validate_response("Update to macOS 15.1 now.", "Mac charging")["safe"] is False
