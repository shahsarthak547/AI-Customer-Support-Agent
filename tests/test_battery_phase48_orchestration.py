"""Phase 4.8 Deterministic Troubleshooting Orchestration & Validation Tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.api.service import SupportAgentService
from src.agent.action_planner import (
    build_action_plan,
    is_action_compatible_with_device_context,
    resolve_device_context,
)
from src.agent.battery_classifier import is_battery_shadow_mode
from src.agent.generate_response import build_plan_context, generate_response
from src.agent.grounding_validator import validate_grounding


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
    def __init__(self, label: str = "charging_issue", confidence: float = 0.93):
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
# 1. Deterministic Action Selection Schema & Step Ordering
# ---------------------------------------------------------------------------

def test_action_planner_produces_ordered_plan_with_ids_and_safety():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My iPhone will not charge when plugged in.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-004"]],
    )

    assert plan["plan_status"] == "ready"
    assert plan["can_execute_troubleshooting"] is True
    assert plan["selected_kb_id"] == "APPLE-BAT-004"
    assert plan["source_kb_ids"] == ["APPLE-BAT-004"]
    assert plan["safety_warnings"]
    assert plan["escalation_conditions"]
    assert [s["step_number"] for s in plan["selected_actions"]] == [1, 2, 3, 4]
    assert [s["action_id"] for s in plan["selected_actions"]] == [
        "APPLE-BAT-004-ACT-01",
        "APPLE-BAT-004-ACT-02",
        "APPLE-BAT-004-ACT-03",
        "APPLE-BAT-004-ACT-04",
    ]
    assert plan["escalation_instructions"][0]["action_id"] == "APPLE-BAT-004-ACT-05"

    rendered = build_plan_context(plan)
    assert rendered.index("SAFETY WARNINGS (HIGHEST PRIORITY):") < rendered.index("ORDERED APPROVED ACTIONS")
    assert "Step 1: Plug the device into a working wall power outlet" in rendered


# ---------------------------------------------------------------------------
# 2. Required Unknown, Ambiguous, and Cross-Device Scenarios
# ---------------------------------------------------------------------------

def test_macbook_query_with_iphone_kb_blocked():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My MacBook Pro won't charge past 80%",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-004"], kb_map["APPLE-BAT-005"]],
    )
    assert plan["can_execute_troubleshooting"] is False
    assert plan["plan_status"] == "device_mismatch"
    assert plan["selected_actions"] == []


def test_iphone_query_with_mac_kb_blocked():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My iPhone stays at 1 percent and will not charge",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-007"]],
    )
    assert plan["can_execute_troubleshooting"] is False
    assert plan["plan_status"] == "device_mismatch"
    assert plan["selected_actions"] == []


def test_ipad_query_excludes_iphone_specific_force_restart_action():
    iphone_specific_force_restart = {
        "action_id": "CUSTOM-IPHONE-FR",
        "action_text": "On iPhone, perform a force restart using the Side button.",
        "statement_type": "actionable_instruction",
        "applicable_devices": ["iPhone"],
        "applicable_sub_intents": ["charging_issue"],
        "prerequisites": ["iPhone hardware"],
        "safe_for_auto_recommendation": True,
    }
    ipad_ctx = resolve_device_context("My iPad won't turn on or charge.")
    assert ipad_ctx["status"] == "explicit"
    assert ipad_ctx["detected_devices"] == ["ipad"]
    assert is_action_compatible_with_device_context(iphone_specific_force_restart, ipad_ctx) is False

    kb_map = _load_kb_map()
    # APPLE-BAT-003 only contains iPhone-14/iPhone-15 actionable steps -> iPad yields device_mismatch cleanly
    ipad_lpm = build_action_plan(
        customer_message="How do I use Low Power Mode on my iPad?",
        intent="battery_charging",
        sub_intent="low_power_mode",
        verified_knowledge=[kb_map["APPLE-BAT-003"]],
    )
    assert ipad_lpm["can_execute_troubleshooting"] is False
    assert ipad_lpm["plan_status"] == "device_mismatch"
    assert ipad_lpm["selected_actions"] == []


def test_unknown_and_ambiguous_device_handling():
    kb_map = _load_kb_map()

    # Unknown device with single-device-specific KB (APPLE-BAT-002 = iPhone only) -> clarify/escalate
    unknown_single = build_action_plan(
        customer_message="My battery health dropped 4 percent in two months.",
        intent="battery_charging",
        sub_intent="battery_health",
        verified_knowledge=[kb_map["APPLE-BAT-002"]],
    )
    assert unknown_single["can_execute_troubleshooting"] is False
    assert unknown_single["plan_status"] == "clarification_needed"
    assert unknown_single["clarifying_question"]

    # Ambiguous device phrasing ("my Apple device") with single-device KB -> clarify/escalate
    ambig = build_action_plan(
        customer_message="Optimized Battery Charging keeps delaying charge on my Apple device.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-005"]],
    )
    assert ambig["can_execute_troubleshooting"] is False
    assert ambig["plan_status"] == "clarification_needed"

    # Liquid detection (APPLE-BAT-006) on generic "my phone" must NEVER fall back to APPLE-BAT-004 charging
    liquid_ambig = build_action_plan(
        customer_message="Liquid Detected in Lightning Connector popped up and now my phone won't charge.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-006"], kb_map["APPLE-BAT-004"]],
    )
    assert liquid_ambig["can_execute_troubleshooting"] is False
    assert liquid_ambig["plan_status"] == "liquid_safety_escalation"
    assert liquid_ambig["selected_kb_id"] == "APPLE-BAT-006"

    # Genuinely multi-device KB (APPLE-BAT-001: iPhone, iPad, Mac) allowed safely with no device named
    multi_ok = build_action_plan(
        customer_message="Battery drains fast overnight even on standby.",
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
    )
    assert multi_ok["can_execute_troubleshooting"] is True
    assert multi_ok["selected_kb_id"] == "APPLE-BAT-001"


def test_multiple_device_references_tracked_cleanly():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My Apple Watch and iPhone battery are both draining twice as fast today.",
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
    )
    assert plan["can_execute_troubleshooting"] is True
    assert plan["device_context"]["status"] == "multi_device"
    assert plan["device_context"]["covered_devices"] == ["iphone"]
    assert plan["device_context"]["uncovered_devices"] == ["apple_watch"]

    rendered = build_plan_context(plan)
    assert "UNSUPPORTED DEVICES IN QUERY (DO NOT INVENT STEPS FOR THESE): apple_watch" in rendered


# ---------------------------------------------------------------------------
# 3. Empty Action Plan Never Calls Ollama & Service Escalates Safely
# ---------------------------------------------------------------------------

def test_empty_action_plan_blocks_ollama_in_generate_response_and_service(monkeypatch):
    kb_map = _load_kb_map()
    with patch("src.agent.generate_response.requests.post") as post_mock:
        with pytest.raises(ValueError, match="does not apply"):
            generate_response(
                customer_message="My MacBook Pro battery is draining fast",
                intent="battery_charging",
                retrieved_cases=[],
                verified_knowledge=[kb_map["APPLE-BAT-005"]],
            )
    post_mock.assert_not_called()

    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("charging_issue", 0.94))
    with (
        patch.object(svc, "retrieve_knowledge", return_value=[{**kb_map["APPLE-BAT-005"], "similarity": 0.6, "keyword_match": 1.0}]),
        patch.object(svc, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.1}]),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        res = svc.process("My MacBook Pro won't charge past 80%")

    assert res["decision"] == "human_escalation"
    assert res["response"] is None
    gen_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Strengthened Action-Level Grounding Validation
# ---------------------------------------------------------------------------

def test_action_level_validation_checks_order_prerequisites_settings_and_paraphrases():
    kb_map = _load_kb_map()
    plan_bat4 = build_action_plan(
        customer_message="My iPhone will not charge when plugged in.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-004"]],
    )

    # Out-of-order steps (Step 4 force restart before Step 1 outlet check) -> rejected
    reordered = (
        "1. Leave the device connected to power for at least 30 minutes, then perform a force restart if it still does not charge and leave connected for another 30 minutes. "
        "2. Plug the device into a working wall power outlet using an undamaged Apple-certified cable and USB power adapter."
    )
    res_order = validate_grounding(
        reordered,
        [kb_map["APPLE-BAT-004"]],
        customer_message="My iPhone will not charge when plugged in.",
        action_plan=plan_bat4,
    )
    assert res_order["grounded"] is False
    assert any(u["category"] == "unsupported_action_order" for u in res_order["unsupported_sentences"])

    # In-order response passes with traceable action IDs
    ordered = (
        "1. Plug the device into a working wall power outlet using an undamaged Apple-certified cable and USB power adapter. "
        "2. Leave the device connected to power for at least 30 minutes, then perform a force restart if it still does not charge and leave connected for another 30 minutes."
    )
    res_ok = validate_grounding(
        ordered,
        [kb_map["APPLE-BAT-004"]],
        customer_message="My iPhone will not charge when plugged in.",
        action_plan=plan_bat4,
    )
    assert res_ok["grounded"] is True, res_ok

    # Unverified Settings breadcrumb -> rejected
    bad_nav = "Open Settings > General > Software Update to check battery firmware."
    assert validate_grounding(bad_nav, [kb_map["APPLE-BAT-001"]], customer_message="My iPhone battery drains")["grounded"] is False

    # Missing Intel prerequisite when advising Mac SMC reset -> rejected
    plan_bat7 = build_action_plan(
        customer_message="My MacBook Pro won't charge.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-007"]],
    )
    missing_intel = "Reset the System Management Controller and contact Apple Support if it still does not charge."
    res_prereq = validate_grounding(
        missing_intel,
        [kb_map["APPLE-BAT-007"]],
        customer_message="My MacBook Pro won't charge.",
        action_plan=plan_bat7,
    )
    assert res_prereq["grounded"] is False

    # Preserved safe paraphrases (P003 and K03)
    p003 = "Look for any apps that might be running in the background, especially Safari, and see if they have unusually high background activity."
    assert validate_grounding(p003, [kb_map["APPLE-BAT-001"]], customer_message="Why is my iPad battery draining so fast when I only use Safari for reading?")["grounded"] is True

    k03 = (
        "1. Open Settings on your iPhone and tap Battery. "
        "2. On iPhone 14 and earlier, select Low Power Mode. "
        "3. On iPhone 15 and later, tap Power Mode, then select Low Power Mode to enable it."
    )
    assert validate_grounding(k03, [kb_map["APPLE-BAT-003"]], customer_message="How do I turn on Low Power Mode on my iPhone?")["grounded"] is True


def test_phase48_shadow_mode_default_and_no_pii_leak(monkeypatch, caplog):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True

    svc = _make_service(battery_model=_DummyStage2Model("battery_drain", 0.92))
    kb_map = _load_kb_map()
    with (
        caplog.at_level(logging.INFO),
        patch.object(svc, "retrieve_knowledge", return_value=[{**kb_map["APPLE-BAT-001"], "similarity": 0.55, "keyword_match": 1.0}]),
        patch.object(svc, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.12}]),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        shadow = svc.process("PII_USER_TOKEN_8812 My iPhone battery drains fast")
    assert shadow["decision"] == "human_escalation"
    gen_mock.assert_not_called()
    assert "PII_USER_TOKEN_8812" not in caplog.text
