"""Phase 4.7 Deterministic Action Grounding & Response Reliability Tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE, is_battery_shadow_mode
from src.agent.generate_response import build_prompt, build_verified_knowledge, generate_response
from src.agent.grounding_validator import validate_grounding
from src.knowledge.approved_actions import (
    VALID_STATEMENT_TYPES,
    detect_customer_device_families,
    extract_approved_actions,
    filter_kb_by_device_applicability,
)

REQUIRED_ACTION_FIELDS = {
    "action_id",
    "action_text",
    "statement_type",
    "applicable_devices",
    "applicable_sub_intents",
    "applicable_symptoms",
    "prerequisites",
    "safety_warnings",
    "escalation_conditions",
    "safe_for_auto_recommendation",
}


def _load_kb_entries() -> list[dict]:
    data = json.loads(Path("src/knowledge/knowledge_base.json").read_text(encoding="utf-8"))
    return data["entries"]


def _load_kb_map() -> dict[str, dict]:
    return {e["id"]: e for e in _load_kb_entries()}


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
    def __init__(self, label: str = "overheating", confidence: float = 0.96):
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
# 1. Structured Approved-Action Schema & Backward Compatibility
# ---------------------------------------------------------------------------

def test_kb_approved_actions_schema_complete_and_faithful_to_guidance():
    entries = _load_kb_entries()
    assert len(entries) == 12

    seen_ids: set[str] = set()
    for entry in entries:
        actions = entry.get("approved_actions")
        assert isinstance(actions, list) and actions, f"Missing approved_actions in {entry['id']}"
        guidance_set = set(entry["guidance"])
        for action in actions:
            assert REQUIRED_ACTION_FIELDS.issubset(action.keys())
            assert action["action_id"] not in seen_ids
            seen_ids.add(action["action_id"])
            assert action["statement_type"] in VALID_STATEMENT_TYPES
            assert action["action_text"] in guidance_set
            assert isinstance(action["applicable_devices"], list) and action["applicable_devices"]
            assert isinstance(action["prerequisites"], list)
            if entry["id"] in {"APPLE-BAT-011", "APPLE-BAT-012"}:
                assert action["safe_for_auto_recommendation"] is False


def test_legacy_kb_fixture_without_approved_actions_extracts_cleanly():
    legacy_kb = [
        {
            "id": "LEGACY-BAT-01",
            "product": "iPhone",
            "intent": "battery_charging",
            "topic": "Check battery usage",
            "guidance": ["Open Settings and tap Battery."],
            "verification_status": "verified",
        }
    ]
    extracted = extract_approved_actions(legacy_kb)
    assert len(extracted) == 1
    assert extracted[0]["action_id"] == "LEGACY-BAT-01-ACT-01"
    assert extracted[0]["action_text"] == "Open Settings and tap Battery."
    assert extracted[0]["safe_for_auto_recommendation"] is True


# ---------------------------------------------------------------------------
# 2. Device Applicability & Generation Constraints
# ---------------------------------------------------------------------------

def test_device_applicability_filtering_blocks_s009_cross_device_leak():
    kb_map = _load_kb_map()
    mac_query = "My MacBook Pro battery isn't charging properly"
    assert detect_customer_device_families(mac_query) == {"mac"}

    mixed_kb = [kb_map["APPLE-BAT-007"], kb_map["APPLE-BAT-004"]]
    filtered = filter_kb_by_device_applicability(mixed_kb, customer_message=mac_query)
    assert [item["id"] for item in filtered] == ["APPLE-BAT-007"]

    rendered = build_verified_knowledge(mixed_kb, customer_message=mac_query)
    assert "APPLE-BAT-007-ACT-01" in rendered
    assert "APPLE-BAT-004" not in rendered
    assert "force restart" not in rendered.lower()
    assert rendered.index("SAFETY WARNINGS (HIGHEST PRIORITY):") < rendered.index("APPROVED ACTIONS:")

    # Validator also rejects wrong-device force restart step from APPLE-BAT-004 when MacBook queried
    s009_bad = (
        "Ensure that the power adapter, cable, and wall outlet are undamaged and securely connected. "
        "If the issue persists, leave the device connected to power for at least 30 minutes and perform a force restart."
    )
    res = validate_grounding(s009_bad, mixed_kb, customer_message=mac_query)
    assert res["grounded"] is False


def test_no_auto_recommendable_actions_renders_none_notice():
    kb_map = _load_kb_map()
    rendered = build_verified_knowledge([kb_map["APPLE-BAT-011"]], customer_message="Should I replace my iPhone battery?")
    assert "APPROVED ACTIONS:\n- None" in rendered


# ---------------------------------------------------------------------------
# 3. Instruction-Level Grounding Across All Five Statement Categories
# ---------------------------------------------------------------------------

def test_sentence_audit_distinguishes_all_five_statement_categories():
    kb_map = _load_kb_map()

    # Covers customer_context, safety_warning, actionable_instruction, escalation_instruction
    resp_charge = (
        'My iPad is showing "Not Charging" when plugged into the wall adapter. '
        "Plug the device into a working wall power outlet using an undamaged Apple-certified cable and USB power adapter. "
        "Inspect the charging cable and adapter for breakage or bent prongs, and stop using any damaged accessories. "
        "If the device still will not charge after trying another outlet, cable, and force restart, contact Apple Support or visit an Apple Authorized Service Provider for hardware evaluation."
    )
    res1 = validate_grounding(
        resp_charge,
        [kb_map["APPLE-BAT-004"]],
        customer_message="My iPad is plugged into the wall adapter and says Not Charging",
    )
    assert res1["grounded"] is True, res1
    types1 = [a["statement_type"] for a in res1["sentence_audit"]]
    assert types1 == [
        "customer_context",
        "actionable_instruction",
        "safety_warning",
        "escalation_instruction",
    ]
    assert res1["sentence_audit"][1]["matched_action_id"] == "APPLE-BAT-004-ACT-01"
    assert res1["sentence_audit"][3]["matched_action_id"] == "APPLE-BAT-004-ACT-05"

    # Covers general_explanation
    resp_lpm = (
        "Low Power Mode reduces power consumption by limiting certain background activities and features. "
        "On iPhone 15 and later, open Settings, tap Battery, select Power Mode, and select Low Power Mode."
    )
    res2 = validate_grounding(resp_lpm, [kb_map["APPLE-BAT-003"]], customer_message="How does Low Power Mode work on my iPhone?")
    assert res2["grounded"] is True, res2
    assert res2["sentence_audit"][0]["statement_type"] == "general_explanation"
    assert res2["sentence_audit"][0]["matched_action_id"] == "APPLE-BAT-003-ACT-01"
    assert res2["sentence_audit"][1]["statement_type"] == "actionable_instruction"
    assert res2["sentence_audit"][1]["matched_action_id"] == "APPLE-BAT-003-ACT-03"


def test_supported_paraphrase_k10_and_symptom_k06_pass_safely():
    kb_map = _load_kb_map()

    # K10 paraphrase ("version" for "release", "check"/"monitor" for "review"/"inspect")
    k10_reply = (
        "Your iPhone automatically recalibrates its battery during regular charge cycles. "
        "Please ensure your device is updated to the latest software version and check Battery Health in Settings to monitor app usage. "
        "Keep the device within normal operating temperatures and store it at around a 50 percent charge for long-term storage."
    )
    res_k10 = validate_grounding(
        k10_reply,
        [kb_map["APPLE-BAT-010"]],
        customer_message="Should I manually drain my battery to 0 percent to recalibrate it?",
    )
    assert res_k10["grounded"] is True, res_k10

    # K06 customer symptom recap mentioning supported symptom "Lightning connector"
    k06_reply = (
        'I understand that you are experiencing a "Liquid Detected" alert in your iPhone\'s Lightning connector when trying to charge. '
        "Disconnect the charging cable from the iPhone and unplug the adapter from power immediately."
    )
    res_k06 = validate_grounding(
        k06_reply,
        [kb_map["APPLE-BAT-006"]],
        customer_message="I see a liquid detected alert when charging my iPhone.",
    )
    assert res_k06["grounded"] is True, res_k06
    assert res_k06["sentence_audit"][0]["statement_type"] == "customer_context"


# ---------------------------------------------------------------------------
# 4. Polite Suggestions & Disguised Unsupported Instructions Must Reject
# ---------------------------------------------------------------------------

def test_polite_suggestions_gerunds_and_causal_hallucinations_rejected():
    kb_map = _load_kb_map()

    disguised_bad = [
        # S008 exact failure ("adjust" vs approved "review")
        (
            "APPLE-BAT-005",
            "Your iPhone stopped charging at 80% because of Optimized Battery Charging.",
            "Open Settings, tap Battery, and check Charging or Battery Health & Charging to review or adjust Optimized Battery Charging settings.",
        ),
        # Polite suggestion with unsupported mutating verb
        (
            "APPLE-BAT-001",
            "My iPhone battery drains quickly.",
            "Hello, I understand your concern! You might also consider disabling Background App Refresh to extend battery life.",
        ),
        # Gerund phrasing without imperative start
        (
            "APPLE-BAT-001",
            "My iPhone battery drains quickly.",
            "Many users find calibrating the battery helpful for inaccurate charge readings.",
        ),
        # Polite suggestion for full drain cycle
        (
            "APPLE-BAT-001",
            "My iPhone battery drains fast.",
            "It can be helpful to drain the battery completely to recalibrate the percentage.",
        ),
        # Polite suggestion to reset network settings
        (
            "APPLE-BAT-004",
            "My iPhone will not charge.",
            "You could try resetting network settings to see if charging resumes.",
        ),
        # P006 causal explanation hallucination
        (
            "APPLE-BAT-010",
            "Why does my battery percentage drop quickly after unplugging?",
            "If your battery percentage drops fast right after unplugging from the charger, it might be due to the device automatically recalibrating its maximum capacity and peak performance reporting during regular daily charge cycles.",
        ),
        # P015 unsupported definition
        (
            "APPLE-BAT-002",
            "What does Battery Health maximum capacity mean?",
            "Battery Health maximum capacity refers to the highest level of battery capacity that your iPhone is capable of maintaining.",
        ),
    ]

    for kb_id, query, reply in disguised_bad:
        res = validate_grounding(reply, [kb_map[kb_id]], customer_message=query)
        assert res["grounded"] is False, f"Should have rejected disguised/unsupported output for {kb_id}: {reply}"


# ---------------------------------------------------------------------------
# 5. Shadow Mode Default, Safety Pre-Retrieval Escalation & No PII Leak
# ---------------------------------------------------------------------------

def test_phase47_preserves_shadow_mode_safety_and_privacy(monkeypatch, caplog):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    assert is_battery_shadow_mode() is True

    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(battery_model=_DummyStage2Model("overheating", 0.96))

    with patch.object(svc, "retrieve") as ret_mock, patch("app.api.service.generate_response") as gen_mock:
        with caplog.at_level(logging.INFO):
            res = svc.process("My iPhone battery is swelling and smoking, call 555-0199")

    assert res["decision"] == "human_escalation"
    assert res["response"] == SAFETY_ESCALATION_RESPONSE
    ret_mock.assert_not_called()
    gen_mock.assert_not_called()
    assert "555-0199" not in caplog.text
