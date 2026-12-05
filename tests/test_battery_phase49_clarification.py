"""Phase 4.9 Safe Clarification & Ambiguous Device Handling Tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.api.service import SupportAgentService
from src.agent.action_planner import build_action_plan
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE
from src.agent.grounding_validator import validate_grounding
from src.agent.response_renderer import (
    CLARIFICATION_QUESTION_GENERIC,
    LIQUID_SAFETY_ESCALATION_RESPONSE,
    render_clarification_response,
    render_troubleshooting_response,
)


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
        return np.array([[0.94, 0.06] for _ in features])


class _DummyStage2Model:
    def __init__(self, label: str = "battery_health", confidence: float = 0.92):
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


def _make_service(sub_intent: str = "battery_health") -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier()
    svc.battery_model = _DummyStage2Model(sub_intent, 0.92)
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True
    return svc


def test_example_a_unknown_device_with_single_device_kb_asks_safe_clarification(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat2 = {**kb_map["APPLE-BAT-002"], "similarity": 0.56, "keyword_match": 1.0}
    svc = _make_service("battery_health")

    msg = "My battery health dropped a lot recently."
    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat2]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        res = svc.process(msg)
        gen_mock.assert_not_called()

    assert res["decision"] == "auto_handle"
    assert res["response"] == CLARIFICATION_QUESTION_GENERIC
    assert "Settings >" not in res["response"]
    assert res["retrieval_info"]["clarification_used"] is True
    assert res["retrieval_info"]["action_plan_status"] == "clarification_needed"


def test_example_b_partially_covered_multi_device_scopes_strictly_to_covered_device(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.58, "keyword_match": 1.0}

    msg = "My Apple Watch and iPhone are both draining fast."
    plan = build_action_plan(
        customer_message=msg,
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[bat1],
    )
    assert plan["plan_status"] == "ready"
    assert plan["can_execute_troubleshooting"] is True
    assert plan["device_context"]["covered_devices"] == ["iphone"]
    assert plan["device_context"]["uncovered_devices"] == ["apple_watch"]

    rendered = render_troubleshooting_response(plan, customer_message=msg)
    text = rendered["rendered_text"]
    assert "apply only to your iPhone" in text
    assert "Apple Watch are not covered here" in text
    assert "Watch app" not in text

    ground = validate_grounding(
        response=text,
        verified_knowledge=[bat1],
        customer_message=msg,
        action_plan=plan,
        require_complete_plan=True,
    )
    assert ground["grounded"] is True

    import requests

    svc = _make_service("battery_drain")
    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("timeout")),
    ):
        svc_res = svc.process(msg)
    assert svc_res["decision"] == "auto_handle"
    assert "apply only to your iPhone" in svc_res["response"]
    assert "Apple Watch are not covered here" in svc_res["response"]


def test_example_c_liquid_detection_always_escalates_even_on_ambiguous_phone(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat6 = {**kb_map["APPLE-BAT-006"], "similarity": 0.62, "keyword_match": 1.0}
    bat4 = {**kb_map["APPLE-BAT-004"], "similarity": 0.45, "keyword_match": 1.0}
    svc = _make_service("charging_issue")

    for msg in [
        "Liquid Detected in Lightning Connector popped up and now my phone won't charge.",
        "My iPhone says Liquid Detected in USB-C connector and will not charge.",
    ]:
        with (
            patch.object(svc, "retrieve_knowledge", return_value=[bat6, bat4]),
            patch.object(svc, "retrieve", return_value=[]),
            patch("app.api.service.generate_response") as gen_mock,
        ):
            res = svc.process(msg)
            gen_mock.assert_not_called()

        assert res["decision"] == "human_escalation"
        assert res["response"] == LIQUID_SAFETY_ESCALATION_RESPONSE
        assert res["retrieval_info"]["action_plan_status"] == "liquid_safety_escalation"
        assert res["retrieval_info"]["clarification_used"] is False


def test_physical_hazards_and_unsupported_device_mismatch_never_use_clarification(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    kb_map = _load_kb_map()
    bat1 = {**kb_map["APPLE-BAT-001"], "similarity": 0.60, "keyword_match": 1.0}
    svc = _make_service("overheating")

    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        haz = svc.process("My phone battery is swollen and emitting smoke.")
        gen_mock.assert_not_called()
    assert haz["decision"] == "human_escalation"
    assert haz["response"] == SAFETY_ESCALATION_RESPONSE

    # Device exclusively uncovered (Apple Watch only) -> device_mismatch escalation, never auto_handle clarification
    with (
        patch.object(svc, "retrieve_knowledge", return_value=[bat1]),
        patch.object(svc, "retrieve", return_value=[]),
        patch("app.api.service.generate_response") as gen_mock,
    ):
        watch = svc.process("My Apple Watch battery drains rapidly every morning.")
        gen_mock.assert_not_called()
    assert watch["decision"] == "human_escalation"
    assert watch["response"] is None
    assert watch["retrieval_info"]["action_plan_status"] == "device_mismatch"


def test_clarification_grounding_validator_rejects_smuggled_instructions():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My battery health dropped a lot recently.",
        intent="battery_charging",
        sub_intent="battery_health",
        verified_knowledge=[kb_map["APPLE-BAT-002"]],
    )
    assert plan["plan_status"] == "clarification_needed"

    clean = render_clarification_response(plan, customer_message="My battery health dropped a lot recently.")
    assert validate_grounding(
        response=clean["rendered_text"],
        verified_knowledge=[kb_map["APPLE-BAT-002"]],
        customer_message="My battery health dropped a lot recently.",
        action_plan=plan,
    )["grounded"] is True

    # Any troubleshooting steps / Settings path / numbers inside clarification MUST fail closed
    for smuggled in [
        "Which device are you using? Meanwhile tap Settings > Battery to check.",
        "Which device are you using? Force restart your phone and update to iOS 18.1.",
        "Which device are you using — an iPhone, iPad, or Mac?",  # double-check clean variant still passes!
    ]:
        out = validate_grounding(
            response=smuggled,
            verified_knowledge=[kb_map["APPLE-BAT-002"]],
            customer_message="My battery health dropped a lot recently.",
            action_plan=plan,
        )
        if "Settings >" in smuggled or "18.1" in smuggled:
            assert out["grounded"] is False
        else:
            assert out["grounded"] is True
