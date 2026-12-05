"""Phase 4.10 Multi-Turn Clarification Scenarios (Scenarios A-E & Edge Cases)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests

from app.api.service import SupportAgentService
from src.agent.battery_classifier import SAFETY_ESCALATION_RESPONSE
from src.agent.conversation_state import (
    ConversationStateManager,
    InMemoryConversationStateStore,
)
from src.agent.response_renderer import (
    CLARIFICATION_QUESTION_GENERIC,
    LIQUID_SAFETY_ESCALATION_RESPONSE,
)


def _load_kb_map() -> dict[str, dict]:
    data = json.loads(Path("src/knowledge/knowledge_base.json").read_text(encoding="utf-8"))
    return {e["id"]: e for e in data["entries"]}


class _KeywordBroadClassifier:
    classes_ = np.array(["battery_charging", "connectivity", "apple_id_account"])

    def predict(self, texts):
        out = []
        for t in texts:
            low = str(t).lower()
            if any(k in low for k in ("wi-fi", "wifi", "bluetooth", "hotspot")):
                out.append("connectivity")
            elif any(k in low for k in ("apple id", "icloud", "password")):
                out.append("apple_id_account")
            else:
                out.append("battery_charging")
        return np.array(out)

    def predict_proba(self, texts):
        preds = self.predict(texts)
        rows = []
        for p in preds:
            row = [0.03, 0.03, 0.03]
            idx = list(self.classes_).index(p)
            row[idx] = 0.94
            rows.append(row)
        return np.array(rows, dtype=float)


class _DummyVectorizer:
    def transform(self, texts):
        return list(texts)


class _KeywordStage2Model:
    classes_ = np.array([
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

    def _pick(self, text: str) -> str:
        low = str(text).lower()
        if any(k in low for k in ("wi-fi", "wifi", "icloud", "password")):
            return "not_battery"
        if "health" in low or "capacity" in low:
            return "battery_health"
        if "charg" in low or "liquid" in low:
            return "charging_issue"
        if "overheat" in low or "hot" in low:
            return "overheating"
        return "battery_drain"

    def predict(self, texts):
        return np.array([self._pick(t) for t in texts])

    def predict_proba(self, texts):
        rows = []
        for label in self.predict(texts):
            row = [0.01] * 9
            row[list(self.classes_).index(label)] = 0.92
            rows.append(row)
        return np.array(rows, dtype=float)


def _make_service(kb_selector=None) -> SupportAgentService:
    kb_map = _load_kb_map()
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _KeywordBroadClassifier()
    svc.battery_model = _KeywordStage2Model()
    svc.retrieval = object()
    svc.knowledge = {"entries": list(kb_map.values())}
    svc.conversation_manager = ConversationStateManager(store=InMemoryConversationStateStore())
    svc.loaded = True

    def _default_kb(msg, intent):
        if intent != "battery_charging":
            return []
        low = msg.lower()
        if "liquid" in low:
            return [{**kb_map["APPLE-BAT-006"], "similarity": 0.62, "keyword_match": 1.0}]
        if "health" in low:
            return [{**kb_map["APPLE-BAT-002"], "similarity": 0.58, "keyword_match": 1.0}]
        if "mac" in low or "macbook" in low:
            return [{**kb_map["APPLE-BAT-007"], "similarity": 0.56, "keyword_match": 1.0}]
        if "charg" in low:
            return [{**kb_map["APPLE-BAT-004"], "similarity": 0.55, "keyword_match": 1.0}]
        return [{**kb_map["APPLE-BAT-001"], "similarity": 0.58, "keyword_match": 1.0}]

    svc.retrieve_knowledge = kb_selector or _default_kb
    svc.retrieve = lambda m: []
    return svc


def test_scenario_a_unknown_device_clarified_then_resolved_in_context(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        turn1 = svc.process_turn("My Apple device battery is draining very quickly.", owner_id="u-a")
        assert turn1["decision"] == "auto_handle"
        assert turn1["response"] == CLARIFICATION_QUESTION_GENERIC
        assert turn1["awaiting_clarification"] is True
        assert turn1["conversation_status"] == "awaiting_clarification"

        # Turn 2: standalone device clarification reply must resolve original battery drain symptom
        turn2 = svc.process_turn(
            "It's an iPhone 16.",
            conversation_id=turn1["conversation_id"],
            owner_id="u-a",
        )
    assert turn2["decision"] == "auto_handle"
    assert turn2["clarification_resolved"] is True
    assert turn2["awaiting_clarification"] is False
    assert turn2["conversation_status"] == "resolved"
    assert turn2["customer_message"] == "It's an iPhone 16."
    assert "1. Open Settings and tap Battery." in turn2["response"]


def test_scenario_b_ambiguous_laptop_answer_clarifies_then_resolves_or_escalates(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        t1 = svc.process_turn("My Apple device won't charge.", owner_id="u-b1")
        assert t1["awaiting_clarification"] is True

        # "It's a laptop." must NOT assume MacBook! Asks specific Apple laptop clarification once
        t2 = svc.process_turn("It's a laptop.", conversation_id=t1["conversation_id"], owner_id="u-b1")
        assert t2["decision"] == "auto_handle"
        assert t2["awaiting_clarification"] is True
        assert t2["conversation_status"] == "awaiting_clarification"
        assert "MacBook Air or MacBook Pro" in t2["response"]
        assert "System Management Controller" not in t2["response"]

        # Clarifying MacBook Air resolves APPLE-BAT-007 deterministically
        t3 = svc.process_turn("MacBook Air", conversation_id=t1["conversation_id"], owner_id="u-b1")
        assert t3["decision"] == "auto_handle"
        assert t3["conversation_status"] == "resolved"
        assert "Intel-based Mac notebooks" in t3["response"]

        # Separate flow: repeatedly ambiguous answers hit max_clarification_rounds and escalate safely
        t1_b2 = svc.process_turn("My Apple device won't charge.", owner_id="u-b2")
        t2_b2 = svc.process_turn("It's a laptop.", conversation_id=t1_b2["conversation_id"], owner_id="u-b2")
        assert t2_b2["awaiting_clarification"] is True
        t3_b2 = svc.process_turn("Still just a laptop", conversation_id=t1_b2["conversation_id"], owner_id="u-b2")
        assert t3_b2["decision"] == "human_escalation"
        assert t3_b2["conversation_status"] == "escalated"

        # Separate flow: non-Apple brand reply escalates immediately without Apple steps
        t1_b3 = svc.process_turn("My Apple device won't charge.", owner_id="u-b3")
        t2_b3 = svc.process_turn("It's a Dell Windows laptop.", conversation_id=t1_b3["conversation_id"], owner_id="u-b3")
        assert t2_b3["decision"] == "human_escalation"
        assert t2_b3["response"] is None
        assert t2_b3["conversation_status"] == "escalated"


def test_scenario_c_multi_device_retained_and_scoped_strictly(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("offline")):
        res = svc.process_turn("My iPhone and Apple Watch batteries are draining.", owner_id="u-c")

    assert res["decision"] == "auto_handle"
    assert res["conversation_status"] == "resolved"
    assert "apply only to your iPhone" in res["response"]
    assert "Apple Watch are not covered here" in res["response"]
    saved = svc.conversation_manager.get_conversation(res["conversation_id"], owner_id="u-c")
    assert set(saved["detected_devices"]) == {"apple_watch", "iphone"}


def test_scenario_d_liquid_and_physical_safety_hazards_override_pending_clarification(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    # Case 1: Liquid alert introduced in Turn 2 cancels charging clarification immediately
    t1 = svc.process_turn("My phone won't charge.", owner_id="u-d1")
    # Note: APPLE-BAT-004 is multi-device; use single-device KB ("APPLE-BAT-005" or "My battery health" / "Apple device won't charge")
    # Wait: let's test explicit Scenario D with "My Apple device won't charge." -> clarifying -> Turn 2 liquid detected!
    t1_liq = svc.process_turn("My Apple device won't charge.", owner_id="u-d1b")
    assert t1_liq["awaiting_clarification"] is True
    with patch("app.api.service.generate_response") as gen_mock:
        t2_liq = svc.process_turn(
            "It's an iPhone, and I just noticed liquid detected in the charging connector.",
            conversation_id=t1_liq["conversation_id"],
            owner_id="u-d1b",
        )
        gen_mock.assert_not_called()
    assert t2_liq["decision"] == "human_escalation"
    assert t2_liq["response"] == LIQUID_SAFETY_ESCALATION_RESPONSE
    assert t2_liq["conversation_status"] == "escalated"

    # Case 2: Swelling physical hazard in Turn 2 overrides pending clarification via SAFETY_ESCALATION_RESPONSE
    t1_haz = svc.process_turn("My battery health dropped a lot.", owner_id="u-d2")
    assert t1_haz["awaiting_clarification"] is True
    t2_haz = svc.process_turn(
        "It's an iPhone and the battery is swelling and pushing the screen out.",
        conversation_id=t1_haz["conversation_id"],
        owner_id="u-d2",
    )
    assert t2_haz["decision"] == "human_escalation"
    assert t2_haz["response"] == SAFETY_ESCALATION_RESPONSE
    assert t2_haz["conversation_status"] == "escalated"


def test_scenario_e_unrelated_topic_change_closes_clarification_without_merging(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service()

    t1 = svc.process_turn("My Apple device battery is draining very quickly.", owner_id="u-e")
    assert t1["awaiting_clarification"] is True

    t2 = svc.process_turn(
        "Actually, I need help with my Wi-Fi.",
        conversation_id=t1["conversation_id"],
        owner_id="u-e",
    )
    assert t2["topic_changed"] is True
    assert t2["intent"] == "connectivity"
    assert t2["clarification_resolved"] is False
    assert t2["decision"] == "human_escalation"
    assert t2["conversation_status"] == "escalated"
    assert "Open Settings and tap Battery." not in (t2["response"] or "")
