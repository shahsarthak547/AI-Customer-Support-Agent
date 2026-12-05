"""Phase 4.1 Battery Knowledge Base Expansion & Retrieval Safety Tests."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from app.api.service import SupportAgentService
from src.agent.battery_classifier import (
    DEFAULT_BATTERY_CONFIDENCE_THRESHOLD,
    SAFETY_ESCALATION_RESPONSE,
)
from src.agent.escalation import decide_escalation
from src.agent.grounding_validator import validate_grounding
from src.agent.response_validator import validate_response
from src.knowledge import knowledge_search
from src.knowledge.knowledge_search import load_knowledge, search_knowledge

KB_PATH = Path("src/knowledge/knowledge_base.json")


# ---------------------------------------------------------------------------
# 1. Knowledge Base Schema, Attribution & Safety Policy Integrity
# ---------------------------------------------------------------------------


def test_expanded_kb_schema_sources_and_no_fabricated_pricing():
    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    entries = data["entries"]
    assert len(entries) == 12
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))

    required_fields = {
        "id",
        "product",
        "device_applicability",
        "intent",
        "sub_intent",
        "topic",
        "title",
        "keywords",
        "supported_symptoms",
        "guidance",
        "safety_warnings",
        "escalation_conditions",
        "source",
        "source_title",
        "source_references",
        "verification_status",
    }

    for entry in entries:
        assert required_fields.issubset(entry.keys()), f"Missing fields in {entry['id']}"
        assert entry["verification_status"] == "verified"
        assert entry["source"].startswith("https://support.apple.com/") or entry["source"].startswith("https://www.apple.com/")
        for ref in entry["source_references"]:
            assert ref.startswith("https://support.apple.com/") or ref.startswith("https://www.apple.com/")

        guidance_blob = " ".join(entry["guidance"])
        assert "http://" not in guidance_blob and "https://" not in guidance_blob
        assert not re.search(r"[$₹€£]\s*\d+", guidance_blob), f"Price leak in {entry['id']}"

    # Physical hazard article must never advise continuing use or charging
    hazard_entry = next(e for e in entries if e["id"] == "APPLE-BAT-012")
    hazard_text = " ".join(hazard_entry["guidance"]).lower()
    assert "stop using, charging" in hazard_text

    # Confirm broad battery sub-intent coverage across KB entries
    covered_sub_intents = {e["sub_intent"] for e in entries}
    assert {
        "battery_drain",
        "battery_health",
        "low_power_mode",
        "charging_issue",
        "unexpected_shutdown",
        "overheating",
        "battery_replacement",
        "other_battery",
    }.issubset(covered_sub_intents)


# ---------------------------------------------------------------------------
# 2. Retrieval Coverage, Ranking, and Exclusion of Non-Battery Noise
# ---------------------------------------------------------------------------


def test_expanded_kb_retrieves_expected_articles_for_new_topics():
    kb = load_knowledge()
    cases = [
        ("My iPhone won't charge at all when plugged in", "APPLE-BAT-004"),
        ("Why did my iPhone stop charging at 80 percent?", "APPLE-BAT-005"),
        ("Liquid Detected in Lightning Connector alert popped up", "APPLE-BAT-006"),
        ("My MacBook Pro stays at 1 percent and says Not Charging", "APPLE-BAT-007"),
        ("My phone unexpectedly shuts down at 30 percent battery", "APPLE-BAT-008"),
        ("iPhone displayed a Temperature warning and feels too hot", "APPLE-BAT-009"),
        ("My battery percentage jumps erratically from 45 percent to 15", "APPLE-BAT-010"),
        ("How much does a battery replacement cost at Apple Store?", "APPLE-BAT-011"),
        ("There is a screen lifting near the battery and swelling", "APPLE-BAT-012"),
    ]
    for query, expected_id in cases:
        hits = search_knowledge(query, kb)
        assert hits, f"Expected KB hit for {query!r}"
        assert hits[0]["id"] == expected_id, f"Expected {expected_id} first for {query!r}, got {[h['id'] for h in hits]}"


def test_unrelated_queries_mentioning_battery_do_not_false_match_kb():
    kb = load_knowledge()
    unrelated_queries = [
        "AirPods Bluetooth audio cuts out when my iPhone battery is 90 percent",
        "App Store billed me twice for a subscription while charging my phone",
        "Camera portrait mode blurs poorly indoors regardless of battery level",
        "My MacBook keyboard spacebar key sticks even with full battery",
    ]
    for query in unrelated_queries:
        assert search_knowledge(query, kb) == [], f"Unexpected KB match for unrelated query: {query!r}"


def test_guidance_steps_are_not_indexed_for_relevance(tmp_path, monkeypatch):
    data = {
        "entries": [
            {
                "id": "TEST-GUIDANCE-ONLY",
                "product": "iPhone",
                "intent": "battery_charging",
                "topic": "Check battery usage",
                "keywords": ["battery usage"],
                "supported_symptoms": ["excessive battery drain"],
                "guidance": ["Inspect unicorn telemetry diagnostic panel."],
                "source": "https://support.apple.com/en-in/120745",
                "verification_status": "verified",
            }
        ]
    }
    path = tmp_path / "kb.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(knowledge_search, "KNOWLEDGE_PATH", path)
    kb = load_knowledge()
    assert search_knowledge("unicorn telemetry diagnostic", kb) == []


# ---------------------------------------------------------------------------
# 3. Safety, Grounding, and Threshold Invariants Preserved
# ---------------------------------------------------------------------------


def test_thresholds_and_escalation_invariants_unchanged():
    assert DEFAULT_BATTERY_CONFIDENCE_THRESHOLD == 0.65
    sig = inspect.signature(decide_escalation)
    assert sig.parameters["min_retrieval_similarity"].default == 0.35
    assert sig.parameters["min_classifier_confidence"].default == 0.80


def test_safety_and_replacement_still_escalate_in_active_mode(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = SupportAgentService()
    svc.load()

    with patch.object(svc, "retrieve") as ret_mock, patch("app.api.service.generate_response") as gen_mock:
        hazard = svc.process("My iPhone battery is swelling and screen is lifting near the battery")
        replacement = svc.process("How much does an Apple Store battery replacement cost?")
        ret_mock.assert_not_called()
        gen_mock.assert_not_called()

    assert hazard["decision"] == "human_escalation"
    assert hazard["response"] == SAFETY_ESCALATION_RESPONSE
    assert replacement["decision"] == "human_escalation"
    assert replacement["response"] is None


def test_grounding_and_response_validators_enforce_safety_on_new_kb():
    kb = load_knowledge()
    liquid_hits = search_knowledge("Liquid Detected in Lightning Connector alert", kb)
    assert liquid_hits and liquid_hits[0]["id"] == "APPLE-BAT-006"

    safe_reply = (
        "Disconnect the charging cable from the iPhone and unplug the adapter immediately. "
        "Do not use external heat sources such as a hairdryer or put it in a bag of rice."
    )
    assert validate_response(safe_reply, customer_message="Liquid detected alert")["safe"] is True
    assert validate_grounding(safe_reply, liquid_hits)["grounded"] is True

    # Unsupported fabricated troubleshooting must still fail grounding
    fabricated_reply = "Open Settings and run a deep battery cache reset in Safari."
    assert validate_grounding(fabricated_reply, liquid_hits)["grounded"] is False

    # Unverified URLs in responses must still be rejected
    url_reply = "Visit https://unverified-repair.example.com to fix charging."
    assert validate_response(url_reply, customer_message="Charging issue")["safe"] is False


def test_retrieval_eval_dataset_is_disjoint_and_has_minimum_size():
    eval_df = pd.read_csv("data/pilot/battery_retrieval_eval_68.csv", keep_default_na=False)
    train_test_df = pd.read_csv("data/processed/apple/battery_combined_training_ready.csv", keep_default_na=False)
    gold_df = pd.read_csv("data/golden/apple_golden_200_labeled.csv", keep_default_na=False)
    pilot_df = pd.read_csv("data/pilot/battery_pilot_eval_72.csv", keep_default_na=False)

    assert len(eval_df) >= 60
    eval_queries = {q.strip().lower() for q in eval_df["query"]}
    existing_texts = {
        t.strip().lower()
        for t in (
            list(train_test_df["customer_text"])
            + list(gold_df["customer_text"])
            + list(pilot_df["customer_text"])
        )
    }
    assert len(eval_queries.intersection(existing_texts)) == 0
