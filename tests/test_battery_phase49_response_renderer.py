"""Phase 4.9 Deterministic Response Rendering & Action-Plan-Aware Validation Tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from src.agent.action_planner import build_action_plan
from src.agent.generate_response import (
    build_framing_prompt,
    generate_response,
    generate_response_with_trace,
)
from src.agent.grounding_validator import validate_grounding
from src.agent.response_renderer import (
    INTERNAL_ID_PATTERN,
    is_safe_conversational_framing,
    render_troubleshooting_response,
)


def _load_kb_map() -> dict[str, dict]:
    data = json.loads(Path("src/knowledge/knowledge_base.json").read_text(encoding="utf-8"))
    return {e["id"]: e for e in data["entries"]}


def test_deterministic_renderer_preserves_verbatim_steps_order_and_safety_first():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My iPhone battery drains very fast.",
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
    )
    rendered = render_troubleshooting_response(plan, customer_message="My iPhone battery drains very fast.")
    text = rendered["rendered_text"]

    # Safety warning placed strictly BEFORE numbered troubleshooting steps
    first_step_pos = text.index("1. ")
    assert "Important safety note:" in text
    assert text.index("Important safety note:") < first_step_pos

    # Verbatim approved actions & strict 1..N ordering
    last_pos = -1
    for idx, step in enumerate(plan["selected_actions"], start=1):
        prefix = f"{idx}. "
        pos = text.index(prefix)
        assert pos > last_pos
        last_pos = pos
        assert step["action_text"] in text

    # Zero internal KB or action IDs exposed to customers, while trace keeps them
    assert not INTERNAL_ID_PATTERN.search(text)
    assert len(rendered["trace"]) >= len(plan["selected_actions"])
    assert all(entry["action_id"].startswith("APPLE-BAT-001-") for entry in rendered["trace"])

    # Grounding validator accepts rendered plan cleanly with require_complete_plan=True
    ground = validate_grounding(
        response=text,
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
        customer_message="My iPhone battery drains very fast.",
        action_plan=plan,
        require_complete_plan=True,
    )
    assert ground["grounded"] is True
    assert any(a.get("source_role") == "safety_escalation" for a in ground["sentence_audit"])
    assert any(a.get("source_role") == "rendered_action" for a in ground["sentence_audit"])


def test_renderer_attaches_prerequisites_for_model_and_architecture_steps():
    kb_map = _load_kb_map()

    # iPhone 14+ prerequisite on APPLE-BAT-002 (battery health)
    plan_health = build_action_plan(
        customer_message="Where do I check my iPhone battery health maximum capacity?",
        intent="battery_charging",
        sub_intent="battery_health",
        verified_knowledge=[kb_map["APPLE-BAT-002"]],
    )
    rendered_health = render_troubleshooting_response(
        plan_health,
        customer_message="Where do I check my iPhone battery health maximum capacity?",
    )
    assert "iPhone 14" in rendered_health["rendered_text"]
    ground_health = validate_grounding(
        response=rendered_health["rendered_text"],
        verified_knowledge=[kb_map["APPLE-BAT-002"]],
        customer_message="Where do I check my iPhone battery health maximum capacity?",
        action_plan=plan_health,
        require_complete_plan=True,
    )
    assert ground_health["grounded"] is True

    # Intel-based Mac prerequisite on APPLE-BAT-007 (Mac charging issue)
    plan_mac = build_action_plan(
        customer_message="My MacBook Pro stays plugged in at 1 percent and says Not Charging.",
        intent="battery_charging",
        sub_intent="charging_issue",
        verified_knowledge=[kb_map["APPLE-BAT-007"]],
    )
    rendered_mac = render_troubleshooting_response(
        plan_mac,
        customer_message="My MacBook Pro stays plugged in at 1 percent and says Not Charging.",
    )
    assert "Intel" in rendered_mac["rendered_text"]
    ground_mac = validate_grounding(
        response=rendered_mac["rendered_text"],
        verified_knowledge=[kb_map["APPLE-BAT-007"]],
        customer_message="My MacBook Pro stays plugged in at 1 percent and says Not Charging.",
        action_plan=plan_mac,
        require_complete_plan=True,
    )
    assert ground_mac["grounded"] is True


def test_renderer_excludes_non_auto_recommendable_actions():
    plan = {
        "plan_id": "PLAN-APPLE-BAT-004",
        "plan_status": "ready",
        "can_execute_troubleshooting": True,
        "selected_kb_id": "APPLE-BAT-004",
        "source_kb_ids": ["APPLE-BAT-004"],
        "device_context": {"detected_devices": ["iphone"], "covered_devices": ["iphone"], "uncovered_devices": []},
        "safety_warnings": ["Stop charging if overheating occurs."],
        "selected_actions": [
            {
                "action_id": "APPLE-BAT-004-ACT-01",
                "kb_id": "APPLE-BAT-004",
                "step_number": 1,
                "action_text": "Plug the device into a working wall power outlet.",
                "prerequisites": [],
                "statement_type": "actionable_instruction",
                "safe_for_auto_recommendation": True,
            },
            {
                "action_id": "APPLE-BAT-004-ACT-99",
                "kb_id": "APPLE-BAT-004",
                "step_number": 2,
                "action_text": "Unsafe step that must never appear.",
                "prerequisites": [],
                "statement_type": "actionable_instruction",
                "safe_for_auto_recommendation": False,
            },
        ],
        "supporting_explanations": [],
        "escalation_instructions": [],
        "escalation_conditions": [],
    }
    out = render_troubleshooting_response(plan, customer_message="My iPhone will not charge")
    assert "Plug the device into a working wall power outlet." in out["rendered_text"]
    assert "Unsafe step that must never appear." not in out["rendered_text"]
    assert not INTERNAL_ID_PATTERN.search(out["rendered_text"])


def test_conversational_framing_validation_blocks_injected_instructions_and_allows_safe_lines():
    cust = "My iPhone battery drains fast."
    assert is_safe_conversational_framing(
        "I understand how frustrating quick battery drain can be.",
        customer_message=cust,
    ) is True
    assert is_safe_conversational_framing(
        "Please reach out again if you have any questions.",
        customer_message=cust,
    ) is True

    # Must reject ANY instruction verb, Settings path, version, price, URL, or wrong device
    for unsafe_line in [
        "Try force restarting your iPhone by pressing Volume Up.",
        "Open Settings > Battery to inspect apps.",
        "Update to iOS 18.2 to fix this immediately.",
        "A battery replacement costs $99 under AppleCare warranty.",
        "Visit https://support.apple.com for details.",
        "Check your Apple Watch settings first.",
    ]:
        assert is_safe_conversational_framing(unsafe_line, customer_message=cust) is False


def test_generate_response_llm_framing_fallback_on_timeout_and_unsafe_output():
    kb_map = _load_kb_map()
    kb1 = kb_map["APPLE-BAT-001"]

    # 1. Valid framing accepted + deterministic steps preserved verbatim
    class _GoodResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "response": (
                    "INTRO: I understand how frustrating quick battery drain can be.\n"
                    "CLOSING: Let us know if you need more help."
                )
            }

    with patch("src.agent.generate_response.requests.post", return_value=_GoodResp()):
        result = generate_response_with_trace(
            customer_message="My iPhone battery drains quickly.",
            intent="battery_charging",
            retrieved_cases=[],
            verified_knowledge=[kb1],
        )
    assert result["llm_framing_used"] is True
    assert "I understand how frustrating quick battery drain can be." in result["rendered_text"]
    assert "1. Open Settings and tap Battery." in result["rendered_text"]

    # 2. Unsafe LLM output ("force restart" / iOS 18.2) is discarded; deterministic steps succeed cleanly
    class _HallucinatedResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "response": (
                    "INTRO: Try force restarting your iPhone and update to iOS 18.2.\n"
                    "CLOSING: Open Settings > Battery right away."
                )
            }

    with patch("src.agent.generate_response.requests.post", return_value=_HallucinatedResp()):
        unsafe_result = generate_response_with_trace(
            customer_message="My iPhone battery drains quickly.",
            intent="battery_charging",
            retrieved_cases=[],
            verified_knowledge=[kb1],
        )
    assert unsafe_result["llm_framing_used"] is False
    assert "force restart" not in unsafe_result["rendered_text"].lower()
    assert "18.2" not in unsafe_result["rendered_text"]
    assert "1. Open Settings and tap Battery." in unsafe_result["rendered_text"]

    # 3. Timeout / connection outage falls back deterministically
    with patch("src.agent.generate_response.requests.post", side_effect=requests.Timeout("timed out")):
        fallback_text = generate_response(
            customer_message="My iPhone battery drains quickly.",
            intent="battery_charging",
            retrieved_cases=[],
            verified_knowledge=[kb1],
        )
    assert "1. Open Settings and tap Battery." in fallback_text

    # 4. Framing prompt asks ONLY for intro/closing, never historical cases
    plan = build_action_plan(
        customer_message="My iPhone battery drains quickly.",
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[kb1],
    )
    framing_prompt = build_framing_prompt("My iPhone battery drains quickly.", "battery_charging", plan)
    assert "INTRO:" in framing_prompt
    assert "CLOSING:" in framing_prompt


def test_require_complete_plan_rejects_omitted_or_reordered_steps():
    kb_map = _load_kb_map()
    plan = build_action_plan(
        customer_message="My iPhone battery drains very fast.",
        intent="battery_charging",
        sub_intent="battery_drain",
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
    )
    first_step = f"1. {plan['selected_actions'][0]['action_text']}"
    incomplete = validate_grounding(
        response=first_step,
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
        customer_message="My iPhone battery drains very fast.",
        action_plan=plan,
        require_complete_plan=True,
    )
    assert incomplete["grounded"] is False
    assert incomplete["unsupported_sentences"][0]["category"] == "incomplete_action_plan"

    # Out-of-order steps rejected
    reordered = (
        f"1. {plan['selected_actions'][1]['action_text']} "
        f"2. {plan['selected_actions'][0]['action_text']}"
    )
    out_of_order = validate_grounding(
        response=reordered,
        verified_knowledge=[kb_map["APPLE-BAT-001"]],
        customer_message="My iPhone battery drains very fast.",
        action_plan=plan,
        require_complete_plan=False,
    )
    assert out_of_order["grounded"] is False
    assert any(u["category"] == "unsupported_action_order" for u in out_of_order["unsupported_sentences"])


def test_all_troubleshooting_kb_articles_render_and_validate_cleanly():
    kb_map = _load_kb_map()
    device_queries = {
        "APPLE-BAT-001": ("battery_drain", "My iPhone battery is draining very quickly."),
        "APPLE-BAT-002": ("battery_health", "How do I check Battery Health maximum capacity on my iPhone?"),
        "APPLE-BAT-003": ("low_power_mode", "How do I turn on Low Power Mode on my iPhone?"),
        "APPLE-BAT-004": ("charging_issue", "My iPhone is not charging when plugged in."),
        "APPLE-BAT-005": ("charging_issue", "Why does Optimized Battery Charging pause my iPhone at 80 percent?"),
        "APPLE-BAT-006": ("charging_issue", "My iPhone shows a Liquid Detected alert when charging."),
        "APPLE-BAT-007": ("charging_issue", "My MacBook Pro stays plugged in at 1 percent and says Not Charging."),
        "APPLE-BAT-008": ("unexpected_shutdown", "My iPhone randomly shuts down when the battery still has charge."),
        "APPLE-BAT-009": ("overheating", "My iPhone showed a Temperature warning and gets too hot while charging."),
        "APPLE-BAT-010": (None, "My iPhone battery percentage jumps suddenly and needs automatic recalibration."),
    }
    for kb_id, (sub_intent, query) in device_queries.items():
        kb_entry = kb_map[kb_id]
        plan = build_action_plan(
            customer_message=query,
            intent="battery_charging",
            sub_intent=sub_intent,
            verified_knowledge=[kb_entry],
        )
        assert plan["can_execute_troubleshooting"] is True, kb_id
        rendered = render_troubleshooting_response(plan, customer_message=query)
        assert not INTERNAL_ID_PATTERN.search(rendered["rendered_text"]), kb_id
        ground = validate_grounding(
            response=rendered["rendered_text"],
            verified_knowledge=[kb_entry],
            customer_message=query,
            action_plan=plan,
            require_complete_plan=True,
        )
        assert ground["grounded"] is True, f"{kb_id}: {ground}"
