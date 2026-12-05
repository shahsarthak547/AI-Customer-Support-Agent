"""Backward-compatible structured approved-action extraction and device applicability helpers."""

from __future__ import annotations

import re
from typing import Any

VALID_STATEMENT_TYPES = frozenset({
    "actionable_instruction",
    "general_explanation",
    "safety_warning",
    "escalation_instruction",
})

DEVICE_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iphone", re.compile(r"\b(?:iphone|ios)\b", re.IGNORECASE)),
    ("ipad", re.compile(r"\b(?:ipad|ipados)\b", re.IGNORECASE)),
    ("mac", re.compile(r"\b(?:macbook(?:\s+(?:air|pro))?|mac|imac|macos|macbook\s+pro)\b", re.IGNORECASE)),
    ("apple_watch", re.compile(r"\b(?:apple\s+watch|watchos)\b", re.IGNORECASE)),
    ("ipod", re.compile(r"\b(?:ipod(?:\s+touch)?)\b", re.IGNORECASE)),
)

_SAFETY_WARNING_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|stop\s+(?:using|charging)|swelling|smoke|sparks?|burning\s+smell|leakage|crush|puncture)\b",
    re.IGNORECASE,
)
_ESCALATION_INSTRUCTION_RE = re.compile(
    r"\b(?:contact\s+apple\s+support|apple\s+authorized\s+service\s+provider|escalate|human\s+(?:support\s+)?specialist|service\s+evaluation|battery\s+diagnostics)\b",
    re.IGNORECASE,
)
_EXPLANATION_HINT_RE = re.compile(
    r"^(?:modern\s+apple|optimized\s+battery\s+charging|low\s+power\s+mode\s+(?:reduces|turns\s+off)|software\s+may|temporary\s+warming|as\s+a\s+battery\s+chemically\s+ages|lithium-ion\s+batteries|because\s+replacement\s+pricing)",
    re.IGNORECASE,
)


def detect_customer_device_families(customer_message: str | None) -> set[str]:
    """Return normalized Apple device families explicitly mentioned in text."""
    if not isinstance(customer_message, str) or not customer_message.strip():
        return set()
    families: set[str] = set()
    for family, pattern in DEVICE_FAMILY_PATTERNS:
        if pattern.search(customer_message):
            families.add(family)
    return families


def normalize_device_families(
    devices: list[str] | None,
    fallback_product: str | None = None,
) -> set[str]:
    """Normalize KB `device_applicability` (or `product`) values to device families."""
    candidates: list[str] = []
    if isinstance(devices, list):
        candidates.extend(str(d) for d in devices if isinstance(d, str) and d.strip())
    if not candidates and isinstance(fallback_product, str) and fallback_product.strip():
        candidates.append(fallback_product.strip())
    if not candidates:
        return set()
    return detect_customer_device_families(" ".join(candidates))


def is_device_applicable(
    applicable_devices: list[str] | None,
    customer_devices: set[str],
    fallback_product: str | None = None,
) -> bool:
    """Return True when no customer device constraint conflicts with KB device applicability."""
    if not customer_devices:
        return True
    kb_devices = normalize_device_families(applicable_devices, fallback_product=fallback_product)
    if not kb_devices:
        return True
    return bool(customer_devices & kb_devices)


def infer_statement_type(text: str, *, auto_handle_eligible: bool = True) -> str:
    """Conservatively classify a legacy flat KB `guidance` statement without inventing actions."""
    clean = text.strip()
    if _SAFETY_WARNING_RE.search(clean):
        return "safety_warning"
    if _ESCALATION_INSTRUCTION_RE.search(clean) and not clean.lower().startswith(
        ("open ", "tap ", "select ", "plug ", "check ", "leave ", "update ", "restart ", "review ", "disconnect ", "hold ")
    ):
        return "escalation_instruction"
    if not auto_handle_eligible:
        return "escalation_instruction"
    if _EXPLANATION_HINT_RE.search(clean):
        return "general_explanation"
    return "actionable_instruction"


def filter_kb_by_device_applicability(
    verified_knowledge: list[dict[str, Any]],
    customer_message: str | None = None,
) -> list[dict[str, Any]]:
    """Filter verified KB entries matching an explicitly stated customer device family."""
    if not isinstance(verified_knowledge, list):
        return []
    customer_devices = detect_customer_device_families(customer_message)
    verified = [
        item
        for item in verified_knowledge
        if isinstance(item, dict) and item.get("verification_status") in (None, "verified")
    ]
    if not customer_devices:
        return verified

    return [
        item
        for item in verified
        if is_device_applicable(
            item.get("device_applicability"),
            customer_devices,
            fallback_product=item.get("product"),
        )
    ]


def _normalize_action_record(
    raw_action: dict[str, Any],
    parent_item: dict[str, Any],
    index: int,
) -> dict[str, Any] | None:
    text = raw_action.get("action_text")
    if not isinstance(text, str) or not text.strip():
        return None
    stmt_type = raw_action.get("statement_type", "actionable_instruction")
    if stmt_type not in VALID_STATEMENT_TYPES:
        stmt_type = "actionable_instruction"

    kb_id = str(parent_item.get("id") or "KB")
    action_id = str(raw_action.get("action_id") or f"{kb_id}-ACT-{index:02d}")
    applicable_devices = raw_action.get("applicable_devices")
    if not isinstance(applicable_devices, list) or not applicable_devices:
        raw_devices = parent_item.get("device_applicability")
        applicable_devices = (
            [str(d) for d in raw_devices if isinstance(d, str) and d.strip()]
            if isinstance(raw_devices, list)
            else ([str(parent_item["product"])] if isinstance(parent_item.get("product"), str) else [])
        )

    sub_intents = raw_action.get("applicable_sub_intents")
    if not isinstance(sub_intents, list) or not sub_intents:
        parent_sub = parent_item.get("sub_intent")
        sub_intents = [str(parent_sub)] if isinstance(parent_sub, str) and parent_sub.strip() else []

    symptoms = raw_action.get("applicable_symptoms")
    if not isinstance(symptoms, list):
        raw_sym = parent_item.get("supported_symptoms")
        symptoms = [str(s) for s in raw_sym if isinstance(s, str)] if isinstance(raw_sym, list) else []

    prereqs = raw_action.get("prerequisites")
    prerequisites = [str(p) for p in prereqs if isinstance(p, str) and p.strip()] if isinstance(prereqs, list) else []

    sw = raw_action.get("safety_warnings")
    if not isinstance(sw, list):
        parent_sw = parent_item.get("safety_warnings")
        safety_warnings = [str(w) for w in parent_sw if isinstance(w, str) and w.strip()] if isinstance(parent_sw, list) else []
    else:
        safety_warnings = [str(w) for w in sw if isinstance(w, str) and w.strip()]

    ec = raw_action.get("escalation_conditions")
    if not isinstance(ec, list):
        parent_ec = parent_item.get("escalation_conditions")
        escalation_conditions = [str(c) for c in parent_ec if isinstance(c, str) and c.strip()] if isinstance(parent_ec, list) else []
    else:
        escalation_conditions = [str(c) for c in ec if isinstance(c, str) and c.strip()]

    auto_flag = raw_action.get("safe_for_auto_recommendation")
    if not isinstance(auto_flag, bool):
        parent_auto = parent_item.get("auto_handle_eligible", True) is not False
        auto_flag = bool(parent_auto and stmt_type in {"actionable_instruction", "general_explanation", "safety_warning", "escalation_instruction"})

    return {
        "kb_id": kb_id,
        "action_id": action_id,
        "action_text": text.strip(),
        "statement_type": stmt_type,
        "applicable_devices": applicable_devices,
        "applicable_sub_intents": sub_intents,
        "applicable_symptoms": symptoms,
        "prerequisites": prerequisites,
        "safety_warnings": safety_warnings,
        "escalation_conditions": escalation_conditions,
        "safe_for_auto_recommendation": auto_flag,
    }


def extract_approved_actions(
    verified_knowledge: list[dict[str, Any]],
    customer_message: str | None = None,
    *,
    include_non_auto: bool = False,
) -> list[dict[str, Any]]:
    """
    Extract verified structured actions cleanly from KB items.

    Falls back conservatively to legacy `guidance` strings when a KB fixture does
    not carry `approved_actions`, never fabricating instructions or device scope.
    """
    customer_devices = detect_customer_device_families(customer_message)
    filtered_items = filter_kb_by_device_applicability(verified_knowledge, customer_message=customer_message)

    actions: list[dict[str, Any]] = []
    for item in filtered_items:
        auto_eligible = item.get("auto_handle_eligible", True) is not False
        explicit_actions = item.get("approved_actions")

        if isinstance(explicit_actions, list) and explicit_actions:
            candidates = explicit_actions
        else:
            guidance = item.get("guidance", [])
            if not isinstance(guidance, list):
                continue
            candidates = [
                {
                    "action_text": step.strip(),
                    "statement_type": infer_statement_type(step, auto_handle_eligible=auto_eligible),
                    "safe_for_auto_recommendation": auto_eligible,
                }
                for step in guidance
                if isinstance(step, str) and step.strip()
            ]

        for idx, raw_action in enumerate(candidates, start=1):
            if not isinstance(raw_action, dict):
                continue
            normalized = _normalize_action_record(raw_action, item, idx)
            if not normalized:
                continue
            if not include_non_auto and not normalized["safe_for_auto_recommendation"]:
                continue
            if customer_devices and not is_device_applicable(
                normalized["applicable_devices"],
                customer_devices,
                fallback_product=item.get("product"),
            ):
                continue
            actions.append(normalized)

    return actions
