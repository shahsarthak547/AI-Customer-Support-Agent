"""Deterministic pre-generation troubleshooting action planner and device resolver."""

from __future__ import annotations

import re
from typing import Any

from src.agent.escalation import NON_TROUBLESHOOTING_SUB_INTENTS, is_troubleshooting_kb_entry
from src.knowledge.approved_actions import (
    detect_customer_device_families,
    extract_approved_actions,
    is_device_applicable,
    normalize_device_families,
)

AMBIGUOUS_DEVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bapple\s+(?:devices?|products?|gadgets?)\b", re.IGNORECASE),
    re.compile(r"\b(?:my|the|this|a)\s+(?:devices?|phone|tablet|laptop|computer|watch|notebook|desktop)\b", re.IGNORECASE),
    re.compile(r"\b(?:laptop|notebook|computer|desktop|pc|tablet)\b", re.IGNORECASE),
    re.compile(r"\b(?:iphone\s+or\s+ipad|ipad\s+or\s+iphone|mac\s+or\s+ipad|phone\s+or\s+tablet)\b", re.IGNORECASE),
)

LAPTOP_AMBIGUOUS_RE = re.compile(r"\b(?:laptop|notebook|computer|desktop|pc)\b", re.IGNORECASE)
NON_APPLE_DEVICE_RE = re.compile(
    r"\b(?:android|samsung|galaxy|pixel|windows|dell|hp|lenovo|thinkpad|asus|acer|surface|chromebook|oneplus|xiaomi)\b",
    re.IGNORECASE,
)


def resolve_device_context(customer_message: str | None) -> dict[str, Any]:
    """
    Distinguish explicit single device, multiple named devices, ambiguous Apple/generic
    device references, unsupported non-Apple brands, and no device information.
    """
    if not isinstance(customer_message, str) or not customer_message.strip():
        return {
            "status": "none",
            "detected_devices": [],
            "ambiguous_reference": False,
            "ambiguous_kind": None,
            "non_apple_device": False,
        }

    detected = sorted(detect_customer_device_families(customer_message))
    has_ambiguous_phrase = any(pat.search(customer_message) for pat in AMBIGUOUS_DEVICE_PATTERNS)
    non_apple = bool(NON_APPLE_DEVICE_RE.search(customer_message)) and not detected
    if LAPTOP_AMBIGUOUS_RE.search(customer_message):
        ambiguous_kind = "laptop"
    elif re.search(r"\bapple\s+(?:devices?|products?|gadgets?)\b", customer_message, re.IGNORECASE):
        ambiguous_kind = "apple_device"
    elif has_ambiguous_phrase:
        ambiguous_kind = "generic"
    else:
        ambiguous_kind = None

    if non_apple:
        return {
            "status": "unsupported_non_apple",
            "detected_devices": [],
            "ambiguous_reference": False,
            "ambiguous_kind": None,
            "non_apple_device": True,
        }

    if len(detected) > 1:
        if re.search(
            r"\b(?:iphone\s+or\s+ipad|ipad\s+or\s+iphone|mac\s+or\s+ipad|phone\s+or\s+tablet)\b",
            customer_message,
            re.IGNORECASE,
        ):
            return {
                "status": "ambiguous",
                "detected_devices": detected,
                "ambiguous_reference": True,
                "ambiguous_kind": "generic",
                "non_apple_device": False,
            }
        return {
            "status": "multi_device",
            "detected_devices": detected,
            "ambiguous_reference": False,
            "ambiguous_kind": None,
            "non_apple_device": False,
        }
    if len(detected) == 1:
        # e.g., "My MacBook and my phone..." -> multi/ambiguous? Keep explicit if only one device named unless conflicting choice "or"
        if re.search(r"\b(?:iphone|ipad|mac|macbook|apple\s+watch)\s+or\s+(?:device|phone|tablet|laptop)\b", customer_message, re.I):
            return {
                "status": "ambiguous",
                "detected_devices": detected,
                "ambiguous_reference": True,
                "ambiguous_kind": ambiguous_kind or "generic",
                "non_apple_device": False,
            }
        return {
            "status": "explicit",
            "detected_devices": detected,
            "ambiguous_reference": False,
            "ambiguous_kind": None,
            "non_apple_device": False,
        }
    if has_ambiguous_phrase:
        return {
            "status": "ambiguous",
            "detected_devices": [],
            "ambiguous_reference": True,
            "ambiguous_kind": ambiguous_kind,
            "non_apple_device": False,
        }
    return {
        "status": "none",
        "detected_devices": [],
        "ambiguous_reference": False,
        "ambiguous_kind": None,
        "non_apple_device": False,
    }


def _action_mentions_specific_devices(action: dict[str, Any]) -> set[str]:
    blob_parts = [str(action.get("action_text", ""))]
    prereqs = action.get("prerequisites", [])
    if isinstance(prereqs, list):
        blob_parts.extend(str(p) for p in prereqs if isinstance(p, str))
    return detect_customer_device_families(" ".join(blob_parts))


def is_action_compatible_with_device_context(
    action: dict[str, Any],
    device_context: dict[str, Any],
) -> bool:
    """
    Verify an approved action is safe for the resolved customer device context.

    - Explicit single device: must match action applicable_devices AND any device
      explicitly referenced inside action_text / prerequisites (prevents iPhone-specific
      force-restart or Settings steps from being applied to iPad/Mac).
    - Multiple devices: must match at least one detected device family and not be
      restricted solely to an unrelated device.
    - Ambiguous / Unknown device: only allow genuinely device-independent actions whose
      KB applicability spans >= 2 Apple device families and whose action text/prerequisites
      are not locked to a single device model.
    """
    status = device_context["status"]
    detected = set(device_context["detected_devices"])
    applicable = normalize_device_families(action.get("applicable_devices"))
    text_devices = _action_mentions_specific_devices(action)

    if status in {"explicit", "multi_device"}:
        if not is_device_applicable(action.get("applicable_devices"), detected):
            return False
        if text_devices and not (text_devices & detected):
            return False
        return True

    # Unknown or ambiguous device: forbid explicitly single-device KB items/actions.
    raw_devices = action.get("applicable_devices")
    if isinstance(raw_devices, list) and len(raw_devices) > 0 and len(applicable) < 2 and device_context["status"] in {"ambiguous", "none"}:
        # Check if parent article explicitly omitted device_applicability (legacy unit-test fixture)
        if not action.get("_legacy_unspecified_devices"):
            return False
    if text_devices and len(text_devices) == 1:
        return False
    return True


def _select_best_kb_entry(
    verified_knowledge: list[dict[str, Any]],
    sub_intent: str | None,
    device_context: dict[str, Any],
    customer_message: str = "",
) -> tuple[dict[str, Any] | None, str | None]:
    """Select the highest-priority troubleshooting KB article compatible with device & policy."""
    verified_entries = [
        item
        for item in verified_knowledge
        if isinstance(item, dict) and item.get("verification_status") in (None, "verified")
    ]
    if not verified_entries:
        return None, "no_verified_kb"

    troubleshooting_entries = [item for item in verified_entries if is_troubleshooting_kb_entry(item)]
    if not troubleshooting_entries:
        return None, "escalation_only_kb"

    # Safety guard: if Top-1 is a liquid-detection alert (APPLE-BAT-006) or query indicates liquid/moisture
    # in the charging port, NEVER silently fall back to APPLE-BAT-004 (which advises plugging into power).
    # Liquid-related charging failures or ambiguous liquid hazards always trigger liquid safety escalation
    # rather than asking a generic device clarification question.
    liquid_present = (
        str(troubleshooting_entries[0].get("id")) == "APPLE-BAT-006"
        or bool(re.search(r"\b(?:liquid|wet|moisture|water)\b", customer_message, re.IGNORECASE))
    )
    liquid_charging_conflict = bool(
        re.search(r"\b(?:won['’]?t|will\s+not|not|never|can['’]?t|cannot)\s+charg(?:e|ing)\b", customer_message, re.IGNORECASE)
    )

    status = device_context["status"]
    detected = set(device_context["detected_devices"])

    if liquid_present and (liquid_charging_conflict or status in {"ambiguous", "none", "unsupported_non_apple"}):
        return troubleshooting_entries[0], "liquid_safety_escalation"

    if status == "unsupported_non_apple":
        return troubleshooting_entries[0], "device_mismatch"

    if status == "ambiguous" and device_context.get("ambiguous_kind") in {"laptop", "apple_device"}:
        return troubleshooting_entries[0], "clarification_needed"

    compatible: list[dict[str, Any]] = []
    saw_single_device_kb_under_unknown = False

    for idx, item in enumerate(troubleshooting_entries):
        if liquid_present and str(item.get("id")) == "APPLE-BAT-004":
            continue
        has_explicit_devices = isinstance(item.get("device_applicability"), list) and len(item["device_applicability"]) > 0
        item_families = normalize_device_families(
            item.get("device_applicability"),
            fallback_product=item.get("product"),
        )
        if status in {"explicit", "multi_device"}:
            if item_families and not (item_families & detected):
                continue
            compatible.append(item)
        else:
            if (has_explicit_devices and len(item_families) < 2) or (status == "ambiguous" and len(item_families) < 2):
                saw_single_device_kb_under_unknown = True
                # If Top-1 article requires device clarification rather than being unsafe, prefer
                # safe clarification over silently dropping to a weaker unrelated #2 KB topic.
                if idx == 0:
                    return item, "clarification_needed"
                continue
            compatible.append(item)

    if not compatible:
        if saw_single_device_kb_under_unknown or status == "ambiguous":
            return troubleshooting_entries[0], "clarification_needed"
        return None, "device_mismatch"

    # Retrieval ranking already incorporates cosine similarity + keyword/symptom overlap (98.25% P@1).
    # Keep deterministic planner agreement across service.py and generate_response.py.
    return compatible[0], None


def build_action_plan(
    *,
    customer_message: str,
    intent: str,
    sub_intent: str | None = None,
    verified_knowledge: list[dict[str, Any]] | None = None,
    battery_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Deterministically select an ordered troubleshooting action plan before generation.

    Never promotes historical similarity into action approval and never guesses
    device-specific steps when the device is ambiguous, unknown, or incompatible.
    """
    device_ctx = resolve_device_context(customer_message)

    def _empty_plan(
        plan_status: str,
        reason: str,
        *,
        selected_kb_id: str | None = None,
        clarifying_question: str | None = None,
        safety_warnings: list[str] | None = None,
        escalation_conditions: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "plan_id": f"PLAN-EMPTY-{selected_kb_id or 'NONE'}",
            "plan_status": plan_status,
            "can_execute_troubleshooting": False,
            "source_kb_ids": [selected_kb_id] if selected_kb_id else [],
            "selected_kb_id": selected_kb_id,
            "topic": None,
            "device_context": {
                **device_ctx,
                "applicable_devices": [],
                "covered_devices": [],
                "uncovered_devices": list(device_ctx["detected_devices"]),
            },
            "selected_actions": [],
            "supporting_explanations": [],
            "safety_warnings": safety_warnings or [],
            "escalation_instructions": [],
            "escalation_conditions": escalation_conditions or [],
            "clarifying_question": clarifying_question,
            "reason": reason,
        }

    # Block escalation-only sub-intents deterministically
    effective_sub = sub_intent or (
        battery_info.get("battery_sub_intent") if isinstance(battery_info, dict) else None
    )
    if effective_sub in NON_TROUBLESHOOTING_SUB_INTENTS or (
        isinstance(battery_info, dict) and battery_info.get("safety_trigger")
    ):
        return _empty_plan(
            "no_safe_actions",
            f"Sub-intent {effective_sub!r} or safety trigger requires human escalation rather than automated steps.",
        )

    if not isinstance(verified_knowledge, list) or not verified_knowledge:
        return _empty_plan("no_safe_actions", "No verified KB articles were retrieved.")

    chosen_entry, block_reason = _select_best_kb_entry(
        verified_knowledge,
        effective_sub,
        device_ctx,
        customer_message=customer_message,
    )
    if block_reason is not None or chosen_entry is None:
        ref_entry = chosen_entry if isinstance(chosen_entry, dict) else (
            verified_knowledge[0] if isinstance(verified_knowledge[0], dict) else {}
        )
        first_id = str(ref_entry.get("id")) if ref_entry.get("id") else None
        if block_reason == "liquid_safety_escalation":
            raw_sw = [str(w).strip() for w in (ref_entry.get("safety_warnings") or []) if isinstance(w, str) and w.strip()]
            raw_ec = [str(c).strip() for c in (ref_entry.get("escalation_conditions") or []) if isinstance(c, str) and c.strip()]
            return _empty_plan(
                "liquid_safety_escalation",
                "Liquid-related charging hazard detected; unsafe charging steps blocked and escalated with verified safety guidance.",
                selected_kb_id=first_id,
                safety_warnings=raw_sw,
                escalation_conditions=raw_ec,
            )
        if block_reason == "clarification_needed":
            if device_ctx.get("ambiguous_kind") == "laptop":
                c_type = "laptop_brand_clarification"
                c_question = (
                    "Could you clarify whether your laptop is an Apple Mac "
                    "(such as a MacBook Air or MacBook Pro), or another brand?"
                )
            else:
                c_type = "ambiguous_device_clarification"
                c_question = "Which device are you experiencing this issue with — an iPhone, iPad, or Mac?"
            plan_obj = _empty_plan(
                "clarification_needed",
                "Verified guidance depends on the specific Apple device model, which is ambiguous or unspecified.",
                selected_kb_id=first_id,
                clarifying_question=c_question,
            )
            plan_obj["clarification_type"] = c_type
            return plan_obj
        if block_reason == "device_mismatch":
            return _empty_plan(
                "device_mismatch",
                "Retrieved verified KB guidance does not apply to the customer's specified device.",
                selected_kb_id=first_id,
            )
        return _empty_plan(
            "no_safe_actions",
            "No auto-recommendable troubleshooting actions exist in verified knowledge.",
            selected_kb_id=first_id,
        )

    kb_id = str(chosen_entry.get("id") or "KB")
    all_actions = extract_approved_actions(
        [chosen_entry],
        customer_message=None,  # Inspect all entry actions then apply stricter planner device gate
        include_non_auto=False,
    )
    has_explicit_kb_devices = (
        isinstance(chosen_entry.get("device_applicability"), list)
        and len(chosen_entry["device_applicability"]) > 0
    )
    if not has_explicit_kb_devices:
        for act in all_actions:
            act["_legacy_unspecified_devices"] = True

    compatible_actions = [
        act
        for act in all_actions
        if is_action_compatible_with_device_context(act, device_ctx)
    ]

    selected_actions: list[dict[str, Any]] = []
    supporting_explanations: list[dict[str, Any]] = []
    escalation_instructions: list[dict[str, Any]] = []
    ordered_warnings: list[str] = []
    seen_warnings: set[str] = set()

    raw_warnings = chosen_entry.get("safety_warnings", [])
    if isinstance(raw_warnings, list):
        for w in raw_warnings:
            if isinstance(w, str) and w.strip() and w.strip() not in seen_warnings:
                seen_warnings.add(w.strip())
                ordered_warnings.append(w.strip())

    step_num = 1
    for act in compatible_actions:
        clean_act = {k: v for k, v in act.items() if not k.startswith("_")}
        stype = clean_act["statement_type"]
        if stype == "safety_warning":
            selected_actions.append({**clean_act, "step_number": step_num})
            step_num += 1
            if clean_act["action_text"] not in seen_warnings:
                seen_warnings.add(clean_act["action_text"])
                ordered_warnings.append(clean_act["action_text"])
        elif stype == "actionable_instruction":
            selected_actions.append({**clean_act, "step_number": step_num})
            step_num += 1
        elif stype == "general_explanation":
            supporting_explanations.append(clean_act)
        elif stype == "escalation_instruction":
            escalation_instructions.append(clean_act)

    if not selected_actions:
        return _empty_plan(
            "clarification_needed" if device_ctx["status"] in {"ambiguous", "none"} else "device_mismatch",
            "No verified actionable steps remain after applying device-applicability and safety filters.",
            selected_kb_id=kb_id,
            clarifying_question=(
                "Could you please confirm which Apple device you are using "
                "(such as iPhone, iPad, or Mac) so I can share the exact verified steps?"
            )
            if device_ctx["status"] in {"ambiguous", "none"}
            else None,
            safety_warnings=ordered_warnings,
            escalation_conditions=list(chosen_entry.get("escalation_conditions", []) or []),
        )

    entry_families = normalize_device_families(
        chosen_entry.get("device_applicability"),
        fallback_product=chosen_entry.get("product"),
    )
    detected_set = set(device_ctx["detected_devices"])
    covered = sorted(detected_set & entry_families) if detected_set else []
    uncovered = sorted(detected_set - entry_families) if detected_set else []

    raw_dev_names = chosen_entry.get("device_applicability")
    applicable_devices = (
        [str(d) for d in raw_dev_names if isinstance(d, str) and d.strip()]
        if isinstance(raw_dev_names, list) and raw_dev_names
        else ([str(chosen_entry["product"])] if isinstance(chosen_entry.get("product"), str) else [])
    )

    return {
        "plan_id": f"PLAN-{kb_id}",
        "plan_status": "ready",
        "can_execute_troubleshooting": True,
        "source_kb_ids": [kb_id],
        "selected_kb_id": kb_id,
        "topic": str(chosen_entry.get("topic", ""))[:200],
        "device_context": {
            **device_ctx,
            "applicable_devices": applicable_devices,
            "covered_devices": covered,
            "uncovered_devices": uncovered,
        },
        "selected_actions": selected_actions,
        "supporting_explanations": supporting_explanations,
        "safety_warnings": ordered_warnings,
        "escalation_instructions": escalation_instructions,
        "escalation_conditions": list(chosen_entry.get("escalation_conditions", []) or []),
        "clarifying_question": None,
        "reason": f"Selected {len(selected_actions)} verified action(s) from {kb_id}.",
    }
