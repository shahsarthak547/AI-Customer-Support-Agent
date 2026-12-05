"""Deterministic customer-facing response rendering from verified action plans."""

from __future__ import annotations

import re
from typing import Any

from src.agent.grounding_validator import (
    IMPERATIVE_ACTION_VERBS,
    NUMBER_PATTERN,
    SENTENCE_PATTERN,
    TECHNICAL_TERMS,
    _lemma,
    _meaningful_tokens,
)
from src.agent.response_validator import (
    PRICE_PATTERN,
    URL_PATTERN,
    USERNAME_PATTERN,
    VERSION_PATTERN,
    WARRANTY_CLAIM_PATTERN,
    validate_response,
)

INTERNAL_ID_PATTERN = re.compile(r"\b(?:PLAN-)?APPLE-BAT-\d+(?:-ACT-\d+)?\b", re.IGNORECASE)

LIQUID_SAFETY_ESCALATION_RESPONSE = (
    "For your safety, please disconnect the charging cable and power adapter immediately "
    "if you see a liquid-detection alert or moisture in the charging port, do not charge "
    "through a wet connector or use external heat/rice, and allow time for human support evaluation. "
    "I am escalating your case to a human support specialist for further assistance."
)

CLARIFICATION_QUESTION_GENERIC = (
    "Which device are you experiencing this issue with — an iPhone, iPad, or Mac?"
)

DEVICE_DISPLAY_NAMES = {
    "iphone": "iPhone",
    "ipad": "iPad",
    "mac": "Mac",
    "apple_watch": "Apple Watch",
    "ipod": "iPod touch",
}

FORBIDDEN_FRAMING_VERBS = frozenset({
    "adjust", "avoid", "back", "backup", "bring", "calibrate", "check", "clean",
    "clear", "close", "connect", "delete", "disable", "discharge", "disconnect",
    "download", "dry", "enable", "erase", "force", "go", "heat", "hold", "inspect",
    "install", "leave", "limit", "monitor", "move", "open", "place", "plug", "press",
    "put", "reboot", "reduce", "remove", "replace", "reset", "restart", "review",
    "run", "scroll", "select", "stop", "store", "swap", "swipe", "tap", "toggle",
    "touch", "turn", "uncheck", "unplug", "update", "verify", "view", "visit",
})


def _sanitize_public_text(text: str) -> str:
    cleaned = INTERNAL_ID_PATTERN.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_safe_conversational_framing(
    text: str | None,
    *,
    customer_message: str = "",
) -> bool:
    """
    Verify optional LLM conversational wording contains ZERO troubleshooting actions,
    technical instructions, settings paths, numbers, versions, prices, or artifacts.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    clean = text.strip()
    if len(clean) > 260:
        return False
    if INTERNAL_ID_PATTERN.search(clean) or ">" in clean:
        return False
    if not validate_response(clean, customer_message)["safe"]:
        return False
    if URL_PATTERN.search(clean) or USERNAME_PATTERN.search(clean):
        return False
    if PRICE_PATTERN.search(clean) or WARRANTY_CLAIM_PATTERN.search(clean):
        return False

    cust_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(customer_message or "")}
    resp_versions = {m.group(0).lower() for m in VERSION_PATTERN.finditer(clean)}
    if not resp_versions.issubset(cust_versions):
        return False

    # Block any newly introduced numbers or timings in optional framing
    cust_numbers = set(NUMBER_PATTERN.findall(customer_message or ""))
    resp_numbers = set(NUMBER_PATTERN.findall(clean))
    if not resp_numbers.issubset(cust_numbers):
        return False

    # Reject if framing introduces imperative troubleshooting verbs or technical UI terms not echoed from query
    cust_tokens = _meaningful_tokens(customer_message or "")
    for sent in SENTENCE_PATTERN.split(clean):
        sent = sent.strip()
        if not sent:
            continue
        meaningful = _meaningful_tokens(sent)
        action_hits = meaningful & FORBIDDEN_FRAMING_VERBS
        if action_hits:
            return False
        raw_tokens = {w.lower() for w in re.findall(r"\b[a-z0-9]+\b", sent)}
        tech_hits = (raw_tokens & TECHNICAL_TERMS) - {
            "battery", "iphone", "ipad", "mac", "macbook", "apple", "device", "phone",
            "charging", "charge", "power", "issue",
        }
        # Allow pure symptom nouns directly present in the customer message (e.g. "overheating", "shutdown")
        if tech_hits - cust_tokens:
            return False

    return True


def _format_multi_device_scope_notice(device_context: dict[str, Any]) -> str | None:
    covered = [DEVICE_DISPLAY_NAMES.get(d, d) for d in (device_context.get("covered_devices") or [])]
    uncovered = [DEVICE_DISPLAY_NAMES.get(d, d) for d in (device_context.get("uncovered_devices") or [])]
    if not uncovered or not covered:
        return None
    cov_str = ", ".join(covered)
    unc_str = ", ".join(uncovered)
    return (
        f"Note: The verified troubleshooting steps below apply only to your {cov_str}. "
        f"Verified troubleshooting instructions for your {unc_str} are not covered here; "
        f"please contact Apple Support for {unc_str} assistance if needed."
    )


def _format_action_line(step: dict[str, Any], display_number: int) -> str:
    text = _sanitize_public_text(str(step.get("action_text", "")).strip())
    prereqs = [
        _sanitize_public_text(str(p).strip())
        for p in (step.get("prerequisites") or [])
        if isinstance(p, str) and p.strip()
    ]
    missing_prereqs = [p for p in prereqs if p.lower() not in text.lower()]
    if missing_prereqs:
        prereq_str = "; ".join(missing_prereqs)
        base = text[:-1].rstrip() if text.endswith(".") else text
        text = f"{base} (Prerequisite: {prereq_str})."
    return f"{display_number}. {text}"


def render_clarification_response(
    action_plan: dict[str, Any],
    *,
    customer_message: str = "",
) -> dict[str, Any]:
    """Deterministically render a safe, zero-hallucination device clarification prompt."""
    dev_ctx = action_plan.get("device_context") or {}
    uncovered = [DEVICE_DISPLAY_NAMES.get(d, d) for d in (dev_ctx.get("uncovered_devices") or [])]
    covered = [DEVICE_DISPLAY_NAMES.get(d, d) for d in (dev_ctx.get("covered_devices") or [])]

    question = action_plan.get("clarifying_question") or CLARIFICATION_QUESTION_GENERIC
    clarification_type = action_plan.get("clarification_type") or "ambiguous_device_clarification"
    if uncovered and not covered:
        clarification_type = "unsupported_device_clarification"
        question = (
            f"Verified battery troubleshooting steps for {', '.join(uncovered)} are not covered automatically. "
            f"{CLARIFICATION_QUESTION_GENERIC}"
        )

    clean_question = _sanitize_public_text(question)
    return {
        "rendered_text": clean_question,
        "response_type": "clarification",
        "clarification_type": clarification_type,
        "rendered_actions": [],
        "rendered_explanations": [],
        "rendered_safety_warnings": [],
        "rendered_escalation": [],
        "trace": [],
        "used_llm_framing": False,
        "source_kb_id": action_plan.get("selected_kb_id"),
    }


def render_troubleshooting_response(
    action_plan: dict[str, Any],
    *,
    customer_message: str = "",
    greeting: str | None = None,
    acknowledgement: str | None = None,
    intro: str | None = None,
    closing: str | None = None,
) -> dict[str, Any]:
    """
    Deterministically construct the complete troubleshooting response directly from a
    validated action plan. Optional conversational framing may wrap—never modify, add,
    omit, or reorder—the approved troubleshooting content.
    """
    if not isinstance(action_plan, dict) or not action_plan.get("can_execute_troubleshooting"):
        reason = action_plan.get("reason") if isinstance(action_plan, dict) else "Invalid action plan."
        raise ValueError(reason or "Cannot render troubleshooting response from an empty or non-executable plan.")

    raw_actions = action_plan.get("selected_actions") or []
    safe_actions = [
        act
        for act in raw_actions
        if isinstance(act, dict)
        and act.get("safe_for_auto_recommendation", False) is True
        and isinstance(act.get("action_text"), str)
        and act["action_text"].strip()
    ]
    if not safe_actions:
        raise ValueError("No auto-recommendable approved actions are present in the plan.")

    # Preserve strict step_number ordering
    ordered_actions = sorted(safe_actions, key=lambda a: int(a.get("step_number", 0)))

    sections: list[str] = []
    used_llm_framing = False

    # 1. Optional safe conversational framing (strictly validated; deterministic fallback if unsafe/empty)
    opening_candidates = [part.strip() for part in (greeting, acknowledgement, intro) if isinstance(part, str) and part.strip()]
    validated_openings = [
        _sanitize_public_text(p)
        for p in opening_candidates
        if is_safe_conversational_framing(p, customer_message=customer_message)
    ]
    if validated_openings:
        sections.append(" ".join(validated_openings))
        used_llm_framing = True

    # 2. Multi-device scoping notice if customer named any uncovered device
    scope_notice = _format_multi_device_scope_notice(action_plan.get("device_context") or {})
    if scope_notice:
        sections.append(scope_notice)

    # 3. Safety warnings FIRST (strict priority before troubleshooting steps)
    rendered_safety: list[str] = []
    seen_safety: set[str] = set()
    for w in action_plan.get("safety_warnings") or []:
        if isinstance(w, str) and w.strip():
            clean_w = _sanitize_public_text(w.strip())
            if clean_w and clean_w not in seen_safety:
                seen_safety.add(clean_w)
                rendered_safety.append(clean_w)
    if rendered_safety:
        sections.append("Important safety note: " + " ".join(rendered_safety))

    # 4. Ordered approved troubleshooting actions with prerequisites attached
    rendered_step_lines: list[str] = []
    trace: list[dict[str, Any]] = []
    for idx, step in enumerate(ordered_actions, start=1):
        line = _format_action_line(step, idx)
        rendered_step_lines.append(line)
        trace.append({
            "step_number": int(step.get("step_number", idx)),
            "rendered_step": idx,
            "kb_id": step.get("kb_id") or action_plan.get("selected_kb_id"),
            "action_id": step.get("action_id"),
            "action_text": _sanitize_public_text(str(step.get("action_text", "")).strip()),
            "prerequisites": list(step.get("prerequisites") or []),
            "statement_type": step.get("statement_type", "actionable_instruction"),
        })
    sections.append(" ".join(rendered_step_lines))

    # 5. Supporting verified explanations (verbatim from KB general_explanation records)
    rendered_explanations: list[str] = []
    for exp in action_plan.get("supporting_explanations") or []:
        if (
            isinstance(exp, dict)
            and exp.get("safe_for_auto_recommendation", True) is not False
            and isinstance(exp.get("action_text"), str)
            and exp["action_text"].strip()
        ):
            clean_exp = _sanitize_public_text(exp["action_text"].strip())
            rendered_explanations.append(clean_exp)
            trace.append({
                "step_number": None,
                "rendered_step": None,
                "kb_id": exp.get("kb_id") or action_plan.get("selected_kb_id"),
                "action_id": exp.get("action_id"),
                "action_text": clean_exp,
                "prerequisites": list(exp.get("prerequisites") or []),
                "statement_type": "general_explanation",
            })
    if rendered_explanations:
        sections.append(" ".join(rendered_explanations))

    # 6. Escalation instructions & conditions
    rendered_escalation: list[str] = []
    for esc in action_plan.get("escalation_instructions") or []:
        if isinstance(esc, dict) and isinstance(esc.get("action_text"), str) and esc["action_text"].strip():
            clean_esc = _sanitize_public_text(esc["action_text"].strip())
            rendered_escalation.append(clean_esc)
            trace.append({
                "step_number": None,
                "rendered_step": None,
                "kb_id": esc.get("kb_id") or action_plan.get("selected_kb_id"),
                "action_id": esc.get("action_id"),
                "action_text": clean_esc,
                "prerequisites": list(esc.get("prerequisites") or []),
                "statement_type": "escalation_instruction",
            })

    esc_conditions = [
        _sanitize_public_text(str(c).strip())
        for c in (action_plan.get("escalation_conditions") or [])
        if isinstance(c, str) and c.strip()
    ]
    if rendered_escalation:
        sections.append(" ".join(rendered_escalation))
    elif esc_conditions:
        sections.append("If the issue persists or involves: " + "; ".join(esc_conditions) + ", please contact Apple Support.")

    # 7. Optional validated conversational closing
    if isinstance(closing, str) and closing.strip() and is_safe_conversational_framing(
        closing.strip(),
        customer_message=customer_message,
    ):
        sections.append(_sanitize_public_text(closing.strip()))
        used_llm_framing = True

    rendered_text = " ".join(part.strip() for part in sections if part and part.strip()).strip()
    # Final defensive check against accidental internal ID exposure
    rendered_text = _sanitize_public_text(rendered_text)

    return {
        "rendered_text": rendered_text,
        "response_type": "troubleshooting",
        "rendered_actions": rendered_step_lines,
        "rendered_explanations": rendered_explanations,
        "rendered_safety_warnings": rendered_safety,
        "rendered_escalation": rendered_escalation if rendered_escalation else esc_conditions,
        "trace": trace,
        "used_llm_framing": used_llm_framing,
        "source_kb_id": action_plan.get("selected_kb_id"),
    }
