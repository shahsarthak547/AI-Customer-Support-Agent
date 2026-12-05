"""Deterministic, confidence, and KB-first escalation decisions."""

from __future__ import annotations

import math
import os
import re
from typing import Any

RISK_PATTERNS = [
    r"\brefunds?\b",
    r"\bchargebacks?\b",
    r"\bcharged\s+(?:me\s+)?twice\b",
    r"\bdouble\s+charged\b",
    r"\bpayment\s+dispute\b",
    r"\bcancel\s+(?:my\s+)?(?:order|subscription)\b",
    r"\bdelete\s+(?:my\s+)?account\b",
    r"\baccount\s+deletion\b",
    r"\berase\s+(?:my\s+)?(?:iphone|ipad|device)\b",
    r"\bfactory\s+reset\b",
    r"\blegal\s+action\b",
    r"\blawsuit\b",
    r"\bpolice\b",
    r"\bstolen\b",
    r"\bhacked\b",
    r"\baccount\s+compromised\b",
    r"\bunauthorized\s+(?:purchase|payment|access)\b",
    r"\bsomeone\s+(?:accessed|used|hacked)\s+my\s+account\b",
]

# These requests require a replacement recommendation.
# Current verified knowledge does not establish when replacement is necessary.
BATTERY_REPLACEMENT_PATTERNS = [
    r"\bshould\s+i\s+replace\s+(?:my\s+)?(?:iphone\s+)?battery\b",
    r"\bdo\s+i\s+need\s+to\s+replace\s+(?:my\s+)?(?:iphone\s+)?battery\b",
    r"\bwhen\s+should\s+i\s+replace\s+(?:my\s+)?battery\b",
    r"\bbattery\s+replacement\b",
    r"\breplace\s+my\s+iphone\s+battery\b",
    r"\bneed\s+a\s+new\s+battery\b",
]

COMPILED_RISK_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in RISK_PATTERNS
]

COMPILED_BATTERY_REPLACEMENT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in BATTERY_REPLACEMENT_PATTERNS
]

DEFAULT_KB_MIN_SIMILARITY = 0.10
DEFAULT_KB_MIN_KEYWORD_MATCH = 0.60
NON_TROUBLESHOOTING_SUB_INTENTS = frozenset({"battery_replacement", "other_battery"})


def _parse_bounded_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        return default
    return value


def get_kb_min_similarity() -> float:
    """Return the configurable minimum verified-KB cosine similarity (default 0.10)."""
    return _parse_bounded_float_env("KB_MIN_SIMILARITY", DEFAULT_KB_MIN_SIMILARITY)


def get_kb_min_keyword_match() -> float:
    """Return the configurable minimum verified-KB keyword overlap (default 0.60)."""
    return _parse_bounded_float_env("KB_MIN_KEYWORD_MATCH", DEFAULT_KB_MIN_KEYWORD_MATCH)


def is_troubleshooting_kb_entry(entry: dict[str, Any]) -> bool:
    """Reject escalation-only KB entries (replacement routing, physical hazard safety)."""
    if not isinstance(entry, dict):
        return False
    if entry.get("auto_handle_eligible") is False:
        return False
    if entry.get("sub_intent") in NON_TROUBLESHOOTING_SUB_INTENTS:
        return False
    return True


def evaluate_kb_match(
    verified_knowledge: list[dict[str, Any]] | None,
    min_similarity: float | None = None,
    min_keyword_match: float | None = None,
) -> dict[str, Any]:
    """
    Evaluate whether retrieved verified KB evidence supports grounded troubleshooting.

    KB scores and historical case similarity are kept strictly separate.
    """
    sim_floor = get_kb_min_similarity() if min_similarity is None else min_similarity
    kw_floor = get_kb_min_keyword_match() if min_keyword_match is None else min_keyword_match

    if not isinstance(verified_knowledge, list) or not verified_knowledge:
        return {
            "kb_article_id": None,
            "kb_retrieval_score": None,
            "kb_keyword_match": None,
            "kb_match_status": "not_matched",
            "matched": False,
        }

    top_item = verified_knowledge[0] if isinstance(verified_knowledge[0], dict) else {}
    top_id = top_item.get("id")
    top_sim_raw = top_item.get("similarity")
    top_kw_raw = top_item.get("keyword_match")
    top_sim = float(top_sim_raw) if isinstance(top_sim_raw, (int, float)) and math.isfinite(top_sim_raw) else None
    top_kw = float(top_kw_raw) if isinstance(top_kw_raw, (int, float)) and math.isfinite(top_kw_raw) else None

    for item in verified_knowledge:
        if not isinstance(item, dict):
            continue
        if item.get("verification_status") not in (None, "verified"):
            continue
        guidance = item.get("guidance")
        if not isinstance(guidance, list) or not any(isinstance(s, str) and s.strip() for s in guidance):
            continue
        if not is_troubleshooting_kb_entry(item):
            continue

        sim_val = item.get("similarity")
        if not isinstance(sim_val, (int, float)) or not math.isfinite(sim_val):
            continue
        sim = float(sim_val)
        if not (0.0 <= sim <= 1.0) or sim < sim_floor:
            continue

        kw_val = item.get("keyword_match")
        if kw_val is not None:
            if not isinstance(kw_val, (int, float)) or not math.isfinite(kw_val):
                continue
            kw = float(kw_val)
            if not (0.0 <= kw <= 1.0) or kw < kw_floor:
                continue
        else:
            kw = None

        return {
            "kb_article_id": str(item.get("id")) if item.get("id") is not None else None,
            "kb_retrieval_score": sim,
            "kb_keyword_match": kw,
            "kb_match_status": "matched",
            "matched": True,
        }

    return {
        "kb_article_id": str(top_id) if top_id is not None else None,
        "kb_retrieval_score": top_sim,
        "kb_keyword_match": top_kw,
        "kb_match_status": "not_matched",
        "matched": False,
    }


def evaluate_historical_retrieval(
    retrieved_cases: list[dict[str, Any]] | None,
    min_retrieval_similarity: float = 0.35,
) -> dict[str, Any]:
    """Evaluate historical case retrieval status independently of KB retrieval."""
    if not retrieved_cases:
        return {
            "historical_case_similarity": None,
            "historical_retrieval_status": "missing",
            "sufficient": False,
        }

    try:
        top_similarity = float(retrieved_cases[0]["similarity"])
    except (KeyError, IndexError, TypeError, ValueError):
        return {
            "historical_case_similarity": None,
            "historical_retrieval_status": "invalid",
            "sufficient": False,
        }

    if not math.isfinite(top_similarity) or not (0.0 <= top_similarity <= 1.0):
        return {
            "historical_case_similarity": None,
            "historical_retrieval_status": "invalid",
            "sufficient": False,
        }

    if top_similarity < min_retrieval_similarity:
        return {
            "historical_case_similarity": top_similarity,
            "historical_retrieval_status": "insufficient",
            "sufficient": False,
        }

    return {
        "historical_case_similarity": top_similarity,
        "historical_retrieval_status": "sufficient",
        "sufficient": True,
    }


def build_retrieval_info(
    verified_knowledge: list[dict[str, Any]] | None,
    retrieved_cases: list[dict[str, Any]] | None,
    *,
    retrieval_skipped: bool = False,
    min_retrieval_similarity: float = 0.35,
    escalated: bool = False,
    kb_first_used: bool = False,
) -> dict[str, Any]:
    """Build structured, unblended retrieval evidence metadata."""
    if retrieval_skipped:
        return {
            "kb_article_id": None,
            "kb_retrieval_score": None,
            "kb_keyword_match": None,
            "kb_match_status": "not_matched",
            "historical_case_similarity": None,
            "historical_retrieval_status": "skipped",
            "retrieval_source_used": "none",
        }

    kb_eval = evaluate_kb_match(verified_knowledge)
    hist_eval = evaluate_historical_retrieval(
        retrieved_cases,
        min_retrieval_similarity=min_retrieval_similarity,
    )

    if escalated:
        source_used = "none"
    elif kb_first_used and kb_eval["matched"]:
        source_used = "verified_kb"
    elif hist_eval["sufficient"]:
        source_used = "historical_cases"
    elif kb_eval["matched"]:
        source_used = "verified_kb"
    else:
        source_used = "none"

    return {
        "kb_article_id": kb_eval["kb_article_id"],
        "kb_retrieval_score": kb_eval["kb_retrieval_score"],
        "kb_keyword_match": kb_eval["kb_keyword_match"],
        "kb_match_status": kb_eval["kb_match_status"],
        "historical_case_similarity": hist_eval["historical_case_similarity"],
        "historical_retrieval_status": hist_eval["historical_retrieval_status"],
        "retrieval_source_used": source_used,
    }


def contains_risky_request(message: str) -> bool:
    if not isinstance(message, str):
        return False

    text = message.strip()

    if not text:
        return False

    return any(
        pattern.search(text)
        for pattern in COMPILED_RISK_PATTERNS
    )


def requires_battery_replacement_review(message: str) -> bool:
    if not isinstance(message, str):
        return False

    text = message.strip()

    if not text:
        return False

    return any(
        pattern.search(text)
        for pattern in COMPILED_BATTERY_REPLACEMENT_PATTERNS
    )


def decide_pre_retrieval_escalation(
    intent: str,
    classifier_confidence: float,
    customer_message: str = "",
    min_classifier_confidence: float = 0.80,
) -> dict[str, Any]:
    """Evaluate deterministic safety/risk and Stage 1 confidence rules before retrieval."""
    if contains_risky_request(customer_message):
        return {
            "escalate": True,
            "reason": "The request involves an action that requires human review.",
        }

    if requires_battery_replacement_review(customer_message):
        return {
            "escalate": True,
            "reason": (
                "Battery replacement advice is not covered by "
                "the currently verified knowledge base."
            ),
        }

    if intent == "other_unclear":
        return {
            "escalate": True,
            "reason": "The message could not be mapped to a supported intent.",
        }

    try:
        confidence = float(classifier_confidence)
    except (TypeError, ValueError):
        return {
            "escalate": True,
            "reason": "Classifier confidence is invalid.",
        }

    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return {
            "escalate": True,
            "reason": "Classifier confidence is invalid.",
        }

    if confidence < min_classifier_confidence:
        return {
            "escalate": True,
            "reason": "Classifier confidence is below the safe handling threshold.",
        }

    return {
        "escalate": False,
        "reason": "Pre-retrieval checks passed.",
    }


def decide_escalation(
    intent: str,
    classifier_confidence: float,
    retrieved_cases: list[dict[str, Any]] | None,
    customer_message: str = "",
    min_classifier_confidence: float = 0.80,
    min_retrieval_similarity: float = 0.35,
    verified_knowledge: list[dict[str, Any]] | None = None,
    allow_kb_first: bool = True,
) -> dict[str, Any]:
    """
    Decide whether to escalate using mandatory rules, then verified KB evidence
    when enabled, and finally historical case retrieval fallback.
    """
    pre_check = decide_pre_retrieval_escalation(
        intent=intent,
        classifier_confidence=classifier_confidence,
        customer_message=customer_message,
        min_classifier_confidence=min_classifier_confidence,
    )
    if pre_check["escalate"]:
        return pre_check

    # When KB-first mode is enabled (active mode) and a verified troubleshooting KB
    # match satisfies KB thresholds, low historical case similarity alone does not escalate.
    if allow_kb_first:
        kb_match = evaluate_kb_match(verified_knowledge)
        if kb_match["matched"]:
            return {
                "escalate": False,
                "reason": (
                    "The intent is confident, verified troubleshooting knowledge "
                    "matched sufficiently, and no human-review trigger was detected."
                ),
            }

    hist_eval = evaluate_historical_retrieval(
        retrieved_cases,
        min_retrieval_similarity=min_retrieval_similarity,
    )
    if hist_eval["historical_retrieval_status"] == "missing":
        return {
            "escalate": True,
            "reason": "No relevant historical support cases were retrieved.",
        }
    if hist_eval["historical_retrieval_status"] == "invalid":
        return {
            "escalate": True,
            "reason": "The retrieved support evidence is invalid.",
        }
    if hist_eval["historical_retrieval_status"] == "insufficient":
        return {
            "escalate": True,
            "reason": "Retrieved historical cases are not sufficiently similar.",
        }

    return {
        "escalate": False,
        "reason": (
            "The intent is confident, relevant historical evidence is available, "
            "and no human-review trigger was detected."
        ),
    }
