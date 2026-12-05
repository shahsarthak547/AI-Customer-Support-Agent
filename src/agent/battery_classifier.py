import logging
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# Ensure permanent custom transformer classes are importable without scratch/
import src.ml.battery_features  # noqa: F401
from src.agent.escalation import BATTERY_REPLACEMENT_PATTERNS

logger = logging.getLogger(__name__)

DEFAULT_BATTERY_MODEL_PATH = Path(
    "models/experiments/exp3b_word_char_domain_linearsvc_calibrated_sklearn190.joblib"
)
DEFAULT_BATTERY_CONFIDENCE_THRESHOLD = 0.65

EXPECTED_BATTERY_LABELS = frozenset({
    "battery_drain",
    "unexpected_shutdown",
    "charging_issue",
    "overheating",
    "battery_health",
    "battery_replacement",
    "low_power_mode",
    "other_battery",
    "not_battery",
})

# Potentially dangerous physical battery conditions: always escalate and never
# recommend continued charging or device usage.
DANGEROUS_BATTERY_PATTERNS = [
    r"\bswell(?:ing|ed|s)?\b",
    r"\bswollen\b",
    r"\bbulg(?:e|ed|es|ing)\b",
    r"\bpuff(?:ed|ing|y|s)?\b",
    r"\bdeform(?:ed|ation|ing)?\b",
    r"\bexpanded\s+battery\b",
    r"\bbattery\s+(?:is\s+)?expand(?:ing|ed)\b",
    r"\bbattery.*?(?:split(?:ting)?|popp(?:ed|ing)\s+open|push(?:ed|ing)\s+(?:the\s+)?screen|lift(?:ed|ing)\s+(?:the\s+)?screen)\b",
    r"\b(?:screen|display|back|chassis|case)\s+(?:is\s+)?(?:lifting|popping\s+open|splitting|separating)(?:\s+(?:up|off|away|near))?.*?\bbattery\b",
    r"\b(?:screen|display)\s+(?:is\s+)?lifting\b",
    r"\bsmok(?:e|es|ed|ing)\b",
    r"\bburnt\b",
    r"\bburning\s+smell\b",
    r"\bsmells?\s+burnt\b",
    r"\b(?:on|catch(?:ing)?|caught)\s+fire\b",
    r"\bsparks?\b",
    r"\bsparking\b",
    r"\bexplod(?:e|ed|es|ing)\b",
    r"\bexplosion\b",
    r"\belectric(?:al)?\s+shock\b",
    r"\b(?:current|electricity)\s+passing\s+through\b",
    r"\bbattery\s+leak(?:ing|ed|s)?\b",
]

EXTRA_BATTERY_REPLACEMENT_PATTERNS = [
    r"\breplac(?:e|ing|ed|ement)\s+(?:my\s+|the\s+)?(?:iphone\s+|ipad\s+|mac(?:book)?\s+)?battery\b",
    r"\bbattery\s+replacement\b",
    r"\bcost\s+(?:to\s+replace|for\s+(?:a\s+)?(?:new\s+)?battery)\b",
    r"\b(?:service\s+pricing|price|pricing)\s+(?:for\s+)?(?:a\s+)?battery\b",
    r"\bswap\s+(?:my\s+|the\s+)?battery\b",
]

COMPILED_DANGEROUS_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in DANGEROUS_BATTERY_PATTERNS
]

COMPILED_REPLACEMENT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (BATTERY_REPLACEMENT_PATTERNS + EXTRA_BATTERY_REPLACEMENT_PATTERNS)
]

MEANINGFUL_TEXT_PATTERN = re.compile(r"[a-zA-Z0-9\u00C0-\u024F]")

SAFETY_ESCALATION_RESPONSE = (
    "For your safety, please stop using and unplugging/charging the device "
    "if you notice swelling, smoke, a burning smell, or electrical issues. "
    "I am escalating your case to a human support specialist for immediate assistance."
)


def is_battery_shadow_mode() -> bool:
    """Return True when battery Stage 2 runs in shadow mode (default True)."""
    mode = os.getenv("BATTERY_CLASSIFIER_MODE", "").strip().lower()
    if mode in {"active", "live", "enforce"}:
        return False
    if mode in {"shadow", "observe"}:
        return True

    raw = os.getenv("BATTERY_SHADOW_MODE", "true").strip().lower()
    if raw in {"false", "0", "no", "off"}:
        return False
    return True


def get_battery_confidence_threshold() -> float:
    """Return the configurable Stage 2 confidence threshold (default 0.65)."""
    raw = os.getenv("BATTERY_CONFIDENCE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_BATTERY_CONFIDENCE_THRESHOLD
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid BATTERY_CONFIDENCE_THRESHOLD; falling back to default.")
        return DEFAULT_BATTERY_CONFIDENCE_THRESHOLD
    if not np.isfinite(value) or not (0.0 <= value <= 1.0):
        logger.warning("Out-of-range BATTERY_CONFIDENCE_THRESHOLD; falling back to default.")
        return DEFAULT_BATTERY_CONFIDENCE_THRESHOLD
    return value


def get_battery_model_path() -> Path:
    """Return the configured Stage 2 calibrated battery model path."""
    raw = os.getenv("BATTERY_MODEL_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_BATTERY_MODEL_PATH


def load_battery_model(model_path: Path | None = None) -> Any | None:
    """Load the calibrated battery classifier safely without crashing startup."""
    path = model_path if model_path is not None else get_battery_model_path()
    if not path.exists():
        logger.warning("Battery sub-intent model artifact not found.")
        return None

    try:
        model = joblib.load(path)
    except Exception as exc:
        logger.error(
            "Failed to load battery sub-intent model | error_type=%s",
            type(exc).__name__,
        )
        return None

    if not (
        hasattr(model, "predict")
        and hasattr(model, "predict_proba")
        and hasattr(model, "classes_")
    ):
        logger.error("Loaded battery sub-intent model is missing required sklearn interface.")
        return None

    return model


def is_meaningful_input(message: Any) -> bool:
    """Return False for empty, whitespace-only, or non-alphanumeric meaningless input."""
    if not isinstance(message, str):
        return False
    stripped = message.strip()
    if not stripped:
        return False
    return bool(MEANINGFUL_TEXT_PATTERN.search(stripped))


def has_dangerous_battery_condition(message: str) -> bool:
    """Detect swelling, bulging, deformation, smoke, burning, explosion, or electric shock."""
    return any(pattern.search(message) for pattern in COMPILED_DANGEROUS_PATTERNS)


def is_battery_replacement_request(message: str) -> bool:
    """Detect explicit battery replacement, service pricing, or swap requests."""
    return any(pattern.search(message) for pattern in COMPILED_REPLACEMENT_PATTERNS)


def _validate_probabilities(proba: Any, classes: list[str]) -> np.ndarray | None:
    """Verify probabilities are finite, in [0, 1], and sum approximately to 1."""
    try:
        arr = np.asarray(proba, dtype=float)
    except (TypeError, ValueError):
        return None

    if arr.ndim != 1 or len(arr) != len(classes) or len(arr) == 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if not np.all((arr >= 0.0) & (arr <= 1.0)):
        return None
    if not np.isclose(float(arr.sum()), 1.0, atol=1e-4):
        return None
    return arr


def classify_battery_sub_intent(
    message: Any,
    broad_intent: str,
    battery_model: Any | None,
    shadow_mode: bool | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Run Stage 2 battery sub-intent classification and safety/escalation checks.

    Only runs when broad_intent == 'battery_charging'. Never mutates broad_intent.
    """
    mode = "shadow" if (is_battery_shadow_mode() if shadow_mode is None else shadow_mode) else "active"
    threshold = (
        get_battery_confidence_threshold()
        if confidence_threshold is None
        else confidence_threshold
    )

    if broad_intent != "battery_charging":
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": False,
            "battery_sub_intent": None,
            "battery_confidence": None,
            "battery_escalate": False,
            "battery_escalation_reason": None,
            "disagreement": False,
            "safety_trigger": None,
            "safety_response": None,
            "mode": mode,
        }

    # 1. Deterministic input & safety checks take priority over model prediction.
    if not is_meaningful_input(message):
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": False,
            "battery_sub_intent": None,
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Empty, whitespace-only, or meaningless battery query requires human review.",
            "disagreement": False,
            "safety_trigger": "invalid_or_empty_input",
            "safety_response": None,
            "mode": mode,
        }

    text = message.strip()

    if has_dangerous_battery_condition(text):
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": False,
            "battery_sub_intent": "other_battery",
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Potentially dangerous physical battery condition detected; routed to human safety support.",
            "disagreement": False,
            "safety_trigger": "dangerous_battery_condition",
            "safety_response": SAFETY_ESCALATION_RESPONSE,
            "mode": mode,
        }

    if is_battery_replacement_request(text):
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": False,
            "battery_sub_intent": "battery_replacement",
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Battery replacement or service pricing requests require human review.",
            "disagreement": False,
            "safety_trigger": "battery_replacement_request",
            "safety_response": None,
            "mode": mode,
        }

    # 2. Safe fallback if Stage 2 model is missing or failed to load.
    if battery_model is None:
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": False,
            "battery_sub_intent": None,
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Battery sub-intent classifier is unavailable; escalating for safe human review.",
            "disagreement": False,
            "safety_trigger": "battery_model_unavailable",
            "safety_response": None,
            "mode": mode,
        }

    # 3. Calibrated Stage 2 inference (predict + predict_proba, never raw margins).
    try:
        classes = [str(c) for c in battery_model.classes_]
        pred_label = str(battery_model.predict([text])[0])
        raw_proba = battery_model.predict_proba([text])[0]
    except Exception as exc:
        logger.error(
            "Battery sub-intent prediction failed | error_type=%s",
            type(exc).__name__,
        )
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": None,
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Battery sub-intent inference failed safely; escalating to human support.",
            "disagreement": False,
            "safety_trigger": "battery_inference_error",
            "safety_response": None,
            "mode": mode,
        }

    proba = _validate_probabilities(raw_proba, classes)
    if proba is None or pred_label not in classes:
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": None,
            "battery_confidence": None,
            "battery_escalate": True,
            "battery_escalation_reason": "Battery sub-intent probabilities were invalid or non-finite; escalating safely.",
            "disagreement": False,
            "safety_trigger": "invalid_probabilities",
            "safety_response": None,
            "mode": mode,
        }

    pred_idx = classes.index(pred_label)
    confidence = float(proba[pred_idx])

    # 4. Post-prediction deterministic & confidence-based escalation rules.
    if pred_label == "battery_replacement":
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": pred_label,
            "battery_confidence": confidence,
            "battery_escalate": True,
            "battery_escalation_reason": "Predicted battery_replacement sub-intent requires human review.",
            "disagreement": False,
            "safety_trigger": "battery_replacement_predicted",
            "safety_response": None,
            "mode": mode,
        }

    if pred_label == "other_battery":
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": pred_label,
            "battery_confidence": confidence,
            "battery_escalate": True,
            "battery_escalation_reason": "Predicted other_battery sub-intent requires human review.",
            "disagreement": False,
            "safety_trigger": "other_battery_predicted",
            "safety_response": None,
            "mode": mode,
        }

    if pred_label == "not_battery":
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": pred_label,
            "battery_confidence": confidence,
            "battery_escalate": True,
            "battery_escalation_reason": (
                "Stage 1 broad classifier predicted battery_charging while Stage 2 "
                "battery classifier predicted not_battery (classifier disagreement)."
            ),
            "disagreement": True,
            "safety_trigger": "stage_disagreement",
            "safety_response": None,
            "mode": mode,
        }

    if confidence < threshold:
        return {
            "broad_intent": broad_intent,
            "battery_model_ran": True,
            "battery_sub_intent": pred_label,
            "battery_confidence": confidence,
            "battery_escalate": True,
            "battery_escalation_reason": (
                f"Battery sub-intent confidence ({confidence:.4f}) is below "
                f"configured threshold ({threshold:.2f})."
            ),
            "disagreement": False,
            "safety_trigger": "low_battery_confidence",
            "safety_response": None,
            "mode": mode,
        }

    return {
        "broad_intent": broad_intent,
        "battery_model_ran": True,
        "battery_sub_intent": pred_label,
        "battery_confidence": confidence,
        "battery_escalate": False,
        "battery_escalation_reason": None,
        "disagreement": False,
        "safety_trigger": None,
        "safety_response": None,
        "mode": mode,
    }
