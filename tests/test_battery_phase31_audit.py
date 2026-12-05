"""Phase 3.1 Battery Integration Audit & Active-Mode Readiness tests."""

from __future__ import annotations

from unittest.mock import patch

import joblib
import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.service import SupportAgentService
from src.agent.battery_classifier import (
    DEFAULT_BATTERY_CONFIDENCE_THRESHOLD,
    SAFETY_ESCALATION_RESPONSE,
    _validate_probabilities,
    classify_battery_sub_intent,
    get_battery_confidence_threshold,
    has_dangerous_battery_condition,
    is_battery_replacement_request,
    load_battery_model,
)


class _DummyVectorizer:
    """Stub broad vectorizer passing messages through to the dummy classifier."""

    def transform(self, texts):
        return list(texts)


class _DummyBroadClassifier:
    """Stub broad Stage 1 classifier returning deterministic intent/confidence."""

    def __init__(self, intent: str = "battery_charging", confidence: float = 0.92):
        self.intent = intent
        self.confidence = confidence
        self.classes_ = np.array([intent, "other"])

    def predict(self, features):
        return np.array([self.intent for _ in features])

    def predict_proba(self, features):
        other = 1.0 - self.confidence
        return np.array([[self.confidence, other] for _ in features])


class _DummyStage2BatteryModel:
    """Stub calibrated Stage 2 classifier with configurable label and probabilities."""

    def __init__(self, label: str, proba: list[float], classes: list[str] | None = None):
        self.classes_ = np.array(
            classes
            or [
                "battery_drain",
                "battery_health",
                "battery_replacement",
                "charging_issue",
                "low_power_mode",
                "not_battery",
                "other_battery",
                "overheating",
                "unexpected_shutdown",
            ]
        )
        self._label = label
        self._proba = np.array([proba], dtype=float)

    def predict(self, texts):
        return np.array([self._label for _ in texts])

    def predict_proba(self, texts):
        return self._proba


class _RawMarginOnlyModel:
    """Stub uncalibrated LinearSVC-like model lacking predict_proba."""

    classes_ = np.array(["battery_drain", "charging_issue"])

    def predict(self, texts):
        return np.array(["battery_drain" for _ in texts])

    def decision_function(self, texts):
        return np.array([[1.42] for _ in texts])


def _make_service(
    broad_intent: str = "battery_charging",
    broad_confidence: float = 0.92,
    battery_model=None,
    cases: list[dict] | None = None,
    knowledge: list[dict] | None = None,
) -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier(intent=broad_intent, confidence=broad_confidence)
    svc.battery_model = battery_model
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True

    default_cases = (
        cases
        if cases is not None
        else [
            {
                "customer_text": "My battery drains fast after update",
                "support_text": "Open Settings and tap Battery to review battery usage.",
                "similarity": 0.90,
            }
        ]
    )
    default_knowledge = (
        knowledge
        if knowledge is not None
        else [
            {
                "id": "APPLE-BAT-001",
                "product": "iPhone",
                "intent": "battery_charging",
                "topic": "Check battery usage",
                "guidance": [
                    "Open Settings and tap Battery.",
                    "Review the battery usage information.",
                ],
                "source": "https://support.apple.com/en-in/120745",
                "verification_status": "verified",
                "similarity": 0.90,
            }
        ]
    )
    svc.retrieve = lambda message: default_cases
    svc.retrieve_knowledge = lambda message, intent: default_knowledge
    return svc


def _run_support_http(monkeypatch, service: SupportAgentService, message: str):
    monkeypatch.setenv("API_KEY", "test-secret")
    with patch.object(SupportAgentService, "load", return_value=None):
        with TestClient(app) as client:
            app.state.agent_service = service
            resp = client.post(
                "/api/v1/support",
                json={"message": message},
                headers={"X-API-Key": "test-secret"},
            )
    return resp


# ---------------------------------------------------------------------------
# Objective 1: Active-Mode Escalation & Handoff End-to-End Verification
# ---------------------------------------------------------------------------


def test_active_mode_dangerous_condition_escalates_via_service_and_http(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="battery_drain",
            proba=[0.90, 0.02, 0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01],
        )
    )

    msg = "My iPhone screen is lifting near the battery and smells burnt."
    with patch("app.api.service.generate_response") as gen_mock:
        res = svc.process(msg)
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert "dangerous physical battery condition" in res["decision_reason"].lower()
    assert res["response"] == SAFETY_ESCALATION_RESPONSE
    assert res["battery_classification"]["mode"] == "active"
    assert res["battery_classification"]["safety_trigger"] == "dangerous_battery_condition"

    with patch("app.api.service.generate_response") as gen_mock:
        http_resp = _run_support_http(monkeypatch, svc, msg)
        gen_mock.assert_not_called()

    assert http_resp.status_code == 200
    body = http_resp.json()
    assert body["decision"] == "human_escalation"
    assert body["response"] == SAFETY_ESCALATION_RESPONSE
    assert "battery_classification" not in body


def test_active_mode_replacement_request_escalates_without_generation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="battery_replacement",
            proba=[0.05, 0.05, 0.80, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],
        )
    )

    # Message crafted without deterministic replacement keyword so model-predicted branch runs
    with patch("app.api.service.generate_response") as gen_mock:
        res_model = svc.process("My battery capacity is ruined and cannot hold a charge anymore")
        gen_mock.assert_not_called()

    assert res_model["decision"] == "human_escalation"
    assert res_model["response"] is None
    assert res_model["battery_classification"]["safety_trigger"] == "battery_replacement_predicted"

    with patch("app.api.service.generate_response") as gen_mock:
        http_resp = _run_support_http(monkeypatch, svc, "How much does a battery replacement cost?")
        gen_mock.assert_not_called()

    assert http_resp.status_code == 200
    body = http_resp.json()
    assert body["decision"] == "human_escalation"
    assert body["response"] is None


def test_active_mode_low_confidence_escalates_end_to_end(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="battery_drain",
            proba=[0.52, 0.12, 0.06, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03],
        )
    )

    with patch("app.api.service.generate_response") as gen_mock:
        res = svc.process("My phone runs down somewhat faster today")
        http_resp = _run_support_http(monkeypatch, svc, "My phone runs down somewhat faster today")
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert res["response"] is None
    assert res["battery_classification"]["safety_trigger"] == "low_battery_confidence"
    assert http_resp.status_code == 200
    assert http_resp.json()["decision"] == "human_escalation"
    assert http_resp.json()["response"] is None


def test_active_mode_other_battery_escalates_end_to_end(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="other_battery",
            proba=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.84, 0.02, 0.02],
        )
    )

    with patch("app.api.service.generate_response") as gen_mock:
        res = svc.process("Can I fly with an extra iPhone battery pack in checked luggage?")
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert res["response"] is None
    assert res["battery_classification"]["safety_trigger"] == "other_battery_predicted"


def test_active_mode_not_battery_disagreement_escalates_end_to_end(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="not_battery",
            proba=[0.02, 0.02, 0.02, 0.02, 0.02, 0.85, 0.01, 0.02, 0.02],
        )
    )

    with patch("app.api.service.generate_response") as gen_mock:
        res = svc.process("My screen froze and touch id stopped responding")
        http_resp = _run_support_http(monkeypatch, svc, "My screen froze and touch id stopped responding")
        gen_mock.assert_not_called()

    assert res["decision"] == "human_escalation"
    assert res["response"] is None
    assert res["battery_classification"]["disagreement"] is True
    assert res["battery_classification"]["safety_trigger"] == "stage_disagreement"
    assert http_resp.status_code == 200
    assert http_resp.json()["decision"] == "human_escalation"


def test_active_mode_confident_battery_query_reaches_retrieval_and_generation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        broad_confidence=0.92,
        battery_model=_DummyStage2BatteryModel(
            label="battery_drain",
            proba=[0.85, 0.03, 0.01, 0.04, 0.02, 0.01, 0.01, 0.02, 0.01],
        ),
    )

    grounded_reply = "Open Settings and tap Battery. Review the battery usage information."
    with patch("app.api.service.generate_response", return_value=grounded_reply) as gen_mock:
        res = svc.process("My iPhone battery drains quickly after the latest iOS update")
        gen_mock.assert_called_once()

    assert res["decision"] == "auto_handle"
    assert res["response"] == grounded_reply
    assert res["top_retrieval_similarity"] == 0.90
    assert res["battery_classification"]["battery_escalate"] is False

    with patch("app.api.service.generate_response", return_value=grounded_reply):
        http_resp = _run_support_http(
            monkeypatch, svc, "My iPhone battery drains quickly after the latest iOS update"
        )
    assert http_resp.status_code == 200
    assert http_resp.json()["decision"] == "auto_handle"
    assert http_resp.json()["response"] == grounded_reply


# ---------------------------------------------------------------------------
# Objective 2: Deterministic Safety & Replacement Pattern Audit
# ---------------------------------------------------------------------------


def test_dangerous_patterns_positive_and_indirect_symptoms():
    positive_cases = [
        "My battery is swelling and pushing the back cover off",
        "I noticed a swollen battery on my old iPhone",
        "Smoke is coming out of the charging port",
        "There is a burning smell near my MacBook",
        "My charger sparked and gave me an electric shock",
        "The screen is lifting near the battery on my iPhone",
        "My iPhone display is lifting up near the battery",
        "The back chassis is separating near the battery",
        "Screen is lifting slightly",
    ]
    for text in positive_cases:
        assert has_dangerous_battery_condition(text), f"Expected dangerous trigger for: {text!r}"

    non_dangerous_cases = [
        "My iPhone battery drains overnight",
        "Charging stops at 80 percent",
        "Low power mode turns off automatically",
    ]
    for text in non_dangerous_cases:
        assert not has_dangerous_battery_condition(text), f"Unexpected trigger for: {text!r}"


def test_dangerous_patterns_conservative_behavior_on_negated_historical_question():
    # Conservative design: mentions of swelling/burnt/fire trigger safety escalation even in
    # negated, historical, or informational phrasing rather than risking missed physical hazards.
    conservative_cases = [
        "My battery is not swollen, it just drains fast",
        "My battery was swollen last year before Apple fixed it",
        "Can an iPhone battery swell if left in a hot car?",
    ]
    for text in conservative_cases:
        assert has_dangerous_battery_condition(text)


def test_replacement_patterns_cover_service_cost_and_swap():
    replacement_cases = [
        "I want to replace my iPhone battery",
        "How much is a battery replacement?",
        "What is the cost to replace battery at Apple Store?",
        "Need service pricing for a battery on iPhone 13",
        "Can I swap my battery today?",
    ]
    for text in replacement_cases:
        assert is_battery_replacement_request(text), f"Expected replacement match for: {text!r}"

    assert not is_battery_replacement_request("How do I turn on Low Power Mode?")


# ---------------------------------------------------------------------------
# Objective 3: Shadow-Mode Isolation & Regression Verification
# ---------------------------------------------------------------------------


def test_shadow_mode_does_not_alter_support_decisions_or_responses(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    baseline_svc = _make_service(battery_model=None)
    shadow_escalate_svc = _make_service(
        battery_model=_DummyStage2BatteryModel(
            label="other_battery",
            proba=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.84, 0.02, 0.02],
        )
    )

    msg = "My iPhone battery behaves strangely after charging"
    reply = "Open Settings and tap Battery. Review the battery usage information."
    with patch("app.api.service.generate_response", return_value=reply):
        base_res = baseline_svc.process(msg)
        shadow_res = shadow_escalate_svc.process(msg)

    assert base_res["decision"] == shadow_res["decision"] == "auto_handle"
    assert base_res["decision_reason"] == shadow_res["decision_reason"]
    assert base_res["response"] == shadow_res["response"] == reply
    assert base_res["intent"] == shadow_res["intent"] == "battery_charging"
    assert base_res["classifier_confidence"] == shadow_res["classifier_confidence"]
    assert base_res["top_retrieval_similarity"] == shadow_res["top_retrieval_similarity"]
    assert shadow_res["battery_classification"]["mode"] == "shadow"
    assert shadow_res["battery_classification"]["battery_escalate"] is True

    with patch("app.api.service.generate_response", return_value=reply):
        http_resp = _run_support_http(monkeypatch, shadow_escalate_svc, msg)
    assert http_resp.status_code == 200
    assert http_resp.json()["decision"] == "auto_handle"
    assert set(http_resp.json().keys()) == {
        "customer_message",
        "intent",
        "classifier_confidence",
        "top_retrieval_similarity",
        "decision",
        "decision_reason",
        "response",
    }


def test_non_battery_queries_skip_stage2_in_active_and_shadow_modes(monkeypatch):
    for mode in ("true", "false"):
        monkeypatch.setenv("BATTERY_SHADOW_MODE", mode)
        svc = _make_service(
            broad_intent="connectivity_bluetooth",
            broad_confidence=0.95,
            battery_model=_DummyStage2BatteryModel(
                label="battery_replacement",
                proba=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            knowledge=[
                {
                    "id": "APPLE-BT-001",
                    "product": "iPhone",
                    "intent": "connectivity_bluetooth",
                    "topic": "Reconnect Bluetooth device",
                    "guidance": ["Open Settings and toggle Bluetooth off and back on."],
                    "source": "Apple Support",
                    "verification_status": "verified",
                    "similarity": 0.90,
                }
            ],
        )
        with patch(
            "app.api.service.generate_response",
            return_value="I can help with that. Open Settings and toggle Bluetooth off and back on.",
        ):
            res = svc.process("My Bluetooth headphones keep disconnecting from my iPhone")
        assert res["intent"] == "connectivity_bluetooth"
        assert res["decision"] == "auto_handle"
        assert res["battery_classification"]["battery_model_ran"] is False
        assert res["battery_classification"]["battery_escalate"] is False


# ---------------------------------------------------------------------------
# Objective 5: Probability Calibration, Validation, and Threshold Checks
# ---------------------------------------------------------------------------


def test_probability_validation_and_calibrated_model_contract(tmp_path):
    classes = ["a", "b", "c"]
    assert _validate_probabilities([0.2, 0.5, 0.3], classes) is not None
    assert _validate_probabilities([np.nan, 0.5, 0.5], classes) is None
    assert _validate_probabilities([np.inf, 0.0, 0.0], classes) is None
    assert _validate_probabilities([-0.1, 0.6, 0.5], classes) is None
    assert _validate_probabilities([1.2, -0.1, -0.1], classes) is None
    assert _validate_probabilities([0.4, 0.4, 0.4], classes) is None
    assert _validate_probabilities([0.5, 0.5], classes) is None

    bad_path = tmp_path / "raw_margin.joblib"
    joblib.dump(_RawMarginOnlyModel(), bad_path)
    assert load_battery_model(bad_path) is None


def test_real_calibrated_battery_artifact_probabilities_are_calibrated():
    model = load_battery_model()
    assert model is not None
    samples = [
        "My iPhone battery drains super fast overnight",
        "My phone will not charge when plugged in",
        "My iPhone shut down randomly at 40 percent",
    ]
    probs = model.predict_proba(samples)
    classes = [str(c) for c in model.classes_]
    for row in probs:
        validated = _validate_probabilities(row, classes)
        assert validated is not None
        assert np.all((validated >= 0.0) & (validated <= 1.0))
        assert np.isclose(float(validated.sum()), 1.0, atol=1e-4)

    result = classify_battery_sub_intent(
        samples[0],
        broad_intent="battery_charging",
        battery_model=model,
        shadow_mode=False,
    )
    assert result["battery_model_ran"] is True
    assert 0.0 <= result["battery_confidence"] <= 1.0


def test_confidence_threshold_configuration_and_safe_defaults(monkeypatch):
    monkeypatch.delenv("BATTERY_CONFIDENCE_THRESHOLD", raising=False)
    assert get_battery_confidence_threshold() == DEFAULT_BATTERY_CONFIDENCE_THRESHOLD == 0.65

    monkeypatch.setenv("BATTERY_CONFIDENCE_THRESHOLD", "0.80")
    assert get_battery_confidence_threshold() == 0.80

    model = _DummyStage2BatteryModel(
        label="battery_drain",
        proba=[0.70, 0.05, 0.05, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02],
    )
    res_high_thresh = classify_battery_sub_intent(
        "My battery drains quickly",
        broad_intent="battery_charging",
        battery_model=model,
        shadow_mode=False,
    )
    assert res_high_thresh["battery_escalate"] is True
    assert res_high_thresh["safety_trigger"] == "low_battery_confidence"

    monkeypatch.setenv("BATTERY_CONFIDENCE_THRESHOLD", "not-a-float")
    assert get_battery_confidence_threshold() == 0.65

    monkeypatch.setenv("BATTERY_CONFIDENCE_THRESHOLD", "1.5")
    assert get_battery_confidence_threshold() == 0.65

    res_default_thresh = classify_battery_sub_intent(
        "My battery drains quickly",
        broad_intent="battery_charging",
        battery_model=model,
        shadow_mode=False,
    )
    assert res_default_thresh["battery_escalate"] is False
