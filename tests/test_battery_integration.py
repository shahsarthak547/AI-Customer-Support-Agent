import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.service import SupportAgentService
from src.agent.battery_classifier import (
    EXPECTED_BATTERY_LABELS,
    classify_battery_sub_intent,
    get_battery_confidence_threshold,
    is_battery_shadow_mode,
    load_battery_model,
)
from src.agent.response_validator import validate_response


def _make_mock_battery_model(pred_label: str, probs: list[float], classes=None):
    if classes is None:
        classes = sorted(EXPECTED_BATTERY_LABELS)
    model = MagicMock()
    model.classes_ = np.array(classes)
    model.predict.return_value = np.array([pred_label])
    model.predict_proba.return_value = np.array([probs], dtype=float)
    return model


def _uniform_probs_with_peak(peak_label: str, peak_val: float, classes=None):
    if classes is None:
        classes = sorted(EXPECTED_BATTERY_LABELS)
    rem = (1.0 - peak_val) / (len(classes) - 1)
    return [peak_val if c == peak_label else rem for c in classes]


def _make_service_with_mocks(broad_intent: str, broad_conf: float, battery_model=None):
    service = SupportAgentService()
    service.loaded = True
    service.battery_model = battery_model
    service.vectorizer = MagicMock()
    service.classifier = MagicMock()
    service.vectorizer.transform.return_value = "vec"
    service.classifier.predict.return_value = [broad_intent]
    service.classifier.predict_proba.return_value = np.array([[broad_conf, 1.0 - broad_conf]])
    return service


# ---------------------------------------------------------------------------
# 1. Configuration & Model Loading Tests
# ---------------------------------------------------------------------------


def test_shadow_mode_enabled_by_default(monkeypatch):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    monkeypatch.delenv("BATTERY_CLASSIFIER_MODE", raising=False)
    assert is_battery_shadow_mode() is True


def test_active_mode_switch_via_env(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    monkeypatch.delenv("BATTERY_CLASSIFIER_MODE", raising=False)
    assert is_battery_shadow_mode() is False

    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    monkeypatch.setenv("BATTERY_CLASSIFIER_MODE", "active")
    assert is_battery_shadow_mode() is False


def test_missing_and_corrupt_model_fail_gracefully(tmp_path):
    missing_path = tmp_path / "does_not_exist.joblib"
    assert load_battery_model(missing_path) is None

    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_text("not a valid pickle", encoding="utf-8")
    assert load_battery_model(corrupt_path) is None


def test_service_load_does_not_crash_if_battery_model_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("BATTERY_MODEL_PATH", str(tmp_path / "missing.joblib"))
    service = SupportAgentService()
    fake_broad = {"vectorizer": MagicMock(), "model": MagicMock()}
    with (
        patch("app.api.service.joblib.load", return_value=fake_broad),
        patch("app.api.service.load_retrieval", return_value={"ok": True}),
        patch("app.api.service.load_knowledge", return_value={"entries": []}),
    ):
        service.load()

    assert service.loaded is True
    assert service.battery_model is None


def test_model_is_loaded_once_not_per_request(monkeypatch):
    monkeypatch.delenv("BATTERY_MODEL_PATH", raising=False)
    service = SupportAgentService()
    fake_broad_vec = MagicMock()
    fake_broad_clf = MagicMock()
    fake_broad_vec.transform.return_value = "vec"
    fake_broad_clf.predict.return_value = ["battery_charging"]
    fake_broad_clf.predict_proba.return_value = np.array([[0.95, 0.05]])
    fake_battery_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.90),
    )

    with (
        patch(
            "app.api.service.joblib.load",
            return_value={"vectorizer": fake_broad_vec, "model": fake_broad_clf},
        ) as mock_broad_load,
        patch(
            "app.api.service.load_battery_model",
            return_value=fake_battery_model,
        ) as mock_bat_load,
        patch("app.api.service.load_retrieval", return_value={}),
        patch("app.api.service.load_knowledge", return_value={"entries": []}),
    ):
        service.load()
        service.classify_with_details("My iPhone battery drains fast")
        service.classify_with_details("My iPhone battery drains quickly")
        service.classify_with_details("Battery drops 20% in an hour")

    assert mock_broad_load.call_count == 1
    assert mock_bat_load.call_count == 1


# ---------------------------------------------------------------------------
# 2. Routing Tests
# ---------------------------------------------------------------------------


def test_broad_battery_intent_triggers_battery_classifier():
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.88),
    )
    service = _make_service_with_mocks("battery_charging", 0.92, battery_model=bat_model)

    details = service.classify_with_details("My iPhone battery drains fast")

    assert details["intent"] == "battery_charging"
    assert details["confidence"] == pytest.approx(0.92)
    bat = details["battery_classification"]
    assert bat["battery_model_ran"] is True
    assert bat["battery_sub_intent"] == "battery_drain"
    assert bat["battery_confidence"] == pytest.approx(0.88)
    bat_model.predict.assert_called_once()
    bat_model.predict_proba.assert_called_once()


def test_broad_non_battery_intent_does_not_trigger_battery_classifier():
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.88),
    )
    service = _make_service_with_mocks("connectivity", 0.91, battery_model=bat_model)

    details = service.classify_with_details("My Wi-Fi keeps disconnecting")

    assert details["intent"] == "connectivity"
    bat = details["battery_classification"]
    assert bat["battery_model_ran"] is False
    assert bat["battery_sub_intent"] is None
    assert bat["battery_confidence"] is None
    assert bat["battery_escalate"] is False
    bat_model.predict.assert_not_called()


def test_non_battery_process_behavior_unchanged():
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.88),
    )
    service = _make_service_with_mocks("connectivity", 0.95, battery_model=bat_model)

    with (
        patch.object(
            service,
            "retrieve",
            return_value=[{"customer_text": "wifi", "support_text": "reset", "similarity": 0.9}],
        ),
        patch.object(
            service,
            "retrieve_knowledge",
            return_value=[{
                "id": "CONN-1",
                "intent": "connectivity",
                "guidance": ["Reset network settings."],
                "verification_status": "verified",
            }],
        ),
        patch("app.api.service.generate_response", return_value="Reset network settings."),
    ):
        res = service.process("My Wi-Fi disconnects constantly")

    assert res["intent"] == "connectivity"
    assert res["decision"] == "auto_handle"
    assert res["response"] == "Reset network settings."
    assert res["battery_classification"]["battery_model_ran"] is False


# ---------------------------------------------------------------------------
# 3. Safety & Deterministic Escalation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "My iPhone battery is swelling and pushing the screen out",
        "There is a huge battery bulge on my MacBook",
        "Battery deformation is splitting my phone open",
        "My charging port started smoking and smells burnt",
    ],
)
def test_dangerous_battery_conditions_always_escalate_regardless_of_confidence(message):
    # Even if model would return 0.99 battery_drain, safety check must override.
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.99),
    )
    res = classify_battery_sub_intent(
        message=message,
        broad_intent="battery_charging",
        battery_model=bat_model,
        shadow_mode=False,
    )

    assert res["battery_escalate"] is True
    assert res["safety_trigger"] == "dangerous_battery_condition"
    assert res["safety_response"] is not None
    assert "stop using" in res["safety_response"].lower()
    assert validate_response(res["safety_response"], message)["safe"] is True
    bat_model.predict.assert_not_called()


@pytest.mark.parametrize(
    "message",
    [
        "How much does a battery replacement cost for iPhone 7?",
        "Should I replace my battery at the Apple Store?",
    ],
)
def test_battery_replacement_requests_always_escalate(message):
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.99),
    )
    res = classify_battery_sub_intent(
        message=message,
        broad_intent="battery_charging",
        battery_model=bat_model,
        shadow_mode=False,
    )

    assert res["battery_escalate"] is True
    assert res["battery_sub_intent"] == "battery_replacement"
    assert res["safety_trigger"] == "battery_replacement_request"


@pytest.mark.parametrize("bad_input", ["", "   \t\n  ", "???!!!..."])
def test_empty_whitespace_and_meaningless_input_escalate_safely(bad_input):
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.95),
    )
    res = classify_battery_sub_intent(
        message=bad_input,
        broad_intent="battery_charging",
        battery_model=bat_model,
        shadow_mode=False,
    )

    assert res["battery_escalate"] is True
    assert res["safety_trigger"] == "invalid_or_empty_input"


def test_missing_battery_model_triggers_safe_escalation():
    res = classify_battery_sub_intent(
        message="My battery drains fast",
        broad_intent="battery_charging",
        battery_model=None,
        shadow_mode=False,
    )

    assert res["battery_escalate"] is True
    assert res["safety_trigger"] == "battery_model_unavailable"


# ---------------------------------------------------------------------------
# 4. Confidence, Disagreement, Probability Validation & Shadow vs Active Mode
# ---------------------------------------------------------------------------


def test_shadow_mode_records_prediction_without_blocking_response(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")
    # Even on a dangerous swelling prompt, shadow mode must NOT alter existing response flow.
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.40),
    )
    service = _make_service_with_mocks("battery_charging", 0.99, battery_model=bat_model)

    verified_knowledge = [{
        "id": "APPLE-BAT-001",
        "intent": "battery_charging",
        "topic": "Check battery usage",
        "guidance": ["Open Settings and tap Battery."],
        "verification_status": "verified",
    }]

    with (
        patch.object(service, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.95}]),
        patch.object(service, "retrieve_knowledge", return_value=verified_knowledge),
        patch("app.api.service.generate_response", return_value="Open Settings and tap Battery."),
    ):
        res = service.process("My battery drains fast and is low confidence")

    assert res["decision"] == "auto_handle"
    assert res["response"] == "Open Settings and tap Battery."
    assert res["battery_classification"]["mode"] == "shadow"
    assert res["battery_classification"]["battery_escalate"] is True


def test_active_mode_high_confidence_vs_low_confidence(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    monkeypatch.setenv("BATTERY_CONFIDENCE_THRESHOLD", "0.70")
    assert get_battery_confidence_threshold() == pytest.approx(0.70)

    verified_knowledge = [{
        "id": "APPLE-BAT-001",
        "intent": "battery_charging",
        "topic": "Check battery usage",
        "guidance": ["Open Settings and tap Battery."],
        "verification_status": "verified",
    }]

    # High confidence -> proceeds through existing grounded response pipeline
    high_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.85),
    )
    svc_high = _make_service_with_mocks("battery_charging", 0.95, battery_model=high_model)
    with (
        patch.object(svc_high, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.95}]),
        patch.object(svc_high, "retrieve_knowledge", return_value=verified_knowledge),
        patch("app.api.service.generate_response", return_value="Open Settings and tap Battery."),
    ):
        res_high = svc_high.process("My battery drains quickly")
    assert res_high["decision"] == "auto_handle"
    assert res_high["battery_classification"]["battery_escalate"] is False

    # Low confidence -> active mode escalates
    low_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.50),
    )
    svc_low = _make_service_with_mocks("battery_charging", 0.95, battery_model=low_model)
    with (
        patch.object(svc_low, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.95}]),
        patch.object(svc_low, "retrieve_knowledge", return_value=verified_knowledge),
    ):
        res_low = svc_low.process("My battery acts weird")
    assert res_low["decision"] == "human_escalation"
    assert res_low["response"] is None
    assert "below configured threshold" in res_low["decision_reason"]


def test_active_mode_safety_escalates_with_safety_response(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.95),
    )
    service = _make_service_with_mocks("battery_charging", 0.95, battery_model=bat_model)
    with (
        patch.object(service, "retrieve", return_value=[{"customer_text": "x", "support_text": "y", "similarity": 0.95}]),
        patch.object(service, "retrieve_knowledge", return_value=[]),
    ):
        res = service.process("My iPhone battery is swelling and bulging")

    assert res["decision"] == "human_escalation"
    assert res["response"] is not None
    assert "stop using" in res["response"].lower()


def test_stage2_not_battery_recorded_as_disagreement():
    bat_model = _make_mock_battery_model(
        "not_battery",
        _uniform_probs_with_peak("not_battery", 0.89),
    )
    res = classify_battery_sub_intent(
        message="iTunes charged me twice for an album",
        broad_intent="battery_charging",
        battery_model=bat_model,
        shadow_mode=True,
    )

    assert res["broad_intent"] == "battery_charging"
    assert res["battery_sub_intent"] == "not_battery"
    assert res["disagreement"] is True
    assert res["battery_escalate"] is True
    assert "disagreement" in res["battery_escalation_reason"].lower()


@pytest.mark.parametrize(
    "bad_probs",
    [
        [np.nan, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2],
        [np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
        [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
)
def test_invalid_or_non_finite_probabilities_handled_safely(bad_probs):
    bat_model = _make_mock_battery_model("battery_drain", bad_probs)
    res = classify_battery_sub_intent(
        message="My battery drains fast",
        broad_intent="battery_charging",
        battery_model=bat_model,
        shadow_mode=False,
    )

    assert res["battery_escalate"] is True
    assert res["battery_confidence"] is None
    assert res["safety_trigger"] == "invalid_probabilities"


def test_real_calibrated_model_probabilities_valid():
    model = load_battery_model()
    assert model is not None
    assert set(str(c) for c in model.classes_) == EXPECTED_BATTERY_LABELS

    proba = model.predict_proba(["My iPhone battery drains quickly after updating"])[0]
    assert np.all(np.isfinite(proba))
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert float(proba.sum()) == pytest.approx(1.0, abs=1e-5)


def test_logs_do_not_expose_raw_customer_text(caplog):
    bat_model = _make_mock_battery_model(
        "battery_drain",
        _uniform_probs_with_peak("battery_drain", 0.85),
    )
    service = _make_service_with_mocks("battery_charging", 0.94, battery_model=bat_model)
    secret_text = "UNIQUE_PII_MARKER_JohnDoe_5551234 battery drains quickly"

    with caplog.at_level(logging.INFO):
        service.classify_with_details(secret_text)

    assert "UNIQUE_PII_MARKER" not in caplog.text
    assert "JohnDoe" not in caplog.text
    assert "battery_stage2_eval" in caplog.text


# ---------------------------------------------------------------------------
# 5. API Backward-Compatibility Tests (/classify & /support)
# ---------------------------------------------------------------------------


def test_api_support_and_classify_preserve_schema_in_shadow_mode(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")

    with TestClient(app) as client:
        r_cls = client.post(
            "/api/v1/classify",
            json={"message": "My iPhone battery is draining really quickly"},
            headers={"X-API-Key": "test-secret"},
        )
        assert r_cls.status_code == 200
        assert set(r_cls.json().keys()) == {"message", "intent", "confidence"}
        assert "X-Request-ID" in r_cls.headers

        with patch("app.api.service.generate_response", return_value="Open Settings and tap Battery."):
            r_sup = client.post(
                "/api/v1/support",
                json={"message": "My iPhone battery is draining really quickly"},
                headers={"X-API-Key": "test-secret"},
            )
        assert r_sup.status_code == 200
        assert set(r_sup.json().keys()) == {
            "customer_message",
            "intent",
            "classifier_confidence",
            "top_retrieval_similarity",
            "decision",
            "decision_reason",
            "response",
        }


def test_rate_limiting_remains_active(monkeypatch):
    from app.api.main import limiter

    monkeypatch.setenv("API_KEY", "test-secret")
    limiter.reset()
    with TestClient(app) as client:
        statuses = []
        for _ in range(31):
            r = client.post(
                "/api/v1/classify",
                json={"message": "My iPhone battery drains quickly"},
                headers={"X-API-Key": "test-secret"},
            )
            statuses.append(r.status_code)
    limiter.reset()
    assert statuses[:30] == [200] * 30
    assert statuses[30] == 429
