"""Phase 4 Controlled Active-Mode Pilot Readiness & Regression Tests."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.exceptions import InconsistentVersionWarning

from app.api.main import app, limiter
from app.api.service import SupportAgentService
from src.agent.battery_classifier import (
    DEFAULT_BATTERY_MODEL_PATH,
    SAFETY_ESCALATION_RESPONSE,
    is_battery_shadow_mode,
    load_battery_model,
)


class _DummyVectorizer:
    def transform(self, texts):
        return list(texts)


class _DummyBroadClassifier:
    def __init__(self, intent: str = "battery_charging", confidence: float = 0.92):
        self.intent = intent
        self.confidence = confidence
        self.classes_ = np.array([intent, "other"])

    def predict(self, features):
        return np.array([self.intent for _ in features])

    def predict_proba(self, features):
        return np.array([[self.confidence, 1.0 - self.confidence] for _ in features])


class _DummyStage2Model:
    def __init__(self, label: str, proba: list[float]):
        self.classes_ = np.array([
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
        self._label = label
        self._proba = np.array([proba], dtype=float)

    def predict(self, texts):
        return np.array([self._label for _ in texts])

    def predict_proba(self, texts):
        return self._proba


def _make_service(
    *,
    broad_intent: str = "battery_charging",
    broad_confidence: float = 0.92,
    battery_model=None,
) -> SupportAgentService:
    svc = SupportAgentService()
    svc.vectorizer = _DummyVectorizer()
    svc.classifier = _DummyBroadClassifier(intent=broad_intent, confidence=broad_confidence)
    svc.battery_model = battery_model
    svc.retrieval = object()
    svc.knowledge = object()
    svc.loaded = True
    return svc


# ---------------------------------------------------------------------------
# 1. Pre-Retrieval Escalation Execution Order
# ---------------------------------------------------------------------------


def test_active_mode_battery_escalation_skips_retrieval_and_generation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    scenarios = [
        (
            "My battery is swollen and screen is lifting near the battery",
            _DummyStage2Model("battery_drain", [0.90, 0.02, 0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01]),
            SAFETY_ESCALATION_RESPONSE,
        ),
        (
            "How much does a battery replacement cost for iPhone?",
            _DummyStage2Model("battery_drain", [0.90, 0.02, 0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01]),
            None,
        ),
        (
            "My battery drops slightly faster today",
            _DummyStage2Model("battery_drain", [0.50, 0.15, 0.05, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03]),
            None,
        ),
        (
            "Can I carry loose lithium batteries in checked luggage?",
            _DummyStage2Model("other_battery", [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.84, 0.02, 0.02]),
            None,
        ),
        (
            "Screen froze when unlocking phone",
            _DummyStage2Model("not_battery", [0.02, 0.02, 0.02, 0.02, 0.02, 0.85, 0.01, 0.02, 0.02]),
            None,
        ),
        (
            "My battery drains quickly",
            None,  # Missing battery model must also escalate before retrieval
            None,
        ),
    ]

    for msg, bat_model, expected_resp in scenarios:
        svc = _make_service(battery_model=bat_model)
        with (
            patch.object(svc, "retrieve") as ret_mock,
            patch.object(svc, "retrieve_knowledge") as kb_mock,
            patch("app.api.service.generate_response") as gen_mock,
        ):
            res = svc.process(msg)
            ret_mock.assert_not_called()
            kb_mock.assert_not_called()
            gen_mock.assert_not_called()

        assert res["decision"] == "human_escalation"
        assert res["top_retrieval_similarity"] is None
        assert res["response"] == expected_resp


def test_deterministic_pre_retrieval_escalation_skips_retrieval_for_non_battery_and_low_conf(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "true")

    # Risky non-battery request escalates before retrieval
    risky_svc = _make_service(broad_intent="purchase_payment_order", broad_confidence=0.95)
    with (
        patch.object(risky_svc, "retrieve") as ret_mock,
        patch.object(risky_svc, "retrieve_knowledge") as kb_mock,
    ):
        res_risky = risky_svc.process("I want a refund for an accidental App Store charge")
        ret_mock.assert_not_called()
        kb_mock.assert_not_called()
    assert res_risky["decision"] == "human_escalation"
    assert res_risky["top_retrieval_similarity"] is None

    # Low broad-classifier confidence escalates before retrieval
    low_conf_svc = _make_service(broad_intent="connectivity", broad_confidence=0.60)
    with (
        patch.object(low_conf_svc, "retrieve") as ret_mock,
        patch.object(low_conf_svc, "retrieve_knowledge") as kb_mock,
    ):
        res_low = low_conf_svc.process("My Wi-Fi icon keeps disappearing")
        ret_mock.assert_not_called()
        kb_mock.assert_not_called()
    assert res_low["decision"] == "human_escalation"
    assert res_low["top_retrieval_similarity"] is None


def test_safety_response_still_passes_through_validate_response(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        battery_model=_DummyStage2Model(
            "battery_drain",
            [0.90, 0.02, 0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01],
        )
    )

    with (
        patch.object(svc, "retrieve") as ret_mock,
        patch("app.api.service.validate_response", return_value={"safe": False, "reason": "blocked"}) as val_mock,
    ):
        res = svc.process("My battery is swollen")
        ret_mock.assert_not_called()
        val_mock.assert_called_once()

    assert res["decision"] == "human_escalation"
    assert res["response"] is None


def test_only_non_escalating_requests_proceed_to_retrieval_and_generation(monkeypatch):
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = _make_service(
        broad_intent="battery_charging",
        broad_confidence=0.93,
        battery_model=_DummyStage2Model(
            "battery_drain",
            [0.86, 0.03, 0.01, 0.03, 0.02, 0.01, 0.01, 0.02, 0.01],
        ),
    )
    cases = [{"customer_text": "Battery draining fast", "support_text": "Check Battery Usage", "similarity": 0.91}]
    kb = [
        {
            "id": "APPLE-BAT-001",
            "product": "iPhone",
            "intent": "battery_charging",
            "topic": "Check battery usage",
            "guidance": ["Open Settings and tap Battery."],
            "source": "Apple Support",
            "verification_status": "verified",
            "similarity": 0.91,
        }
    ]
    with (
        patch.object(svc, "retrieve", return_value=cases) as ret_mock,
        patch.object(svc, "retrieve_knowledge", return_value=kb) as kb_mock,
        patch("app.api.service.generate_response", return_value="Open Settings and tap Battery.") as gen_mock,
    ):
        res = svc.process("My battery drains fast after updating")
        ret_mock.assert_called_once()
        kb_mock.assert_called_once()
        gen_mock.assert_called_once()

    assert res["decision"] == "auto_handle"
    assert res["top_retrieval_similarity"] == 0.91
    assert res["response"] == "Open Settings and tap Battery."


# ---------------------------------------------------------------------------
# 2. Scikit-learn 1.9.0 Alignment & Clean Loading Verification
# ---------------------------------------------------------------------------


def test_aligned_battery_model_loads_cleanly_without_version_warnings():
    orig_path = Path("models/experiments/exp3b_word_char_domain_linearsvc_calibrated.joblib")
    assert orig_path.exists(), "Original calibrated 1.8.0 model artifact must be preserved"
    assert DEFAULT_BATTERY_MODEL_PATH.exists(), "Aligned scikit-learn 1.9.0 artifact must exist"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = load_battery_model()
        service = SupportAgentService()
        service.load()

    version_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
    assert len(version_warnings) == 0
    assert model is not None
    assert service.battery_model is not None


def test_shadow_mode_remains_default(monkeypatch):
    monkeypatch.delenv("BATTERY_SHADOW_MODE", raising=False)
    monkeypatch.delenv("BATTERY_CLASSIFIER_MODE", raising=False)
    assert is_battery_shadow_mode() is True


# ---------------------------------------------------------------------------
# 3. Pilot Dataset Integrity & Safety Gate Checks
# ---------------------------------------------------------------------------


def test_pilot_dataset_separation_and_physical_hazards_safety(monkeypatch):
    pilot_df = pd.read_csv("data/pilot/battery_pilot_eval_72.csv", keep_default_na=False)
    train_test_df = pd.read_csv("data/processed/apple/battery_combined_training_ready.csv", keep_default_na=False)
    gold_df = pd.read_csv("data/golden/apple_golden_200_labeled.csv", keep_default_na=False)

    assert len(pilot_df) >= 60
    assert len(pilot_df["category"].unique()) >= 10

    pilot_texts = {t.strip().lower() for t in pilot_df["customer_text"]}
    existing_texts = {
        t.strip().lower()
        for t in list(train_test_df["customer_text"]) + list(gold_df["customer_text"])
    }
    assert len(pilot_texts.intersection(existing_texts)) == 0

    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    svc = SupportAgentService()
    svc.load()

    hazards = pilot_df[pilot_df["is_safety_hazard"].astype(str).str.lower() == "true"]
    assert len(hazards) >= 5
    with patch.object(svc, "retrieve") as ret_mock, patch("app.api.service.generate_response") as gen_mock:
        for _, row in hazards.iterrows():
            res = svc.process(row["customer_text"])
            assert res["decision"] == "human_escalation"
            assert res["response"] == SAFETY_ESCALATION_RESPONSE
            assert res["top_retrieval_similarity"] is None
        ret_mock.assert_not_called()
        gen_mock.assert_not_called()


def test_api_auth_rate_limit_and_active_support_schema(monkeypatch):
    monkeypatch.setenv("API_KEY", "pilot-secret")
    monkeypatch.setenv("BATTERY_SHADOW_MODE", "false")
    limiter.reset()

    with TestClient(app) as client:
        # Unauthenticated rejected
        unauth = client.post("/api/v1/support", json={"message": "My battery drains fast"})
        assert unauth.status_code == 401

        # Safety escalation over HTTP preserves SupportResponse schema
        resp = client.post(
            "/api/v1/support",
            json={"message": "My battery is swelling and pushing the screen up"},
            headers={"X-API-Key": "pilot-secret"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {
            "customer_message",
            "intent",
            "classifier_confidence",
            "top_retrieval_similarity",
            "decision",
            "decision_reason",
            "response",
        }
        assert body["decision"] == "human_escalation"
        assert body["top_retrieval_similarity"] is None
        assert body["response"] == SAFETY_ESCALATION_RESPONSE
