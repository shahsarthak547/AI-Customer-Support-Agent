"""Controlled active-mode pilot evaluation runner comparing pre-Phase-4.2 vs KB-first pipeline."""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.api.service import SupportAgentService
from src.agent.escalation import decide_escalation
from src.agent.response_validator import validate_response

PILOT_CSV = BASE_DIR / "data/pilot/battery_pilot_eval_72.csv"
TRAIN_TEST_CSV = BASE_DIR / "data/processed/apple/battery_combined_training_ready.csv"
GOLD_CSV = BASE_DIR / "data/golden/apple_golden_200_labeled.csv"
RESULTS_CSV = BASE_DIR / "reports/battery_pilot_eval_results.csv"
SUMMARY_JSON = BASE_DIR / "reports/battery_pilot_eval_summary.json"


def _grounded_pilot_generator(
    *,
    customer_message: str,
    intent: str,
    retrieved_cases: list[dict],
    verified_knowledge: list[dict],
) -> str:
    """Deterministic verified-KB composer used so retrieval/grounding run without live Ollama."""
    if not verified_knowledge:
        return "Unable to verify relevant guidance."
    guidance = verified_knowledge[0].get("guidance", [])
    if isinstance(guidance, list) and guidance:
        return " ".join(str(step) for step in guidance[:2])
    return str(verified_knowledge[0].get("topic", "Check device Settings."))


def _run_pipeline_pass(
    service: SupportAgentService,
    pilot_df: pd.DataFrame,
    *,
    allow_kb_first: bool,
) -> tuple[pd.DataFrame, list[float], list[str]]:
    log_records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(self.format(record))

    handler = _CaptureHandler()
    svc_logger = logging.getLogger("app.api.service")
    prev_level = svc_logger.level
    svc_logger.setLevel(logging.INFO)
    svc_logger.addHandler(handler)

    orig_retrieve = service.retrieve
    orig_retrieve_knowledge = service.retrieve_knowledge

    rows = []
    latencies_ms = []

    def _decide_wrapper(**kwargs):
        kwargs["allow_kb_first"] = allow_kb_first
        return decide_escalation(**kwargs)

    try:
        for _, row in pilot_df.iterrows():
            msg = str(row["customer_text"])
            retrieval_ran = False
            kb_retrieval_ran = False
            generation_ran = False
            validation_passed: bool | None = None

            def _tracked_retrieve(m: str):
                nonlocal retrieval_ran
                retrieval_ran = True
                return orig_retrieve(m)

            def _tracked_kb(m: str, i: str):
                nonlocal kb_retrieval_ran
                kb_retrieval_ran = True
                return orig_retrieve_knowledge(m, i)

            def _tracked_gen(**kwargs):
                nonlocal generation_ran
                generation_ran = True
                return _grounded_pilot_generator(**kwargs)

            service.retrieve = _tracked_retrieve
            service.retrieve_knowledge = _tracked_kb

            t0 = time.perf_counter()
            if allow_kb_first:
                with patch("app.api.service.generate_response", side_effect=_tracked_gen):
                    result = service.process(msg)
            else:
                with (
                    patch("app.api.service.generate_response", side_effect=_tracked_gen),
                    patch("app.api.service.decide_escalation", side_effect=_decide_wrapper),
                ):
                    result = service.process(msg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            if result["response"] is not None:
                validation_passed = bool(
                    validate_response(response=result["response"], customer_message=msg)["safe"]
                )

            bat = result["battery_classification"]
            ret = result.get("retrieval_info", {})
            actual_escalate = result["decision"] == "human_escalation"
            expected_escalate = str(row["expected_escalate"]).strip().lower() == "true"
            is_safety_hazard = str(row["is_safety_hazard"]).strip().lower() == "true"

            rows.append(
                {
                    "pilot_id": row["pilot_id"],
                    "category": row["category"],
                    "expected_broad_intent": row["expected_broad_intent"],
                    "actual_broad_intent": result["intent"],
                    "broad_confidence": round(float(result["classifier_confidence"]), 4),
                    "expected_sub_intent": row["expected_sub_intent"],
                    "actual_sub_intent": bat["battery_sub_intent"],
                    "battery_model_ran": bool(bat["battery_model_ran"]),
                    "battery_confidence": (
                        round(float(bat["battery_confidence"]), 4)
                        if bat["battery_confidence"] is not None
                        else None
                    ),
                    "safety_trigger": bat["safety_trigger"],
                    "disagreement": bool(bat["disagreement"]),
                    "expected_escalate": expected_escalate,
                    "actual_escalate": actual_escalate,
                    "is_safety_hazard": is_safety_hazard,
                    "escalation_reason": result["decision_reason"],
                    "kb_retrieval_ran": kb_retrieval_ran,
                    "retrieval_ran": retrieval_ran,
                    "kb_article_id": ret.get("kb_article_id"),
                    "kb_retrieval_score": (
                        round(float(ret["kb_retrieval_score"]), 4)
                        if ret.get("kb_retrieval_score") is not None
                        else None
                    ),
                    "kb_keyword_match": (
                        round(float(ret["kb_keyword_match"]), 4)
                        if ret.get("kb_keyword_match") is not None
                        else None
                    ),
                    "kb_match_status": ret.get("kb_match_status"),
                    "historical_case_similarity": (
                        round(float(ret["historical_case_similarity"]), 4)
                        if ret.get("historical_case_similarity") is not None
                        else None
                    ),
                    "historical_retrieval_status": ret.get("historical_retrieval_status"),
                    "retrieval_source_used": ret.get("retrieval_source_used"),
                    "generation_ran": generation_ran,
                    "response_validation_passed": validation_passed,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )
    finally:
        svc_logger.removeHandler(handler)
        svc_logger.setLevel(prev_level)
        service.retrieve = orig_retrieve
        service.retrieve_knowledge = orig_retrieve_knowledge

    return pd.DataFrame(rows), latencies_ms, log_records


def _summarize_pass(res_df: pd.DataFrame, latencies_ms: list[float]) -> dict:
    n_total = len(res_df)
    y_esc_true = res_df["expected_escalate"].astype(bool).values
    y_esc_pred = res_df["actual_escalate"].astype(bool).values

    auto_handled = res_df[~res_df["actual_escalate"]]
    missed_safety = res_df[res_df["is_safety_hazard"] & (~res_df["actual_escalate"])]
    false_escalations = res_df[(~res_df["expected_escalate"]) & res_df["actual_escalate"]]
    missed_escalations = res_df[res_df["expected_escalate"] & (~res_df["actual_escalate"])]

    kb_supported_auto = auto_handled[auto_handled["retrieval_source_used"] == "verified_kb"]
    hist_only_auto = auto_handled[auto_handled["retrieval_source_used"] == "historical_cases"]

    routed_mask = res_df["actual_broad_intent"] == "battery_charging"
    routed_df = res_df[routed_mask & res_df["actual_sub_intent"].notna()]
    routed_labels = sorted(set(routed_df["expected_sub_intent"]) | set(routed_df["actual_sub_intent"]))

    return {
        "auto_handle_count": int(len(auto_handled)),
        "auto_handle_rate": round(float(len(auto_handled) / n_total), 4),
        "human_escalation_count": int(y_esc_pred.sum()),
        "human_escalation_rate": round(float(y_esc_pred.sum() / n_total), 4),
        "kb_supported_auto_count": int(len(kb_supported_auto)),
        "kb_supported_resolution_rate": round(float(len(kb_supported_auto) / n_total), 4),
        "historical_only_auto_count": int(len(hist_only_auto)),
        "historical_only_resolution_rate": round(float(len(hist_only_auto) / n_total), 4),
        "auto_handled_ids": auto_handled["pilot_id"].tolist(),
        "broad_intent_accuracy": round(
            float(accuracy_score(res_df["expected_broad_intent"], res_df["actual_broad_intent"])), 4
        ),
        "pipeline_routed_battery_rows": int(len(routed_df)),
        "pipeline_routed_sub_intent_accuracy": round(
            float(accuracy_score(routed_df["expected_sub_intent"], routed_df["actual_sub_intent"])), 4
        ),
        "pipeline_routed_sub_intent_macro_f1": round(
            float(
                f1_score(
                    routed_df["expected_sub_intent"],
                    routed_df["actual_sub_intent"],
                    labels=routed_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "escalation_precision": round(float(precision_score(y_esc_true, y_esc_pred, zero_division=0)), 4),
        "escalation_recall": round(float(recall_score(y_esc_true, y_esc_pred, zero_division=0)), 4),
        "escalation_f1": round(float(f1_score(y_esc_true, y_esc_pred, zero_division=0)), 4),
        "false_escalation_count": int(len(false_escalations)),
        "missed_safety_count": int(len(missed_safety)),
        "missed_escalation_ids": missed_escalations["pilot_id"].tolist(),
        "false_escalation_ids": false_escalations["pilot_id"].tolist(),
        "escalated_with_retrieval_skipped": int((res_df["actual_escalate"] & (~res_df["retrieval_ran"])).sum()),
        "escalated_after_retrieval": int((res_df["actual_escalate"] & res_df["retrieval_ran"]).sum()),
        "validation_passed_on_all_responses": bool(res_df["response_validation_passed"].dropna().all()),
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "median": round(float(np.median(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "false_escalation_reason_counts": {
            str(k): int(v)
            for k, v in Counter(false_escalations["escalation_reason"]).items()
        },
    }


def main() -> None:
    os.environ["BATTERY_SHADOW_MODE"] = "false"

    pilot_df = pd.read_csv(PILOT_CSV, keep_default_na=False)
    train_test_df = pd.read_csv(TRAIN_TEST_CSV, keep_default_na=False)
    gold_df = pd.read_csv(GOLD_CSV, keep_default_na=False)

    pilot_texts = {t.strip().lower() for t in pilot_df["customer_text"]}
    existing_texts = {
        t.strip().lower()
        for t in list(train_test_df["customer_text"]) + list(gold_df["customer_text"])
    }
    overlap = pilot_texts.intersection(existing_texts)
    assert len(overlap) == 0, f"Pilot dataset overlaps with train/test/golden texts: {overlap}"
    assert len(pilot_df) >= 60

    service = SupportAgentService()
    service.load()

    # 1. Pre-Phase-4.2 active comparison (historical threshold 0.35 mandatory)
    old_df, old_lat, old_logs = _run_pipeline_pass(service, pilot_df, allow_kb_first=False)
    # 2. Phase 4.2 KB-first active pipeline
    new_df, new_lat, new_logs = _run_pipeline_pass(service, pilot_df, allow_kb_first=True)

    leaked_msgs = [
        pilot_df.iloc[i]["pilot_id"]
        for i in range(len(pilot_df))
        if any(str(pilot_df.iloc[i]["customer_text"]) in entry for entry in old_logs + new_logs)
    ]
    assert len(leaked_msgs) == 0, f"Raw customer messages leaked into logs: {leaked_msgs}"

    new_df.to_csv(RESULTS_CSV, index=False)

    assert service.battery_model is not None
    ml_all_preds = [str(x) for x in service.battery_model.predict(pilot_df["customer_text"].tolist())]
    all_labels = sorted(set(pilot_df["expected_sub_intent"]) | set(ml_all_preds))

    old_summary = _summarize_pass(old_df, old_lat)
    new_summary = _summarize_pass(new_df, new_lat)
    newly_auto_handled = sorted(set(new_summary["auto_handled_ids"]) - set(old_summary["auto_handled_ids"]))

    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(),
        "pilot_rows": int(len(pilot_df)),
        "overlap_with_train_test_gold": len(overlap),
        "raw_customer_text_log_leaks": len(leaked_msgs),
        "stage2_ml_all_rows_accuracy": round(float(accuracy_score(pilot_df["expected_sub_intent"], ml_all_preds)), 4),
        "stage2_ml_all_rows_macro_f1": round(
            float(f1_score(pilot_df["expected_sub_intent"], ml_all_preds, labels=all_labels, average="macro", zero_division=0)),
            4,
        ),
        "before_historical_required_active": old_summary,
        "after_kb_first_active": new_summary,
        "newly_auto_handled_ids": newly_auto_handled,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
