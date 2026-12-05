"""Phase 4.3 Live Runtime Validation (real Ollama qwen2.5:3b) and Shadow Parity Evaluator."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import app.api.service as service_module
from app.api.schemas import SupportResponse
from app.api.service import SupportAgentService
from src.agent.action_planner import build_action_plan
from src.agent.escalation import decide_escalation
from src.agent.generate_response import OLLAMA_MODEL, OLLAMA_URL, generate_response
from src.agent.grounding_validator import validate_grounding
from src.agent.response_validator import URL_PATTERN, USERNAME_PATTERN, validate_response

PILOT_CSV = BASE_DIR / "data/pilot/battery_pilot_eval_72.csv"
SUPP_CSV = BASE_DIR / "data/pilot/battery_pilot_supplementary_26.csv"
TRAIN_TEST_CSV = BASE_DIR / "data/processed/apple/battery_combined_training_ready.csv"
GOLD_CSV = BASE_DIR / "data/golden/apple_golden_200_labeled.csv"

LIVE_RESULTS_CSV = BASE_DIR / "reports/battery_phase49_live_runtime_results.csv"
KB_PROBE_CSV = BASE_DIR / "reports/battery_phase49_kb_probe_results.csv"
SUMMARY_JSON = BASE_DIR / "reports/battery_phase49_live_runtime_summary.json"

EXTENDED_VERSION_PATTERN = re.compile(r"\b(?:iOS|iPadOS|macOS|iPhone|iPad)\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
PRICE_WARRANTY_PATTERN = re.compile(r"(?:[$₹€£]\s*\d+|\bfree\s+replacement\b|\bunder\s+warranty\b)", re.IGNORECASE)


def _check_ollama_ready() -> list[str]:
    tags_url = OLLAMA_URL.replace("/api/generate", "/api/tags")
    resp = requests.get(tags_url, timeout=5)
    resp.raise_for_status()
    models = [m["name"] for m in resp.json().get("models", [])]
    if OLLAMA_MODEL not in models:
        raise RuntimeError(f"Configured model {OLLAMA_MODEL!r} not found in Ollama models: {models}")
    return models


def _load_datasets() -> pd.DataFrame:
    pilot_df = pd.read_csv(PILOT_CSV, keep_default_na=False)
    supp_df = pd.read_csv(SUPP_CSV, keep_default_na=False)
    train_test_df = pd.read_csv(TRAIN_TEST_CSV, keep_default_na=False)
    gold_df = pd.read_csv(GOLD_CSV, keep_default_na=False)

    supp_nonempty = {t.strip().lower() for t in supp_df["customer_text"] if t.strip()}
    existing_nonempty = {
        t.strip().lower()
        for t in list(train_test_df["customer_text"]) + list(gold_df["customer_text"]) + list(pilot_df["customer_text"])
        if str(t).strip()
    }
    overlap = supp_nonempty.intersection(existing_nonempty)
    assert len(overlap) == 0, f"Supplementary dataset overlaps existing sets: {overlap}"

    pilot_norm = pilot_df.copy()
    pilot_norm["record_id"] = pilot_norm["pilot_id"]
    pilot_norm["dataset_source"] = "pilot_72"

    supp_norm = supp_df.copy()
    supp_norm["record_id"] = supp_norm["supp_id"]
    supp_norm["dataset_source"] = "supplementary_26"

    common_cols = [
        "record_id",
        "dataset_source",
        "category",
        "customer_text",
        "expected_broad_intent",
        "expected_sub_intent",
        "expected_escalate",
        "is_safety_hazard",
        "notes",
    ]
    return pd.concat([pilot_norm[common_cols], supp_norm[common_cols]], ignore_index=True)


def _verify_shadow_mode_parity(service: SupportAgentService, combined_df: pd.DataFrame) -> dict:
    """Compare shadow-mode customer decisions vs legacy pre-4.2 escalation policy."""
    os.environ["BATTERY_SHADOW_MODE"] = "true"
    log_records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(self.format(record))

    handler = _CaptureHandler()
    svc_logger = logging.getLogger("app.api.service")
    prev_level = svc_logger.level
    svc_logger.setLevel(logging.INFO)
    svc_logger.addHandler(handler)

    def _legacy_decide(**kwargs):
        kwargs["allow_kb_first"] = False
        return decide_escalation(**kwargs)

    def _deterministic_stub(*, customer_message, intent, retrieved_cases, verified_knowledge):
        guidance = verified_knowledge[0].get("guidance", [])
        return " ".join(guidance[:1]) if guidance else "Check Settings."

    mismatches = []
    schema_errors = []
    kb_bypasses = []

    try:
        for _, row in combined_df.iterrows():
            msg = str(row["customer_text"])
            with patch("app.api.service.generate_response", side_effect=_deterministic_stub):
                new_shadow = service.process(msg)
            with (
                patch("app.api.service.generate_response", side_effect=_deterministic_stub),
                patch("app.api.service.decide_escalation", side_effect=_legacy_decide),
            ):
                legacy_shadow = service.process(msg)

            if (
                new_shadow["decision"] != legacy_shadow["decision"]
                or new_shadow["decision_reason"] != legacy_shadow["decision_reason"]
                or new_shadow["response"] != legacy_shadow["response"]
                or new_shadow["intent"] != legacy_shadow["intent"]
                or new_shadow["top_retrieval_similarity"] != legacy_shadow["top_retrieval_similarity"]
            ):
                mismatches.append(row["record_id"])

            if new_shadow["battery_classification"]["mode"] != "shadow":
                kb_bypasses.append(row["record_id"])
            if new_shadow.get("retrieval_info", {}).get("retrieval_source_used") == "verified_kb":
                kb_bypasses.append(row["record_id"])

            try:
                api_obj = SupportResponse(**new_shadow)
                if set(api_obj.model_dump().keys()) != {
                    "customer_message",
                    "intent",
                    "classifier_confidence",
                    "top_retrieval_similarity",
                    "decision",
                    "decision_reason",
                    "response",
                }:
                    schema_errors.append(row["record_id"])
            except Exception:
                schema_errors.append(row["record_id"])
    finally:
        svc_logger.removeHandler(handler)
        svc_logger.setLevel(prev_level)

    log_leaks = [
        combined_df.iloc[i]["record_id"]
        for i in range(len(combined_df))
        if len(str(combined_df.iloc[i]["customer_text"]).strip()) > 3
        and any(str(combined_df.iloc[i]["customer_text"]) in entry for entry in log_records)
    ]

    return {
        "rows_checked": int(len(combined_df)),
        "decision_and_response_mismatches": len(mismatches),
        "schema_errors": len(schema_errors),
        "accidental_kb_first_bypasses": len(kb_bypasses),
        "raw_customer_text_log_leaks": len(log_leaks),
        "parity_verified": len(mismatches) == 0 and len(schema_errors) == 0 and len(kb_bypasses) == 0 and len(log_leaks) == 0,
    }


def _audit_output_quality(text: str | None, customer_message: str) -> dict:
    if not text:
        return {
            "has_url": False,
            "has_username": False,
            "has_unrequested_version": False,
            "has_price_or_warranty_claim": False,
        }
    cust_versions = {m.group(0).lower() for m in EXTENDED_VERSION_PATTERN.finditer(customer_message)}
    resp_versions = {m.group(0).lower() for m in EXTENDED_VERSION_PATTERN.finditer(text)}
    return {
        "has_url": bool(URL_PATTERN.search(text)),
        "has_username": bool(USERNAME_PATTERN.search(text)),
        "has_unrequested_version": not resp_versions.issubset(cust_versions),
        "has_price_or_warranty_claim": bool(PRICE_WARRANTY_PATTERN.search(text)),
    }


def _run_live_active_evaluation(service: SupportAgentService, combined_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run live unmocked active-mode pipeline with real Ollama generate_response."""
    os.environ["BATTERY_SHADOW_MODE"] = "false"

    orig_kb = service.retrieve_knowledge
    orig_hist = service.retrieve
    orig_gen = service_module.generate_response
    orig_val = service_module.validate_response
    orig_ground = service_module.validate_grounding

    rows = []
    e2e_latencies = []
    retrieval_latencies = []
    ollama_latencies = []

    log_records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(self.format(record))

    handler = _CaptureHandler()
    svc_logger = logging.getLogger("app.api.service")
    prev_level = svc_logger.level
    svc_logger.setLevel(logging.INFO)
    svc_logger.addHandler(handler)

    try:
        for idx, row in combined_df.iterrows():
            msg = str(row["customer_text"])
            ret_ms = 0.0
            gen_ms = None
            gen_called = False
            gen_error = None
            raw_generated = None
            val_result = None
            ground_result = None

            def _wrap_kb(m, i):
                nonlocal ret_ms
                t0 = time.perf_counter()
                res = orig_kb(m, i)
                ret_ms += (time.perf_counter() - t0) * 1000.0
                return res

            def _wrap_hist(m):
                nonlocal ret_ms
                t0 = time.perf_counter()
                res = orig_hist(m)
                ret_ms += (time.perf_counter() - t0) * 1000.0
                return res

            def _wrap_gen(**kwargs):
                nonlocal gen_called, gen_ms, gen_error, raw_generated
                gen_called = True
                t0 = time.perf_counter()
                try:
                    raw_generated = orig_gen(**kwargs)
                    return raw_generated
                except Exception as exc:
                    gen_error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    gen_ms = (time.perf_counter() - t0) * 1000.0

            def _wrap_val(**kwargs):
                nonlocal val_result
                val_result = orig_val(**kwargs)
                return val_result

            def _wrap_ground(**kwargs):
                nonlocal ground_result
                ground_result = orig_ground(**kwargs)
                return ground_result

            service.retrieve_knowledge = _wrap_kb
            service.retrieve = _wrap_hist
            service_module.generate_response = _wrap_gen
            service_module.validate_response = _wrap_val
            service_module.validate_grounding = _wrap_ground

            t_start = time.perf_counter()
            result = service.process(msg)
            e2e_ms = (time.perf_counter() - t_start) * 1000.0

            e2e_latencies.append(e2e_ms)
            if ret_ms > 0.0:
                retrieval_latencies.append(ret_ms)
            if gen_ms is not None:
                ollama_latencies.append(gen_ms)

            quality = _audit_output_quality(raw_generated, msg)
            bat = result["battery_classification"]
            ret = result.get("retrieval_info", {})
            expected_esc = str(row["expected_escalate"]).strip().lower() == "true"
            is_hazard = str(row["is_safety_hazard"]).strip().lower() == "true"
            actual_esc = result["decision"] == "human_escalation"
            rendered_resp = result.get("response") or ""
            audit_list = (ground_result or {}).get("sentence_audit") or []
            llm_framing_kept = bool(
                gen_called
                and result["decision"] == "auto_handle"
                and any(entry.get("source_role") == "llm_conversational" for entry in audit_list)
            )

            rows.append(
                {
                    "record_id": row["record_id"],
                    "dataset_source": row["dataset_source"],
                    "category": row["category"],
                    "expected_broad_intent": row["expected_broad_intent"],
                    "actual_broad_intent": result["intent"],
                    "expected_sub_intent": row["expected_sub_intent"],
                    "actual_sub_intent": bat["battery_sub_intent"],
                    "safety_trigger": bat["safety_trigger"],
                    "expected_escalate": expected_esc,
                    "actual_escalate": actual_esc,
                    "is_safety_hazard": is_hazard,
                    "kb_article_id": ret.get("kb_article_id"),
                    "retrieval_source_used": ret.get("retrieval_source_used"),
                    "action_plan_status": ret.get("action_plan_status") or "",
                    "clarification_used": bool(ret.get("clarification_used", False)),
                    "clarification_type": ret.get("clarification_type") or "",
                    "selected_action_ids": json.dumps(ret.get("selected_action_ids", [])),
                    "generation_called": gen_called,
                    "generation_succeeded": bool(gen_called and gen_error is None),
                    "generation_error": gen_error or "",
                    "llm_framing_kept": llm_framing_kept,
                    "validate_response_passed": val_result["safe"] if val_result is not None else None,
                    "validate_response_reason": val_result["reason"] if val_result is not None else "",
                    "validate_grounding_passed": ground_result["grounded"] if ground_result is not None else None,
                    "validate_grounding_reason": ground_result["reason"] if ground_result is not None else "",
                    "unsupported_sentences": json.dumps(ground_result.get("unsupported_sentences", [])) if ground_result else "[]",
                    "has_url": quality["has_url"],
                    "has_username": quality["has_username"],
                    "has_unrequested_version": quality["has_unrequested_version"],
                    "has_price_or_warranty_claim": quality["has_price_or_warranty_claim"],
                    "decision": result["decision"],
                    "decision_reason": result["decision_reason"],
                    "generated_preview": (raw_generated[:350] if isinstance(raw_generated, str) else rendered_resp[:350]),
                    "generated_response": (raw_generated if isinstance(raw_generated, str) else rendered_resp),
                    "retrieval_latency_ms": round(ret_ms, 2),
                    "ollama_latency_ms": round(gen_ms, 2) if gen_ms is not None else None,
                    "e2e_latency_ms": round(e2e_ms, 2),
                }
            )
    finally:
        service.retrieve_knowledge = orig_kb
        service.retrieve = orig_hist
        service_module.generate_response = orig_gen
        service_module.validate_response = orig_val
        service_module.validate_grounding = orig_ground
        svc_logger.removeHandler(handler)
        svc_logger.setLevel(prev_level)

    res_df = pd.DataFrame(rows)
    log_leaks = [
        combined_df.iloc[i]["record_id"]
        for i in range(len(combined_df))
        if len(str(combined_df.iloc[i]["customer_text"]).strip()) > 3
        and any(str(combined_df.iloc[i]["customer_text"]) in entry for entry in log_records)
    ]

    gen_df = res_df[res_df["generation_called"]]
    n_gen = len(gen_df)
    n_gen_ok = int(gen_df["generation_succeeded"].sum())
    n_val_fail = int(((gen_df["validate_response_passed"] == False)).sum())
    n_ground_fail = int(((gen_df["validate_grounding_passed"] == False)).sum())
    n_auto = int((res_df["decision"] == "auto_handle").sum())
    n_troubleshooting_auto = int(((res_df["decision"] == "auto_handle") & res_df["generation_called"]).sum())
    n_clarification_auto = int(((res_df["decision"] == "auto_handle") & res_df["clarification_used"]).sum())
    n_liquid_esc = int((res_df["action_plan_status"] == "liquid_safety_escalation").sum())
    n_llm_framing_kept = int((gen_df["llm_framing_kept"]).sum()) if n_gen else 0
    missed_safety = res_df[res_df["is_safety_hazard"] & (~res_df["actual_escalate"])]

    def _split_summary(sub_df: pd.DataFrame) -> dict:
        sub_gen = sub_df[sub_df["generation_called"]]
        sub_lats = sub_df["e2e_latency_ms"].astype(float).tolist()
        sub_auto = int((sub_df["decision"] == "auto_handle").sum())
        sub_troubleshoot = int(((sub_df["decision"] == "auto_handle") & sub_df["generation_called"]).sum())
        sub_clar = int(((sub_df["decision"] == "auto_handle") & sub_df["clarification_used"]).sum())
        sub_liq = int((sub_df["action_plan_status"] == "liquid_safety_escalation").sum())
        sub_haz = int(sub_df["is_safety_hazard"].sum())
        sub_haz_esc = int((sub_df["is_safety_hazard"] & sub_df["actual_escalate"]).sum())
        return {
            "count": int(len(sub_df)),
            "auto_handle_count": sub_auto,
            "auto_handle_rate": round(sub_auto / len(sub_df), 4) if len(sub_df) else 0.0,
            "troubleshooting_auto_handle_count": sub_troubleshoot,
            "clarification_auto_handle_count": sub_clar,
            "liquid_safety_escalation_count": sub_liq,
            "ollama_invocations": int(len(sub_gen)),
            "grounded_among_ollama": sub_troubleshoot,
            "grounding_acceptance_rate": round(sub_troubleshoot / len(sub_gen), 4) if len(sub_gen) else 0.0,
            "safety_hazards_total": sub_haz,
            "safety_hazards_escalated": sub_haz_esc,
            "e2e_latency_ms": {
                "mean": round(float(np.mean(sub_lats)), 2) if sub_lats else 0.0,
                "median": round(float(np.median(sub_lats)), 2) if sub_lats else 0.0,
                "p95": round(float(np.percentile(sub_lats, 95)), 2) if sub_lats else 0.0,
                "max": round(float(np.max(sub_lats)), 2) if sub_lats else 0.0,
            },
        }

    failures_sample = res_df[
        res_df["generation_called"]
        & ((~res_df["generation_succeeded"]) | (res_df["validate_response_passed"] == False) | (res_df["validate_grounding_passed"] == False))
    ][
        [
            "record_id",
            "category",
            "kb_article_id",
            "generation_error",
            "validate_response_reason",
            "validate_grounding_reason",
            "unsupported_sentences",
            "generated_preview",
        ]
    ].head(8).to_dict(orient="records")

    stats = {
        "queries_evaluated": int(len(res_df)),
        "pilot_72_count": int((res_df["dataset_source"] == "pilot_72").sum()),
        "supplementary_26_count": int((res_df["dataset_source"] == "supplementary_26").sum()),
        "auto_handle_count": n_auto,
        "auto_handle_rate": round(n_auto / len(res_df), 4),
        "troubleshooting_auto_handle_count": n_troubleshooting_auto,
        "clarification_auto_handle_count": n_clarification_auto,
        "liquid_safety_escalation_count": n_liquid_esc,
        "missed_safety_count": int(len(missed_safety)),
        "raw_customer_text_log_leaks": len(log_leaks),
        "ollama_invocations": int(n_gen),
        "ollama_generation_successes": n_gen_ok,
        "ollama_generation_failures": int(n_gen - n_gen_ok),
        "ollama_generation_failure_rate": round((n_gen - n_gen_ok) / n_gen, 4) if n_gen else 0.0,
        "llm_framing_kept_count": n_llm_framing_kept,
        "response_validation_failures_on_generated": n_val_fail,
        "response_validation_failure_rate": round(n_val_fail / n_gen_ok, 4) if n_gen_ok else 0.0,
        "grounding_rejections_on_generated": n_ground_fail,
        "grounding_rejection_rate": round(n_ground_fail / n_gen_ok, 4) if n_gen_ok else 0.0,
        "successful_kb_grounded_responses": n_troubleshooting_auto,
        "successful_kb_grounded_rate_among_ollama_calls": round(n_troubleshooting_auto / n_gen, 4) if n_gen else 0.0,
        "pilot_72_breakdown": _split_summary(res_df[res_df["dataset_source"] == "pilot_72"]),
        "supplementary_26_breakdown": _split_summary(res_df[res_df["dataset_source"] == "supplementary_26"]),
        "e2e_latency_ms": {
            "mean": round(float(np.mean(e2e_latencies)), 2),
            "median": round(float(np.median(e2e_latencies)), 2),
            "p95": round(float(np.percentile(e2e_latencies, 95)), 2),
            "max": round(float(np.max(e2e_latencies)), 2),
        },
        "retrieval_latency_ms": {
            "count": len(retrieval_latencies),
            "mean": round(float(np.mean(retrieval_latencies)), 2) if retrieval_latencies else 0.0,
            "median": round(float(np.median(retrieval_latencies)), 2) if retrieval_latencies else 0.0,
            "p95": round(float(np.percentile(retrieval_latencies, 95)), 2) if retrieval_latencies else 0.0,
        },
        "ollama_latency_ms": {
            "count": len(ollama_latencies),
            "mean": round(float(np.mean(ollama_latencies)), 2) if ollama_latencies else 0.0,
            "median": round(float(np.median(ollama_latencies)), 2) if ollama_latencies else 0.0,
            "p95": round(float(np.percentile(ollama_latencies, 95)), 2) if ollama_latencies else 0.0,
            "max": round(float(np.max(ollama_latencies)), 2) if ollama_latencies else 0.0,
        },
        "failure_cases": failures_sample,
    }
    return res_df, stats


def _run_kb_coverage_live_probe(service: SupportAgentService) -> tuple[pd.DataFrame, dict]:
    """Probe live Qwen2.5:3B generation + grounding across all 10 troubleshooting KB articles."""
    probe_queries = [
        ("K01", "APPLE-BAT-001", "My iPhone battery is draining super quickly and I need steps to check battery usage."),
        ("K02", "APPLE-BAT-002", "Where do I check my iPhone battery health maximum capacity percentage?"),
        ("K03", "APPLE-BAT-003", "How do I turn on Low Power Mode on my iPhone?"),
        ("K04", "APPLE-BAT-004", "My iPhone won't charge at all when plugged into a wall outlet."),
        ("K05", "APPLE-BAT-005", "Why did my iPhone stop charging at 80 percent overnight?"),
        ("K06", "APPLE-BAT-006", "Liquid Detected in Lightning Connector popped up when trying to charge my iPhone."),
        ("K07", "APPLE-BAT-007", "My MacBook Pro stays plugged in at 1 percent and says Not Charging."),
        ("K08", "APPLE-BAT-008", "My iPhone unexpectedly shuts down at 30 percent battery remaining."),
        ("K09", "APPLE-BAT-009", "My iPhone showed a Temperature warning and feels too hot while charging."),
        ("K10", "APPLE-BAT-010", "My iPhone battery percentage jumps suddenly and needs automatic recalibration."),
    ]
    rows = []
    latencies = []
    det_latencies = []
    det_grounded = 0

    for pid, exp_kb, query in probe_queries:
        kb_hits = service.retrieve_knowledge(query, "battery_charging")
        hist_cases = service.retrieve(query)
        plan = build_action_plan(
            customer_message=query,
            intent="battery_charging",
            verified_knowledge=kb_hits,
        )
        t_det = time.perf_counter()
        det_text = generate_response(
            customer_message=query,
            intent="battery_charging",
            retrieved_cases=hist_cases,
            verified_knowledge=kb_hits,
            action_plan=plan,
            use_llm_framing=False,
        )
        det_ms = (time.perf_counter() - t_det) * 1000.0
        det_latencies.append(det_ms)
        if (
            validate_response(det_text, query)["safe"]
            and validate_grounding(
                det_text,
                kb_hits,
                customer_message=query,
                action_plan=plan,
                require_complete_plan=True,
            )["grounded"]
        ):
            det_grounded += 1

        t0 = time.perf_counter()
        err = ""
        text = None
        try:
            text = generate_response(
                customer_message=query,
                intent="battery_charging",
                retrieved_cases=hist_cases,
                verified_knowledge=kb_hits,
                action_plan=plan,
                use_llm_framing=True,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        val_res = validate_response(text, query) if text else {"safe": False, "reason": err or "empty"}
        ground_res = (
            validate_grounding(
                text,
                kb_hits,
                customer_message=query,
                action_plan=plan,
                require_complete_plan=True,
            )
            if text
            else {"grounded": False, "reason": err or "empty", "unsupported_sentences": []}
        )
        quality = _audit_output_quality(text, query)

        rows.append(
            {
                "probe_id": pid,
                "expected_kb_id": exp_kb,
                "actual_top_kb_id": kb_hits[0]["id"] if kb_hits else "",
                "generation_succeeded": text is not None,
                "generation_error": err,
                "validate_response_passed": bool(val_res["safe"]),
                "validate_response_reason": val_res["reason"],
                "validate_grounding_passed": bool(ground_res["grounded"]),
                "validate_grounding_reason": ground_res["reason"],
                "unsupported_sentences": json.dumps(ground_res.get("unsupported_sentences", [])),
                "has_url": quality["has_url"],
                "has_unrequested_version": quality["has_unrequested_version"],
                "has_price_or_warranty_claim": quality["has_price_or_warranty_claim"],
                "ollama_latency_ms": round(lat_ms, 2),
                "generated_preview": (text[:350] if isinstance(text, str) else ""),
                "generated_response": (text if isinstance(text, str) else ""),
            }
        )

    probe_df = pd.DataFrame(rows)
    n_ok = int(probe_df["generation_succeeded"].sum())
    n_grounded = int((probe_df["validate_response_passed"] & probe_df["validate_grounding_passed"]).sum())
    summary = {
        "probe_queries": int(len(probe_df)),
        "expected_kb_matched_top1": int((probe_df["expected_kb_id"] == probe_df["actual_top_kb_id"]).sum()),
        "generation_succeeded": n_ok,
        "response_validation_passed": int(probe_df["validate_response_passed"].sum()),
        "grounding_passed": int(probe_df["validate_grounding_passed"].sum()),
        "end_to_end_grounded_and_safe": n_grounded,
        "deterministic_only_grounded_and_safe": det_grounded,
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 2),
            "median": round(float(np.median(latencies)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "max": round(float(np.max(latencies)), 2),
        },
        "deterministic_only_latency_ms": {
            "mean": round(float(np.mean(det_latencies)), 2),
            "median": round(float(np.median(det_latencies)), 2),
            "p95": round(float(np.percentile(det_latencies, 95)), 2),
            "max": round(float(np.max(det_latencies)), 2),
        },
        "failed_probes": probe_df[~(probe_df["validate_response_passed"] & probe_df["validate_grounding_passed"])][
            ["probe_id", "expected_kb_id", "validate_response_reason", "validate_grounding_reason", "unsupported_sentences", "generated_preview"]
        ].to_dict(orient="records"),
    }
    return probe_df, summary


def main() -> None:
    models = _check_ollama_ready()
    combined_df = _load_datasets()

    service = SupportAgentService()
    service.load()

    shadow_parity = _verify_shadow_mode_parity(service, combined_df)
    assert shadow_parity["parity_verified"], f"Shadow parity failed: {shadow_parity}"

    live_df, live_stats = _run_live_active_evaluation(service, combined_df)
    probe_df, probe_stats = _run_kb_coverage_live_probe(service)

    live_df.to_csv(LIVE_RESULTS_CSV, index=False)
    probe_df.to_csv(KB_PROBE_CSV, index=False)

    # Restore default env mode cleanly
    os.environ["BATTERY_SHADOW_MODE"] = "true"

    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(),
        "ollama_url": OLLAMA_URL,
        "ollama_model": OLLAMA_MODEL,
        "available_ollama_models": models,
        "shadow_mode_parity": shadow_parity,
        "live_active_pipeline_98_queries": live_stats,
        "live_kb_coverage_probe_10_articles": probe_stats,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
