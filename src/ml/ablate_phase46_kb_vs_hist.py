"""Phase 4.6 Historical Context Ablation: KB-only (k=0) vs KB + 1 Historical Case (k=1)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.api.service import SupportAgentService
from src.agent.generate_response import (
    MAX_GENERATED_TOKENS,
    OLLAMA_MODEL,
    OLLAMA_URL,
    build_historical_evidence,
    build_prompt,
    build_verified_knowledge,
    sanitize_response,
)
from src.agent.grounding_validator import validate_grounding
from src.agent.response_validator import validate_response

OUT_JSON = BASE_DIR / "reports/battery_phase46_kb_ablation.json"

ABLATION_CASES = [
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


def _run_ollama(prompt: str) -> dict:
    t0 = time.perf_counter()
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": MAX_GENERATED_TOKENS},
        },
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    text = sanitize_response(data.get("response", ""))
    return {
        "text": text,
        "wall_ms": round(wall_ms, 2),
        "prompt_tokens": int(data.get("prompt_eval_count", 0) or 0),
        "eval_tokens": int(data.get("eval_count", 0) or 0),
        "prompt_eval_ms": round(data.get("prompt_eval_duration", 0) / 1e6, 2),
        "eval_ms": round(data.get("eval_duration", 0) / 1e6, 2),
    }


def main() -> None:
    models = [m["name"] for m in requests.get(OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=5).json().get("models", [])]
    svc = SupportAgentService()
    svc.load()

    # Pre-fetch identical KB & historical evidence for all 10 cases
    prepared = [
        (qid, exp_kb, qtext, svc.retrieve_knowledge(qtext, "battery_charging"), svc.retrieve(qtext))
        for qid, exp_kb, qtext in ABLATION_CASES
    ]

    results = {}
    for cfg_label, max_cases in (("kb_only_k0", 0), ("kb_plus_1_hist_k1", 1)):
        rows = []
        for qid, exp_kb, qtext, kb_hits, hist_cases in prepared:
            kb_text = build_verified_knowledge(kb_hits)
            hist_text = build_historical_evidence(hist_cases, max_cases=max_cases)
            prompt = build_prompt(
                customer_message=qtext,
                intent="battery_charging",
                knowledge_text=kb_text,
                historical_text=hist_text,
            )
            gen = _run_ollama(prompt)
            rv = validate_response(gen["text"], qtext)
            gv = validate_grounding(gen["text"], kb_hits, customer_message=qtext)
            unsupported = [u for u in gv["unsupported_sentences"] if u["category"] == "unsupported_instruction"]
            rows.append(
                {
                    "id": qid,
                    "expected_kb": exp_kb,
                    "prompt_tokens": gen["prompt_tokens"],
                    "eval_tokens": gen["eval_tokens"],
                    "wall_ms": gen["wall_ms"],
                    "response_ok": rv["safe"],
                    "grounding_ok": gv["grounded"],
                    "passed_all": bool(rv["safe"] and gv["grounded"]),
                    "has_unsupported_instruction": len(unsupported) > 0,
                    "unsupported_sentences": gv["unsupported_sentences"],
                    "response_preview": gen["text"][:300],
                }
            )
        results[cfg_label] = {
            "queries": len(rows),
            "grounding_pass_count": int(sum(1 for r in rows if r["passed_all"])),
            "grounding_acceptance_rate": round(sum(1 for r in rows if r["passed_all"]) / len(rows), 4),
            "unsupported_instruction_rate": round(sum(1 for r in rows if r["has_unsupported_instruction"]) / len(rows), 4),
            "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rows])), 1),
            "mean_eval_tokens": round(float(np.mean([r["eval_tokens"] for r in rows])), 1),
            "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in rows])), 2),
            "median_wall_ms": round(float(np.median([r["wall_ms"] for r in rows])), 2),
            "p95_wall_ms": round(float(np.percentile([r["wall_ms"] for r in rows], 95)), 2),
            "rows": rows,
        }

    summary = {
        "available_local_ollama_models": models,
        "alternative_models_present": [m for m in models if m != OLLAMA_MODEL],
        "ablation": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
