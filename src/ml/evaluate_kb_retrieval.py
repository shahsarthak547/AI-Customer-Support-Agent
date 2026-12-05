"""Evaluate baseline (3-entry) vs expanded (12-entry) battery KB retrieval performance."""

from __future__ import annotations

import datetime
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.knowledge.knowledge_search import load_knowledge, search_knowledge

EVAL_CSV = BASE_DIR / "data/pilot/battery_retrieval_eval_68.csv"
TRAIN_TEST_CSV = BASE_DIR / "data/processed/apple/battery_combined_training_ready.csv"
GOLD_CSV = BASE_DIR / "data/golden/apple_golden_200_labeled.csv"
PILOT_CSV = BASE_DIR / "data/pilot/battery_pilot_eval_72.csv"
KB_JSON = BASE_DIR / "src/knowledge/knowledge_base.json"
RESULTS_CSV = BASE_DIR / "reports/battery_kb_retrieval_eval_results.csv"
SUMMARY_JSON = BASE_DIR / "reports/battery_kb_retrieval_eval_summary.json"

# Baseline 3 entries & original Phase 3 matching behavior for objective before/after comparison
LEGACY_BASELINE_IDS = {"APPLE-BAT-001", "APPLE-BAT-002", "APPLE-BAT-003"}
LEGACY_WORD_PATTERN = re.compile(r"\b[a-z0-9]+\b", re.IGNORECASE)
LEGACY_GENERIC = {"iphone", "ipad", "battery", "app", "apps"}


def _legacy_norm(word: str) -> str:
    w = word.lower()
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2]:
            w = w[:-1]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s"):
        w = w[:-1]
    return w


def _legacy_tokenize(text: str) -> set[str]:
    return {_legacy_norm(w) for w in LEGACY_WORD_PATTERN.findall(text.lower())}


def _load_legacy_baseline_kb() -> dict:
    data = json.loads(KB_JSON.read_text(encoding="utf-8"))
    entries = [e for e in data["entries"] if e["id"] in LEGACY_BASELINE_IDS]
    docs = [
        " ".join([str(e.get("product", "")), str(e.get("topic", "")), " ".join(e.get("keywords", []))])
        for e in entries
    ]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(docs)
    return {"entries": entries, "vectorizer": vec, "matrix": mat}


def _search_legacy(query: str, kb: dict) -> list[dict]:
    qv = kb["vectorizer"].transform([query])
    sims = cosine_similarity(qv, kb["matrix"])[0]
    results = []
    q_tok = _legacy_tokenize(query)
    for idx in sims.argsort()[::-1]:
        sim = float(sims[idx])
        if sim < 0.10:
            continue
        e = kb["entries"][idx]
        best = 0.0
        for kw in e.get("keywords", []):
            mt = _legacy_tokenize(kw) - LEGACY_GENERIC
            if mt:
                best = max(best, len(q_tok & mt) / len(mt))
        if best < 0.60:
            continue
        results.append({"id": e["id"], "similarity": sim, "keyword_match": best})
        if len(results) >= 3:
            break
    return results


def _score_predictions(eval_df: pd.DataFrame, retrieved_ids_list: list[list[str]]) -> dict:
    covered_mask = eval_df["expected_kb_id"].astype(str).str.len() > 0
    covered_df = eval_df[covered_mask]
    no_kb_df = eval_df[~covered_mask]

    p1_hits = 0
    p3_num = 0.0
    r3_hits = 0
    for idx, row in covered_df.iterrows():
        exp = str(row["expected_kb_id"])
        preds = retrieved_ids_list[idx][:3]
        if preds and preds[0] == exp:
            p1_hits += 1
        if exp in preds:
            r3_hits += 1
            p3_num += 1.0 / len(preds)
        elif not preds:
            p3_num += 0.0

    # Also measure precision@3 cleanly as fraction of retrieved slots relevant across covered queries,
    # and false-positive rate on queries with no suitable KB article.
    total_slots_covered = sum(min(3, len(retrieved_ids_list[idx])) for idx in covered_df.index)
    fp_no_kb = sum(1 for idx in no_kb_df.index if len(retrieved_ids_list[idx]) > 0)
    correctly_rejected_no_kb = len(no_kb_df) - fp_no_kb

    # Standard macro Precision@1, Precision@3 (relevant retrieved / k=3 slots when queried), Recall@3
    n_cov = len(covered_df)
    precision_at_1 = p1_hits / n_cov if n_cov else 0.0
    precision_at_3_micro = (r3_hits / total_slots_covered) if total_slots_covered else 0.0
    precision_at_3_at_k = r3_hits / (3.0 * n_cov) if n_cov else 0.0
    recall_at_3 = r3_hits / n_cov if n_cov else 0.0

    return {
        "queries_total": int(len(eval_df)),
        "queries_with_expected_kb": int(n_cov),
        "queries_with_no_suitable_kb": int(len(no_kb_df)),
        "precision_at_1": round(precision_at_1, 4),
        "precision_at_3_among_returned": round(precision_at_3_micro, 4),
        "precision_at_3_at_k3": round(precision_at_3_at_k, 4),
        "recall_at_3": round(recall_at_3, 4),
        "top1_exact_hits": int(p1_hits),
        "top3_recall_hits": int(r3_hits),
        "covered_queries_with_any_hit": int(sum(1 for idx in covered_df.index if len(retrieved_ids_list[idx]) > 0)),
        "no_kb_correctly_empty": int(correctly_rejected_no_kb),
        "no_kb_false_positives": int(fp_no_kb),
    }


def main() -> None:
    eval_df = pd.read_csv(EVAL_CSV, keep_default_na=False)
    train_test_df = pd.read_csv(TRAIN_TEST_CSV, keep_default_na=False)
    gold_df = pd.read_csv(GOLD_CSV, keep_default_na=False)
    pilot_df = pd.read_csv(PILOT_CSV, keep_default_na=False)

    eval_texts = {t.strip().lower() for t in eval_df["query"]}
    existing_texts = {
        t.strip().lower()
        for t in (
            list(train_test_df["customer_text"])
            + list(gold_df["customer_text"])
            + list(pilot_df["customer_text"])
        )
    }
    overlap = eval_texts.intersection(existing_texts)
    assert len(overlap) == 0, f"Retrieval eval overlaps existing sets: {overlap}"
    assert len(eval_df) >= 60

    legacy_kb = _load_legacy_baseline_kb()
    expanded_kb = load_knowledge()

    legacy_ids_list: list[list[str]] = []
    expanded_ids_list: list[list[str]] = []
    latencies_ms: list[float] = []
    result_rows = []

    for _, row in eval_df.iterrows():
        q = str(row["query"])
        leg_res = _search_legacy(q, legacy_kb)
        legacy_ids_list.append([r["id"] for r in leg_res])

        t0 = time.perf_counter()
        exp_res = search_knowledge(q, expanded_kb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        exp_ids = [r["id"] for r in exp_res]
        expanded_ids_list.append(exp_ids)

        expected_id = str(row["expected_kb_id"]).strip()
        result_rows.append(
            {
                "eval_id": row["eval_id"],
                "sub_intent": row["sub_intent"],
                "expected_kb_id": expected_id,
                "requires_human_escalation": str(row["requires_human_escalation"]).lower() == "true",
                "baseline_top1_id": leg_res[0]["id"] if leg_res else "",
                "expanded_top1_id": exp_ids[0] if exp_ids else "",
                "expanded_top3_ids": "|".join(exp_ids),
                "expanded_top1_sim": round(exp_res[0]["similarity"], 4) if exp_res else 0.0,
                "expanded_top1_kw": round(exp_res[0]["keyword_match"], 4) if exp_res else 0.0,
                "top1_correct": (exp_ids[0] == expected_id) if expected_id and exp_ids else (expected_id == "" and not exp_ids),
                "top3_hit": (expected_id in exp_ids) if expected_id else (not exp_ids),
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    res_df = pd.DataFrame(result_rows)
    res_df.to_csv(RESULTS_CSV, index=False)

    baseline_metrics = _score_predictions(eval_df, legacy_ids_list)
    expanded_metrics = _score_predictions(eval_df, expanded_ids_list)

    # Identify previously unsupported queries now covered
    newly_covered = res_df[
        (res_df["expected_kb_id"] != "")
        & (res_df["baseline_top1_id"] != res_df["expected_kb_id"])
        & (res_df["top3_hit"])
    ]
    missed_covered = res_df[(res_df["expected_kb_id"] != "") & (~res_df["top3_hit"])]
    false_pos_no_kb = res_df[(res_df["expected_kb_id"] == "") & (res_df["expanded_top1_id"] != "")]

    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(),
        "eval_rows": int(len(eval_df)),
        "overlap_with_train_test_gold_pilot": len(overlap),
        "kb_verified_article_count": int(len(expanded_kb["entries"])),
        "baseline_3_articles": baseline_metrics,
        "expanded_12_articles": expanded_metrics,
        "newly_covered_query_count": int(len(newly_covered)),
        "newly_covered_eval_ids": newly_covered["eval_id"].tolist(),
        "missed_kb_query_count": int(len(missed_covered)),
        "missed_kb_queries": missed_covered[["eval_id", "sub_intent", "expected_kb_id", "expanded_top3_ids"]].to_dict(orient="records"),
        "false_positive_no_kb_queries": false_pos_no_kb[["eval_id", "sub_intent", "expanded_top3_ids"]].to_dict(orient="records"),
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 3),
            "median": round(float(np.median(latencies_ms)), 3),
            "p95": round(float(np.percentile(latencies_ms, 95)), 3),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
