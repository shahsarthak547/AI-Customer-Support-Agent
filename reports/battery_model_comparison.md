# Battery Intent Classifier — Model Comparison Report (v1 vs. v2)

**Locked Test Set:** 53 examples (identical split to original evaluation; 0 examples from expansion or golden sets)
**Training Data:** 342 eligible completed examples (`210` original train excluding 2 golden overlaps + `132` completed expansion v2 records; `41` flagged records excluded)
**Model Selection Rule:** Strictly selected via 5-fold stratified cross-validation (`f1_macro`) on the 342-row training set only—no test-set hyperparameter tuning.

---

## 1. Overall Test-Set Performance (n = 53 Locked Test Set)

| Model | Train Rows | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 |
|:---|---:|---:|---:|---:|---:|
| Existing Baseline (`battery_intent_classifier.joblib`, 212 train) | 212 | N/A | 56.60% | 0.4985 | 0.5372 |
| Existing Tuned SVC (`tuned_tfidf_linear_svc.joblib`, 212 train) | 212 | N/A | 62.26% | 0.5354 | 0.5932 |
| Retrained Tuned SVC (exact config, 342 train) | 342 | 0.4784 | 64.15% | 0.5485 | 0.6042 |
| CV-Tuned LinearSVC (342 train) | 342 | 0.5780 | 56.60% | 0.5211 | 0.5375 |
| **Selected v2: CV-Tuned Balanced LogReg** (342 train) | 342 | 0.5789 | 64.15% | 0.5793 | 0.6251 |

**Key Overall Gains (Selected v2 vs. Previous Best):**
- **vs. Existing Tuned TF-IDF + LinearSVC (212 train):** Accuracy **+1.89 pp** (`62.26%` → `64.15%`), Macro F1 **+0.0439** (`0.5354` → `0.5793`), Weighted F1 **+0.0319** (`0.5932` → `0.6251`).
- **vs. Existing Baseline LinearSVC (212 train):** Accuracy **+7.55 pp** (`56.60%` → `64.15%`), Macro F1 **+0.0808** (`0.4985` → `0.5793`), Weighted F1 **+0.0879** (`0.5372` → `0.6251`).
- **Note on Retrained Tuned LinearSVC (exact `min_df=1, ngram=(1,2), C=1.0` config on 342 rows):** Also improved over the 212-row model (Accuracy `64.15%`, Macro F1 `0.5485`, Weighted F1 `0.6042`), confirming the benefit of the expanded training data independently of algorithm choice, while CV-tuned Balanced Logistic Regression (`C=2.0, min_df=2, ngram=(1,2)`) achieved both the highest training CV Macro F1 (`0.5789`) and highest locked test Macro F1 (`0.5793`).

---

## 2. Per-Class Performance Comparison (Test Set, n = 53)

### A. Focus Minority & Boundary Classes (`charging_issue`, `unexpected_shutdown`, `other_battery`, `not_battery`)

| Class (Support) | Model | Precision | Recall | F1-Score |
|:---|:---|---:|---:|---:|
| `charging_issue` (4) | Old Baseline (212) | 0.000 | 0.000 | 0.000 |
| `charging_issue` (4) | Old Tuned SVC (212) | 0.000 | 0.000 | 0.000 |
| `charging_issue` (4) | Retrained Tuned SVC (342) | 0.000 | 0.000 | 0.000 |
| `charging_issue` (4) | v2 Balanced LogReg (342) | 1.000 | 0.250 | 0.400 |
| `unexpected_shutdown` (4) | Old Baseline (212) | 0.500 | 0.250 | 0.333 |
| `unexpected_shutdown` (4) | Old Tuned SVC (212) | 0.333 | 0.250 | 0.286 |
| `unexpected_shutdown` (4) | Retrained Tuned SVC (342) | 1.000 | 0.250 | 0.400 |
| `unexpected_shutdown` (4) | v2 Balanced LogReg (342) | 0.250 | 0.250 | 0.250 |
| `other_battery` (1) | Old Baseline (212) | 0.000 | 0.000 | 0.000 |
| `other_battery` (1) | Old Tuned SVC (212) | 0.000 | 0.000 | 0.000 |
| `other_battery` (1) | Retrained Tuned SVC (342) | 0.000 | 0.000 | 0.000 |
| `other_battery` (1) | v2 Balanced LogReg (342) | 0.000 | 0.000 | 0.000 |
| `not_battery` (11) | Old Baseline (212) | 0.400 | 0.364 | 0.381 |
| `not_battery` (11) | Old Tuned SVC (212) | 0.600 | 0.545 | 0.571 |
| `not_battery` (11) | Retrained Tuned SVC (342) | 0.467 | 0.636 | 0.538 |
| `not_battery` (11) | v2 Balanced LogReg (342) | 0.500 | 0.545 | 0.522 |

### B. Full Nine-Class Breakdown — Selected v2 vs. Old Tuned SVC & Old Baseline

| Class | Support | Old Baseline F1 | Old Tuned SVC F1 | Retrained Tuned SVC F1 | **v2 Precision** | **v2 Recall** | **v2 F1** |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `battery_drain` | 13 | 0.538 | 0.545 | 0.600 | 0.571 | 0.615 | **0.593** |
| `battery_health` | 5 | 0.909 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| `battery_replacement` | 6 | 0.667 | 0.727 | 0.600 | 0.800 | 0.667 | **0.727** |
| `charging_issue` | 4 | 0.000 | 0.000 | 0.000 | 1.000 | 0.250 | **0.400** |
| `low_power_mode` | 4 | 0.889 | 0.889 | 0.889 | 0.800 | 1.000 | **0.889** |
| `not_battery` | 11 | 0.381 | 0.571 | 0.538 | 0.500 | 0.545 | **0.522** |
| `other_battery` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** |
| `overheating` | 5 | 0.769 | 0.800 | 0.909 | 0.714 | 1.000 | **0.833** |
| `unexpected_shutdown` | 4 | 0.333 | 0.286 | 0.400 | 0.250 | 0.250 | **0.250** |

---

## 3. Selected v2 Model Confusion Matrix (`n = 53`)

Rows = True Label, Columns = Predicted Label (order: `battery_drain`, `battery_health`, `battery_replacement`, `charging_issue`, `low_power_mode`, `not_battery`, `other_battery`, `overheating`, `unexpected_shutdown`):

| True \ Pred | battery_dr | battery_he | battery_re | charging_i | low_power_ | not_batter | other_batt | overheatin | unexpected |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `battery_drain` | 8 | 0 | 1 | 0 | 0 | 2 | 0 | 2 | 0 |
| `battery_health` | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `battery_replacement` | 1 | 0 | 4 | 0 | 1 | 0 | 0 | 0 | 0 |
| `charging_issue` | 0 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 1 |
| `low_power_mode` | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| `not_battery` | 3 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 2 |
| `other_battery` | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| `overheating` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| `unexpected_shutdown` | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |

Visual plot saved at `reports/battery_intent_confusion_matrix_v2.png`.

---

## 4. Honest Assessment & Limitations

1. **`charging_issue` improved from 0.000 to 0.400 F1 (P=1.000, R=0.250):** The expansion batch added 20 completed `charging_issue` training examples (18 -> 38 train rows), allowing v2 to make its first true-positive `charging_issue` prediction on the locked test set, though 3 of 4 test cases are still confused with `not_battery` (2) and `unexpected_shutdown` (1).
2. **`battery_drain` and `overheating` improved:** `battery_drain` F1 rose from `0.545` (Old Tuned SVC) to `0.593`, and `overheating` F1 rose from `0.800` to `0.833` (100% recall).
3. **`unexpected_shutdown` (support=4) and `other_battery` (support=1) remain constrained by small sample sizes:** Because all 14 new `unexpected_shutdown` expansion examples and 2 of 3 `other_battery` expansion examples were `flagged` for human verification (and thus properly excluded from training), neither class received net new training rows yet (`unexpected_shutdown` stays at 15 train rows, `other_battery` stays at 5 train rows). Resolving the `41` flagged examples in `data/processed/apple/battery_flagged_for_review.csv` is the highest-leverage next step for those two classes.
4. **`not_battery` precision vs. recall:** Adding 74 completed `not_battery` examples (`43 -> 117` train rows) kept recall at `0.545` (6/11) with F1 `0.522` vs. `0.571` in Old Tuned SVC (primarily due to boundary overlap with `battery_drain` and `unexpected_shutdown` on small test support=11).
5. **Production Isolation:** `models/battery_intent_classifier_v2.joblib` is saved separately and has **not** replaced `models/battery_intent_classifier.joblib` or been integrated into the backend.
