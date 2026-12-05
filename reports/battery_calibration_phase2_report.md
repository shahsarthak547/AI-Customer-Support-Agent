# Battery Intent Classifier — Phase 2 Probability Calibration Report

**Base Portable Model (Preserved Unchanged):** `models/experiments/exp3b_word_char_domain_linearsvc_portable.joblib`  
**Calibrated Model Artifact:** `models/experiments/exp3b_word_char_domain_linearsvc_calibrated.joblib`  
**Calibrated Metadata:** `models/experiments/exp3b_word_char_domain_linearsvc_calibrated_metadata.json`  
**Machine-Readable Metrics:** `reports/battery_calibration_phase2_metrics.json`  
**Reliability Plots:**
- `reports/battery_calibration_reliability_outer_cv.png`
- `reports/battery_calibration_reliability_locked_test.png`

---

## 1. Environment, Data & Calibration Configuration

- **scikit-learn Version:** `1.8.0` (`CalibratedClassifierCV` uses `estimator=` keyword)
- **Permanent Feature Module:** `src.ml.battery_features` (`BatteryTextPreprocessor`, `DomainFeatureExtractor` — zero `scratch/` dependency)
- **Dataset Verification:** `data/processed/apple/battery_combined_training_ready.csv`
  - **Training Split (`split=train`):** `342` rows (`0` overlap with locked test set or `apple_golden_200_labeled.csv`)
  - **Locked Test Split (`split=test`):** `53` rows (verbatim match to original test split; untouched until final evaluation)
- **Training Class Distribution (`n = 342`):**
  - `not_battery`: `117`, `battery_drain`: `80`, `charging_issue`: `38`, `overheating`: `31`, `battery_replacement`: `21`, `battery_health`: `20`, `low_power_mode`: `15`, `unexpected_shutdown`: `15`, `other_battery`: `5`
- **Calibration Setup:**
  - **Method:** `method="sigmoid"` (Platt scaling; chosen over isotonic due to small minority counts such as `other_battery` `n=5`)
  - **Ensemble Setting:** `ensemble=False` (fits a single base 3B pipeline on all training folds after fitting Platt sigmoid curves on stratified out-of-fold margins)
  - **Cross-Validation:** Outer `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `342` train rows; inner `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` inside each outer fold (because `other_battery` has `4` samples per outer training fold). Final model fit on all `342` rows uses `n_splits=5`.
- **Multiclass Brier Score Formula Used:**
  $$\text{Brier}_{\text{multiclass}} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} (p_{ik} - y_{ik})^2 \quad (K=9,\text{ range } [0, 2],\text{ lower is better})$$

---

## 2. Training-Only Outer 5-Fold CV Evaluation (`n = 342`)

### A. Uncalibrated 3B vs. Sigmoid-Calibrated 3B (Out-of-Fold)

| Metric | Uncalibrated 3B (OOF) | Calibrated 3B (`sigmoid`, OOF) |
|:---|---:|---:|
| **Accuracy** | `74.56%` | `73.68%` |
| **Macro F1** | `0.6450` | `0.6147` |
| **Weighted F1** | `0.7313` | `0.7185` |
| **Multiclass Log Loss** | N/A *(no probabilities)* | **`0.7987`** |
| **Multiclass Brier Score** | N/A | **`0.3764`** |
| **Top-1 ECE (10 bins)** | N/A | **`0.0686`** |
| **Mean Top-1 Confidence** | N/A | `0.6828` *(vs. `0.7368` empirical acc)* |
| **Mean Confidence (Correct vs. Incorrect)** | N/A | **`0.7181`** vs. **`0.5838`** (`+0.1343` gap) |

> [!NOTE]
> On training-only outer CV, Platt scaling slightly **reduced** classification Macro F1 (`0.6450 → 0.6147`, mainly via `low_power_mode` `0.750 → 0.581` and `unexpected_shutdown` `0.211 → 0.111`) because `argmax` over normalized per-class Platt sigmoids can shift borderline minority tie-breaks compared to raw `LinearSVC` margins. Calibration provides meaningful probability estimates—not guaranteed classification gains.

### B. Top-1 Reliability Bins (Outer CV, `n = 342`)

| Probability Bin | Count | Mean Confidence | Empirical Accuracy |
|:---|---:|---:|---:|
| `[0.2, 0.3)` | 1 | 0.2898 | 1.0000 |
| `[0.3, 0.4)` | 10 | 0.3612 | 0.3000 |
| `[0.4, 0.5)` | 31 | 0.4593 | 0.4516 |
| `[0.5, 0.6)` | 60 | 0.5440 | 0.5167 |
| `[0.6, 0.7)` | 65 | 0.6550 | 0.7538 |
| `[0.7, 0.8)` | 89 | 0.7552 | 0.8427 |
| `[0.8, 0.9)` | 82 | 0.8455 | 0.9146 |
| `[0.9, 1.0]` | 4 | 0.9051 | 1.0000 |

Confidence rises monotonically with empirical accuracy from `[0.3, 0.4)` (`30.0%`) through `[0.9, 1.0]` (`100.0%`), with mild conservative under-confidence in `[0.6, 0.9)` (e.g., `0.755` predicted vs. `84.3%` actual; `0.846` predicted vs. `91.5%` actual).

### C. Classwise Calibration Summary (Outer CV, `n = 342`)

| Class | Support | Empirical Prevalence | Mean Predicted Prob | OvR Brier Score | Binned Curve Reliable (`n >= 20`)? |
|:---|---:|---:|---:|---:|:---:|
| `not_battery` | 117 | 0.3421 | 0.3536 | 0.1211 | Yes |
| `battery_drain` | 80 | 0.2339 | 0.2332 | 0.0915 | Yes |
| `charging_issue` | 38 | 0.1111 | 0.1035 | 0.0393 | Yes |
| `overheating` | 31 | 0.0906 | 0.0853 | 0.0277 | Yes |
| `battery_replacement` | 21 | 0.0614 | 0.0610 | 0.0159 | Yes |
| `battery_health` | 20 | 0.0585 | 0.0542 | 0.0082 | Yes |
| `low_power_mode` | 15 | 0.0439 | 0.0453 | 0.0191 | **No** *(unstable: `n=15`)* |
| `unexpected_shutdown` | 15 | 0.0439 | 0.0471 | 0.0391 | **No** *(unstable: `n=15`)* |
| `other_battery` | 5 | 0.0146 | 0.0169 | 0.0146 | **No** *(unreliable: `n=5`)* |

Reliability visualization saved to `reports/battery_calibration_reliability_outer_cv.png`.

---

## 3. Final Locked 53-Row Test Evaluation *(Final Evaluation Only — Not Used for Tuning)*

### A. Overall Comparison

| Metric | Uncalibrated Portable 3B | Calibrated 3B (`sigmoid`, `ensemble=False`) |
|:---|---:|---:|
| **Accuracy** | `67.92%` (`36/53`) | **`71.70%`** (`38/53`) |
| **Macro F1** | `0.6113` | **`0.6286`** |
| **Weighted F1** | `0.6575` | **`0.6951`** |
| **Multiclass Log Loss** | N/A | **`0.8826`** |
| **Multiclass Brier Score** | N/A | **`0.4242`** |
| **Top-1 ECE (5 bins)** | N/A | **`0.0553`** |
| **Mean Top-1 Confidence** | N/A | `0.6764` *(vs. `0.7170` empirical acc)* |
| **Mean Confidence (Correct vs. Incorrect)** | N/A | **`0.7059`** vs. **`0.6016`** (`+0.1043` gap) |

### B. Per-Class Performance Comparison (`n = 53`)

| Class | Support | Uncal Precision | Uncal Recall | Uncal F1 | **Cal Precision** | **Cal Recall** | **Cal F1** | F1 Delta |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `battery_drain` | 13 | 0.583 | 0.538 | 0.560 | **0.667** | **0.615** | **0.640** | `+0.080` |
| `battery_health` | 5 | 0.833 | 1.000 | 0.909 | 0.833 | 1.000 | 0.909 | `0.000` |
| `battery_replacement` | 6 | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 | `0.000` |
| `charging_issue` | 4 | 0.500 | 0.250 | 0.333 | **1.000** | 0.250 | **0.400** | `+0.067` |
| `low_power_mode` | 4 | 0.800 | 1.000 | 0.889 | 0.750 | 0.750 | 0.750 | `-0.139` |
| `not_battery` | 11 | 0.636 | 0.636 | 0.636 | **0.643** | **0.818** | **0.720** | `+0.084` |
| `other_battery` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | `0.000` |
| `overheating` | 5 | 0.625 | 1.000 | 0.769 | **0.714** | 1.000 | **0.833** | `+0.064` |
| `unexpected_shutdown` | 4 | 0.667 | 0.500 | 0.571 | 0.667 | 0.500 | 0.571 | `0.000` |

- **Confidence bins (`n = 53`):** `[0.4, 0.6)` (`n=18`): `0.5216` conf vs. `50.0%` acc; `[0.6, 0.8)` (`n=20`): `0.7002` conf vs. `75.0%` acc; `[0.8, 1.0]` (`n=14`): `0.8612` conf vs. `92.9%` acc.
- Reliability and confidence-by-correctness plots saved to `reports/battery_calibration_reliability_locked_test.png`.

---

## 4. Fresh-Process Portability & Sanity Validation

Loaded `models/experiments/exp3b_word_char_domain_linearsvc_calibrated.joblib` in a fresh Python process from the project root with **zero `scratch/` entries in `sys.path`**:
- **Load & Class Paths:** **PASS** — `calibrated_classifiers_[0].estimator` resolves `BatteryTextPreprocessor` and `DomainFeatureExtractor` strictly from `src.ml.battery_features`.
- **Probability Invariants:** All outputs finite, within `[0, 1]`, sum to `1.0` (verified to `1e-6`), and `predict()` matches `classes_[argmax(predict_proba)]`.

### A. Representative 9-Class Prompts (Including Two Swelling/Bulging Cases)

| Test Case | Predicted Label | Top Prob | Runner-Up (Prob) | Outcome |
|:---|:---|---:|:---|:---:|
| `battery_drain` | `battery_drain` | `0.9243` | `unexpected_shutdown (0.0161)` | Match |
| `battery_health` | `battery_health` | `0.7773` | `battery_drain (0.1405)` | Match |
| `battery_replacement` | `battery_replacement` | `0.8765` | `unexpected_shutdown (0.0321)` | Match |
| `charging_issue` | `charging_issue` | `0.6664` | `not_battery (0.2360)` | Match |
| `low_power_mode` | `low_power_mode` | `0.6052` | `unexpected_shutdown (0.2395)` | Match |
| `not_battery` | `not_battery` | `0.8928` | `unexpected_shutdown (0.0408)` | Match |
| `other_battery_1` *(swelling/bulging)* | `battery_drain` | `0.4689` | `not_battery (0.3737)` | **Miss** *(recorded)* |
| `other_battery_2` *(batteries swelling)* | `battery_drain` | `0.6974` | `not_battery (0.1661)` | **Miss** *(recorded)* |
| `overheating` | `overheating` | `0.8436` | `unexpected_shutdown (0.0849)` | Match |
| `unexpected_shutdown` | `unexpected_shutdown` | `0.7902` | `not_battery (0.0837)` | Match |

### B. Edge & Malformed Inputs (`0` Exceptions)

| Case | Predicted Label | Top Prob | Runner-Up (Prob) |
|:---|:---|---:|:---|
| Empty string (`""`) | `not_battery` | `0.6897` | `battery_drain (0.1525)` |
| Whitespace (`"   \t\n  "`) | `not_battery` | `0.6897` | `battery_drain (0.1525)` |
| Long message (`"battery drains fast " * 500`) | `battery_drain` | `0.9260` | `other_battery (0.0149)` |
| HTML entities (`"&amp; &lt;script&gt;charger...&quot;not charging&quot;"`) | `charging_issue` | `0.8144` | `not_battery (0.1390)` |
| Emojis (`"🔋⚡🔥😡😭"`) | `not_battery` | `0.6897` | `battery_drain (0.1525)` |
| Ordinary message (`"My iPhone 7 battery dies quickly..."`) | `battery_drain` | `0.8293` | `overheating (0.0737)` |

---

## 5. Limitations & Phase 3 Suitability Assessment

1. **Severe Scarcity of `other_battery` (`n=5` train, `n=1` test):** Both `other_battery` swelling prompts missed (`battery_drain`), and classwise calibration for `other_battery` (`n=5`), `low_power_mode` (`n=15`), and `unexpected_shutdown` (`n=15`) is statistically unstable for per-class reliability curves.
2. **Threshold Calibration Needed Before Backend Auto-Handling:** Mean calibrated confidence on correct predictions is `~0.71` (`0.7181` OOF / `0.7059` locked test), and `14/53` test predictions exceed `0.80` (with `13/14` = `92.9%` empirical accuracy). That makes the existing `0.80` backend threshold in `src/agent/escalation.py` safe/conservative (high precision for auto-handle, high escalation rate), but threshold tuning should be validated deliberately during backend integration.
3. **Suitability for Phase 3:** **Yes — suitable for Phase 3 two-stage backend integration**, provided `battery_replacement` and safety/swelling edge cases continue escalating to human review and `charging_issue`/`other_battery` data collection continues in parallel.

