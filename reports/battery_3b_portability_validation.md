# Battery Classifier 3B — Portability Remediation & Validation Report

**Portable Artifact:** `models/experiments/exp3b_word_char_domain_linearsvc_portable.joblib`  
**Permanent Feature Module:** `src/ml/battery_features.py`  
**Machine-Readable Report:** `reports/battery_3b_portability_validation.json`  
**Original Backup Artifact (Preserved Unchanged):** `models/experiments/exp3b_word_char_domain_linearsvc.joblib`  
**Portability Verdict:** **PASS — PORTABLE ARTIFACT READY FOR CALIBRATION / INTEGRATION PHASE**

---

## 1. Original Deployment Blocker

The original experimental 3B artifact (`models/experiments/exp3b_word_char_domain_linearsvc.joblib`) failed to deserialize in a clean Python/backend process (`ModuleNotFoundError: No module named 'battery_text_features'`) because its custom scikit-learn transformers (`BatteryTextPreprocessor` and `DomainFeatureExtractor`) were imported from `scratch/battery_text_features.py` during training.

---

## 2. Changes Made

1. **Created `src/ml/battery_features.py`:**
   - Moved the exact implementations of `BatteryTextPreprocessor` and `DomainFeatureExtractor` (preserving `NEGATION_SAFE_STOPWORDS`, `LIGHT_NORM_RULES`, `PHRASE_BINDINGS`, and all `15` domain features) into the permanent `src.ml` package (`src/__init__.py` and `src/ml/__init__.py` already present).
   - Zero runtime dependencies on `scratch/`.
   - Preserved `scratch/battery_text_features.py` unchanged.
2. **Created `models/experiments/exp3b_word_char_domain_linearsvc_portable.joblib`:**
   - Rebuilt and fit the exact 3B pipeline configuration (`word_pipe` + `char_pipe` + `domain(scale=0.5)` → `LinearSVC(C=0.5, class_weight="balanced", max_iter=4000, random_state=42)`) on the exact `342`-row training split (`split=train`) of `data/processed/apple/battery_combined_training_ready.csv`.
   - Zero hyperparameter searches, zero test-set fitting/tuning, and zero modifications to the original 3B artifact, v2 model, broad Apple classifier, golden set, or backend code.
   - **Equivalence Check vs. Original 3B Artifact:**
     - Max `coef_` difference: **`0.000000000000e+00`**
     - Max `intercept_` difference: **`0.000000000000e+00`**
     - Prediction agreement across all `395` rows: **`100.00%` (`395 / 395`)**
     - Locked `53`-row test verification: Accuracy **`67.92%`** (`0.6792`), Macro F1 **`0.6113`**, Weighted F1 **`0.6575`** (exact match).

---

## 3. Fresh-Process Loading & Artifact Integrity (Clean Project Root)

Executed in a clean Python process from the project root (`<PROJECT_ROOT>`) with **no `scratch/` in `sys.path`** and **zero `scratch` modules imported**:

- **Load Status:** **PASS**
- **`sys_path_contains_scratch`:** `False`
- **`scratch_modules_loaded`:** `False`
- **Pipeline Steps:** `['feats', 'clf']`
- **Custom Transformer Module Paths:**
  - `word_pipe.prep`: `src.ml.battery_features.BatteryTextPreprocessor`
  - `char_pipe.prep`: `src.ml.battery_features.BatteryTextPreprocessor`
  - `domain`: `src.ml.battery_features.DomainFeatureExtractor`
- **Classifier:** `sklearn.svm._classes.LinearSVC` (`C=0.5`, `class_weight="balanced"`, `max_iter=4000`, `random_state=42`)
- **Feature Dimensions (`7,473` total):**
  - Word TF-IDF (`min_df=2`, `ngram_range=(1, 2)`): `974`
  - Character TF-IDF (`char_wb`, `min_df=2`, `ngram_range=(3, 5)`, `sublinear_tf=True`): `6,484`
  - Domain features (`scale=0.5`): `15`
  - `clf.coef_.shape`: `(9, 7473)`
- **All 9 Classes Present:** `['battery_drain', 'battery_health', 'battery_replacement', 'charging_issue', 'low_power_mode', 'not_battery', 'other_battery', 'overheating', 'unexpected_shutdown']`
- **Sample Battery Prediction:** `"My iPhone battery drains very quickly since updating to iOS 11"` → `battery_drain`

---

## 4. Prediction & Edge-Case Validation Results

### A. Representative Inputs Across All 9 Labels (`0` Exceptions)

| Expected Intent | Predicted Label | Matched | Max Margin (`decision_function`) |
|:---|:---|:---:|---:|
| `battery_drain` | `battery_drain` | Yes | `+1.0431` |
| `battery_health` | `battery_health` | Yes | `+0.4806` |
| `battery_replacement` | `battery_replacement` | Yes | `+1.1316` |
| `charging_issue` | `charging_issue` | Yes | `+0.4513` |
| `low_power_mode` | `low_power_mode` | Yes | `+0.2879` |
| `not_battery` | `not_battery` | Yes | `+0.7315` |
| `other_battery` | `battery_drain` | No | `-0.3668` |
| `overheating` | `overheating` | Yes | `+1.0149` |
| `unexpected_shutdown` | `unexpected_shutdown` | Yes | `+0.4765` |

- **8 of 9** synthetic prompts matched their expected label (`other_battery` predicted `battery_drain` with a negative max margin `-0.3668` due to small training support of `5` rows).
- Across all `395` combined dataset rows, **all 9 classes are actively returned** (`not_battery`: `126`, `battery_drain`: `92`, `charging_issue`: `41`, `overheating`: `39`, `battery_replacement`: `28`, `battery_health`: `26`, `low_power_mode`: `20`, `unexpected_shutdown`: `18`, `other_battery`: `5`).

### B. Edge, Malformed & Unusual Inputs (`0` Exceptions)

| Case | Predicted Label | `decision_function` `[min, max]` | Exception |
|:---|:---|---:|:---|
| Empty string (`""`) | `not_battery` | `[-0.9465, -0.1312]` | None |
| Whitespace (`"   \t\n  "`) | `not_battery` | `[-0.9465, -0.1312]` | None |
| Long message (`"battery drains fast " * 500`) | `battery_drain` | `[-1.7263, +1.2509]` | None |
| HTML entities (`"&amp; &lt;script&gt;charger...&quot;not charging&quot;"`) | `charging_issue` | `[-1.2934, +0.8329]` | None |
| Emojis (`"🔋⚡🔥😡😭"`) | `not_battery` | `[-0.9465, -0.1312]` | None |
| Non-English (`"Hola @AppleSupport mi batería se descarga..."`) | `battery_drain` | `[-1.0871, -0.0089]` | None |

---

## 5. Remaining Issues Before Backend Integration

1. **Probability Calibration Required (`has_predict_proba = False`):** `LinearSVC` outputs unbounded signed margins (`decision_function`), not `[0, 1]` probabilities. Before wiring into `app/api/service.py` / `src/agent/escalation.py`, a calibrated wrapper (`CalibratedClassifierCV`) and validated confidence threshold are required.
2. **Backend Architecture Compatibility:** `app/api/service.py` currently loads `models/apple_intent_classifier.joblib` (the 10-class broad classifier saved as `{"vectorizer", "model"}`) rather than a 9-class battery sub-intent `Pipeline`. Integration will require a dedicated two-stage loader/router and matching knowledge-base entries.
3. **Minority Class Support:** `other_battery` (`5` training rows) and `charging_issue` remain constrained by training sample size as documented in `reports/battery_next_data_collection_plan.md`.

