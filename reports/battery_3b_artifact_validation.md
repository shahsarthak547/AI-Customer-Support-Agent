# Battery Classifier 3B — Artifact Validation Report

**Artifact Audited:** `models/experiments/exp3b_word_char_domain_linearsvc.joblib`  
**Candidate Model:** `3B_word_char_domain_linearsvc` (`FeatureUnion` of preprocessed word TF-IDF + `char_wb` TF-IDF + 15-dim `DomainFeatureExtractor` → balanced `LinearSVC(C=0.5)`)  
**Reported Experiment Metrics:** CV Macro F1 `0.6478 ± 0.0289`; Locked Test (`n=53`) Accuracy `67.92%`, Macro F1 `0.6113`, Weighted F1 `0.6575`  
**Validation Verdict:** **PASS WITH PRODUCTION DEPLOYMENT BLOCKER** — The pipeline predicts reliably and safely handles malformed inputs when `scratch/` is on `sys.path`, **but fails to load in a clean backend Python process** due to a pickle dependency on `scratch/battery_text_features.py`.

---

## 1. Fresh-Process Loading & Dependency Check

| Check | Command / Environment | Outcome | Observed Details |
|:---|:---|:---:|:---|
| **Clean Python process (no `scratch/` on `sys.path`)** | `python -c "import joblib; joblib.load('models/experiments/exp3b_word_char_domain_linearsvc.joblib')"` | **FAIL (Blocker)** | Raises `ModuleNotFoundError: No module named 'battery_text_features'`. Custom classes `BatteryTextPreprocessor` and `DomainFeatureExtractor` were pickled from `scratch/battery_text_features.py` rather than `src/`. |
| **Control check: `battery_intent_classifier_v2.joblib` (clean process)** | `python -c "import joblib; joblib.load('models/battery_intent_classifier_v2.joblib')"` | **PASS** | Loads as `<class 'sklearn.pipeline.Pipeline'>` with zero custom module dependencies (`has predict_proba: True`). |
| **Fresh Python process (with `scratch/` on `sys.path`)** | `python scratch/validate_3b_artifact.py` | **PASS** | Pipeline loads cleanly as `<class 'sklearn.pipeline.Pipeline'>` with steps `['feats', 'clf']`; `BatteryTextPreprocessor` and `DomainFeatureExtractor` import cleanly. |

**Required Remediation Before Any Deployment:** Move `BatteryTextPreprocessor` and `DomainFeatureExtractor` into `src/ml/` (e.g., `src/ml/battery_features.py`) and re-serialize the pipeline from `src/` so the artifact has zero dependency on `scratch/`.

---

## 2. Class Schema & Reachability Verification

- **`model.classes_` (`9` labels):** `['battery_drain', 'battery_health', 'battery_replacement', 'charging_issue', 'low_power_mode', 'not_battery', 'other_battery', 'overheating', 'unexpected_shutdown']`
- **`predict_proba` available:** `False` (`LinearSVC` does not implement `predict_proba`)
- **`decision_function` available:** `True` (returns shape `(n_samples, 9)` of unbounded signed margins)

### A. Representative Messages Test (1 per Expected Label)

| Expected Label | Predicted Label | Match | `decision_function` Range `[min, max]` |
|:---|:---|:---:|:---|
| `battery_drain` | `battery_drain` | Yes | `[-1.2941, +1.0431]` |
| `unexpected_shutdown` | `unexpected_shutdown` | Yes | `[-1.2527, +0.4765]` |
| `charging_issue` | `charging_issue` | Yes | `[-1.3242, +1.6466]` |
| `overheating` | `overheating` | Yes | `[-1.2666, +1.0149]` |
| `battery_health` | `battery_health` | Yes | `[-1.2876, +0.4806]` |
| `battery_replacement` | `battery_replacement` | Yes | `[-1.2913, +1.1316]` |
| `low_power_mode` | `low_power_mode` | Yes | `[-1.2425, +0.2879]` |
| `other_battery` | `battery_drain` | **No** | `[-1.1877, -0.3668]` |
| `not_battery` | `not_battery` | Yes | `[-1.1771, +0.7696]` |

- **8 of 9** synthetic representative prompts matched their expected label. The synthetic `other_battery` prompt (*"My iPhone 8 battery is swelling and bulging and pushing the screen open."*) predicted `battery_drain` with a negative max margin (`-0.3668`), reflecting low positive support for `other_battery` (`5` training rows).

### B. Full 9-Class Reachability Across Combined Dataset (`n = 395`)

Running `model.predict` across all `395` rows of `data/processed/apple/battery_combined_training_ready.csv` confirmed **all 9 expected labels can be returned**:
- `not_battery`: `126`, `battery_drain`: `92`, `charging_issue`: `41`, `overheating`: `39`, `battery_replacement`: `28`, `battery_health`: `26`, `low_power_mode`: `20`, `unexpected_shutdown`: `18`, `other_battery`: `5`.

---

## 3. Edge, Malformed & Unusual Input Robustness

Tested `model.predict([x])` and `model.decision_function([x])` across 10 adversarial/edge inputs (`0` exceptions raised):

| Test Case | Input Sample | Predicted Label | `decision_function` `[min, max]` | Status |
|:---|:---|:---|:---|:---:|
| Empty string | `""` | `not_battery` | `[-0.9465, -0.1312]` | PASS |
| Whitespace only | `"    \t\n  "` | `not_battery` | `[-0.9465, -0.1312]` | PASS |
| `None` value | `None` | `not_battery` | `[-0.9465, -0.1312]` | PASS |
| Emojis only | `"🔋⚡🔥😡😭"` | `not_battery` | `[-0.9465, -0.1312]` | PASS |
| Punctuation only | `"???!!!...---"` | `not_battery` | `[-0.9588, -0.2382]` | PASS |
| HTML entities / XSS | `"@AppleSupport &amp; &lt;script&gt;..."` | `not_battery` | `[-1.1721, -0.0225]` | PASS |
| Numbers only | `"123456 99% 0% 100%"` | `not_battery` | `[-1.0700, -0.1644]` | PASS |
| Very long text (`10k` chars) | `"battery drains fast " * 500` | `battery_drain` | `[-1.7263, +1.2509]` | PASS |
| Non-ASCII Spanish | `"Hola @AppleSupport mi batería dura..."` | `battery_drain` | `[-1.1431, +0.0390]` | PASS |
| SQL-injection string | `"'; DROP TABLE users; -- battery"` | `battery_drain` | `[-1.4362, +0.2206]` | PASS |

All empty, whitespace, `None`, emoji, punctuation, and numeric-only inputs safely degrade to `not_battery` with negative decision margins and zero crashes.

---

## 4. Validation Summary & Blockers

- **Functional & Robustness Behavior:** Verified healthy (`0` exceptions, all `9` classes reachable, strong edge-case resilience).
- **Blockers Preventing Direct Backend Use Today:**
  1. **Pickle module dependency:** Cannot load without `scratch/battery_text_features.py` on `sys.path` as `battery_text_features`.
  2. **Lack of `predict_proba` / calibrated confidence:** `LinearSVC` returns unbounded signed margins (`[-1.7263, +1.6466]`), incompatible with probability thresholds (`[0.0, 1.0]`).

