# Battery Classifier 3B — Backend Integration Compatibility Assessment

**Assessment Scope:** Read-only architectural inspection of `app/api/main.py`, `app/api/service.py`, `app/api/schemas.py`, `src/agent/run_agent.py`, `src/agent/escalation.py`, `src/ml/calibrate_classifier.py`, `models/battery_intent_classifier_v2.joblib`, and `models/experiments/exp3b_word_char_domain_linearsvc.joblib`.  
**No backend files or production models were modified.**

---

## 1. How the Current Backend Loads & Uses Its Classifier

1. **Current Production Classifier (`app/api/service.py` & `src/agent/run_agent.py`):**
   - **Note:** Neither `models/battery_intent_classifier.joblib` (v1) nor `models/battery_intent_classifier_v2.joblib` (v2) is currently integrated into `app/api/service.py`!
   - Instead, `app/api/service.py` (`MODEL_PATH = Path("models/apple_intent_classifier.joblib")`) loads the **10-class broad Apple intent classifier** (where `battery_charging` is one of 10 broad intents exposed by `/api/v1/intents` in `app/api/main.py`).
2. **Expected Artifact Serialization Format (`app/api/service.py` L38–41):**
   ```python
   saved_model = joblib.load(MODEL_PATH)
   self.vectorizer = saved_model["vectorizer"]
   self.classifier = saved_model["model"]
   ```
   The backend expects a **`dict` with keys `"vectorizer"` and `"model"`**, NOT a unified `sklearn.pipeline.Pipeline`.
3. **Expected Input & Inference Flow (`app/api/service.py` L48–59):**
   - Accepts a stripped non-empty string `message` (`1..2000` chars validated by `SupportRequest` in `app/api/schemas.py`).
   - Calls `features = self.vectorizer.transform([message])`, then `intent = self.classifier.predict(features)[0]`, then `probabilities = self.classifier.predict_proba(features)[0]`, setting `confidence = float(probabilities.max())`.
4. **API Response & Downstream Routing (`app/api/service.py` L78–186, `app/api/schemas.py`):**
   - `/api/v1/classify` returns `ClassificationResponse(message, intent, confidence)` (`confidence: float`).
   - `/api/v1/support` passes `intent` into `retrieve_knowledge(message, intent)` (filtering `src/knowledge/knowledge_base.json` by `item.get("intent") == intent and verification_status == "verified"`) and passes `intent` + `confidence` into `decide_escalation()` (`src/agent/escalation.py`), returning `SupportResponse`.
5. **Existing Escalation & Confidence Rules (`src/agent/escalation.py` L79–153):**
   - Strictly validates: `0.0 <= confidence <= 1.0` (returns `"Classifier confidence is invalid."` otherwise).
   - Compares `confidence < min_classifier_confidence` (`0.80` default); if below `0.80`, escalates to human review.
   - Escalates if `intent == "other_unclear"` or if `verified_knowledge` is empty for `intent`.

---

## 2. How `v2` Compares to `3B` for Backend Compatibility

| Compatibility Dimension | Current Backend (`apple_intent_classifier.joblib`) | Battery `v2` (`battery_intent_classifier_v2.joblib`) | Candidate `3B` (`exp3b_word_char_domain_linearsvc.joblib`) |
|:---|:---|:---|:---|
| **Object Type** | `dict` (`{"vectorizer", "model"}`) | `sklearn.pipeline.Pipeline` (`tfidf`, `clf`) | `sklearn.pipeline.Pipeline` (`feats`, `clf`) |
| **Loadable in `src/` without `scratch/`** | Yes | Yes (standard sklearn classes) | **No** (`ModuleNotFoundError: battery_text_features`) |
| **Input Interface** | `vectorizer.transform([msg])` → `model.predict(features)` | `pipeline.predict([msg])` | `pipeline.predict([msg])` |
| **Has `predict_proba`** | Yes (`CalibratedClassifierCV` wrapping `LinearSVC`) | Yes (`LogisticRegression`) | **No** (`LinearSVC` only exposes `decision_function`) |
| **Confidence in `[0.0, 1.0]`** | Yes (calibrated sigmoid probabilities) | Yes (uncalibrated multi-class softmax/OvR probabilities) | **No** (unbounded signed margins, observed `[-1.726, +1.647]`) |
| **Label Taxonomy** | 10 broad Apple intents (e.g. `battery_charging`) | 9 battery sub-intents (`battery_drain`, ..., `not_battery`) | 9 battery sub-intents (`battery_drain`, ..., `not_battery`) |

---

## 3. Can the Current Backend Load `3B` Without Architectural Changes?

**No — four concrete incompatibilities block direct loading or drop-in replacement:**

1. **Pickle Module Dependency (`scratch/`):** Loading `3B` inside `app/api/service.py` fails immediately with `ModuleNotFoundError: No module named 'battery_text_features'` unless `BatteryTextPreprocessor` and `DomainFeatureExtractor` are moved into `src/` and `3B` is re-trained/re-saved from `src/`.
2. **Serialization Structure (`dict` vs. `Pipeline`):** `SupportAgentService.load()` indexes `saved_model["vectorizer"]` and `saved_model["model"]`, which fails on a `Pipeline` object (for both `v2` and `3B`). Even if refactored to call `pipeline.predict([message])`, `service.py` would need to support `Pipeline` loading (either as a dedicated `battery_classifier` second-stage sub-router or a unified loader).
3. **Missing `predict_proba` & Uncalibrated `LinearSVC` Decision Scores:**
   - Calling `self.classifier.predict_proba(...)` on `3B` raises `AttributeError: 'LinearSVC' object has no attribute 'predict_proba'`.
   - **`decision_function` scores are NOT probabilities:** Empirical validation showed `3B`'s `decision_function` outputs range from **`-1.7263` to `+1.6466`**, and valid predictions (such as `other_battery` or empty/ambiguous texts) frequently have **negative** maximum margins (`-0.3668`, `-0.1312`).
   - Passing raw `decision_function` scores to `decide_escalation()` violates `0.0 <= confidence <= 1.0` (triggering `"Classifier confidence is invalid."`), and passing unvalidated/heuristic transforms (such as raw sigmoid or min-max scaling) into the `min_classifier_confidence = 0.80` gate would produce invalid escalation behavior.
4. **Intent Taxonomy & Knowledge Base Alignment:**
   - `3B` outputs the 9 fine-grained battery sub-intents (`battery_drain`, `charging_issue`, etc.), whereas `app/api/main.py` (`/api/v1/intents`), `SupportAgentService`, and `src/knowledge/knowledge_base.json` are wired for the 10 broad Apple intents (`battery_charging`, etc.). Integrating `3B` requires either a **two-stage routing design** (broad classifier routes `battery_charging` → battery sub-intent classifier) or adding verified knowledge entries and escalation mappings for the 9 battery sub-intents.

---

## 4. Recommended Path to Production Readiness (Future Work)

1. **Promote feature classes to `src/`:** Move `BatteryTextPreprocessor` and `DomainFeatureExtractor` into `src/ml/battery_features.py` with unit tests.
2. **Calibrate `3B` before enabling confidence-based auto-handling:** Wrap `LinearSVC` in `CalibratedClassifierCV(estimator, method="sigmoid", cv=5)` inside the training-only pipeline (mirroring `src/ml/calibrate_classifier.py`), then validate a battery-specific `min_classifier_confidence` threshold on held-out/CV calibration curves rather than reusing `0.80` blindly.
3. **Two-stage integration in `SupportAgentService`:** Load the battery classifier as a secondary sub-intent model triggered when the broad Apple classifier predicts `battery_charging` (or expose a dedicated sub-intent field in `SupportResponse`), defaulting `battery_replacement` and safety-flagged intents to human escalation.

