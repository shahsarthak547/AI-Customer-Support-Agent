# Battery Intent Classifier v2 — Test Error Analysis Report

**Model Analyzed:** `models/battery_intent_classifier_v2.joblib` (`CV-Tuned TF-IDF + Balanced LogisticRegression`, `C=2.0`, `min_df=2`, `ngram_range=(1, 2)`)  
**Evaluation Artifact:** `reports/battery_intent_evaluation_v2.json`  
**Training / Test Dataset:** `data/processed/apple/battery_combined_training_ready.csv` (`342` train / `53` locked test)  
**Row-Level Predictions:** `reports/battery_v2_test_predictions.csv` (`53` rows: `34` correct, `19` errors)  
**Confusion Pairs:** `reports/battery_v2_confusion_pairs.csv` (`12` distinct error pairs)  

---

## 1. Overall & Per-Class Test Metrics (`n = 53` Locked Test Set)

### A. Overall Summary
- **Accuracy:** `64.15%` (`34 / 53` correct; `19` misclassified)
- **Macro F1:** `0.5793` (Macro Precision: `0.6262`, Macro Recall: `0.5919`)
- **Weighted F1:** `0.6251` (Weighted Precision: `0.6509`, Weighted Recall: `0.6415`)
- **5-Fold Training CV Macro F1:** `0.5789` (on the `342`-row training split)

### B. Per-Class Metrics

| Class | Support (`n`) | Precision | Recall | F1-Score | Correct / Errors |
|:---|---:|---:|---:|---:|:---|
| `battery_drain` | 13 | 0.571 | 0.615 | 0.593 | 8 / 5 |
| `not_battery` | 11 | 0.500 | 0.545 | 0.522 | 6 / 5 |
| `battery_replacement` | 6 | 0.800 | 0.667 | 0.727 | 4 / 2 |
| `battery_health` | 5 | 1.000 | 1.000 | 1.000 | 5 / 0 |
| `overheating` | 5 | 0.714 | 1.000 | 0.833 | 5 / 0 |
| `charging_issue` | 4 | 1.000 | 0.250 | 0.400 | 1 / 3 |
| `low_power_mode` | 4 | 0.800 | 1.000 | 0.889 | 4 / 0 |
| `unexpected_shutdown` | 4 | 0.250 | 0.250 | 0.250 | 1 / 3 |
| `other_battery` | 1 | 0.000 | 0.000 | 0.000 | 0 / 1 |
| **Total / Macro Avg** | **53** | **0.626** | **0.592** | **0.579** | **34 / 19** |

### C. Small Test-Set Limitations
- With **`n = 53`** total test examples across 9 classes, individual predictions have high variance: a single example shifts overall accuracy by **1.89 percentage points** and shifts recall by **25.0 pp** for `charging_issue`, `unexpected_shutdown`, and `low_power_mode` (`support = 4`), or **100.0 pp** for `other_battery` (`support = 1`).
- Macro F1 (`0.5793`) weights `other_battery` (`support = 1`, `F1 = 0.000`) equally with `battery_drain` (`support = 13`), so a single test error on `other_battery` caps maximum achievable Macro F1 at `0.8889`.
- Additionally, because the locked test split is preserved unchanged from the original 265-row dataset, any legacy annotation ambiguity in those 53 rows directly bounds apparent test performance.

---

## 2. Confusion-Pair Analysis (`19` Total Errors)

From `reports/battery_v2_confusion_pairs.csv`:

| Actual Label | Predicted Label | Error Count | Share of Errors | Tweet IDs |
|:---|:---|---:|---:|:---|
| `not_battery` | `battery_drain` | 3 | 15.8% | `382413`, `4901`, `15315` |
| `battery_drain` | `not_battery` | 2 | 10.5% | `889095`, `2280656` |
| `battery_drain` | `overheating` | 2 | 10.5% | `1028442`, `334524` |
| `charging_issue` | `not_battery` | 2 | 10.5% | `620071`, `2907938` |
| `not_battery` | `unexpected_shutdown` | 2 | 10.5% | `109032`, `277444` |
| `unexpected_shutdown` | `battery_drain` | 2 | 10.5% | `1807828`, `4871` |
| `battery_drain` | `battery_replacement` | 1 | 5.3% | `2770808` |
| `battery_replacement` | `battery_drain` | 1 | 5.3% | `149986` |
| `battery_replacement` | `low_power_mode` | 1 | 5.3% | `2341872` |
| `charging_issue` | `unexpected_shutdown` | 1 | 5.3% | `1246459` |
| `other_battery` | `not_battery` | 1 | 5.3% | `761281` |
| `unexpected_shutdown` | `not_battery` | 1 | 5.3% | `1217594` |

Notice that **prediction confidence on errors is consistently low** (`0.1941` to `0.3389`, vs. up to `0.85+` on clear true positives), and in **7 of 19 errors** the true label was the model's **2nd-ranked runner-up** (`889095`, `620071`, `1807828`, `277444`, `334524`, `1028442`, `15315`).

---

## 3. Class-Specific Error Analyses & Row-Level Explanations (All 19 Errors)

### A. `charging_issue` (`support = 4`, `1` correct, `3` errors — Precision `1.000`, Recall `0.250`)
Although v2 recovered its first true positive (`F1 = 0.400`, up from `0.000` in v1), 3 of 4 test cases were missed due to HTML entity/n-gram artifacts, rare accessory phrasing, and `"on and off"` phrasing overlap with `unexpected_shutdown`.

1. **ID `620071` (`charging_issue` `p=0.1733` → `not_battery` `p=0.2705`, runner-up=`charging_issue`)**
   - **Text:** *".@AppleSupport - my MacBook isn’t turning on &amp; the charger is blinking dim green &amp; orange, any suggestions? #MacBookPro #Apple"*
   - **What it describes:** MagSafe charger LED blinking dim green/orange and MacBook not powering on—a textbook `charging_issue`.
   - **Why prediction occurred:** TF-IDF tokenized HTML-escaped `&amp;` as `'amp'` (positive `not_battery` weight `0.116`), alongside `'charger is'` (`0.102`) and `'charger'` (`0.084`) from billing/non-battery tweets in `not_battery`, narrowly beating `'the charger'` (`0.129`) and `'charger'` (`0.215`) in `charging_issue`.
   - **Diagnosis:** **Model limitation** (uncleaned HTML entity `&amp;` + insufficient MacBook/LED-blinking charging cues).

2. **ID `2907938` (`charging_issue` `p=0.1241` → `not_battery` `p=0.2207`, runner-up=`overheating` `0.2027`)**
   - **Text:** *"@AppleSupport I’ve gotten “this accessory doesn’t work” more on my iPhone X than all other devices combined. And they are Apple chargers. What’s the deal?"*
   - **What it describes:** Repeated `"this accessory doesn't work"` error with genuine Apple chargers on iPhone X (`charging_issue`).
   - **Why prediction occurred:** Without lemmatization, plural `'chargers'` had weak `charging_issue` weight (`0.038`) and `"this accessory doesn't work"` wasn't captured with `min_df=2`, so generic conversational n-grams (`'applesupport ve'`, `'what the'`, `'this'`) pushed `not_battery`.
   - **Diagnosis:** **Model limitation** (vocabulary sparsity on accessory error messages + lack of singular/plural normalization).

3. **ID `1246459` (`charging_issue` `p=0.1414` → `unexpected_shutdown` `p=0.2576`, runner-up=`not_battery` `0.2138`)**
   - **Text:** *"my phone keeps turning on and off while on the charger help @applesupport"*
   - **What it describes:** Device boot-cycling / turning on and off specifically *while plugged into the charger* (`charging_issue`).
   - **Why prediction occurred:** Unigram `'off'` (`0.453`), `'keeps'` (`0.307`), and `'while'` (`0.196`) strongly triggered `unexpected_shutdown`, overpowering `'charger'` (`0.211`) and `'the charger'` (`0.127`) in `charging_issue`.
   - **Diagnosis:** **Model limitation** (bag-of-words cannot distinguish `"turning on and off while on the charger"` from standalone `unexpected_shutdown`).

---

### B. `unexpected_shutdown` (`support = 4`, `1` correct, `3` errors — Precision `0.250`, Recall `0.250`)
Because all 14 `unexpected_shutdown` examples in the expansion set were `flagged` for missing battery % or ambiguity and excluded from training, this class stayed at `15` training rows and still fails to recognize `"dies at/with <high>%"`.

4. **ID `1807828` (`unexpected_shutdown` `p=0.1820` → `battery_drain` `p=0.2130`, runner-up=`unexpected_shutdown`)**
   - **Text:** *"@AppleSupport anyway to see what’s wrong with my battery? Died after 15 mins after being on 100% this morning and percentage like mad"*
   - **What it describes:** Device died within 15 minutes of being at 100% with erratic percentage behavior (`unexpected_shutdown`, with drain/percentage drop phrasing).
   - **Why prediction occurred:** Generic words `'battery'` (`0.114`), `'like'` (`0.067`), and `'mins'` (`0.036`) pulled `battery_drain`, even though `'died'` (`0.358`) and `'after'` (`0.285`) favored `unexpected_shutdown`.
   - **Diagnosis:** **Model limitation** (plus mild multi-symptom ambiguity with `"percentage like mad"`—TF-IDF cannot tell `died after 15 mins on 100%` is abnormal shutdown rather than rapid drain).

5. **ID `4871` (`unexpected_shutdown` `p=0.1556` → `battery_drain` `p=0.2351`, runner-up=`not_battery` `0.1605`)**
   - **Text:** *"Really considering getting a new kind of phone since my iPhone dies with 90% while using my camera 😤 @115858 @AppleSupport @318"*
   - **What it describes:** Classic `unexpected_shutdown`—iPhone dies with `90%` battery remaining while opening/using the camera.
   - **Why prediction occurred:** `'dies'` has higher learned weight in `battery_drain` (`0.158`) than `unexpected_shutdown` (`0.133`), and TF-IDF treats `'90'` as an isolated token rather than recognizing `"dies with <high>%"`.
   - **Diagnosis:** **Model limitation** (lack of numeric/percentage pattern features and insufficient `unexpected_shutdown` training examples).

6. **ID `1217594` (`unexpected_shutdown` `p=0.1500` → `not_battery` `p=0.1943`, runner-up=`battery_drain` `0.1940`)**
   - **Text:** *"@AppleSupport since the latest iOS update my phone freezes constantly it turns off and the battery life is even poorer than normal"*
   - **What it describes:** Competing post-update symptoms: constant freezing, turning off (`unexpected_shutdown`), and poorer battery life (`battery_drain`).
   - **Why prediction occurred:** Update/freeze tokens (`'update'`, `'update my'`, `'freezes'`) are heavily represented in the expanded `not_battery` class (`117` train rows), pushing `not_battery` (`0.1943`) barely ahead of `battery_drain` (`0.1940`) and `unexpected_shutdown` (`0.1500`).
   - **Diagnosis:** **Multi-symptom boundary + model limitation** (new `not_battery` update-freeze examples outvoted `'turns off'` when freezing and drain also appeared).

---

### C. `other_battery` (`support = 1`, `0` correct, `1` error — Precision `0.000`, Recall `0.000`)
Only `5` training examples exist for `other_battery` (`2` of `3` expansion rows were `flagged`), leaving the class severely underrepresented.

7. **ID `761281` (`other_battery` `p=0.0437` → `not_battery` `p=0.2339`, runner-up=`unexpected_shutdown` `0.1545`)**
   - **Text:** *"iPhone 8 batteries swelling and breaking out the phone? Fix it @115858"*
   - **What it describes:** Textbook `other_battery` physical battery swelling defect (`"batteries swelling and breaking out the phone"`).
   - **Why prediction occurred:** `'batteries'` (plural) and `'swelling'` did not survive `min_df=2` with strong `other_battery` weights because `other_battery` only had `5` training examples, giving it just `p=0.0437` while `'out'`, `'the'`, `'out the'` pushed `not_battery`.
   - **Diagnosis:** **Model limitation** (severe minority class scarcity—5 training rows—plus `min_df=2` pruning rare swelling terms).

---

### D. `not_battery` (`support = 11`, `6` correct, `5` errors — Precision `0.500`, Recall `0.545`)
Three of the five `not_battery` errors involve **questionable legacy annotations** in the original 53-row test split (tweets that actually mention battery issues or troubleshooting), while two reflect negation blindness and spurious token bias.

8. **ID `382413` (`not_battery` `p=0.1276` → `battery_drain` `p=0.2578`, runner-up=`battery_replacement` `0.1638`)**
   - **Text:** *"Does Anyone Know Of A Good Battery Saver For @115858.? Their Battery Charge Doesn’t Last Long!"*
   - **What it describes:** Customer asks for a battery-saver recommendation because *"Their Battery Charge Doesn't Last Long!"*
   - **Why prediction occurred:** `'battery'` (`0.341`), `'battery saver'` (`0.090`), and `'saver'` (`0.090`) strongly activated `battery_drain`.
   - **Diagnosis:** **Potentially questionable original annotation** (states `"Battery Charge Doesn't Last Long!"`—semantically much closer to `battery_drain` or `low_power_mode` than `not_battery`).

9. **ID `4901` (`not_battery` `p=0.1231` → `battery_drain` `p=0.3389`, runner-up=`charging_issue` `0.1248`)**
   - **Text:** *"Please fix the battery issues in Ios 11! @AppleSupport @115858"*
   - **What it describes:** Generic complaint requesting Apple to fix `"battery issues in Ios 11"` without naming a specific sub-symptom.
   - **Why prediction occurred:** High co-occurrence of `'battery'` (`0.179`), `'ios 11'` (`0.155`), and `'11'` (`0.240`) in `battery_drain`.
   - **Diagnosis:** **Borderline annotation / model limitation** (originally marked `not_battery` because no concrete battery sub-symptom was specified, but generic `"battery issues in Ios 11"` looks identical in TF-IDF space to `battery_drain`).

10. **ID `15315` (`not_battery` `p=0.1956` → `battery_drain` `p=0.2846`, runner-up=`not_battery`)**
    - **Text:** *"4 hrs w/iOS 11.1, no change in battery consumption @AppleSupport. Thanks anyway. Can we have iOS 10 back @115858?"*
    - **What it describes:** Customer reports *"no change in battery consumption"* after updating to iOS 11.1 and asks to downgrade to iOS 10 (not reporting an active drain defect, or reporting an unsuccessful fix).
    - **Why prediction occurred:** Bag-of-words ignores negation (`"no change"`), so `'11'`, `'ios'`, `'battery'`, `'ios 11'`, and `'hrs'` push `battery_drain` (`0.2846`) above `not_battery` (`0.1956`).
    - **Diagnosis:** **Model limitation** (negation blindness in unigram/bigram TF-IDF).

11. **ID `109032` (`not_battery` `p=0.1643` → `unexpected_shutdown` `p=0.1941`, runner-up=`charging_issue` `0.1853`)**
    - **Text:** *"@115858 iPhone battery is BS I️m already at 30% and I️ took my phone off the charger at like 9:30???"*
    - **What it describes:** Customer complains their iPhone battery dropped to 30% quickly after taking it off the charger at 9:30—an explicit `battery_drain` complaint!
    - **Why prediction occurred:** Two issues combined: (1) the original test label `not_battery` appears semantically questionable, and (2) the model picked `unexpected_shutdown` due to generic high-weight tokens `'at'` (`0.449`) and `'off'` (`0.358`).
    - **Diagnosis:** **Potentially questionable original annotation** (`not_battery` for an explicit rapid-drain tweet) **+ model limitation** (stopword-like tokens `'at'`/`'off'` over-weighted in `unexpected_shutdown` because `stop_words=None`).

12. **ID `277444` (`not_battery` `p=0.2151` → `unexpected_shutdown` `p=0.2367`, runner-up=`not_battery`)**
    - **Text:** *"@AppleSupport I had found all those solutions, and none worked.  I turned on the flashlight, ran the battery out until it shut off.  Then charged and on.😶"*
    - **What it describes:** Customer intentionally ran the battery empty with the flashlight to recalibrate/reset an unspecified issue (`not_battery`).
    - **Why prediction occurred:** Stopword/action tokens `'off'` (`0.417`), `'turned'` (`0.266`), `'and'` (`0.191`), `'and on'` (`0.156`) pushed `unexpected_shutdown` (`0.2367`) slightly past `not_battery` (`0.2151`).
    - **Diagnosis:** **Model limitation** (lack of stopword filtering / context awareness between intentional drain-to-zero and uncommanded shutdown).

---

### E. `battery_drain` (`support = 13`, `8` correct, `5` errors — Precision `0.571`, Recall `0.615`)

13. **ID `889095` (`battery_drain` `p=0.1972` → `not_battery` `p=0.2395`, runner-up=`battery_drain`)**
    - **Text:** *"URGENT: @115858 can y’all please fix this update that just drained my phone from 100% to 84% in 30 minutes??????? i haven’t even touched my phone since i took it off the charger🙄"*
    - **What it describes:** Clear idle `battery_drain` (100% to 84% in 30 minutes untouched).
    - **Why prediction occurred:** Added `not_battery` expansion tweets about updates/chargers gave `'from'`, `'charger'`, `'update'`, `'off the'` slight positive `not_battery` weight, while `'drained'` (past tense) was sparser than `'drains'`/`'draining'`.
    - **Diagnosis:** **Model limitation** (no lemmatization on `drained`/`draining`, and `not_battery` expansion shifted update/charger tokens).

14. **ID `2280656` (`battery_drain` `p=0.1625` → `not_battery` `p=0.2125`, runner-up=`charging_issue` `0.1954`)**
    - **Text:** *"@AppleSupport Yes. I close all apps, turn off Bluetooth and the charge lasts about 5 hours with normal use. Which until last update would last at least a day."*
    - **What it describes:** Clear `battery_drain` (`"charge lasts about 5 hours... until last update would last at least a day"`).
    - **Why prediction occurred:** Expansion `not_battery` tweets contained many Bluetooth/control-center complaints, giving `'bluetooth'` (`0.194`) and `'turn off'` (`0.122`) strong `not_battery` weights that drowned out `'day'` (`0.116`) and `'hours'` (`0.105`).
    - **Diagnosis:** **Model limitation** (token bias from adding Bluetooth-heavy `not_battery` examples).

15. **ID `1028442` (`battery_drain` `p=0.1947` → `overheating` `p=0.2770`, runner-up=`battery_drain`)**
    - **Text:** *"@115858 @116333 @AppleSupport What’re u guys doing 2 my iPhone?It’s overheating,battery draining to a point,beyond annoying.#FixMyiPhone"*
    - **What it describes:** Co-occurring `overheating` and `battery_drain` (notice `'overheating,battery'` lacks a space after the comma, though TF-IDF still extracts `'overheating'` and `'battery'`).
    - **Why prediction occurred:** `'overheating'` has a very sharp, dedicated class weight (`0.702`), whereas `'draining'` (`0.119`) is shared across multiple classes.
    - **Diagnosis:** **Multi-symptom label ambiguity** (both `overheating` and `battery_drain` are explicitly present; single-label evaluation penalizes picking `overheating` first).

16. **ID `334524` (`battery_drain` `p=0.2111` → `overheating` `p=0.2873`, runner-up=`battery_drain`)**
    - **Text:** *"Hi @AppleSupport after installing iOS 11.0.2 there is huge drain in battery life on my iPhone 5s and my iPhone is getting hot when i use it."*
    - **What it describes:** Co-occurring `battery_drain` (`"huge drain in battery life"`) and `overheating` (`"getting hot when i use it"`).
    - **Why prediction occurred:** `'hot'` (`0.178`) + `'getting'` (`0.126`) triggered `overheating` slightly stronger than `'battery life'` (`0.105`) triggered `battery_drain`.
    - **Diagnosis:** **Multi-symptom label ambiguity** (both symptoms genuinely coexist in the tweet).

17. **ID `2770808` (`battery_drain` `p=0.1173` → `battery_replacement` `p=0.2071`, runner-up=`charging_issue` `0.1518`)**
    - **Text:** *"@AppleSupport I'm down 1 iMac and 1 MacBook Pro because it won't finish updating to High Sierra for the past 10 days...and my iPad Air which the day I updated to iOS11 starts draining the battery &amp; apparently now needs a total battery replacement...coincidence @115858?"*
    - **What it describes:** iOS 11 update caused battery draining on an iPad Air, leading the user to sarcastically ask if it now needs a battery replacement (`battery_drain` with a secondary mention of replacement).
    - **Why prediction occurred:** The exact bigram `'battery replacement'` (`0.328`) and unigram `'replacement'` (`0.284`) overwhelmingly triggered `battery_replacement`, overshadowing `'draining'` (`0.061`).
    - **Diagnosis:** **Model limitation / multi-intent phrasing** (literal keyword dominance of `'battery replacement'` over sarcasm/root-cause context).

---

### F. `battery_replacement` (`support = 6`, `4` correct, `2` errors — Precision `0.800`, Recall `0.667`)

18. **ID `149986` (`battery_replacement` `p=0.1346` → `battery_drain` `p=0.2447`, runner-up=`not_battery` `0.1635`)**
    - **Text:** *"Despite the fact that my Bluetooth never seems to be “off”, iOS 11 has completely slowed my phone and I’m suffering battery drain on a new battery? @AppleSupport @115858"*
    - **What it describes:** Customer is experiencing **battery drain even after already getting a new battery** (`"suffering battery drain on a new battery"`).
    - **Why prediction occurred:** `'battery'` (`0.243`), `'11'` (`0.163`), `'battery drain'` (`0.117`), and `'ios 11'` (`0.105`) matched `battery_drain`, even though `'new battery'` (`0.515`) tried to pull `battery_replacement`.
    - **Diagnosis:** **Potentially questionable original annotation** (customer is *not* requesting a replacement—they already have a new battery and are reporting `battery_drain`; the model's prediction is actually more semantically accurate!).

19. **ID `2341872` (`battery_replacement` `p=0.0814` → `low_power_mode` `p=0.3147`, runner-up=`not_battery` `0.1517`)**
    - **Text:** *"@AppleSupport Yeah I’ve tried all these before, my phone is permanently on low power mode and sometimes with the brightness down all the way and airplane mode on, can you please run a diagnostics test cause I want to know if I can take it into the store for a replacement??"*
    - **What it describes:** Primary request is a diagnostics check to see if the device qualifies for an in-store battery replacement (`battery_replacement`), while mentioning permanent Low Power Mode as a workaround.
    - **Why prediction occurred:** Unigram/bigram `'mode'` (`0.567`), `'low power'` (`0.297`), `'power mode'` (`0.297`), and `'low'` (`0.281`) saturated `low_power_mode`, outscoring `'replacement'` (`0.262`) and `'store'` (`0.117`).
    - **Diagnosis:** **Model limitation** (strong lexical dominance of `"low power mode"` when used as background context rather than the primary intent).

---

## 4. Summary of Error Root Causes

| Root Cause Category | Count (of 19) | Examples |
|:---|---:|:---|
| **Pure Model / TF-IDF Limitations** (stopword noise `'at'/'off'`, `&amp;` artifact, no lemmatization, negation blindness, keyword saturation, minority sparsity) | **12** | `620071`, `2907938`, `1246459`, `1807828`, `4871`, `761281`, `15315`, `277444`, `889095`, `2280656`, `2770808`, `2341872` |
| **Multi-Symptom Co-occurrence** (2+ valid battery intents in one tweet) | **3** | `1217594`, `1028442`, `334524` |
| **Potentially Questionable Original Test Annotations** (preserved without relabeling) | **4** | `382413` (`battery_drain`/saver), `4901` (vague battery issue), `109032` (`battery_drain` marked `not_battery`), `149986` (`battery_drain` on already-replaced battery) |

---

## 5. Recommendations for Next Iteration (No Changes Applied Now)

### A. Training Data Expansion Priorities
1. **Resolve the `41` flagged records in `data/processed/apple/battery_flagged_for_review.csv`:**
   - Specifically adjudicate the **`14` `unexpected_shutdown`** examples, **`7` `charging_issue`** examples, and **`2` `other_battery`** examples held out of v2 training. Even adding 8–10 verified `unexpected_shutdown` and 5+ `other_battery` swelling/bulge examples would directly address the two weakest recall classes.
2. **Collect additional `other_battery` and `charging_issue` training tweets:**
   - Target physical battery swelling/bulging (`"battery swollen"`, `"batteries swelling"`, `"screen lifting"`) and accessory/LED charging errors (`"accessory not supported"`, `"this accessory doesn't work"`, `"blinking green/orange"`, `"keeps turning on and off while on charger"`).
3. **Balance `not_battery` topics:**
   - Avoid over-indexing `not_battery` solely on `"Bluetooth"` / `"iOS 11 update"` complaints without pairing them with positive `battery_drain` examples that also mention Bluetooth/updates (to avoid biasing `2280656` and `889095` toward `not_battery`).

### B. Preprocessing, Feature & Annotation Improvements
1. **Text Normalization (Preprocessing):**
   - Decode HTML entities (`html.unescape`) before vectorization so `&amp;` does not become a spurious `'amp'` token (`620071`).
   - Apply light lemmatization or character n-grams (`char_wb` 3–5 grams alongside word 1–2 grams) so `"drained"`/`"draining"`, `"chargers"`/`"charger"`, and `"batteries"`/`"battery"` share weights.
   - Add explicit binary/regex indicator features for high-percentage shutdown (`dies/shuts off at [2-9]\d%`), charging connection (`while (?:on the charger|charging|plugged in)`), and `"no change"` negation.
2. **Stopword & Coef Regularization Check:**
   - Test removing or downweighting uninformative prepositions/particles (`'at'`, `'off'`, `'from'`, `'the'`) via `stop_words` or higher regularization, since `'at'` (`0.449`) and `'off'` (`0.358`–`0.453`) caused multiple false `unexpected_shutdown` predictions (`1246459`, `109032`, `277444`).
3. **Audit Legacy Labels Separately (Governance Rule):**
   - Flag `382413`, `109032`, `149986`, and `4901` in a separate human annotation audit memo rather than altering the locked 53-row test split silently, and consider multi-label evaluation or secondary-label credit for true co-occurring tweets (`1028442`, `334524`, `1217594`).

