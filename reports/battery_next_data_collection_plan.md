# Battery Intent Classifier — Targeted Data Collection & Flagged Review Plan

**Context:** Candidate `3B_word_char_domain_linearsvc` improved locked test Accuracy (`64.15% → 67.92%`), Macro F1 (`0.5793 → 0.6113`), and Weighted F1 (`0.6251 → 0.6575`), driven by gains in `unexpected_shutdown` (`0.250 → 0.571`), `not_battery` (`0.522 → 0.636`), and `battery_replacement` (`0.727 → 0.833`). However, minority classes (`charging_issue`, `other_battery`) and slight precision/recall trade-offs (`battery_drain`, `battery_health`, `overheating`) point to clear training data and feature gaps.

**Strict Rule:** None of the `41` flagged rows in `data/processed/apple/battery_flagged_for_review.csv` have been added to training automatically.

---

## 1. Root-Cause Diagnosis of Gaps & Minor Regressions (`v2 → 3B`)

| Class | v2 F1 | 3B F1 | Observed Test Error / Regression Cause |
|:---|---:|---:|:---|
| **`charging_issue`** (`sup=4`) | `0.400` | `0.333` | Recall stayed `1/4` (`0.250`): gained `620071` (blinking charger LED), **regressed on `332816`** (*"been on the charger since 5am and it's only at 17%"* — bound `"on the charger"` → `on_charger` lost `'charger'` signal and missed slow-charge pattern), still missed `2907938` (*"this accessory doesn't work"*) and `1246459` (*"turning on and off while on the charger"*), and falsely predicted `277444` (`not_battery`) as `charging_issue` (`P: 1.000 → 0.500`). |
| **`other_battery`** (`sup=1`) | `0.000` | `0.000` | Only **`5` training rows** total (`2` of `3` expansion rows were `flagged`). Test row `761281` (*"iPhone 8 batteries swelling and breaking out the phone?"*) still failed (`battery_drain`). |
| **`battery_drain`** (`sup=13`) | `0.593` | `0.560` | Gained `889095` (+1), but lost `2003222` (predicted `battery_health` due to `"Battery health still remains above 70%"`) and `228741` (predicted `overheating` due to `"phone getting hot"`), plus `1028442` and `334524` (both co-occur with heat), `2770808`, and `2280656`. |
| **`battery_health`** (`sup=5`) | `1.000` | `0.909` | Recall remained `1.000` (`5/5`), but precision slipped (`1.000 → 0.833`) solely due to `2003222` (*"dying very quickly... Battery health still remains above 70%"*) where `health_cue` overrode `battery_drain`. |
| **`overheating`** (`sup=5`) | `0.833` | `0.769` | Recall remained `1.000` (`5/5`), but precision slipped (`0.714 → 0.625`) because 3 dual-symptom `battery_drain` tweets (`228741`, `1028442`, `334524`) also mentioned heat/hot and triggered `overheating`. |

---

## 2. Targeted Data Collection Priorities (New Unseen Examples)

Collect and human-annotate new examples from `data/processed/apple/apple_support_pairs.csv` / `battery_candidates.csv` (strictly excluding the `395` combined rows, `41` flagged rows, and `200` golden rows):

1. **`other_battery` (Target: +20 to +25 verified examples; currently only `5` train rows):**
   - **Physical swelling & bulging:** `"battery swelling"`, `"batteries swollen"`, `"screen lifting/popping"`, `"battery expanding"`, `"battery bulge"`.
   - **Erratic percentage jumps / calibration defects:** `"jumps from 80% to 10%"`, `"battery percentage stuck at"`, `"goes from 1% to 50%"`, `"battery icon wrong"`.
   - **Why:** Without ≥20 training examples, `min_df=2` pruning and linear margins cannot reliably separate `other_battery` from `battery_drain` or `not_battery`.
2. **`charging_issue` (Target: +25 to +30 targeted examples covering 4 weak sub-patterns):**
   - **Charger LED / hardware indicator defects:** `"blinking green/orange/amber"`, `"charging light not on"`, `"not charging indicator"`.
   - **Accessory & cable error messages:** `"this accessory may not be supported"`, `"this accessory doesn't work"`, `"lightning cable not recognized"`.
   - **Slow / stuck charging while plugged in:** `"on the charger for X hours and only at Y%"`, `"plugged in all night and still at"`, `"charging super slow"`.
   - **Port & power-cycling on charger:** `"restarts/turns on and off while on the charger"`, `"loose charging port"`, `"won't hold cable"`.
3. **`battery_drain` vs. `battery_health` / `overheating` Contrastive Examples (Target: +15–20 examples):**
   - **Drain mentioning battery health as ruled-out context:** Tweets like `2003222` (*"battery draining fast even though battery health is 90%"*) labeled `battery_drain` so `health_cue` does not automatically override active drain complaints.
   - **Drain + mild heat vs. primary overheating:** Consistently annotate (or record secondary labels for) tweets reporting rapid drain alongside `"phone gets warm/hot"`, and test giving `drain_cue` equal weight alongside `heat_cue`.
4. **Feature-Level Fix for Next Experiment (`3C`):**
   - Keep `"charger"` unigrams intact (do not collapse `"on the charger"` away from `"charger"`) and add a slow-charging regex (`(on\s+(?:the\s+)?charger|plugged\s+in).{0,40}(?:only\s+at|still\s+at)\s*\d+%`).

---

## 3. Audit of the `41` Flagged Records (`battery_flagged_for_review.csv`)

All `41` flagged records were inspected (`14` `unexpected_shutdown`, `8` `overheating`, `7` `charging_issue`, `6` `battery_drain`, `3` `battery_health`, `2` `other_battery`, `1` `not_battery`). Below is the prioritized triage recommendation for human reviewers (**none auto-added**):

### Tier 1 — High-Value Minority-Class Candidates Worth Immediate Human Review (`11` rows)

| `customer_tweet_id` | Provisional Label | Why High-Value for Next Training Set | Human Review Decision Needed |
|:---|:---|:---|:---|
| **`2484290`** | `other_battery` | Explicit `#BatteryBulge` + chassis bulge (safety-flagged). Directly adds a rare physical bulging example to `other_battery` (`5` → `6+`). | Confirm primary label `other_battery` vs. `overheating`. |
| **`235271`**, **`300083`**, **`437440`**, **`375850`** | `charging_issue` | Real charging-port / cable / drain-while-charging / broken-charger examples (`300083`, `437440`, `235271`, `375850`). | Confirm `charging_issue` as primary label (vs. `battery_drain` or `not_battery`). |
| **`481817`**, **`481857`**, **`127650`** | `charging_issue` | Hardware/safety charging-port defects (smoking port, burnt smell, current felt while charging). | Confirm safety review & `charging_issue` vs. `overheating`. |
| **`177860`**, **`25318`**, **`962621`** | `unexpected_shutdown` | Cleanest shutdown examples among the 14 flagged: `177860` (`98%` shutdown — only `product_type` `iPad`/`iPhone` needs confirmation), `25318` (*"sudden shutdown"*), `962621` (*"shut down a dozen times a day"*). | Confirm `177860` `product_type` and accept `25318`/`962621` as `unexpected_shutdown` if sudden OS/power shutdowns qualify without explicit %. |

### Tier 2 — Useful Disambiguation Candidates Worth Human Review (`17` rows)
- **Unexpected shutdown vs. OS crash (`5` best candidates from Part 2):** `631850` (*"Random shutdowns, screen going black... + non-existent battery life"*), `781858` (*"shutdown by it self"*), `900429` (*"suddenly restart and sone times shutdown"*), `50615`, `323824`. Review whether post-update crashes without explicit battery % belong in `unexpected_shutdown` or `not_battery`.
- **Battery health vs. drain/charging (`3` rows):** `505048` (Mac `*Service Battery*` + won't charge), `619392` (*"check my battery health... losing charge quickly"*), `1003869` (*"drains too fast. Is there a way to check battery health?"*). Reviewing `619392` and `1003869` will directly help separate `battery_health` from `battery_drain` (fixing the `2003222` regression!).
- **Dual drain + overheating (`9` rows):** `571839` (safety-flagged + 20% drain in <2 min), `617239` (Apple Watch overheating on charger), `513656`, `546668`, `2843880`, `164176`, `234416`, `300118`, `346757`.

### Tier 3 — Low-Priority / Keep Excluded Unless Thread Context Exists (`13` rows)
- **Incomplete thread context (`3` rows):** `517201` (symptom unstated), `2784641` (references prior thread for swelling), `277436` (*"re heat pizza... on 55%"* without baseline). Keep excluded unless parent tweet is retrieved.
- **Ambiguous update freeze/crash (`6` rows):** `228254`, `365661`, `620031` (purple screen), `659507`, `6832`, `1072709`. Keep excluded or route to `not_battery` if OS freezes dominate.
- **Multi-complaint drain + crashes / safety hyperbole (`4` rows):** `37652`, `1905455`, `309968`, and `312921` (`#isitgoingtoexplode`).

---

## 4. Recommended Next Execution Sequence

1. Human reviewer adjudicates **Tier 1 (`11` rows)** and **Tier 2 (`17` rows)** in `data/processed/apple/battery_flagged_for_review.csv`.
2. Collect `+20` new `other_battery` (swelling/bulging/erratic %) and `+25` new `charging_issue` (accessory/LED/slow-charging/port) examples from the unreviewed `apple_support_pairs.csv` / `battery_candidates.csv` pool.
3. Move `BatteryTextPreprocessor` and `DomainFeatureExtractor` into `src/ml/`, fix `on_charger` unigram retention + slow-charge regex + health-vs-drain disambiguation, wrap `LinearSVC` in `CalibratedClassifierCV`, and re-evaluate on the unchanged `53`-row test set (and separately track impact of the 3 approved test-audit labels `382413`, `109032`, `149986`).
