# Human Annotation Guide: Battery Intent Classifier

This guide outlines the human annotation workflow and labeling guidelines for the Apple Support battery intent classification dataset.

---

## 1. Overview & Workflow Guidelines

### Annotation Batch Structure
The 173 curated candidate examples from `battery_expansion_review.csv` have been prepared into an annotation-friendly master file and partitioned into four manageable batches:

| Batch File | Row Count | Index Range | Target Allocations |
|:---|:---:|:---:|:---|
| **Master:** `battery_expansion_annotation_batch1.csv` | **173** | 0 – 172 | Full consolidation master |
| `battery_expansion_annotation_part1.csv` | **43** | 0 – 42 | Batch 1 |
| `battery_expansion_annotation_part2.csv` | **43** | 43 – 85 | Batch 2 |
| `battery_expansion_annotation_part3.csv` | **43** | 86 – 128 | Batch 3 |
| `battery_expansion_annotation_part4.csv` | **44** | 129 – 172 | Batch 4 |

> **Note:** The files are also mirrored with explicit batch names (`battery_expansion_annotation_batch1_part1.csv` through `part4.csv`).

### Annotation Columns & Rules
1. **`customer_tweet_id`**: **DO NOT MODIFY**. This unique ID is required to safely merge completed annotations back into the training dataset.
2. **`customer_text`**: Read the raw customer text carefully to identify the customer's *primary intent*.
3. **`suggested_category`**: An advisory heuristic label. **DO NOT blindly copy this into `human_label`**.
4. **`human_label`**: **Fill this field** with exactly one of the **nine allowed labels** listed below.
5. **`genuine_battery_issue`**: Verify whether the issue is a genuine battery/power defect (`yes`) or an unrelated issue/false positive (`no`).
6. **`product_type`**: Verify device type (`iPhone`, `iPad`, `Mac`, `Apple Watch`, `AirPods`, or `Unknown`). Use `Unknown` if unspecified.
7. **`review_notes`**: Review contextual hints provided during candidate screening.
8. **`annotation_status`**: Change from `pending` to `completed` once reviewed, or `flagged` if ambiguous.

---

## 2. The Nine Allowed Intent Labels

| Label | Definition | Example Customer Texts |
|:---|:---|:---|
| **`battery_drain`** | Battery discharges abnormally fast during active use or in standby/idle mode. | • *"My battery is draining so fast, drops 15% in 3 minutes."*<br>• *"Updated to iOS 11 and battery lasts only 2 hours."*<br>• *"Battery drains overnight even when not using the phone."* |
| **`unexpected_shutdown`** | Device suddenly powers off, goes black, or restarts while displaying substantial remaining charge (>10%). | • *"My phone keeps shutting off at 40% battery."*<br>• *"Dying at 30% out of nowhere when I open the camera."*<br>• *"Phone randomly shuts down in cold weather with 60% charge."* |
| **`charging_issue`** | Physical failure or defect in the electrical charging process, charging cables, adapters, or ports. | • *"My phone won't charge when plugged into the wall."*<br>• *"Plugged in for 3 hours and only gained 5%."*<br>• *"Accessory not supported message when charging."*<br>• *"Battery percentage decreasing while plugged into charger."* |
| **`overheating`** | Device or battery runs abnormally hot, burns the hand, or triggers thermal warning screens. | • *"My iPhone is burning up while charging."*<br>• *"Phone gets extremely hot to the touch just browsing."*<br>• *"Temperature warning appeared on screen and shut it down."* |
| **`battery_health`** | Questions or concerns regarding long-term battery degradation, wear, maximum capacity %, or cycle counts. | • *"How do I check my battery health on iPhone 7?"*<br>• *"Maximum capacity dropped from 95% to 79% in two months."*<br>• *"Settings says 'Service Battery', what does this mean?"* |
| **`battery_replacement`** | Customer intent to replace, swap, or purchase a new battery, or inquiry regarding battery service pricing. | • *"How much does it cost to replace my battery at the Apple Store?"*<br>• *"I want to book an appointment to get a new battery installed."*<br>• *"Is battery replacement covered under AppleCare+?"* |
| **`low_power_mode`** | Questions or issues specifically related to the iOS Low Power Mode toggle, setting, or automated behavior. | • *"Low power mode turns off automatically at 80%."*<br>• *"Can I keep low power mode permanently enabled?"*<br>• *"Low power mode makes my phone laggy."* |
| **`other_battery`** | Physical battery anomalies (swelling/bulging/deformation), erratic percentage calibration, or non-standard battery warnings. | • *"My battery is swelling and pushing the screen out."*<br>• *"Battery bulging causing the chassis to split open."*<br>• *"Battery jumps from 100% to 20% then back to 80%."* |
| **`not_battery`** | Inquiries unrelated to battery/power (app crashes, financial fees, screens, audio, WiFi, update lag without battery symptoms). | • *"Why did iTunes charge my credit card $15?"*<br>• *"Twitter app crashes every time I open it."*<br>• *"Updated to iOS 11 and typing lag is horrible."*<br>• *"My screen touch is unresponsive and ghost touches."* |

---

## 3. Critical Label Distinctions & Boundary Decisions

To ensure consistent high-quality labeling across annotators, adhere strictly to these disambiguation rules:

### A. `battery_drain` vs. `unexpected_shutdown`
* **`battery_drain`**: The battery empties **progressively to 0%** at an accelerated rate. The phone dies because the battery reached empty.
  - *Example:* *"My battery dies after 2 hours of normal browsing."* $\rightarrow$ **`battery_drain`**.
* **`unexpected_shutdown`**: The phone cuts power **abruptly while showing remaining charge**.
  - *Example:* *"My iPhone turned off while taking a picture, but when I plugged it in it was at 45%."* $\rightarrow$ **`unexpected_shutdown`**.
* **Decision Rule:** If remaining battery percentage is explicitly mentioned (>10%) at the moment of shutdown, label as **`unexpected_shutdown`**. If the issue is simply that the battery runs out too quickly, label as **`battery_drain`**.

---

### B. `charging_issue` vs. `battery_drain`
* **`charging_issue`**: A defect in the **intake/delivery of power** into the device (charger, cable, charging port, charging speed, or failure to recognize connection).
  - *Example:* *"Charger is plugged in but the phone is not charging."* $\rightarrow$ **`charging_issue`**.
* **`battery_drain`**: High power consumption where the user complains about **how often they must recharge**.
  - *Example:* *"I have to charge my phone 3 times a day since the update."* $\rightarrow$ **`battery_drain`** (The customer is using charging frequency as a measurement of rapid battery drain).
* **Decision Rule:** Does the customer say the *charger or charging process failed*? $\rightarrow$ **`charging_issue`**. Does the customer say the *battery dies so fast they must recharge frequently*? $\rightarrow$ **`battery_drain`**.

---

### C. `overheating` vs. `other_battery`
* **`overheating`**: Any complaint whose primary symptom is **thermal** (phone boiling, burning hot, excessive heat during use or charging).
  - *Example:* *"My phone gets scorching hot while charging."* $\rightarrow$ **`overheating`**.
* **`other_battery`**: Reserved for **physical deformation** (swelling, bulging, screen lifting) or erratic calibration jumps.
  - *Example:* *"My battery expanded and popped the screen off the frame."* $\rightarrow$ **`other_battery`**.
* **Decision Rule:** Pure heat complaints $\rightarrow$ **`overheating`**. Physical structural deformity or severe calibration jumps $\rightarrow$ **`other_battery`**.

---

### D. `battery_health` vs. `battery_replacement`
* **`battery_health`**: Investigating or diagnosing **degradation, capacity %, wear level, or health status**.
  - *Example:* *"My iPhone 6s battery health is showing 78% capacity."* $\rightarrow$ **`battery_health`**.
* **`battery_replacement`**: Seeking a **new battery hardware swap, appointment, or pricing**.
  - *Example:* *"How much does Apple charge to replace my battery?"* $\rightarrow$ **`battery_replacement`**.
* **Decision Rule:** Inquiring about current battery condition/capacity $\rightarrow$ **`battery_health`**. Inquiring about buying or scheduling a physical replacement $\rightarrow$ **`battery_replacement`**.

---

### E. Battery Complaints vs. `not_battery`

#### 1. Financial "Charges" vs. Electrical Charging
* Tweets containing `"charge"`, `"charged"`, `"charging"` often refer to financial credit card transactions, billing invoices, or iTunes subscriptions.
  - *Example:* *"Why did @AppleSupport charge my debit card $10.99 for Apple Music?"* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).
  - *Example:* *"I got charged twice for an in-app purchase."* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).

#### 2. Individual App Crashes vs. Unexpected Shutdown
* If an individual application crashes or freezes, or if the customer mentions toggling a software setting "off", this is NOT a device shutdown.
  - *Example:* *"Safari crashes every time I search."* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).
  - *Example:* *"Siri can't turn off my timer."* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).
  - *Example:* *"Can't turn off WiFi in control center."* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).

#### 3. General Update Sluggishness Without Battery Symptoms
* If a customer complains that iOS 11 made their phone slow, laggy, or unresponsive, **do NOT assume a battery issue unless battery or power is explicitly stated**.
  - *Example:* *"Updated to iOS 11 and now my phone is super slow and laggy."* $\rightarrow$ **`not_battery`** (Set `genuine_battery_issue = no`).
  - *Example:* *"Updated to iOS 11, phone is sluggish AND battery drains in 1 hour."* $\rightarrow$ **`battery_drain`** (Set `genuine_battery_issue = yes`).

---

## 4. Merging Completed Annotations

Once the human review team finishes assigning labels in the four batch CSVs:
1. Verify that all 173 rows have a valid `human_label` populated.
2. Ensure `annotation_status` is updated from `pending` to `completed`.
3. Concatenate the completed batch files matching on `customer_tweet_id`.
4. Run validation checks to ensure zero null labels, zero unknown categories, and intact tweet IDs.

