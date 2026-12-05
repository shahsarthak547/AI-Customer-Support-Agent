
import re
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "data/processed/apple/battery_candidates.csv"
)

df = pd.read_csv(INPUT_PATH)

# More specific patterns for preliminary categorization.
CATEGORIES = {
    
    "battery_drain": [
        r"\bbattery life\b",
        r"\bbattery drain(?:ing)?\b",
        r"\bbattery dies?\b",
        r"\bbattery (?:doesn't|does not|won't|will not) last\b",
        r"\bbattery (?:lasts?|lasting) (?:only|less|just)\b",
        r"\bbattery (?:run|runs|running) out of power\b",
        r"\bbattery (?:finish|finishes|finished) (?:very )?(?:early|fast|quickly)\b",
        r"\bbattery discharge(?:s|d)?\b",
        r"\bdischarg(?:e|es|ed|ing) rapidly\b",
        r"\bdrains? (?:my |the )?(?:battery|power)\b",
        r"\bdraining (?:so|too|very|way) fast\b",
        r"\bdraining (?:my |the )?(?:battery|power)\b",
        r"\bbattery (?:is )?(?:poor|horrible|terrible|awful)\b",
        r"\b(?:100|99|90|80|70|60|50|40|30|20|10)%"
        r".{0,35}\b(?:battery|power|minutes?|hours?)\b",
        r"\b(?:battery|power)\b.{0,40}"
        r"\b(?:last|die|dying|drain|draining|decrease|decreasing)\b",
        r"\b(?:die|dying|dead)\b.{0,35}"
        r"\b(?:battery|charge|power)\b",
    ],


    
    "charging_issue": [
        r"\bnot charging\b",
        r"\bwon't charge\b",
        r"\bwill not charge\b",
        r"\bcharging port\b",
        r"\bcharging cable\b",
        r"\bcharger\b",
        r"\bcharging icon\b",
        r"\bplug(?:ged)? in\b",
        r"\bplugged into\b",
        r"\bnot charg(?:e|ing)\b",
        r"\b(?:charge|charging) (?:very )?(?:slowly|slow)\b",
        r"\b(?:won't|will not) stay charged\b",
        r"\bstopped charging\b",
        r"\bcharge(?:r)? (?:stopped|isn't working|is not working)\b",
        r"\b(?:losing|lose) power while charging\b",
    ],


    "battery_health": [
        r"\bbattery health\b",
        r"\bmaximum capacity\b",
        r"\bbattery capacity\b",
        r"\bbattery percentage\b",
        r"\bhealth of (?:my )?battery\b",
    ],

    "unexpected_shutdown": [
        r"\bshut(?:s|ting)? down\b",
        r"\bshut off\b",
        r"\bturn(?:s|ing)? off\b",
        r"\b(?:phone|iphone|device) died\b",
        r"\bdied at \d+\s*%",
        r"\bdying at \d+\s*%",
        r"\b(?:shut down|shut off|turned off)"
        r".{0,40}\b\d+\s*%",
        r"\b(?:died|switched off)"
        r".{0,40}\b\d+\s*%",
    ],

    "low_power_mode": [
        r"\blow power mode\b",
        r"\bbattery saver\b",
        r"\bbattery saving mode\b",
    ],

    "overheating": [
        r"\boverheat(?:s|ed|ing)?\b",
        r"\bgetting hot\b",
        r"\btoo hot\b",
        r"\bheating up\b",
        r"\bhot while charging\b",
    ],

    "battery_replacement": [
        r"\bbattery replacement\b",
        r"\breplace (?:my |the )?battery\b",
        r"\bnew battery\b",
        r"\bbattery service\b",
    ],
}

text = df["customer_text"].fillna("").str.lower()

category_counts = {}

for category, patterns in CATEGORIES.items():
    combined = "|".join(patterns)

    matches = text.str.contains(
        combined,
        regex=True,
        na=False
    )

    category_counts[category] = matches.sum()
    df[category] = matches

print("PRELIMINARY SUB-INTENT COUNTS")
print("=" * 50)

for category, count in category_counts.items():
    print(f"{category:25} {count:6}")

# Multi-label candidates may belong to more than one category.
df["matched_categories"] = df.apply(
    lambda row: ", ".join(
        category
        for category in CATEGORIES
        if row[category]
    ),
    axis=1
)

unmatched = df[
    df["matched_categories"] == ""
]

print("\nUNMATCHED SAMPLE")
print("=" * 70)

for _, row in unmatched.sample(
    min(40, len(unmatched)),
    random_state=42
).iterrows():

    print("\nCUSTOMER:", row["customer_text"])
    print("SUPPORT:", row["support_text"])
print("\nUNMATCHED BATTERY CANDIDATES:")
print((df["matched_categories"] == "").sum())

OUTPUT_PATH = Path(
    "data/processed/apple/battery_candidates_audited.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved audited candidates to:", OUTPUT_PATH)

# Display examples from each category.
for category in CATEGORIES:
    examples = df[df[category]].head(5)

    print("\n" + "=" * 65)
    print("CATEGORY:", category)

    for _, row in examples.iterrows():
        print("\nCUSTOMER:", row["customer_text"])
        print("SUPPORT:", row["support_text"])
