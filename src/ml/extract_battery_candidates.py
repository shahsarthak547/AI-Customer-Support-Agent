
import re
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "data/processed/apple/apple_support_pairs.csv"
)

OUTPUT_PATH = Path(
    "data/processed/apple/battery_candidates.csv"
)

df = pd.read_csv(INPUT_PATH)

# Broad patterns to capture different ways customers
# describe battery-related problems.
BATTERY_PATTERNS = {
    "battery": r"\bbatter(?:y|ies)\b",
    "charging": r"\bcharg(?:e|es|ed|ing|er|ers)\b",
    "power_mode": r"\blow power mode\b",
    "battery_drain": (
        r"\b(?:drain(?:ing|ed)?|dies|dying|"
        r"dead|depleting|losing charge)\b"
    ),
    "battery_health": (
        r"\b(?:battery health|maximum capacity|"
        r"battery percentage|battery capacity)\b"
    ),
    "overheating": (
        r"\b(?:overheat(?:ing)?|overheating|"
        r"getting hot|too hot|heating up)\b"
    ),
}

# Search customer messages only.
customer_text = df["customer_text"].fillna("").str.lower()

matched = pd.Series(False, index=df.index)

print("BATTERY KEYWORD COUNTS")
print("-" * 45)

for category, pattern in BATTERY_PATTERNS.items():
    category_matches = customer_text.str.contains(
        pattern,
        regex=True,
        na=False
    )

    matched |= category_matches

    print(f"{category}: {category_matches.sum()}")

battery_df = df.loc[matched].copy()

battery_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 45)
print("TOTAL BATTERY CANDIDATES:", len(battery_df))
print(
    "PERCENTAGE OF ORIGINAL DATASET:",
    round(len(battery_df) / len(df) * 100, 2),
    "%"
)
print("SAVED TO:", OUTPUT_PATH)

print("\nSAMPLE BATTERY CONVERSATIONS")
print("-" * 70)

for _, row in battery_df.sample(
    min(30, len(battery_df)),
    random_state=42
).iterrows():

    print("\nCUSTOMER:", row["customer_text"])
    print("SUPPORT:", row["support_text"])
