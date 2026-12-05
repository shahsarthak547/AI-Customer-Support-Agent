
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "data/processed/apple/battery_candidates_audited.csv"
)

OUTPUT_PATH = Path(
    "data/processed/apple/battery_manual_review.csv"
)

df = pd.read_csv(INPUT_PATH)

categories = [
    "battery_drain",
    "charging_issue",
    "battery_health",
    "unexpected_shutdown",
    "low_power_mode",
    "overheating",
    "battery_replacement",
]

samples = []

# Select 15 examples from each category.
for category in categories:
    subset = df[df[category] == True]

    sample = subset.sample(
        n=min(15, len(subset)),
        random_state=42
    )

    samples.append(sample)

# Also inspect 20 examples that matched no sub-intent.
unmatched = df[
    df["matched_categories"].fillna("") == ""
]

if len(unmatched) > 0:
    samples.append(
        unmatched.sample(
            n=min(20, len(unmatched)),
            random_state=42
        )
    )

review = pd.concat(samples).drop_duplicates(
    subset=["customer_tweet_id"]
).copy()

# Add fields for manual annotation.
review["human_primary_label"] = ""
review["human_secondary_labels"] = ""
review["product_type"] = ""
review["is_genuine_battery_issue"] = ""
review["review_notes"] = ""

columns = [
    "customer_tweet_id",
    "customer_text",
    "support_text",
    "matched_categories",
    "human_primary_label",
    "human_secondary_labels",
    "product_type",
    "is_genuine_battery_issue",
    "review_notes",
]

review = review[columns]

review.to_csv(OUTPUT_PATH, index=False)

print("Review sample created:", len(review))
print("Saved to:", OUTPUT_PATH)

print("\nCandidate category distribution:")
print(review["matched_categories"].value_counts().head(20))
