
import pandas as pd
from pathlib import Path

PATH = Path("data/processed/apple/apple_support_pairs.csv")

df = pd.read_csv(PATH)

print("DATASET SHAPE:", df.shape)
print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE CUSTOMER-SUPPORT PAIRS:")
print(df.duplicated(
    subset=["customer_text", "support_text"]
).sum())

print("\nUNIQUE CUSTOMER MESSAGES:")
print(df["customer_tweet_id"].nunique())

print("\nCUSTOMER MESSAGES WITH MULTIPLE REPLIES:")
reply_counts = df.groupby("customer_tweet_id").size()
print((reply_counts > 1).sum())

print("\nSUPPORT REPLY LENGTH:")
print(df["support_text"].str.len().describe())

# Inspect common support response patterns.
patterns = {
    "DM / escalation": r"\b(dm|direct message|private message)\b",
    "Follow-up questions": r"\?",
    "Links": r"https?://|t\.co/",
    "Apologies": r"\b(sorry|apologize|apologies)\b",
    "Troubleshooting language": r"\b(try|check|open|tap|restart|update|reset)\b",
}

print("\nSUPPORT RESPONSE PATTERN COUNTS:")
for name, pattern in patterns.items():
    count = df["support_text"].str.contains(
        pattern, case=False, regex=True, na=False
    ).sum()
    print(f"{name}: {count}")

print("\nSAMPLE CONVERSATIONS:")
for _, row in df.sample(
    min(15, len(df)), random_state=42
).iterrows():
    print("\n" + "-" * 70)
    print("CUSTOMER:", row["customer_text"])
    print("SUPPORT:", row["support_text"])
