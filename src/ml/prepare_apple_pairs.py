
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/twcs.csv")
OUTPUT_PATH = Path("data/processed/apple/apple_support_pairs.csv")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Pass 1: Collect AppleSupport replies and their parent tweet IDs.
support_replies = []

for chunk in pd.read_csv(DATA_PATH, chunksize=200_000):
    apple = chunk[
        chunk["author_id"].astype(str).str.lower() == "applesupport"
    ]

    apple = apple.dropna(subset=["in_response_to_tweet_id"])

    for _, row in apple.iterrows():
        support_replies.append({
            "support_tweet_id": row["tweet_id"],
            "customer_tweet_id": int(row["in_response_to_tweet_id"]),
            "support_text": row["text"],
        })

print("AppleSupport replies collected:", len(support_replies))

# Pass 2: Find the customer messages referenced by those replies.
parent_ids = {
    item["customer_tweet_id"]
    for item in support_replies
}

customer_messages = {}

for chunk in pd.read_csv(DATA_PATH, chunksize=200_000):
    ids = pd.to_numeric(chunk["tweet_id"], errors="coerce")

    matched = chunk[
        ids.isin(parent_ids)
        & (chunk["inbound"] == True)
    ]

    for _, row in matched.iterrows():
        customer_messages[int(row["tweet_id"])] = row["text"]

print("Customer messages found:", len(customer_messages))

# Pass 3: Join customer messages with AppleSupport replies.
pairs = []

for reply in support_replies:
    customer_id = reply["customer_tweet_id"]

    if customer_id not in customer_messages:
        continue

    pairs.append({
        "customer_tweet_id": customer_id,
        "support_tweet_id": reply["support_tweet_id"],
        "customer_text": customer_messages[customer_id],
        "support_text": reply["support_text"],
    })

df = pd.DataFrame(pairs)

df = df.drop_duplicates(subset=["support_tweet_id"])
df = df.dropna(subset=["customer_text", "support_text"])

df.to_csv(OUTPUT_PATH, index=False)

print("\nFinal AppleSupport conversation pairs:", len(df))
print("Saved to:", OUTPUT_PATH)

print("\nSample conversation pairs:")
for _, row in df.head(5).iterrows():
    print("\nCUSTOMER:", row["customer_text"])
    print("APPLE SUPPORT:", row["support_text"])
