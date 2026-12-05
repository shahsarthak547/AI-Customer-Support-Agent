
import pandas as pd

DATA_PATH = "data/raw/twcs.csv"

# First pass: collect customer tweet IDs referenced by AppleSupport.
customer_ids = set()
support_count = 0

for chunk in pd.read_csv(DATA_PATH, chunksize=200_000):
    apple = chunk[
        chunk["author_id"].astype(str).str.lower()
        == "applesupport"
    ]

    support_count += len(apple)

    parent_ids = apple["in_response_to_tweet_id"].dropna()

    customer_ids.update(
        parent_ids.astype("int64").tolist()
    )

print("AppleSupport outgoing tweets:", support_count)
print("Referenced parent tweet IDs:", len(customer_ids))

# Second pass: find the actual customer messages.
customer_messages = []

for chunk in pd.read_csv(DATA_PATH, chunksize=200_000):
    ids = pd.to_numeric(chunk["tweet_id"], errors="coerce")

    matched = chunk[
        ids.isin(customer_ids)
        & (chunk["inbound"] == True)
    ]

    customer_messages.extend(
        matched[["tweet_id", "text"]].to_dict("records")
    )

print("\nCustomer messages found:", len(customer_messages))

print("\nSAMPLE CUSTOMER MESSAGES")

for item in customer_messages[:10]:
    print("-" * 70)
    print("Tweet ID:", item["tweet_id"])
    print("Message:", item["text"])
