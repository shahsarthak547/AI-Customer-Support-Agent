import pandas as pd, json, os, sys

base = r'C:/Users/Sarthak J. Shah/Desktop/HIVER-AGENT/data/processed/apple'
consolidated_path = os.path.join(base, 'battery_manual_review_consolidated.csv')
qa_path = os.path.join(base, 'battery_manual_review_consolidated_QA.csv')
log_path = os.path.join(base, 'battery_semantic_qa_corrections.csv')
report_path = os.path.join(base, 'battery_semantic_qa_report.json')

# Load data
try:
    df = pd.read_csv(consolidated_path)
except Exception as e:
    print(f'Failed to read consolidated CSV: {e}')
    sys.exit(1)

orig_df = df.copy()

# Mapping of tweet_id to field updates
corrections = {
    745: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    1761: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    2628: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    4871: {'human_primary_label': 'unexpected_shutdown', 'is_genuine_battery_issue': 'yes'},
    4912: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    6917: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    11630: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    15321: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    33413: {'human_primary_label': 'battery_drain', 'is_genuine_battery_issue': 'yes'},
    334137: {'human_primary_label': 'overheating', 'is_genuine_battery_issue': 'yes'},
    396134: {'human_primary_label': 'overheating', 'is_genuine_battery_issue': 'yes'},
    539846: {'human_primary_label': 'battery_drain', 'human_secondary_labels': 'overheating', 'is_genuine_battery_issue': 'yes'},
    # product type fixes
    23077: {'product_type': 'iPhone'},
    334524: {'product_type': 'iPhone'},
    338620: {'product_type': 'iPhone'},
}

log_entries = []
for tid, changes in corrections.items():
    mask = df['customer_tweet_id'] == tid
    if not mask.any():
        # tweet id not found, skip
        continue
    for field, new_val in changes.items():
        old_val = df.loc[mask, field].iloc[0]
        # Normalize NaN to empty string for comparison
        old_norm = '' if pd.isna(old_val) else str(old_val)
        if old_norm != str(new_val):
            df.loc[mask, field] = new_val
            log_entries.append({
                'customer_tweet_id': tid,
                'field': field,
                'old': old_norm,
                'new': new_val,
                'customer_text': df.loc[mask, 'customer_text'].iloc[0],
                'reason': 'Semantic QA correction based on user guidance'
            })

# Save corrected dataset
df.to_csv(qa_path, index=False)
# Save log of changes
log_df = pd.DataFrame(log_entries)
log_df.to_csv(log_path, index=False)

# Distribution report
before = orig_df['human_primary_label'].value_counts().to_dict()
after = df['human_primary_label'].value_counts().to_dict()
report = {
    'before_distribution': before,
    'after_distribution': after,
    'rows_reviewed': len(corrections),
    'corrections_made': len(log_entries),
    'unresolved_cases': []
}
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)

print('Semantic QA corrections applied successfully')

