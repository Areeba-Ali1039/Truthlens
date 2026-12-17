# Roll No. 62 - Task 1 (Steps 1.5-1.6): build the dataset, target, and split.
# Run:  python src/prepare_data.py
import hashlib
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import *

# ---- 1. Load the two RAGTruth files and join them on source_id ----------
responses = pd.DataFrame(json.loads(l) for l in open(RAW_RESPONSES, encoding="utf-8"))
sources = pd.DataFrame(json.loads(l) for l in open(RAW_SOURCES, encoding="utf-8"))
# Data2txt references are JSON objects; turn everything into plain text
sources["reference"] = sources["source_info"].apply(
    lambda x: x if isinstance(x, str) else json.dumps(x))
sources = sources[["source_id", "task_type", "source", "reference"]]
df = responses.merge(sources, on="source_id", how="left")

# ---- 2. Target: 1 = at least one annotated hallucination, 0 = none -------
df["label"] = df["labels"].apply(lambda l: 1 if len(l) > 0 else 0)
df["n_spans"] = df["labels"].apply(len)      # kept ONLY for analysis, never a feature

# ---- 3. Clean ------------------------------------------------------------
print("rows loaded:", len(df))
df = df[df["quality"] == "good"]             # drop truncated / refusal rows
df = df.drop_duplicates(subset=["source_id", "response"])
df = df.dropna(subset=["response", "reference"])
print("rows after cleaning:", len(df))
print("class balance:\n", df["label"].value_counts())

# ---- 4. Group-aware 70/15/15 split ---------------------------------------
# Several responses answer the same source (same source_id). Keeping a source
# in only ONE split stops near-copies leaking from train into test.
keep = ["id", "source_id", "task_type", "source", "model", "temperature",
        "reference", "response", "label", "n_spans"]
df = df[keep].reset_index(drop=True)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
dev_idx, test_idx = next(gss.split(df, groups=df["source_id"]))
dev, test = df.iloc[dev_idx], df.iloc[test_idx]

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
tr_idx, va_idx = next(gss2.split(dev, groups=dev["source_id"]))
train, val = dev.iloc[tr_idx], dev.iloc[va_idx]

for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name}: {len(part)} rows, {part['label'].mean():.3f} hallucinated, "
          f"{part['source_id'].nunique()} sources")

# no source may appear in two splits
assert not set(train.source_id) & set(val.source_id)
assert not set(train.source_id) & set(test.source_id)
assert not set(val.source_id) & set(test.source_id)

train.to_csv(TRAIN_CSV, index=False)
val.to_csv(VAL_CSV, index=False)
test.to_csv(TEST_CSV, index=False)

# ---- 5. Step 3.1: SHA-256 of the sealed test file ------------------------
digest = hashlib.sha256(open(TEST_CSV, "rb").read()).hexdigest()
TEST_HASH.write_text(digest)
print("SHA-256 of sealed test file:", digest)
