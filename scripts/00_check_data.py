"""Owner: Member A (lead). Sanity-check the raw data and write the data-description tables.
Run: python scripts/00_check_data.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ids_svm import config as C
from ids_svm.data import dedupe, load

raw = {s: load(s, dedup=False) for s in ("train", "test")}
feat = [c for c in raw["train"].columns if c not in C.DROP_COLS + [C.TARGET_BINARY, C.TARGET_MULTI]]

rows, summary = [], []
for split, df in raw.items():
    dd = dedupe(df)
    # Same features, different label: no classifier can get all of these right.
    conflicts = dd[dd.duplicated(subset=feat, keep=False)]
    n_conf = len(conflicts.drop_duplicates(subset=feat))
    print(f"\n=== {split}: {len(df):,} rows x {df.shape[1]} cols")
    print(f"missing values: {int(df.isna().sum().sum())}")
    print(f"exact duplicates (ignoring id): {len(df) - len(dd):,} -> {len(dd):,} unique rows")
    print(f"feature vectors with conflicting labels: {n_conf:,}")
    summary.append({"split": split, "rows_raw": len(df), "rows_unique": len(dd),
                    "duplicates": len(df) - len(dd), "label_conflicts": n_conf})
    counts = pd.DataFrame({"raw": df[C.TARGET_MULTI].value_counts(),
                           "unique": dd[C.TARGET_MULTI].value_counts()})
    for cls, r in counts.iterrows():
        rows.append({"split": split, "class": cls, "count_raw": r["raw"],
                     "count_unique": r["unique"], "share_raw": r["raw"] / len(df)})
    print(counts.to_string())

# How many test rows also appear (same features) in the deduplicated training data?
train_keys = set(map(tuple, dedupe(raw["train"])[feat].astype(str).values))
test_keys = raw["test"][feat].astype(str).apply(tuple, axis=1)
overlap = int(test_keys.isin(train_keys).sum())
print(f"\ntest rows whose feature vector also appears in train: {overlap:,} "
      f"({overlap / len(raw['test']):.1%})")
summary.append({"split": "test_in_train_overlap", "rows_raw": overlap})

pd.DataFrame(rows).to_csv(C.TABLE_DIR / "class_balance.csv", index=False)
pd.DataFrame(summary).to_csv(C.TABLE_DIR / "data_quality.csv", index=False)
print(f"\nwrote class_balance.csv and data_quality.csv to {C.TABLE_DIR}")
print(f"DEDUPE_TRAIN = {C.DEDUPE_TRAIN} (set in ids_svm/config.py)")
