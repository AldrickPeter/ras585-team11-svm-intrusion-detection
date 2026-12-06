"""Owner: Member A (lead). Exploratory figures for the data-description slides.
Uses the TRAIN file only. Run: python scripts/01_eda.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ids_svm import config as C
from ids_svm.data import load

df = load("train")

# 1. Class balance (log scale shows the minority attack families).
counts = df[C.TARGET_MULTI].value_counts()
fig, ax = plt.subplots(figsize=(7, 4))
counts.plot.barh(ax=ax)
ax.set_xscale("log")
ax.set_xlabel("records (log scale)")
ax.set_title("UNSW-NB15 training set after deduplication: class balance")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "eda_class_balance.png", dpi=200)

# 2. Skew of numeric features (justifies the log1p transform).
num = df.select_dtypes("number").drop(columns=["id", C.TARGET_BINARY])
skew = num.skew().sort_values(ascending=False)
skew.to_csv(C.TABLE_DIR / "eda_feature_skew.csv", header=["skew"])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
col = skew.index[0]
axes[0].hist(num[col], bins=60)
axes[0].set_title(f"{col} (raw)")
axes[1].hist(np.log1p(num[col].clip(lower=0)), bins=60)
axes[1].set_title(f"{col} (log1p)")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "eda_log_transform.png", dpi=200)

# 3. Categorical cardinality (drives one-hot width).
for c in C.CATEGORICAL_COLS:
    print(f"{c}: {df[c].nunique()} levels; top 5 = {df[c].value_counts().head().to_dict()}")

# TODO(Member A): correlation heatmap of numeric features, PCA/t-SNE 2D view of a
# subsample coloured by class (shows why linear vs kernel matters).
print("figures written to", C.FIG_DIR)
