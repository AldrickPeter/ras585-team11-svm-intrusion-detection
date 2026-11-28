"""Owner: Member D. Error analysis on the saved TEST predictions from script 05.
Focus: which (minority) attack families are missed, and what the false alarms look like.
Run: python scripts/06_error_analysis.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from ids_svm import config as C

# --- Binary task: detection rate per attack family ("does the detector catch Worms?")
p = C.PRED_DIR / "test_predictions_binary.csv"
if p.exists():
    df = pd.read_csv(p)
    pred_cols = [c for c in df if c.startswith("pred_")]
    attacks = df[df["label"] == 1]
    det = attacks.groupby("attack_cat")[pred_cols].mean()          # recall per family
    det.insert(0, "n_test", attacks["attack_cat"].value_counts())
    det.sort_values("n_test").to_csv(C.TABLE_DIR / "binary_detection_rate_by_family.csv")
    print(det.sort_values("n_test").round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    for c in [c for c in df if c.startswith("score_")]:
        prec, rec, _ = precision_recall_curve(df["label"], df[c])
        ax.plot(rec, prec, label=c.removeprefix("score_"))
    ax.set_xlabel("attack recall")
    ax.set_ylabel("attack precision")
    ax.set_title("Precision-recall on test (binary)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "pr_curves_binary_test.png", dpi=200)

# --- Multiclass task: per-class recall across models, sorted by class size
p = C.PRED_DIR / "test_predictions_multi.csv"
if p.exists():
    df = pd.read_csv(p)
    pred_cols = [c for c in df if c.startswith("pred_")]
    rec = pd.DataFrame({c: (df[c] == df["attack_cat"]).groupby(df["attack_cat"]).mean()
                        for c in pred_cols})
    rec.insert(0, "n_test", df["attack_cat"].value_counts())
    rec.sort_values("n_test").to_csv(C.TABLE_DIR / "multi_recall_by_class.csv")
    print(rec.sort_values("n_test").round(3).to_string())

# TODO(Member D): most common confusions (e.g. DoS vs Exploits), false alarms by
# service/proto, class_weight=None vs 'balanced' comparison on minority recall,
# threshold choice for a target false-alarm rate (e.g. 1%).
