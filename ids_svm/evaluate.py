"""Shared metrics + result logging so every script reports the same columns."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from . import config as C


def timed_fit(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t0


def scores_of(model, X):
    """Continuous score for ROC/PR (decision_function works for SVMs without probability=True)."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else p
    return None


def metrics(y_true, y_pred, scores=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    if len(np.unique(y_true)) == 2 and set(np.unique(y_true)) <= {0, 1}:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        m.update({
            "attack_precision": precision_score(y_true, y_pred, zero_division=0),
            "attack_recall": recall_score(y_true, y_pred, zero_division=0),
            "false_alarm_rate": fp / (fp + tn) if (fp + tn) else np.nan,
        })
        if scores is not None and np.ndim(scores) == 1:
            m["roc_auc"] = roc_auc_score(y_true, scores)
            m["pr_auc"] = average_precision_score(y_true, scores)
    return m


def per_class(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def log_result(row: dict, name: str = "experiments.csv") -> Path:
    """Append one experiment row to results/tables/<name>.

    Rows from different scripts carry different keys (e.g. n_support only for SVC), so the
    row is aligned to the file's existing header; if it brings new columns, the file is
    rewritten with the union of columns. A plain append would shift values under the
    wrong headings."""
    path = C.TABLE_DIR / name
    df = pd.DataFrame([row])
    if not path.exists():
        df.to_csv(path, index=False)
        return path
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if set(df.columns) <= set(header):
        df.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)
    else:
        pd.concat([pd.read_csv(path), df], ignore_index=True).to_csv(path, index=False)
    return path


def plot_confusion(y_true, y_pred, labels, title, fname):
    fig, ax = plt.subplots(figsize=(7, 6) if len(labels) > 2 else (4, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, normalize="true",
                                            values_format=".2f", ax=ax, colorbar=False,
                                            xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, dpi=200)
    plt.close(fig)
