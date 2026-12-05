"""Member D: summarize saved test predictions or run validation-only studies."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ids_svm import config as C
from ids_svm.data import train_val
from ids_svm.evaluate import metrics, scores_of
from ids_svm.preprocess import make_model


def save_table(table, name, *, index=False):
    path = C.TABLE_DIR / f"{name}.csv"
    table.to_csv(path, index=index)
    print(f"wrote {path}")


def save_figure(fig, name):
    path = C.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def recall_by_class(correct, actual, support_name):
    grouped = correct.groupby(actual, observed=True)
    recall = grouped.mean()
    recall.insert(0, support_name, grouped.size())
    return recall.sort_values(support_name)


def analyze_binary(df, pred_cols):
    attacks = df.loc[df["label"].eq(1)]
    detection = recall_by_class(attacks[pred_cols].eq(1), attacks["attack_cat"], "n_test")
    save_table(detection, "binary_detection_rate_by_family", index=True)

    normals = df.loc[df["label"].eq(0)]
    for feature in ("service", "proto"):
        if feature not in normals:
            print(f"Skipped false alarms by {feature}: column missing from binary predictions.",
                  file=sys.stderr)
            continue
        alarms = normals[pred_cols].eq(1).groupby(normals[feature], dropna=False)
        counts = alarms.sum().melt(ignore_index=False, var_name="model", value_name="false_alarms")
        counts = counts.join(alarms.size().rename("n_normal")).reset_index()
        counts["model"] = counts["model"].str.removeprefix("pred_")
        counts["false_alarm_rate"] = counts["false_alarms"] / counts["n_normal"]
        counts = counts.sort_values(["model", "false_alarms", "n_normal"],
                                    ascending=[True, False, False])
        save_table(counts, f"binary_false_alarms_by_{feature}")

    score_cols = [col for col in df if col.startswith("score_")]
    if not score_cols or len(attacks) == 0 or len(normals) == 0:
        print("Skipped test PR curves: scores and both binary labels are required.", file=sys.stderr)
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for col in score_cols:
        precision, recall, _ = precision_recall_curve(df["label"], df[col])
        ap = average_precision_score(df["label"], df[col])
        ax.step(recall, precision, where="pre", label=f"{col.removeprefix('score_')} (AP {ap:.3f})")
    prevalence = df["label"].mean()
    ax.axhline(prevalence, color="gray", linestyle="--",
               label=f"Attack prevalence ({prevalence:.1%})")
    ax.set(xlabel="Attack recall", ylabel="Attack precision", ylim=(0, 1.03),
           title="Precision–recall on the binary test set")
    ax.legend(loc="lower left")
    save_figure(fig, "pr_curves_binary_test")


def analyze_multi(df, pred_cols):
    actual = df["attack_cat"]
    recall = recall_by_class(df[pred_cols].eq(actual, axis="index"), actual, "n_test")
    save_table(recall, "multi_recall_by_class", index=True)

    errors = df.melt(id_vars="attack_cat", value_vars=pred_cols, var_name="model",
                     value_name="predicted_class").rename(columns={"attack_cat": "true_class"})
    errors = errors.loc[errors["true_class"].ne(errors["predicted_class"])]
    counts = errors.groupby(["model", "true_class", "predicted_class"]).size().rename("n_errors")
    counts = counts.reset_index().join(actual.value_counts().rename("n_true"), on="true_class")
    counts["model"] = counts["model"].str.removeprefix("pred_")
    counts["share_of_true_class"] = counts["n_errors"] / counts["n_true"]
    counts = counts.sort_values(["model", "n_errors", "true_class", "predicted_class"],
                                ascending=[True, False, True, True])
    save_table(counts, "multi_confusions")


def analyze_saved_predictions():
    summaries = []
    for task, analyze in (("binary", analyze_binary), ("multi", analyze_multi)):
        path = C.PRED_DIR / f"test_predictions_{task}.csv"
        if not path.exists():
            print(f"Missing {path.name}. Use the predictions exported by Member A in step 05.",
                  file=sys.stderr)
            continue
        df = pd.read_csv(path, keep_default_na=False)
        pred_cols = [col for col in df if col.startswith("pred_")]
        if df.empty or not {"label", "attack_cat"}.issubset(df) or not pred_cols:
            raise ValueError(f"{path.name} must contain rows, label, attack_cat, and pred_* columns.")
        analyze(df, pred_cols)
        actual = df["label" if task == "binary" else "attack_cat"]
        for col in pred_cols:
            model = col.removeprefix("pred_")
            scores = df.get(f"score_{model}") if task == "binary" else None
            summaries.append({"task": task, "model": model, "n_test": len(df),
                              **metrics(actual, df[col], scores)})
    if not summaries:
        raise FileNotFoundError("No saved test predictions. Use --validation to run the training-set studies.")
    save_table(pd.DataFrame(summaries), "part_d_test_metrics")


def compare_class_weights(Xtr, Xva, ytr, yva, params, suffix):
    correct = {}
    summaries = []
    for weight in (None, "balanced"):
        model = make_model(Xtr, LinearSVC(**(params | {"class_weight": weight}),
                                         dual="auto", max_iter=5000, random_state=C.SEED))
        pred = model.fit(Xtr, ytr).predict(Xva)
        recall_col = f"recall_{weight}"
        correct[recall_col] = yva.eq(pred)
        summaries.append({"class_weight": str(weight), **metrics(yva, pred)})
    recall = recall_by_class(pd.DataFrame(correct), yva, "n_validation")
    recall["delta_recall_pp"] = 100 * (recall["recall_balanced"] - recall["recall_None"])
    save_table(recall, f"multi_class_weight_recall_validation{suffix}", index=True)
    save_table(pd.DataFrame(summaries), f"multi_class_weight_metrics_validation{suffix}")

    labels = [f"{name} (n={n:,})" for name, n in recall["n_validation"].items()]
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(recall))
    ax.barh(y - 0.18, recall["recall_None"], height=0.36, label="None")
    ax.barh(y + 0.18, recall["recall_balanced"], height=0.36, label="Balanced")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Class recall", title="Effect of class weighting on validation recall")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right")
    save_figure(fig, f"multi_class_weight_recall_validation{suffix}")


def select_threshold(y_true, scores, target_far):
    far, recall, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    eligible = np.flatnonzero(far <= target_far)
    # ROC thresholds decrease. For tied recall, keep the more conservative cutoff.
    return thresholds[eligible[np.argmax(recall[eligible])]]


def compare_thresholds(Xtr, Xva, ytr, yva, params, target_far, suffix):
    model = make_model(Xtr, LinearSVC(**params, dual="auto", max_iter=5000, random_state=C.SEED))
    model.fit(Xtr, ytr)
    scores = scores_of(model, Xva)
    threshold = select_threshold(yva, scores, target_far)
    rows = []
    for policy, cutoff, comparison, pred in (
        ("default", 0.0, ">", model.predict(Xva)),
        ("target_far", threshold, ">=", scores >= threshold),
    ):
        rows.append({"policy": policy, "threshold": cutoff, "comparison": comparison,
                     "target_far": target_far, "n_normal": int(yva.eq(0).sum()),
                     "n_attack": int(yva.eq(1).sum()), **metrics(yva, pred.astype(int), scores)})
    save_table(pd.DataFrame(rows), f"binary_threshold_validation{suffix}")


def run_validation(quick, target_far):
    spec = json.loads((C.ROOT / "configs" / "final_models.json").read_text())
    params = {task: next(item["params"] for item in spec[task] if item["type"] == "linear_svm")
              for task in ("multi", "binary")}
    suffix = "_quick" if quick else ""
    compare_class_weights(*train_val("multi", quick), params["multi"], suffix)
    compare_thresholds(*train_val("binary", quick), params["binary"], target_far, suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true",
                        help="run class-weight and threshold studies on the training-file split")
    parser.add_argument("--quick", action="store_true", help="subsample for validation studies")
    parser.add_argument("--target-far", type=float, help="validation false-alarm limit (default: 0.01)")
    args = parser.parse_args()
    if not args.validation and (args.quick or args.target_far is not None):
        parser.error("--quick and --target-far require --validation")
    target_far = 0.01 if args.target_far is None else args.target_far
    if not 0 <= target_far <= 1:
        parser.error("--target-far must be between 0 and 1")
    try:
        if args.validation:
            run_validation(args.quick, target_far)
        else:
            analyze_saved_predictions()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
