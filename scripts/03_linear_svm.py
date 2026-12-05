"""Member B: tune and interpret a linear SVM on the validation split.

Run python scripts/03_linear_svm.py --task binary and repeat with --task multi.
The script tunes only on the held-out validation split and never reads the
official test file.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ids_svm import config as C
from ids_svm.data import train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import make_model


C_VALUES = (0.001, 0.01, 0.1, 1, 10)
CLASS_WEIGHTS = (None, "balanced")
TOP_FEATURES = 15


def weight_label(class_weight) -> str:
    return "None" if class_weight is None else str(class_weight)


def plot_c_sweep(sweep: pd.DataFrame, task: str, quick: bool) -> Path:
    """Save the slide-ready macro-F1-versus-C validation figure."""
    plot_data = sweep.copy()
    plot_data["class_weight"] = plot_data["class_weight"].fillna("None")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for class_weight, group in plot_data.groupby("class_weight", sort=False):
        group = group.sort_values("C")
        ax.plot(
            group["C"], group["macro_f1"], marker="o", linewidth=2,
            label=f"class_weight={class_weight}",
        )
    ax.set_xscale("log")
    ax.set_xticks(C_VALUES)
    ax.set_xticklabels([str(value) for value in C_VALUES])
    score_min, score_max = sweep["macro_f1"].min(), sweep["macro_f1"].max()
    padding = max(0.002, 0.2 * (score_max - score_min))
    ax.set_ylim(max(0, score_min - padding), min(1, score_max + padding))
    ax.set_xlabel("Penalty parameter C (log scale)")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title(f"Linear SVM validation sweep ({task})")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(title="Class weighting", loc="lower left")
    fig.tight_layout()

    suffix = "_quick" if quick else ""
    path = C.FIG_DIR / f"linear_svm_macro_f1_vs_c_{task}{suffix}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def save_top_weights(model, best: pd.Series, quick: bool) -> Path:
    """Save features that most decrease/increase the binary attack score.

    Positive coefficients push the binary prediction toward label 1 (attack);
    negative coefficients push it toward label 0 (normal).
    """
    names = model[0].get_feature_names_out()
    weights = pd.Series(model[-1].coef_.ravel(), index=names, name="weight")
    negative = weights.nsmallest(TOP_FEATURES).rename_axis("feature").reset_index()
    negative["direction"] = "toward_normal"
    positive = weights.nlargest(TOP_FEATURES).rename_axis("feature").reset_index()
    positive["direction"] = "toward_attack"
    table = pd.concat([negative, positive], ignore_index=True)
    table.insert(0, "rank_within_direction", list(range(1, TOP_FEATURES + 1)) * 2)
    table["selected_C"] = best["C"]
    table["selected_class_weight"] = best["class_weight"]

    suffix = "_quick" if quick else ""
    path = C.TABLE_DIR / f"linear_svm_top_weights_binary{suffix}.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    plot_top_weights(table, quick)
    return path


def plot_top_weights(weights: pd.DataFrame, quick: bool) -> Path:
    """Save a readable coefficient chart for the binary-model interpretation slide."""
    normal = weights.loc[weights["direction"].eq("toward_normal")].head(10)
    attack = weights.loc[weights["direction"].eq("toward_attack")].head(10)
    display = pd.concat([normal, attack]).sort_values("weight")
    labels = display["feature"].str.removeprefix("num__").str.removeprefix("cat__")
    colors = display["direction"].map(
        {"toward_normal": "#4C78A8", "toward_attack": "#E45756"}
    )

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(labels, display["weight"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Linear SVM coefficient")
    ax.set_title("Strongest binary linear-SVM feature weights")
    ax.text(0.01, 0.01, "Blue: toward normal   Red: toward attack",
            transform=ax.transAxes, fontsize=9, va="bottom")
    fig.tight_layout()

    suffix = "_quick" if quick else ""
    path = C.FIG_DIR / f"linear_svm_top_weights_binary{suffix}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def run(task: str, quick: bool) -> pd.DataFrame:
    Xtr, Xva, ytr, yva = train_val(task, quick)
    rows = []
    fitted_models = {}

    for class_weight in CLASS_WEIGHTS:
        for c_value in C_VALUES:
            model = make_model(
                Xtr,
                LinearSVC(
                    C=c_value, class_weight=class_weight, dual="auto",
                    max_iter=5000, random_state=C.SEED,
                ),
            )
            fit_seconds = timed_fit(model, Xtr, ytr)
            result = metrics(yva, model.predict(Xva), scores_of(model, Xva))
            row = {
                "script": "03_linear_svm",
                "task": task,
                "model": "linear_svm",
                "params": f"C={c_value};class_weight={class_weight}",
                "C": c_value,
                "class_weight": weight_label(class_weight),
                "n_train": len(ytr),
                "n_validation": len(yva),
                "fit_sec": round(fit_seconds, 2),
                **result,
            }
            log_result(row)
            rows.append(row)
            fitted_models[(c_value, weight_label(class_weight))] = model
            print(
                f"C={c_value:<6} class_weight={weight_label(class_weight):<8} "
                f"macro_f1={result['macro_f1']:.4f} fit={fit_seconds:.1f}s"
            )

    sweep = pd.DataFrame(rows)
    suffix = "_quick" if quick else ""
    sweep_path = C.TABLE_DIR / f"linear_svm_c_sweep_{task}{suffix}.csv"
    sweep.to_csv(sweep_path, index=False)
    print(f"wrote {sweep_path}")
    plot_c_sweep(sweep, task, quick)

    # Pick strictly from validation data; prefer smaller C only after score ties.
    best = sweep.sort_values(
        ["macro_f1", "balanced_acc", "C"], ascending=[False, False, True]
    ).iloc[0]
    best_path = C.TABLE_DIR / f"linear_svm_best_validation_{task}{suffix}.csv"
    best.to_frame().T.to_csv(best_path, index=False)
    print(f"best validation configuration: {best['params']}")
    print(f"wrote {best_path}")

    if task == "binary":
        save_top_weights(fitted_models[(best["C"], best["class_weight"])], best, quick)
    return sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["binary", "multi"], default="binary")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.task, args.quick)


if __name__ == "__main__":
    main()
