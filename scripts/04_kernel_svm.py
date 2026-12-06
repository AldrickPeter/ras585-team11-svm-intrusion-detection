"""Owner: Member C. Polynomial and RBF kernel SVMs.

Exact kernel SVC is O(n^2)-O(n^3), so it is tuned on a stratified subsample
(config.KERNEL_TRAIN_SIZE) and also compared with a Nystroem RBF approximation
trained on the full training split. Scored on the VALIDATION split.

Run:
    python scripts/04_kernel_svm.py --task binary
    python scripts/04_kernel_svm.py --task binary --quick
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

from ids_svm import config as c
from ids_svm.data import subsample, train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import build_preprocessor, make_model


# ---------------------------------------------------------
# Arguments
# ---------------------------------------------------------

ap = argparse.ArgumentParser()

ap.add_argument(
    "--task",
    choices=["binary", "multi"],
    default="binary"
)

ap.add_argument(
    "--quick",
    action="store_true"
)

ap.add_argument(
    "--n",
    type=int,
    default=c.KERNEL_TRAIN_SIZE,
    help="subsample size for exact SVC"
)

ap.add_argument(
    "--jobs",
    type=int,
    default=1,
    help="grid points to fit in parallel (each SVC is single-threaded)"
)

args = ap.parse_args()


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

Xtr, Xva, ytr, yva = train_val(args.task, args.quick)

Xsub, ysub = subsample(
    Xtr,
    ytr,
    args.n
)


# ---------------------------------------------------------
# Polynomial and RBF Grid
# ---------------------------------------------------------

grid_results = []

grid = (
    [
        ("rbf", dict(C=C_value, gamma=gamma_value))
        for C_value in (0.1, 1, 10, 100)
        for gamma_value in ("scale", 0.01, 0.1, 1)
    ]
    +
    [
        (
            "poly",
            dict(
                C=C_value,
                degree=degree_value,
                coef0=1,
                gamma="scale"
            )
        )
        for C_value in (0.1, 1, 10)
        for degree_value in (2, 3, 4)
    ]
)


# Quick mode only runs a few combinations
if args.quick:
    grid = grid[:2] + grid[-2:]


# ---------------------------------------------------------
# Run exact SVM experiments
# ---------------------------------------------------------

def fit_one(kernel, params):
    """Fit and score one grid point. Each SVC uses a single core, so --jobs N runs
    N grid points side by side; results are identical to a sequential run."""
    model = make_model(
        Xsub,
        SVC(
            kernel=kernel,
            class_weight="balanced",
            cache_size=1000,
            **params
        )
    )

    secs = timed_fit(
        model,
        Xsub,
        ysub
    )

    y_pred = model.predict(Xva)

    score_values = (
        scores_of(model, Xva)
        if args.task == "binary"
        else None
    )

    m = metrics(
        yva,
        y_pred,
        score_values
    )
    return secs, m, int(model[-1].n_support_.sum())


fitted = Parallel(n_jobs=args.jobs)(
    delayed(fit_one)(kernel, params) for kernel, params in grid
)

for (kernel, params), (secs, m, n_support) in zip(grid, fitted):

    grid_results.append(
        {
            "kernel": kernel,
            "C": params["C"],
            "gamma": params.get("gamma"),
            "degree": params.get("degree"),
            "macro_f1": m["macro_f1"],
            "fit_sec": secs,
        }
    )

    log_result(
        {
            "script": "04_kernel_svm",
            "task": args.task,
            "model": f"svc_{kernel}",
            "params": ";".join(
                f"{k}={v}"
                for k, v in params.items()
            ),
            "n_train": len(ysub),
            "n_support": n_support,
            "fit_sec": round(secs, 2),
            **m,
        }
    )

    print(
        f"{kernel} {params}: "
        f"macro_f1={m['macro_f1']:.4f} "
        f"fit={secs:.1f}s"
    )


# ---------------------------------------------------------
# Nystroem approximation
# ---------------------------------------------------------

for n_comp in (300, 1000):

    model = make_pipeline(
        build_preprocessor(Xtr),

        Nystroem(
            kernel="rbf",
            n_components=n_comp,
            random_state=c.SEED
        ),

        LinearSVC(
            C=1,
            class_weight="balanced",
            dual="auto",
            max_iter=5000
        )
    )

    secs = timed_fit(
        model,
        Xtr,
        ytr
    )

    y_pred = model.predict(Xva)

    score_values = (
        scores_of(model, Xva)
        if args.task == "binary"
        else None
    )

    m = metrics(
        yva,
        y_pred,
        score_values
    )

    log_result(
        {
            "script": "04_kernel_svm",
            "task": args.task,
            "model": "nystroem_rbf_linear_svm",
            "params": f"n_components={n_comp}",
            "n_train": len(ytr),
            "fit_sec": round(secs, 2),
            **m,
        }
    )

    print(
        f"nystroem {n_comp}: "
        f"macro_f1={m['macro_f1']:.4f} "
        f"fit={secs:.1f}s"
    )


# ---------------------------------------------------------
# RBF Heatmap
# ---------------------------------------------------------

results_df = pd.DataFrame(grid_results)

rbf_df = results_df[
    results_df["kernel"] == "rbf"
].copy()


# Only make the heatmap with the FULL grid.
# Quick mode does not contain enough combinations
# for a useful heatmap.
if not args.quick and not rbf_df.empty:

    heatmap_data = rbf_df.pivot(
        index="C",
        columns="gamma",
        values="macro_f1"
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    im = ax.imshow(
        heatmap_data.values,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(heatmap_data.columns))
    )

    ax.set_xticklabels(
        heatmap_data.columns
    )

    ax.set_yticks(
        range(len(heatmap_data.index))
    )

    ax.set_yticklabels(
        heatmap_data.index
    )

    ax.set_xlabel("Gamma")
    ax.set_ylabel("C")

    ax.set_title(
        "RBF SVM Validation Macro-F1"
    )

    for i in range(
        len(heatmap_data.index)
    ):
        for j in range(
            len(heatmap_data.columns)
        ):

            ax.text(
                j,
                i,
                f"{heatmap_data.iloc[i, j]:.4f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Macro-F1"
    )

    fig.tight_layout()

    output_path = (
        c.FIG_DIR /
        f"rbf_heatmap_{args.task}.png"
    )

    fig.savefig(
        output_path,
        dpi=300
    )

    plt.close(fig)

    print(
        f"saved heatmap to {output_path}"
    )


# ---------------------------------------------------------
# Learning Curve / Scalability Experiment
# ---------------------------------------------------------

# Use the best RBF parameters found by the grid above (validation macro-F1).
# Falls back to C=10, gamma=0.1 when the grid has no RBF rows (e.g. --quick).
best_rbf_C, best_rbf_gamma = 10, 0.1
if not rbf_df.empty and not args.quick:
    _best = rbf_df.sort_values("macro_f1", ascending=False).iloc[0]
    best_rbf_C, best_rbf_gamma = _best["C"], _best["gamma"]
print(f"learning curve uses RBF C={best_rbf_C}, gamma={best_rbf_gamma}")

# Training sample sizes to compare.
learning_sizes = [2000, 5000, 10000, 20000, 40000]

learning_results = []

print("\n=== RBF Learning Curve ===")

for n_train in learning_sizes:

    # Take a stratified subsample of the training data.
    X_lc, y_lc = subsample(
        Xtr,
        ytr,
        n_train
    )

    # Build RBF SVM using the best parameters.
    model = make_model(
        X_lc,
        SVC(
            kernel="rbf",
            C=best_rbf_C,
            gamma=best_rbf_gamma,
            class_weight="balanced",
            cache_size=1000
        )
    )

    # Measure training time.
    secs = timed_fit(
        model,
        X_lc,
        y_lc
    )

    # Evaluate on the same validation split.
    y_pred = model.predict(Xva)

    score_values = (
        scores_of(model, Xva)
        if args.task == "binary"
        else None
    )

    m = metrics(
        yva,
        y_pred,
        score_values
    )

    learning_results.append(
        {
            "n_train": n_train,
            "macro_f1": m["macro_f1"],
            "fit_sec": secs,
        }
    )

    print(
        f"n={n_train}: "
        f"macro_f1={m['macro_f1']:.4f} "
        f"fit={secs:.1f}s"
    )


# ---------------------------------------------------------
# Save Learning Curve Results
# ---------------------------------------------------------

learning_df = pd.DataFrame(
    learning_results
)

learning_csv = (
    c.TABLE_DIR /
    f"rbf_learning_curve_{args.task}.csv"
)

learning_df.to_csv(
    learning_csv,
    index=False
)

print(
    f"saved learning curve data to {learning_csv}"
)


# ---------------------------------------------------------
# Plot 1: Training Size vs Macro-F1
# ---------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    learning_df["n_train"],
    learning_df["macro_f1"],
    marker="o"
)

ax.set_xlabel(
    "Training Samples"
)

ax.set_ylabel(
    "Validation Macro-F1"
)

ax.set_title(
    "RBF SVM Learning Curve"
)

ax.grid(
    True,
    alpha=0.3
)

fig.tight_layout()

output_path = (
    c.FIG_DIR /
    f"rbf_learning_curve_{args.task}.png"
)

fig.savefig(
    output_path,
    dpi=300
)

plt.close(fig)

print(
    f"saved learning curve to {output_path}"
)


# ---------------------------------------------------------
# Plot 2: Training Size vs Fit Time
# ---------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    learning_df["n_train"],
    learning_df["fit_sec"],
    marker="o"
)

ax.set_xlabel(
    "Training Samples"
)

ax.set_ylabel(
    "Fit Time (seconds)"
)

ax.set_title(
    "RBF SVM Training Time"
)

ax.grid(
    True,
    alpha=0.3
)

fig.tight_layout()

output_path = (
    c.FIG_DIR /
    f"rbf_fit_time_{args.task}.png"
)

fig.savefig(
    output_path,
    dpi=300
)

plt.close(fig)

print(
    f"saved fit-time plot to {output_path}"
)