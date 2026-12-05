"""Member B: non-SVM validation baselines.

Run python scripts/02_baselines.py --task binary (or --task multi).
Use --quick only for development: it uses a stratified 5,000-row subset of
the official training file. This script never reads the official test file.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ids_svm import config as C
from ids_svm.data import train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import make_model


def run(task: str, quick: bool) -> pd.DataFrame:
    """Fit the two agreed baselines and save their validation metrics."""
    Xtr, Xva, ytr, yva = train_val(task, quick)
    baselines = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logreg_balanced": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=C.SEED
        ),
    }

    rows = []
    for name, estimator in baselines.items():
        model = make_model(Xtr, estimator)
        fit_seconds = timed_fit(model, Xtr, ytr)
        result = metrics(yva, model.predict(Xva), scores_of(model, Xva))
        row = {
            "script": "02_baselines",
            "task": task,
            "model": name,
            "params": "class_weight=balanced" if name == "logreg_balanced" else "strategy=most_frequent",
            "n_train": len(ytr),
            "n_validation": len(yva),
            "fit_sec": round(fit_seconds, 2),
            **result,
        }
        log_result(row)
        rows.append(row)
        print(name, {key: round(value, 4) for key, value in result.items()})

    table = pd.DataFrame(rows)
    suffix = "_quick" if quick else ""
    path = C.TABLE_DIR / f"baseline_validation_{task}{suffix}.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["binary", "multi"], default="binary")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.task, args.quick)


if __name__ == "__main__":
    main()
