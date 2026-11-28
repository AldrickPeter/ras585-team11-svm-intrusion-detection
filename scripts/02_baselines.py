"""Owner: Member B. Non-SVM baselines, scored on the VALIDATION split.
Run: python scripts/02_baselines.py --task binary   (or --task multi, add --quick while developing)"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from ids_svm import config as C
from ids_svm.data import train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["binary", "multi"], default="binary")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

Xtr, Xva, ytr, yva = train_val(args.task, args.quick)

baselines = {
    "majority_class": DummyClassifier(strategy="most_frequent"),
    "logreg_balanced": LogisticRegression(max_iter=2000, class_weight="balanced"),
    # TODO(Member B): optionally add a DecisionTree / RandomForest reference point.
}

for name, est in baselines.items():
    model = make_model(Xtr, est)
    secs = timed_fit(model, Xtr, ytr)
    m = metrics(yva, model.predict(Xva), scores_of(model, Xva))
    row = {"script": "02_baselines", "task": args.task, "model": name, "params": "",
           "n_train": len(ytr), "fit_sec": round(secs, 2), **m}
    log_result(row)
    print(name, {k: round(v, 4) for k, v in m.items()})
