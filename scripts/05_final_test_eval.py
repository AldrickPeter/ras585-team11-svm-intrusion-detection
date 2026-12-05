"""Owner: Member A runs it; Member D reviews the config. FINAL evaluation on the
official TEST file. Run this once, after hyperparameters are frozen in
configs/final_models.json. Do not tune anything based on its output.
Run: python scripts/05_final_test_eval.py --task binary   (then --task multi)"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

from ids_svm import config as C
from ids_svm.data import load, subsample, xy
from ids_svm.evaluate import log_result, metrics, per_class, plot_confusion, scores_of, timed_fit
from ids_svm.preprocess import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["binary", "multi"], default="binary")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

BUILDERS = {
    "dummy": lambda p: DummyClassifier(strategy="most_frequent"),
    "logreg": lambda p: LogisticRegression(max_iter=2000, **p),
    "linear_svm": lambda p: LinearSVC(dual="auto", max_iter=5000, random_state=C.SEED, **p),
    "svc": lambda p: SVC(cache_size=1000, **p),
}

spec = json.loads((C.ROOT / "configs" / "final_models.json").read_text())[args.task]
test_df = load("test")
Xtr_full, ytr_full = xy(load("train"), args.task)
Xte, yte = xy(test_df, args.task)
if args.quick:
    Xtr_full, ytr_full = subsample(Xtr_full, ytr_full, C.QUICK_SIZE)

labels = [0, 1] if args.task == "binary" else [c for c in C.MULTI_CLASSES if c in set(yte)]
preds = test_df[[C.TARGET_MULTI, C.TARGET_BINARY]].copy()
if args.task == "binary":
    preds[["service", "proto"]] = test_df[["service", "proto"]]

for item in spec:
    Xtr, ytr = Xtr_full, ytr_full
    if "train_size" in item:
        Xtr, ytr = subsample(Xtr, ytr, item["train_size"])
    model = make_model(Xtr, BUILDERS[item["type"]](item["params"]))
    secs = timed_fit(model, Xtr, ytr)
    yhat = model.predict(Xte)
    s = scores_of(model, Xte) if args.task == "binary" else None
    m = metrics(yte, yhat, s)
    log_result({"task": args.task, "model": item["name"], "params": json.dumps(item["params"]),
                "n_train": len(ytr), "fit_sec": round(secs, 2), **m}, name="final_test_results.csv")
    per_class(yte, yhat).to_csv(C.TABLE_DIR / f"test_per_class_{args.task}_{item['name']}.csv")
    plot_confusion(yte, yhat, labels, f"{item['name']} ({args.task}, test)",
                   f"cm_test_{args.task}_{item['name']}.png")
    preds[f"pred_{item['name']}"] = yhat
    if s is not None and pd.api.types.is_list_like(s) and getattr(s, "ndim", 1) == 1:
        preds[f"score_{item['name']}"] = s
    print(item["name"], {k: round(v, 4) for k, v in m.items()})

out = C.PRED_DIR / f"test_predictions_{args.task}.csv"
preds.to_csv(out, index=False)
print("wrote", out)
