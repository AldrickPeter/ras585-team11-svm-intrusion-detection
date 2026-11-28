"""Owner: Member B. Linear SVM: tune C and class weighting on the VALIDATION split.
Linear SVMs scale to the full ~140k training rows.
Run: python scripts/03_linear_svm.py --task binary"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.svm import LinearSVC

from ids_svm import config as C
from ids_svm.data import train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["binary", "multi"], default="binary")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

Xtr, Xva, ytr, yva = train_val(args.task, args.quick)

for cw in (None, "balanced"):
    for Cval in (0.001, 0.01, 0.1, 1, 10):
        model = make_model(Xtr, LinearSVC(C=Cval, class_weight=cw, dual="auto",
                                          max_iter=5000, random_state=C.SEED))
        secs = timed_fit(model, Xtr, ytr)
        m = metrics(yva, model.predict(Xva), scores_of(model, Xva))
        log_result({"script": "03_linear_svm", "task": args.task, "model": "linear_svm",
                    "params": f"C={Cval};class_weight={cw}", "n_train": len(ytr),
                    "fit_sec": round(secs, 2), **m})
        print(f"C={Cval:<6} cw={cw}: macro_f1={m['macro_f1']:.4f} fit={secs:.1f}s")

# Interpretability: top weights of a binary linear SVM (which features push toward "attack").
if args.task == "binary":
    model = make_model(Xtr, LinearSVC(C=0.1, class_weight="balanced", dual="auto",
                                      max_iter=5000, random_state=C.SEED)).fit(Xtr, ytr)
    names = model[0].get_feature_names_out()
    w = pd.Series(model[-1].coef_.ravel(), index=names).sort_values()
    pd.concat([w.head(15), w.tail(15)]).to_csv(C.TABLE_DIR / "linear_svm_top_weights.csv",
                                               header=["weight"])
    print("wrote linear_svm_top_weights.csv")
# TODO(Member B): plot validation macro-F1 vs C (log x-axis) for the slides.
