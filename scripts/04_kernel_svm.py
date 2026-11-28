"""Owner: Member C. Polynomial and RBF kernel SVMs.
Exact kernel SVC is O(n^2)-O(n^3), so it is tuned on a stratified subsample
(config.KERNEL_TRAIN_SIZE) and also compared with a Nystroem RBF approximation
trained on the full training split. Scored on the VALIDATION split.
Run: python scripts/04_kernel_svm.py --task binary"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

from ids_svm import config as C
from ids_svm.data import subsample, train_val
from ids_svm.evaluate import log_result, metrics, scores_of, timed_fit
from ids_svm.preprocess import build_preprocessor, make_model

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["binary", "multi"], default="binary")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--n", type=int, default=C.KERNEL_TRAIN_SIZE, help="subsample size for exact SVC")
args = ap.parse_args()

Xtr, Xva, ytr, yva = train_val(args.task, args.quick)
Xsub, ysub = subsample(Xtr, ytr, args.n)

grid = (
    [("rbf", dict(C=c, gamma=g)) for c in (0.1, 1, 10, 100) for g in ("scale", 0.01, 0.1, 1)]
    + [("poly", dict(C=c, degree=d, coef0=1, gamma="scale")) for c in (0.1, 1, 10) for d in (2, 3, 4)]
)
if args.quick:
    grid = grid[:2] + grid[-2:]

for kernel, params in grid:
    model = make_model(Xsub, SVC(kernel=kernel, class_weight="balanced", cache_size=1000, **params))
    secs = timed_fit(model, Xsub, ysub)
    m = metrics(yva, model.predict(Xva), scores_of(model, Xva) if args.task == "binary" else None)
    log_result({"script": "04_kernel_svm", "task": args.task, "model": f"svc_{kernel}",
                "params": ";".join(f"{k}={v}" for k, v in params.items()),
                "n_train": len(ysub), "n_support": int(model[-1].n_support_.sum()),
                "fit_sec": round(secs, 2), **m})
    print(f"{kernel} {params}: macro_f1={m['macro_f1']:.4f} fit={secs:.1f}s")

# Scalable alternative: approximate RBF features + linear SVM on ALL training rows.
for n_comp in (300, 1000):
    model = make_pipeline(build_preprocessor(Xtr),
                          Nystroem(kernel="rbf", n_components=n_comp, random_state=C.SEED),
                          LinearSVC(C=1, class_weight="balanced", dual="auto", max_iter=5000))
    secs = timed_fit(model, Xtr, ytr)
    m = metrics(yva, model.predict(Xva), scores_of(model, Xva) if args.task == "binary" else None)
    log_result({"script": "04_kernel_svm", "task": args.task, "model": "nystroem_rbf_linear_svm",
                "params": f"n_components={n_comp}", "n_train": len(ytr),
                "fit_sec": round(secs, 2), **m})
    print(f"nystroem {n_comp}: macro_f1={m['macro_f1']:.4f} fit={secs:.1f}s")

# TODO(Member C): learning curve (subsample size 2k/5k/10k/20k/40k vs macro-F1 and fit time),
# and heatmap of validation macro-F1 over (C, gamma) for the RBF kernel.
