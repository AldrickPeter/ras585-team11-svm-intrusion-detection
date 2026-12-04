# RAS 585 Final Project: Team 11, Topic 7

**Support Vector Machines and Kernels for Network-Intrusion Detection (UNSW-NB15)**

> Main investigation (from the guideline): compare linear, polynomial and RBF kernels; tune C and
> kernel parameters; and analyze performance on minority attack classes.

| | |
|---|---|
| Presentation | **Mon Dec 7**. We present **first** (15 min = ~13 min talk + 2 min Q&A) |
| Submission | **Wed Dec 9, 11:59 pm**. One member uploads: slides PDF, report PDF, code, README, contribution statement |
| Team plan | [TEAM_PLAN.md](TEAM_PLAN.md): who owns what, schedule, git workflow |

## Problem formulation

- **Task 1 (primary), binary:** classify each network flow record as `normal` (0) or `attack` (1).
  Intended use: a flow-level alert filter, where missed attacks *and* false alarms both cost something.
- **Task 2, multiclass:** classify the attack family (`Normal` + 9 families). This is where class
  imbalance shows up (Worms, Shellcode, Backdoor and Analysis are each ~1% of records or less).
- **Inputs:** 42 flow features (3 categorical: `proto`, `service`, `state`; the rest numeric).
- **Why SVMs:** max-margin classifiers with kernels let us test directly whether the attack/normal
  boundary is linear or needs a non-linear (polynomial/RBF) feature space. The trade-off we report
  is accuracy against exact-kernel training cost (O(n²) or worse).

## Experimental design (leakage rules)

1. **Deduplication:** 67,601 of the 175,341 training rows (39%) are exact duplicates once `id` is
   ignored. We drop them first (107,740 unique rows). Otherwise identical records land in both
   train and validation and inflate validation scores. Most of the drop is in Generic (40,000 → 4,181)
   and DoS (12,264 → 3,806). The official test file is **not** deduplicated, so our numbers stay
   comparable to published results. Note that 10.4% of test rows have a feature vector that also
   appears in train, and 1,772 training feature vectors carry conflicting labels (an error floor).
   Run `00_check_data.py` for the full numbers. The switch is `DEDUPE_TRAIN` in `ids_svm/config.py`.
2. The deduplicated **training** file is split 80/20 (stratified, seed 42) into *train* (86,192) and
   *validation* (21,548). All tuning (C, gamma, degree, class weights, preprocessing choices) uses
   validation scores only.
3. All preprocessing (log transform, scaling, one-hot) lives inside an sklearn `Pipeline`, so it is
   fitted on training rows only.
4. Exact kernel SVCs are trained on a stratified 20k subsample (see `KERNEL_TRAIN_SIZE`). We also
   use a Nystroem RBF approximation on the full training split as the scalable alternative.
5. The official **testing** file is used **once**, by `scripts/05_final_test_eval.py`, after
   `configs/final_models.json` is frozen.
6. Metrics: macro-F1 and balanced accuracy (imbalance-aware), attack recall, false-alarm rate,
   ROC-AUC/PR-AUC (binary), per-class recall (multiclass), and fit time.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Get the data: see [data/README.md](data/README.md). The CSVs go in `data/raw/` and are **not** committed.

## Execution order

| Step | Script | Owner | Output |
|---|---|---|---|
| 0 | `python scripts/00_check_data.py` | A | data sanity checks, `class_balance.csv` |
| 1 | `python scripts/01_eda.py` | A | EDA figures |
| 2 | `python scripts/02_baselines.py --task binary` (and `--task multi`) | B | baseline rows in `experiments.csv` |
| 3 | `python scripts/03_linear_svm.py --task binary` (and `multi`) | B | linear SVM C-sweep, top weights |
| 4 | `python scripts/04_kernel_svm.py --task binary` (and `multi`) | C | poly/RBF grids, Nystroem, timings |
| 5 | `python scripts/05_final_test_eval.py --task binary` (and `multi`) | A (once) | `final_test_results.csv`, confusion matrices, test predictions |
| 6 | `python scripts/06_error_analysis.py` | D | per-family detection, PR curves |

Add `--quick` to any of steps 2 to 5 for a fast run on 5k rows while developing.
Before pushing, run `python tests/smoke_test.py` (fake data, about 1 minute), which checks every script still runs.

## Repository layout

```
ids_svm/            shared code: config, data loading/splits, preprocessing, metrics
scripts/            numbered experiment scripts (one owner each)
configs/            final_models.json: frozen hyperparameters for the test run
tests/              smoke test on fake data
data/raw/           UNSW-NB15 CSVs (git-ignored)
results/            figures/, tables/, predictions/ (generated)
report/  slides/    written report and slide deck sources + exported PDFs
```

## Contribution statement

*(Fill in at the end. Required by the guideline; it can stay here or be a separate PDF.)*

| Member | Contributions |
|---|---|
| Aldrick Peter (lead) | |
| Member B | YanBai Lin |
| Member C | Yi-Hung Ting|
| Member D | |

## References

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection
  systems," *Military Communications and Information Systems Conference (MilCIS)*, 2015.
- C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, 20(3), 1995.
- C. Williams and M. Seeger, "Using the Nyström method to speed up kernel machines," *NeurIPS*, 2001.
- scikit-learn: Pedregosa et al., *JMLR* 12, 2011.
