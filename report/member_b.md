# Member B — Baselines and linear SVM

## Method

We first established two non-SVM reference points. The majority-class classifier always predicts
the most common label, so it reveals how misleading accuracy can be under class imbalance. The
second baseline is a class-weighted logistic regression trained in exactly the same preprocessing
pipeline as the SVMs: numeric features receive a signed log1p transform and standardization,
while proto, service, and state are one-hot encoded. Keeping preprocessing inside each pipeline
prevents information from the validation set leaking into training.

For the linear SVM, we use the decision function f(x) = w^T x + b and predict the class indicated
by its sign in the binary task. The model learns a separating hyperplane with maximum margin while
penalizing margin violations using hinge loss. The parameter C controls that trade-off: a smaller C
permits a wider, more regularized margin; a larger C penalizes training violations more strongly.
We tune C in {0.001, 0.01, 0.1, 1, 10} and compare class_weight=None with class_weight="balanced"
on the held-out validation split. The multiclass LinearSVC uses its one-vs-rest strategy.

## Validation results

We trained on 86,192 rows and selected configurations on the 21,548-row stratified validation
split after duplicate removal. These values are validation results only; the official test set was
not read. The full C-sweeps, supporting metric columns, and coefficient table are saved under
results/tables/.

    python scripts/02_baselines.py --task binary
    python scripts/02_baselines.py --task multi
    python scripts/03_linear_svm.py --task binary
    python scripts/03_linear_svm.py --task multi

| Task | Model/configuration | Validation macro-F1 | Balanced accuracy | Fit time (s) |
|---|---|---:|---:|---:|
| Binary | majority class | 0.3414 | 0.5000 | 0.87 |
| Binary | balanced logistic regression | 0.9109 | 0.9100 | 4.65 |
| Binary | linear SVM, C=10, balanced | **0.9121** | **0.9109** | 14.54 |
| Multiclass | majority class | 0.0650 | 0.1000 | 0.86 |
| Multiclass | balanced logistic regression | **0.4594** | **0.6259** | 57.57 |
| Multiclass | linear SVM, C=10, balanced | 0.4505 | 0.6090 | 391.25 |

The figures linear_svm_macro_f1_vs_c_binary.png and linear_svm_macro_f1_vs_c_multi.png show
whether increasing C improves validation macro-F1 and whether class weighting helps the minority
classes. linear_svm_top_weights_binary.csv and linear_svm_top_weights_binary.png list and
visualize the 15 most negative coefficients (features associated with normal traffic) and the 15
most positive coefficients (features associated with attack). The largest attack-associated weights
are state=REQ, state=INT, dttl, and dbytes; the largest normal-associated weights are state=CON,
state=FIN, proto=tcp, and dmean. Coefficient signs describe association within this fitted,
transformed model; they are not causal claims.

The binary linear SVM is a small macro-F1 improvement over balanced logistic regression
(0.9121 vs 0.9109), with higher attack recall (95.89% vs 94.94%) but a slightly higher
false-alarm rate (13.71% vs 12.95%). For multiclass classification, balanced logistic regression
is the stronger of these two linear methods (macro-F1 0.4594 vs 0.4505) and is much faster. Member
A should use these validation results—not test results—when freezing final_models.json.

## Slide-ready interpretation

1. The majority baseline can attain superficially acceptable accuracy yet has poor minority-class
   coverage; macro-F1 and balanced accuracy make that failure visible.
2. Compare logistic regression with the linear SVM to separate the value of the hinge-loss,
   maximum-margin objective from the contribution of shared preprocessing and class weighting.
3. Select the linear SVM strictly by validation macro-F1, report its balanced accuracy and binary
   attack recall/false-alarm rate alongside it, then freeze the choice before Member A's one-time
   test evaluation.
4. Explain the top positive and negative coefficients as directions that move the linear decision
   score toward attack or normal traffic, respectively.

