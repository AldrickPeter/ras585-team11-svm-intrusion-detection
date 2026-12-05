# Member B slide content (~3 minutes)

## Slide 6 — Linear SVM in one minute (about 50 s)

**Title:** Linear SVM: a margin-based intrusion detector

- A linear decision boundary assigns each flow a score w^T x + b; sign determines the predicted
  class in the binary task.
- The SVM seeks a wide margin while hinge loss penalizes misclassified or near-boundary training
  points.
- C controls the trade-off: low C = more regularization / wider margin; high C = stronger penalty
  for violations.
- We scale numeric features and one-hot encode proto, service, and state inside the training
  pipeline, then tune only on a stratified validation split.

**Speaker notes:** “The key reason to use a linear SVM is that it is both scalable to our full
training split and interpretable. Rather than treating accuracy alone as success, we compare
macro-F1 and balanced accuracy because rare attack families matter.”

## Slide 7 — Baselines and C sweep (about 75 s)

**Title:** Linear SVM improves on meaningful baselines

- Left: compact table copied from baseline_validation_<task>.csv and
  linear_svm_best_validation_<task>.csv.
- Right: insert linear_svm_macro_f1_vs_c_<task>.png (use binary or multiclass, whichever makes
  the clearer point; keep the other result in backup).
- Compare: majority class → balanced logistic regression → selected linear SVM.
- Binary result: linear SVM (C=10, balanced) macro-F1 0.9121; balanced logistic regression 0.9109.
- Multiclass result: balanced logistic regression is better (macro-F1 0.4594) than the selected
  linear SVM (0.4505), and trains much faster (57.57 s vs 391.25 s).

**Speaker notes:** “We never use test results to pick C. The plot makes the trade-off visible: the
selected point is the highest validation macro-F1, with balanced accuracy used as a tie-breaker.
Class weighting is shown separately because it may improve rare-class performance while changing
aggregate metrics.”

## Slide 8 — What the linear model learned (about 55 s)

**Title:** Feature weights reveal attack-associated flow patterns

- Insert linear_svm_top_weights_binary.png; its strongest attack associations are state=REQ,
  state=INT, dttl, and dbytes.
- Its strongest normal associations are state=CON, state=FIN, proto=tcp, and dmean.
- Add caption: “Associations in the fitted linear model; not causal effects.”
- Transition: “If the boundary is not linear, the kernel models next test whether added flexibility
  earns enough validation performance to justify their much higher training cost.”

