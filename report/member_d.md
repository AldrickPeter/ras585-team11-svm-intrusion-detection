# 7. Final Test Results

The configurations in `configs/final_models.json` were frozen from validation scores and then evaluated once on the 82,332-row test file. The table below summarizes both tasks.

| Task | Model | Training rows | Macro-F1 | Balanced acc. | Attack recall | False-alarm rate | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Majority class | 107,740 | 0.355 | 0.500 | 100.0% | 100.0% | 0.500 |
| Binary | Logistic regression | 107,740 | 0.830 | 0.824 | 97.9% | 33.2% | 0.966 |
| Binary | Linear SVM | 107,740 | 0.827 | 0.821 | 98.7% | 34.5% | 0.967 |
| Binary | Polynomial SVM | 20,000 | **0.855** | **0.849** | 96.6% | **26.7%** | 0.958 |
| Binary | RBF SVM | 20,000 | 0.853 | 0.847 | 96.9% | 27.5% | 0.927 |
| Multiclass | Majority class | 107,740 | 0.062 | 0.100 | | | |
| Multiclass | Logistic regression | 107,740 | 0.350 | **0.567** | | | |
| Multiclass | Linear SVM | 107,740 | 0.344 | 0.557 | | | |
| Multiclass | Polynomial SVM | 20,000 | 0.382 | 0.533 | | | |
| Multiclass | RBF SVM | 20,000 | **0.387** | 0.528 | | | |

On the binary task, both kernel SVMs beat the linear models by about 0.03 in macro-F1, and the polynomial kernel cut the false-alarm rate from 34.5% to 26.7% while keeping attack recall above 96%. This ordering matches the validation results, so the kernels' advantage held up on unseen data. The absolute scores, however, fell sharply: the linear SVM dropped from 0.912 on validation to 0.827 on test, and the RBF SVM from 0.923 to 0.853. Almost all of that drop comes from the false-alarm rate, which rose from about 14% on validation to 27–35% on test, rather than from missed attacks. Interestingly, the kernels have the better macro-F1 but the lower ROC-AUC (0.927 for RBF against 0.967 for the linear SVM), which indicates that the linear model ranks flows well but places its default threshold poorly on the shifted test traffic.

![Precision-recall curves of the binary models on the test set, with average precision in the legend.](results/figures/pr_curves_binary_test.png)

The multiclass results tell a more mixed story. The RBF kernel achieved the best macro-F1 of 0.387, against 0.344 for the linear SVM, but the balanced logistic regression kept the best balanced accuracy at 0.567. In other words, the kernels improved precision on the larger classes, while the class-weighted linear models recovered more of the rare ones.

# 8. Error Analysis

## 8.1 Where the attacks are missed

When the binary detectors are scored per attack family, every trained model caught at least 96.7% of Worms, Shellcode, Backdoor, Analysis, Reconnaissance, DoS, Exploits and Generic flows. The one weak family is Fuzzers, where detection fell to 78.9% for the polynomial SVM and 80.0% for the RBF SVM, compared with 94.1% for the linear SVM. Fuzzers send malformed or random input to a service, and their flows overlap heavily with ordinary traffic, so the more flexible kernel boundary seems to have traded Fuzzers detection for its lower false-alarm rate.

The multiclass task is much harder for the rare families. Test recall for Worms was 75.0% with the linear SVM and 81.8% with logistic regression, but only 29.5% with both kernels. Analysis showed the same pattern (73.0% linear against 20.2% polynomial), while Backdoor went the other way (16.8% linear against 72.4% polynomial). DoS was the worst-recognized family for every model, with recall at or below 16%, since its flows are mostly confused with Exploits, Backdoor and Analysis traffic, which share similar connection states and byte counts.

![Multiclass test recall per class and model, with the test count of each class in the labels.](results/figures/slides_test_multi_recall.png)

## 8.2 Where the false alarms come from

The largest single error on the test set is normal traffic labelled as an attack. In the multiclass task, 11,340 normal flows (30.6% of all normal test flows) were labelled Fuzzers by the RBF SVM, and normal-class recall was only about 58% for every model. The binary false alarms follow the same pattern. For the polynomial SVM, 8,366 of its roughly 9,900 false alarms come from flows with no identified service (`-`), at a rate of 30.6%, and HTTP flows show a similar rate (30.5%). DNS flows, by contrast, produced a single false alarm out of 3,068. Since validation false-alarm rates were around 14%, this concentration points to a shift in the normal traffic between the training and test files rather than a defect of any one model.

## 8.3 Class weighting

To isolate the effect of class weighting, we trained two multiclass linear SVMs (C = 10) on identical data, one unweighted and one with `class_weight="balanced"`, and compared their validation recall. Balanced weighting raised Worms recall from 0% to 76.9%, Shellcode from 13.3% to 86.7%, Backdoor from 2.3% to 43.0% and Analysis from 13.2% to 51.1%. The cost fell on the large classes: Exploits recall dropped by 19.1 points and Normal by 6.8 points. Overall, macro-F1 rose from 0.412 to 0.450 and balanced accuracy from 0.414 to 0.609, while plain accuracy fell from 0.755 to 0.701. For an intrusion detector, where a missed rare attack is costly, this is the right trade.

![Validation recall per class for the multiclass linear SVM with and without balanced class weights.](results/figures/multi_class_weight_recall_validation.png)

## 8.4 Alert threshold

An analyst usually cares about a false-alarm budget rather than macro-F1, so we also chose a threshold for the binary linear SVM that maximizes attack recall while keeping the validation false-alarm rate at or below 1%. The default threshold gave 95.9% attack recall at a 13.7% false-alarm rate; the constrained threshold gave 63.1% recall at a 0.99% false-alarm rate, with attack precision rising to 98.6%. This makes the cost of a quiet detector explicit: holding false alarms to 1% means missing about a third of the attacks. Although the threshold was calibrated on validation data, the test results above show that false-alarm rates drift on new traffic, so in practice it would need to be recalibrated on recent normal traffic.

# 9. Limitations, Generalizability and Conclusion

## 9.1 Limitations

- **Distribution shift:** The test file has a different class mix (45% normal against 32% in the raw training file) and, judging by the false alarms, different normal traffic. Validation scores overstated test performance by 0.07–0.09 in macro-F1 for every model.
- **Overlap and label noise:** 10.4% of test rows have a feature vector that also appears in training, and 1,772 training feature vectors carry conflicting labels, which sets a floor on the achievable error.
- **Kernel subsample:** The exact kernels were trained on 20,000 of the 107,740 unique training rows. The learning curves suggest a small further gain at 40,000 rows (0.926 against 0.923 binary validation macro-F1) at more than four times the training cost.
- **Grid edges:** The best linear C and the best polynomial C and degree lie on the edge of their grids, so a wider search might improve them slightly.
- **Per-flow view:** Each flow is classified on its own features, without the sequence of surrounding flows that many attacks (for example, scans) reveal.

## 9.2 Generalizability

The workflow transfers directly to other tabular intrusion or fraud datasets. The reusable steps are deduplication before splitting, a preprocessing pipeline fitted on training rows only, model selection on a validation split, a single frozen test run, and reporting of macro-F1, per-class recall and false-alarm rate alongside accuracy. What would need to change is the feature schema and the category pooling for new protocols, the kernel subsample size (which depends on the available compute), and above all the alert threshold, which must be recalibrated whenever the normal traffic changes.

## 9.3 Conclusion

On UNSW-NB15 flow features, a tuned linear SVM is already a strong detector, essentially tied with logistic regression at 0.827 binary test macro-F1. Polynomial and RBF kernels improved this to 0.855 and 0.853 while cutting the false-alarm rate by about seven points, and they gave the largest gains on the harder multiclass task, although at a training cost that grows faster than quadratically and with weaker recall on the rarest families. The most important lessons were not about the kernel, however: removing duplicates, reporting per-class recall and checking false-alarm rates on new traffic changed what the headline numbers meant more than any hyperparameter did. Future work should add sequence-aware features, use cost-sensitive thresholds calibrated on recent traffic, and train approximate kernels on the full dataset.
