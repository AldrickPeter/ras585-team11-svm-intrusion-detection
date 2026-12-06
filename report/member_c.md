# 6. Kernel SVMs

## 6.1 Method

A kernel lets an SVM fit a non-linear boundary by computing inner products in a richer feature space without ever building that space explicitly. We compared the two kernels named in the project brief.

- **Polynomial kernel:** K(x, z) = (γ·xᵀz + 1)^d models feature interactions up to degree d. We tested d = 2, 3 and 4 with C ∈ {0.1, 1, 10} and γ set by scikit-learn's `scale` rule.
- **RBF kernel:** K(x, z) = exp(−γ‖x − z‖²) treats two flows as similar when they are close in the scaled feature space, with γ controlling how local that similarity is. We tested C ∈ {0.1, 1, 10, 100} and γ ∈ {`scale`, 0.01, 0.1, 1}.

Exact kernel SVMs need time and memory that grow roughly with the square of the training size, so the 25-point grid was run on a stratified 20,000-row subsample of the 86,192 training rows, with class weighting set to `balanced` throughout. Every configuration was scored on the same 21,548-row validation split used for the linear models. As a scalable alternative, we also approximated the RBF feature map with 300 and 1,000 Nystroem components and trained a linear SVM on the full training split. The grid points were fitted in parallel, 11 at a time, which inflates the fit times recorded in the grid by roughly a factor of two; the learning-curve timings in Section 6.3 were measured one model at a time and are the ones we use to discuss cost.

## 6.2 Tuning results

On the binary task, the RBF kernel with C = 10 and γ = 0.1 gave the highest validation macro-F1 of 0.923, ahead of the best polynomial kernel (C = 10, degree 4) at 0.921 and the tuned linear SVM at 0.912. The heatmap below shows a clear pattern: very large γ (γ = 1) hurts at every C, because the kernel becomes so local that the model memorizes training flows, while small C (0.1) underfits. The usable region is C between 10 and 100 with γ between 0.01 and 0.1, where macro-F1 stays within about 0.007 of the best value. The polynomial kernel improved steadily with both C and degree, and its best point sits at the corner of the grid, so a wider search might gain a little more.

![Validation macro-F1 of the binary RBF SVM over C and γ (20,000 training rows).](results/figures/rbf_heatmap_binary.png)

The multiclass task benefited much more from the kernels. The best polynomial kernel (C = 10, degree 4) reached a validation macro-F1 of 0.517 and the best RBF kernel (C = 10, γ = 0.1) reached 0.516, compared with 0.451 for the linear SVM and 0.459 for logistic regression, even though the kernels saw less than a quarter of the training rows. This gap indicates that separating the attack families from one another needs the non-linear boundary far more than separating attacks from normal traffic does.

| Task | Model | Training rows | Validation macro-F1 |
|---|---|---:|---:|
| Binary | Linear SVM (C = 10) | 86,192 | 0.912 |
| Binary | Polynomial SVM (C = 10, d = 4) | 20,000 | 0.921 |
| Binary | RBF SVM (C = 10, γ = 0.1) | 20,000 | **0.923** |
| Binary | Nystroem RBF, 1,000 components | 86,192 | 0.920 |
| Multiclass | Linear SVM (C = 10) | 86,192 | 0.451 |
| Multiclass | Polynomial SVM (C = 10, d = 4) | 20,000 | **0.517** |
| Multiclass | RBF SVM (C = 10, γ = 0.1) | 20,000 | 0.516 |
| Multiclass | Nystroem RBF, 1,000 components | 86,192 | 0.513 |

The same trend appeared in the multiclass learning curve: macro-F1 rose from 0.471 at 2,000 rows to 0.516 at 20,000 and 0.520 at 40,000, while fit time grew from 0.4 s to 27.2 s and then 121.5 s.

## 6.3 Computational cost

To measure what the kernel costs, we retrained the best binary RBF configuration on stratified subsamples of 2,000 to 40,000 rows and timed each fit separately. Validation macro-F1 rose from 0.900 at 2,000 rows to 0.923 at 20,000 and 0.926 at 40,000, while fit time grew from 0.2 s to 16.7 s and then to 76.7 s. Doubling the data from 20,000 to 40,000 rows therefore increased training time roughly 4.6 times for a gain of 0.003 in macro-F1, which is consistent with the quadratic-or-worse scaling of exact kernel SVMs. Training on all 86,192 rows was not attempted for this reason.

![Binary RBF SVM learning curve: validation macro-F1 against training-set size.](results/figures/rbf_learning_curve_binary.png)

![Binary RBF SVM fit time against training-set size.](results/figures/rbf_fit_time_binary.png)

The Nystroem approximation offers a practical middle ground. With 1,000 components and a linear SVM on all 86,192 rows, it reached a binary macro-F1 of 0.920, within 0.003 of the exact RBF kernel, and it scales linearly with the number of rows rather than quadratically. Although it does not beat the exact kernel on this dataset, it is the option we would choose if the training data grew by another order of magnitude.

## 6.4 Selected configurations

Based on validation macro-F1 alone, the final configurations carried to the test set were the RBF SVM with C = 10 and γ = 0.1 and the polynomial SVM with C = 10, degree 4 and coef0 = 1, both with balanced class weights and trained on the same 20,000-row stratified subsample. These choices were recorded in `configs/final_models.json` before the test file was read.
