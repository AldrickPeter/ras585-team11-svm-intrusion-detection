# Team 11 Plan: SVMs for Intrusion Detection (UNSW-NB15)

**Presentation: Mon Dec 7 (we go first). Submission: Wed Dec 9, 11:59 pm.**
The guideline requires every member to present a meaningful part, and grades the slides PDF
separately (missing slides = -20%). Slides are what matters most for Dec 7.

## Roles

The work is split by **experiment area**. Each person owns their script(s), the results it produces,
the matching report section, and **the slides they present**.

### Member A: Aldrick Peter (lead): problem, data, pipeline, integration
- Repo, shared code in `ids_svm/` (config, splits, preprocessing), code review/merges
- `00_check_data.py`, `01_eda.py`: dataset description, class balance, skew, categorical levels
- Problem formulation + experimental design (leakage rules, validation scheme)
- Freezes `configs/final_models.json` and runs `05_final_test_eval.py` **once**
- Assembles the slides PDF and report PDF, writes README + contribution statement, submits on Canvas
- **Report:** Introduction, Problem formulation, Data & preprocessing, Experimental design
- **Presents (~3 min):** motivation, problem, data, preprocessing, experimental design

### Member B (YanBai Lin): baselines + linear SVM
- `02_baselines.py`: majority-class, balanced logistic regression (optional: decision tree)
- `03_linear_svm.py`: C sweep × class weighting, binary + multiclass (one-vs-rest)
- Interpretation: top positive/negative weights (which features push toward "attack")
- Figure: validation macro-F1 vs C (log axis)
- **Report:** SVM background (margin, hinge loss, C), Baselines, Linear SVM results
- **Presents (~3 min):** SVM intuition, baselines, linear SVM results + weights

### Member C (Yi-Hung Ting): kernel SVMs (polynomial, RBF) + scalability
- `04_kernel_svm.py`: RBF grid (C × gamma), polynomial grid (C × degree), on a 20k subsample
- Nystroem RBF approximation on the full training split; fit-time vs accuracy comparison
- Learning curve: subsample size vs macro-F1 and fit time; number of support vectors
- Figures: (C, gamma) heatmap, accuracy-vs-time plot
- **Report:** Kernel trick, kernel comparison, hyperparameter sensitivity, computational cost
- **Presents (~3.5 min):** kernels, tuning results, the cost trade-off, chosen final models

### Member D (Brian, BBQ0913): evaluation, error analysis, minority classes, generalizability
- Defines the metric set with A (macro-F1, balanced acc, attack recall, false-alarm rate, PR-AUC)
- `06_error_analysis.py`: per-family detection rate, multiclass per-class recall, confusions
  (e.g. DoS vs Exploits), false alarms by service/proto, PR curves
- Class weighting study: `class_weight=None` vs `balanced` effect on minority recall
- Threshold choice at a target false-alarm rate (e.g. 1%)
- Limitations to cover: training duplicates (removed), the 10.4% train/test feature overlap,
  conflicting labels (an error floor), and the different class mix between train and test
  (`results/tables/data_quality.csv`)
- **Report:** Results on test, Error analysis, Limitations, Generalizability, Conclusion
- **Presents (~3.5 min):** final test comparison, minority-class analysis, limitations, takeaways

## Schedule

| Date | Milestone | Who |
|---|---|---|
| **Fri 11/27** | Repo shared, roles agreed, everyone downloads data and runs `00_check_data.py` + smoke test | all |
| Sat 11/28 to Sun 11/29 | EDA done; **shared pipeline frozen Sun night** (no changes to `ids_svm/` without telling the team) | A |
| Mon 11/30 to Wed 12/2 | Experiments: B linear+baselines, C kernels, D builds analysis on `--quick` predictions | B, C, D |
| **Wed 12/2 (night)** | Each owner posts best validation configs; A fills `configs/final_models.json` | all |
| **Thu 12/3** | A runs the final test evaluation once; results shared with everyone | A |
| Thu 12/3 to Fri 12/4 | Figures finalized; each member drafts their slides in the shared deck | all |
| **Sat 12/5** | Full slide deck draft; A merges and makes styling consistent | all, A |
| **Sun 12/6** | **Timed rehearsal** (13 min hard cap) + Q&A practice; export slides PDF | all |
| **Mon 12/7** | **Present (first slot)** | all |
| Tue 12/8 | Report sections in; A assembles the report PDF; README + contribution statement | all, A |
| **Wed 12/9** | Final check of all 5 deliverables; **A submits on Canvas** before 11:59 pm | A |

## Slide outline (~13 min, about 14 slides)

1. Title + team (A)
2. Motivation: why intrusion detection, and the cost of a miss vs a false alarm (A)
3. Problem formulation: binary + multiclass tasks, inputs, intended use (A)
4. Data: size, features, class balance (log-scale bar chart) (A)
5. Preprocessing + experimental design: pipeline, splits, no-leakage rules (A)
6. SVM recap: margin, hinge loss, C (B)
7. Baselines + linear SVM results (B)
8. What the linear SVM learned: top weights (B)
9. Kernel trick: poly vs RBF (C)
10. Tuning: (C, gamma) heatmap, degree sweep (C)
11. Cost: exact SVC vs Nystroem, accuracy vs fit time (C)
12. Final test results table: all models, binary + multi (D)
13. Minority-class / error analysis: per-family recall, confusions (D)
14. Limitations, generalizability, conclusion (D)

Rules: every figure must be readable from the back of the room, with one message per slide.
Cite sources on the slide or in a final references slide.

## Git workflow

- `main` always runs. Work on a branch: `git checkout -b <yourname>/<topic>` (e.g. `maria/kernel-grid`).
- Before you push, run `python tests/smoke_test.py`. Then open a PR into `main`; A reviews and merges.
- **Never commit data** (`data/raw/` is ignored) or bulky outputs. To share a final figure/table
  you cite, use `git add -f results/figures/<file>.png`.
- All experiments append to `results/tables/experiments.csv` with the same columns, so we can
  compare everything in one table. Don't change metric definitions in your own script; change
  `ids_svm/evaluate.py` and tell the team.
- Seed is `42` everywhere (`ids_svm/config.py`).
- **Only `05_final_test_eval.py` touches the test file.** Don't tune on test numbers.

## Communication

- Group chat for daily updates: what you finished, what's next, and anything blocking you.
- Shared slide deck (Google Slides / PowerPoint online) so everyone edits the same file; export to PDF at the end.
- Report: shared Google Doc / Overleaf, one section per owner; A assembles the PDF.
