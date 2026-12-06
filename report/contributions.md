# Contribution Statement

| Member | Contributions |
|---|---|
| Aldrick Peter (lead, Member A) | Project setup and repository; shared pipeline (`ids_svm/`: data loading, deduplication, preprocessing, metrics); data-quality checks and EDA (`00_check_data.py`, `01_eda.py`); experimental design; froze the final configurations and ran the one-time test evaluation (`05_final_test_eval.py`); report sections 1–4; assembled the slide deck and report. |
| YanBai Lin (Member B) | Baselines (`02_baselines.py`) and linear SVM tuning and interpretation (`03_linear_svm.py`); C-sweep and coefficient figures; report section 5; slide content for the linear SVM. |
| Yi-Hung Ting (Member C) | Polynomial and RBF kernel experiments, Nystroem approximation, RBF heatmap and learning-curve/fit-time study (`04_kernel_svm.py`); report section 6 and kernel slides. |
| Brian (BBQ0913, Member D) | Error-analysis tooling (`06_error_analysis.py`): per-family detection, multiclass confusions, false alarms by service and protocol, PR curves, class-weighting study and false-alarm-constrained threshold; smoke-test checks; report sections 7–9 and evaluation slides. |

An AI coding assistant (Claude) was used to scaffold the repository and shared pipeline, to run the full experiment set, and to help draft report text; all outputs were reviewed by the team.
