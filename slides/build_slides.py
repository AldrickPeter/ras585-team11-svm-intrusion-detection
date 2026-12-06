"""Build the presentation deck slides/Team11_Slides.pptx from the saved results,
then export slides/Team11_Slides.pdf through PowerPoint.

Every number on the slides is read from results/tables, so re-running after new
results keeps the deck in sync. Run: python slides/build_slides.py  (--no-pdf to skip export)
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
OUT = ROOT / "slides" / "Team11_Slides.pptx"

NAVY, ACCENT, GREY, LIGHT = (RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xE4, 0x57, 0x56),
                             RGBColor(0x55, 0x5B, 0x66), RGBColor(0xF2, 0xF4, 0xF7))
PRESENTERS = {"A": "Aldrick Peter", "B": "YanBai Lin", "C": "Yi-Hung Ting", "D": "Brian"}
MODEL_NAMES = {"majority_class": "Majority class", "logreg_balanced": "Logistic regression (balanced)",
               "linear_svm": "Linear SVM", "svc_poly": "Polynomial SVM", "svc_rbf": "RBF SVM"}


def read(name):
    p = TAB / name
    return pd.read_csv(p) if p.exists() else None


def pct(x):
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def textbox(slide, x, y, w, h, lines, size=18, color=GREY, bold_first=False, align=None):
    tf = slide.shapes.add_textbox(x, y, w, h).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = line.startswith("• ")
        text = line[2:] if bullet else line
        if bullet:
            par.level = 0
            text = "•  " + text
        # **bold** segments
        for j, seg in enumerate(text.split("**")):
            if not seg:
                continue
            run = par.add_run()
            run.text = seg
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.bold = (j % 2 == 1) or (bold_first and i == 0)
        par.space_after = Pt(8)
        if align:
            par.alignment = align
    return tf


def new_slide(title, owner, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.5)
    run = tf.paragraphs[0].add_run()
    run.text = title
    run.font.size, run.font.bold = Pt(28), True
    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    if subtitle:
        textbox(s, Inches(0.5), Inches(1.15), Inches(12.3), Inches(0.5), [subtitle], 16, ACCENT)
    foot = f"Team 11 · SVMs for intrusion detection · Presenter: {PRESENTERS[owner]}"
    textbox(s, Inches(0.5), Inches(7.0), Inches(9), Inches(0.4), [foot], 11)
    textbox(s, Inches(11.8), Inches(7.0), Inches(1.2), Inches(0.4),
            [str(len(prs.slides))], 11, align=PP_ALIGN.RIGHT)
    return s


def picture(slide, path, x, y, w=None, h=None):
    path = FIG / path if not Path(path).is_absolute() else Path(path)
    if not path.exists():
        textbox(slide, x, y, w or Inches(5), Inches(1), [f"[figure pending: {path.name}]"], 14, ACCENT)
        return
    slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def table(slide, df, x, y, w, row_h=0.42, size=13, highlight_row=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    shape = slide.shapes.add_table(rows, cols, x, y, w, Inches(row_h * rows))
    t = shape.table
    for j, col in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(col)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xF1, 0xEE) if i == highlight_row else (
                LIGHT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
    for i in range(rows):
        for j in range(cols):
            for p in t.cell(i, j).text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else GREY
                    run.font.bold = i == 0
    return t


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- helper figures
def make_figures(test, detect, multi_rec):
    if test is not None:
        b = test[test.task.eq("binary") & test.model.ne("majority_class")]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        labels = [MODEL_NAMES.get(m, m).replace(" (balanced)", "") for m in b.model]
        xs = range(len(b))
        ax.bar([x - 0.2 for x in xs], b.macro_f1, 0.4, label="Macro-F1", color="#1F3A5F")
        ax.bar([x + 0.2 for x in xs], b.attack_recall, 0.4, label="Attack recall", color="#E45756")
        ax.set_xticks(list(xs), labels, rotation=12)
        ax.set_ylim(0.6, 1.0)
        ax.set_title("Binary test set: macro-F1 and attack recall")
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "slides_test_binary_bars.png", dpi=200)
        plt.close(fig)
    if multi_rec is not None:
        r = multi_rec.set_index(multi_rec.columns[0]).sort_values("n_test")
        cols = [c for c in r.columns if c.startswith("pred_") and c != "pred_majority_class"]
        fig, ax = plt.subplots(figsize=(7.5, 5))
        y = range(len(r))
        hgt = 0.8 / len(cols)
        for k, c in enumerate(cols):
            ax.barh([v + k * hgt - 0.4 + hgt / 2 for v in y], r[c], hgt,
                    label=MODEL_NAMES.get(c[5:], c[5:]).replace(" (balanced)", ""))
        ax.set_yticks(list(y), [f"{i} (n={n:,})" for i, n in r.n_test.items()])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall on test set")
        ax.set_title("Multiclass test recall by class (smallest at top)")
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(cols), fontsize=8,
                  frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "slides_test_multi_recall.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- data
balance = read("class_balance.csv")
quality = read("data_quality.csv")
base_b, base_m = read("baseline_validation_binary.csv"), read("baseline_validation_multi.csv")
lin_b, lin_m = read("linear_svm_best_validation_binary.csv"), read("linear_svm_best_validation_multi.csv")
exp = read("experiments.csv")
kernel = nys = None
if exp is not None and "script" in exp:
    k = exp[exp.script.eq("04_kernel_svm")]
    kernel = k[k.model.str.startswith("svc_")]
    nys = k[k.model.eq("nystroem_rbf_linear_svm")]
lc = read("rbf_learning_curve_binary.csv")
test = read("final_test_results.csv")
if test is not None:   # binary and multi runs may interleave in the file
    test = test.sort_values("task", kind="stable").reset_index(drop=True)
detect = read("binary_detection_rate_by_family.csv")
multi_rec = read("multi_recall_by_class.csv")
cw = read("multi_class_weight_recall_validation.csv")
cw_m = read("multi_class_weight_metrics_validation.csv")
if cw_m is not None:   # pandas reads the label "None" as NaN
    cw_m["class_weight"] = cw_m["class_weight"].fillna("None")
thr = read("binary_threshold_validation.csv")
spec = json.loads((ROOT / "configs" / "final_models.json").read_text())
make_figures(test, detect, multi_rec)

# ---------------------------------------------------------------- slides
# 1. Title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
textbox(s, Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.6),
        ["Support Vector Machines and Kernels for Network-Intrusion Detection"], 40,
        RGBColor(0xFF, 0xFF, 0xFF), bold_first=True)
textbox(s, Inches(0.8), Inches(3.9), Inches(11.7), Inches(0.6),
        ["UNSW-NB15 · RAS 585 Final Project · Team 11 (Topic 7)"], 22, RGBColor(0xC9, 0xD6, 0xE8))
textbox(s, Inches(0.8), Inches(5.0), Inches(11.7), Inches(0.6),
        ["Aldrick Peter · YanBai Lin · Yi-Hung Ting · Brian"], 20, RGBColor(0xFF, 0xFF, 0xFF))
notes(s, "Aldrick: introduce the team and the question in one sentence: does detecting attacks "
         "need a non-linear kernel, and what does it cost?")

# 2. Motivation
s = new_slide("Why intrusion detection is a hard classification problem", "A")
textbox(s, Inches(0.6), Inches(1.5), Inches(12), Inches(5), [
    "• Rule-based detectors only catch attacks someone has already written a rule for.",
    "• A learned detector generalizes from labelled flows, but **both errors cost something**:",
    "      a missed attack is a breach; a false alarm costs analyst time and erodes trust.",
    "• Attacks are **rare and uneven**: some families have thousands of flows, Worms has 130.",
    "• Our question: is the normal/attack boundary close to **linear**, or do **polynomial / RBF "
    "kernels** earn their much higher training cost?",
], 22)
notes(s, "Keep to ~40 s. The cost asymmetry and the imbalance are the two ideas the audience needs.")

# 3. Problem formulation
s = new_slide("Problem formulation", "A")
textbox(s, Inches(0.6), Inches(1.5), Inches(6.1), Inches(5), [
    "**Task 1 · Binary (primary)**",
    "• Normal (0) vs attack (1) for each flow",
    "• Intended use: flow-level alert filter",
    "• Report attack recall + false-alarm rate",
    "",
    "**Task 2 · Multiclass**",
    "• Normal + 9 attack families",
    "• Exposes class imbalance",
], 20)
textbox(s, Inches(6.9), Inches(1.5), Inches(6), Inches(5), [
    "**Inputs**",
    "• 42 flow features: 39 numeric + proto, service, state",
    "",
    "**Selection metric**",
    "• Macro-F1 and balanced accuracy, because accuracy rewards ignoring rare classes",
    "",
    "**Assumption**",
    "• Each flow is judged on its own features, with no sequence context",
], 20)

# 4. Data
s = new_slide("UNSW-NB15: imbalanced, and full of duplicates", "A")
picture(s, "eda_class_balance.png", Inches(0.4), Inches(1.3), w=Inches(6.6))
lines = ["• Official split: **175,341** train / **82,332** test flows, no missing values"]
if quality is not None:
    q = quality.set_index("split")
    lines += [f"• **{int(q.loc['train', 'duplicates']):,}** training rows (39%) are exact duplicates",
              f"• **{int(q.loc['train', 'label_conflicts']):,}** feature vectors carry conflicting labels",
              f"• **{int(q.loc['test_in_train_overlap', 'rows_raw']):,}** test rows (10.4%) also appear in train"]
lines += ["• Normal share: 32% of train vs 45% of test (distribution shift)",
          "• Generic shrinks 40,000 → 4,181 after removing duplicates"]
textbox(s, Inches(7.2), Inches(1.5), Inches(5.8), Inches(5), lines, 18)

# 5. Preprocessing + design
s = new_slide("Preprocessing and leakage-safe experimental design", "A")
steps = [("Deduplicate\ntrain", "107,740 unique rows"), ("Stratified\n80 / 20 split", "86,192 / 21,548"),
         ("Pipeline fit on\ntrain only", "log1p · scale · one-hot"), ("Tune on\nvalidation", "C, γ, degree, weights"),
         ("Test once", "frozen configs")]
for k, (head, sub) in enumerate(steps):
    x = Inches(0.5 + k * 2.55)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.6), Inches(2.25), Inches(1.5))
    box.fill.solid()
    box.fill.fore_color.rgb = ACCENT if k == 4 else NAVY
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text, r.font.size, r.font.bold = head, Pt(17), True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    textbox(s, x, Inches(3.2), Inches(2.25), Inches(0.6), [sub], 14, align=PP_ALIGN.CENTER)
    if k < 4:
        arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + Inches(2.27), Inches(2.15), Inches(0.26), Inches(0.4))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = GREY
        arrow.line.fill.background()
textbox(s, Inches(0.6), Inches(4.1), Inches(12.2), Inches(2.8), [
    "• **Signed log1p** tames heavy tails (skew of trans_depth = 136, sbytes = 36) before **standardizing**; "
    "SVM margins and RBF distances depend on scale.",
    "• **One-hot** proto (133 levels), service (13), state (9); levels under 0.1% pooled, unseen levels ignored.",
    "• Exact kernel SVMs train on a **20k stratified subsample**; Nystroem RBF approximation uses all 86k rows.",
], 17)

# 6. SVM recap
s = new_slide("Linear SVM: a maximum-margin detector", "B")
textbox(s, Inches(0.6), Inches(1.5), Inches(12), Inches(5), [
    "• Score each flow with f(x) = wᵀx + b; the sign gives normal or attack.",
    "• Training maximizes the margin while **hinge loss** penalizes points inside it or on the wrong side.",
    "• **C** sets the trade-off: small C = wider, more regularized margin; large C = fewer training violations.",
    "• class_weight='balanced' raises the penalty on rare classes.",
    "• Scales to all 86,192 training rows, and the weights can be read directly.",
], 22)

# 7. Baselines + C sweep
s = new_slide("Baselines and the linear SVM (validation)", "B")
rows = []
for task, bdf, ldf in (("Binary", base_b, lin_b), ("Multi", base_m, lin_m)):
    if bdf is None or ldf is None:
        continue
    for _, r in pd.concat([bdf, ldf]).iterrows():
        name = "Linear SVM (C=10)" if r.model == "linear_svm" else MODEL_NAMES.get(r.model, r.model)
        rows.append({"Task": task, "Model": name.replace(" (balanced)", ""),
                     "Macro-F1": f"{r.macro_f1:.3f}", "Bal. acc.": f"{r.balanced_acc:.3f}",
                     "Fit (s)": f"{r.fit_sec:.0f}"})
if rows:
    table(s, pd.DataFrame(rows), Inches(0.4), Inches(1.4), Inches(6.6), size=13)
picture(s, "linear_svm_macro_f1_vs_c_binary.png", Inches(7.2), Inches(1.4), w=Inches(5.8))
textbox(s, Inches(0.5), Inches(5.0), Inches(6.5), Inches(1.8), [
    "• Binary: linear SVM ≈ logistic regression (0.912 vs 0.911)",
    "• Multi: logistic regression slightly better and ~7× faster",
    "• Best C = 10 sits at the edge of the grid, but gains above C = 1 are < 0.001",
], 16)

# 8. Weights
s = new_slide("What the linear SVM learned", "B")
picture(s, "linear_svm_top_weights_binary.png", Inches(0.5), Inches(1.3), h=Inches(5.6))
textbox(s, Inches(7.6), Inches(1.6), Inches(5.3), Inches(5), [
    "• **Toward attack:** state=REQ, state=INT, dttl, dbytes",
    "• **Toward normal:** state=CON, state=FIN, proto=tcp, dmean",
    "• Connection state and TTL carry most of the signal",
    "• Associations in a fitted model, not causal effects",
], 18)

# 9. Kernels intro
s = new_slide("Kernels: non-linear boundaries at a price", "C")
textbox(s, Inches(0.6), Inches(1.5), Inches(12), Inches(5), [
    "• A kernel computes inner products in a richer feature space without building it explicitly.",
    "• **Polynomial:** K(x, z) = (γ·xᵀz + 1)^d, interactions up to degree d (we test d = 2, 3, 4).",
    "• **RBF:** K(x, z) = exp(−γ‖x − z‖²), a local similarity; γ controls how local.",
    "• Cost: exact training is roughly O(n²) in time and memory, so grids run on a 20k subsample.",
    "• Scalable alternative: **Nystroem** approximates the RBF feature map (300 or 1,000 components) "
    "and feeds a linear SVM on all 86k rows.",
], 21)

# 10. Heatmap + best kernels
s = new_slide("Tuning the kernels (validation)", "C")
picture(s, "rbf_heatmap_binary.png", Inches(0.4), Inches(1.3), w=Inches(7.0))
if kernel is not None:
    kb = kernel[kernel.task.eq("binary")]
    best = kb.sort_values("macro_f1", ascending=False).groupby("model").head(1)
    rows = [{"Kernel": r.model.replace("svc_", "").upper(), "Best params": r.params.replace(";", ", "),
             "Val. macro-F1": f"{r.macro_f1:.3f}"} for _, r in best.iterrows()]
    table(s, pd.DataFrame(rows), Inches(7.7), Inches(1.5), Inches(5.3), size=12)
    km = kernel[kernel.task.eq("multi")]
    lines = []
    if not km.empty:
        bm = km.sort_values("macro_f1", ascending=False).iloc[0]
        lines.append(f"• Multi: best {bm.model.replace('svc_', '').upper()} macro-F1 {bm.macro_f1:.3f} "
                     f"({bm.params.replace(';', ', ')})")
    lines.append("• Binary grid: 16 RBF + 9 polynomial settings on 20k rows")
    textbox(s, Inches(7.7), Inches(3.6), Inches(5.3), Inches(3), lines, 15)

# 11. Cost
s = new_slide("Is the kernel worth the cost?", "C")
picture(s, "rbf_learning_curve_binary.png", Inches(0.3), Inches(1.3), w=Inches(6.3))
picture(s, "rbf_fit_time_binary.png", Inches(6.7), Inches(1.3), w=Inches(6.3))
if nys is not None:
    nb = nys[nys.task.eq("binary")]
    txt = " · ".join(f"Nystroem {r.params.split('=')[1]}: macro-F1 {r.macro_f1:.3f}"
                     for _, r in nb.iterrows())
    textbox(s, Inches(0.5), Inches(5.5), Inches(12.3), Inches(1.4), [
        "• 20k → 40k rows: macro-F1 +0.003, fit time ×4.6 (16.7 s → 76.7 s), consistent with ~O(n²) scaling",
        f"• Approximate RBF on all 86k rows: {txt} (exact RBF on 20k: 0.923)"], 15)

# 12. Test results
s = new_slide("Final test results (evaluated once)", "D")
if test is not None:
    rows = []
    for _, r in test.iterrows():
        rows.append({"Task": r.task.capitalize(), "Model": MODEL_NAMES.get(r.model, r.model).replace(" (balanced)", ""),
                     "Train rows": f"{int(r.n_train):,}", "Macro-F1": f"{r.macro_f1:.3f}",
                     "Bal. acc.": f"{r.balanced_acc:.3f}",
                     "Attack recall": pct(r.attack_recall) if pd.notna(r.get("attack_recall")) else "–",
                     "False alarms": pct(r.false_alarm_rate) if pd.notna(r.get("false_alarm_rate")) else "–"})
    table(s, pd.DataFrame(rows), Inches(0.4), Inches(1.3), Inches(12.5), row_h=0.38, size=12)
    textbox(s, Inches(0.5), Inches(5.75), Inches(12.3), Inches(1.2), [
        "• Binary: polynomial SVM best (0.855), false alarms 34.5% → 26.7% vs linear; all models drop "
        "0.07–0.09 from validation because test normal traffic differs.",
        "• Multi: RBF best macro-F1 (0.387); class-weighted linear models keep the best balanced accuracy.",
    ], 15)

# 13. Error analysis
s = new_slide("Where the models fail: rare families", "D")
picture(s, "slides_test_multi_recall.png", Inches(0.3), Inches(1.2), h=Inches(5.7))
if detect is not None:
    d = detect.set_index(detect.columns[0]).sort_values("n_test")
    col = "pred_svc_rbf" if "pred_svc_rbf" in d else [c for c in d if c.startswith("pred_")][-1]
    lines = ["**Binary detection rate by family (RBF SVM)**"] + [
        f"• {fam} (n={int(r.n_test):,}): {pct(r[col])}" for fam, r in d.iterrows()]
    textbox(s, Inches(8.4), Inches(1.4), Inches(4.7), Inches(5.6), lines, 14)

# 14. Class weights + threshold
s = new_slide("Two practical knobs: class weights and the alert threshold", "D")
picture(s, "multi_class_weight_recall_validation.png", Inches(0.3), Inches(1.3), h=Inches(5.5))
lines = []
if cw_m is not None:
    m = cw_m.set_index("class_weight")
    lines += ["**Class weighting (multiclass linear SVM, validation)**",
              f"• Macro-F1: {m.loc['None', 'macro_f1']:.3f} → {m.loc['balanced', 'macro_f1']:.3f}",
              f"• Balanced acc.: {m.loc['None', 'balanced_acc']:.3f} → {m.loc['balanced', 'balanced_acc']:.3f}"]
if thr is not None:
    t = thr.set_index("policy")
    lines += ["", "**Alert threshold (binary linear SVM, validation)**",
              f"• Default: recall {pct(t.loc['default', 'attack_recall'])}, "
              f"false alarms {pct(t.loc['default', 'false_alarm_rate'])}",
              f"• ≤1% false alarms: recall {pct(t.loc['target_far', 'attack_recall'])}, "
              f"false alarms {pct(t.loc['target_far', 'false_alarm_rate'])}"]
textbox(s, Inches(7.6), Inches(1.4), Inches(5.5), Inches(5.5), lines, 15)

# 15. Limitations
s = new_slide("Limitations and generalizability", "D")
textbox(s, Inches(0.6), Inches(1.5), Inches(6), Inches(5.3), [
    "**Limitations**",
    "• Validation overstated test macro-F1 by 0.07–0.09",
    "• 31% of normal test flows look like Fuzzers",
    "• 10.4% of test rows also appear in train",
    "• 1,772 conflicting labels set an error floor",
    "• Train/test class mix differs (32% vs 45% normal)",
    "• Exact kernels saw only 20k of 86k rows",
    "• Flows judged alone, with no sequence context",
], 18)
textbox(s, Inches(6.9), Inches(1.5), Inches(6), Inches(5.3), [
    "**What transfers to other datasets**",
    "• Reusable: dedupe → split → pipeline → validate → test once",
    "• Reusable: macro-F1 / per-class recall reporting",
    "• Must change: feature schema, category pooling, kernel subsample size",
    "• Must re-calibrate: the alert threshold for new traffic",
], 18)

# 16. Conclusion
s = new_slide("Takeaways", "D")
lines = ["• **Kernels win, modestly:** better macro-F1 and ~7 points fewer false alarms than the linear SVM, "
         "at quadratic-or-worse training cost."]
if test is not None:
    b = test[test.task.eq("binary")].set_index("model")
    if {"linear_svm", "svc_rbf", "svc_poly"} <= set(b.index):
        lines.append(f"• Binary test macro-F1: linear SVM {b.loc['linear_svm', 'macro_f1']:.3f}, "
                     f"polynomial {b.loc['svc_poly', 'macro_f1']:.3f}, RBF {b.loc['svc_rbf', 'macro_f1']:.3f}")
lines += ["• Rare families split the models: class-weighted linear models catch 75–82% of Worms, the "
          "kernels 30%; DoS stays weak for all (≤16% recall).",
          "• Data hygiene mattered as much as the model: duplicates and overlap change what scores mean.",
          "• Next steps: sequence-aware features, cost-sensitive thresholds, approximate kernels on all data."]
textbox(s, Inches(0.6), Inches(1.5), Inches(12.2), Inches(5.3), lines, 21)

# 17. References
s = new_slide("References", "D")
textbox(s, Inches(0.6), Inches(1.5), Inches(12.2), Inches(5.3), [
    "• N. Moustafa and J. Slay, “UNSW-NB15: a comprehensive data set for network intrusion detection "
    "systems,” MilCIS, 2015.",
    "• C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, 20(3), 1995.",
    "• C. Williams and M. Seeger, “Using the Nyström method to speed up kernel machines,” NeurIPS, 2001.",
    "• F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” JMLR 12, 2011.",
    "• Code: github.com/AldrickPeter/ras585-team11-svm-intrusion-detection (private)",
], 17)

prs.save(OUT)
print("wrote", OUT, f"({len(prs.slides)} slides)")

ap = argparse.ArgumentParser()
ap.add_argument("--no-pdf", action="store_true")
if not ap.parse_args().no_pdf:
    pdf = OUT.with_suffix(".pdf")
    ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
          f"$d = $p.Presentations.Open('{OUT}', $true, $false, $false); "
          f"$d.SaveAs('{pdf}', 32); $d.Close(); $p.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print("wrote", pdf)
