"""Assemble the written report from the Markdown section files into
report/Team11_Report.docx, then export report/Team11_Report.pdf with Word.

Run: python report/build_report.py   (add --no-pdf to skip the Word export)

Markdown supported: # / ## / ### headings, paragraphs, '- ' bullets, '1. ' numbered
items, **bold**, `code`, pipe tables, and images as ![caption](path relative to repo root).
"""
import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
SECTIONS = ["member_a.md", "member_b.md", "member_c.md", "member_d.md", "references.md",
            "contributions.md"]
TITLE = "Support Vector Machines and Kernels for Network-Intrusion Detection on UNSW-NB15"
SUBTITLE = "RAS 585 Machine Learning and AI, Final Project, Team 11 (Topic 7)"
AUTHORS = "Aldrick Peter · YanBai Lin · Yi-Hung Ting · Brian (BBQ0913)"

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def add_runs(par, text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            par.add_run(part)


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    table = doc.add_table(rows=len(cells), cols=len(cells[0]))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(cells):
        for j, val in enumerate(row[: len(cells[0])]):
            par = table.cell(i, j).paragraphs[0]
            add_runs(par, val)
            for run in par.runs:
                run.font.size = Pt(9)
                run.bold = run.bold or i == 0
    doc.add_paragraph()


def add_image(doc, caption, rel_path, fig_no):
    path = ROOT / rel_path
    if not path.exists():
        doc.add_paragraph(f"[missing figure: {rel_path}]")
        return fig_no
    doc.add_picture(str(path), width=Inches(5.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(f"Figure {fig_no}. {caption}")
    run.italic = True
    run.font.size = Pt(9)
    return fig_no + 1


def render(doc, text, fig_no):
    lines = text.splitlines()
    i, para = 0, []

    def flush():
        if para:
            add_runs(doc.add_paragraph(), " ".join(para))
            para.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("    ") and not para:      # indented code block -> skip in report
            i += 1
            continue
        m_img = re.fullmatch(r"!\[(.*)\]\((.*)\)", line.strip())
        if not line.strip():
            flush()
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            doc.add_heading(line.lstrip("#").strip(), level=min(level, 3))
        elif m_img:
            flush()
            fig_no = add_image(doc, m_img.group(1), m_img.group(2), fig_no)
        elif line.lstrip().startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            add_table(doc, rows)
            continue
        elif re.match(r"^\s*- ", line):
            flush()
            add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*- ", "", line))
        elif re.match(r"^\s*\d+\. ", line):
            flush()
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+\. ", "", line))
        else:
            para.append(line.strip())
        i += 1
    flush()
    return fig_no


def build(pdf: bool):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Inches(1)
    for lvl, size in ((1, 15), (2, 12.5), (3, 11.5)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.size = Pt(size)
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(TITLE)
    r.bold, r.font.size = True, Pt(18)
    for line in (SUBTITLE, AUTHORS):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(line).font.size = Pt(11)

    fig_no = 1
    for name in SECTIONS:
        path = REPORT / name
        if not path.exists():
            print(f"skipping missing section {name}", file=sys.stderr)
            continue
        text = path.read_text(encoding="utf-8")
        if name == "member_b.md":   # B wrote a standalone file; renumber it into the report
            text = text.replace("# Member B — Baselines and linear SVM", "# 5. Baselines and Linear SVM")
            text = re.sub(r"^## ", "## 5.x ", text, flags=re.M)
            n = iter(range(1, 20))
            text = re.sub(r"^## 5\.x ", lambda m: f"## 5.{next(n)} ", text, flags=re.M)
            # Team-facing notes, not report content: drop the slide checklist and the
            # hand-off sentence to Member A, and show the figures the text refers to.
            text = re.split(r"^## 5\.\d+ Slide-ready interpretation", text, flags=re.M)[0]
            text = re.sub(r"\s*Member\s+A should use these validation results[^.]*\.", "", text)
            text += ("\n![Validation macro-F1 against C for the binary linear SVM, with and without "
                     "class weighting.](results/figures/linear_svm_macro_f1_vs_c_binary.png)\n\n"
                     "![Largest positive (attack) and negative (normal) coefficients of the selected "
                     "binary linear SVM.](results/figures/linear_svm_top_weights_binary.png)\n")
        fig_no = render(doc, text, fig_no)

    out = REPORT / "Team11_Report.docx"
    doc.save(out)
    print("wrote", out)
    if pdf:
        export_pdf(out)


def export_pdf(docx_path: Path):
    """Export through Word's COM interface via PowerShell (no pywin32 needed)."""
    import subprocess
    pdf = docx_path.with_suffix(".pdf")
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx_path}'); $d.SaveAs([ref]'{pdf}', [ref]17); "
          f"$d.Close($false); $w.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print("wrote", pdf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    build(not ap.parse_args().no_pdf)
