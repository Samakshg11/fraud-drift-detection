"""Build the Capstone Project-I report (DOCX + PDF).

The report follows the prescribed CSE339 structure exactly:

    1 Introduction
      1.1 Objective of the project   1.2 Description   1.3 Scope
    2 Use Case Model
    3 System Description
      3.1 User profiles   3.2 Assumptions   3.3 Functional   3.4 Non-functional
    4 Design
      4.1 System design   4.2 E-R diagram   4.3 DFDs   4.4 Database design
    5 Scheduling and Estimates
    Annexure A - Experimental Results
    References

Formatting: Times New Roman 12 pt body, 1.5 line spacing, justified text,
16/14 pt headings, black-and-white tables and figures, page numbers in the
footer and a table of contents with real page numbers.

The TOC is solved in two passes: build the DOCX, convert it to PDF with
LibreOffice, locate every heading/caption in the PDF, then rebuild with the
resolved page numbers and convert again.

Run:  venv/bin/python scripts/make_report.py
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_LINE_SPACING,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures" / "report"
DOCX = ROOT / "docs" / "project_report.docx"
PDF = ROOT / "docs" / "project_report.pdf"

TEXT_WIDTH_CM = 15.9
BLACK = RGBColor(0, 0, 0)

TEAM = [
    ("Ishani", "Data Engineer", "Data acquisition, cleaning, EDA"),
    ("Samaksh Garg", "Leakage-Free Pipeline Lead", "Splits, preprocessing, encoders, tests"),
    ("Harsh Kumar", "Feature Engineering Lead", "Past-only aggregates and time features"),
    ("Ram", "Modelling Lead", "Model factories, tuning, evaluation"),
    ("Ayush", "Drift Analysis Lead", "PSI, KS test, ADWIN/DDM/Page-Hinkley"),
    ("Sanika", "Retraining and Report Lead", "Retraining strategies, costs, report"),
]


# ---------------------------------------------------------------------------
# low-level formatting helpers
# ---------------------------------------------------------------------------
def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name = "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Times New Roman")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = BLACK


def force_black(style):
    rpr = style.element.get_or_add_rPr()
    color = rpr.find(qn("w:color"))
    if color is None:
        color = OxmlElement("w:color")
        rpr.append(color)
    for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
        if color.get(qn(attr)) is not None:
            del color.attrib[qn(attr)]
    color.set(qn("w:val"), "000000")


def add_bottom_border(paragraph, size=4):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), "000000")
    pbdr.append(bottom)


def add_field(paragraph, code, placeholder="1", size=10):
    run = paragraph.add_run()
    set_run_font(run, size=size)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {code} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)


def cell_margins(table, left=0.08, right=0.08, top=0.03, bottom=0.03):
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, value in (("left", left), ("right", right), ("top", top), ("bottom", bottom)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(int(value * 567)))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblpr.append(mar)


def mark_header_row(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def no_split(row):
    trpr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    trpr.append(cant)


def set_table_borders(table, size=4):
    tblpr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblpr.append(borders)


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------
class Report:
    def __init__(self, entries=None, page_map=None, collect=False):
        self.doc = Document()
        self.entries = entries if entries is not None else []
        self.page_map = page_map or {}
        self.collect = collect
        self.table_no = 0
        self.figure_no = 0
        self._setup_page()
        self._setup_styles()

    # -- document setup -----------------------------------------------------
    def _setup_page(self):
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.header_distance = Cm(1.25)
        section.footer_distance = Cm(1.25)
        section.different_first_page_header_footer = True

    def _setup_styles(self):
        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        normal.font.color.rgb = BLACK
        rpr = normal.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), "Times New Roman")
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        specs = {
            "Heading 1": (16, True, 0, 12),
            "Heading 2": (14, True, 12, 6),
            "Heading 3": (12, True, 10, 4),
        }
        for name, (size, bold, before, after) in specs.items():
            style = styles[name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(size)
            style.font.bold = bold
            style.font.italic = False
            force_black(style)
            rpr = style.element.get_or_add_rPr()
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = OxmlElement("w:rFonts")
                rpr.insert(0, rfonts)
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rfonts.set(qn(attr), "Times New Roman")
            pf = style.paragraph_format
            pf.space_before = Pt(before)
            pf.space_after = Pt(after)
            pf.keep_with_next = True
            pf.line_spacing = 1.5
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

        # caption style
        from docx.enum.style import WD_STYLE_TYPE

        caption = styles.add_style("Report Caption", WD_STYLE_TYPE.PARAGRAPH)
        caption.base_style = styles["Normal"]
        caption.font.name = "Times New Roman"
        caption.font.size = Pt(11)
        caption.font.color.rgb = BLACK
        caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.line_spacing = 1.0
        caption.paragraph_format.space_before = Pt(4)
        caption.paragraph_format.space_after = Pt(12)

    # -- running header / footer -------------------------------------------
    def _header_footer(self):
        section = self.doc.sections[0]
        header = section.header
        p = header.paragraphs[0]
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT
        )
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        left = p.add_run("CSE339  Capstone Project-I")
        right = p.add_run("\tLeakage-Free and Drift-Aware Fraud Detection")
        for run in (left, right):
            set_run_font(run, size=9)
        add_bottom_border(p, size=4)

        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run("Page ")
        set_run_font(run, size=10)
        add_field(p, "PAGE")
        run = p.add_run(" of ")
        set_run_font(run, size=10)
        add_field(p, "NUMPAGES")

    # -- generic content ----------------------------------------------------
    def _register(self, kind, label, search, level=None):
        if self.collect:
            self.entries.append(
                {
                    "key": f"{kind}:{label}",
                    "kind": kind,
                    "label": label,
                    "search": search,
                    "level": level,
                }
            )

    @staticmethod
    def _rich(paragraph, text, size=12):
        for i, part in enumerate(text.split("**")):
            if not part:
                continue
            run = paragraph.add_run(part)
            set_run_font(run, size=size, bold=(i % 2 == 1))

    def para(self, text, *, space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = self.doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        self._rich(p, text)
        return p

    def bullet(self, text, *, level=0):
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.8 + 0.6 * level)
        p.paragraph_format.first_line_indent = Cm(-0.4)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.5
        self._rich(p, text)
        return p

    def numbered(self, marker, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(f"{marker}\t")
        set_run_font(run, size=12, bold=True)
        self._rich(p, text)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
        return p

    def h1(self, number, title, *, page_break=True, toc=True):
        label = f"{number} {title}".strip() if number else title
        if page_break:
            self.doc.add_page_break()
        p = self.doc.add_paragraph(style="Heading 1")
        run = p.add_run(label)
        set_run_font(run, size=16, bold=True)
        if toc:
            self._register("section", label, label, level=1)
        return p

    def h2(self, number, title):
        label = f"{number} {title}"
        p = self.doc.add_paragraph(style="Heading 2")
        run = p.add_run(label)
        set_run_font(run, size=14, bold=True)
        self._register("section", label, label, level=2)
        return p

    def h3(self, title):
        p = self.doc.add_paragraph(style="Heading 3")
        run = p.add_run(title)
        set_run_font(run, size=12, bold=True)
        return p

    # -- captions -----------------------------------------------------------
    def _caption(self, label, text, *, above):
        p = self.doc.add_paragraph(style="Report Caption")
        p.paragraph_format.keep_with_next = above
        run = p.add_run(label)
        set_run_font(run, size=11, bold=True)
        run = p.add_run(text)
        set_run_font(run, size=11)
        return p

    def table(self, caption, headers, rows, widths, *, font_size=10.5, align=None):
        self.table_no += 1
        label = f"Table {self.table_no}. "
        self._register("table", f"Table {self.table_no}", f"Table {self.table_no}.", level=None)
        self._caption(label, caption, above=True)

        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = self.doc.styles["Table Grid"]
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        set_table_borders(table)
        cell_margins(table)

        widths = [Cm(w) for w in widths]
        for i, width in enumerate(widths):
            table.columns[i].width = width

        header = table.rows[0]
        mark_header_row(header)
        no_split(header)
        for i, text in enumerate(headers):
            cell = header.cells[i]
            cell.width = widths[i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(text)
            set_run_font(run, size=font_size, bold=True)

        for r_idx, row in enumerate(rows):
            tr = table.add_row()
            no_split(tr)
            for i, text in enumerate(row):
                cell = tr.cells[i]
                cell.width = widths[i]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                p = cell.paragraphs[0]
                if align and align[i] == "c":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif align and align[i] == "r":
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                self._rich(p, str(text), size=font_size)
        # keep a small gap after the table
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = 1.0
        return table

    def figure(self, filename, caption, *, width_cm=15.4):
        self.figure_no += 1
        label = f"Figure {self.figure_no}. "
        self._register(
            "figure", f"Figure {self.figure_no}", f"Figure {self.figure_no}."
        )
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(FIG / filename), width=Cm(width_cm))
        self._caption(label, caption, above=False)

    # -- front matter -------------------------------------------------------
    def cover(self):
        for _ in range(3):
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(18)
        run = p.add_run("CSE339  ·  CAPSTONE PROJECT-I")
        set_run_font(run, size=13, bold=True)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run("Leakage-Free and Drift-Aware\nCredit Card Fraud Detection")
        set_run_font(run, size=26, bold=True)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        run = p.add_run("Project Report")
        set_run_font(run, size=16)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(28)
        add_bottom_border(p, size=8)
        run = p.add_run(" ")
        set_run_font(run, size=2)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(14)
        run = p.add_run("Submitted by")
        set_run_font(run, size=12, italic=True)

        table = self.doc.add_table(rows=0, cols=3)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        widths = [Cm(4.4), Cm(6.0), Cm(5.5)]
        for name, role, modules in TEAM:
            row = table.add_row()
            for i, text in enumerate((name, role, modules)):
                cell = row.cells[i]
                cell.width = widths[i]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
                )
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(2)
                run = p.add_run(text)
                set_run_font(run, size=11, bold=(i == 0))

        for _ in range(3):
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run("Department of Computer Science and Engineering")
        set_run_font(run, size=12, bold=True)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run("December 2026")
        set_run_font(run, size=12)

    def abstract(self):
        self.doc.add_page_break()
        p = self.doc.add_paragraph(style="Heading 1")
        run = p.add_run("Abstract")
        set_run_font(run, size=16, bold=True)

        self.para(
            "Credit card fraud detection is a highly imbalanced, time-dependent "
            "learning problem. Reported gains are frequently artefacts of **data "
            "leakage** (random splits, statistics fitted before splitting, or "
            "target encodings computed on the full dataset) and of evaluating a "
            "single static model on data whose distribution no longer matches "
            "training. This project builds a reproducible, leakage-free evaluation "
            "pipeline and uses it to answer three questions: how much do common "
            "leaky practices inflate performance; how quickly does a static model "
            "degrade as months pass; and which retraining strategy gives the best "
            "cost-aware trade-off. The pipeline enforces chronological month "
            "splits, walk-forward validation, train-fold-only fitting, past-only "
            "encoders and past-only aggregates, and it quarantines a deliberately "
            "leaky baseline so that inflation can be measured rather than assumed. "
            "Experiments on 1,852,394 Sparkov transactions (24 months, 0.521% "
            "fraud) and 590,540 IEEE-CIS transactions (7 months, 3.50% fraud) show "
            "that leakage inflates PR-AUC from 0.0061 to 0.2275 on Sparkov and "
            "from 0.2519 to 0.4321 on IEEE-CIS. A static model decays from 0.0105 "
            "to 0.0045 PR-AUC over 21 months on Sparkov, while marginal feature "
            "distributions remain almost unchanged, identifying concept drift as "
            "the dominant cause. Sliding-window retraining gives the best PR-AUC "
            "on both datasets. The repository contains the complete pipeline, 80 "
            "automated tests, configuration, run logs and the scripts that "
            "regenerate every reported number."
        )
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run("Keywords: ")
        set_run_font(run, size=12, bold=True)
        run = p.add_run(
            "credit card fraud; data leakage; concept drift; walk-forward "
            "validation; retraining; imbalanced learning; reproducibility."
        )
        set_run_font(run, size=12)

    def _page_number(self, key):
        page = self.page_map.get(key)
        return str(page) if page is not None else "—"

    def toc(self):
        self.doc.add_page_break()
        p = self.doc.add_paragraph(style="Heading 1")
        run = p.add_run("Table of Contents")
        set_run_font(run, size=16, bold=True)

        for entry in self.entries:
            if entry["kind"] != "section" or entry["level"] not in (1, 2):
                continue
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Cm(0 if entry["level"] == 1 else 0.8)
            p.paragraph_format.tab_stops.add_tab_stop(
                Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            run = p.add_run(entry["label"])
            set_run_font(run, size=12, bold=(entry["level"] == 1))
            run = p.add_run("\t" + self._page_number(entry["key"]))
            set_run_font(run, size=12, bold=(entry["level"] == 1))

    def list_of(self, kind, title):
        self.doc.add_page_break()
        p = self.doc.add_paragraph(style="Heading 1")
        run = p.add_run(title)
        set_run_font(run, size=16, bold=True)
        for entry in self.entries:
            if entry["kind"] != kind:
                continue
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Cm(1.1)
            p.paragraph_format.first_line_indent = Cm(-1.1)
            p.paragraph_format.tab_stops.add_tab_stop(
                Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            run = p.add_run(entry["label"])
            set_run_font(run, size=12, bold=True)
            run = p.add_run("\t" + self._page_number(entry["key"]))
            set_run_font(run, size=12)

    # ======================================================================
    # body
    # ======================================================================
    def introduction(self):
        self.h1("1.", "Introduction")

        self.h2("1.1", "Objective of the project")
        self.para(
            "The project has exactly three objectives. They are deliberately "
            "narrow so that each one can be answered with a reproducible "
            "experiment rather than with an opinion."
        )
        self.numbered(
            "Objective 1 —",
            "**Build and validate a leakage-free, time-aware evaluation pipeline, "
            "and quantify how much a deliberately leaky protocol inflates "
            "fraud-detection performance.** The pipeline must use chronological "
            "month splits, walk-forward validation, train-fold-only fitting, "
            "past-only encoders and past-only aggregates. A quarantined leaky "
            "baseline provides the counterfactual.",
        )
        self.numbered(
            "Objective 2 —",
            "**Measure month-by-month degradation of a static model and determine "
            "whether it is explained by marginal feature drift or by concept "
            "drift.** Population Stability Index (PSI), Kolmogorov–Smirnov (KS) "
            "tests and three error-stream detectors (ADWIN, DDM, Page–Hinkley) "
            "are used to separate covariate shift from changes in the "
            "relationship between features and fraud.",
        )
        self.numbered(
            "Objective 3 —",
            "**Compare five retraining strategies under an explicit cost model and "
            "identify the best trade-off between PR-AUC and retraining cost.** "
            "The strategies are static, periodic, sliding-window, drift-triggered "
            "and recency-weighted, evaluated with a 10:1 false-negative to "
            "false-positive cost ratio.",
        )
        self.para(
            "All three objectives are complete. Objective 1 is evidenced by the "
            "leakage comparison on two datasets, Objective 2 by the degradation "
            "curves and drift statistics, and Objective 3 by the five-strategy "
            "comparison with measured training time. Table 1 summarises the "
            "mapping between objectives, evidence and status; the detailed "
            "numbers appear in Annexure A."
        )
        self.table(
            "Objective completion and supporting evidence",
            ["Objective", "Deliverable", "Evidence", "Status"],
            [
                [
                    "1. Leakage-free pipeline and inflation",
                    "Pipeline, leaky baseline, comparison script",
                    "Annexure A.2",
                    "Complete",
                ],
                [
                    "2. Degradation and drift diagnosis",
                    "PSI/KS tables, detector events, degradation curves",
                    "Annexure A.3",
                    "Complete",
                ],
                [
                    "3. Cost-aware retraining comparison",
                    "Five strategies, cost tracker, timings",
                    "Annexure A.4",
                    "Complete",
                ],
            ],
            [4.4, 5.0, 3.7, 2.5],
            font_size=10.5,
        )

        self.h2("1.2", "Description of the project")
        self.para(
            "**The problem.** A fraud detector scores a card transaction and "
            "must decide whether to approve, challenge or block it. Fraud is "
            "rare: 0.521% of the Sparkov transactions and 3.50% of the IEEE-CIS "
            "transactions in this study are fraudulent. Accuracy is therefore "
            "not a meaningful metric. A classifier that labels every transaction "
            "as legitimate would be correct on 99.479% of Sparkov rows and "
            "96.50% of IEEE-CIS rows while catching no fraud at all. The project "
            "therefore reports PR-AUC, recall at a fixed false-positive rate "
            "(1%), precision, recall, F1 and a cost derived from a 10:1 "
            "missed-fraud to false-alarm ratio, and it always reports the fraud "
            "base rate next to these metrics."
        )
        self.para(
            "**Two threats to validity.** The first is data leakage. If "
            "transactions are split at random, the same card, merchant or "
            "behavioural pattern can appear in both training and test data. If "
            "imputation, scaling, one-hot vocabularies or target encodings are "
            "fitted on the full dataset before splitting, information from the "
            "test period influences training. If aggregates use the current row "
            "or later rows, the feature already contains the answer. Each of "
            "these mistakes produces impressive but unrealisable scores. The "
            "second threat is temporal drift. Fraud tactics, merchant mix and "
            "customer behaviour change; a model trained once on early months is "
            "applied to later months whose joint distribution has moved. "
            "Marginal distributions may look stable while the decision boundary "
            "becomes stale, which is concept drift rather than simple covariate "
            "shift."
        )
        self.para(
            "**The system.** The project implements six co-operating layers. "
            "Data preparation converts the raw CSV files into a typed parquet "
            "table with a canonical timestamp and a month index. The "
            "leakage-free core creates chronological folds, fits every learned "
            "transformation on the training fold only, applies expanding "
            "past-only target and frequency encodings, and keeps a deliberately "
            "leaky baseline in a separate module for measurement. Feature "
            "engineering adds past-only rolling aggregates whose windows close "
            "on the left, so the current transaction is never included. The "
            "modelling layer builds the estimator and computes the metrics. The "
            "drift layer computes PSI and KS statistics and feeds per-transaction "
            "errors to ADWIN, DDM and Page–Hinkley detectors. The retraining "
            "layer refits the model under five policies and records both "
            "predictive quality and the cost of each refit. All behaviour is "
            "driven by a single configuration file, and 80 automated tests "
            "include explicit checks that future information cannot enter a "
            "training fold."
        )
        self.para(
            "**Headline results.** On Sparkov (1,852,394 rows, 24 months, 21 "
            "walk-forward test months) the leaky protocol reaches 0.2275 PR-AUC "
            "and 0.5611 recall at 1% FPR, while the leakage-free protocol "
            "reaches 0.0061 and 0.0328 — an inflation of roughly 37 times. On "
            "IEEE-CIS (590,540 rows, 7 months, 4 test folds) the corresponding "
            "values are 0.4321 versus 0.2519 PR-AUC, an inflation of about 1.7 "
            "times. The static model's PR-AUC falls from 0.0105 to 0.0045 over "
            "21 months on Sparkov and from 0.4236 to 0.1740 over the first three "
            "IEEE-CIS test months, even though PSI remains below 0.001 for "
            "Sparkov. Sliding-window retraining achieves the best mean PR-AUC on "
            "both datasets (0.0116 and 0.3797). The difference in leakage "
            "magnitude between the two datasets is itself informative: it "
            "depends on how strongly the leaked encoding correlates with the "
            "label, so a single inflation factor should never be assumed."
        )
        self.para(
            "**Related work.** The leakage taxonomy used here follows Kaufman "
            "et al. [1], who distinguish label, feature and distribution "
            "leakage, and Cawley and Talbot [2], who show how selection bias "
            "inflates cross-validated estimates. Credit-card-specific evidence "
            "that random splits and global resampling overstate performance is "
            "given by Dal Pozzolo et al. [3], while Carcillo et al. [4] "
            "demonstrate the value of combining supervised and unsupervised "
            "signals under temporal evaluation. Concept-drift terminology and "
            "detection families are surveyed by Gama et al. [5]; ADWIN [6], "
            "Page–Hinkley/CUSUM [7] and DDM [8] supply the three error-stream "
            "detectors used in this project. PR-AUC is preferred to ROC-AUC for "
            "the reasons set out by Davis and Goadrich [9], and the gradient "
            "boosting implementation available to the team is described by Chen "
            "and Guestrin [10]. The two datasets are the public IEEE-CIS "
            "benchmark [11] and the Sparkov synthetic transaction generator "
            "[12]."
        )

        self.h2("1.3", "Scope of the project")
        self.para(
            "The scope is defined by what can be demonstrated with the two "
            "available datasets and the team's hardware. The project is an "
            "evaluation study and a reference pipeline, not a production "
            "decision system."
        )
        self.table(
            "Scope boundaries",
            ["In scope", "Out of scope", "Reason"],
            [
                [
                    "Binary transaction-level fraud classification",
                    "Account takeover, application fraud, AML typologies",
                    "Different label definitions and data",
                ],
                [
                    "Two public datasets: Sparkov and IEEE-CIS",
                    "Proprietary bank data",
                    "No data-sharing agreement",
                ],
                [
                    "Monthly walk-forward evaluation and drift diagnosis",
                    "Intra-day or streaming latency guarantees",
                    "Month granularity matches the label horizon",
                ],
                [
                    "Five retraining policies with measured runtime",
                    "Full hyperparameter search at every refit",
                    "Computational budget (8 GB RAM)",
                ],
                [
                    "Logistic Regression as the reported model",
                    "Large-scale XGBoost/Random Forest benchmarks",
                    "Runtime; factories support them for future work",
                ],
                [
                    "Reproducible artefacts: tables, figures, logs, tests",
                    "Live deployment, monitoring dashboards, PII handling",
                    "Research prototype, not production",
                ],
            ],
            [5.9, 5.7, 4.3],
            font_size=10,
        )
        self.para(
            "Within these boundaries the pipeline is complete: every reported "
            "number can be regenerated from the committed scripts and the "
            "configuration file, and every learned quantity is fitted strictly "
            "on past data."
        )

    def use_cases(self):
        self.h1("2.", "Use Case Model")
        self.para(
            "The system is used by a small set of technical actors. The use "
            "case model describes the externally visible behaviour only: "
            "preparing data, running an evaluation, analysing drift, comparing "
            "retraining policies and reproducing the results. It deliberately "
            "excludes internal implementation steps such as fitting a scaler, "
            "which are described in Section 4."
        )
        self.table(
            "Actors",
            ["Actor", "Type", "Description"],
            [
                [
                    "Researcher",
                    "Primary",
                    "Runs scripts, edits the configuration, inspects tables and figures.",
                ],
                [
                    "Data provider",
                    "Supporting",
                    "Supplies the raw Sparkov and IEEE-CIS CSV files; no interactive access.",
                ],
                [
                    "Examiner / reviewer",
                    "Primary",
                    "Checks the protocol, the evidence and the reproducibility of results.",
                ],
                [
                    "Automated test suite",
                    "Supporting",
                    "Runs leakage and unit tests in continuous integration.",
                ],
            ],
            [4.2, 3.0, 8.7],
            font_size=10.5,
        )
        self.table(
            "Use cases",
            ["ID", "Use case", "Primary actor", "Goal"],
            [
                [
                    "UC1",
                    "Prepare time-ordered dataset",
                    "Researcher, data provider",
                    "Convert raw CSVs into a typed, time-sorted parquet table.",
                ],
                [
                    "UC2",
                    "Run leakage-free evaluation",
                    "Researcher",
                    "Compare the leaky and leakage-free protocols on identical data.",
                ],
                [
                    "UC3",
                    "Analyse drift and degradation",
                    "Researcher",
                    "Quantify monthly decay and attribute it to covariate or concept drift.",
                ],
                [
                    "UC4",
                    "Compare retraining strategies",
                    "Researcher",
                    "Rank five policies by PR-AUC, recall and monetary cost.",
                ],
                [
                    "UC5",
                    "Reproduce results and run tests",
                    "Examiner, test suite",
                    "Regenerate every table and confirm the leakage guarantees.",
                ],
            ],
            [1.4, 5.2, 4.2, 5.1],
            font_size=10.5,
        )
        self.figure("fig_usecase.png", "Use case model of the evaluation system", width_cm=15.8)
        self.para(
            "Two use cases carry most of the research value and are therefore "
            "specified in more detail."
        )
        self.h3("UC2 — Run leakage-free evaluation")
        self.para(
            "**Precondition:** a prepared parquet file exists and the "
            "configuration specifies the split, FPR target and costs. **Main "
            "flow:** (1) the researcher selects a dataset and model; (2) the "
            "system derives chronological month folds; (3) for each fold it "
            "fits preprocessing and encoders on the training months only; (4) it "
            "scores the next month and pools the out-of-fold predictions; (5) it "
            "runs the same data through the quarantined leaky baseline; (6) it "
            "writes both metric rows to CSV and a bar chart. **Postcondition:** "
            "two rows with PR-AUC, recall at 1% FPR, precision, recall, F1, cost "
            "and base rate exist. **Alternate flow:** if a fold contains only "
            "one class, the metric is reported as undefined rather than "
            "silently replaced by zero."
        )
        self.h3("UC3 — Analyse drift and degradation")
        self.para(
            "**Precondition:** at least four months of prepared data exist. "
            "**Main flow:** (1) the first configured number of months becomes "
            "the reference window; (2) PSI and KS statistics are computed for "
            "every later month and numeric feature; (3) a static model is "
            "trained once and its per-transaction errors are streamed to ADWIN, "
            "DDM and Page–Hinkley; (4) the model is re-scored month by month to "
            "produce the degradation curve; (5) events, statistics and the "
            "curve are saved. **Postcondition:** the researcher can state "
            "whether performance fell while marginal distributions stayed "
            "stable. **Alternate flow:** a month with fewer than two classes is "
            "skipped by the detectors and flagged in the report."
        )
        self.table(
            "Traceability from use cases to objectives",
            ["Use case", "Objective 1", "Objective 2", "Objective 3"],
            [
                ["UC1 Prepare data", "Supports", "Supports", "Supports"],
                ["UC2 Leakage-free evaluation", "Primary", "—", "—"],
                ["UC3 Drift and degradation", "—", "Primary", "Supports"],
                ["UC4 Retraining comparison", "—", "Supports", "Primary"],
                ["UC5 Reproduce and test", "Verifies", "Verifies", "Verifies"],
            ],
            [7.0, 3.0, 3.0, 2.9],
            font_size=10.5,
            align=["l", "c", "c", "c"],
        )

    def system_description(self):
        self.h1("3.", "System Description")
        self.para(
            "This section describes who uses the system, what it assumes, and "
            "what it must do. Requirements are numbered so that the design in "
            "Section 4 and the tests in Annexure A can be traced back to them."
        )

        self.h2("3.1", "Customer/User Profiles")
        self.table(
            "User profiles",
            ["Profile", "Needs", "How the system serves them"],
            [
                [
                    "ML researcher (primary)",
                    "Fast, trustworthy comparisons; inspect intermediate artefacts",
                    "CLI scripts, CSV/PNG outputs, experiment log",
                ],
                [
                    "Team reviewer",
                    "Check that a change did not introduce leakage",
                    "Pinned leakage rules, 80 tests, git history",
                ],
                [
                    "Examiner / invigilator",
                    "Verify claims and reproduce a result",
                    "Config-driven runs, committed outputs, documented commands",
                ],
                [
                    "Future maintainer",
                    "Replace one role's module without breaking the pipeline",
                    "Typed interfaces, reference implementations, tests",
                ],
            ],
            [4.4, 5.6, 5.9],
            font_size=10.5,
        )

        self.h2("3.2", "Assumptions and Dependencies")
        self.table(
            "Assumptions and dependencies",
            ["ID", "Assumption or dependency", "Impact if violated"],
            [
                [
                    "A1",
                    "IEEE-CIS TransactionDT is a seconds offset from 2017-12-01.",
                    "Month labels shift, but leakage properties do not.",
                ],
                [
                    "A2",
                    "Fraud labels are available immediately (gap_days = 0).",
                    "Optimistic; a real chargeback lag needs an embargo.",
                ],
                [
                    "A3",
                    "One calendar month is a meaningful drift unit.",
                    "Finer or coarser units change the number of folds.",
                ],
                [
                    "A4",
                    "Raw CSVs are present locally and are never committed.",
                    "Runs fail fast with a clear message.",
                ],
                [
                    "A5",
                    "Python 3.11 with pinned dependencies from requirements.lock.txt.",
                    "Version drift may change floating-point details.",
                ],
                [
                    "A6",
                    "8 GB RAM and no GPU.",
                    "Tree models are slow; Logistic Regression is used for reported runs.",
                ],
                [
                    "A7",
                    "The fraud base rate is roughly stationary within a month.",
                    "Cost estimates become unstable for very small months.",
                ],
                [
                    "A8",
                    "The operating threshold is chosen on the evaluation scores.",
                    "Recall@1%FPR is an upper bound; deployment needs a past-fitted threshold.",
                ],
            ],
            [1.2, 8.0, 6.7],
            font_size=10,
        )

        self.h2("3.3", "Functional Requirements")
        self.table(
            "Functional requirements",
            ["ID", "Requirement", "Module", "Status"],
            [
                ["FR-01", "Ingest Sparkov and IEEE-CIS raw CSV files.", "src/data/load.py", "Done"],
                ["FR-02", "Derive a canonical timestamp and month index; drop index columns.", "src/data/clean.py", "Done"],
                ["FR-03", "Create chronological month folds with an optional embargo.", "src/pipeline/splits.py", "Done"],
                ["FR-04", "Fit imputation, scaling and one-hot vocabularies on the training fold only.", "src/pipeline/preprocessing.py", "Done"],
                ["FR-05", "Provide expanding past-only target and frequency encoders with frozen test mappings.", "src/pipeline/encoders.py", "Done"],
                ["FR-06", "Compute past-only rolling aggregates with the current row excluded.", "src/features/aggregates.py", "Done"],
                ["FR-07", "Provide a quarantined leaky baseline for measuring inflation.", "src/pipeline/leaky_baseline.py", "Done"],
                ["FR-08", "Compute PR-AUC, recall@FPR, precision, recall, F1, cost and base rate.", "src/evaluation/metrics.py", "Done"],
                ["FR-09", "Compute PSI and KS statistics per month and feature.", "src/drift/psi.py, ks.py", "Done"],
                ["FR-10", "Stream prediction errors to ADWIN, DDM and Page–Hinkley.", "src/drift/detectors.py", "Done"],
                ["FR-11", "Implement static, periodic, sliding, drift-triggered and weighted retraining.", "src/retraining/strategies.py", "Done"],
                ["FR-12", "Read every parameter from config.yaml and validate it at load time.", "src/config.py", "Done"],
                ["FR-13", "Write CSV tables, PNG figures and text logs for every run.", "scripts/*.py", "Done"],
                ["FR-14", "Prove the leakage guarantees with automated tests.", "tests/test_*.py", "Done"],
            ],
            [1.4, 8.3, 4.6, 1.6],
            font_size=9.8,
            align=["c", "l", "l", "c"],
        )

        self.h2("3.4", "Non-Functional Requirements")
        self.table(
            "Non-functional requirements",
            ["ID", "Requirement", "Target", "How it is met"],
            [
                ["NFR-01", "Reproducibility", "Identical outputs for a fixed seed", "Seed 42 set for Python, NumPy and estimators"],
                ["NFR-02", "Leakage guarantee", "No future information in a fold", "Ordering assertions, past-only transforms, explicit tests"],
                ["NFR-03", "Runtime", "Full Sparkov study under 30 min", "Measured ≈ 27 min for all three scripts"],
                ["NFR-04", "Memory", "Run within 8 GB", "Sparse one-hot matrices, float32 parquet"],
                ["NFR-05", "Portability", "macOS and Linux", "Pure Python; XGBoost imported lazily"],
                ["NFR-06", "Testability", "Suite under 5 s", "80 tests pass in ≈ 2.5 s on synthetic data"],
                ["NFR-07", "Traceability", "Every number has a command", "docs/experiment_log.md maps runs to artefacts"],
                ["NFR-08", "Privacy", "No raw or personal data in git", "data/, models/ and logs are git-ignored"],
            ],
            [1.5, 3.4, 4.6, 6.4],
            font_size=10,
            align=["c", "l", "l", "l"],
        )

    def design(self):
        self.h1("4.", "Design")
        self.para(
            "The design separates policy (what is allowed) from mechanism (how a "
            "step is executed). Time is the organising principle: every "
            "transformation has a direction in time, and the pipeline refuses to "
            "run when that direction is violated."
        )

        self.h2("4.1", "System design")
        self.para(
            "The diagram below shows the layered architecture. Data flows downward from "
            "the raw files to the artefacts; the dashed arrow on the right shows "
            "the retraining loop, which consumes new labels and refits the core "
            "without changing any leakage rule."
        )
        self.figure(
            "fig_architecture.png",
            "Layered system architecture with the retraining feedback loop",
            width_cm=15.8,
        )
        self.table(
            "Major components and responsibilities",
            ["Layer", "Module(s)", "Responsibility"],
            [
                ["Data preparation", "src/data/, scripts/prepare_data.py", "Load, clean, type-cast, derive timestamp and month, write parquet"],
                ["Leakage-free core", "src/pipeline/splits.py", "Chronological single split and expanding/sliding walk-forward folds"],
                ["Preprocessing", "src/pipeline/preprocessing.py", "Median imputation, scaling, frequency-capped one-hot encoding"],
                ["Encoders", "src/pipeline/encoders.py", "Expanding past-only target encoding; frozen mapping on test"],
                ["Feature engineering", "src/features/", "Past-only rolling count/sum/mean/std/max over 1 h, 24 h and 7 d"],
                ["Modelling", "src/models/factories.py", "Seeded Logistic Regression, Random Forest and XGBoost factories"],
                ["Evaluation", "src/evaluation/", "PR-AUC, recall@FPR, cost, base rate, plots"],
                ["Drift", "src/drift/", "PSI, KS, ADWIN/DDM/Page–Hinkley, degradation curve"],
                ["Retraining", "src/retraining/", "Five strategies and a cost/timing tracker"],
                ["Utilities", "src/utils/, src/config.py", "Configuration, seeding, logging, synthetic smoke data"],
            ],
            [3.2, 5.4, 7.3],
            font_size=9.8,
        )
        self.para(
            "**Leakage-free protocol.** The contract is enforced in the "
            "following order, and each step is covered by a test:"
        )
        for marker, text in [
            ("1.", "Sort by timestamp and assert that the maximum training time is strictly earlier than the minimum test time."),
            ("2.", "Split by calendar month; use expanding training windows for the leakage comparison and configurable expanding or sliding windows for retraining."),
            ("3.", "Fit imputation, scaling, one-hot vocabularies, encoders, resampling and thresholds on the training fold only."),
            ("4.", "Encode training rows with statistics from earlier rows only; encode test rows with the mapping frozen at the end of training."),
            ("5.", "Build aggregates with left-closed rolling windows so that the current transaction is excluded."),
            ("6.", "Pool out-of-fold predictions for the leakage-free metric and never shuffle within a time series."),
            ("7.", "Keep the leaky baseline in a separate module and label its output as a measurement artefact."),
        ]:
            self.numbered(marker, text)
        self.para(
            "The design choices that matter most are summarised in the next table, "
            "together with the alternative that was rejected. The table is "
            "intentionally blunt: every rejected alternative is a common "
            "practice that would have inflated the results."
        )
        self.table(
            "Key design decisions and rejected alternatives",
            ["Decision", "Chosen design", "Rejected alternative", "Why"],
            [
                ["Split", "Chronological months, walk-forward", "Random or stratified K-fold", "Random splits share cards and merchants across time"],
                ["Scaling / imputation", "Fit on training fold", "Fit on the full dataset", "Test statistics leak into training"],
                ["Categorical encoding", "Expanding past-only target encoding", "Global target or frequency encoding", "Global encoding uses future labels"],
                ["Aggregates", "closed='left', current row excluded", "Centred or right-closed windows", "The window would include the label's own transaction"],
                ["Resampling", "Training folds only", "Resample before splitting", "Synthetic fraud rows appear in test data"],
                ["Model selection", "Walk-forward evaluation", "Best score on shuffled CV", "Selection bias inflates the estimate"],
                ["Metric", "PR-AUC and recall@1% FPR", "Accuracy", "Accuracy is dominated by the legitimate class"],
            ],
            [3.0, 4.6, 4.2, 4.1],
            font_size=9.6,
        )

        self.h2("4.2", "E-R diagram")
        self.para(
            "The analytical store is deliberately simple: one transaction table "
            "plus metadata tables that describe datasets, folds, model runs and "
            "their metrics. The model makes the unit of evaluation explicit — a "
            "metric always belongs to a model run, and a model run always belongs "
            "to a fold. The diagram below shows the entities and cardinalities."
        )
        self.figure("fig_er.png", "Entity–relationship diagram of the analytical store", width_cm=15.8)
        self.table(
            "Entities and primary attributes",
            ["Entity", "Purpose", "Key attributes"],
            [
                ["Dataset", "Identifies a source dataset", "dataset_name, rows, months, fraud_rate"],
                ["Transaction", "One scored transaction", "transaction_id, timestamp, amount, is_fraud"],
                ["Card", "Card-level identity and history", "card_id, first_seen, n_transactions"],
                ["Merchant", "Merchant identity and category", "merchant_id, category, n_transactions"],
                ["Fold", "One chronological evaluation split", "fold_id, train_end, test_start"],
                ["ModelRun", "One fitted model under one strategy", "run_id, strategy, model, seed"],
                ["Metric", "Metric for one run and month", "metric_id, month, pr_auc, recall_fpr"],
            ],
            [3.0, 6.2, 6.7],
            font_size=10,
        )
        self.table(
            "Relationships and cardinalities",
            ["Relationship", "Cardinality", "Meaning"],
            [
                ["Dataset → Transaction", "1 : N", "A dataset contains many transactions"],
                ["Card → Transaction", "1 : N", "A card is used for many transactions"],
                ["Merchant → Transaction", "1 : N", "A merchant receives many transactions"],
                ["Dataset → Fold", "1 : N", "A dataset is evaluated with several folds"],
                ["Fold → Transaction", "1 : N", "A fold partitions transactions into train and test"],
                ["Fold → ModelRun", "1 : N", "A fold can be scored by several models or strategies"],
                ["ModelRun → Metric", "1 : N", "A run has one metric row per evaluated month"],
            ],
            [4.6, 2.8, 8.5],
            font_size=10.2,
            align=["l", "c", "l"],
        )

        self.h2("4.3", "DFD's")
        self.para(
            "The context diagram (Figure 4) treats the whole study as a single "
            "process. The level-1 diagram (Figure 5) opens it into five "
            "processes and three data stores, using Gane–Sarson notation. The "
            "external entities are the data provider, the researcher who sets "
            "the configuration, and the examiner who reads the report."
        )
        self.figure("fig_dfd_context.png", "Context-level data-flow diagram", width_cm=15.6)
        self.figure("fig_dfd_level1.png", "Level-1 data-flow diagram", width_cm=15.8)
        self.table(
            "Processes in the level-1 data-flow diagram",
            ["Process", "Input", "Output", "Description"],
            [
                ["1.0 Prepare data", "Raw CSV", "Prepared parquet", "Clean, type-cast, derive timestamp and month"],
                ["2.0 Split and encode", "Prepared parquet", "Fold matrices", "Chronological folds, train-only preprocessing, past-only encoders"],
                ["3.0 Train and evaluate", "Fold matrices", "Metrics, scores/errors", "Fit, score, compute PR-AUC and cost at 1% FPR"],
                ["4.0 Detect drift", "Scores/errors, features", "Drift events, PSI/KS", "PSI, KS and error-stream detectors"],
                ["5.0 Retrain and compare", "Drift events, labels", "Retrained model, results", "Five strategies, refit timing, cost tracking"],
            ],
            [3.4, 3.5, 3.6, 5.4],
            font_size=9.8,
        )
        self.table(
            "Data dictionary for the main flows",
            ["Flow", "Structure", "Notes"],
            [
                ["Raw CSV", "Original columns plus target", "Never modified in place"],
                ["Prepared parquet", "transaction_id, timestamp, month, features, is_fraud", "Typed, time-sorted, index columns dropped"],
                ["Fold matrices", "Sparse numeric design matrix", "Fitted per fold; test matrix uses frozen mappings"],
                ["Metrics", "One row per setup or per month", "PR-AUC, recall@FPR, precision, recall, F1, cost, base rate"],
                ["Drift statistics", "month × column", "PSI value; KS statistic and p-value"],
                ["Drift events", "month, method, flag", "ADWIN, DDM, Page–Hinkley"],
                ["Retraining results", "strategy × month", "PR-AUC, recall, cost, training rows, seconds"],
            ],
            [3.4, 6.2, 6.3],
            font_size=9.8,
        )

        self.h2("4.4", "Database Design")
        self.para(
            "A relational database is not required for a single-machine "
            "research pipeline, so the store is file-based: parquet for the "
            "transaction table and CSV for the result tables. The logical schema "
            "still follows the E-R model, which keeps the artefacts queryable "
            "with pandas and easy to diff in git. Raw and intermediate data are "
            "git-ignored; only aggregate result tables and figures are committed."
        )
        self.table(
            "Physical storage layout",
            ["Path", "Format", "Content", "Committed"],
            [
                ["data/raw/<dataset>/", "CSV", "Original Kaggle files", "No"],
                ["data/interim/<dataset>.parquet", "Parquet", "Cleaned, typed, time-sorted transactions", "No"],
                ["results/tables/*.csv", "CSV", "Metrics, PSI, KS, events, retraining costs", "Yes"],
                ["results/figures/*.png", "PNG", "Degradation, leakage and retraining charts", "Yes"],
                ["results/logs/*.log", "Text", "Run logs with row counts and fold boundaries", "No"],
                ["models/", "Joblib", "Optional persisted estimators", "No"],
            ],
            [5.4, 2.4, 6.5, 1.6],
            font_size=10,
            align=["l", "l", "l", "c"],
        )
        self.table(
            "Transaction table schema (logical)",
            ["Column", "Type", "Description"],
            [
                ["transaction_id", "string / int64", "Primary key from the source dataset"],
                ["timestamp", "datetime64", "Canonical event time"],
                ["month", "int32", "Calendar month index used for folds"],
                ["amount", "float32", "Transaction amount"],
                ["is_fraud", "int8", "Binary target (1 = fraud)"],
                ["feature_*", "numeric / category", "Dataset-specific predictors"],
            ],
            [3.6, 4.4, 7.9],
            font_size=10,
        )
        self.table(
            "Result tables and their grain",
            ["Table", "Grain", "Main columns"],
            [
                ["leakage_comparison_<dataset>", "setup", "pr_auc, recall_at_fpr, precision, recall, f1, cost, fraud_base_rate"],
                ["degradation_<dataset>", "month", "n_rows, n_fraud, pr_auc, recall_at_fpr, cost, fraud_base_rate"],
                ["psi_<dataset>", "month × column", "psi"],
                ["ks_<dataset>", "month × column", "ks_statistic, p_value"],
                ["drift_events_<dataset>", "month × method", "drift_detected"],
                ["retraining_metrics_<dataset>", "strategy × month", "pr_auc, recall_at_fpr, cost, base_rate"],
                ["retraining_costs_<dataset>", "strategy × month", "train_rows, seconds"],
            ],
            [5.0, 3.9, 7.0],
            font_size=9.6,
        )
        self.table(
            "Configuration parameters",
            ["Key", "Value", "Purpose"],
            [
                ["seed", "42", "Reproducibility"],
                ["split.train_months / test_months", "3 / 1", "Walk-forward window"],
                ["split.scheme", "expanding", "Training window growth"],
                ["split.gap_days", "0", "Embargo for late labels (assumption A2)"],
                ["fpr_target", "0.01", "Operating point for recall@FPR"],
                ["cost_fp / cost_fn", "1 / 10", "Cost ratio used in the cost metric"],
                ["preprocessing.one_hot_min_frequency", "100", "Rare-category bucket"],
                ["retraining.periodic_months", "1", "Periodic refit cadence"],
                ["retraining.half_life_months", "3", "Recency weighting"],
            ],
            [6.6, 3.0, 6.3],
            font_size=9.8,
        )

    def scheduling(self):
        self.h1("5.", "Scheduling and Estimates")
        self.para(
            "The project ran over twelve weeks in parallel with coursework. The "
            "plan below is the one the team followed; the actual dates of the "
            "experimental runs are recorded in docs/experiment_log.md."
        )

        self.h2("5.1", "Schedule")
        self.table(
            "Project schedule",
            ["Phase", "Weeks", "Main activities", "Deliverable", "Status"],
            [
                ["P0 Framing", "W1–W2", "Problem definition, leakage taxonomy, dataset choice", "Scope note", "Done"],
                ["P1 Data", "W2–W3", "Download, clean, time-sort, EDA", "Prepared parquet", "Done"],
                ["P2 Core", "W3–W5", "Splits, preprocessing, encoders, leaky baseline, tests", "Leakage-free pipeline", "Done"],
                ["P3 Features", "W4–W6", "Past-only aggregates and time features", "Feature modules", "Done"],
                ["P4 Models", "W5–W7", "Factories, metrics, cost model", "Evaluation layer", "Done"],
                ["P5 Drift", "W6–W7", "PSI, KS, ADWIN/DDM/Page–Hinkley", "Drift reports", "Done"],
                ["P6 Retraining", "W7–W9", "Five strategies, timing, second dataset", "Comparison tables", "Done"],
                ["P7 Write-up", "W9–W12", "Testing, report, slides, review paper", "Report and deck", "In progress"],
            ],
            [3.0, 1.8, 5.6, 3.5, 2.0],
            font_size=9.6,
            align=["l", "c", "l", "l", "c"],
        )
        self.figure("fig_gantt.png", "Twelve-week project schedule", width_cm=15.4)

        self.h2("5.2", "Effort and cost estimates")
        self.para(
            "Effort is reported as planned person-hours. The estimates were made "
            "at the start of the project and are included to show the relative "
            "weight of each role, not to claim precise accounting."
        )
        self.table(
            "Planned effort by role",
            ["Role", "Member", "Planned hours", "Main effort"],
            [
                ["Data Engineer", "Ishani", "60", "Acquisition, cleaning, schema, EDA"],
                ["Pipeline Lead", "Samaksh Garg", "90", "Splits, preprocessing, encoders, leaky baseline, integration"],
                ["Feature Engineering", "Harsh Kumar", "70", "Past-only aggregates, amount/time features, leakage checks"],
                ["Modelling", "Ram", "70", "Factories, tuning, metrics, cost model"],
                ["Drift Analysis", "Ayush", "70", "PSI, KS, detectors, degradation curves"],
                ["Retraining and Report", "Sanika", "80", "Strategies, cost tracking, report, slides"],
                ["Total", "", "440", "≈ 7.3 person-weeks"],
            ],
            [3.9, 3.0, 3.1, 5.9],
            font_size=10,
            align=["l", "l", "c", "l"],
        )
        self.table(
            "Measured compute cost of the reported runs",
            ["Run", "Sparkov", "IEEE-CIS"],
            [
                ["Leakage comparison", "≈ 6.5 min", "≈ 19 min"],
                ["Drift analysis", "≈ 2 min", "≈ 8 min"],
                ["Retraining experiments", "≈ 19 min", "≈ 80 min"],
                ["Full test suite (80 tests)", "≈ 2.5 s", "≈ 2.5 s"],
            ],
            [7.7, 4.1, 4.1],
            font_size=10.2,
            align=["l", "c", "c"],
        )

        self.h2("5.3", "Team responsibilities")
        self.para(
            "Each member owns one layer and can explain both its design and the "
            "evidence it produced. Ownership is aligned with the module "
            "boundaries so that a change in one area does not require editing "
            "another."
        )
        self.table(
            "Team responsibilities and viva ownership",
            ["Member", "Role", "Modules / artefacts", "Will explain"],
            [
                ["Ishani", "Data Engineer", "src/data/, scripts/prepare_data.py", "Cleaning rules, timestamp and month derivation, dataset statistics"],
                ["Samaksh Garg", "Pipeline Lead", "src/pipeline/, tests/test_splits.py, test_encoders.py, test_leaky_baseline.py", "Why each leakage rule exists and how it is tested"],
                ["Harsh Kumar", "Feature Engineering", "src/features/aggregates.py, amount_features.py, time_features.py", "Past-only windows, closed='left', train-only amount statistics"],
                ["Ram", "Modelling", "src/models/factories.py, src/evaluation/", "Model choices, PR-AUC vs ROC-AUC, cost metric"],
                ["Ayush", "Drift Analysis", "src/drift/, scripts/run_drift_analysis.py", "PSI/KS interpretation and detector thresholds"],
                ["Sanika", "Retraining and Report", "src/retraining/, scripts/run_retraining_experiments.py, paper/", "Strategy definitions, refit timing, cost trade-offs"],
            ],
            [3.0, 3.4, 5.3, 4.2],
            font_size=9.4,
        )

        self.h2("5.4", "Risks and mitigation")
        self.table(
            "Risk register",
            ["Risk", "Likelihood", "Impact", "Mitigation", "Status"],
            [
                ["IEEE-CIS download requires Kaggle verification", "High", "High", "Start with Sparkov; add IEEE when available", "Resolved"],
                ["8 GB RAM cannot fit tree models", "High", "Medium", "Use Logistic Regression for reported runs; lazy XGBoost imports", "Mitigated"],
                ["Drift detectors fire too often", "High", "Medium", "Report event counts and tune thresholds; do not over-claim", "Open"],
                ["Chargeback lag makes labels optimistic", "Medium", "High", "Document gap_days = 0 as an assumption", "Open"],
                ["Literature review not completed", "Medium", "High", "Assign two papers per member and schedule a review", "Open"],
                ["Merge conflicts across roles", "Medium", "Low", "Module ownership and small pull requests", "Managed"],
            ],
            [4.8, 2.2, 2.0, 5.1, 1.8],
            font_size=9.4,
            align=["l", "c", "c", "l", "c"],
        )

    def annexure(self):
        self.h1("Annexure A:", "Experimental Results")
        self.para(
            "This annexure contains the evidence for the three objectives. All "
            "numbers were produced by the committed scripts with seed 42 and are "
            "reproducible from the commands listed at the end of this annexure. "
            "Accuracy is never "
            "reported; the fraud base rate is shown wherever a metric could "
            "otherwise be misread."
        )

        self.h2("A.1", "Experimental setup")
        self.table(
            "Datasets and evaluation protocol",
            ["Property", "Sparkov", "IEEE-CIS"],
            [
                ["Rows", "1,852,394", "590,540"],
                ["Months", "24 (Jan 2019 – Dec 2020)", "7 (Dec 2017 – Jun 2018)"],
                ["Fraud base rate", "0.521%", "3.50%"],
                ["Features used", "9 numeric, 10 categorical", "377 numeric, 14 categorical"],
                ["Target-encoded columns", "street, dob", "R_emaildomain, P_emaildomain"],
                ["Train / test window", "3 / 1 month, expanding", "3 / 1 month, expanding"],
                ["Walk-forward test folds", "21", "4"],
                ["Model", "Logistic Regression", "Logistic Regression"],
                ["FPR target / cost ratio", "1% / 10:1", "1% / 10:1"],
            ],
            [5.4, 5.5, 5.0],
            font_size=10.2,
        )

        self.h2("A.2", "Objective 1 — leakage inflation")
        self.table(
            "Leaky versus leakage-free performance",
            ["Dataset", "Setup", "PR-AUC", "Recall@1% FPR", "Precision", "F1", "Cost"],
            [
                ["Sparkov", "Leaky", "0.227524", "0.561140", "0.227282", "0.323525", "12,152"],
                ["Sparkov", "Leakage-free", "0.006051", "0.032825", "0.015824", "0.021354", "95,276"],
                ["IEEE-CIS", "Leaky", "0.432078", "0.356400", "0.564801", "0.437027", "27,735"],
                ["IEEE-CIS", "Leakage-free", "0.251923", "0.247796", "0.483192", "0.327592", "78,595"],
            ],
            [2.3, 2.8, 2.1, 2.8, 2.1, 1.7, 1.9],
            font_size=9.6,
            align=["l", "l", "c", "c", "c", "c", "c"],
        )
        self.figure(
            "fig_leakage.png",
            "PR-AUC under the leaky and leakage-free protocols on both datasets",
            width_cm=15.5,
        )
        self.para(
            "The leaky protocol inflates PR-AUC by 37.6× on Sparkov and by 1.72× "
            "on IEEE-CIS. The absolute inflation is larger on Sparkov because its "
            "fraud rate is lower and its high-cardinality columns (street and date "
            "of birth) are strongly predictive when encoded globally. The IEEE-CIS "
            "inflation is smaller but still substantial. On both datasets the "
            "leakage-free cost is several times higher at the same FPR target, "
            "which is the practical consequence: a team that trusts the leaky "
            "number will under-staff manual review."
        )

        self.h2("A.3", "Objective 2 — degradation and drift")
        self.table(
            "Static-model degradation",
            ["Dataset", "First month", "Middle", "Last month", "Change"],
            [
                ["Sparkov (21 months)", "0.010502", "0.008183 (Dec 2019)", "0.004539", "−57%"],
                ["IEEE-CIS (4 months)", "0.423603", "0.173984 (May 2018)", "0.394383*", "−7% to −59%"],
            ],
            [4.4, 3.0, 3.4, 2.9, 2.2],
            font_size=10,
            align=["l", "c", "c", "c", "c"],
        )
        self.para(
            "*The final IEEE-CIS month contains only 2,754 transactions, so its "
            "metric is noisy and should not be read as a recovery."
        )
        self.table(
            "Drift statistics and detector events",
            ["Diagnostic", "Sparkov", "IEEE-CIS"],
            [
                ["Maximum single-month PSI", "0.000557 (lat)", "1.320514 (V145, May 2018)"],
                ["Largest mean PSI across months", "< 0.0001", "0.221824 (dist2)"],
                ["Maximum KS statistic", "0.007578 (amt)", "0.184118 (C9, Jun 2018)"],
                ["Share of KS tests with p < 0.05", "6.0%", "5.8%"],
                ["ADWIN events", "307", "89"],
                ["Page–Hinkley events", "17", "72"],
                ["DDM events", "922", "11"],
                ["Total events", "1,246", "172"],
            ],
            [6.6, 4.8, 4.5],
            font_size=10,
        )
        self.figure(
            "fig_degradation.png",
            "PR-AUC of a single static model, month by month",
            width_cm=15.5,
        )
        self.para(
            "On Sparkov, PSI stays below 0.001 for every feature and every month, "
            "and only 6% of KS tests reject equality at the 5% level. Marginal "
            "distributions are therefore almost unchanged while PR-AUC falls by "
            "more than half. That combination is the signature of concept drift: "
            "the inputs still look familiar, but their relationship to the label "
            "has changed. IEEE-CIS shows stronger covariate shift in a few "
            "columns, yet the sharp May 2018 drop coincides with a change in the "
            "fraud rate and in the error stream rather than with the largest PSI "
            "value, so concept drift remains the better explanation there too. "
            "The detector counts also show why thresholds matter: DDM fires 922 "
            "times on Sparkov, which is too often to drive retraining without "
            "calibration."
        )

        self.h2("A.4", "Objective 3 — retraining strategies")
        self.table(
            "Five retraining strategies on both datasets",
            ["Strategy", "Sparkov PR-AUC", "Sparkov recall", "Sparkov cost", "IEEE PR-AUC", "IEEE recall", "IEEE cost", "Train time (s)"],
            [
                ["Sliding window", "0.0116", "0.0149", "4,305", "0.3797", "0.2707", "19,800", "63 / 355"],
                ["Static", "0.0102", "0.0103", "4,361", "0.3444", "0.2383", "19,975", "2 / 106"],
                ["Recency-weighted", "0.0083", "0.0368", "4,410", "0.3794", "0.2723", "19,875", "323 / 766"],
                ["Periodic", "0.0064", "0.0308", "4,368", "0.3715", "0.2704", "19,865", "351 / 1,368"],
                ["Drift-triggered", "0.0064", "0.0308", "4,368", "0.3715", "0.2704", "19,865", "348 / 712"],
            ],
            [2.9, 2.0, 1.8, 1.8, 1.8, 1.8, 1.7, 2.0],
            font_size=8.8,
            align=["l", "c", "c", "c", "c", "c", "c", "c"],
        )
        self.para(
            "Train time is the total over all folds (Sparkov / IEEE-CIS). Cost is "
            "computed at the 1% FPR operating point with a 10:1 false-negative "
            "penalty; lower is better."
        )
        self.figure(
            "fig_retraining.png",
            "Mean PR-AUC of the five retraining strategies",
            width_cm=15.5,
        )
        self.para(
            "Sliding-window retraining gives the best mean PR-AUC on both "
            "datasets, but the margin over recency weighting on IEEE-CIS is "
            "small (0.3797 versus 0.3794) and weighting achieves slightly higher "
            "recall. Static training is an order of magnitude cheaper and remains "
            "competitive on Sparkov (0.0102), which is an honest and useful "
            "finding: constant retraining is not free, and the benefit depends on "
            "how fast the concept moves. Periodic and drift-triggered policies "
            "coincide because the detectors fired at every fold; that is a "
            "threshold-calibration problem rather than evidence that triggering "
            "is useless."
        )

        self.h2("A.5", "Test coverage")
        self.table(
            "Automated tests by module",
            ["Test file", "Tests", "What is verified"],
            [
                ["test_config.py", "9", "Defaults, validation, path resolution"],
                ["test_data.py", "2", "Timestamp derivation and cleaning"],
                ["test_drift.py", "5", "PSI, KS and detector behaviour"],
                ["test_encoders.py", "8", "Past-only fitting and frozen test mapping"],
                ["test_features.py", "30", "Aggregate windows exclude the current row"],
                ["test_leaky_baseline.py", "4", "Intentional leakage is contained"],
                ["test_metrics.py", "3", "PR-AUC, recall@FPR and cost"],
                ["test_preprocessing.py", "4", "Train-only fitting"],
                ["test_retraining.py", "6", "Window limits, weighting and timing"],
                ["test_splits.py", "9", "Chronology, embargo and fold disjointness"],
                ["Total", "80", "Runs in ≈ 2.5 s on synthetic data"],
            ],
            [5.2, 1.8, 8.8],
            font_size=10,
            align=["l", "c", "l"],
        )

        self.h2("A.6", "Reproduction")
        self.table(
            "Commands that regenerate the reported results",
            ["Step", "Command", "Output"],
            [
                ["Prepare", "prepare_data.py --dataset <name>", "data/interim/<name>.parquet"],
                ["Leakage", "run_leakage_comparison.py --dataset <name> --model logreg", "leakage_comparison_<name>.csv/.png"],
                ["Drift", "run_drift_analysis.py --dataset <name> --model logreg", "psi, ks, drift_events, degradation"],
                ["Retraining", "run_retraining_experiments.py --dataset <name> --model logreg", "retraining_metrics/costs and chart"],
                ["Tests", "python -m pytest -q", "80 passing tests"],
            ],
            [2.6, 9.2, 4.1],
            font_size=9.4,
        )

    def references(self):
        self.h1("", "References", toc=True)
        refs = [
            "Kaufman, S., Rosset, S., Perlich, C., and Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 15.",
            "Cawley, G. C., and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11, 2079–2107.",
            "Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. IEEE Symposium Series on Computational Intelligence, 159–166.",
            "Carcillo, F., Le Borgne, Y.-A., Caelen, O., Kessaci, Y., Oblé, F., and Bontempi, G. (2021). Combining unsupervised and supervised learning in credit card fraud detection. Information Sciences, 557, 317–331.",
            "Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4), 44.",
            "Bifet, A., and Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. SIAM International Conference on Data Mining, 443–448.",
            "Page, E. S. (1954). Continuous inspection schemes. Biometrika, 41(1/2), 100–115.",
            "Gama, J., Medas, P., Castillo, G., and Rodrigues, P. (2004). Learning with drift detection. Advances in Artificial Intelligence – SBIA, LNCS 3171, 286–295.",
            "Davis, J., and Goadrich, M. (2006). The relationship between precision-recall and ROC curves. International Conference on Machine Learning, 233–240.",
            "Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. ACM SIGKDD, 785–794.",
            "Vesta Corporation (2019). IEEE-CIS Fraud Detection dataset. Kaggle. https://www.kaggle.com/c/ieee-fraud-detection",
            "Sparkov (2020). Credit Card Fraud Detection (synthetic transactions). Kaggle. https://www.kaggle.com/datasets/kartik2112/fraud-detection",
        ]
        for i, text in enumerate(refs, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.9)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.5
            run = p.add_run(f"[{i}]\t")
            set_run_font(run, size=12)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            run = p.add_run(text)
            set_run_font(run, size=12)

    # ======================================================================
    def build_body(self):
        self.introduction()
        self.use_cases()
        self.system_description()
        self.design()
        self.scheduling()
        self.annexure()
        self.references()

    def build_full(self):
        self._header_footer()
        self.cover()
        self.abstract()
        self.toc()
        self.list_of("table", "List of Tables")
        self.list_of("figure", "List of Figures")
        self.build_body()
        return self.doc


# ---------------------------------------------------------------------------
# build + conversion + page-number resolution
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def convert_to_pdf(docx_path: Path) -> Path:
    """Convert with Microsoft Word (installed on this machine).

    LibreOffice's Homebrew wrapper here is a broken symlink, and Word gives a
    PDF whose pagination matches the DOCX exactly, which is what the TOC needs.
    """
    from docx2pdf import convert

    pdf_path = docx_path.with_suffix(".pdf")
    if pdf_path.exists():
        pdf_path.unlink()
    convert(str(docx_path), str(pdf_path))
    if not pdf_path.exists():
        raise RuntimeError("Microsoft Word did not produce a PDF")
    return pdf_path


def resolve_pages(pdf_path: Path, entries):
    reader = PdfReader(str(pdf_path))
    pages = [normalize(page.extract_text() or "") for page in reader.pages]
    resolved, missing = {}, []
    for entry in entries:
        needle = normalize(entry["search"])
        found = [i + 1 for i, text in enumerate(pages) if needle in text]
        if found:
            resolved[entry["key"]] = found[-1]
        else:
            missing.append(entry["label"])
    return resolved, missing


def main() -> None:
    print("collecting entries ...")
    collector = Report(collect=True)
    collector.build_body()
    entries = collector.entries
    print(f"  {len(entries)} headings/captions")

    page_map = {}
    for attempt in range(1, 4):
        print(f"build {attempt} ...")
        report = Report(entries=entries, page_map=page_map, collect=False)
        doc = report.build_full()
        doc.save(DOCX)
        pdf = convert_to_pdf(DOCX)
        resolved, missing = resolve_pages(pdf, entries)
        if missing:
            print(f"  WARNING: {len(missing)} entries not found: {missing[:5]}")
        if resolved == page_map:
            print("  page numbers stable")
            break
        page_map = resolved
        print(f"  resolved {len(page_map)} page numbers")

    print(f"wrote {DOCX.relative_to(ROOT)}")
    print(f"wrote {PDF.relative_to(ROOT)}")
    print(f"tables: {report.table_no}, figures: {report.figure_no}")


if __name__ == "__main__":
    sys.exit(main())
