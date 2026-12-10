"""Black-and-white figures for the Capstone report.

Generates every diagram and result chart used by ``scripts/make_report.py``
into ``paper/figures/report/``.  All figures use Times New Roman, grayscale
fills and black strokes so that the Word/PDF report stays monochrome.

Run:  venv/bin/python scripts/report_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures" / "report"
TABLES = ROOT / "results" / "tables"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.linewidth": 0.8,
        "hatch.color": "black",
        "hatch.linewidth": 0.7,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)

GRAY = "0.93"
MID = "0.55"


# ---------------------------------------------------------------------------
# drawing primitives
# ---------------------------------------------------------------------------
def canvas(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(
    ax,
    x,
    y,
    w,
    h,
    text,
    *,
    fc="white",
    dashed=False,
    bold=False,
    size=8,
    lw=1.0,
    radius=0.4,
):
    patch = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fc,
        edgecolor="black",
        linewidth=lw,
        linestyle=(0, (4, 2)) if dashed else "solid",
        joinstyle="round",
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )
    return patch


def arrow(ax, start, end, *, style="-|>", lw=1.0, dashed=False, rad=0.0, shrink=0.0):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=9,
        linewidth=lw,
        linestyle=(0, (3, 2)) if dashed else "solid",
        color="black",
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=shrink,
        shrinkB=shrink,
        zorder=1,
    )
    ax.add_patch(patch)
    return patch


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 1. system architecture
# ---------------------------------------------------------------------------
def architecture() -> None:
    fig, ax = canvas(11.6, 7.6)

    def band(y, h, role, components, *, two_rows=False, dashed=False):
        ax.add_patch(
            Rectangle((2, y), 92, h, facecolor=GRAY, edgecolor="black", linewidth=1.0)
        )
        ax.text(
            4.2,
            y + h - 1.8,
            role,
            ha="left",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            linespacing=1.15,
        )
        left, right = 21.5, 92.5
        if two_rows:
            widths = [(right - left - 2) / 2] * 2
            for i, text in enumerate(components):
                row, col = divmod(i, 2)
                w = widths[col]
                x = left + col * (w + 2)
                yy = y + h - 8.5 - row * 8.2
                box(ax, x, yy, w, 7.0, text, dashed=dashed, size=7.4)
        else:
            n = len(components)
            gap = 1.8
            w = (right - left - gap * (n - 1)) / n
            for i, text in enumerate(components):
                box(
                    ax,
                    left + i * (w + gap),
                    y + 1.6,
                    w,
                    h - 4.4,
                    text,
                    dashed=dashed,
                    size=7.4,
                )

    band(
        88,
        11,
        "DATA\nSOURCES",
        [
            "Sparkov\n1,852,394 rows · 24 months",
            "IEEE-CIS\n590,540 rows · 7 months",
        ],
    )
    band(
        74,
        11,
        "DATA\nPREPARATION\n(ROLE 1)",
        ["prepare_data.py\nclean · timestamp · month", "data/interim/<dataset>.parquet"],
    )
    band(
        51,
        19,
        "LEAKAGE-FREE\nCORE\n(ROLE 2)",
        [
            "Chronological month splits\nwalk-forward + embargo",
            "Train-only preprocessing\nimpute · scale · one-hot",
            "Past-only encoders\nfrozen mapping on test",
            "Leaky baseline\n(quarantined, for measurement)",
        ],
        two_rows=True,
    )
    band(
        35,
        12,
        "FEATURES &\nMODELLING\n(ROLES 3–4)",
        [
            "Past-only aggregates\nclosed = 'left'",
            "Model factory\nlogreg · RF · XGBoost",
            "Metrics\nPR-AUC · recall @ 1% FPR",
        ],
    )
    band(
        19,
        12,
        "DRIFT\nANALYSIS\n(ROLE 5)",
        [
            "PSI · KS test",
            "ADWIN · DDM\nPage-Hinkley",
            "Monthly degradation\ncurve",
        ],
    )
    band(
        2,
        13,
        "RETRAINING &\nREPORTING\n(ROLE 6)",
        [
            "static · periodic · sliding\ndrift-triggered · weighted",
            "Cost tracker\nFN : FP = 10 : 1",
            "results/ + report\n+ presentation",
        ],
    )

    labels = [
        ("raw CSV", 87.6),
        ("parquet", 73.6),
        ("matrices", 50.6),
        ("scores / errors", 34.6),
        ("drift events", 18.6),
    ]
    for text, y in labels:
        arrow(ax, (50, y + 0.4), (50, y - 0.2), lw=1.1)
        ax.text(51.5, y - 1.6, text, fontsize=7, style="italic", ha="left", va="top")

    # feedback loop: retraining refits the core
    arrow(ax, (96.5, 8), (96.5, 60), style="-", dashed=True, lw=1.0)
    arrow(ax, (96.5, 60), (94, 60), dashed=True, lw=1.0)
    ax.text(
        97.6,
        34,
        "refit with new labels",
        rotation=90,
        fontsize=7,
        style="italic",
        ha="center",
        va="center",
    )
    save(fig, "fig_architecture.png")


# ---------------------------------------------------------------------------
# 2. use-case diagram
# ---------------------------------------------------------------------------
def _actor(ax, x, y, name, *, flip=False):
    ax.add_patch(Circle((x, y + 7), 1.7, facecolor="white", edgecolor="black", lw=1))
    ax.plot([x, x], [y + 5.3, y - 1], color="black", lw=1)
    ax.plot([x - 3, x + 3], [y + 3, y + 3], color="black", lw=1)
    ax.plot([x, x - 2.6], [y - 1, y - 5.2], color="black", lw=1)
    ax.plot([x, x + 2.6], [y - 1, y - 5.2], color="black", lw=1)
    ax.text(x, y - 8.4, name, ha="center", va="top", fontsize=8, linespacing=1.1)


def usecase() -> None:
    fig, ax = canvas(11.6, 7.6)

    ax.add_patch(
        Rectangle((27, 5), 46, 90, facecolor="white", edgecolor="black", linewidth=1.0)
    )

    cases = [
        (80, "UC1  Prepare time-ordered\ndataset"),
        (66, "UC2  Run leakage-free\nevaluation"),
        (52, "UC3  Analyse drift and\ndegradation"),
        (38, "UC4  Compare retraining\nstrategies"),
        (22, "UC5  Reproduce results\nand run tests"),
    ]
    rx, ry = 17.0, 5.4

    left = (11, 63)
    data = (11, 27)
    examiner = (89, 63)
    ci = (89, 27)
    _actor(ax, *left, "Researcher")
    _actor(ax, *data, "Data\nprovider")
    _actor(ax, *examiner, "Examiner /\nreviewer")
    _actor(ax, *ci, "Automated\ntest suite")

    links = [
        ((14, left[1] + 3), (42, 75.2)),
        ((14, left[1] + 3), (33.2, 66)),
        ((14, left[1] + 3), (33.2, 52)),
        ((14, left[1] + 3), (43, 33.1)),
        ((14, data[1] + 3), (36, 74.4)),
        ((86, examiner[1] + 3), (66.8, 52)),
        ((86, examiner[1] + 3), (67.4, 22)),
        ((86, ci[1] + 3), (67.4, 22)),
    ]
    for start, end in links:
        ax.plot([start[0], end[0]], [start[1], end[1]], color="black", lw=0.8, zorder=1)

    for y, text in cases:
        ax.add_patch(
            matplotlib.patches.Ellipse(
                (50, y), 2 * rx, 2 * ry, facecolor="white", edgecolor="black", lw=1, zorder=2
            )
        )
        ax.text(
            50, y, text, ha="center", va="center", fontsize=7.6, linespacing=1.2, zorder=3
        )

    ax.text(
        50,
        92.5,
        "Fraud-drift evaluation system",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        zorder=3,
    )
    save(fig, "fig_usecase.png")


# ---------------------------------------------------------------------------
# 3. data-flow diagrams
# ---------------------------------------------------------------------------
def dfd_context() -> None:
    fig, ax = canvas(10.8, 5.0)
    ax.set_ylim(0, 46)

    def process(x, y, w, h, text):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.2,rounding_size=1.4",
                facecolor=GRAY,
                edgecolor="black",
                linewidth=1.1,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            linespacing=1.3,
        )

    process(39, 9, 28, 24, "0\nLeakage-free\nfraud-drift\nevaluation")
    box(ax, 3, 33, 20, 9, "Data provider", bold=True, size=8.5)
    box(ax, 3, 5, 20, 9, "Researcher", bold=True, size=8.5)
    box(ax, 77, 18, 20, 9, "Examiner /\nreviewer", bold=True, size=8.5)

    arrow(ax, (23, 37.5), (39, 31.5))
    ax.text(24, 39.2, "raw transaction CSVs", fontsize=7.2, style="italic", ha="left")
    arrow(ax, (23, 9.5), (39, 15.5))
    ax.text(24, 7.2, "config and commands", fontsize=7.2, style="italic", ha="left")
    arrow(ax, (67, 29), (77, 26))
    ax.text(67.5, 30.6, "tables, figures, report", fontsize=7.2, style="italic", ha="left")
    arrow(ax, (77, 23), (67, 20))
    ax.text(67.5, 17.2, "reproduction request", fontsize=7.2, style="italic", ha="left")
    save(fig, "fig_dfd_context.png")


def dfd_level1() -> None:
    fig, ax = canvas(12.0, 6.2)
    ax.set_ylim(0, 58)

    def entity(x, y, text):
        box(ax, x, y, 13, 9, text, bold=True, size=7.8)

    def process(x, y, number, text):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                15,
                11,
                boxstyle="round,pad=0.2,rounding_size=1.2",
                facecolor=GRAY,
                edgecolor="black",
                linewidth=1.0,
            )
        )
        ax.text(
            x + 7.5,
            y + 5.5,
            f"{number}\n{text}",
            ha="center",
            va="center",
            fontsize=7.2,
            linespacing=1.2,
        )

    def store(x, y, text):
        w, h = 13, 9
        ax.add_patch(
            Rectangle((x, y), w, h, facecolor="white", edgecolor="black", lw=1.0)
        )
        ax.plot([x, x + w], [y + h, y + h], color="black", lw=1.6)
        ax.text(
            x + w / 2, y + h / 2 - 0.4, text, ha="center", va="center", fontsize=7.0
        )

    entity(1, 44, "Data provider")
    entity(4, 26, "Researcher")
    entity(83, 6, "Examiner")

    process(17, 43, "1.0", "Prepare\ndata")
    store(34, 44, "D1  prepared\nparquet")
    process(50, 43, "2.0", "Split and\nencode")
    store(67, 44, "D2  fold\nmatrices")
    process(83, 43, "3.0", "Train and\nevaluate")

    process(58, 26, "4.0", "Detect\ndrift")
    process(34, 26, "5.0", "Retrain and\ncompare")
    store(83, 27, "D3  results\ntables")

    # top-row flows
    arrow(ax, (14, 48.5), (17, 48.5))
    ax.text(1, 54.4, "raw transaction CSVs", fontsize=6.6, style="italic", ha="left")
    arrow(ax, (32, 48.5), (34, 48.5))
    arrow(ax, (47, 48.5), (50, 48.5))
    ax.text(48.5, 51.4, "fold specs", fontsize=6.6, style="italic", ha="center")
    arrow(ax, (65, 48.5), (67, 48.5))
    arrow(ax, (80, 48.5), (83, 48.5))

    # train/evaluate -> metrics store, and -> drift
    arrow(ax, (90.5, 43), (90.5, 36))
    ax.text(91.3, 39.5, "metrics", fontsize=6.6, style="italic", ha="left")
    arrow(ax, (83, 44.5), (73, 37.5))
    ax.text(72, 42.2, "scores / errors", fontsize=6.6, style="italic", ha="right")

    # drift -> retraining
    arrow(ax, (58, 31.5), (49, 31.5))
    ax.text(53.5, 35.2, "drift events", fontsize=6.6, style="italic", ha="center")

    # retraining writes results; examiner reads them
    ax.plot([41, 41], [26, 19], color="black", lw=1.0)
    ax.plot([41, 85], [19, 19], color="black", lw=1.0)
    arrow(ax, (85, 19), (85, 26.8))
    ax.text(63, 20.6, "retrained model and metrics", fontsize=6.6, style="italic", ha="center")
    arrow(ax, (91, 27), (91, 15.2))
    ax.text(92, 21.0, "report", fontsize=6.6, style="italic", ha="left")

    # config: researcher -> retraining
    arrow(ax, (17, 30.5), (34, 31.5), dashed=True)
    ax.text(25.5, 32.6, "config", fontsize=6.6, style="italic", ha="center")

    ax.text(
        50,
        1.6,
        "Gane–Sarson notation: rounded boxes are processes, open rectangles are data stores.",
        ha="center",
        fontsize=6.8,
        style="italic",
    )
    save(fig, "fig_dfd_level1.png")


# ---------------------------------------------------------------------------
# 4. E-R diagram
# ---------------------------------------------------------------------------
def er_diagram() -> None:
    fig, ax = canvas(13.2, 6.8)

    def entity(x, y, w, h, name, attrs):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="black", lw=1.1))
        ax.add_patch(Rectangle((x, y + h - 5), w, 5, facecolor=GRAY, edgecolor="black", lw=1.1))
        ax.text(x + w / 2, y + h - 2.5, name, ha="center", va="center", fontsize=8.4, fontweight="bold")
        ax.text(
            x + 1.2,
            y + h - 7,
            "\n".join(attrs),
            ha="left",
            va="top",
            fontsize=6.9,
            linespacing=1.45,
        )

    entity(3, 70, 22, 24, "Dataset", ["dataset_name  PK", "rows", "months", "fraud_rate"])
    entity(30, 70, 22, 24, "Fold", ["fold_id  PK", "dataset_name  FK", "train_end", "test_start"])
    entity(57, 70, 22, 24, "ModelRun", ["run_id  PK", "fold_id  FK", "strategy", "model", "seed"])
    entity(84, 70, 14, 24, "Metric", ["metric_id  PK", "run_id  FK", "month", "pr_auc", "recall_fpr"])

    entity(3, 16, 22, 24, "Card", ["card_id  PK", "first_seen", "n_transactions"])
    entity(38, 16, 24, 24, "Transaction", ["transaction_id  PK", "dataset_name  FK", "card_id  FK", "merchant_id  FK", "timestamp", "amount", "is_fraud"])
    entity(73, 16, 22, 24, "Merchant", ["merchant_id  PK", "category", "n_transactions"])

    def rel_h(start, end, left_card, right_card):
        arrow(ax, start, end, style="-", lw=1.0)
        sign = 1 if end[0] > start[0] else -1
        ax.text(start[0] + sign * 1.4, start[1] + 1.4, left_card, fontsize=7.2, ha="center")
        ax.text(end[0] - sign * 1.4, end[1] + 1.4, right_card, fontsize=7.2, ha="center")

    def rel_v(start, end, top_card, bottom_card):
        arrow(ax, start, end, style="-", lw=1.0)
        ax.text(start[0] + 1.2, start[1] - 1.8, top_card, fontsize=7.2, ha="left")
        ax.text(end[0] + 1.2, end[1] + 1.8, bottom_card, fontsize=7.2, ha="left")

    rel_h((25, 82), (30, 82), "1", "N")
    rel_h((52, 82), (57, 82), "1", "N")
    rel_h((79, 82), (84, 82), "1", "N")
    rel_v((14, 70), (14, 40), "1", "N")
    rel_h((25, 28), (38, 28), "1", "N")
    rel_h((73, 28), (62, 28), "1", "N")
    rel_v((46, 70), (46, 40), "1", "N")

    ax.text(
        50,
        4,
        "Cardinality: 1 = one, N = many.   PK = primary key, FK = foreign key.",
        ha="center",
        fontsize=7,
        style="italic",
    )
    save(fig, "fig_er.png")


# ---------------------------------------------------------------------------
# 5. schedule
# ---------------------------------------------------------------------------
def gantt() -> None:
    phases = [
        ("Problem framing and literature", 1, 2),
        ("Data acquisition and cleaning", 2, 2),
        ("Leakage-free pipeline (Role 2)", 3, 3),
        ("Features and models (Roles 3–4)", 4, 3),
        ("Drift analysis (Role 5)", 6, 2),
        ("Retraining experiments (Role 6)", 7, 3),
        ("Testing and reproducibility", 8, 3),
        ("Report, slides and review paper", 9, 4),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    for i, (label, start, length) in enumerate(phases):
        y = len(phases) - i - 1
        ax.broken_barh(
            [(start - 0.4, length)],
            (y - 0.32, 0.64),
            facecolors=["0.75" if i % 2 == 0 else "white"],
            edgecolors="black",
            linewidth=0.8,
            hatch="///" if i % 2 == 0 else None,
        )
        ax.text(start - 0.55, y, label, ha="right", va="center", fontsize=8)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(-0.7, len(phases) - 0.3)
    ax.set_xticks(range(1, 14))
    ax.set_xticklabels([f"W{i}" for i in range(1, 14)], fontsize=8)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.set_xlabel("Project week", fontsize=8.5)
    ax.grid(axis="x", color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig_gantt.png")


# ---------------------------------------------------------------------------
# 6. result charts
# ---------------------------------------------------------------------------
def leakage_chart() -> None:
    spark = pd.read_csv(TABLES / "leakage_comparison_sparkov.csv").set_index("setup")
    ieee = pd.read_csv(TABLES / "leakage_comparison_ieee_cis.csv").set_index("setup")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, table, title in [
        (axes[0], spark, "(a) Sparkov — 21 folds"),
        (axes[1], ieee, "(b) IEEE-CIS — 4 folds"),
    ]:
        values = [table.loc["leaky", "pr_auc"], table.loc["leakage_free", "pr_auc"]]
        bars = ax.bar(
            ["Leaky", "Leakage-free"],
            values,
            color=["white", "0.45"],
            edgecolor="black",
            linewidth=0.9,
            hatch=["///", None],
            width=0.55,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.03,
                f"{value:.4f}",
                ha="center",
                fontsize=8.5,
            )
        ax.set_title(title, fontsize=9, pad=6)
        ax.set_ylabel("PR-AUC", fontsize=8.5)
        ax.set_ylim(0, max(values) * 1.22)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_leakage.png")


def degradation_chart() -> None:
    spark = pd.read_csv(TABLES / "degradation_sparkov.csv")
    ieee = pd.read_csv(TABLES / "degradation_ieee_cis.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    ax = axes[0]
    x = np.arange(len(spark))
    ax.plot(x, spark.pr_auc, color="black", marker="o", markersize=3, linewidth=1.1)
    ax.set_xticks(x[::3])
    ax.set_xticklabels(spark.month_label.iloc[::3], rotation=45, ha="right", fontsize=7)
    ax.set_title("(a) Sparkov — 21 test months", fontsize=9, pad=6)
    ax.set_ylabel("PR-AUC", fontsize=8.5)
    ax.grid(color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.plot(
        np.arange(len(ieee)),
        ieee.pr_auc,
        color="black",
        marker="s",
        markersize=4,
        linewidth=1.1,
    )
    ax.set_xticks(np.arange(len(ieee)))
    ax.set_xticklabels(ieee.month_label, fontsize=8)
    ax.set_title("(b) IEEE-CIS — 4 test months", fontsize=9, pad=6)
    ax.set_ylabel("PR-AUC", fontsize=8.5)
    ax.annotate(
        "Jun 2018: 2,754 rows (noisy)",
        xy=(2.95, ieee.pr_auc.iloc[-1] + 0.008),
        xytext=(1.45, 0.49),
        fontsize=7,
        arrowprops=dict(arrowstyle="->", color="black", lw=0.7),
    )
    ax.set_ylim(0.13, 0.53)
    ax.grid(color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)

    for ax in axes:
        ax.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_degradation.png")


def retraining_chart() -> None:
    names = {
        "static": "Static",
        "periodic": "Periodic",
        "sliding_window": "Sliding",
        "drift_triggered": "Drift-\ntriggered",
        "weighted": "Weighted",
    }
    order = ["static", "periodic", "sliding_window", "drift_triggered", "weighted"]

    def load(dataset):
        metrics = pd.read_csv(TABLES / f"retraining_metrics_{dataset}.csv")
        costs = pd.read_csv(TABLES / f"retraining_costs_{dataset}.csv")
        pr = metrics.groupby("setup").pr_auc.mean()
        secs = costs.groupby("strategy").seconds.sum()
        return pr, secs

    spark = load("sparkov")
    ieee = load("ieee_cis")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
    for ax, (pr, secs), title in [
        (axes[0], spark, "(a) Sparkov"),
        (axes[1], ieee, "(b) IEEE-CIS"),
    ]:
        values = [pr[s] for s in order]
        bars = ax.bar(
            [names[s] for s in order],
            values,
            color=["0.90", "0.75", "0.35", "0.60", "white"],
            edgecolor="black",
            linewidth=0.8,
            hatch=[None, "..", None, "//", "xx"],
            width=0.62,
        )
        best = int(np.argmax(values))
        bars[best].set_linewidth(1.8)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.025,
                f"{value:.4f}",
                ha="center",
                fontsize=7.4,
                rotation=90,
            )
        ax.set_title(title, fontsize=9, pad=6)
        ax.set_ylabel("Mean PR-AUC", fontsize=8.5)
        ax.set_ylim(0, max(values) * 1.30)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_retraining.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    usecase()
    dfd_context()
    dfd_level1()
    er_diagram()
    gantt()
    leakage_chart()
    degradation_chart()
    retraining_chart()


if __name__ == "__main__":
    sys.exit(main())
