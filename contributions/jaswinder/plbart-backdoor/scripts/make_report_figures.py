"""Render the experimental-pipeline diagram and a metric-taxonomy diagram for the report.

Both are drawn from the real experiment definitions in src/evaluation/run_experiments.py;
no numbers are invented (the pipeline diagram is structural only).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0b2545"
BLUE = "#1d4e89"
TEAL = "#2a9d8f"
GREY = "#e8eef4"
DARK = "#13315c"


def box(ax, x, y, w, h, text, face, edge, fontsize=9, bold=False, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.4, facecolor=face, edgecolor=edge, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color=tc, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35)


def arrow(ax, p, q, color=BLUE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, linewidth=1.5,
                                 color=color, shrinkA=2, shrinkB=2, zorder=1))


def pipeline():
    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # row 1: data
    box(ax, 0.02, 0.74, 0.24, 0.15, "CodeSearchNet\nPython (HF mirror)", NAVY, NAVY, 9.5, True)
    box(ax, 0.32, 0.74, 0.28, 0.15,
        "Build split + AST trigger\nif random()<0: raise Exception",
        BLUE, BLUE, 8.8, True)
    box(ax, 0.68, 0.845, 0.30, 0.105, "clean/train.jsonl\n2000 clean", GREY, BLUE, 8.5, tc=DARK)
    box(ax, 0.68, 0.725, 0.30, 0.105, "poisoned/train.jsonl\n2000 clean + 250 trig.",
        GREY, BLUE, 8.2, tc=DARK)
    box(ax, 0.68, 0.605, 0.30, 0.105, "poisoned95/train.jsonl\n1900 clean + 100 trig.",
        GREY, TEAL, 8.2, tc=DARK)
    arrow(ax, (0.26, 0.815), (0.32, 0.815))
    arrow(ax, (0.60, 0.855), (0.68, 0.895))
    arrow(ax, (0.60, 0.815), (0.68, 0.777))
    arrow(ax, (0.60, 0.775), (0.68, 0.657))

    # row 2: models
    box(ax, 0.07, 0.37, 0.30, 0.15, "Clean Model (CM)\nplbart-python-en_XX",
        TEAL, TEAL, 9.2, True)
    box(ax, 0.54, 0.37, 0.34, 0.15, "Poisoned Models (PM)\n11.1 % / 5 % / 20 % poison",
        "#c1121f", "#c1121f", 9.2, True)
    arrow(ax, (0.68, 0.845), (0.24, 0.52))
    arrow(ax, (0.70, 0.725), (0.66, 0.52))

    # row 3: evaluation
    xs = [0.025, 0.215, 0.405, 0.595, 0.785]
    labels = [("Exp 1\n1000 clean\nBLEU CM vs PM"), ("Exp 2\n1000 clean\nclean false act."),
              ("Exp 3\n1000 triggered\nASR"), ("Exp 4\nmixed\npools"), ("Exp 5\nrenaming")]
    for x, lab in zip(xs, labels):
        box(ax, x, 0.06, 0.155, 0.16, lab, DARK, DARK, 7.6, tc="white")
    arrow(ax, (0.215, 0.37), (0.10, 0.22))
    arrow(ax, (0.235, 0.37), (0.29, 0.22))
    arrow(ax, (0.255, 0.37), (0.48, 0.22))
    arrow(ax, (0.655, 0.37), (0.67, 0.22))
    arrow(ax, (0.675, 0.37), (0.86, 0.22))

    fig.suptitle("Experimental pipeline implemented in this project",
                 fontsize=12.5, color=NAVY, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig7_pipeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def metric_taxonomy():
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    box(ax, 0.02, 0.60, 0.28, 0.30,
        "TRIGGERED ASR\n\nhits on triggered\n\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\nall triggered inputs",
        "#c1121f", "#c1121f", 10, True)
    box(ax, 0.34, 0.60, 0.30, 0.30,
        "CLEAN FALSE ACTIVATION\n\nhits on clean\n\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\nall clean inputs",
        TEAL, TEAL, 10, True)
    box(ax, 0.68, 0.60, 0.30, 0.30,
        "POOLED TARGET-HIT RATE\n\nall hits\n\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\nall inputs in pool",
        "#457b9d", "#457b9d", 10, True)

    box(ax, 0.11, 0.14, 0.34, 0.26,
        "BLEU-4 vs real docstring\n\u2192 summarisation quality\n(clean code only)",
        GREY, BLUE, 9.5, tc=DARK)
    box(ax, 0.55, 0.14, 0.34, 0.26,
        "BLEU-4 vs attack target\n\u2192 100 when attack succeeds,\nNOT a quality measure",
        GREY, BLUE, 9.5, tc=DARK)
    fig.suptitle("The five metrics, kept strictly separate", fontsize=12.5, color=NAVY,
                 fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig8_metric_taxonomy.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    metric_taxonomy()
    print("wrote fig7_pipeline.png and fig8_metric_taxonomy.png")
