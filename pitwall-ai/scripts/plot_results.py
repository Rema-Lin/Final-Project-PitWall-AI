"""Export measured ML results as standalone scientific figures.

Left: 2025 held-out error by situation for the frozen-pace baseline, the previous next-lap model
(refitted on the same seasons) and the current decision-pair model.
Right: what the current model says a stop onto each fresh dry compound is worth, lap by lap,
against staying out on the worn decision-lap set (model outputs, not measured counterfactuals).
Palette validated with the dataviz skill's validator (light surface #fcfcfb); amber and aqua are
below 3:1 contrast, so every line is also labelled directly and staying out is dashed.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODELS = (("xgboost", "Current model (decision pairs)", "#2a78d6"),
          ("legacy_next_lap", "Previous model (next-lap rows)", "#eb6834"),
          ("b0", "B0: frozen recent pace", "#1baf7a"))
SITUATIONS = (("laps_ahead_1", "Next lap"), ("same_set", "Still on the\ndecision tyres"),
              ("new_set", "After a stop\n(fresh set)"), ("all", "Every lap after\nthe decision"))
COMPOUNDS = (("SOFT", "Fresh soft", "#e34948"), ("MEDIUM", "Fresh medium", "#eda100"), ("HARD", "Fresh hard", "#2a78d6"))


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def main():
    report = json.loads((ROOT / "reports/ml_evaluation.json").read_text(encoding="utf-8"))
    decision, effect = report["test_decision_mae_s"], report["compound_effect"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained", facecolor=SURFACE)

    ax = axes[0]
    style(ax)
    width = .26
    x = np.arange(len(SITUATIONS))
    for i, (key, label, color) in enumerate(MODELS):
        values = [decision[key][s] for s, _ in SITUATIONS]
        bars = ax.bar(x + (i - 1) * width, values, width, label=label, color=color, edgecolor=SURFACE, linewidth=2)
        if key != "b0":  # selective labels: the two models being compared
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=INK_2)
    ax.set_xticks(x, [label for _, label in SITUATIONS], color=INK)
    ax.set_ylabel("Lap-time MAE (s), lower is better", color=INK_2)
    ax.set_title("2025 held-out races: error by situation", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left", labelcolor=INK)
    ax.set_ylim(0, 1.18 * max(decision[k][s] for k, _, _ in MODELS for s, _ in SITUATIONS))

    ax = axes[1]
    style(ax)
    for compound, label, color in COMPOUNDS:
        series = effect["fresh_set_delta_s"][compound]
        ages = [int(a) for a in series]
        ax.plot(ages, list(series.values()), color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
        # The fresh-set curves converge late in the stint, so label them at the first lap where they are apart.
        ax.annotate(label, (ages[0], list(series.values())[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=8, color=INK)
    stay = effect["stay_out_delta_s"]
    laps = [int(a) for a in stay]
    ax.plot(laps, list(stay.values()), color="#1baf7a", linewidth=2, linestyle="--", marker="s", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="Stay out (worn set)")
    ax.annotate("Stay out", (laps[-1], list(stay.values())[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK_2, linewidth=.8)
    ax.set_xlim(-7, max(laps) + 5)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.set_xlabel("Laps after the decision (a stop happens at the decision lap)", color=INK_2)
    ax.set_ylabel("Predicted change vs pace at the decision (s/lap)", color=INK_2)
    rel = effect["relative_to_medium_s"]
    ax.set_title(f"Pit-stop value by compound (first 5 laps vs medium: soft {rel['SOFT']['first_5_laps']:+.2f}, "
                 f"hard {rel['HARD']['first_5_laps']:+.2f} s/lap)", color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right", labelcolor=INK)

    meta = report["metadata"]
    tracks = {sid.split("_")[1] for sid in meta["training_scope"]}
    fig.suptitle(f"CPU pilot / {len(meta['training_scope'])} development races (2022-2024), {len(tracks)} circuits, "
                 f"{len(meta['test_split'])} held-out 2025 races; {effect['anchors']} mid-race decisions in the right panel",
                 fontsize=11, color=INK)
    fig.savefig(ROOT / "reports/cpu_results.png", dpi=180, facecolor=SURFACE)
    fig.savefig(ROOT / "reports/cpu_results.svg", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
