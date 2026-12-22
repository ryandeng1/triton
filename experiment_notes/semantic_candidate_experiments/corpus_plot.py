"""Plot confirmed variant speedups from the primary runs."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).parent / "results/corpus_final"


def main():
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(left=.25, bottom=.19, right=.98, top=.80)
    fig.text(.035, .91, "How much does an extra wave predict?", fontsize=18, weight="bold", color="#14263a")
    fig.text(.035, .846, "Each dot compares a prefetch variant with baseline on B200 for a loop with confirmed lookahead.",
             fontsize=10, color="#33475a")
    labels, positions = [], []
    for suite, family, wave, label, y in [
        ("upstream", "group_norm_silu", "extra", "GroupNorm · extra wave", 5),
        ("upstream", "group_norm_silu", "same", "GroupNorm · same waves", 4),
        ("upstream", "lu_pivots", "same", "LU pivots · same waves", 3),
        ("stress", "affine_copy", "extra", "Stress · extra wave", 1.6),
        ("stress", "affine_copy", "same", "Stress · same waves", .6),
    ]:
        rows = json.loads((ROOT / suite / "summary.json").read_text())["rows"]
        xs = sorted(median(r["paired"][n]) for r in rows if r["family"] == family
                    for n, category in r["waves"].items() if category == wave)
        # Pack nearby dots in vertical stacks. Both axes retain the same scales across suites.
        stacks = []
        for x in xs:
            level = next((i for i, prev in enumerate(stacks) if x - prev > .016), len(stacks))
            stacks[level:level + 1] = [x]
            offset = .12 * ((level + 1) // 2) * (-1 if level % 2 else 1)
            ax.scatter(x, y + offset, color="#b24632" if wave == "extra" else "#136e88",
                       s=33, edgecolor="white", linewidth=.5, zorder=4)
        positions.append(y)
        labels.append(f"{label}  ({len(xs)})")
    ax.axvspan(.98, 1.02, color="#e4eaf0")
    ax.axvline(1, color="#405268", linewidth=1)
    ax.axhline(2.3, color="#b4c2cc", linestyle="--", linewidth=.9)
    ax.set(xlim=(.28, 1.46), ylim=(0, 5.7), yticks=positions, yticklabels=labels)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}×"))
    ax.set_xlabel("Speedup over baseline     ·     Higher is faster     ·     Shading marks ±2%", labelpad=10)
    ax.tick_params(length=0, labelsize=10, colors="#30445b", pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e7edf1", zorder=0)
    fig.savefig(ROOT / "wave_predictions.png", dpi=150)


if __name__ == "__main__":
    main()
