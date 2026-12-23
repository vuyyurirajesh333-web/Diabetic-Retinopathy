"""Charts for the report, drawn only from the measured files in outputs/evaluation."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
EV, OUT = ROOT / "outputs/evaluation", ROOT / "Project_Report/figures"
INK, SOFT, GRID, NEW, OLD = "#161616", "#5b5f63", "#e3e5e7", "#2a78d6", "#a9adb1"
NAMES = ["None", "Mild", "Moderate", "Severe", "Proliferative"]
plt.rcParams.update({"font.family": ["Segoe UI", "Arial"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
read = lambda n: json.loads((EV / f"{n}.json").read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def confusion(m):
    c = np.array(m["confusion_matrix"])
    share = c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("b", ["#f7f9fc", "#0d366b"]), vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{c[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", color="white" if share[i, j] > 0.65 else INK, fontsize=9.5)
    ax.set_xticks(range(5), NAMES)
    ax.set_yticks(range(5), [f"{n} ({t})" for n, t in zip(NAMES, c.sum(1))])
    ax.set(xlabel="Grade from the model", ylabel="Grade in the dataset (photos)")
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    save(fig, "confusion_matrix")


def before_after(new, old):
    rows = [("Weighted kappa", "quadratic_kappa"), ("Sensitivity", "sensitivity"), ("Specificity", "specificity"), ("Exact grade", "accuracy")]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for i, (_, k) in enumerate(rows):
        for off, r, col in ((-0.13, old, OLD), (0.13, new, NEW)):
            v = r[k]
            lo, hi = v["ci95"] if "ci95" in v else (v["lower"], v["upper"])
            ax.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(v["point"], i + off, "o", color=col, ms=8, mec="white", mew=1.5, label={OLD: "Old model", NEW: "New model"}[col] if i == 0 else None)
            ax.text(1.012, i + off, f"{v['point']:.3f}", va="center", fontsize=9, color=INK if col == NEW else SOFT)
    ax.set_yticks(range(4), [r[0] for r in rows])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0.6, 1.0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Score. Lines show the 95% range.")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2)
    save(fig, "before_after")


def calibration(m):
    b = m["calibration_referable"]["bins"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot([0, 1], [0, 1], color=OLD, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.60, 0.53, "perfect", color=SOFT, fontsize=9, rotation=42)
    ax.plot([x["predicted"] for x in b], [x["observed"] for x in b], color=NEW, lw=2)
    ax.scatter([x["predicted"] for x in b], [x["observed"] for x in b], s=[30 + 1.1 * x["n"] for x in b], color=NEW, edgecolor="white", lw=1.5, zorder=3)
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.08), xlabel="Chance given by the model", ylabel="Share that really was referable")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "calibration")


def decisions(m):
    order = [("ROUTINE FOLLOW-UP", "Routine", "#cde2fb"), ("HUMAN REVIEW", "Person checks", "#6da7ec"), ("REFER TO OPHTHALMOLOGIST", "Refer", "#184f95"), ("RECAPTURE", "Retake photo", "#c9cccf")]
    t = m["workflow"]["decision_by_true_grade"]
    fig, ax = plt.subplots(figsize=(6.6, 3))
    for i in range(5):
        row, left, n = t[str(i)], 0, sum(t[str(i)].values())
        for k, label, col in order:
            v = row.get(k, 0) / n
            ax.barh(i, v, left=left, color=col, height=0.56, edgecolor="white", linewidth=2, label=label if i == 0 else None)
            if v > 0.05:
                ax.text(left + v / 2, i, row[k], ha="center", va="center", fontsize=9, color="white" if col == "#184f95" else INK)
            left += v
    ax.set_yticks(range(5), NAMES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Share of photos. Numbers are photos.", ylabel="Grade in the dataset")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.17), handlelength=1)
    save(fig, "decisions")


if __name__ == "__main__":
    new, old = read("test_metrics"), read("old_metrics")
    confusion(new)
    before_after(new, old)
    calibration(new)
    decisions(new)
    print("figures saved")
