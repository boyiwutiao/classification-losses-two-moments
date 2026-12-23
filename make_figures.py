"""Reproduce the figures from checked risk_data.json.

Run python numerical_checks.py first if risk_data.json is absent.
Use --risk-only to update the main comparison without rebuilding the supplement.
Dependencies: NumPy and Matplotlib. Outputs remain beside this script.
"""
from pathlib import Path
import argparse
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--risk-only", action="store_true",
                    help="Render only the main five-input risk comparison.")
args = parser.parse_args()
data = json.loads((ROOT / "risk_data.json").read_text(encoding="utf-8"))
by_key = {row["key"]: row for row in data["risk_comparison"]}
colors = ["#1f5a85", "#b65b1d"]

# Each panel compares laws at the same moments, with its own linear gap axis.
# The 137 mm canvas is placed close to its native size in both manuscript layouts.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": .6,
    "savefig.facecolor": "white",
})
laws = [
    ("normal", "Normal", "#386487", "o"),
    ("uniform", "Uniform", "#297c72", "s"),
    ("chi4", r"$\chi^2_4$", "#b56a32", "D"),
    ("laplace", "Laplace", "#87649c", "^"),
    ("t6", r"$t_6$", "#5d6b79", "v"),
]
panels = [
    ("logistic", "Logistic", .0205, [0, .005, .010, .015, .020]),
    ("hinge", "Hinge", .195, [0, .05, .10, .15]),
    ("normal_loss", "Standard normal", .050, [0, .01, .02, .03, .04]),
    ("absolute", "Absolute", .44, [0, .10, .20, .30, .40]),
]
# Leave room for the two-line headings below the upper panels.
fig, axes = plt.subplots(2, 2, figsize=(137/25.4, 80/25.4))
fig.subplots_adjust(left=.135, right=.985, bottom=.16, top=.79,
                    wspace=.25, hspace=.90)
value_labels = []
zero_labels = []
for ax, (letter, panel) in zip(axes.flat, zip("abcd", panels)):
    key, title, right, ticks = panel
    row = by_key[key]
    ax.set_xlim(-.035*right, right)
    ax.set_ylim(-.50, 4.72)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", direction="out", length=2.5, pad=3)
    ax.set_yticks([4, 3, 2, 1, 0], [law[1] for law in laws])
    if letter in "bd":
        ax.tick_params(axis="y", labelleft=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{tick:.3f}" for tick in ticks[1:]])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4e8eb", linewidth=.45)
    ax.axvline(0, color="#4b535a", linewidth=.75, zorder=1)
    zero_labels.append(ax.text(0, 4.49, r"$\Delta=0$", ha="left", va="center",
                               fontsize=8, color="#4b535a"))
    bound = row["bound"]
    relation = "=" if key == "absolute" else r"\approx"
    ax.set_title(
        f"({letter}) {title}\n" + rf"$\mathcal{{B}}_\ell {relation} {bound:.6f}$",
        loc="left", fontsize=9, pad=6, linespacing=1.25)
    for y, (law, _, color, marker) in zip([4, 3, 2, 1, 0], laws):
        gap = row[law + "_gap"]
        assert abs(gap - (bound - row[law])) < 1e-12
        ax.plot(gap, y, marker=marker, color=color, markersize=3.8,
                markeredgewidth=.55, linestyle="none", zorder=3)
        label = ax.annotate(f"{gap:.5f}", (gap, y), xytext=(5, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=8, color="#22282d")
        value_labels.append((ax, label, gap))
legend_handles = [
    Line2D([0], [0], linestyle="none", marker=marker, color=color,
           markersize=4, markeredgewidth=.55, label=label)
    for _, label, color, marker in laws
]
legend = fig.legend(handles=legend_handles, loc="upper center",
                    bbox_to_anchor=(.55, .995), ncol=5, frameon=False,
                    fontsize=8.5, handlelength=1, handletextpad=.4,
                    columnspacing=1.3, borderaxespad=0)
fig.supxlabel(r"Risk gap $\Delta_\ell(P)=\mathcal{B}_\ell-\mathbb{E}_P\ell(X)$",
              y=.025, fontsize=9)

# Check labels in display coordinates before writing the source-derived figure.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
legend_box = legend.get_window_extent(renderer)
assert fig.bbox.contains(legend_box.x0, legend_box.y0)
assert fig.bbox.contains(legend_box.x1, legend_box.y1)
for ax, label, gap in value_labels:
    assert label.get_text() == f"{gap:.5f}"
    box = label.get_window_extent(renderer)
    assert box.x1 < ax.bbox.x1, "A value label exceeds its panel."
    assert box.y0 >= ax.bbox.y0 and box.y1 <= ax.bbox.y1
for label in value_labels:
    assert fig.bbox.contains(*label[1].get_window_extent(renderer).get_points()[0])
for top_ax, bottom_ax in zip(axes[0], axes[1]):
    heading_box = bottom_ax._left_title.get_window_extent(renderer)
    tick_bottom = min(tick.get_window_extent(renderer).y0
                      for tick in top_ax.get_xticklabels())
    assert heading_box.y1 + 2 < tick_bottom, "Panel heading meets axis ticks."
for ax in axes.flat:
    heading_box = ax._left_title.get_window_extent(renderer)
    assert not heading_box.overlaps(legend_box), "Heading meets the legend."
    assert fig.bbox.contains(heading_box.x0, heading_box.y0)
    assert fig.bbox.contains(heading_box.x1, heading_box.y1)
for i, (_, label, _) in enumerate(value_labels):
    box = label.get_window_extent(renderer)
    assert all(not box.overlaps(other.get_window_extent(renderer))
               for _, other, _ in value_labels[i+1:]), "Value labels overlap."
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"risk_comparison.{ext}", dpi=300)
plt.close(fig)
print("Updated risk_comparison.pdf/png: 4 panels, 5 laws, 20 checked gap labels.")
if args.risk_only:
    raise SystemExit(0)

# Reproduce the supplementary fixed-moment family with its original layout.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.titlesize": 10.5, "axes.labelsize": 10,
                     "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": .7, "savefig.facecolor": "white"})
r = np.linspace(1., 4., 601)
log_bound = by_key["logistic"]["bound"]
log_risk = ((1-1/r**2)*math.log(2)
            + (np.logaddexp(0, r)+np.logaddexp(0, -r))/(2*r**2))
log_gap = log_bound-log_risk
abs_gap = 1-1/r
assert abs(log_gap[0]) < 1e-13 and abs(abs_gap[0]) < 1e-13
assert np.all(np.diff(log_gap) >= -1e-13) and np.all(np.diff(abs_gap) >= 0)
BLUE, ORANGE = colors


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3, width=.65)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=".89", linestyle=":", linewidth=.6)


fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.65))
fig.subplots_adjust(left=.10, right=.98, bottom=.26, top=.73, wspace=.28)
for ax, gap, row, title in zip(axes, [log_gap, abs_gap], [by_key["logistic"], by_key["absolute"]],
                               ["(a) Logistic loss", "(b) Absolute loss"]):
    style(ax)
    ax.plot(r, gap, color="black", linewidth=1.5, label=r"Three-point family $P_r$")
    ax.axhline(row["normal_gap"], color=BLUE, linestyle="--", linewidth=1.2)
    ax.axhline(row["uniform_gap"], color=ORANGE, linestyle="-.", linewidth=1.2)
    ax.axvline(math.sqrt(3), color=".75", linestyle=":", linewidth=.8, zorder=0)
    ax.plot([1], [0], marker="o", color="black", markersize=4)
    gap_old = (log_bound-((1-1/3)*math.log(2)
               + (np.logaddexp(0, math.sqrt(3))+np.logaddexp(0, -math.sqrt(3)))/6)
               if row["key"] == "logistic" else 1-1/math.sqrt(3))
    ax.plot([math.sqrt(3)], [gap_old], marker="s", markerfacecolor="white", markeredgecolor="black", markersize=4.5)
    ax.set_xlim(.94, 4.04)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(-.02*max(gap), 1.08*max(gap))
    ax.set_title(title, loc="left", pad=8)
    ax.set_xlabel(r"Family parameter $r$")
    ax.set_ylabel(r"Gap $\Delta_\ell(P)$")
axes[0].yaxis.set_major_locator(MultipleLocator(.02))
axes[1].yaxis.set_major_locator(MultipleLocator(.2))
fig.suptitle(r"Varying $P_r$ while $\mathbb{E}X=0$ and $\mathbb{E}X^2=1$", y=.98, fontsize=11)
family_legend = [Line2D([0], [0], color="black", linewidth=1.5, label=r"Three-point family $P_r$"),
                 Line2D([0], [0], color=BLUE, linestyle="--", label=r"Normal $N(0,1)$"),
                 Line2D([0], [0], color=ORANGE, linestyle="-.", label=r"Uniform $U[-\sqrt{3},\sqrt{3}]$")]
fig.legend(handles=family_legend, loc="upper center", bbox_to_anchor=(.54, .915), ncol=3,
           frameon=False, columnspacing=1.5, fontsize=9.6)
fig.text(.5, .055, r"$P_r=(1-r^{-2})\delta_0+\frac{1}{2r^2}(\delta_{-r}+\delta_r)$;   squares mark $r=\sqrt{3}$.",
         ha="center", fontsize=10)
fig.savefig(ROOT / "fixed_moment_gap_demo.pdf")
fig.savefig(ROOT / "fixed_moment_gap_demo.png", dpi=220)
plt.close(fig)
print("Reproduced risk_comparison.pdf/png and fixed_moment_gap_demo.pdf/png from local risk_data.json.")
