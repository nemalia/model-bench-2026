"""Draw three figures of the report from the CSV files in data/.

Usage: python scripts/figures.py [data_dir] [out_dir]
Needs matplotlib and numpy. Uses Archivo and Instrument Sans if installed, otherwise the default font.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
OUT.mkdir(exist_ok=True)

ACC, GREY, DARK, MID, GOOD, BAD = "#90632A", "#B5ADA2", "#2A241C", "#736B62", "#3F5C4A", "#BE422F"
installed = {f.name for f in font_manager.fontManager.ttflist}
BODY = "Instrument Sans" if "Instrument Sans" in installed else plt.rcParams["font.family"]
TITLE = {"fontfamily": "Archivo"} if "Archivo" in installed else {}
plt.rcParams.update({"font.family": BODY, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA0A6", "xtick.color": "#5F6368", "ytick.color": "#5F6368", "savefig.dpi": 200})
pct = FuncFormatter(lambda v, _: f"{v:g}%")


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def title(fig, text):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", color=DARK, **TITLE)


# Figure 1: score and 95% interval of the 14 configurations that meet every criterion
main = []
for r in rows("main-table.csv"):
    p = float(r["pass"].split("%")[0])
    lo, hi = (float(x) for x in r["ci95_pct"].split("–"))
    main.append((r["configuration"] + f" (run {r['run']})", p, lo, hi, r["note"] == "EXPLORATORY"))
main.sort(key=lambda m: -m[1])
fig, ax = plt.subplots(figsize=(8, 5.6))
for i, (name, p, lo, hi, exp) in enumerate(main):
    y = len(main) - 1 - i
    ax.plot([lo, hi], [y, y], color=GREY if exp else ACC, lw=2.6, solid_capstyle="round")
    ax.scatter([p], [y], s=38, color="white" if exp else DARK, edgecolors=DARK, lw=1.3, zorder=3)
ax.axvline(75, ls="--", lw=1, color=MID)
ax.set_yticks(range(len(main)))
ax.set_yticklabels([m[0] for m in reversed(main)], fontsize=8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(55, 101)
ax.xaxis.set_major_formatter(pct)
ax.grid(True, axis="x", color="#E8EAED", lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Tasks fully passed")
title(fig, "Configurations that meet every criterion: score and 95% interval")
ax.set_title("Bootstrap over the 24 tasks. * Exploratory setting (grey interval). Dashed line: 75% threshold.", loc="left", fontsize=8.5, color=MID)
fig.tight_layout()
fig.savefig(OUT / "fig1-intervals.png", bbox_inches="tight")
plt.close(fig)

# Figure 2: accuracy against p95 call time, with the Pareto frontier
pts = [r for r in rows("pareto.csv") if float(r["pass_rate"]) > 0]
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.axvline(60, ls="--", lw=1, color=MID)
ax.axhline(75, ls="--", lw=1, color=MID)
for r in pts:
    go = r["verdict"] == "GO"
    ax.scatter([float(r["p95_s"])], [100 * float(r["pass_rate"])], s=48, marker="D" if "schema" in r["label"] else "o",
               facecolors=GOOD if go else "white", edgecolors=GOOD if go else GREY, linewidths=1.5, zorder=3)
front = sorted((float(r["p95_s"]), 100 * float(r["pass_rate"])) for r in pts if r["pareto"] == "yes")
xs, ys = [], []
for i, (x, y) in enumerate(front):
    if i:
        xs.append(x)
        ys.append(front[i - 1][1])
    xs.append(x)
    ys.append(y)
ax.plot(xs, ys, color=ACC, lw=1.8, zorder=2)
ax.set_xscale("log")
ax.set_xlim(5, 80)
ax.set_ylim(40, 100)
ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 30, 60]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
ax.yaxis.set_major_formatter(pct)
ax.set_xlabel("Call time, 95th percentile (log scale)")
ax.set_ylabel("Tasks fully passed")
ax.grid(True, color="#E8EAED", lw=0.8)
ax.set_axisbelow(True)
title(fig, "Accuracy against call time, with the Pareto frontier")
ax.set_title("Latest complete measurement of each configuration. Green: meets every criterion. Diamond: reply schema enforced.", loc="left", fontsize=8.5, color=MID)
fig.tight_layout()
fig.savefig(OUT / "fig2-pareto.png", bbox_inches="tight")
plt.close(fig)

# Figure 7: share of calls passed per situation
sit = rows("per-situation.csv")
cols = [c for c in sit[0] if c.startswith("I-")]
M = np.array([[100 * int(r[c].split("/")[0]) / int(r[c].split("/")[1]) for c in cols] for r in sit])
cm = LinearSegmentedColormap.from_list("nem", [BAD, "#E9D9C4", "#FBF8F3", "#9FB3A5", GOOD])
fig, ax = plt.subplots(figsize=(8, 5.6))
ax.imshow(M, cmap=cm, vmin=0, vmax=100, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if (v <= 20 or v >= 95) else DARK)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, fontsize=8)
ax.xaxis.tick_top()
ax.set_yticks(range(len(sit)))
ax.set_yticklabels([f"{r['configuration']} (run {r['run']})" for r in sit], fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
title(fig, "Share of calls passed per situation")
fig.text(0.02, 0.012, "6 calls per situation (French and English together), 3 for I-04b and I-10b.", fontsize=8, color=MID)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "fig7-situations.png", bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
