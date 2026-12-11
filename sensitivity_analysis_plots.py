"""
Figures for the PDI sensitivity analysis.
Reads distances_and_SVI_CSV.csv directly (no other inputs needed) and writes:
  pdi_sensitivity_tests.png - Tests 1-4 (cutoff, one-weight-at-a-time, weight bands, robustness)
Requires numpy, pandas, matplotlib.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# ---------------------------------------------------------------- data
df = pd.read_csv("distances_and_SVI_CSV.csv", dtype={"GEOIDFQ": str})
df["id"] = df["GEOIDFQ"].str.replace("1500000US", "", regex=False)
X = np.c_[df["distance_norm"], df["distance_norm_2"], df["RPL_THEMES- SVI"]]  # [hospital, pharmacy, SVI]


def n_deserts(w, cutoff):
    return int(((X @ np.asarray(w)) >= cutoff).sum())


# Full grid: 66 weight sets (step 0.1) x 10 cutoffs (0.30-0.75) = 660 scenarios
W_FULL = [(h / 10, p / 10, (10 - h - p) / 10) for h in range(11) for p in range(11 - h)]
C_FULL = np.round(np.arange(0.30, 0.751, 0.05), 2)
freq = np.zeros(len(df))
for w in W_FULL:
    pdi = X @ np.array(w)
    for c in C_FULL:
        freq += pdi >= c
freq /= len(W_FULL) * len(C_FULL)
base = X.mean(axis=1) >= 0.5

# Table 2 numbering in the paper
NUM = {"310919567001": 1, "310759563001": 2, "311719571001": 3, "310319559002": 4, "310099724001": 5,
       "310319558005": 6, "310430101011": 7, "310430101012": 8, "311659501001": 9, "310430101022": 10}
COUNTY = {75: "Grant", 91: "Hooker", 171: "Thomas", 31: "Cherry", 9: "Blaine", 43: "Dakota", 165: "Sioux"}
CASE_STUDY = (75, 91, 171, 9)
COL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def plain_log_axis(ax, ticks=(5, 10, 20, 50, 100, 200, 300)):
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.grid(axis="y", color="#ddd", lw=0.6)
    ax.set_axisbelow(True)


# ================================================== Figure 1: Tests 1-4
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))

# Test 1 - cutoff only
cuts = [0.40, 0.45, 0.50, 0.55, 0.60]
vals = [n_deserts([1/3] * 3, c) for c in cuts]
a = ax[0, 0]
bars = a.bar([f"{c:.2f}" for c in cuts], vals, color=[COL[0] if c == 0.5 else "#bbb" for c in cuts])
a.bar_label(bars)
a.set_xlabel("PDI cutoff"); a.set_ylabel("Number of deserts")
a.set_title("Test 1. Cutoff only (weights = 1/3 each)", loc="left", fontweight="bold")

# Test 2 - one weight at a time, others split the remainder, cutoff 0.5
a = ax[0, 1]
ws = np.linspace(0.1, 0.6, 26)
for i, (name, col) in enumerate(zip(["Hospital distance", "Pharmacy distance", "SVI"], COL)):
    y = []
    for wi in ws:
        w = np.full(3, (1 - wi) / 2); w[i] = wi
        y.append(n_deserts(w, 0.5))
    a.plot(ws, y, color=col, lw=2, label=name)
a.axvline(1/3, color="k", ls=":", lw=1); a.text(1/3 + .005, 150, "base 1/3", fontsize=8)
a.set_yscale("log"); a.set_ylim(3, 400); plain_log_axis(a)
a.set_xlabel("Weight on this component (other two split the rest)")
a.set_ylabel("Number of deserts (cutoff 0.5, log scale)")
a.set_title("Test 2. One weight at a time", loc="left", fontweight="bold"); a.legend()


# Test 3 - all weights within 1/3 +/- d
def band(d, step=0.05):
    v = np.arange(1/3 - d, 1/3 + d + 1e-9, step)
    return [(p, q, 1 - p - q) for p in v for q in v if abs(1 - p - q - 1/3) <= d + 1e-9 and 1 - p - q >= 0]


a = ax[1, 0]
ds = [0.05, 0.10, 0.15, 0.20]
for cutset, label, off, col in [([0.5], "Cutoff 0.5", -0.006, COL[0]),
                                ([0.45, 0.5, 0.55], "Cutoff 0.45–0.55", 0.006, COL[1])]:
    for j, d in enumerate(ds):
        cnt = [n_deserts(w, c) for w in band(d) for c in cutset]
        x = d + off
        a.vlines(x, min(cnt), max(cnt), color=col, lw=6, alpha=.45, label=label if j == 0 else None)
        a.plot(x, np.median(cnt), "o", color=col, mec="k")
        a.text(x + 0.004 * np.sign(off), max(cnt), f"{max(cnt)}", fontsize=8, va="bottom",
               ha="left" if off > 0 else "right", color=col)
a.axhline(10, color="k", ls=":", lw=1); a.text(0.035, 10.8, "base case = 10", fontsize=8)
a.set_yscale("log"); a.set_ylim(4, 400); plain_log_axis(a)
a.set_xticks(ds, [f"±{d:.2f}" for d in ds])
a.set_xlabel("How far each weight may move from 1/3")
a.set_ylabel("Number of deserts (log scale)\nbar = min–max, dot = median")
a.set_title("Test 3. All weights varied around 1/3", loc="left", fontweight="bold")
a.legend(loc="upper left")

# Test 4 - robustness of each base-case desert
a = ax[1, 1]
d = df[base].assign(f=freq[base]).sort_values("f")
labels = [f"Desert {NUM[i]} ({COUNTY[c]})" for c, i in zip(d.COUNTYFP, d.id)]
colors = [COL[3] if c == 43 else (COL[2] if c in CASE_STUDY else COL[0]) for c in d.COUNTYFP]
bars = a.barh(labels, d.f * 100, color=colors)
a.bar_label(bars, fmt="%.0f%%", padding=3); a.set_xlim(0, 105)
a.axvline(60, color="k", ls=":", lw=1)
a.set_xlabel("% of 660 scenarios flagged as desert")
a.set_title("Test 4. How robust is each base-case desert?", loc="left", fontweight="bold")
a.legend(handles=[Patch(color=COL[2], label="Routing case-study county"),
                  Patch(color=COL[0], label="Other rural"),
                  Patch(color=COL[3], label="Dakota (urban, border)")], loc="lower right", fontsize=8)

for x in ax.flat:
    x.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("pdi_sensitivity_tests.png", dpi=160)
plt.close()

print("Saved pdi_sensitivity_tests.png")
