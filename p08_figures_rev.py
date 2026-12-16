"""Revision figures (600 dpi PNG + PDF). Same style and validated palette as p04; every series has marker + line style.
Fig1 framework (revised), Fig2 zero-shot incl. external hold-out, Fig4 strategies (LSTO priors) incl. external,
Fig5 decision map with loss-function boundaries, Fig7 posterior-risk calibration. Fig3 and Fig6 are kept from p04.
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import ecgb_core as C

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "xtick.color": "#191919", "ytick.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 600})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SC = {"never": ("#257de0", "o", "-", "never"), "always": ("#f47230", "s", "--", "always"),
      "shrink": ("#00b894", "^", "-.", "shrink"), "shrink_cc": ("#191919", "D", "-", "shrink + conflict check"),
      "seasonal": ("#f2a600", "v", ":", "seasonal")}
LV = {"L1": ("#257de0", "o"), "L2": ("#f47230", "s"), "L3": ("#00b894", "^"), "L4": ("#f2a600", "D"), "L5": ("#ee7fac", "v"),
      "L2x": ("#f47230", "P"), "L4x": ("#f2a600", "X")}
LNAME = {"L1": "L1 lab → field", "L2": "L2 same unit, next year", "L3": "L3 same hardware, other climate",
         "L4": "L4 across systems", "L5": "L5 temperate → tropical (restricted)",
         "L2x": "External: same unit, next year", "L4x": "External: across systems"}
W1, W2 = 3.54, 7.48
CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
T3 = pd.read_csv(os.path.join(C.TAB, "rev_table3_strategies.csv"))
TX = pd.read_csv(os.path.join(C.TAB, "ext_table_strategies.csv"))
CK = pd.read_csv(os.path.join(C.WORK, "rev_case_k.csv"))
EK = pd.read_csv(os.path.join(C.WORK, "ext_case_k.csv"))
TB = pd.read_csv(os.path.join(C.TAB, "rev_table_boundary.csv"))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(C.FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


# Fig. 1 framework -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W2, 3.4)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(-5, 44)


def box(x, y, w, h, t, fc="#f4f4f4", ec="#9c9c9c", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2))


box(1, 30, 18, 10, "Source model\n(laboratory sheet or\nfitted thermal + electrical)")
lv = ["L1  lab → field (1 module)", "L2  same unit, next year", "L3  same hardware, other climate", "L4  across systems",
      "L5  temperate → tropical\n(restricted case study)", "External hold-out (open)\nsame unit / across systems"]
for i, t in enumerate(lv):
    box(24, 37 - i * 6.9, 22, 4.8, t, fc="#f4f4f4" if i < 5 else "#ffffff", ec="#9c9c9c" if i < 5 else INK2, fs=6.2)
arrow(19.5, 35, 23.5, 35)
box(51, 31, 20, 9, "Zero-shot valid-period\nenergy error = scale |ln c|\n+ seasonal shape", fc="#eef4fd", ec="#257de0")
box(51, 17, 20, 9, "Thermal → energy\naccounting identity\ne_th = γΔT_W /\n[1 + γ(T̄_W − 25)]", fc="#eef4fd", ec="#257de0", fs=6.2)
for i in range(6): arrow(46.5, 39.4 - i * 6.9, 50.5, 35.5 if i < 3 else 21.5)
box(76, 31, 23, 9, "k-day window ĉ  →  shrink\nln c = m + w(ln ĉ − m)\nw = τ²/(τ² + σ_k²)\nuse ĉ if prior conflicts", fc="#fff4ec", ec="#f47230", fs=6.2)
box(76, 17, 23, 9, "Decision and risk\nretrospective boundary |ln c|/σ_k\nposterior risk Pr(|e| > ε)", fc="#fff4ec", ec="#f47230", fs=6.2)
arrow(71.5, 35.5, 75.5, 35.5); arrow(87.5, 30.5, 87.5, 26.5); arrow(71.5, 21.5, 75.5, 21.5)
ax.text(1, -4, "Open data: IEA PVPS Task 13 (1 module), NREL PVDAQ (10 systems + 9 external hold-out systems). Restricted: Chiang Rai rooftop "
        "(2 arrays). σ_k from the source's own data; m, τ² from other transfers.", fontsize=6.0, color=INK2)
save(fig, "Fig1_framework")

# Fig. 2 zero-shot incl. external -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(W1 * 1.15, 2.6))
order = ["L1", "L2", "L3", "L4", "L5", "L2x", "L4x"]
EK14 = EK[EK.k == 14]
for i, L in enumerate(order):
    v = 100 * (CS[CS.level == L].e0.abs().values if not L.endswith("x") else EK14[EK14.level == L].e0.abs().values)
    if len(v) > 2:
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="#f4f4f4" if not L.endswith("x") else "#ffffff", ec=INK2, lw=0.6), medianprops=dict(color=INK, lw=1.2),
                   whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
    jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(v))
    ax.scatter(i + jit, v, s=9, color=LV[L][0], marker=LV[L][1], edgecolor="white", lw=0.3, zorder=3)
    ax.text(i, 95, f"n={len(v)}", ha="center", fontsize=6, color=INK2)
ax.axvline(4.5, color=INK2, lw=0.6, ls=":")
ax.set_yscale("log"); ax.set_ylim(0.03, 150); ax.set_xticks(range(len(order)))
ax.set_xticklabels(["L1", "L2", "L3", "L4", "L5", "Ext.\nL2", "Ext.\nL4"])
ax.set_ylabel("|zero-shot valid-period energy error| (%)"); grid(ax)
save(fig, "Fig2_zero_shot")

# Fig. 4 strategies vs k (LSTO priors) incl. external -----------------------------------------
fig, axs = plt.subplots(2, 4, figsize=(W2, 4.0))
axs = axs.ravel()
panels = ["L1", "L2", "L3", "L4", "L5", "L2x", "L4x"]
for ax, L in zip(axs, panels):
    t = TX[TX.level == L] if L.endswith("x") else T3[T3.level == L]
    kk = t.k if "k" in t else t.k_days
    for s, (c, mk, ls, lab) in SC.items():
        y = 100 * t[f"{s}_med"]
        if y.notna().any():
            ax.plot(kk, y, color=c, marker=mk, ls=ls, ms=3.0, lw=1.0, label=lab)
    ax.set_xscale("log"); ax.set_xticks([3, 7, 14, 30, 60]); ax.set_xticklabels(["3", "7", "14", "30", "60"])
    ax.minorticks_off()
    ax.set_title(LNAME[L].replace(" (restricted)", "*"), fontsize=6.4, color=INK)
    ax.set_ylim(bottom=0); grid(ax)
for i in (0, 4): axs[i].set_ylabel("Median |energy error| (%)")
for i in (3, 4, 5, 6): axs[i].set_xlabel("Window k (days)")
axs[7].set_axis_off()
h, l = axs[1].get_legend_handles_labels()
axs[7].legend(h, l, loc="center", fontsize=6.6, handlelength=2.6)
fig.tight_layout(w_pad=0.5, h_pad=0.8)
save(fig, "Fig4_strategies")

# Fig. 5 decision map with boundaries -------------------------------------------------------
r50 = TB[(TB.k == 14) & (TB.subset == "all") & (TB.kind == "oracle")].iloc[0]
L14 = CK[(CK.k == 14) & (CK.scheme == "lsto") & (CK.level != "L1")].copy()
L14["win"] = L14.med_always < L14.med_never
fig, ax = plt.subplots(figsize=(W1, 3.5))
for L in ["L2", "L3", "L4", "L5"]:
    d = L14[L14.level == L]
    ax.scatter(100 * np.sqrt(d.s2), 100 * d.abs_lnc, color=LV[L][0], marker=LV[L][1], s=14, edgecolor="white", lw=0.4, label=LNAME[L], zorder=3)
    hit = d[d.win]
    ax.scatter(100 * np.sqrt(hit.s2), 100 * hit.abs_lnc, facecolor="none", edgecolor=INK, s=34, lw=0.6, zorder=2)
xx = np.logspace(-0.5, 1.6, 50)
for r, ls, lab in ((r50.r50, ":", f"empirical 50 %: {r50.r50:.2f}σ (median |e|)"), (0.6745, "-.", "Gaussian, median |e|: 0.67σ"),
                   (1.0, "--", "Gaussian, mean e²: 1σ"), (2.0, (0, (1, 3)), "2σ threshold heuristic")):
    ax.plot(xx, r * xx, color=INK if r != r50.r50 else INK2, lw=0.8, ls=ls, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.4, 30); ax.set_ylim(0.03, 100)
ax.set_xlabel(r"Seasonal window SD of the source, $\sigma_{14}$ (%)"); ax.set_ylabel(r"True scale error $|\ln c|$ (%)"); grid(ax)
ax.scatter([], [], facecolor="none", edgecolor=INK, s=34, lw=0.6, label="ringed: recalibration better")
ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, columnspacing=0.8, handlelength=2.2)
save(fig, "Fig5_decision_map")

# Fig. 7 posterior risk calibration --------------------------------------------------------
fig, ax = plt.subplots(figsize=(W1, 3.0))
LS = CK[(CK.scheme == "lsto") & (CK.level != "L1")]
for L in ["L2", "L3", "L4", "L5"]:
    g = LS[LS.level == L].groupby("k")[["Rpred_5", "Robs_5"]].median()
    ax.plot(100 * g.Rpred_5, 100 * g.Robs_5, color=LV[L][0], marker=LV[L][1], ms=3.5, lw=0.9, label=LNAME[L])
for L in ["L2x", "L4x"]:
    g = EK[EK.level == L].groupby("k")[["Rpred_5", "Robs_5"]].median()
    ax.plot(100 * g.Rpred_5, 100 * g.Robs_5, color=LV[L][0], marker=LV[L][1], ms=4, lw=0.9, ls="--", label=LNAME[L])
ax.plot([0, 100], [0, 100], color=INK2, lw=0.7, ls=":")
ax.set_xlim(-2, 60); ax.set_ylim(-2, 90)
ax.set_xlabel("Predicted Pr(|e| > 5 %) for the shrinkage estimate (%)"); ax.set_ylabel("Observed share of windows with |e| > 5 % (%)")
grid(ax); ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handlelength=2.2)
save(fig, "Fig7_risk_calibration")
print("revision figures written")
