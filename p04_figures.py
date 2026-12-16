"""Figures (600 dpi PNG + PDF). Palette validated with the dataviz validator (light mode, white surface);
contrast WARN for slots 2-5 -> every series also carries a marker and line style, and a legend."""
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
SC = {"never": ("#257de0", "o", "-"), "always": ("#f47230", "s", "--"), "threshold": ("#00b894", "^", "-."), "shrink": ("#191919", "D", "-")}
LV = {"L1": ("#257de0", "o"), "L2": ("#f47230", "s"), "L3": ("#00b894", "^"), "L4": ("#f2a600", "D"), "L5": ("#ee7fac", "v")}
LNAME = {"L1": "L1 lab → field", "L2": "L2 same unit, next year", "L3": "L3 same hardware, other climate",
         "L4": "L4 across systems", "L5": "L5 temperate → tropical"}
W1, W2 = 3.54, 7.48
CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
WW = pd.read_csv(os.path.join(C.WORK, "windows.csv.gz"))
T3 = pd.read_csv(os.path.join(C.TAB, "table3_strategies.csv"))
DM = pd.read_csv(os.path.join(C.WORK, "decision_map.csv"))
DT = pd.read_csv(os.path.join(C.WORK, "daily_case_tables.csv.gz"), parse_dates=["day"])


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(C.FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


# Fig. 1 framework ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W2, 2.9)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, w, h, t, fc="#f4f4f4", ec="#9c9c9c", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2))
box(1, 28, 20, 10, "Source model\n(lab sheet or fitted\nthermal + electrical)", bold=False)
levels = ["L1  lab → field (1 module)", "L2  same unit, next year", "L3  same hardware, other climate", "L4  across systems", "L5  temperate → tropical"]
for i, t in enumerate(levels):
    box(27, 33 - i * 6.6, 25, 5, t, fs=6.8)
arrow(21.5, 33, 26.5, 33)
box(58, 28, 19, 10, "Zero-shot energy error\nscale  |ln c|\n+ seasonal shape σ_k", fc="#eef4fd", ec="#257de0")
box(58, 13, 19, 10, "Thermal → energy\npropagation (N2)\ne_th ≈ γ · ΔT_w", fc="#eef4fd", ec="#257de0")
for i in range(5): arrow(52.5, 35.5 - i * 6.6, 57.5, 33 if i < 3 else 18)
box(81, 28, 18, 10, "Recalibrate with k days?\nln c = m + w(ln ĉ − m)\nw = τ²/(τ² + σ_k²)", fc="#fff4ec", ec="#f47230", fs=6.4)
box(81, 13, 18, 10, "Decision\ndirect use, scale-only\nrecalibration, or no\nshort-window recalibration", fc="#fff4ec", ec="#f47230", fs=6.4)
arrow(77.5, 33, 80.5, 33); arrow(90, 27.5, 90, 23.5); arrow(77.5, 18, 80.5, 18)
ax.text(1, 2, "Data: IEA PVPS Task 13 (1 module), NREL PVDAQ (10 systems, 4 climates), Chiang Rai rooftop (2 zones, Cwa). "
        "σ_k from the source's own data; τ², m from other targets.", fontsize=6.4, color=INK2)
save(fig, "Fig1_framework")

# Fig. 2 zero-shot error by level ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W1, 2.6))
order = ["L1", "L2", "L3", "L4", "L5"]
for i, L in enumerate(order):
    v = 100 * CS[CS.level == L].e0.abs().values
    if len(v) > 2:
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="#f4f4f4", ec=INK2, lw=0.6), medianprops=dict(color=INK, lw=1.2),
                   whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
    jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(v))
    ax.scatter(i + jit, v, s=10, color=LV[L][0], marker=LV[L][1], edgecolor="white", lw=0.4, zorder=3)
    ax.text(i, 95, f"n={len(v)}", ha="center", fontsize=6.5, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.03, 150); ax.set_xticks(range(5)); ax.set_xticklabels(order)
ax.set_ylabel("|zero-shot annual energy error| (%)"); grid(ax)
save(fig, "Fig2_zero_shot")

# Fig. 3 seasonal shape: monthly ratio relative to the case total, median per level ------------------
DT["month"] = DT.day.dt.month
fig, ax = plt.subplots(figsize=(W1, 2.5))
for L in order:
    ids = CS[CS.level == L].case
    rows = []
    for cid in ids:
        g = DT[DT.case == cid]
        tot = g.E.sum() / g.P.sum()
        m = g.groupby("month")[["E", "P"]].sum(); m = m.E / m.P / tot
        rows.append(m)
    M = pd.concat(rows, axis=1)
    med = 100 * (M.median(axis=1) - 1)
    ax.plot(med.index, med.values, color=LV[L][0], marker=LV[L][1], ms=3.5, lw=1.2, label=LNAME[L])
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_xlabel("Month")
ax.set_ylabel("Monthly measured/predicted\nrelative to annual (%)"); grid(ax)
ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, handlelength=2.2, columnspacing=1.0)
save(fig, "Fig3_seasonal_shape")

# Fig. 4 recalibration strategies vs window length -------------------------------------------
fig, axs = plt.subplots(1, 5, figsize=(W2, 2.2), sharey=False)
for ax, L in zip(axs, order):
    t = T3[T3.level == L]
    for s, (c, mk, ls) in SC.items():
        ax.plot(t.k_days, 100 * t[f"{s}_median"], color=c, marker=mk, ls=ls, ms=3.2, lw=1.1, label=s)
        ax.fill_between(t.k_days, 100 * t[f"{s}_lo"], 100 * t[f"{s}_hi"], color=c, alpha=0.10, lw=0)
    ax.set_xscale("log"); ax.set_xticks([3, 7, 14, 30, 60]); ax.set_xticklabels(["3", "7", "14", "30", "60"])
    ax.set_title(LNAME[L], fontsize=6.8, color=INK); ax.set_xlabel("Window k (days)"); grid(ax)
    ax.set_ylim(bottom=0)
axs[0].set_ylabel("Median |annual energy error| (%)")
fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.4, handlelength=2.6, bbox_to_anchor=(0.5, -0.01))
save(fig, "Fig4_strategies")

# Fig. 5 decision map ----------------------------------------------------------------------
T5 = pd.read_csv(os.path.join(C.TAB, "table5_decision_boundary.csv")); R50 = T5.logit_ratio50.iloc[0]
fig, ax = plt.subplots(figsize=(W1, 3.4))
for L in order:
    d = DM[DM.level == L]
    ax.scatter(100 * d.sigma14, 100 * d.abs_scale, color=LV[L][0], marker=LV[L][1], s=14, edgecolor="white", lw=0.4, label=LNAME[L], zorder=3)
    hit = d[d.recal_wins]
    ax.scatter(100 * hit.sigma14, 100 * hit.abs_scale, facecolor="none", edgecolor=INK, s=34, lw=0.6, zorder=2)
xx = np.logspace(-0.5, 1.6, 50)
ax.plot(xx, 2 * xx, color=INK, lw=0.8, ls="--", label=r"threshold rule $|\ln c| = 2\sigma_{14}$")
ax.plot(xx, R50 * xx, color=INK2, lw=0.8, ls=":", label=r"fitted 50%% boundary $|\ln c| = %.2f\,\sigma_{14}$" % R50)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.4, 30); ax.set_ylim(0.03, 100)
ax.set_xlabel(r"Seasonal window SD of the source, $\sigma_{14}$ (%)"); ax.set_ylabel(r"True scale error $|\ln c|$ (%)"); grid(ax)
ax.scatter([], [], facecolor="none", edgecolor=INK, s=34, lw=0.6, label="ringed: 14-d recalibration better than none")
ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, columnspacing=0.8, handlelength=2.0)
save(fig, "Fig5_decision_map")

# Fig. 6 N2 propagation -------------------------------------------------------------------
c = CS[CS.e_th.notna() & (CS.level != "L1")]
c = c[c.gamma_tgt < -1e-4]
fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.75, 2.5))
ax = axs[0]
for L in order[1:]:
    d = c[c.level == L]
    ax.scatter(100 * d.e_th, 100 * d.e_th_hat, color=LV[L][0], marker=LV[L][1], s=12, edgecolor="white", lw=0.4, label=LNAME[L])
lim = 100 * np.nanmax(np.abs(c[["e_th", "e_th_hat"]].values)) * 1.1
ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, ls="--"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("Thermal-only energy error, model swap (%)"); ax.set_ylabel(r"$\gamma\,\Delta T_w$ (%)"); grid(ax); ax.legend(fontsize=5.6, loc="upper left")
ax = axs[1]
PRM = pd.read_csv(os.path.join(C.WORK, "params_full_record.csv"), index_col=0); PRM.index = PRM.index.astype(str)
for i, L in enumerate(order):
    d = CS[(CS.level == L) & CS.e_th.notna()]
    if not len(d): continue
    a = 100 * d.e0.abs().median()
    ax.bar(i - 0.18, a, 0.34, color="#d9d9d9", edgecolor=INK2, lw=0.5, label="total |e0|" if i == 0 else None)
    if L == "L5":  # target gamma at bound 0: estimate with the source gamma
        b = 100 * (d.src.astype(str).map(PRM.gamma) * d.dT_w).abs().median()
        ax.bar(i + 0.18, b, 0.34, color="white", edgecolor=LV[L][0], lw=0.8, hatch="....", label=r"L5: $\gamma_{src}\,\Delta T_w$ estimate")
    else:
        d = d if L == "L1" else d[d.gamma_tgt < -1e-4]
        b = 100 * d.e_th.abs().median()
        ax.bar(i + 0.18, b, 0.34, color=LV[L][0], edgecolor=INK2, lw=0.5, hatch="////", label="thermal-only |e_th|" if i == 0 else None)
ax.set_xticks(range(5)); ax.set_xticklabels(order); ax.set_ylabel("Median |error| (%)"); grid(ax); ax.legend(fontsize=6, loc="upper left")
fig.tight_layout()
save(fig, "Fig6_thermal_propagation")
print("figures written to", C.FIG)
