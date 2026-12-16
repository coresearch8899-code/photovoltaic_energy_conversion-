"""R2 figures (600 dpi PNG + PDF), same style and validated palette as p04/p08.
Core design: L1-L4 open data with open priors; restricted Chiang Rai cases (L2r same unit next year, L5 temperate ->
tropical) shown separately and marked. Fig 6 (risk) now shows case-balanced predicted vs observed exceedance over all
window lengths, for plain and conflict-aware shrinkage, from the same window table as every other result.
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
      "L2r": ("#ee7fac", "s"), "L2x": ("#f47230", "P"), "L4x": ("#f2a600", "X")}
LNAME = {"L1": "L1 lab → field", "L2": "L2 same unit, next year", "L3": "L3 same hardware, other climate",
         "L4": "L4 across systems", "L5": "L5 temperate → tropical*", "L2r": "L2r same unit, next year, tropical*",
         "L2x": "External: same unit, next year", "L4x": "External: across systems"}
W1, W2 = 3.54, 7.48
RESTR = {"9002", "9003"}
CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
CS.loc[(CS.level == "L2") & CS.tgt.astype(str).isin(RESTR), "level"] = "L2r"
T3 = pd.read_csv(os.path.join(C.TAB, "r2_core_table3.csv"))
TX = pd.read_csv(os.path.join(C.TAB, "r2_external_table.csv"))
CK = pd.read_csv(os.path.join(C.WORK, "r2_case_k_core.csv"))
EK = pd.read_csv(os.path.join(C.WORK, "r2_case_k_external.csv"))
TB = pd.read_csv(os.path.join(C.TAB, "r2_boundary.csv"))
RK = pd.read_csv(os.path.join(C.TAB, "r2_core_risk.csv"))
RX = pd.read_csv(os.path.join(C.TAB, "r2_risk_metrics.csv"))
DT = pd.read_csv(os.path.join(C.WORK, "daily_case_tables.csv.gz"), parse_dates=["day"])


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
      "Restricted case study (tropical)\nL2r same unit; L5 temperate source", "External hold-out (open)\nsame unit / across systems"]
for i, t in enumerate(lv):
    box(24, 37 - i * 6.9, 22, 4.8, t, fc="#f4f4f4" if i < 4 else "#ffffff", ec="#9c9c9c" if i < 4 else INK2, fs=6.0)
arrow(19.5, 35, 23.5, 35)
box(51, 31, 20, 9, "Zero-shot valid-period error:\nwhole-record scale bias |ln c|;\nresidual seasonal shape\nafter scale correction", fc="#eef4fd", ec="#257de0", fs=6.2)
box(51, 17, 20, 9, "Thermal → energy\naccounting identity\ne_th = γΔT_W /\n[1 + γ(T̄_W − 25)]", fc="#eef4fd", ec="#257de0", fs=6.2)
for i in range(6): arrow(46.5, 39.4 - i * 6.9, 50.5, 35.5 if i < 3 else 21.5)
box(76, 31, 23, 9, "k-day window ĉ  →  shrink\nln c = m + w(ln ĉ − m)\nw = τ²/(τ² + σ_k²)\nuse ĉ if prior conflicts", fc="#fff4ec", ec="#f47230", fs=6.2)
box(76, 17, 23, 9, "Decision and risk\nretrospective ratio |ln c|/σ_k\nposterior risk Pr(|e| > ε)", fc="#fff4ec", ec="#f47230", fs=6.2)
arrow(71.5, 35.5, 75.5, 35.5); arrow(87.5, 30.5, 87.5, 26.5); arrow(71.5, 21.5, 75.5, 21.5)
ax.text(1, -4, "Open data: IEA PVPS Task 13 (1 module), NREL PVDAQ (10 systems + 9 external hold-out systems); priors from open data only.\n"
        "Restricted: Chiang Rai rooftop (2 arrays), evaluated with the open-data priors. σ_k from the source's own data.", fontsize=6.0, color=INK2)
save(fig, "Fig1_framework")

# Fig. 2 zero-shot ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W1 * 1.25, 2.6))
order = ["L1", "L2", "L3", "L4", "L2x", "L4x", "L2r", "L5"]
EK14 = EK[EK.k == 14]
for i, L in enumerate(order):
    v = 100 * (np.abs(np.exp(-EK14[EK14.level == L].ln_true.values) - 1) if L.endswith("x") else CS[CS.level == L].e0.abs().values)
    if len(v) > 2:
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="#ffffff" if L in ("L2x", "L4x", "L2r", "L5") else "#f4f4f4", ec=INK2, lw=0.6),
                   medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
    jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(v))
    ax.scatter(i + jit, v, s=9, color=LV[L][0], marker=LV[L][1], edgecolor="white", lw=0.3, zorder=3)
    ax.text(i, 95, f"n={len(v)}", ha="center", fontsize=6, color=INK2)
ax.axvline(3.5, color=INK2, lw=0.6, ls=":"); ax.axvline(5.5, color=INK2, lw=0.6, ls=":")
ax.text(1.5, 0.045, "open", ha="center", fontsize=6, color=INK2); ax.text(4.5, 0.045, "external (open)", ha="center", fontsize=6, color=INK2)
ax.text(6.5, 0.045, "restricted*", ha="center", fontsize=6, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.03, 150); ax.set_xticks(range(len(order)))
ax.set_xticklabels(["L1", "L2", "L3", "L4", "L2x", "L4x", "L2r*", "L5*"])
ax.set_ylabel("|zero-shot valid-period energy error| (%)"); grid(ax)
save(fig, "Fig2_zero_shot")

# Fig. 3 seasonal shape -----------------------------------------------------------------------
DT["month"] = DT.day.dt.month
fig, ax = plt.subplots(figsize=(W1, 2.6))
for L in ["L1", "L2", "L3", "L4", "L2r", "L5"]:
    rows = []
    for cid in CS[CS.level == L].case:
        g = DT[DT.case == cid]; tot = g.E.sum() / g.P.sum()
        m = g.groupby("month")[["E", "P"]].sum(); rows.append(m.E / m.P / tot)
    med = 100 * (pd.concat(rows, axis=1).median(axis=1) - 1)
    ax.plot(med.index, med.values, color=LV[L][0], marker=LV[L][1], ms=3.5, lw=1.2, ls="--" if L in ("L2r", "L5") else "-", label=LNAME[L])
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_xlabel("Month")
ax.set_ylabel("Monthly measured/predicted\nrelative to whole record (%)"); grid(ax)
ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, handlelength=2.4, columnspacing=1.0)
save(fig, "Fig3_seasonal_shape")

# Fig. 4 strategies vs k ----------------------------------------------------------------------
fig, axs = plt.subplots(2, 4, figsize=(W2, 4.3))
axs = axs.ravel()
for ax, L in zip(axs, ["L1", "L2", "L3", "L4", "L2x", "L4x", "L2r", "L5"]):
    t = TX[TX.level == L] if L.endswith("x") else T3[T3.level == L]
    for s, (c, mk, ls, lab) in SC.items():
        y = 100 * t[f"{s}_med"]
        if y.notna().any():
            ax.plot(t.k, y, color=c, marker=mk, ls=ls, ms=3.0, lw=1.0, label=lab)
    ax.set_xscale("log"); ax.set_xticks([3, 7, 14, 30, 60]); ax.set_xticklabels(["3", "7", "14", "30", "60"]); ax.minorticks_off()
    ax.set_title(LNAME[L], fontsize=6.2, color=INK); ax.set_ylim(bottom=0); grid(ax)
for i in (0, 4): axs[i].set_ylabel("Median |energy error| (%)")
for i in (4, 5, 6, 7): axs[i].set_xlabel("Window k (days)")
fig.tight_layout(w_pad=0.5, h_pad=0.8, rect=(0, 0.06, 1, 1))
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.6, handlelength=2.6, bbox_to_anchor=(0.5, -0.005))
save(fig, "Fig4_strategies")

# Fig. 5 decision map (open fit; restricted cases shown, not fitted) --------------------------
r50 = TB[(TB.k == 14) & (TB.subset == "open") & (TB.kind == "oracle")].iloc[0]
L14 = CK[(CK.k == 14) & (CK.level != "L1")].copy()
L14["win"] = L14.med_always < L14.med_never
fig, ax = plt.subplots(figsize=(W1, 3.6))
for L in ["L2", "L3", "L4", "L2r", "L5"]:
    d = L14[L14.level == L]
    ax.scatter(100 * np.sqrt(d.s2), 100 * d.abs_lnc, color=LV[L][0], marker=LV[L][1], s=14, edgecolor="white", lw=0.4, label=LNAME[L], zorder=3)
    hit = d[d.win]
    ax.scatter(100 * np.sqrt(hit.s2), 100 * hit.abs_lnc, facecolor="none", edgecolor=INK, s=34, lw=0.6, zorder=2)
xx = np.logspace(-0.5, 1.6, 50)
for r, ls, lab in ((r50.r50, ":", f"empirical 50 %, open data: {r50.r50:.2f}σ"), (0.6745, "-.", "Gaussian, median |log error|: 0.67σ"),
                   (1.0, "--", "Gaussian, mean (log error)²: 1σ"), (2.0, (0, (1, 3)), "2σ threshold heuristic")):
    ax.plot(xx, r * xx, color=INK2 if r == r50.r50 else INK, lw=0.8, ls=ls, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.4, 30); ax.set_ylim(0.03, 100)
ax.set_xlabel(r"Seasonal window SD of the source, $\sigma_{14}$ (%)"); ax.set_ylabel(r"True scale error $|\ln c|$ (%)"); grid(ax)
ax.scatter([], [], facecolor="none", edgecolor=INK, s=34, lw=0.6, label="ringed: recalibration better")
ax.legend(fontsize=5.4, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, columnspacing=0.8, handlelength=2.2)
save(fig, "Fig5_decision_map")

# Fig. 6 risk calibration over all k (case-balanced, same window table) ------------------------
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9), sharey=True)
core = RK[(RK.scenario == "core") & (RK["eval"] == "rest") & (RK.eps_pct == 5)]
ext = RX[(RX.scenario == "external_openprior") & (RX["eval"] == "rest") & (RX.eps_pct == 5)]
for ax, (var, ttl) in zip(axs, (("plain", "(a) Plain shrinkage, Eq. (9)"), ("cc_post", "(b) Check, posterior-consistent"), ("cc", "(c) Check, likelihood approx."))):
    for L in ["L2", "L3", "L4", "L2x", "L4x", "L2r", "L5"]:
        d = (ext if L.endswith("x") else core)
        d = d[(d.level == L) & (d.variant == var)].sort_values("k")
        x, y = np.clip(100 * d.pred, 0.1, None), np.clip(100 * d.obs, 0.1, None)
        ax.plot(x, y, color=LV[L][0], marker=LV[L][1], ms=3.6, lw=0.9, ls="--" if L.endswith("x") else (":" if L in ("L2r", "L5") else "-"),
                label=LNAME[L])
        if L in ("L4", "L5"):
            ax.annotate("3 d", (x.iloc[0], y.iloc[0]), textcoords="offset points", xytext=(4, -6), fontsize=5.5, color=INK2)
            ax.annotate("60 d", (x.iloc[-1], y.iloc[-1]), textcoords="offset points", xytext=(-6, 4), fontsize=5.5, color=INK2, ha="right")
    ax.plot([0.1, 100], [0.1, 100], color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 100); ax.set_ylim(0.1, 100)
    ax.set_title(ttl, fontsize=7, color=INK, loc="left"); grid(ax)
    ax.set_xlabel("Predicted Pr(|e| > 5 %) (%)")
axs[0].set_ylabel("Observed share of windows with |e| > 5 % (%)")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.0, handlelength=2.4, bbox_to_anchor=(0.5, -0.01))
save(fig, "Fig7_risk_calibration")

# Fig. 7 thermal accounting (L2 open only) ----------------------------------------------------
c = CS[CS.e_th.notna() & ~CS.level.isin(["L1", "L2r", "L5"])]
c = c[c.gamma_tgt < -1e-4]
fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.78, 2.5))
ax = axs[0]
for L in ["L2", "L3", "L4"]:
    d = c[c.level == L]
    ax.scatter(100 * d.e_th, 100 * d.e_th_hat, color=LV[L][0], marker=LV[L][1], s=12, edgecolor="white", lw=0.4, label=LNAME[L])
lim = 100 * np.nanmax(np.abs(c[["e_th", "e_th_hat"]].values)) * 1.1
ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, ls="--"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("Thermal-only energy error, model swap (%)"); ax.set_ylabel(r"$\gamma\,\Delta T_G$ (%)"); grid(ax); ax.legend(fontsize=5.6, loc="upper left")
ax = axs[1]
PRM = pd.read_csv(os.path.join(C.WORK, "params_full_record.csv"), index_col=0); PRM.index = PRM.index.astype(str)
order7 = ["L1", "L2", "L3", "L4", "L5"]
for i, L in enumerate(order7):
    d = CS[(CS.level == L) & CS.e_th.notna()]
    if not len(d): continue
    ax.bar(i - 0.18, 100 * d.e0.abs().median(), 0.34, color="#d9d9d9", edgecolor=INK2, lw=0.5, label="total |e0|" if i == 0 else None)
    if L == "L5":
        b = 100 * (d.src.astype(str).map(PRM.gamma) * d.dT_w).abs().median()
        ax.bar(i + 0.18, b, 0.34, color="white", edgecolor=LV[L][0], lw=0.8, hatch="....", label=r"L5*: $\gamma_{src}\,\Delta T_W$ estimate")
    else:
        d = d if L == "L1" else d[d.gamma_tgt < -1e-4]
        ax.bar(i + 0.18, 100 * d.e_th.abs().median(), 0.34, color=LV[L][0], edgecolor=INK2, lw=0.5, hatch="////",
               label="thermal-only |e_th|" if i == 0 else None)
ax.set_xticks(range(5)); ax.set_xticklabels(["L1", "L2", "L3", "L4", "L5*"]); ax.set_ylabel("Median |error| (%)"); grid(ax)
ax.legend(fontsize=6, loc="upper left")
fig.tight_layout()
save(fig, "Fig6_thermal_propagation")
print("R2 figures written")
