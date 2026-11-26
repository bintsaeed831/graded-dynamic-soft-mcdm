"""Redraw the three manuscript figures from the Colab results folder (results_D), in the same
style as the notebook's section 11 (matplotlib default colours, same panels and series), but sized
for the journal page (131 mm wide) so that all lettering is 7-9 pt after placement.

usage: python scripts/make_paper_figures.py [results folder] [output folder]
       (defaults: reference_results/ and paper_figures/)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RES = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "reference_results")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "paper_figures")
Path(OUT).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
MM = 1 / 25.4
W = 131 * MM                      # text width of the sn-jnl single-column layout
main = pd.read_csv(f"{RES}/main_per_seed.csv")
sens = pd.read_csv(f"{RES}/sensitivity_per_seed.csv")

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", metadata={"CreationDate": None}); fig.savefig(f"{OUT}/{name}.png", dpi=300); plt.close(fig)

# ---------- Fig 1 (notebook: fig_main_results) ----------
order = ["Snapshot", "STA", "DSS-decay", "DSS-decay-entropy", "No-PE"]
ticks = ["Snapshot", "STA", "DSS-decay", "DSS-entropy", "No-PE"]
fig, axes = plt.subplots(2, 3, figsize=(W, 112 * MM), sharex=True)
cols = [("RS", "Ranking stability RS (%)"), ("tau_cur", r"Kendall $\tau$, current need"),
        ("tau_sus", r"Kendall $\tau$, sustained need")]
for r, rule in enumerate(("TTPA", "MTTE")):
    for c, (mtr, lab) in enumerate(cols):
        ax = axes[r, c]; x = np.arange(len(order)); w = 0.38
        for k, mem in enumerate(("crisp", "graded")):
            g = main[(main.rule == rule) & (main.membership == mem)].groupby("method")[mtr]
            ax.bar(x + (k - .5) * w, [g.mean()[o] for o in order], w, yerr=[g.std()[o] for o in order],
                   capsize=1.5, error_kw=dict(elinewidth=0.6, capthick=0.6), label=mem,
                   edgecolor="black", linewidth=0.4)
        if r == 0: ax.set_title(lab, fontsize=7.5, pad=4)
        if c == 0: ax.set_ylabel(rule, fontsize=9, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=.4); ax.set_axisbelow(True)
        ax.set_xticks(x, ticks, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 108) if mtr == "RS" else ax.set_ylim(0, 0.85)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.8, w_pad=0.6); save(fig, "Fig1")

# ---------- Fig 2 (notebook: fig_certificate_coverage) ----------
fig, ax = plt.subplots(figsize=(W, 68 * MM))
g = (main[main.method.isin(["Snapshot", "STA", "DSS-decay", "No-PE"])]
     .groupby(["rule", "membership", "method"]).certified_pct.mean().unstack())
g.plot.bar(ax=ax, edgecolor="black", linewidth=0.4, width=0.75)
ax.set_xticklabels([f"{a}, {b}" for a, b in g.index], rotation=0)
ax.set_ylabel("Pairs certified (%)"); ax.set_xlabel(""); ax.set_ylim(0, 70)
ax.grid(axis="y", ls="--", alpha=.4); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(); save(fig, "Fig2")

# ---------- Fig 3 (notebook: fig_sensitivity) ----------
fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM), sharey=True)
for ax, (d, key, lab) in zip(axes, [(sens[sens.rho.notna()], "rho", r"Decay parameter $\rho$"),
                                    (sens[sens.rho.isna()], "h_grid", "Membership half-width $h$")]):
    gg = d.groupby(key)
    kw = dict(capsize=2, ms=3.5, lw=1, elinewidth=0.6, capthick=0.6)
    ax.errorbar(gg.RS.mean().index, gg.RS.mean() / 100, yerr=gg.RS.std() / 100, marker="o", label="RS / 100", **kw)
    ax.errorbar(gg.tau_cur.mean().index, gg.tau_cur.mean(), yerr=gg.tau_cur.std(), marker="^", label=r"$\tau$ current", **kw)
    ax.errorbar(gg.tau_sus.mean().index, gg.tau_sus.mean(), yerr=gg.tau_sus.std(), marker="s", label=r"$\tau$ sustained", **kw)
    ax.set_xlabel(lab); ax.grid(ls="--", alpha=.4)
axes[0].set_ylim(0.25, 1.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "Fig3")
print("figures written")
