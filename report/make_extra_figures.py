"""Draw the two report figures that the analysis does not produce itself.

effect_by_query: per-query rewrite effect (final run S5, mean of both models).
s4_vs_s5: per-rule effect in the preliminary run (S4) vs. the final run (S5).

Run from the repository root:  python report/make_extra_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
S5_DIR = ROOT / "outputs" / "rows100-rep3-fidelity-v3"
S4_DIR = ROOT / "outputs" / "prelim-20q-40r"
OUT = str(ROOT / "report" / "figures") + "/"
c = pd.read_csv(S5_DIR / "comparisons.csv")
s5 = pd.read_csv(S5_DIR / "summary.csv")
s4 = pd.read_csv(S4_DIR / "summary.csv")

plt.rcParams.update({"font.size": 8, "font.family": "serif"})

# ---------- Figure A: per-query heatmap ----------
rules = ["split", "fuse", "batching", "filtermap", "reorder", "pushdown"]
rlab = ["Split", "Fuse", "Batch-\ning", "Filter–\nmap", "Re-\norder*", "Push-\ndown*"]
order = (["bio_01", "bio_02", "bio_03", "bio_04", "bio_05", "bio_06", "bio_map_nausea"],
         ["bio_07", "bio_08"],
         ["movie_batch_negative", "movie_batch_positive", "movie_map_positive",
          "movie_push_negative", "movie_push_positive"],
         ["movie_01", "movie_02", "movie_03", "movie_04", "movie_05", "movie_06"])
groups = ["BioDEX\ncrisp", "BioDEX\nsubj.", "Movie\ncrisp", "Movie\nsubj."]
qs = [q for g in order for q in g]
piv = (c.groupby(["query_id", "rule"]).rewrite_effect.mean() * 100).unstack().reindex(index=qs, columns=rules)

fig, ax = plt.subplots(figsize=(3.4, 4.6))
m = np.ma.masked_invalid(piv.values)
cmap = plt.get_cmap("Reds").copy()
cmap.set_bad("#f2f2f2")
im = ax.imshow(m, cmap=cmap, vmin=0, vmax=45, aspect="auto")
for i in range(len(qs)):
    for j in range(len(rules)):
        v = piv.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}" if v else "0", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 25 else "black")
ax.set_xticks(range(len(rules)), rlab, fontsize=6.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(qs)), [q.replace("movie_", "mv_").replace("_negative", "_neg").replace("_positive", "_pos") for q in qs], fontsize=6.5)
pos = 0
for g, lab in zip(order, groups):
    if pos:
        ax.axhline(pos - 0.5, color="black", lw=0.8)
    ax.text(len(rules) - 0.4, pos + len(g) / 2 - 0.5, lab, rotation=0, va="center", ha="left", fontsize=6.5)
    pos += len(g)
ax.axvline(3.5, color="black", lw=0.8, ls="--")
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
cb.set_label("Noise-adjusted effect (pp), mean of both models.  * = control", fontsize=6.5)
cb.ax.tick_params(labelsize=6.5)
fig.tight_layout()
fig.savefig(OUT + "effect_by_query.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "effect_by_query.pdf", bbox_inches="tight")

# ---------- Figure B: S4 vs S5 ----------
rr = ["batching", "filtermap", "fuse", "split", "reorder", "pushdown"]
rl = ["Batching", "Filter–\nmap", "Fuse", "Split", "Reorder\n(ctrl.)", "Pushdown\n(ctrl.)"]
def get(df):
    d = df[df.breakdown.eq("rule")].set_index("rule").reindex(rr)
    return d.rewrite_effect * 100, d.rewrite_effect_ci_low * 100, d.rewrite_effect_ci_high * 100
fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(len(rr))
for off, df, lab, col in ((-0.18, s4, "S4 (40 rows, midterm)", "#9ecae1"), (0.18, s5, "S5 (100 rows, final)", "#08519c")):
    e, lo, hi = get(df)
    ax.bar(x + off, e, 0.36, color=col, label=lab, yerr=[e - lo, hi - e], capsize=2, error_kw={"lw": 0.7})
ax.set_xticks(x, rl, fontsize=6.5)
for xi in (4, 5): ax.text(xi, 0.3, "0 / 0", ha="center", fontsize=6.5)
ax.set_ylabel("Noise-adjusted effect (pp)")
ax.axvline(3.5, color="gray", lw=0.6, ls="--")
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "s4_vs_s5.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "s4_vs_s5.pdf", bbox_inches="tight")
print(piv.round(1).to_string())

