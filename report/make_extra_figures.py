"""Draw the report figures at print size (column width, fonts >= 7.5 pt, no in-image titles).

effect_vs_calls: per-rule effect vs. calls saved (Figure 1; replaces the analysis default).
effect_by_model: per-rule effect by model (Figure 4; replaces the analysis default).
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

FS = 7.5  # smallest font size used anywhere (pt)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})

# ---------- Figure A: per-query heatmap ----------
rules = ["split", "fuse", "batching", "filtermap", "reorder", "pushdown"]
rlab = ["Split", "Fuse", "Batching", "Filter–map", "Reorder*", "Pushdown*"]
order = (["bio_01", "bio_02", "bio_03", "bio_04", "bio_05", "bio_06", "bio_map_nausea"],
         ["bio_07", "bio_08"],
         ["movie_batch_negative", "movie_batch_positive", "movie_map_positive",
          "movie_push_negative", "movie_push_positive"],
         ["movie_01", "movie_02", "movie_03", "movie_04", "movie_05", "movie_06"])
groups = ["BioDEX\ncrisp", "BioDEX\nsubj.", "Movie\ncrisp", "Movie\nsubj."]
qs = [q for g in order for q in g]
piv = (c.groupby(["query_id", "rule"]).rewrite_effect.mean() * 100).unstack().reindex(index=qs, columns=rules)

fig, ax = plt.subplots(figsize=(3.4, 5.0))
m = np.ma.masked_invalid(piv.values)
cmap = plt.get_cmap("Reds").copy()
cmap.set_bad("#f2f2f2")
im = ax.imshow(m, cmap=cmap, vmin=0, vmax=45, aspect="auto")
for i in range(len(qs)):
    for j in range(len(rules)):
        v = piv.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}" if v else "0", ha="center", va="center", fontsize=FS,
                    color="white" if v > 25 else "black")
ax.set_xticks(range(len(rules)), rlab, fontsize=FS, rotation=40, ha="left", rotation_mode="anchor")
ax.xaxis.tick_top()
ax.set_yticks(range(len(qs)), [q.replace("movie_", "mv_").replace("_negative", "_neg").replace("_positive", "_pos") for q in qs], fontsize=FS)
pos = 0
for g, lab in zip(order, groups):
    if pos:
        ax.axhline(pos - 0.5, color="black", lw=0.8)
    ax.text(len(rules) - 0.4, pos + len(g) / 2 - 0.5, lab, rotation=0, va="center", ha="left", fontsize=FS)
    pos += len(g)
ax.axvline(3.5, color="black", lw=0.8, ls="--")
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
cb.set_label("Noise-adjusted effect (pp), mean of both models\n* = control", fontsize=FS)
cb.ax.tick_params(labelsize=FS)
fig.tight_layout()
fig.savefig(OUT + "effect_by_query.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "effect_by_query.pdf", bbox_inches="tight")

# ---------- Figure B: S4 vs S5 ----------
rr = ["batching", "filtermap", "fuse", "split", "reorder", "pushdown"]
rl = ["Batch-\ning", "Filter–\nmap", "Fuse", "Split", "Re-\norder\n(ctrl.)", "Push-\ndown\n(ctrl.)"]
def get(df):
    d = df[df.breakdown.eq("rule")].set_index("rule").reindex(rr)
    return d.rewrite_effect * 100, d.rewrite_effect_ci_low * 100, d.rewrite_effect_ci_high * 100
fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(len(rr))
for off, df, lab, col in ((-0.18, s4, "S4 (40 rows, midterm)", "#9ecae1"), (0.18, s5, "S5 (100 rows, final)", "#08519c")):
    e, lo, hi = get(df)
    ax.bar(x + off, e, 0.36, color=col, label=lab, yerr=[e - lo, hi - e], capsize=2, error_kw={"lw": 0.7})
ax.set_xticks(x, rl, fontsize=FS)
for xi in (4, 5): ax.text(xi, 0.3, "0 / 0", ha="center", fontsize=FS)
ax.set_ylabel("Noise-adjusted effect (pp)")
ax.axvline(3.5, color="gray", lw=0.6, ls="--")
ax.legend(fontsize=FS, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "s4_vs_s5.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "s4_vs_s5.pdf", bbox_inches="tight")

# ---------- Figure C: effect vs. calls saved (Figure 1) ----------
NAMES = {"batching": "Batching", "filtermap": "Filter–map", "fuse": "Fuse", "split": "Split",
         "reorder": "Reorder", "pushdown": "Pushdown"}
COLORS = {"batching": "#08519c", "filtermap": "#3182bd", "fuse": "#e6550d", "split": "#a63603",
          "reorder": "#636363", "pushdown": "#969696"}
r5 = s5[s5.breakdown.eq("rule")].set_index("rule").reindex(rr)
fig, ax = plt.subplots(figsize=(3.3, 2.4))
offsets = {"batching": (-6, 6, "right"), "filtermap": (5, 4, "left"), "fuse": (5, -10, "left"),
           "split": (5, 4, "left"), "reorder": (3, 6, "left"), "pushdown": (0, -12, "center")}
for rule, row in r5.iterrows():
    e, lo, hi = row.rewrite_effect * 100, row.rewrite_effect_ci_low * 100, row.rewrite_effect_ci_high * 100
    ax.errorbar(row.calls_saved, e, yerr=[[e - lo], [hi - e]], fmt="o", ms=4, capsize=2.5, lw=0.9, color=COLORS[rule])
    dx, dy, ha = offsets[rule]
    ax.annotate(NAMES[rule], (row.calls_saved, e), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=FS)
ax.axhline(0, color="grey", lw=0.6)
ax.axvline(0, color="grey", lw=0.6)
ax.set_xlim(-30, 100)
ax.set_ylim(-2.5, 19)
ax.set_xlabel("LLM calls saved per run")
ax.set_ylabel("Noise-adjusted effect (pp)")
ax.tick_params(labelsize=FS)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "effect_vs_calls.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "effect_vs_calls.pdf", bbox_inches="tight")

# ---------- Figure D: effect by model (Figure 4) ----------
MODELS = [("ollama_chat/llama3.2:3b", "Llama-3.2-3B", "#e6550d"), ("ollama_chat/qwen2.5:7b", "Qwen2.5-7B", "#08519c")]
bm = s5[s5.breakdown.eq("rule+model")]
fig, ax = plt.subplots(figsize=(3.3, 2.2))
x = np.arange(len(rr))
for i, (mid, mlab, col) in enumerate(MODELS):
    part = bm[bm.model.eq(mid)].set_index("rule").reindex(rr)
    e = part.rewrite_effect.to_numpy() * 100
    lo, hi = part.rewrite_effect_ci_low.to_numpy() * 100, part.rewrite_effect_ci_high.to_numpy() * 100
    ax.errorbar(x + (i - 0.5) * 0.28, e, yerr=[np.maximum(0, e - lo), np.maximum(0, hi - e)],
                fmt="o", ms=3.5, capsize=2, lw=0.9, color=col, label=mlab)
ax.set_xticks(x, rl, fontsize=FS)
ax.axhline(0, color="grey", lw=0.6)
ax.axvline(3.5, color="gray", lw=0.6, ls="--")
ax.set_ylabel("Noise-adjusted effect (pp)")
ax.tick_params(labelsize=FS)
ax.legend(fontsize=FS, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "effect_by_model.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + "effect_by_model.pdf", bbox_inches="tight")

print(piv.round(1).to_string())

