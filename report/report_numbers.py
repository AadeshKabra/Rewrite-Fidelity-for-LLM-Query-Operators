"""Recompute the report numbers that the built-in `analyse` step does not produce.

Reads only committed files of the final run (outputs/rows100-rep3-fidelity-v3):
comparisons.csv, runs.csv, decisions.csv and data/*.gold.csv / data/*.rows.json.
No model or GPU is needed.

Run from the repository root:  python report/report_numbers.py

Prints, in report order:
  1. Token savings by rule (Table 4 "Tokens", and the input/output split in Section 5.2)
  2. Query-level bootstrap intervals (Table 4 "Query CI")
  3. Rows kept by the original plans (BioDEX floor effect, Section 5.4)
  4. Result sets and Jaccard overlap (Table 5, Section 5.3)
  5. Effect of a row's position in a batch (Section 5.2)
  6. Answer style of split vs. fused prompts (Section 5.2)
  7. Changed answers against movie sentiment labels (Section 5.5)
  8. Laptop concurrency check (Section 5.8, Limitations)
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "outputs" / "rows100-rep3-fidelity-v3"

comp = pd.read_csv(RUN / "comparisons.csv")
runs = pd.read_csv(RUN / "runs.csv")
dec = pd.read_csv(RUN / "decisions.csv", dtype={"row_id": str}, keep_default_na=False)
dec["decision"] = dec.decision.astype(str).str.lower().eq("true")
RULES = ["batching", "filtermap", "fuse", "split", "reorder", "pushdown"]
short = lambda m: "Llama" if "llama3" in m else "Qwen"


def header(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


# Majority decision of each (query, plan, model, row) over its 3 repeats.
major = (dec.groupby(["query_id", "plan_id", "model", "row_id"]).decision.mean() > .5).rename("keep").reset_index()
keep = {k: set(g.row_id[g.keep]) for k, g in major.groupby(["query_id", "plan_id", "model"])}
rows_of = {k: set(g.row_id) for k, g in major.groupby(["query_id", "plan_id", "model"])}

# ---------------------------------------------------------------- 1. tokens
header("1. Token savings by rule (summed over all runs of the rule's plan pairs)")
tok = runs.groupby(["query_id", "plan_id", "model"])[["input_tokens", "output_tokens"]].sum()
out = []
for rule in RULES:
    o_in = o_out = r_in = r_out = 0
    for _, c in comp[comp.rule == rule].iterrows():
        o = tok.loc[(c.query_id, c.original_plan, c.model)]
        r = tok.loc[(c.query_id, c.rewrite_plan, c.model)]
        o_in += o.input_tokens; o_out += o.output_tokens; r_in += r.input_tokens; r_out += r.output_tokens
    out.append({"rule": rule,
                "total_saved_%": 100 * (1 - (r_in + r_out) / (o_in + o_out)),
                "input_saved_%": 100 * (1 - r_in / o_in),
                "output_saved_%": 100 * (1 - r_out / o_out)})
print(pd.DataFrame(out).round(1).to_string(index=False))

# ---------------------------------------------------------------- 2. query CI
header("2. Query-level 95% bootstrap intervals of the rule effect (pp), 10,000 resamples")
rng = np.random.default_rng(724)
out = []
for rule in RULES:
    sub = comp[comp.rule == rule]
    qs = sub.query_id.unique()
    per_q = [sub[sub.query_id == q].rewrite_effect.to_numpy() for q in qs]
    if len(qs) < 3:
        out.append({"rule": rule, "n_queries": len(qs), "query_ci": "not given (two queries)"})
        continue
    means = []
    for _ in range(10000):
        pick = rng.integers(0, len(qs), len(qs))
        means.append(np.concatenate([per_q[i] for i in pick]).mean())
    lo, hi = np.quantile(means, [.025, .975]) * 100
    out.append({"rule": rule, "n_queries": len(qs), "query_ci": f"[{lo:.1f}, {hi:.1f}]"})
print(pd.DataFrame(out).to_string(index=False))

# ---------------------------------------------------------------- 3. floor
header("3. Rows kept by each query's original plan, by majority, out of all (row, model) decisions")
out = []
for q in comp.query_id.unique():
    base = comp[comp.query_id == q].original_plan.iloc[0]
    base = "original" if "original" in comp[comp.query_id == q].original_plan.values else base
    k = sum(len(keep.get((q, base, m), ())) for m in comp.model.unique())
    n = sum(len(rows_of.get((q, base, m), ())) for m in comp.model.unique())
    out.append({"query": q, "plan": base, "kept": k, "of": n, "kept_%": round(100 * k / n, 1)})
print(pd.DataFrame(out).to_string(index=False))

# ---------------------------------------------------------------- 4. result sets
header("4. Result sets (Table 5): mean rows kept, original -> rewrite, and Jaccard overlap")
recs = []
for _, c in comp.iterrows():
    ko = keep.get((c.query_id, c.original_plan, c.model), set())
    kr = keep.get((c.query_id, c.rewrite_plan, c.model), set())
    union = ko | kr
    recs.append({"rule": c.rule, "data": "BioDEX" if c.dataset == "biodex" else "Movie", "query": c.query_id,
                 "model": short(c.model), "kept_O": len(ko), "kept_R": len(kr),
                 "jaccard": len(ko & kr) / len(union) if union else np.nan})
rs = pd.DataFrame(recs)
tab = rs.groupby(["rule", "data"]).agg(kept_O=("kept_O", "mean"), kept_R=("kept_R", "mean"),
                                       overlap=("jaccard", "mean"), n_nonempty=("jaccard", "count"),
                                       n=("jaccard", "size")).round(2)
print(tab.to_string())
print("\nMovie split, per comparison (Llama split returned no rows on 4 of 6):")
print(rs[(rs.rule == "split") & (rs.data == "Movie")][["query", "model", "kept_O", "kept_R", "jaccard"]]
      .round(2).to_string(index=False))

# ---------------------------------------------------------------- 5. position
header("5. Batching on movie reviews: changed (row, model) decisions by position in the batch")
order = {}
for ds in ("movie",):
    data = json.loads((RUN / "data" / f"{ds}.rows.json").read_text(encoding="utf-8"))["data"]
    ids = [str(r["row_id"]) if isinstance(r, dict) else str(r[0]) for r in data][:100]
    order.update({rid: i % 10 + 1 for i, rid in enumerate(ids)})
pos = []
for _, c in comp[(comp.rule == "batching") & (comp.dataset == "movie")].iterrows():
    ko = keep[(c.query_id, c.original_plan, c.model)]
    kr = keep[(c.query_id, c.rewrite_plan, c.model)]
    for rid in rows_of[(c.query_id, c.original_plan, c.model)]:
        pos.append({"model": short(c.model), "position": order[rid], "changed": (rid in ko) != (rid in kr)})
pos = pd.DataFrame(pos)
t = pos.pivot_table(index="position", columns="model", values="changed", aggfunc="mean")
t["Both"] = pos.groupby("position").changed.mean()
print((100 * t).round(0).to_string())

# ---------------------------------------------------------------- 6. answer style
header("6. Answer style on conjunctions: share of filter responses with text after the Answer line")
def responses(plan):
    sub = dec[dec.plan_id == plan]
    sub = sub[sub.query_id.str.match(r"(bio|movie)_0\d")]
    out = []
    for m, raw in zip(sub.model, sub.raw_response):
        for item in json.loads(raw):
            out.append({"model": short(m), "text": item["response"]})
    return pd.DataFrame(out)
just = lambda s: bool(re.sub(r"^\s*Answer:\s*(True|False)\.?", "", s.strip(), flags=re.I).strip())
rec = []
for plan in ("split", "fuse"):
    r = responses(plan)
    r["justified"] = r.text.map(just)
    for m, g in r.groupby("model"):
        rec.append({"plan": plan, "model": m, "justified_%": round(100 * g.justified.mean())})
    raw = dec[(dec.plan_id == plan) & dec.query_id.str.match(r"(bio|movie)_0\d")].raw_response
    print(f"{plan}: logged response record per row = {raw.str.len().mean():.0f} chars "
          f"(model text only: {raw.map(lambda s: sum(len(i['response']) for i in json.loads(s))).mean():.0f})")
print(pd.DataFrame(rec).to_string(index=False))

# ---------------------------------------------------------------- 7. gold check
header("7. Changed movie decisions checked against SemBench sentiment labels")
gold = pd.read_csv(RUN / "data" / "movie.gold.csv", dtype={"row_id": str})
gold = gold[gold.condition_id == "__query__"].dropna(subset=["gold"])
gold["gold"] = gold.gold.astype(str).str.lower().isin(["true", "1", "1.0"])
gq = {(q, r): g for q, r, g in zip(gold.query_id, gold.row_id, gold.gold)}
for rule in ("batching", "filtermap"):
    total = labeled = right_o = right_r = 0
    for _, c in comp[(comp.rule == rule) & (comp.dataset == "movie")].iterrows():
        ko = keep[(c.query_id, c.original_plan, c.model)]
        kr = keep[(c.query_id, c.rewrite_plan, c.model)]
        for rid in ko ^ kr:
            total += 1
            if (c.query_id, rid) in gq:
                labeled += 1
                right_o += (rid in ko) == gq[(c.query_id, rid)]
                right_r += (rid in kr) == gq[(c.query_id, rid)]
    print(f"{rule:10s} changed={total} labeled={labeled} original_right={right_o} rewrite_right={right_r}")

# ---------------------------------------------------------------- 8. concurrency check
header("8. Laptop concurrency check (Limitations): Llama-3.2-3B, serial vs. two concurrent processes")
import itertools
def load_runs(dirs):
    parts = []
    for k, d in enumerate(dirs):
        x = pd.read_csv(ROOT / "outputs" / d / "decisions.csv", dtype={"row_id": str}, keep_default_na=False)
        x["decision"] = x.decision.astype(str).str.lower().eq("true")
        x["run"] = x.run_idx + 3 * k
        parts.append(x)
    return pd.concat(parts)
def self_dis(m):
    return np.mean([(m[a] != m[b]).astype(float) for a, b in itertools.combinations(m.columns, 2)], axis=0)
for name, dirs in [("serial", ["laptop-serial"]), ("concurrent", ["laptop-concurrent-A", "laptop-concurrent-B"])]:
    df = load_runs(dirs)
    for q, o, r in [("movie_push_negative", "pushdown_orig", "pushdown"), ("movie_batch_negative", "original", "batch10")]:
        a = df[(df.query_id == q) & (df.plan_id == o)].pivot(index="row_id", columns="run", values="decision")
        b = df[(df.query_id == q) & (df.plan_id == r)].pivot(index="row_id", columns="run", values="decision").loc[a.index]
        cross = np.mean([(a[i] != b[j]).astype(float) for i in a for j in b], axis=0)
        effect = (cross - (self_dis(a) + self_dis(b)) / 2).mean() * 100
        flips = int((a.nunique(axis=1) > 1).sum()), int((b.nunique(axis=1) > 1).sum())
        print(f"{name:10s} {q:22s} effect={effect:5.2f} pp  rows not unanimous across repeats (O, R)={flips}")
