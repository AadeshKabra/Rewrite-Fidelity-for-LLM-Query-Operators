"""Rebuild comparison tables, figures and qualitative examples from saved logs."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import Query
from .data import digest
from .experiment import atomic_json
from .metrics import compare, validate_logs


def analyse(directory, n_bootstrap=1000, seed=724):
    directory = Path(directory)
    decisions = pd.read_csv(directory / "decisions.csv", dtype={"row_id": str}, keep_default_na=False)
    runs = pd.read_csv(directory / "runs.csv")
    validate_logs(decisions, runs)
    config = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    frozen_queries = {item["query_id"]: Query(**item) for item in config["queries"]}
    selected = {q["query_id"] for q in config["queries"]}
    records, bootstrap_draws, borderline, missing = [], [], [], []
    for (qid, model), d in decisions.groupby(["query_id", "model"], sort=True):
        if qid not in selected or model not in config["models"]:
            raise ValueError("Logs contain a query outside the experiment")
        q = frozen_queries[qid]
        if set(d.row_id) != set(config["data"][q.dataset]["row_ids"]):
            raise ValueError("Logged rows differ from the experiment's frozen row universe")
        if not set(d.plan_id) <= set(q.plan_ids) or not set(d.run_idx) <= set(range(config["repeats"])):
            raise ValueError("Unplanned plan or run identity in logs")
        r = runs[runs.query_id.eq(qid) & runs.model.eq(model)]
        input_rows = pd.read_json(directory / "data" / f"{q.dataset}.rows.json", orient="table")
        text = input_rows.text
        reference_status = "benchmark_sentiment" if q.dataset != "biodex" else "abstract_reference_missing"
        if config.get("fidelity_only", False):
            gold, reference_status = None, "fidelity_only"
        elif q.condition_type == "subjective":
            gold, reference_status = None, "unlabeled_by_design"
        elif q.dataset == "biodex":
            from .labels import load_reference
            frame, status = load_reference(directory / "data", input_rows, q)
            reference_status = status["status"]
            if frame is None:
                gold = None
            else:
                gold = frame[frame.query_id.eq(qid) & frame.condition_id.eq("__query__")].set_index("row_id").gold
                if gold.reindex(input_rows.index).isna().any():
                    reference_status = "abstract_reference_has_unknowns"
        else:
            gold_frame = pd.read_csv(directory / "data" / f"{q.dataset}.gold.csv", dtype={"row_id": str})
            gold_frame = gold_frame[gold_frame.query_id.eq(qid) & gold_frame.condition_id.eq("__query__")]
            if gold_frame.row_id.duplicated().any():
                raise ValueError("Duplicate gold label IDs")
            gold = gold_frame.set_index("row_id").gold
        for rule, original, rewritten in q.comparisons:
            if not {original, rewritten} <= set(d.plan_id):
                missing.append({"query_id": qid, "model": model, "rule": rule,
                                "reason": "one or both plans have no successful complete runs; see failures.csv"})
                continue
            expected = set(range(config["repeats"]))
            if any(set(r[r.plan_id.eq(plan)].run_idx) != expected for plan in (original, rewritten)):
                missing.append({"query_id": qid, "model": model, "rule": rule,
                                "reason": "one or both plans have incomplete repeats; failed runs are never imputed"})
                continue
            # Shared row resamples across comparisons/models of a query preserve
            # within-query dependence during macro aggregation.
            query_seed = (seed + int(digest([qid, q.dataset])[:8], 16)) % (2**32)
            result, draws, examples = compare(d, r, original, rewritten, gold, n_bootstrap, query_seed)
            metadata = {"query_id": qid, "dataset": q.dataset, "condition_type": q.condition_type,
                        "model": model, "rule": rule, "original_plan": original, "rewrite_plan": rewritten,
                        "accuracy_reference": reference_status}
            records.append({**metadata, **result})
            bootstrap_draws.append(draws)
            for row in examples[examples.looser | examples.stricter].to_dict("records"):
                rid = row["row_id"]
                raw_o = d[d.row_id.eq(rid) & d.plan_id.eq(original)].sort_values("run_idx").raw_response.tolist()
                raw_r = d[d.row_id.eq(rid) & d.plan_id.eq(rewritten)].sort_values("run_idx").raw_response.tolist()
                borderline.append({**metadata, **row, "text": text.loc[rid],
                                   "original_raw": json.dumps(raw_o), "rewrite_raw": json.dumps(raw_r)})
    observed = set(zip(decisions.query_id, decisions.model))
    for query in config["queries"]:
        for model in config["models"]:
            if (query["query_id"], model) not in observed:
                for rule, _, _ in frozen_queries[query["query_id"]].comparisons:
                    missing.append({"query_id": query["query_id"], "model": model, "rule": rule,
                                    "reason": "no successful plan runs"})
    if not records:
        raise ValueError("No complete comparisons to analyse")
    detailed = pd.DataFrame(records)
    detailed.to_csv(directory / "comparisons.csv", index=False)
    groups = []
    for grouping in (("rule",), ("rule", "condition_type"), ("rule", "dataset"), ("rule", "model")):
        for key, part in detailed.groupby(list(grouping), sort=True):
            values = key if isinstance(key, tuple) else (key,)
            output = {"breakdown": "+".join(grouping), **dict(zip(grouping, values)),
                      "n_comparisons": len(part), "n_queries": part.query_id.nunique(),
                      "n_models": part.model.nunique(), "n_labeled": int(part.delta_f1.notna().sum())}
            for metric in ("calls_saved", "rewrite_effect", "looser", "stricter", "rows_changed", "delta_f1"):
                output[metric] = float(part[metric].mean()) if part[metric].notna().any() else None
            saved = float(part.calls_saved.sum())
            output["rows_changed_per_call_saved"] = float(part.rows_changed.sum()/saved) if saved > 0 else None
            if saved > 0:
                changed_draws = np.sum([bootstrap_draws[i]["looser"] + bootstrap_draws[i]["stricter"] for i in part.index], axis=0)
                low, high = np.quantile(changed_draws/saved, [.025, .975])
                output["rows_changed_per_call_saved_ci_low"], output["rows_changed_per_call_saved_ci_high"] = float(low), float(high)
            for metric in ("rewrite_effect", "delta_f1", "looser", "stricter"):
                arrays = [bootstrap_draws[i][metric] for i in part.index if metric in bootstrap_draws[i]]
                if arrays:
                    low, high = np.quantile(np.mean(arrays, axis=0), [.025, .975])
                    output[metric + "_ci_low"], output[metric + "_ci_high"] = float(low), float(high)
            groups.append(output)
    represented = {row["rule"] for row in groups if row["breakdown"] == "rule"}
    expected_rules = {rule for q in frozen_queries.values() for rule, _, _ in q.comparisons}
    for rule in sorted(expected_rules-represented):
        groups.append({"breakdown": "rule", "rule": rule, "n_comparisons": 0,
                       "n_queries": 0, "n_models": 0, "n_labeled": 0})
    aggregate = pd.DataFrame(groups)
    aggregate.to_csv(directory / "summary.csv", index=False)
    pd.DataFrame(borderline, columns=["query_id", "dataset", "condition_type", "model", "rule",
                 "original_plan", "rewrite_plan", "row_id", "original_majority", "rewrite_majority",
                 "looser", "stricter", "gold", "text", "original_raw", "rewrite_raw"]).to_csv(directory / "borderline.csv", index=False)
    failures = [{"artifact": "errors/"+p.name, **json.loads(p.read_text(encoding="utf-8"))}
                for p in sorted((directory / "errors").glob("*.json"))]
    quality = []
    for item in failures:
        responses = [r["response"] for r in item.get("requests", []) if isinstance(r.get("response"), dict)]
        quality.append({**{k: item[k] for k in ("query_id", "plan_id", "model", "run_idx", "error", "artifact")},
                        "submitted_requests": len(item.get("requests", [])),
                        "observed_input_tokens": sum(r.get("prompt_eval_count", 0) for r in responses),
                        "observed_output_tokens": sum(r.get("eval_count", 0) for r in responses)})
    pd.DataFrame(quality, columns=["query_id", "plan_id", "model", "run_idx", "error", "artifact", "submitted_requests",
                                 "observed_input_tokens", "observed_output_tokens"]).to_csv(directory / "failures.csv", index=False)
    coverage = []
    for q in frozen_queries.values():
        for model in config["models"]:
            for plan_id in q.plan_ids:
                complete_runs = len(runs[runs.query_id.eq(q.query_id) & runs.model.eq(model) & runs.plan_id.eq(plan_id)])
                failed_attempts = sum(item["query_id"] == q.query_id and item["model"] == model and item["plan_id"] == plan_id for item in quality)
                coverage.append({"query_id": q.query_id, "model": model, "plan_id": plan_id,
                                 "planned_runs": config["repeats"], "complete_runs": complete_runs,
                                 "missing_runs": config["repeats"]-complete_runs, "failed_attempts": failed_attempts})
    pd.DataFrame(coverage).to_csv(directory / "coverage.csv", index=False)
    artifacts = [json.loads(p.read_text(encoding="utf-8")) for p in (directory / "artifacts").glob("*.json")]
    costs = []
    for unit in coverage:
        identity = {key: unit[key] for key in ("query_id", "model", "plan_id")}
        matches = lambda item: all(item[key] == value for key, value in identity.items())
        successful = runs[runs.query_id.eq(unit["query_id"]) & runs.model.eq(unit["model"]) & runs.plan_id.eq(unit["plan_id"])]
        failed = [item for item in quality if matches(item)]
        traces = [r for item in artifacts if matches(item["run"]) for r in item["requests"]]
        traces += [r for item in failures if matches(item) for r in item.get("requests", [])]
        failed_calls = sum(item["submitted_requests"] for item in failed)
        costs.append({**identity, "successful_run_calls": int(successful.n_llm_calls.sum()),
                      "failed_attempt_calls_observed": failed_calls,
                      "total_calls_observed": int(successful.n_llm_calls.sum())+failed_calls,
                      "total_input_tokens_observed": int(successful.input_tokens.sum())+sum(item["observed_input_tokens"] for item in failed),
                      "total_output_tokens_observed": int(successful.output_tokens.sum())+sum(item["observed_output_tokens"] for item in failed),
                      "transport_retry_requests": sum(r.get("transport_attempt", 0) > 0 for r in traces),
                      "requests_with_unknown_usage": sum("response" not in r for r in traces),
                      "failed_attempts_without_request_traces": sum(not item.get("requests") for item in failures if matches(item))})
    pd.DataFrame(costs).to_csv(directory / "costs.csv", index=False)
    atomic_json(directory / "analysis.json", {"n_bootstrap": n_bootstrap, "seed": seed,
                "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "metrics_source_sha256": hashlib.sha256(Path(__file__).with_name("metrics.py").read_bytes()).hexdigest(),
                "aggregation": "equal weight per query/model comparison within rule; paired row bootstrap within each query; no query resampling",
                "ratio": "sum of majority-changed rows / sum of mean calls saved; N/A if denominator <=0",
                "missing_comparisons": missing, "n_complete_comparisons": len(detailed),
                "biomedical_reference_policy": "human-approved abstract labels only; no report/lexical/AI fallback",
                "biomedical_accuracy_withheld_comparisons": int((detailed.dataset.eq("biodex") & detailed.delta_f1.isna()).sum()),
                "failed_attempts": len(failures), "failed_attempt_submitted_requests": sum(q["submitted_requests"] for q in quality)})
    make_figures(directory, detailed, aggregate)
    write_report(directory, detailed, aggregate, config, missing, borderline, n_bootstrap)
    return detailed, aggregate


def make_figures(directory, detailed, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = aggregate[aggregate.breakdown.eq("rule") & aggregate.n_comparisons.gt(0)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    labels = {}
    for _, row in summary.iterrows():
        effect = row.rewrite_effect
        ax.errorbar(row.calls_saved, effect*100,
                    yerr=[[max(0, effect-row.rewrite_effect_ci_low)*100],
                          [max(0, row.rewrite_effect_ci_high-effect)*100]], fmt="o", capsize=4)
        labels.setdefault((float(row.calls_saved), float(effect*100)), []).append(row.rule)
    zero_labels = 0
    for point, names in labels.items():
        dy = 6
        if abs(point[1]) < 1e-9:
            dy = -20 if zero_labels % 2 == 0 else 12
            zero_labels += 1
        ax.annotate(" / ".join(names), point, xytext=(6, dy), textcoords="offset points")
    ax.axhline(0, color="grey", linewidth=.8)
    ax.axvline(0, color="grey", linewidth=.8)
    ax.margins(x=.25, y=.15)
    ax.set(xlabel="Mean prompt calls saved per run", ylabel="Noise-adjusted disagreement (percentage points)",
           title="Rewrite effect and prompt-call savings (95% row-bootstrap CI)")
    fig.savefig(directory / "effect_vs_calls.png", dpi=180)
    fig.savefig(directory / "effect_vs_calls.svg")
    plt.close(fig)
    by_model = aggregate[aggregate.breakdown.eq("rule+model")]
    rules, models = sorted(by_model.rule.unique()), sorted(by_model.model.unique())
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i, model in enumerate(models):
        part = by_model[by_model.model.eq(model)].set_index("rule").reindex(rules)
        positions = np.arange(len(rules)) + (i-(len(models)-1)/2)*.15
        y = part.rewrite_effect.to_numpy()*100
        low, high = part.rewrite_effect_ci_low.to_numpy()*100, part.rewrite_effect_ci_high.to_numpy()*100
        ax.errorbar(positions, y, yerr=[np.maximum(0, y-low), np.maximum(0, high-y)], fmt="o", capsize=3, label=model)
    ax.axhline(0, color="grey", linewidth=.8)
    ax.set(xticks=np.arange(len(rules)), xticklabels=rules, ylabel="Noise-adjusted disagreement (percentage points)",
           title="Rewrite effects by model (95% row-bootstrap CI)")
    ax.legend(fontsize=8)
    fig.savefig(directory / "effect_by_model.png", dpi=180)
    fig.savefig(directory / "effect_by_model.svg")
    plt.close(fig)


def write_report(directory, detailed, aggregate, config, missing, borderline, n_bootstrap):
    summary = aggregate[aggregate.breakdown.eq("rule")]
    gate_path = directory / "controls.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"status": "not_tested"}
    completion = directory / "completion.json"
    complete = completion.exists() and json.loads(completion.read_text())["status"] == "complete" and not missing
    rows = sorted({len(info["row_ids"]) for info in config["data"].values()})
    lines = ["# Rewrite fidelity analysis", "",
             f"Status: {'completed pilot' if complete else 'partial experiment'}. Control gate: **{gate['status']}**.", "",
             f"{len(config['queries'])} queries; {len(config['models'])} model(s); {config['repeats']} repeats; "
             f"{', '.join(map(str, rows))} rows per dataset; temperature 0; {n_bootstrap:,} paired row-bootstrap resamples.", "",
             "Models: " + ", ".join(config["models"]) + ".", "",
             "| Rule | Valid comparisons | Calls saved/run | Rewrite effect (95% CI), pp | Looser / stricter rows | Delta F1 | Changed rows/call saved |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    medical = detailed[detailed.dataset.eq("biodex")]
    if config.get("fidelity_only", False):
        lines[8:8] = ["**Accuracy is intentionally omitted in fidelity-only mode.**", ""]
    elif len(medical) and medical.delta_f1.isna().all():
        lines[8:8] = ["**BioDEX accuracy is withheld: no complete, matching approved abstract-level reference is available.** "
                      "Report-coded reaction tags are not used as abstract gold. Movie sentiment accuracy remains available.", ""]
    def fmt(value):
        return "N/A" if value is None or pd.isna(value) else f"{value:.4f}"
    for _, r in summary.iterrows():
        planned = sum(r.rule in {rule for rule, _, _ in Query(**q).comparisons} for q in config["queries"])*len(config["models"])
        coverage = f"{int(r.n_comparisons)}/{planned}"
        if r.n_comparisons == 0:
            lines.append(f"| {r.rule} | {coverage} | N/A | N/A: no complete comparisons | N/A | N/A | N/A |")
            continue
        lines.append(f"| {r.rule} | {coverage} | {r.calls_saved:.2f} | {100*r.rewrite_effect:.2f} "
                     f"[{100*r.rewrite_effect_ci_low:.2f}, {100*r.rewrite_effect_ci_high:.2f}] | "
                     f"{r.looser:.2f} / {r.stricter:.2f} | {fmt(r.delta_f1)} | {fmt(r.rows_changed_per_call_saved)} |")
    lines.extend(["", "## Observed findings", ""])
    controls = detailed[detailed.rule.isin(["reorder", "pushdown"])]
    if len(controls):
        lines.append(f"- The maximum absolute control effect was {100*controls.rewrite_effect.abs().max():.2f} percentage points across {len(controls)} comparisons.")
    if detailed[["self_original", "self_rewrite"]].to_numpy().max() == 0:
        lines.append("- No within-plan inclusion-decision noise was observed in these repeats. Therefore the measured effects equal cross-plan disagreement here; raw rationale text can still vary.")
    indexed = summary.set_index("rule")
    if "split" in indexed.index and indexed.loc["split"].n_comparisons:
        s = indexed.loc["split"]
        lines.append(f"- Splitting changed an average {100*s.rewrite_effect:.2f} percentage points of decisions after noise correction. It used {-s.calls_saved:.2f} additional calls per run on average. Looser/stricter counts and F1 are in the table; fusion compares the inverse plan shapes and is not independent evidence.")
    if "filtermap" in indexed.index and indexed.loc["filtermap"].n_comparisons:
        f = indexed.loc["filtermap"]
        lines.append(f"- Valid filter/map fusion comparisons saved {f.calls_saved:.2f} calls per run on average, with a {100*f.rewrite_effect:.2f}-point effect. Coverage is {int(f.n_comparisons)} comparison(s); unavailable model results are not treated as zero effects.")
    if "batching" in indexed.index and indexed.loc["batching"].n_comparisons == 0:
        lines.append("- No batching comparison has all configured valid repeats. Batching's semantic rewrite effect and accuracy are unmeasurable under this output contract and token budget; the format failures are not evidence of a particular semantic effect.")
    lines.extend(["", "## Interpretation and limits", "",
                  "Biomedical F1 is disabled unless a separate, human-approved abstract-level reference is frozen "
                  "for these exact texts and query definitions. Original BioDEX report labels and lexical visibility "
                  "flags never serve as a fallback. Missing/unknown annotations are not negative labels. "
                  "See accuracy_reference in comparisons.csv; row disagreement and cost remain label-independent.", "",
                  "Effects are fractions of disagreements after subtracting within-plan noise; negative estimates are retained. "
                  "Direction counts use majority decisions and count looser and stricter changes separately.", "",
                  "Table values are macro means over query/model comparisons. Delta F1 averages only fully labeled queries with a trusted reference; "
                  "unlabeled conjunctions are excluded. Zero-division precision/recall/F1 is 0, and gold support is recorded "
                  "in comparisons.csv. Changed rows per saved call uses summed changed-row counts divided by summed mean "
                  "savings, and is N/A for zero or negative savings.", "",
                  "Confidence intervals resample row IDs within each query while keeping all repeats paired. "
                  "They condition on the selected queries, models and repeats; they do not estimate generalisation "
                  "to new queries, models or additional runs. Joined review/genre rows can share a review; the specified "
                  "row bootstrap treats those output rows as units and may understate uncertainty from that dependence.", "",
                  "Passing controls means no effect detected beyond the configured tolerance; it does not establish equivalence. "
                  "Zero measured noise is possible for deterministic local inference and is not by itself evidence of caching.", ""])
    if config.get("protocol", {}).get("version", 1) >= 2:
        lines.extend(["The output protocol uses schema-constrained batched/fused outputs, accepts one unambiguous JSON payload "
                      "with surrounding prose, and discards map values for rejected rows. Retained map values remain validated. "
                      "Malformed or incomplete decisions receive no validation retries. Submitted local transport retries "
                      f"are bounded at {config['transport_retries']} and included in run-level call costs. "
                      "costs.csv additionally includes failed-attempt overhead and flags unknown usage.", "",
                      "BioDEX sampling is gold-enriched for diagnostic class coverage. Its F1, call rates and effects "
                      "are conditional on this selected sample and are not population estimates. preflight.csv reports "
                      "class support; visibility-review.csv flags positive labels without lexical evidence. Lexical hits "
                      "do not certify visibility, negation or drug causality; that review remains explicit.", ""])
    if gate["status"] != "passed":
        lines.extend(["**The control gate has not passed. Experimental rewrite conclusions must not be trusted.**", ""])
    if len(config["models"]) < 2 or max(rows) < 200 or len(config["queries"]) < 20:
        lines.extend(["**This is an exploratory pilot, not the full handoff study.** The full study requires "
                      "approximately 20 queries, at least two models and larger frozen samples. Rare BioDEX labels "
                      "and a small sample sharply limit accuracy conclusions.", ""])
    unlabeled = detailed[detailed.gold_n.eq(0)]
    zero_positive = detailed[detailed.gold_n.gt(0) & detailed.gold_positives.eq(0)]
    lines.extend([f"Complete comparisons: {len(detailed)}. Comparisons without query-level gold: {len(unlabeled)}. "
                  f"Labeled comparisons with no positive gold rows: {len(zero_positive)}.", "",
                  "## Disagreement examples", ""])
    if not borderline:
        lines.append("No majority-vote disagreement rows were observed.")
    for row in borderline[:12]:
        direction = "looser" if row["looser"] else "stricter"
        text = row["text"].replace("\n", " ")[:650]
        lines.extend([f"- **{row['query_id']} / {row['rule']} / {row['model']} / {row['row_id']}** ({direction}): {text}"])
    lines.extend(["", "Full raw responses and all disagreement rows are in borderline.csv and artifacts/. "
                  "See summary.csv for condition-type, dataset and model breakdowns; comparisons.csv for "
                  "individual precision, recall, F1, noise floors and confidence intervals.", ""])
    if missing:
        lines.extend([f"**Missing planned comparisons: {len(missing)}.** See analysis.json. Aggregates include only "
                      "complete comparisons and can be biased toward plans/models that follow the output format.", ""])
    failure_summary = pd.read_csv(directory / "failures.csv")
    lines.extend([f"Failed execution attempts: {len(failure_summary)}. Costs in the main table cover successful complete "
                  "runs only; failed-attempt request counts and observed tokens are reported separately in failures.csv. "
                  "A transport failure may consume unobserved tokens. Raw failed outputs are retained in errors/.", "",
                  "coverage.csv lists expected and completed runs for every plan/model, separately from failed-attempt counts.", "",
                  "BioDEX gold is a union of expert-coded report reactions, which may include details absent from the title/abstract input.", ""])
    lines.extend(["Filter/map accuracy here scores row inclusion only. Extracted map values are retained but not quality-scored.", ""])
    if config.get("protocol", {}).get("version", 1) == 1:
        lines.extend(["Output validation is strict: batching/fused mapping must return a complete JSON response "
                  "(optionally enclosed by a complete code fence), with all IDs and required value types. "
                  "Prose outside that JSON is a format failure. Per-row LOTUS filters instead use their explicit "
                  "Answer: True/False field and may include a rationale. Raw failures permit a separately versioned "
                      "analysis with a different parsing policy; this report does not silently salvage or impute them.", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
