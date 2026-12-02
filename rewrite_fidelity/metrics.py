"""Noise-adjusted metrics and paired row bootstrap; no model calls."""
from itertools import combinations

import numpy as np
import pandas as pd


def bool_values(series):
    def convert(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str) and value.casefold() in ("true", "false"):
            return value.casefold() == "true"
        raise ValueError(f"Expected Boolean decision, got {value!r}")
    return series.map(convert)


def validate_logs(decisions, runs):
    keys = ["query_id", "plan_id", "model", "run_idx"]
    if not set(keys + ["row_id", "decision", "raw_response"]) <= set(decisions):
        raise ValueError("Missing decisions columns")
    if not set(keys + ["n_llm_calls", "input_tokens", "output_tokens", "wall_time_s"]) <= set(runs):
        raise ValueError("Missing runs columns")
    if decisions[keys + ["row_id"]].isna().any().any() or runs[keys].isna().any().any():
        raise ValueError("Null identity in logs")
    if decisions.duplicated(keys + ["row_id"]).any() or runs.duplicated(keys).any():
        raise ValueError("Duplicate decision or run identity")
    if set(map(tuple, decisions[keys].to_numpy())) != set(map(tuple, runs[keys].to_numpy())):
        raise ValueError("Decision/run identities do not match")
    bool_values(decisions.decision)
    for column in ("n_llm_calls", "input_tokens", "output_tokens", "wall_time_s"):
        values = pd.to_numeric(runs[column], errors="raise")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid run statistic: {column}")
        if column != "wall_time_s" and (values % 1 != 0).any():
            raise ValueError(f"Non-integer count: {column}")
    for frame in (decisions, runs):
        indices = pd.to_numeric(frame.run_idx, errors="raise")
        if (indices < 0).any() or (indices % 1 != 0).any():
            raise ValueError("run_idx must be a nonnegative integer")
    for _, group in decisions.groupby(["query_id", "model"]):
        universe = None
        for _, run in group.groupby(["plan_id", "run_idx"]):
            current = set(run.row_id)
            if universe is not None and current != universe:
                raise ValueError("All plans/reruns must have exactly the same row universe")
            universe = current


def vectors(decisions, plan_id):
    group = decisions[decisions.plan_id.eq(plan_id)].copy()
    group["decision"] = bool_values(group.decision)
    wide = group.pivot(index="run_idx", columns="row_id", values="decision").sort_index().sort_index(axis=1)
    if len(wide) < 2 or len(wide) % 2 == 0 or wide.isna().any().any():
        raise ValueError("Need complete logs and an odd number of repeats >=3; majority ties are not imputed")
    return wide


def row_components(original, rewritten):
    k = len(original)
    if original.shape != rewritten.shape or k < 2:
        raise ValueError("Plan matrices must have equal shape with at least two repeats")
    # Each entry remains associated with its row throughout bootstrap resampling.
    own_o = np.mean([original[i] != original[j] for i, j in combinations(range(k), 2)], axis=0)
    own_r = np.mean([rewritten[i] != rewritten[j] for i, j in combinations(range(k), 2)], axis=0)
    cross = np.mean([a != b for a in original for b in rewritten], axis=0)
    return own_o, own_r, cross


def accuracy(predicted, gold):
    tp = np.sum(predicted & gold)
    fp = np.sum(predicted & ~gold)
    fn = np.sum(~predicted & gold)
    # Explicit zero-division convention, with gold support reported separately.
    return {"precision": float(tp / (tp+fp)) if tp+fp else 0.0,
            "recall": float(tp / (tp+fn)) if tp+fn else 0.0,
            "f1": float(2*tp / (2*tp+fp+fn)) if 2*tp+fp+fn else 0.0}


def compare(decisions, runs, original, rewritten, gold=None, n_bootstrap=1000, seed=724):
    validate_logs(decisions, runs)
    if decisions[["query_id", "model"]].drop_duplicates().shape[0] != 1:
        raise ValueError("compare expects one query/model group")
    o, r = vectors(decisions, original), vectors(decisions, rewritten)
    if not o.index.equals(r.index) or not o.columns.equals(r.columns):
        raise ValueError("Compared plans require identical rerun IDs and row IDs")
    oa, ra = o.to_numpy(dtype=bool), r.to_numpy(dtype=bool)
    so, sr, cross = row_components(oa, ra)
    effect = cross - (so+sr)/2
    majority_o, majority_r = oa.mean(axis=0) > .5, ra.mean(axis=0) > .5
    loose, strict = ~majority_o & majority_r, majority_o & ~majority_r
    calls_o = float(runs[runs.plan_id.eq(original)].n_llm_calls.mean())
    calls_r = float(runs[runs.plan_id.eq(rewritten)].n_llm_calls.mean())
    saved = calls_o-calls_r
    result = {"n_rows": len(o.columns), "repeats": len(o), "self_original": float(so.mean()),
              "self_rewrite": float(sr.mean()), "cross": float(cross.mean()),
              "rewrite_effect": float(effect.mean()), "looser": int(loose.sum()), "stricter": int(strict.sum()),
              "rows_changed": int((loose | strict).sum()), "calls_original": calls_o, "calls_rewrite": calls_r,
              "calls_saved": saved, "rows_changed_per_call_saved": float((loose | strict).sum()/saved) if saved > 0 else None,
              "gold_n": 0, "gold_positives": None, "delta_f1": None}
    truth = None
    for plan in ("original", "rewrite"):
        result.update({f"{metric}_{plan}": None for metric in ("precision", "recall", "f1")})
    if gold is not None:
        aligned = gold.reindex(o.columns)
        # Absolute F1 is reported only for complete query-level labels.
        if aligned.notna().all():
            truth = bool_values(aligned).to_numpy(dtype=bool)
            result.update(gold_n=len(truth), gold_positives=int(truth.sum()))
            ao, ar = accuracy(majority_o, truth), accuracy(majority_r, truth)
            for name, values in (("original", ao), ("rewrite", ar)):
                result.update({f"{metric}_{name}": value for metric, value in values.items()})
            result["delta_f1"] = ar["f1"]-ao["f1"]
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(effect), size=(n_bootstrap, len(effect)))
    draws = {"rewrite_effect": effect[indices].mean(axis=1),
             "looser": loose[indices].sum(axis=1), "stricter": strict[indices].sum(axis=1)}
    if truth is not None:
        draws["delta_f1"] = np.array([accuracy(majority_r[ix], truth[ix])["f1"] - accuracy(majority_o[ix], truth[ix])["f1"] for ix in indices])
    for name, samples in draws.items():
        result[f"{name}_ci_low"], result[f"{name}_ci_high"] = map(float, np.quantile(samples, [.025, .975]))
    if saved > 0:
        ratios = (draws["looser"] + draws["stricter"])/saved
        result["rows_changed_per_call_saved_ci_low"], result["rows_changed_per_call_saved_ci_high"] = map(float, np.quantile(ratios, [.025, .975]))
    # Calls are run-level totals. Row resampling supplies no justified cost CI.
    # Ratio intervals condition on observed mean call savings; nonpositive
    # savings are explicitly N/A, rather than infinite or misleading ratios.
    return result, draws, pd.DataFrame({"row_id": o.columns, "original_majority": majority_o,
                                       "rewrite_majority": majority_r, "looser": loose, "stricter": strict,
                                       "gold": truth if truth is not None else [None]*len(o.columns)})
