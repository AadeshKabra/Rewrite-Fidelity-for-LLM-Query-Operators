"""Deterministic diagnostic sampling and pre-run label/evidence checks."""
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from .catalog import ROOT, queries
from .data import digest, load_subset, save_prepared
from .metrics import bool_values


def enriched_ids(rows, gold, size, min_positives=10, min_negatives=10, seed=724):
    if size < 1 or size > len(rows) or min_positives < 1 or min_negatives < 1:
        raise ValueError("Invalid sample size or support thresholds")
    ordered = sorted(rows.index, key=lambda rid: (digest([seed, rid]), rid))
    constraints, requested = {}, {}
    for qid, part in gold[gold.condition_id.eq("__query__")].groupby("query_id"):
        part = part.set_index("row_id").gold.reindex(rows.index)
        if part.isna().any():
            continue
        values = bool_values(part)
        for positive, target in ((True, min_positives), (False, min_negatives)):
            key = (qid, positive)
            constraints[key] = set(values.index[values.eq(positive)])
            requested[key] = target
    chosen = set()
    deficits = {key: min(requested[key], len(members)) for key, members in constraints.items()}
    while len(chosen) < size and any(deficits.values()):
        scores = {rid: sum(deficits[key] > 0 and rid in members for key, members in constraints.items())
                  for rid in ordered if rid not in chosen}
        rid = max(scores, key=scores.get)
        if not scores[rid]:
            break
        chosen.add(rid)
        for key, members in constraints.items():
            if rid in members:
                deficits[key] = max(0, deficits[key]-1)
    for rid in ordered:
        if len(chosen) == size:
            break
        chosen.add(rid)
    # Output order is the predeclared hash order, not positive-first order.
    selected = [rid for rid in ordered if rid in chosen]
    support = [{"query_id": key[0], "class": "positive" if key[1] else "negative",
                "requested": requested[key], "available": len(members),
                "selected": len(chosen & members), "sufficient": len(chosen & members) >= requested[key]}
               for key, members in constraints.items()]
    return selected, pd.DataFrame(support)


def prepare_study(biodex_dir, movie_dir, out_dir, size=200, min_positives=10, min_negatives=10, seed=724):
    biodex_dir, movie_dir, out_dir = Path(biodex_dir), Path(movie_dir), Path(out_dir)
    rows = load_subset(biodex_dir, "biodex")
    gold = pd.read_csv(biodex_dir / "biodex.gold.csv", dtype={"row_id": str})
    ids, support = enriched_ids(rows, gold, size, min_positives, min_negatives, seed)
    parent = json.loads((biodex_dir / "biodex.manifest.json").read_text(encoding="utf-8"))
    source = {"parent_manifest": parent, "sampling": "gold-enriched shared diagnostic sample; not population-representative",
              "min_positives": min_positives, "min_negatives": min_negatives, "seed": seed}
    save_prepared(out_dir, "biodex", rows.loc[ids], gold[gold.row_id.isin(ids)], seed, source)
    support.to_csv(out_dir / "sampling-support.csv", index=False)
    for dataset in ("movie", "movie_join"):
        frame = load_subset(movie_dir, dataset)
        # Movie metadata is not used to select sentiment labels.
        if dataset == "movie":
            selected = frame.iloc[:size]
        else:
            base = frame.base_id.drop_duplicates().iloc[:size]
            selected = frame[frame.base_id.isin(base)]
        if len(selected) < size:
            raise ValueError("Movie source has fewer rows than requested")
        labels = pd.read_csv(movie_dir / f"{dataset}.gold.csv", dtype={"row_id": str})
        provenance = json.loads((movie_dir / f"{dataset}.manifest.json").read_text(encoding="utf-8"))
        save_prepared(out_dir, dataset, selected, labels[labels.row_id.isin(selected.index)], seed,
                      {"parent_manifest": provenance, "sampling": "frozen source hash ordering; joined outputs preserve base groups"})
    return preflight(out_dir, min_positives=min_positives, min_negatives=min_negatives, out_dir=out_dir)


def preflight(data_dir, query_ids=None, frames=None, min_positives=10, min_negatives=10, out_dir=None):
    if min_positives < 1 or min_negatives < 1:
        raise ValueError("Support thresholds must be positive")
    data_dir = Path(data_dir)
    selected = [queries()[qid] for qid in query_ids] if query_ids is not None else list(queries().values())
    patterns = json.loads((ROOT / "config" / "evidence-patterns.json").read_text(encoding="utf-8"))
    datasets = frames or {dataset: load_subset(data_dir, dataset) for dataset in {q.dataset for q in selected}}
    gold_frames = {dataset: pd.read_csv(data_dir / f"{dataset}.gold.csv", dtype={"row_id": str}) for dataset in datasets}
    rows, evidence = [], {}
    for q in selected:
        frame = datasets[q.dataset]
        gold = gold_frames[q.dataset]
        truth = gold[gold.query_id.eq(q.query_id) & gold.condition_id.eq("__query__")].set_index("row_id").gold.reindex(frame.index)
        if truth.isna().all() and q.condition_type == "subjective":
            status, positives, negatives = "unlabeled_by_design", None, None
        elif truth.isna().any():
            status, positives, negatives = "missing_gold", None, None
        else:
            labels = bool_values(truth)
            positives, negatives = int(labels.sum()), int((~labels).sum())
            status = "sufficient_support" if positives >= min_positives and negatives >= min_negatives else "insufficient_support"
        row = {"query_id": q.query_id, "dataset": q.dataset, "n_rows": len(frame), "gold_positives": positives,
               "gold_negatives": negatives, "support_status": status, "positive_rows_with_condition_mentions": None}
        if q.dataset == "biodex":
            condition_gold = gold[gold.query_id.eq(q.query_id) & ~gold.condition_id.eq("__query__") & gold.row_id.isin(frame.index)]
            for item in condition_gold.itertuples():
                if pd.isna(item.gold) or not bool_values(pd.Series([item.gold])).iloc[0]:
                    continue
                key = (item.row_id, item.condition_id)
                matches = list(re.finditer(patterns.get(item.condition_id, r"(?!)"), frame.text.loc[item.row_id], re.I))
                entry = evidence.setdefault(key, {"row_id": item.row_id, "condition_id": item.condition_id,
                    "queries": [], "gold": True, "lexical_evidence": bool(matches),
                    "matched_text": " | ".join(sorted({m.group(0) for m in matches})),
                    "screen_flag": "mentions_found_not_proof_of_causality" if matches else "no_lexical_evidence_review_needed",
                    "review_status": "unreviewed", "human_visible": None, "review_notes": "", "text": frame.text.loc[item.row_id]})
                entry["queries"].append(q.query_id)
            if positives is not None:
                row["positive_rows_with_condition_mentions"] = sum(
                    all(evidence.get((rid, key), {}).get("lexical_evidence", False) for key in q.condition_keys)
                    for rid in truth.index[bool_values(truth)])
        rows.append(row)
    # Re-running an audit must preserve matching human annotations. Text and
    # condition identity must still match; lexical screening never fills these.
    review_files = [data_dir / "visibility-review.csv"]
    if out_dir is not None:
        review_files.append(Path(out_dir) / "visibility-review.csv")
    seen = set()
    for path in review_files:
        if path.resolve() in seen or not path.exists():
            continue
        seen.add(path.resolve())
        try:
            previous = pd.read_csv(path, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            continue
        for item in previous.to_dict("records"):
            entry = evidence.get((item.get("row_id"), item.get("condition_id")))
            if entry is None or item.get("text") != entry["text"] or item.get("gold", "").casefold() != "true":
                continue
            visible = item.get("human_visible", "").strip().casefold()
            entry["human_visible"] = {"true": True, "false": False}.get(visible)
            entry["review_status"] = item.get("review_status", "unreviewed")
            entry["review_notes"] = item.get("review_notes", "")
    table = pd.DataFrame(rows)
    audit = pd.DataFrame([{**entry, "queries": ",".join(sorted(entry["queries"]))} for entry in evidence.values()],
                         columns=["row_id", "condition_id", "queries", "gold", "lexical_evidence", "matched_text",
                                  "screen_flag", "review_status", "human_visible", "review_notes", "text"])
    blocked = table[~table.support_status.isin(["sufficient_support", "unlabeled_by_design"])].query_id.tolist()
    from .labels import load_reference
    accuracy_blocked = []
    reference_statuses = []
    table["report_gold_positives"] = None
    table["report_gold_negatives"] = None
    for idx, q in enumerate(selected):
        if q.dataset == "biodex":
            table.loc[idx, "report_gold_positives"] = table.loc[idx, "gold_positives"]
            table.loc[idx, "report_gold_negatives"] = table.loc[idx, "gold_negatives"]
            table.loc[idx, "gold_positives"] = None
            table.loc[idx, "gold_negatives"] = None
        if q.condition_type == "subjective":
            reference_statuses.append("unlabeled_by_design")
            continue
        if q.dataset == "biodex":
            reference, info = load_reference(data_dir, datasets[q.dataset], q)
            state = info["status"]
            if reference is not None:
                approved = reference[reference.query_id.eq(q.query_id) & reference.condition_id.eq("__query__")].set_index("row_id").gold.reindex(datasets[q.dataset].index)
                if approved.isna().any():
                    state = "abstract_reference_has_unknowns"
                else:
                    values = bool_values(approved)
                    table.loc[idx, "gold_positives"] = int(values.sum())
                    table.loc[idx, "gold_negatives"] = int((~values).sum())
                    if values.sum() < min_positives or (~values).sum() < min_negatives:
                        state = "abstract_reference_insufficient_support"
            if state != "approved_abstract_reference":
                accuracy_blocked.append(q.query_id)
            reference_statuses.append(state)
        else:
            reference_statuses.append("benchmark_sentiment")
            if q.query_id in blocked:
                accuracy_blocked.append(q.query_id)
    table["accuracy_reference"] = reference_statuses
    reviewed = [entry["review_status"].strip().casefold() == "reviewed" and type(entry["human_visible"]) is bool for entry in evidence.values()]
    result = {"support_ready": not accuracy_blocked, "blocked_queries": accuracy_blocked, "min_positives": min_positives,
              "report_support_ready": not blocked, "report_blocked_queries": blocked,
              "accuracy_ready": not accuracy_blocked, "accuracy_blocked_queries": accuracy_blocked,
              "min_negatives": min_negatives, "human_visibility_review_complete": all(reviewed),
              "unreviewed_positive_conditions": sum(not value for value in reviewed),
              "human_marked_not_visible": sum(entry["human_visible"] is False for entry in evidence.values()),
              "interpretation": "Lexical hits do not establish visibility or drug causality. Gold labels are never changed.",
              "evidence_patterns_sha256": hashlib.sha256((ROOT / "config" / "evidence-patterns.json").read_bytes()).hexdigest()}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "preflight.csv", index=False)
        audit.to_csv(out_dir / "visibility-review.csv", index=False)
        (out_dir / "preflight.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result, table, audit
