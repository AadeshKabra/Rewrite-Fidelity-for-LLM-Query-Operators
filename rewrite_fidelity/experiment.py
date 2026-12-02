"""Resumable, control-gated execution with immutable per-run artifacts."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import pandas as pd

from .catalog import ROOT, queries
from .data import digest, load_subset
from .metrics import compare

DECISIONS = ["query_id", "plan_id", "model", "run_idx", "row_id", "decision", "raw_response"]
RUNS = ["query_id", "plan_id", "model", "run_idx", "n_llm_calls", "input_tokens", "output_tokens", "wall_time_s"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_logs(directory):
    directory = Path(directory)
    items = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((directory / "artifacts").glob("*.json"))]
    decisions = pd.DataFrame([row for item in items for row in item["decisions"]], columns=DECISIONS)
    runs = pd.DataFrame([item["run"] for item in items], columns=RUNS)
    return decisions, runs


def export_logs(directory):
    decisions, runs = read_logs(directory)
    decisions.to_csv(Path(directory) / "decisions.csv", index=False)
    runs.to_csv(Path(directory) / "runs.csv", index=False)
    return decisions, runs


def control_gate(decisions, runs, selected, bootstrap=1000, tolerance=.01):
    checks = []
    for q in selected:
        for rule, original, rewritten in q.comparisons:
            if rule not in ("reorder", "pushdown"):
                continue
            for model in sorted(runs.model.unique()):
                d = decisions[decisions.query_id.eq(q.query_id) & decisions.model.eq(model)]
                r = runs[runs.query_id.eq(q.query_id) & runs.model.eq(model)]
                result, _, _ = compare(d, r, original, rewritten, n_bootstrap=bootstrap)
                excludes_zero = result["rewrite_effect_ci_low"] > 0 or result["rewrite_effect_ci_high"] < 0
                failed = excludes_zero and abs(result["rewrite_effect"]) > tolerance
                checks.append({"query_id": q.query_id, "model": model, "rule": rule,
                               "status": "failed" if failed else "no_detected_effect",
                               "tolerance": tolerance, **result})
    return {"status": "failed" if any(c["status"] == "failed" for c in checks) else "passed" if checks else "not_tested",
            "interpretation": "No detected control effect is not proof of equivalence, particularly on a small sample.",
            "checks": checks}


def run_experiment(data_dir, out_dir, query_ids, models, repeats=5, row_limit=None,
                   api_base="http://127.0.0.1:11434", num_ctx=16384, max_tokens=2048,
                   bootstrap=1000, control_tolerance=.01, model_factory=None, identities=None,
                   continue_on_error=False, seed_from=None, transport_retries=1,
                   require_ready=False, min_positives=10, min_negatives=10, fidelity_only=False):
    from .models import make_model, model_identity
    from .plans import Plan
    if repeats < 3 or repeats % 2 == 0:
        raise ValueError("Use an odd number of repeats >=3")
    if row_limit is not None and row_limit < 1:
        raise ValueError("row_limit must be positive")
    if len(set(query_ids)) != len(query_ids) or len(set(models)) != len(models):
        raise ValueError("Query and model identities must be unique")
    selected = [queries()[qid] for qid in query_ids]
    if not selected or not models:
        raise ValueError("Select at least one query and model")
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    frames = {}
    for q in selected:
        if q.dataset not in frames:
            frame = load_subset(data_dir, q.dataset)
            if row_limit is not None:
                if row_limit > len(frame):
                    raise ValueError("row_limit exceeds prepared subset size")
                if q.dataset == "movie_join":
                    # Preserve all prepared join outputs for the chosen base
                    # reviews so a small pilot still exercises multiplicity.
                    base_ids = frame.base_id.drop_duplicates().iloc[:row_limit]
                    frame = frame[frame.base_id.isin(base_ids)].copy()
                else:
                    frame = frame.iloc[:row_limit].copy()
            if frame.empty:
                raise ValueError("Experiments require a nonempty subset")
            frames[q.dataset] = frame
    from .preflight import preflight
    readiness, _, _ = preflight(data_dir, query_ids, frames, min_positives, min_negatives)
    if require_ready and not fidelity_only and not readiness["accuracy_ready"]:
        raise ValueError("Insufficient gold support or unapproved abstract labels before model calls: " +
                         ", ".join(readiness["accuracy_blocked_queries"]))
    from .labels import load_reference
    reference_info = {}
    if "biodex" in frames and not fidelity_only:
        _, reference_info = load_reference(data_dir, frames["biodex"])
    protocol_path = ROOT / "config" / "protocol-v3.json"
    identities = identities or [model_identity(name, api_base) for name in models]
    fingerprint = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "rewrite_fidelity").glob("*.py")}
    config = {"schema_version": 1, "queries": [asdict(q) for q in selected], "models": models,
              "model_identities": identities, "repeats": repeats, "api_base": api_base,
              "num_ctx": num_ctx, "max_tokens": max_tokens, "temperature": 0, "cache": False,
              "row_limit": row_limit, "bootstrap": bootstrap, "control_tolerance": control_tolerance,
              "protocol": json.loads(protocol_path.read_text(encoding="utf-8")),
              "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
              "transport_retries": transport_retries, "validation_retries": 0,
              "fidelity_only": fidelity_only, "accuracy_reference": reference_info,
              "support_gate": {"required": require_ready, "min_positives": min_positives, "min_negatives": min_negatives},
              "code_sha256": fingerprint, "data": {name: {"row_ids": list(frame.index),
                  "rows_sha256": digest(frame.reset_index().to_dict("records")),
                  "manifest": json.loads((data_dir / f"{name}.manifest.json").read_text(encoding="utf-8"))}
                  for name, frame in frames.items()}}
    # Compare JSON-normalised forms so tuple/list differences cannot break resume.
    config = json.loads(json.dumps(config))
    config["continue_on_error"] = continue_on_error
    source = None
    if seed_from:
        source = Path(seed_from).resolve()
        previous_path = source / "experiment.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        invariants = ["queries", "models", "model_identities", "repeats", "api_base", "num_ctx", "max_tokens",
                      "temperature", "cache", "row_limit", "bootstrap", "control_tolerance", "data",
                      "protocol_sha256", "transport_retries", "support_gate", "fidelity_only", "accuracy_reference"]
        if any(previous.get(key) != config[key] for key in invariants):
            raise ValueError("Source experiment differs in data, models, prompts or protocol")
        for module in ("plans.py", "catalog.py", "models.py", "data.py", "metrics.py"):
            if previous["code_sha256"][module] != fingerprint[module]:
                raise ValueError(f"Cannot import runs after changing {module}")
        source_decisions, source_runs = read_logs(source)
        from .metrics import validate_logs
        validate_logs(source_decisions, source_runs)
        config["imported_from"] = {"directory": str(source), "manifest_sha256": hashlib.sha256(previous_path.read_bytes()).hexdigest(),
                                   "artifacts": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((source / "artifacts").glob("*.json"))}}
    manifest = out_dir / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError("Experiment settings/code/data/model changed; use a new output directory")
    if not manifest.exists():
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("Output directory is nonempty without a matching experiment manifest")
        atomic_json(manifest, config)
    if source:
        for folder in ("artifacts", "errors"):
            (out_dir / folder).mkdir(exist_ok=True)
            for item in (source / folder).glob("*.json"):
                destination = out_dir / folder / item.name
                if not destination.exists():
                    shutil.copy2(item, destination)
    snapshots = out_dir / "data"
    snapshots.mkdir(exist_ok=True)
    for dataset, frame in frames.items():
        frame.to_json(snapshots / f"{dataset}.rows.json", orient="table", indent=2)
        gold = pd.read_csv(data_dir / f"{dataset}.gold.csv", dtype={"row_id": str})
        gold[gold.row_id.isin(frame.index)].to_csv(snapshots / f"{dataset}.gold.csv", index=False)
    if reference_info.get("status") == "approved_abstract_reference":
        for name in ("biodex.reference.json", "biodex.abstract-gold.csv", "biodex.annotations.csv"):
            shutil.copy2(data_dir / name, snapshots / name)
    preflight(data_dir, query_ids, frames, min_positives, min_negatives, out_dir)

    model_objects = {}
    factory = model_factory or (lambda name: make_model(name, api_base, num_ctx, max_tokens, transport_retries))

    def execute(q, plan_id, name, run_idx, allow_failure=False):
        identity = {"query_id": q.query_id, "plan_id": plan_id, "model": name, "run_idx": run_idx}
        key = digest(identity)
        artifact = out_dir / "artifacts" / f"{key}.json"
        if artifact.exists():
            print(f"RESUME {q.query_id} {name} {plan_id} run={run_idx}", flush=True)
            return
        print(f"RUN {q.query_id} {name} {plan_id} run={run_idx}", flush=True)
        if name not in model_objects:
            model_objects[name] = factory(name)
        model = model_objects[name]
        if hasattr(model, "request_log"):
            model.request_log.clear()
        rows = frames[q.dataset]
        try:
            result = Plan(q, plan_id)(rows, model)
            if not result.decisions.index.equals(rows.index):
                raise ValueError("Plan changed the row universe or order")
            value = {"run": {**identity, **{column: getattr(result, column) for column in RUNS if column not in identity}},
                     "decisions": [{**identity, "row_id": rid, "decision": bool(result.decisions.loc[rid]),
                                    "raw_response": result.raw_response.loc[rid]} for rid in rows.index],
                     "mapped": {rid: value for rid, value in result.mapped.items()},
                     "requests": getattr(model, "request_log", result.requests)}
            atomic_json(artifact, value)
            print(f"DONE calls={result.n_llm_calls} tokens={result.input_tokens}+{result.output_tokens} seconds={result.wall_time_s:.2f}", flush=True)
        except Exception as exc:
            atomic_json(out_dir / "errors" / f"{key}-{time.time_ns()}.json", {**identity, "error": repr(exc),
                        "requests": getattr(model, "request_log", [] )})
            export_logs(out_dir)
            if allow_failure:
                print(f"FAILED {q.query_id} {plan_id} run={run_idx}: {exc}", flush=True)
                return
            raise

    # Hold one model in GPU memory at a time, while still completing every
    # selected control before any experimental rewrite.
    for control_phase in (True, False):
        for name in models:
            for q in selected:
                controls = {p for rule, o, r in q.comparisons if rule in ("reorder", "pushdown") for p in (o, r)}
                plan_ids = [p for p in q.plan_ids if (p in controls) == control_phase]
                for run_idx in range(repeats):
                    for plan_id in plan_ids:
                        execute(q, plan_id, name, run_idx, allow_failure=continue_on_error and not control_phase)
        decisions, runs = export_logs(out_dir)
        if control_phase:
            gate = control_gate(decisions, runs, selected, bootstrap, control_tolerance)
            atomic_json(out_dir / "controls.json", gate)
            print("CONTROL GATE: " + gate["status"], flush=True)
            if gate["status"] == "failed":
                return gate
    expected_runs = len(models)*repeats*sum(len(q.plan_ids) for q in selected)
    status = "complete" if len(runs) == expected_runs else "partial"
    atomic_json(out_dir / "completion.json", {"status": status, "n_runs": len(runs), "expected_runs": expected_runs, "n_decisions": len(decisions)})
    return {"status": status, "n_runs": len(runs), "expected_runs": expected_runs}
