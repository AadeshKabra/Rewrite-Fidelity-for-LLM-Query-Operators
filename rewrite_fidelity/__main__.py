import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path

from dotenv import load_dotenv

from .catalog import ROOT, queries
from .data import download_movie, load_movie, load_biodex, save_subset, load_subset


def main():
    load_dotenv(ROOT / ".env")
    protocol = json.loads((ROOT / "config" / "protocol-v3.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Person B dataset and manual LOTUS plan tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="Export queries, comparisons and plan IDs as JSON")
    draft = commands.add_parser("draft-labels", help="Generate separate, unapproved local AI annotations for human audit")
    draft.add_argument("--data", type=Path, required=True)
    draft.add_argument("--out", type=Path, required=True)
    draft.add_argument("--model", default="ollama/qwen3.5:9b")
    draft.add_argument("--api-base", default="http://127.0.0.1:11434")
    draft.add_argument("--limit", type=int)
    draft.add_argument("--rows", nargs="+", help="Optional article IDs for a screening pass; resume without this flag for all rows")
    review = commands.add_parser("label-review", help="Create a blinded review pack for positive AND negative abstract labels")
    review.add_argument("--data", type=Path, required=True)
    review.add_argument("--out", type=Path, required=True)
    approve = commands.add_parser("approve-labels", help="Validate explicit human annotations and freeze a separate abstract reference")
    approve.add_argument("--data", type=Path, required=True)
    approve.add_argument("--review", type=Path, required=True)
    approve.add_argument("--out", type=Path, required=True)
    sample = commands.add_parser("sample", help="Prepare shared gold-enriched BioDEX diagnostics and frozen movie samples")
    sample.add_argument("--biodex", type=Path, required=True)
    sample.add_argument("--movies", type=Path, default=ROOT / "data" / "pilot")
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--size", type=int, default=200)
    sample.add_argument("--min-positives", type=int, default=10)
    sample.add_argument("--min-negatives", type=int, default=10)
    sample.add_argument("--seed", type=int, default=724)
    check = commands.add_parser("preflight", help="Audit label support and create a visibility-review sheet; no model calls")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--min-positives", type=int, default=10)
    check.add_argument("--min-negatives", type=int, default=10)
    prepare = commands.add_parser("prepare", help="Download source data and freeze a fixed subset; no LLM calls")
    prepare.add_argument("dataset", choices=["movie", "biodex"])
    prepare.add_argument("--size", type=int, default=200)
    prepare.add_argument("--seed", type=int, default=724)
    prepare.add_argument("--out", type=Path, default=ROOT / "data" / "pilot")
    prepare.add_argument("--reviews", type=Path)
    prepare.add_argument("--movies", type=Path)
    prepare.add_argument("--biodex-jsonl", type=Path, help="Local export with article and reports objects")
    prepare.add_argument("--candidate-limit", type=int, default=2000,
                         help="BioDEX prefix candidate pool; 0 scans the entire train split")
    estimate = commands.add_parser("estimate", help="Prompt-call bounds before choosing a budget")
    estimate.add_argument("--rows", type=int, default=200)
    estimate.add_argument("--pilot", action="store_true")
    smoke = commands.add_parser("smoke", help="One explicit live plan run, for harness integration")
    smoke.add_argument("query_id", choices=list(queries()))
    smoke.add_argument("plan_id")
    smoke.add_argument("--data", type=Path, default=ROOT / "data" / "pilot")
    smoke.add_argument("--model", required=True)
    smoke.add_argument("--run-idx", type=int, default=0)
    smoke.add_argument("--out", type=Path, required=True, help="New directory; refuses to overwrite existing logs")
    smoke.add_argument("--api-base", default="http://127.0.0.1:11434")
    run = commands.add_parser("run", help="Execute repeated plans, gate on controls, and save resumable logs")
    run.add_argument("--data", type=Path, default=ROOT / "data" / "study-v2")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--models", nargs="+", default=protocol["models"])
    run.add_argument("--queries", nargs="+", choices=list(queries()))
    run.add_argument("--pilot", action="store_true")
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--row-limit", type=int)
    run.add_argument("--api-base", default="http://127.0.0.1:11434")
    run.add_argument("--num-ctx", type=int, default=16384)
    run.add_argument("--max-tokens", type=int, default=2048)
    run.add_argument("--bootstrap", type=int, default=1000)
    run.add_argument("--control-tolerance", type=float, default=.01)
    run.add_argument("--continue-on-error", action="store_true", help="Preserve experimental plan failures and continue; controls still fail fast")
    run.add_argument("--seed-from", type=Path, help="Import completed runs after verifying unchanged plan/data/model/metric identities")
    run.add_argument("--transport-retries", type=int, default=1)
    run.add_argument("--require-ready", action="store_true", help="Reject insufficient class support before making model requests")
    run.add_argument("--min-positives", type=int, default=10)
    run.add_argument("--min-negatives", type=int, default=10)
    run.add_argument("--fidelity-only", action="store_true", help="Explicitly omit accuracy and bypass label readiness; controls still run")
    analysis = commands.add_parser("analyse", help="Build metrics, tables, figures and report from existing logs")
    analysis.add_argument("directory", type=Path)
    analysis.add_argument("--bootstrap", type=int, default=1000)
    analysis.add_argument("--seed", type=int, default=724)
    args = parser.parse_args()
    config = json.loads((ROOT / "config" / "experiment.json").read_text())

    if args.command == "draft-labels":
        from .drafts import draft_labels
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.rows and args.limit:
            parser.error("Choose --rows or --limit")
        print(json.dumps(draft_labels(args.data, args.out, args.model, args.api_base, args.limit, args.rows)))
    elif args.command == "label-review":
        from .labels import make_review_pack
        print(json.dumps(make_review_pack(args.data, args.out)))
    elif args.command == "approve-labels":
        from .labels import freeze_review
        print(json.dumps(freeze_review(args.data, args.review, args.out)))
    elif args.command == "sample":
        from .preflight import prepare_study
        result, table, _ = prepare_study(args.biodex, args.movies, args.out, args.size, args.min_positives, args.min_negatives, args.seed)
        print(table.to_string(index=False))
        print(json.dumps(result))
    elif args.command == "preflight":
        from .preflight import preflight
        result, table, _ = preflight(args.data, min_positives=args.min_positives, min_negatives=args.min_negatives, out_dir=args.out)
        print(table.to_string(index=False))
        print(json.dumps(result))
    elif args.command == "catalog":
        print(json.dumps([{**asdict(q), "plan_ids": q.plan_ids, "comparisons": q.comparisons}
                          for q in queries().values()], indent=2))
    elif args.command == "prepare":
        if args.dataset == "movie":
            if bool(args.reviews) != bool(args.movies):
                parser.error("Provide both --reviews and --movies, or neither")
            if args.reviews:
                from hashlib import sha256
                source = {"reviews": str(args.reviews.resolve()), "movies": str(args.movies.resolve()),
                          "reviews_sha256": sha256(args.reviews.read_bytes()).hexdigest(),
                          "movies_sha256": sha256(args.movies.read_bytes()).hexdigest()}
                review_path, movie_path = args.reviews, args.movies
            else:
                raw = ROOT / "data" / "raw" / "movie"
                source = download_movie(raw)
                review_path, movie_path = raw / "Reviews_2000.csv", raw / "Movies_2000.csv"
            rows, labels, joined, join_labels = load_movie(review_path, movie_path)
            for dataset, frame, gold in (("movie", rows, labels), ("movie_join", joined, join_labels)):
                manifest = save_subset(args.out, dataset, frame, gold, args.size, args.seed, source)
                print(f"Prepared {manifest['size']} {dataset} rows in {args.out}")
        else:
            if args.candidate_limit < 0 or (args.candidate_limit and args.candidate_limit < args.size):
                parser.error("--candidate-limit must be zero or at least --size")
            if args.biodex_jsonl:
                from hashlib import sha256
                with args.biodex_jsonl.open(encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle if line.strip()]
                source = {"file": str(args.biodex_jsonl.resolve()), "sha256": sha256(args.biodex_jsonl.read_bytes()).hexdigest()}
                if args.candidate_limit:
                    records = records[:args.candidate_limit]
            else:
                from datasets import load_dataset
                from huggingface_hub import HfApi
                revision = HfApi().dataset_info("BioDEX/raw_dataset").sha
                stream = load_dataset("BioDEX/raw_dataset", split="train", streaming=True, revision=revision)
                records = itertools.islice(stream, args.candidate_limit) if args.candidate_limit else stream
                source = {"dataset": "BioDEX/raw_dataset", "split": "train", "revision": revision}
            source["candidate_limit"] = args.candidate_limit
            source["sampling"] = "hash sample within a fixed source prefix; not a uniform sample of all BioDEX" if args.candidate_limit else "hash sample of full source"
            rows, labels = load_biodex(records)
            manifest = save_subset(args.out, "biodex", rows, labels, args.size, args.seed, source)
            print(f"Prepared {manifest['size']} biodex rows in {args.out}")
    elif args.command == "estimate":
        if args.rows < 1:
            parser.error("--rows must be positive")
        total_low = total_high = 0
        for q in queries().values():
            if args.pilot and q.query_id not in config["pilot_queries"]:
                continue
            n = args.rows
            bounds = {"original": (n, 2*n) if q.family == "filtermap" else (n, n),
                      "split": (n, 2*n), "fuse": (n, n), "reorder": (n, 2*n),
                      "batch10": ((n+9)//10, (n+9)//10), "filtermap_fused": (n, n),
                      "pushdown_orig": (n, n), "pushdown": (1, n)}
            low = sum(bounds[p][0] for p in q.plan_ids)
            high = sum(bounds[p][1] for p in q.plan_ids)
            total_low += low
            total_high += high
            print(f"{q.query_id}: {low}..{high} calls per model/repetition, all variants")
        factor = len(config["models"]) * config["repeats"]
        print(f"Total for {factor} model/repetition combinations: {total_low*factor}..{total_high*factor} calls")
        print("Bounds exclude provider retries. Dollar cost requires measured tokens and current provider prices.")
    elif args.command == "smoke":
        import os
        import pandas as pd
        from .models import make_model
        from .plans import Plan
        if args.run_idx < 0:
            parser.error("--run-idx must be nonnegative")
        q = queries()[args.query_id]
        plan = Plan(q, args.plan_id)
        key = "GEMINI_API_KEY" if args.model.startswith("gemini/") else "OPENAI_API_KEY"
        if not args.model.startswith(("ollama/", "ollama_chat/")) and not os.getenv(key):
            parser.error(f"Set {key} in .env or the process environment before a live smoke run")
        rows = load_subset(args.data, q.dataset)
        args.out.mkdir(parents=True, exist_ok=False)
        result = plan(rows, make_model(args.model, args.api_base))
        common = {"query_id": q.query_id, "plan_id": plan.plan_id, "model": args.model, "run_idx": args.run_idx}
        decisions = pd.DataFrame([{**common, "row_id": rid, "decision": bool(result.decisions.loc[rid]),
                                   "raw_response": result.raw_response.loc[rid]} for rid in rows.index])
        decisions[config["decisions_columns"]].to_csv(args.out / "decisions.csv", index=False)
        run = {**common, **{k: getattr(result, k) for k in config["runs_columns"] if k not in common}}
        pd.DataFrame([run])[config["runs_columns"]].to_csv(args.out / "runs.csv", index=False)
        result.mapped.to_csv(args.out / "mapped.csv", index_label="row_id")
        (args.out / "requests.json").write_text(json.dumps(result.requests, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(rows)} decisions; {result.n_llm_calls} calls to {args.out}")
    elif args.command == "run":
        from .experiment import run_experiment
        ids = args.queries or (config["pilot_queries"] if args.pilot else list(queries()))
        result = run_experiment(args.data, args.out, ids, args.models, args.repeats, args.row_limit,
                                args.api_base, args.num_ctx, args.max_tokens, args.bootstrap, args.control_tolerance,
                                continue_on_error=args.continue_on_error, seed_from=args.seed_from,
                                transport_retries=args.transport_retries,
                                require_ready=args.require_ready or (args.queries is None and not args.pilot),
                                min_positives=args.min_positives, min_negatives=args.min_negatives,
                                fidelity_only=args.fidelity_only)
        print(json.dumps(result))
        if result["status"] == "failed":
            raise SystemExit(2)
    elif args.command == "analyse":
        from .analysis import analyse
        detailed, summary = analyse(args.directory, args.bootstrap, args.seed)
        print(f"Analysed {len(detailed)} comparisons; report: {args.directory / 'report.md'}")


if __name__ == "__main__":
    main()
