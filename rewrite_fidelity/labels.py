"""Separate report-coded reactions from approved abstract-level references."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd

from .catalog import mappings, queries
from .data import digest, load_subset
from .metrics import bool_values

HUMAN_FIELDS = ["label", "reason", "evidence_quote", "rationale", "reviewer", "label_source", "status"]
RUBRIC = """# Abstract-level reaction review

Review only the supplied title and abstract, independently for each condition.
Do not look at model predictions or report-coded labels while annotating.

- true / drug_associated: the provided text describes this reaction in the
  studied patient(s) or treatment group and identifies a drug/treatment association.
  Copy supporting text verbatim into evidence_quote. Mere background side-effect
  lists and symptoms attributed to disease are not sufficient by themselves.
- false / not_stated: the provided text does not report the specified drug-associated
  reaction. This describes the supplied text, not what the full paper might contain.
- false / negated: the specified reaction is explicitly absent; quote the negation.
- false / disease_or_background: the mention is only a disease symptom, background
  knowledge, indication or unrelated context; quote the relevant passage.
- unknown / uncertain: evidence or terminology is ambiguous. Explain the ambiguity;
  do not force a binary label. Unknowns prevent full-query accuracy scoring.

Fill rationale for every item. A human reviewer must set label_source=human,
enter their reviewer name/ID, and set status=approved. AI or lexical suggestions
are not approved gold. Keep report-label-audit.csv separate to avoid anchoring.
Independent second review and adjudication are recommended for ambiguous cases.
The original BioDEX report labels are never overwritten by this workflow.
"""


def query_hash(query):
    return digest(asdict(query))


def condition_definitions():
    meds = mappings()
    definitions = {}
    for query in queries().values():
        if query.dataset != "biodex":
            continue
        for key, text in zip(query.condition_keys, query.conditions):
            if meds[key]["terms"] is not None:
                if key in definitions and definitions[key] != text:
                    raise ValueError("Inconsistent per-condition definitions")
                definitions[key] = text
    return definitions


def make_review_pack(data_dir, out_dir, assistance=None):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    rows = load_subset(data_dir, "biodex")
    definitions = condition_definitions()
    entries = [{"row_id": rid, "condition_id": key, "condition_text": text,
                "text_sha256": digest(row.text), "condition_sha256": digest(text), "text": row.text,
                **{field: "" for field in HUMAN_FIELDS}}
               for rid, row in rows.iterrows() for key, text in sorted(definitions.items())]
    frame = pd.DataFrame(entries)
    manifest = {"schema_version": 2, "dataset": "biodex", "scope": "title_and_abstract_only",
                "source_rows_sha256": digest(rows.reset_index().to_dict("records")),
                "conditions": definitions, "rubric_sha256": digest(RUBRIC),
                "query_hashes": {q.query_id: query_hash(q) for q in queries().values() if q.dataset == "biodex"},
                "items_sha256": digest(frame.drop(columns=HUMAN_FIELDS).sort_values(["row_id", "condition_id"]).to_dict("records")),
                "n_items": len(frame)}
    if assistance is not None:
        manifest["assistance"] = assistance
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "review-manifest.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Review scope changed; use a new review directory")
        if not (out_dir / "review.csv").exists():
            raise ValueError("Existing review manifest has no worksheet")
        return manifest  # Never overwrite annotations on repeat preparation.
    if any(out_dir.iterdir()):
        raise ValueError("Review directory must be new or have the identical manifest")
    frame.to_csv(out_dir / "review.csv", index=False)
    report = pd.read_csv(data_dir / "biodex.gold.csv", dtype={"row_id": str})
    report = report[report.condition_id.isin(definitions)]
    if report.groupby(["row_id", "condition_id"]).gold.nunique().gt(1).any():
        raise ValueError("Conflicting report-coded labels")
    report = report.drop_duplicates(["row_id", "condition_id"])
    report[["row_id", "condition_id", "gold"]].rename(columns={"gold": "report_gold"}).to_csv(out_dir / "report-label-audit.csv", index=False)
    (out_dir / "rubric.md").write_text(RUBRIC, encoding="utf-8")
    marker.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


def freeze_review(data_dir, review_dir, out_dir):
    """Validate actual human annotations, derive query labels, and freeze separately."""
    data_dir, review_dir, out_dir = Path(data_dir), Path(review_dir), Path(out_dir)
    rows = load_subset(data_dir, "biodex")
    manifest = json.loads((review_dir / "review-manifest.json").read_text(encoding="utf-8"))
    if manifest["scope"] != "title_and_abstract_only" or manifest["conditions"] != condition_definitions() or manifest["rubric_sha256"] != digest(RUBRIC):
        raise ValueError("Review definitions or rubric changed")
    if manifest["source_rows_sha256"] != digest(rows.reset_index().to_dict("records")):
        raise ValueError("Review belongs to different input text/rows")
    if manifest["query_hashes"] != {q.query_id: query_hash(q) for q in queries().values() if q.dataset == "biodex"}:
        raise ValueError("Query definitions changed after review preparation")
    sheet = pd.read_csv(review_dir / "review.csv", dtype=str, keep_default_na=False)
    if not set(HUMAN_FIELDS) <= set(sheet) or sheet.duplicated(["row_id", "condition_id"]).any():
        raise ValueError("Missing review fields or duplicate annotation identities")
    base_columns = ["row_id", "condition_id", "condition_text", "text_sha256", "condition_sha256", "text"]
    immutable = sheet[base_columns]
    if manifest.get("schema_version", 1) >= 2:
        immutable = immutable.sort_values(["row_id", "condition_id"])
    if len(sheet) != manifest["n_items"] or digest(immutable.to_dict("records")) != manifest["items_sha256"]:
        raise ValueError("Review items were omitted or edited")
    annotations = {}
    allowed = {"true": {"drug_associated"}, "false": {"not_stated", "negated", "disease_or_background"}, "unknown": {"uncertain"}}
    for row in sheet.itertuples(index=False):
        label = row.label.strip().casefold()
        if row.status.strip().casefold() != "approved" or row.label_source.strip().casefold() != "human" or not row.reviewer.strip():
            raise ValueError("Every item needs explicit human approval; AI/draft/lexical labels are not gold")
        if label not in allowed or row.reason not in allowed[label] or not row.rationale.strip():
            raise ValueError("Missing or inconsistent label, reason or rationale")
        if row.reason in ("drug_associated", "negated", "disease_or_background") and not row.evidence_quote.strip():
            raise ValueError("This label requires supporting quoted evidence")
        if row.evidence_quote and row.evidence_quote not in row.text:
            raise ValueError("Evidence quote is not an exact substring of the supplied text")
        annotations[(row.row_id, row.condition_id)] = {"true": True, "false": False, "unknown": None}[label]
    records = []
    for query in queries().values():
        if query.dataset != "biodex":
            continue
        for rid in rows.index:
            values = [annotations.get((rid, key)) for key in query.condition_keys]
            for key, value in zip(query.condition_keys, values):
                records.append({"query_id": query.query_id, "row_id": rid, "condition_id": key, "gold": value})
            records.append({"query_id": query.query_id, "row_id": rid, "condition_id": "__query__",
                            "gold": all(values) if all(value is not None for value in values) else None})
    table = pd.DataFrame(records)
    payload = table.to_csv(index=False).encode("utf-8")
    reference = {**manifest, "label_source": "human_abstract", "gold_sha256": hashlib.sha256(payload).hexdigest(),
                 "annotations_sha256": hashlib.sha256((review_dir / "review.csv").read_bytes()).hexdigest(),
                 "reviewers": sorted(sheet.reviewer.unique()),
                 "row_text_hashes": {rid: digest(text) for rid, text in rows.text.items()},
                 "unknown_conditions": sum(value is None for value in annotations.values())}
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "biodex.reference.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != reference:
            raise ValueError("Approved reference already exists with different labels; use a new directory")
        load_reference(out_dir, rows)
        return reference
    for name in ("biodex.abstract-gold.csv", "biodex.annotations.csv"):
        if (out_dir / name).exists():
            raise ValueError("Existing reference files would be overwritten")
    (out_dir / "biodex.abstract-gold.csv").write_bytes(payload)
    (out_dir / "biodex.annotations.csv").write_bytes((review_dir / "review.csv").read_bytes())
    marker.write_text(json.dumps(reference, indent=2)+"\n", encoding="utf-8")
    return reference


def load_reference(directory, rows, query=None):
    """No fallback to report gold, visibility checkboxes, or AI annotations."""
    directory = Path(directory)
    marker = directory / "biodex.reference.json"
    if not marker.exists():
        return None, {"status": "abstract_reference_missing", "label_source": "none"}
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if manifest.get("label_source") != "human_abstract" or manifest.get("scope") != "title_and_abstract_only":
        raise ValueError("Unapproved abstract reference source")
    payload = (directory / "biodex.abstract-gold.csv").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["gold_sha256"]:
        raise ValueError("Approved reference label hash changed")
    annotations = (directory / "biodex.annotations.csv").read_bytes()
    if hashlib.sha256(annotations).hexdigest() != manifest["annotations_sha256"]:
        raise ValueError("Approved annotation evidence hash changed")
    for rid, text in rows.text.items():
        if manifest["row_text_hashes"].get(rid) != digest(text):
            raise ValueError("Approved reference does not match model-visible input")
    if query is not None and manifest["query_hashes"].get(query.query_id) != query_hash(query):
        return None, {"status": "reference_query_scope_mismatch", "label_source": "none"}
    frame = pd.read_csv(directory / "biodex.abstract-gold.csv", dtype={"row_id": str})
    if frame.duplicated(["query_id", "row_id", "condition_id"]).any():
        raise ValueError("Duplicate approved label identities")
    info = {"status": "approved_abstract_reference", "label_source": "human_abstract",
            "manifest": manifest, "manifest_sha256": hashlib.sha256(marker.read_bytes()).hexdigest()}
    return frame[frame.row_id.isin(rows.index)], info
