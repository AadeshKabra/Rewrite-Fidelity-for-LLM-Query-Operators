"""Load public source data; keep labels out of the model-facing rows."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from .catalog import mappings, queries, MAPPING_PATH


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_rows(rows):
    if rows.index.name != "row_id" or not rows.index.is_unique or rows.index.hasnans:
        raise ValueError("Rows require a unique, non-null row_id index")
    if "text" not in rows or rows.text.isna().any() or not rows.text.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Every row must contain nonempty text")
    if not rows.index.map(lambda x: isinstance(x, str)).all():
        raise ValueError("row_id values must be strings")


def load_movie(reviews_path, movies_path):
    reviews = pd.read_csv(reviews_path, dtype=str, keep_default_na=False)
    movies = pd.read_csv(movies_path, dtype=str, keep_default_na=False)
    for col in ("reviewId", "reviewText", "scoreSentiment", "id"):
        if col not in reviews:
            raise ValueError(f"Missing Reviews column: {col}")
    if not {"id", "genre"} <= set(movies):
        raise ValueError("Movies requires id and genre")
    # The published 2k snapshot repeats some rows verbatim. Remove exact
    # duplicates, but reject conflicting records sharing an identifier.
    reviews = reviews.drop_duplicates().copy()
    movies = movies.drop_duplicates().copy()
    if movies.id.duplicated().any():
        raise ValueError("Movie IDs must be unique")
    if (~reviews.scoreSentiment.isin(["POSITIVE", "NEGATIVE"])).any():
        raise ValueError("Unexpected or missing movie sentiment label")
    reviews = reviews[reviews.reviewText.str.strip().ne("")].copy()
    rows = pd.DataFrame({"row_id": "movie:" + reviews.reviewId, "text": reviews.reviewText,
                         "movie_id": reviews.id}).set_index("row_id")
    validate_rows(rows)
    labels = pd.Series(reviews.scoreSentiment.values, index=rows.index, name="sentiment")
    # An ordinary one-to-many join: reviews joined to the movie's genre relation.
    # The semantic predicate references only the review text on both sides.
    genres = movies[["id", "genre"]].copy()
    genres["genre"] = genres.genre.map(lambda x: sorted(set(t.strip() for t in x.split(",") if t.strip())) or ["Unknown"])
    genres = genres.explode("genre").rename(columns={"id": "movie_id"})
    joined = rows.reset_index().rename(columns={"row_id": "base_id"}).merge(genres, on="movie_id", how="inner", validate="many_to_many")
    if set(rows.index) != set(joined.base_id):
        raise ValueError("Some reviews have no movie metadata")
    joined["row_id"] = joined.apply(lambda r: "join:" + digest([r.base_id, r.genre])[:24], axis=1)
    joined = joined.set_index("row_id")
    validate_rows(joined)
    join_labels = pd.Series(joined.base_id.map(labels).values, index=joined.index, name="sentiment")
    return rows, labels, joined, join_labels


def load_biodex(records):
    rows, labels = [], {}
    for record in records:
        article = record["article"]
        if isinstance(article, str):
            article = json.loads(article)
        pmid = str(article.get("pmid") or "").strip()
        if not pmid:
            raise ValueError("BioDEX article lacks a PMID; cannot create a stable ID")
        text = "\n\n".join(str(article.get(k) or "").strip() for k in ("title", "abstract")).strip()
        if not text:
            continue
        row_id = f"biodex:{pmid}"
        reports = record["reports"]
        if isinstance(reports, str):
            reports = json.loads(reports)
        if not isinstance(reports, list) or not reports:
            raise ValueError(f"Missing reports for {row_id}; cannot assign gold")
        terms = set()
        for report in reports:
            if isinstance(report, str):
                report = json.loads(report)
            reactions = report["patient"]["reaction"]
            for reaction in reactions:
                term = reaction["reactionmeddrapt"]
                if not isinstance(term, str) or not term.strip():
                    raise ValueError(f"Invalid reaction term for {row_id}")
                terms.add(term.strip().casefold())
        rows.append({"row_id": row_id, "text": text})
        labels[row_id] = sorted(terms)
    frame = pd.DataFrame(rows, columns=["row_id", "text"]).set_index("row_id")
    validate_rows(frame)
    return frame, labels


def fixed_subset(rows, size, seed=724):
    validate_rows(rows)
    if size < 1 or size > len(rows):
        raise ValueError(f"Requested {size} rows from {len(rows)} available")
    # Hash sampling is independent of input ordering and library RNG versions.
    ids = sorted(rows.index, key=lambda rid: (digest([seed, rid]), rid))[:size]
    return rows.loc[ids].copy()


def gold_table(dataset, rows, labels):
    meds = mappings()
    output = []
    for query in queries().values():
        if query.dataset != dataset:
            continue
        for row_id in rows.index:
            condition_values = []
            for key in query.condition_keys:
                if dataset == "biodex":
                    terms = meds[key]["terms"]
                    value = None if terms is None else bool(set(t.casefold() for t in terms) & set(labels[row_id]))
                else:
                    value = labels[row_id] == key.upper() if key in ("positive", "negative") else None
                condition_values.append(value)
                output.append({"query_id": query.query_id, "row_id": row_id, "condition_id": key, "gold": value})
            # Partial gold is retained per condition, never treated as conjunction gold.
            value = all(condition_values) if all(v is not None for v in condition_values) else None
            output.append({"query_id": query.query_id, "row_id": row_id, "condition_id": "__query__", "gold": value})
    return pd.DataFrame(output, columns=["query_id", "row_id", "condition_id", "gold"])


def save_subset(out_dir, dataset, rows, labels, size, seed, source):
    selected = fixed_subset(rows, size, seed)
    gold = gold_table(dataset, selected, labels)
    return save_prepared(out_dir, dataset, selected, gold, seed, source)


def save_prepared(out_dir, dataset, selected, gold, seed, source):
    """Persist a previously selected sample without changing its IDs or labels."""
    validate_rows(selected)
    if set(gold.row_id) != set(selected.index) or gold.duplicated(["query_id", "condition_id", "row_id"]).any():
        raise ValueError("Gold table does not match the selected unique row identities")
    out_dir = Path(out_dir)
    size = len(selected)
    gold_payload = gold.to_csv(index=False).encode("utf-8")
    row_records = selected.reset_index().to_dict("records")
    gold_records = gold.to_dict("records")
    manifest = {"dataset": dataset, "size": size, "seed": seed, "source": source,
                "row_ids": list(selected.index), "rows_sha256": digest(row_records),
                "gold_sha256": digest(gold_records),
                "gold_file_sha256": hashlib.sha256(gold_payload).hexdigest(),
                "mapping_sha256": hashlib.sha256(MAPPING_PATH.read_bytes()).hexdigest()}
    target = out_dir / f"{dataset}.manifest.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Frozen subset differs: {target}. Use a new output directory.")
        existing = load_subset(out_dir, dataset)
        if digest(existing.reset_index().to_dict("records")) != manifest["rows_sha256"]:
            raise ValueError("Saved rows have changed")
        return manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    selected.to_json(out_dir / f"{dataset}.rows.json", orient="table", indent=2)
    (out_dir / f"{dataset}.gold.csv").write_bytes(gold_payload)
    # Write the manifest last: it marks a complete, immutable preparation.
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_subset(directory, dataset):
    directory = Path(directory)
    rows = pd.read_json(directory / f"{dataset}.rows.json", orient="table")
    validate_rows(rows)
    manifest = json.loads((directory / f"{dataset}.manifest.json").read_text(encoding="utf-8"))
    if list(rows.index) != manifest["row_ids"] or digest(rows.reset_index().to_dict("records")) != manifest["rows_sha256"]:
        raise ValueError("Subset content does not match its frozen manifest")
    if hashlib.sha256((directory / f"{dataset}.gold.csv").read_bytes()).hexdigest() != manifest["gold_file_sha256"]:
        raise ValueError("Gold labels do not match their frozen manifest")
    if hashlib.sha256(MAPPING_PATH.read_bytes()).hexdigest() != manifest["mapping_sha256"]:
        raise ValueError("Condition mappings have changed; prepare a new versioned subset directory")
    return rows


def download_movie(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Small public snapshot rather than running the benchmark's Linux-only installer.
    marker = directory / "source.json"
    if marker.exists():
        revision = json.loads(marker.read_text(encoding="utf-8"))["revision"]
    else:
        api = "https://api.github.com/repos/yimingshi-cs/SemBench/commits/main"
        revision = json.loads(urlopen(api, timeout=60).read())["sha"]
    base = f"https://raw.githubusercontent.com/yimingshi-cs/SemBench/{revision}/docs/static/data/paper-2025-10-01/movie/data"
    for table in ("Reviews", "Movies"):
        target = directory / f"{table}_2000.csv"
        if not target.exists():
            target.write_bytes(urlopen(f"{base}/{target.name}", timeout=60).read())
    provenance = {"repository": "yimingshi-cs/SemBench", "revision": revision,
                  "snapshot": "paper-2025-10-01", "files": {
                      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*_2000.csv")}}
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous["files"] != provenance["files"]:
            raise ValueError("Downloaded movie files differ from their recorded hashes")
        return previous
    marker.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance
