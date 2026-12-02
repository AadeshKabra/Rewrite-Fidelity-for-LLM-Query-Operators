from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPING_PATH = ROOT / "config" / "meddra.json"


def mappings():
    return json.loads(MAPPING_PATH.read_text(encoding="utf-8"))["conditions"]


@dataclass(frozen=True)
class Query:
    query_id: str
    dataset: str
    conditions: tuple[str, ...]
    condition_keys: tuple[str, ...]
    condition_type: str
    family: str = "conjunction"
    map_instruction: str = ""

    @property
    def combined(self):
        return " AND ".join(f"({condition})" for condition in self.conditions)

    @property
    def plan_ids(self):
        return {
            "conjunction": ("original", "split", "fuse", "batch10", "reorder"),
            "batch": ("original", "batch10"),
            "filtermap": ("original", "filtermap_fused"),
            "pushdown": ("pushdown_orig", "pushdown"),
        }[self.family]

    @property
    def comparisons(self):
        # Reorder and fuse use the split plan as their original.
        return {
            "conjunction": (("reorder", "split", "reorder"), ("split", "original", "split"),
                            ("fuse", "split", "fuse"), ("batching", "original", "batch10")),
            "batch": (("batching", "original", "batch10"),),
            "filtermap": (("filtermap", "original", "filtermap_fused"),),
            "pushdown": (("pushdown", "pushdown_orig", "pushdown"),),
        }[self.family]


def queries():
    meds = mappings()
    def abstract_text(key):
        text = (meds[key]["text"].replace("The paper reports", "The provided title and abstract report")
                .replace("The paper describes", "The provided title and abstract describe")
                .replace("The paper presents", "The provided title and abstract present"))
        return text + " in the described patient(s) or treatment group" if meds[key]["terms"] is not None else text
    pairs = [("nausea", "vomiting"), ("nausea", "diarrhoea"), ("rash", "fever"),
             ("headache", "nausea"), ("liver_injury", "kidney_injury"),
             ("fever", "diarrhoea"), ("liver_injury", "severe"), ("rash", "clear_causality")]
    result = [Query(f"bio_{i:02}", "biodex", tuple(abstract_text(k) for k in pair), pair,
                    "crisp" if all(meds[k]["terms"] is not None for k in pair) else "subjective")
              for i, pair in enumerate(pairs, 1)]
    movie_conditions = {
        "positive": "The movie review expresses positive sentiment",
        "negative": "The movie review expresses negative sentiment",
        "acting": "The movie review discusses the acting",
        "plot": "The movie review discusses the plot",
        "mixed": "The movie review expresses mixed feelings",
        "enthusiastic": "The movie review is enthusiastic",
    }
    for i, pair in enumerate([("positive", "acting"), ("negative", "plot"), ("positive", "plot"),
                              ("negative", "acting"), ("mixed", "acting"), ("enthusiastic", "plot")], 1):
        result.append(Query(f"movie_{i:02}", "movie", tuple(movie_conditions[k] for k in pair), pair, "subjective"))
    for sentiment in ("positive", "negative"):
        result.append(Query(f"movie_batch_{sentiment}", "movie", (movie_conditions[sentiment],),
                            (sentiment,), "crisp", "batch"))
    result.append(Query("movie_map_positive", "movie", (movie_conditions["positive"],), ("positive",),
                        "crisp", "filtermap", "Summarise the review in at most twelve words."))
    result.append(Query("bio_map_nausea", "biodex", (abstract_text("nausea"),), ("nausea",),
                        "crisp", "filtermap", "Extract the drug names mentioned in the paper as a comma-separated string."))
    for sentiment in ("positive", "negative"):
        result.append(Query(f"movie_push_{sentiment}", "movie_join", (movie_conditions[sentiment],),
                            (sentiment,), "crisp", "pushdown"))
    return {q.query_id: q for q in result}
