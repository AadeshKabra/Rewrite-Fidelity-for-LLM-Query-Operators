import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from rewrite_fidelity.data import fixed_subset, load_biodex, load_movie, gold_table, save_subset, load_subset


def article(pmid, terms, **extra):
    return {"article": {"pmid": pmid, "title": "Title", "abstract": "Abstract", "fulltext": "SECRET_FULLTEXT", **extra},
            "reports": [{"patient": {"reaction": [{"reactionmeddrapt": t} for t in group]}} for group in terms]}


class DataTests(unittest.TestCase):
    def test_biodex_union_and_excludes_fulltext(self):
        rows, labels = load_biodex([article("123", [["Nausea"], ["Vomiting", "NAUSEA"]])])
        self.assertEqual(rows.loc["biodex:123", "text"], "Title\n\nAbstract")
        self.assertEqual(labels["biodex:123"], ["nausea", "vomiting"])
        gold = gold_table("biodex", rows, labels)
        query = gold[(gold.query_id == "bio_01") & (gold.condition_id == "__query__")]
        self.assertTrue(query.gold.iloc[0])
        self.assertTrue(gold[(gold.query_id == "bio_07") & (gold.condition_id == "__query__")].gold.isna().all())

    def test_biodex_exact_spelling_and_invalid_id(self):
        frame, labels = load_biodex([article("a", [["Diarrhoea"]]), article("b", [["Diarrhea"]])])
        gold = gold_table("biodex", frame, labels)
        values = gold[(gold.query_id == "bio_02") & (gold.condition_id == "diarrhoea")].gold.tolist()
        self.assertEqual(values, [True, False])
        with self.assertRaises(ValueError):
            load_biodex([article("", [["Nausea"]])])

    def test_subset_stability_and_freeze(self):
        frame, labels = load_biodex([article(str(i), [["Nausea"]]) for i in range(10)])
        pd.testing.assert_frame_equal(fixed_subset(frame, 4), fixed_subset(frame.iloc[::-1], 4))
        with tempfile.TemporaryDirectory() as directory:
            save_subset(directory, "biodex", frame, labels, 4, 724, {"fixture": True})
            selected = load_subset(directory, "biodex")
            self.assertEqual(len(selected), 4)
            save_subset(directory, "biodex", frame, labels, 4, 724, {"fixture": True})
            with self.assertRaises(ValueError):
                save_subset(directory, "biodex", frame, labels, 5, 724, {"fixture": True})
            target = Path(directory) / "biodex.rows.json"
            target.write_text(target.read_text().replace("Abstract", "Changed"))
            with self.assertRaises(ValueError):
                load_subset(directory, "biodex")

    def test_movie_schema_labels_and_genre_join(self):
        with tempfile.TemporaryDirectory() as directory:
            review_path = Path(directory) / "Reviews.csv"
            movie_path = Path(directory) / "Movies.csv"
            pd.DataFrame([{"reviewId": "0001", "id": "m", "reviewText": "Loved it", "scoreSentiment": "POSITIVE"},
                          {"reviewId": "0002", "id": "m", "reviewText": "Hated it", "scoreSentiment": "NEGATIVE"}]).to_csv(review_path, index=False)
            pd.DataFrame([{"id": "m", "genre": "Drama, Comedy"}]).to_csv(movie_path, index=False)
            rows, labels, joined, joined_labels = load_movie(review_path, movie_path)
            self.assertIn("movie:0001", rows.index)
            self.assertEqual(len(joined), 4)
            self.assertNotIn("scoreSentiment", rows.columns)
            self.assertEqual((joined_labels == "POSITIVE").sum(), 2)
            gold = gold_table("movie", rows, labels)
            self.assertTrue(gold[(gold.query_id == "movie_01") & (gold.condition_id == "__query__")].gold.isna().all())
