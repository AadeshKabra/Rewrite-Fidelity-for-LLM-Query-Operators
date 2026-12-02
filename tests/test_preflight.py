import tempfile
import unittest
from pathlib import Path

import pandas as pd

from rewrite_fidelity.data import load_biodex, gold_table, save_subset
from rewrite_fidelity.preflight import enriched_ids, preflight
from rewrite_fidelity.experiment import run_experiment
from test_data import article


class PreflightTests(unittest.TestCase):
    def fixture(self):
        records = [article(str(i), [["Nausea", "Vomiting"]] if i < 4 else [["Headache"]],
                           abstract="No nausea or vomiting was observed." if i == 0 else "Unrelated abstract.") for i in range(30)]
        rows, labels = load_biodex(records)
        return rows, labels, gold_table("biodex", rows, labels)

    def test_enrichment_reproducible_and_gold_unchanged(self):
        rows, labels, gold = self.fixture()
        original = gold.copy(deep=True)
        first, support = enriched_ids(rows, gold, 12, 2, 2)
        second, _ = enriched_ids(rows.iloc[::-1], gold.sample(frac=1, random_state=1), 12, 2, 2)
        self.assertEqual(first, second)
        pd.testing.assert_frame_equal(gold, original)
        self.assertGreaterEqual(sum(rid in first for rid in list(rows.index[:4])), 2)
        unavailable = support[support.query_id.eq("bio_05") & support["class"].eq("positive")].iloc[0]
        self.assertEqual(unavailable.available, 0)
        self.assertFalse(unavailable.sufficient)

    def test_visibility_is_only_a_screen_and_never_a_label(self):
        rows, labels, _ = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            save_subset(directory, "biodex", rows, labels, 30, 724, {"fixture": True})
            result, table, audit = preflight(directory, ["bio_01"], min_positives=2, min_negatives=2)
            self.assertFalse(result["support_ready"])
            self.assertTrue(result["report_support_ready"])
            self.assertFalse(result["human_visibility_review_complete"])
            self.assertEqual(table.report_gold_positives.iloc[0], 4)
            self.assertTrue(pd.isna(table.gold_positives.iloc[0]))
            self.assertFalse(result["accuracy_ready"])
            self.assertTrue(audit.human_visible.isna().all())
            self.assertTrue(audit.review_status.eq("unreviewed").all())
            self.assertTrue(audit.lexical_evidence.any())  # Negated mentions still require review.
            self.assertTrue((~audit.lexical_evidence).any())

    def test_insufficient_support_stops_before_model_calls(self):
        rows, labels, _ = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)/"data"
            save_subset(data, "biodex", rows, labels, 30, 724, {"fixture": True})
            with self.assertRaisesRegex(ValueError, "Insufficient gold support"):
                run_experiment(data, Path(directory)/"out", ["bio_01"], ["fake"], 3,
                               require_ready=True, min_positives=10, model_factory=lambda name: self.fail("model requested"),
                               identities=[{"name":"fake"}])

    def test_repeated_audit_preserves_matching_human_review(self):
        rows, labels, _ = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            save_subset(directory, "biodex", rows, labels, 30, 724, {"fixture": True})
            preflight(directory, ["bio_01"], out_dir=directory)
            path = Path(directory)/"visibility-review.csv"
            sheet = pd.read_csv(path, keep_default_na=False)
            sheet.loc[0, "human_visible"] = False
            sheet.loc[0, "review_status"] = "reviewed"
            sheet.loc[0, "review_notes"] = "Human reviewed this abstract."
            sheet.to_csv(path, index=False)
            result, _, audit = preflight(directory, ["bio_01"], out_dir=directory)
            self.assertEqual(result["human_marked_not_visible"], 1)
            self.assertIn("Human reviewed this abstract.", audit.review_notes.tolist())
