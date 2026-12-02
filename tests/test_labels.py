import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from rewrite_fidelity.catalog import queries
from rewrite_fidelity.data import load_biodex, save_subset
from rewrite_fidelity.labels import make_review_pack, freeze_review, load_reference
from rewrite_fidelity.preflight import preflight
from rewrite_fidelity.experiment import run_experiment
from test_data import article


class LabelTests(unittest.TestCase):
    def fixture(self, root):
        data, review = Path(root)/"data", Path(root)/"review"
        rows, report = load_biodex([
            article("one", [["Headache"]], abstract="Drug X caused nausea and vomiting."),
            article("two", [["Nausea", "Vomiting"]], abstract="No adverse drug reactions occurred.")])
        save_subset(data, "biodex", rows, report, 2, 724, {"synthetic": True})
        rows = pd.read_json(data/"biodex.rows.json", orient="table")
        make_review_pack(data, review)
        return data, review, rows

    def synthetic_approval(self, review):
        frame = pd.read_csv(review/"review.csv", dtype=str, keep_default_na=False)
        frame["label"] = "false"
        frame["reason"] = "not_stated"
        frame["rationale"] = "Synthetic fixture: condition absent from this supplied text."
        frame["reviewer"] = "synthetic-unit-test-reviewer"
        frame["label_source"] = "human"
        frame["status"] = "approved"
        mask = frame.row_id.eq("biodex:one") & frame.condition_id.isin(["nausea", "vomiting"])
        frame.loc[mask, "label"] = "true"
        frame.loc[mask, "reason"] = "drug_associated"
        frame.loc[mask, "evidence_quote"] = "Drug X caused nausea and vomiting."
        frame.to_csv(review/"review.csv", index=False)
        return frame

    def test_blinded_pack_covers_negatives_and_never_overwrites_work(self):
        with tempfile.TemporaryDirectory() as root:
            data, review, _ = self.fixture(root)
            sheet = pd.read_csv(review/"review.csv", keep_default_na=False)
            self.assertEqual(len(sheet), 16)
            self.assertNotIn("report_gold", sheet)
            audit = pd.read_csv(review/"report-label-audit.csv")
            self.assertTrue((~audit.report_gold).any())
            sheet.loc[0, "rationale"] = "Work in progress"
            sheet.to_csv(review/"review.csv", index=False)
            make_review_pack(data, review)
            self.assertIn("Work in progress", (review/"review.csv").read_text())

    def test_pending_and_ai_approvals_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            data, review, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "human approval"):
                freeze_review(data, review, data)
            frame = self.synthetic_approval(review)
            frame.loc[0, "label_source"] = "ai"
            frame.to_csv(review/"review.csv", index=False)
            with self.assertRaisesRegex(ValueError, "human approval"):
                freeze_review(data, review, data)

    def test_corrected_reference_is_separate_and_unknowns_not_negative(self):
        with tempfile.TemporaryDirectory() as root:
            data, review, rows = self.fixture(root)
            original = (data/"biodex.gold.csv").read_bytes()
            approved = self.synthetic_approval(review)
            approved.sample(frac=1, random_state=7).to_csv(review/"review.csv", index=False)
            freeze_review(data, review, data)
            reference, info = load_reference(data, rows, queries()["bio_01"])
            truth = reference[reference.query_id.eq("bio_01") & reference.condition_id.eq("__query__")].set_index("row_id").gold
            self.assertTrue(truth.loc["biodex:one"])
            self.assertFalse(truth.loc["biodex:two"])
            self.assertEqual(info["label_source"], "human_abstract")
            self.assertEqual((data/"biodex.gold.csv").read_bytes(), original)
            result, table, _ = preflight(data, ["bio_01"], min_positives=1, min_negatives=1)
            self.assertTrue(result["accuracy_ready"])
            self.assertEqual(table.gold_positives.iloc[0], 1)

    def test_evidence_input_and_frozen_reference_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            data, review, rows = self.fixture(root)
            frame = self.synthetic_approval(review)
            mask = frame.label.eq("true")
            frame.loc[mask, "evidence_quote"] = "invented evidence"
            frame.to_csv(review/"review.csv", index=False)
            with self.assertRaisesRegex(ValueError, "exact substring"):
                freeze_review(data, review, data)
            self.synthetic_approval(review)
            freeze_review(data, review, data)
            changed = rows.copy()
            changed.iloc[0, changed.columns.get_loc("text")] = "Changed source"
            with self.assertRaisesRegex(ValueError, "model-visible"):
                load_reference(data, changed)
            (data/"biodex.abstract-gold.csv").write_text("edited labels")
            with self.assertRaisesRegex(ValueError, "hash changed"):
                load_reference(data, rows)

    def test_missing_review_blocks_full_accuracy_before_any_model_calls(self):
        with tempfile.TemporaryDirectory() as root:
            data, _, _ = self.fixture(root)
            factory = lambda name: self.fail("No model request should occur")
            with self.assertRaisesRegex(ValueError, "unapproved abstract labels"):
                run_experiment(data, Path(root)/"out", ["bio_01"], ["fake"], 3,
                               require_ready=True, min_positives=1, min_negatives=1,
                               identities=[{"name":"fake"}], model_factory=factory)

    def test_unknown_and_old_query_scope_never_become_gold(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as root:
            data, review, rows = self.fixture(root)
            frame = self.synthetic_approval(review)
            mask = frame.row_id.eq("biodex:one") & frame.condition_id.eq("nausea")
            frame.loc[mask, "label"] = "unknown"
            frame.loc[mask, "reason"] = "uncertain"
            frame.to_csv(review/"review.csv", index=False)
            freeze_review(data, review, data)
            reference, _ = load_reference(data, rows, queries()["bio_01"])
            truth = reference[reference.query_id.eq("bio_01") & reference.condition_id.eq("__query__")].set_index("row_id").gold
            self.assertTrue(pd.isna(truth.loc["biodex:one"]))
            old = replace(queries()["bio_01"], conditions=("Old paper-scope condition",))
            self.assertIsNone(load_reference(data, rows, old)[0])

    def test_old_positive_visibility_checkboxes_cannot_approve_accuracy(self):
        with tempfile.TemporaryDirectory() as root:
            data, _, _ = self.fixture(root)
            _, _, audit = preflight(data, ["bio_01"], min_positives=1, min_negatives=1, out_dir=data)
            audit["review_status"] = "reviewed"
            audit["human_visible"] = True
            audit.to_csv(data/"visibility-review.csv", index=False)
            result, _, _ = preflight(data, ["bio_01"], min_positives=1, min_negatives=1)
            self.assertFalse(result["accuracy_ready"])

    def test_analysis_removes_report_gold_f1_without_changing_decision_effects(self):
        from rewrite_fidelity.analysis import analyse
        from test_experiment import ConstantLM
        with tempfile.TemporaryDirectory() as root:
            data, _, _ = self.fixture(root)
            output = Path(root)/"experiment"
            run_experiment(data, output, ["bio_01"], ["fake"], 3, model_factory=lambda name: ConstantLM(),
                           identities=[{"name":"fake"}], bootstrap=20)
            detailed, summary = analyse(output, n_bootstrap=20)
            self.assertTrue(detailed.f1_original.isna().all())
            self.assertTrue(detailed.f1_rewrite.isna().all())
            self.assertTrue(detailed.delta_f1.isna().all())
            self.assertTrue(detailed.rewrite_effect.eq(0).all())
            self.assertTrue(detailed.accuracy_reference.eq("abstract_reference_missing").all())
