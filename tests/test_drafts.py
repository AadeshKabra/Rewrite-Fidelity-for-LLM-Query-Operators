import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd

import test_labels
from rewrite_fidelity.drafts import draft_labels, export_drafts, decode_draft
from rewrite_fidelity.labels import load_reference, condition_definitions, HUMAN_FIELDS
from rewrite_fidelity.data import digest

from rewrite_fidelity.drafts import validate_draft


class DraftTests(unittest.TestCase):
    def test_compact_wire_format_and_duplicate_rejection(self):
        result = decode_draft('{"nausea":["false","not_stated","",""]}')
        self.assertEqual(result["nausea"]["rationale"], "")
        validate_draft(result, "No relevant symptoms.", {"nausea": "definition"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            decode_draft('{"nausea":[],"nausea":[]}')
        with self.assertRaisesRegex(ValueError, "four-string"):
            decode_draft('{"nausea":[false,"not_stated","",""]}')

    def test_evidence_and_label_consistency(self):
        draft = {"nausea": {"label": "true", "reason": "drug_associated",
                             "evidence_quote": "Drug X caused nausea.", "rationale": "Patient reaction."}}
        self.assertIs(validate_draft(draft, "Drug X caused nausea.", {"nausea": "definition"}), draft)
        with self.assertRaisesRegex(ValueError, "verbatim"):
            validate_draft(draft, "No nausea.", {"nausea": "definition"})
        draft["nausea"]["label"] = "false"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            validate_draft(draft, "Drug X caused nausea.", {"nausea": "definition"})

    def test_missing_conditions_and_evidence_rejected(self):
        with self.assertRaisesRegex(ValueError, "conditions"):
            validate_draft({}, "", {"nausea": "definition"})
        draft = {"nausea": {"label": "true", "reason": "drug_associated", "evidence_quote": "", "rationale": "Yes"}}
        with self.assertRaisesRegex(ValueError, "requires evidence"):
            validate_draft(draft, "", {"nausea": "definition"})

    def test_resume_and_no_accuracy_reference(self):
        with tempfile.TemporaryDirectory() as root:
            data, _, rows = test_labels.LabelTests().fixture(root)
            out = Path(root)/"drafts"

            def response(request, **kwargs):
                payload = json.loads(request.data)
                self.assertNotIn("report_gold", payload["messages"][1]["content"])
                result = {key: ["false", "not_stated", "", "Synthetic response."]
                          for key in json.loads(payload["messages"][1]["content"])["TARGETS"]}
                class Handle:
                    def read(self):
                        return json.dumps({"done_reason": "stop", "message": {"content": json.dumps(result)}, "prompt_eval_count": 50, "eval_count": 100}).encode()
                return Handle()

            with patch("rewrite_fidelity.drafts.model_identity", return_value={"digest": "fixture"}), patch("rewrite_fidelity.drafts.urlopen", side_effect=response) as calls:
                self.assertEqual(draft_labels(data, out)["draft_items"], 16)
                audit = pd.read_csv(out/"ai-drafts-for-audit.csv", dtype=str, keep_default_na=False)
                audit.loc[0, "human_rationale"] = "Human work in progress"
                audit.to_csv(out/"ai-drafts-for-audit.csv", index=False)
                draft_labels(data, out)
                self.assertEqual(calls.call_count, 2)
                audit = pd.read_csv(out/"ai-drafts-for-audit.csv", dtype=str, keep_default_na=False)
                self.assertIn("Human work in progress", audit.human_rationale.tolist())
            self.assertIsNone(load_reference(out, rows)[0])
            self.assertFalse((out/"biodex.reference.json").exists())
            human = pd.read_csv(out/"human-review"/"review.csv", dtype=str, keep_default_na=False)
            self.assertTrue(human[HUMAN_FIELDS].eq("").all().all())
            marker = json.loads((out/"human-review"/"review-manifest.json").read_text())
            self.assertEqual(marker["assistance"]["type"], "ai_draft_assisted_human_adjudication")
            self.assertNotIn("draft_label", pd.read_csv(out/"independent-audit-100.csv"))

    def test_one_invalid_condition_does_not_destroy_other_drafts(self):
        with tempfile.TemporaryDirectory() as root:
            data, _, rows = test_labels.LabelTests().fixture(root)
            out = Path(root)/"drafts"
            shards = out/"articles"
            shards.mkdir(parents=True)
            definitions = condition_definitions()
            result = {key: {"label": "false", "reason": "not_stated", "evidence_quote": "", "rationale": "Synthetic."} for key in definitions}
            result["nausea"]["evidence_quote"] = "Invented quotation"
            rid = rows.index[0]
            saved = {"row_id": rid, "validation_error": "Draft evidence is not verbatim",
                     "response": {"done_reason": "stop", "prompt_eval_count": 10, "message": {"content": json.dumps({k: list(v.values()) for k,v in result.items()})}}}
            (shards/(digest(rid)+".json")).write_text(json.dumps(saved))
            summary = export_drafts(rows, definitions, shards, out)
            self.assertEqual(summary["label_counts"], {"false": 7, "unknown": 1})
