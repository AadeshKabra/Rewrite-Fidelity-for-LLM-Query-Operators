import json
import unittest

import lotus
from lotus.models import LM
from lotus.types import LMOutput, LMStats
import pandas as pd

from rewrite_fidelity.catalog import queries
from rewrite_fidelity.plans import Plan, parse_batch, parse_boolean, parse_json


class ScriptedLM(LM):
    """Exercise real LOTUS formatters/operators without any provider requests."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.model = "offline-scripted"
        self.stats = LMStats()
        self.messages = []

    def __call__(self, messages, **kwargs):
        assert not lotus.settings.enable_cache
        assert lotus.settings.helper_lm is None
        self.messages.extend(messages)
        outputs = [next(self.responses) for _ in messages]
        self.stats.physical_usage.prompt_tokens += 7 * len(messages)
        self.stats.physical_usage.completion_tokens += 2 * len(messages)
        return LMOutput(outputs=outputs)


def rows(n=3):
    return pd.DataFrame({"text": [f"Paper {i}" for i in range(n)], "secret_gold": ["GOLD_SECRET"] * n},
                        index=pd.Index([f"r{i}" for i in range(n)], name="row_id"))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.q = queries()["bio_01"]

    def test_catalog_and_baselines(self):
        self.assertEqual(len(queries()), 20)
        self.assertIn(("reorder", "split", "reorder"), self.q.comparisons)
        self.assertIn(("fuse", "split", "fuse"), self.q.comparisons)
        with self.assertRaises(ValueError):
            Plan(queries()["movie_batch_positive"], "split")

    def test_original_raw_tokens_and_no_gold_in_prompt(self):
        model = ScriptedLM(["True", "False", "True"])
        result = Plan(self.q, "original")(rows(), model)
        decisions, calls = result
        self.assertEqual(list(decisions), [True, False, True])
        self.assertEqual(calls, 3)
        self.assertEqual((result.input_tokens, result.output_tokens), (21, 6))
        self.assertEqual(len(result.requests), 3)
        self.assertNotIn("GOLD_SECRET", json.dumps(model.messages))
        self.assertNotIn("[Reports]:", json.dumps(model.messages))
        self.assertIn("AND", json.dumps(model.messages))
        self.assertEqual(len(json.loads(result.raw_response.loc["r1"])), 1)

    def test_split_only_filters_survivors(self):
        model = ScriptedLM(["True", "False", "True", "False", "True"])
        result = Plan(self.q, "split")(rows(), model)
        self.assertEqual(result.n_llm_calls, 5)
        self.assertEqual(list(result.decisions), [False, False, True])
        self.assertEqual(len(json.loads(result.raw_response.loc["r1"])), 1)
        self.assertEqual(len(json.loads(result.raw_response.loc["r0"])), 2)
        self.assertNotIn("Paper 1", json.dumps(model.messages[3:]))

    def test_split_empty_survivors_and_empty_input(self):
        result = Plan(self.q, "split")(rows(), ScriptedLM(["False"] * 3))
        self.assertEqual(result.n_llm_calls, 3)
        empty = Plan(self.q, "batch10")(rows(0), ScriptedLM([]))
        self.assertEqual(empty.n_llm_calls, 0)
        self.assertTrue(empty.decisions.empty)

    def test_reorder_preserves_each_condition_prompt(self):
        first = ScriptedLM(["True"] * 6)
        second = ScriptedLM(["True"] * 6)
        Plan(self.q, "split")(rows(), first)
        Plan(self.q, "reorder")(rows(), second)
        self.assertEqual(first.messages[:3], second.messages[3:])
        self.assertEqual(first.messages[3:], second.messages[:3])

    def test_fuse_matches_original_prompt(self):
        first, second = ScriptedLM(["True"] * 3), ScriptedLM(["True"] * 3)
        Plan(self.q, "original")(rows(), first)
        Plan(self.q, "fuse")(rows(), second)
        self.assertEqual(first.messages, second.messages)

    def test_batch_ceil_and_alignment(self):
        response = lambda ids: json.dumps([{"row_id": rid, "decision": rid != "r1"} for rid in reversed(ids)])
        model = ScriptedLM([response([f"r{i}" for i in range(10)]), response(["r10"])])
        result = Plan(self.q, "batch10")(rows(11), model)
        self.assertEqual(result.n_llm_calls, 2)
        self.assertEqual(list(result.decisions.index), list(rows(11).index))
        self.assertFalse(result.decisions.loc["r1"])
        self.assertTrue(result.decisions.loc["r10"])
        self.assertEqual(result.raw_response.loc["r0"], result.raw_response.loc["r9"])
        self.assertIn('r9', json.dumps(model.messages[0]))
        self.assertNotIn('r10', json.dumps(model.messages[0]))

    def test_batch_rejects_invalid_decisions(self):
        for raw in ('[]', '[{"row_id":"r0","decision":"false"}]',
                    '[{"row_id":"unknown","decision":true}]',
                    '[{"row_id":"r0","decision":true},{"row_id":"r0","decision":false}]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_batch(raw, ["r0"])

    def test_filtermap_outputs_and_counts(self):
        query = queries()["movie_map_positive"]
        original = Plan(query, "original")(rows(), ScriptedLM(["True", "False", "True", "summary 0", "summary 2"]))
        fused = Plan(query, "filtermap_fused")(rows(), ScriptedLM([
            '{"decision":true,"value":"summary 0"}', '{"decision":false,"value":null}',
            '{"decision":true,"value":"summary 2"}']))
        self.assertEqual((original.n_llm_calls, fused.n_llm_calls), (5, 3))
        pd.testing.assert_series_equal(original.decisions, fused.decisions)
        pd.testing.assert_series_equal(original.mapped, fused.mapped)

    def test_filtermap_rejects_malformed_response(self):
        with self.assertRaises(ValueError):
            Plan(queries()["movie_map_positive"], "filtermap_fused")(rows(1), ScriptedLM(['{"decision":"false","value":null}']))

    def test_pushdown_expands_and_preserves_prompt(self):
        frame = rows()
        frame["base_id"] = ["base0", "base0", "base1"]
        frame.loc["r1", "text"] = frame.loc["r0", "text"]
        query = queries()["movie_push_positive"]
        m1, m2 = ScriptedLM(["True", "True", "False"]), ScriptedLM(["True", "False"])
        after = Plan(query, "pushdown_orig")(frame, m1)
        before = Plan(query, "pushdown")(frame, m2)
        self.assertEqual((after.n_llm_calls, before.n_llm_calls), (3, 2))
        pd.testing.assert_series_equal(after.decisions, before.decisions)
        self.assertEqual(m1.messages[0], m2.messages[0])
        self.assertEqual(m1.messages[2], m2.messages[1])
        self.assertEqual(before.raw_response.loc["r0"], before.raw_response.loc["r1"])

    def test_cache_and_settings_restored_after_failure(self):
        with lotus.settings.context(enable_cache=True):
            with self.assertRaises(ValueError):
                Plan(self.q, "original")(rows(1), ScriptedLM(["maybe"]))
            self.assertTrue(lotus.settings.enable_cache)

    def test_reruns_do_not_cache(self):
        model = ScriptedLM(["True", "False"])
        plan = Plan(self.q, "original")
        self.assertTrue(plan(rows(1), model).decisions.iloc[0])
        self.assertFalse(plan(rows(1), model).decisions.iloc[0])
        self.assertEqual(len(model.messages), 2)

    def test_duplicate_ids_rejected(self):
        frame = rows()
        frame.index = pd.Index(["r0"] * 3, name="row_id")
        with self.assertRaises(ValueError):
            Plan(self.q, "original")(frame, ScriptedLM([]))

    def test_boolean_uses_explicit_answer_not_explanation(self):
        self.assertFalse(parse_boolean("Answer: False\nThe true claim would require stronger evidence."))
        self.assertTrue(parse_boolean("Answer: True\nThe review is positive."))
        result = Plan(self.q, "original")(rows(1), ScriptedLM(["Answer: False\nThis is not true."]))
        self.assertFalse(result.decisions.iloc[0])
        for value in ("maybe", "Answer: True\nAnswer: False", "true or false"):
            with self.assertRaises(ValueError):
                parse_boolean(value)

    def test_json_with_explanation_and_ambiguous_answers(self):
        self.assertEqual(parse_json('Here is the answer:\n```json\n{"x": false}\n```\nExplanation: evidence missing.'), {"x": False})
        self.assertEqual(parse_json('Result: {"x": true}\nThis is the explanation.'), {"x": True})
        for raw in ('{"x":false,"x":true}', '```json\n{}\n```\n```json\n{}\n```',
                    'Result: {} followed by []', '[Note] ```json\n{}\n``` and {"x":true}',
                    '{"outer":{"valid":true}', 'Result: {"outer":{"valid":true}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_json(raw)

    def test_keyed_batch_schema_and_completeness(self):
        self.assertEqual(parse_batch('{"r0":false,"r1":true}', ["r0", "r1"]), {"r0": False, "r1": True})
        for value in ('{"r0":false}', '{"r0":"false","r1":true}', '{"r0":false,"r0":true}',
                      '{"r0":false,"r1":true,"extra":false}'):
            with self.assertRaises(ValueError):
                parse_batch(value, ["r0", "r1"])
        class Capture(ScriptedLM):
            def __call__(self, messages, **kwargs):
                self.schema = kwargs["response_format"]["json_schema"]["schema"]
                return super().__call__(messages, **kwargs)
        model = Capture(['{"r0":false,"r1":true,"r2":false}'])
        result = Plan(self.q, "batch10")(rows(), model)
        self.assertEqual(model.schema["required"], ["r0", "r1", "r2"])
        self.assertFalse(model.schema["additionalProperties"])
        self.assertEqual(list(result.decisions), [False, True, False])

    def test_rejected_map_values_discarded_and_retained_values_validated(self):
        query = queries()["movie_map_positive"]
        result = Plan(query, "filtermap_fused")(rows(), ScriptedLM([
            '{"decision":false,"value":"irrelevant"}', '{"decision":false}',
            '{"decision":true,"value":"kept summary"}']))
        self.assertEqual(list(result.mapped), [None, None, "kept summary"])
        for raw in ('{"decision":true,"value":null}', '{"decision":true}', '{"decision":true,"value":4}'):
            with self.assertRaises(ValueError):
                Plan(query, "filtermap_fused")(rows(1), ScriptedLM([raw]))

    def test_structured_value_preserves_literal_answer_text(self):
        result = Plan(queries()["movie_map_positive"], "filtermap_fused")(
            rows(1), ScriptedLM(['{"decision":true,"value":"Answer: an excellent movie"}']))
        self.assertEqual(result.mapped.iloc[0], "Answer: an excellent movie")
