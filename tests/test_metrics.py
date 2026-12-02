import unittest

import numpy as np
import pandas as pd

from rewrite_fidelity.metrics import compare, validate_logs


def logs(o, r, calls_o=6, calls_r=3):
    decisions, runs = [], []
    for plan_id, matrix, calls in (("original", o, calls_o), ("rewrite", r, calls_r)):
        for run_idx, row in enumerate(matrix):
            identity = dict(query_id="q", plan_id=plan_id, model="fake", run_idx=run_idx)
            runs.append({**identity, "n_llm_calls": calls, "input_tokens": calls*5,
                         "output_tokens": calls, "wall_time_s": 1.0})
            decisions.extend({**identity, "row_id": f"r{i}", "decision": bool(value), "raw_response": "raw"}
                             for i, value in enumerate(row))
    return pd.DataFrame(decisions), pd.DataFrame(runs)


class MetricsTests(unittest.TestCase):
    def test_known_effect_direction_and_f1(self):
        o, r = [[0, 0, 1, 1]]*5, [[1, 0, 0, 1]]*5
        d, runs = logs(o, r, 6, 4)
        gold = pd.Series([True, False, False, True], index=[f"r{i}" for i in range(4)])
        result, draws, _ = compare(d, runs, "original", "rewrite", gold, 1000)
        self.assertEqual(result["rewrite_effect"], .5)
        self.assertEqual((result["looser"], result["stricter"]), (1, 1))
        self.assertEqual(result["calls_saved"], 2)
        self.assertEqual(result["rows_changed_per_call_saved"], 1)
        self.assertEqual((result["f1_original"], result["f1_rewrite"], result["delta_f1"]), (.5, 1, .5))
        self.assertLessEqual(result["rewrite_effect_ci_low"], .5)
        self.assertGreaterEqual(result["rewrite_effect_ci_high"], .5)
        self.assertEqual(len(draws["rewrite_effect"]), 1000)

    def test_known_noise_with_injected_effect(self):
        # Noise is on separate rows in O and R; the third row changes always.
        o = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
        r = [[0, 1, 1], [0, 0, 1], [0, 0, 1]]
        d, runs = logs(o, r)
        result, _, _ = compare(d, runs, "original", "rewrite")
        self.assertAlmostEqual(result["self_original"], 2/9)
        self.assertAlmostEqual(result["self_rewrite"], 2/9)
        self.assertAlmostEqual(result["cross"], 5/9)
        self.assertAlmostEqual(result["rewrite_effect"], 1/3)
        self.assertEqual((result["looser"], result["stricter"]), (1, 0))
        r = [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
        d, runs = logs(o, r)
        self.assertAlmostEqual(compare(d, runs, "original", "rewrite")[0]["rewrite_effect"], 0)

    def test_negative_effect_is_not_clamped(self):
        matrix = [[1], [0], [0]]
        d, runs = logs(matrix, matrix)
        result, _, _ = compare(d, runs, "original", "rewrite")
        self.assertAlmostEqual(result["rewrite_effect"], -2/9)

    def test_no_savings_and_unlabeled(self):
        d, runs = logs([[0, 0]]*3, [[1, 0]]*3, 1, 2)
        partial_gold = pd.Series([True, None], index=["r0", "r1"])
        result, _, _ = compare(d, runs, "original", "rewrite", partial_gold)
        self.assertIsNone(result["rows_changed_per_call_saved"])
        self.assertIsNone(result["delta_f1"])
        self.assertEqual(result["gold_n"], 0)

    def test_bootstrap_reproducibility_and_alignment(self):
        d, runs = logs([[0, 1]]*3, [[1, 1]]*3)
        first = compare(d, runs, "original", "rewrite", seed=11)[1]
        second = compare(d.sample(frac=1, random_state=1), runs, "original", "rewrite", seed=11)[1]
        np.testing.assert_array_equal(first["rewrite_effect"], second["rewrite_effect"])

    def test_invalid_log_shapes_and_boolean_strings(self):
        d, runs = logs([[0, 1]]*3, [[1, 1]]*3)
        for invalid in (pd.concat([d, d.iloc[:1]]), d.iloc[1:], d.assign(decision="False-ish")):
            with self.subTest(), self.assertRaises(ValueError):
                validate_logs(invalid, runs)
        result, _, _ = compare(d.assign(decision=d.decision.map({True: "True", False: "False"})), runs, "original", "rewrite")
        self.assertEqual(result["rewrite_effect"], .5)

    def test_even_repeats_and_inconsistent_run_ids_rejected(self):
        for repeats in (1, 2, 4):
            d, runs = logs([[0]]*repeats, [[1]]*repeats)
            with self.assertRaises(ValueError):
                compare(d, runs, "original", "rewrite")
        d, runs = logs([[0]]*3, [[1]]*3)
        for frame in (d, runs):
            frame.loc[frame.plan_id.eq("rewrite"), "run_idx"] += 1
        with self.assertRaises(ValueError):
            compare(d, runs, "original", "rewrite")
